// suirenfft: cuFFT-backed DFT custom op for ONNX Runtime (LaMa FFC graphs).
//
// Replaces the built-in ai.onnx DFT kernel (CPU-only in ORT, which forces the
// CUDA EP to split the FFC graph with hundreds of Memcpy nodes) with a CUDA
// EP custom op that runs the same opset-17 DFT semantics on cuFFT:
//   forward  onesided=1, inv=0 : R2C   [..,1] -> [..,n/2+1,2]
//   forward  onesided=0        : C2C   [..,2] -> [..,n,2]
//   inverse  onesided=0        : C2C   (unnormalized)
//   inverse  onesided=1        : C2R   [..,2] -> [..,n,1] (input spectrum
//                                          copied first: cufft C2R destroys it)
// Domain: ai.onnx.suiren, op name: Dft. Layout convention identical to ONNX:
// complex numbers stored as a trailing (re,im) float pair.
//
// Build: see build.sh. Register via RegisterCustomOps (custom ops .so ABI).
#include <onnxruntime_c_api.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

const OrtApi* g_api = nullptr;

void throw_rt(const char* what, const char* detail) {
  char buf[512];
  snprintf(buf, sizeof(buf), "suirenfft Dft: %s (%s)", what, detail ? detail : "");
  throw std::runtime_error(buf);
}

void require_cufft(cufftResult r, const char* what) {
  if (r != CUFFT_SUCCESS) {
    char buf[64];
    snprintf(buf, sizeof(buf), "cufft code %d", (int)r);
    throw_rt(what, buf);
  }
}

void require_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw_rt(what, cudaGetErrorString(e));
}

// ---- plan cache -----------------------------------------------------------
struct PlanKey {
  int type;  // cufftType
  int sign;  // 1 inverse for C2C
  int n, batch;
  int inlen, istride, idist;
  int outlen, ostride, odist;
  bool operator==(const PlanKey& o) const {
    return type == o.type && sign == o.sign && n == o.n && batch == o.batch &&
           inlen == o.inlen && istride == o.istride && idist == o.idist &&
           outlen == o.outlen && ostride == o.ostride && odist == o.odist;
  }
};
struct PlanKeyHash {
  size_t operator()(const PlanKey& k) const {
    size_t h = 1469598103934665603ull;
    const unsigned long long* p = reinterpret_cast<const unsigned long long*>(&k);
    for (size_t i = 0; i < sizeof(k) / sizeof(*p); i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
  }
};

std::mutex g_mu;  // guards plan map AND exec (engine is serial anyway)
std::unordered_map<PlanKey, cufftHandle, PlanKeyHash> g_plans;

// scratch device buffer for the C2R input copy (cufft destroys input)
void* g_scratch = nullptr;
size_t g_scratch_bytes = 0;

cufftHandle get_plan(const PlanKey& k) {
  auto it = g_plans.find(k);
  if (it != g_plans.end()) return it->second;
  cufftHandle h;
  require_cufft(cufftCreate(&h), "cufftCreate");
  int n = k.n, inembed = k.inlen, onembed = k.outlen;
  require_cufft(cufftPlanMany(&h, 1, &n, &inembed, k.istride, k.idist, &onembed,
                              k.ostride, k.odist, (cufftType)k.type, k.batch),
                "cufftPlanMany");
  g_plans.emplace(k, h);
  return h;
}

// ---- kernel ---------------------------------------------------------------
struct DftKernel {
  int64_t axis = 1, inverse = 0, onesided = 0;
  std::string tag;
};

int64_t prod_upto(const std::vector<int64_t>& d, int lo, int hi) {
  int64_t p = 1;
  for (int i = lo; i <= hi; i++) p *= d[i];
  return p;
}

void compute(DftKernel* k, OrtKernelContext* ctx) {
  if (!g_api) throw_rt("api not initialized", nullptr);

  const OrtValue* tin = nullptr;
  if (g_api->KernelContext_GetInput(ctx, 0, &tin) != nullptr)
    throw_rt("missing input", nullptr);
  OrtTensorTypeAndShapeInfo* tsi = nullptr;
  if (g_api->GetTensorTypeAndShape(tin, &tsi) != nullptr) throw_rt("shape info", nullptr);
  size_t ndim_sz = 0;
  g_api->GetDimensionsCount(tsi, &ndim_sz);
  size_t ndim = ndim_sz;
  std::vector<int64_t> dims(ndim);
  g_api->GetDimensions(tsi, dims.data(), ndim);
  g_api->ReleaseTensorTypeAndShapeInfo(tsi);

  int64_t axis = k->axis;
  if (axis < 0) axis += (int64_t)ndim;
  if (axis < 0 || axis >= (int64_t)ndim - 1) throw_rt("bad axis", k->tag.c_str());
  if (ndim < 2 || (dims[ndim - 1] != 1 && dims[ndim - 1] != 2))
    throw_rt("bad trailing dim", k->tag.c_str());

  const bool complex_in = (dims[ndim - 1] == 2);
  const bool real_out = (k->onesided == 1 && k->inverse == 1);
  const bool complex_out = !real_out;

  // dft_length (optional second input, int64 scalar on device)
  int64_t L = -1;
  size_t in_count = 0;
  if (g_api->KernelContext_GetInputCount(ctx, &in_count) != nullptr) in_count = 1;
  const OrtValue* tlen = nullptr;
  if (in_count >= 2 && g_api->KernelContext_GetInput(ctx, 1, &tlen) == nullptr && tlen) {
    cudaStream_t stream;
    if (g_api->KernelContext_GetGPUComputeStream(ctx, (void**)&stream) != nullptr)
      throw_rt("no gpu stream", nullptr);
    const void* dptr = nullptr;
    if (g_api->GetTensorData(tlen, &dptr) != nullptr) throw_rt("dft_length data", nullptr);
    OrtTensorTypeAndShapeInfo* lsi = nullptr;
    g_api->GetTensorTypeAndShape(tlen, &lsi);
    ONNXTensorElementDataType lt = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    g_api->GetTensorElementType(lsi, &lt);
    g_api->ReleaseTensorTypeAndShapeInfo(lsi);
    int64_t hlen = 0;
    if (lt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
      require_cuda(cudaMemcpyAsync(&hlen, dptr, 8, cudaMemcpyDeviceToHost, stream), "len copy");
    } else if (lt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
      int32_t h32 = 0;
      require_cuda(cudaMemcpyAsync(&h32, dptr, 4, cudaMemcpyDeviceToHost, stream), "len copy");
      hlen = h32;
    } else {
      throw_rt("bad dft_length dtype", nullptr);
    }
    require_cuda(cudaStreamSynchronize(stream), "len sync");
    L = hlen;
  }
  if (L <= 0) {
    // default per opset-17: signal length along axis (IRFFT: 2*(n-1))
    L = (k->onesided == 1 && k->inverse == 1) ? 2 * (dims[axis] - 1) : dims[axis];
  }
  if (L <= 0) throw_rt("bad dft_length", k->tag.c_str());

  // output tensor
  std::vector<int64_t> odims = dims;
  odims[axis] = (k->onesided == 1 && k->inverse == 0) ? (L / 2 + 1) : L;
  odims[ndim - 1] = complex_out ? 2 : 1;
  OrtValue* tout = nullptr;
  if (g_api->KernelContext_GetOutput(ctx, 0, odims.data(), ndim, &tout) != nullptr)
    throw_rt("alloc output", k->tag.c_str());
  void* outp = nullptr;
  if (g_api->GetTensorMutableData(tout, &outp) != nullptr) throw_rt("out ptr", nullptr);
  const float* inp = nullptr;
  if (g_api->GetTensorData(tin, (const void**)&inp) != nullptr) throw_rt("in ptr", nullptr);

  cudaStream_t stream;
  if (g_api->KernelContext_GetGPUComputeStream(ctx, (void**)&stream) != nullptr)
    throw_rt("no gpu stream", nullptr);

  // strides in cufft element units; the trailing complex-storage dim is
  // excluded from both sides' element math.
  const int64_t batch = prod_upto(dims, 0, (int)axis - 1);          // outer batch
  const int64_t istride = prod_upto(dims, (int)axis + 1, (int)ndim - 2);  // col step
  const int64_t idist = prod_upto(dims, (int)axis, (int)ndim - 2);  // per-outer-batch plane
  const int64_t ostride = prod_upto(odims, (int)axis + 1, (int)ndim - 2);
  const int64_t odist = prod_upto(odims, (int)axis, (int)ndim - 2);
  // dims between the transform axis and the complex-pair dim each start an
  // independent row; cufftPlanMany cannot nest batch strides, so loop over
  // them reusing one plan (rows of one outer batch element share a plane).
  const int64_t ncol = prod_upto(dims, (int)axis + 1, (int)ndim - 2);

  cufftType type;
  if (!complex_in && complex_out) type = CUFFT_R2C;
  else if (complex_in && complex_out) type = CUFFT_C2C;
  else if (complex_in && !complex_out) type = CUFFT_C2R;
  else throw_rt("real->real DFT unsupported", k->tag.c_str());

  PlanKey pk{(int)type, k->inverse ? 1 : 0, (int)L, (int)batch,
             (int)dims[axis], (int)istride, (int)idist,
             (int)odims[axis], (int)ostride, (int)odist};
  static const bool dbg = getenv("SUIREN_FFT_DEBUG") != nullptr;
  if (dbg) {
    fprintf(stderr, "[suirenfft] %s ax=%lld inv=%lld os=%lld L=%lld in=[", k->tag.c_str(),
            (long long)axis, (long long)k->inverse, (long long)k->onesided, (long long)L);
    for (auto d : dims) fprintf(stderr, "%lld,", (long long)d);
    fprintf(stderr, "] out=[");
    for (auto d : odims) fprintf(stderr, "%lld,", (long long)d);
    fprintf(stderr, "] b=%lld ist=%lld id=%lld ost=%lld od=%lld type=%d\n", (long long)batch,
            (long long)istride, (long long)idist, (long long)ostride, (long long)odist, (int)type);
  }

  std::lock_guard<std::mutex> lk(g_mu);
  cufftHandle h = get_plan(pk);
  require_cufft(cufftSetStream(h, stream), "cufftSetStream");
  // ONNX DFT-17 normalizes the INVERSE transform (1/n). cuFFT never does.
  // Scale the output afterwards with a single cublas Sscal pass.
  auto scale_out = [&](long long floats) {
    if (!k->inverse) return;
    static cublasHandle_t bh = nullptr;
    if (!bh) {
      if (cublasCreate(&bh) != CUBLAS_STATUS_SUCCESS) throw_rt("cublasCreate", nullptr);
    }
    cublasSetStream(bh, stream);
    float alpha = 1.0f / (float)L;
    if (cublasSscal(bh, (int)floats, &alpha, (float*)outp, 1) != CUBLAS_STATUS_SUCCESS)
      throw_rt("cublasSscal", k->tag.c_str());
  };

  if (type == CUFFT_R2C) {
    require_cufft(cufftExecR2C(h, (cufftReal*)inp, (cufftComplex*)outp), "R2C");
  } else if (type == CUFFT_C2C) {
    // column t transforms: rows of every batch start at base + t (one unit
    // right inside each plane); element stride within a row is istride.
    for (int64_t t = 0; t < ncol; t++)
      require_cufft(cufftExecC2C(h, (cufftComplex*)inp + t, (cufftComplex*)outp + t,
                                 k->inverse ? CUFFT_INVERSE : CUFFT_FORWARD),
                    "C2C");
    if (k->inverse) scale_out((long long)prod_upto(odims, 0, (int)ndim - 1));
  } else {  // CUFFT_C2R — cufft destroys the input spectrum: copy first.
    size_t bytes = (size_t)batch * (size_t)idist * sizeof(cufftComplex);
    if (bytes > g_scratch_bytes) {
      if (g_scratch) cudaFree(g_scratch);
      require_cuda(cudaMalloc(&g_scratch, bytes), "scratch");
      g_scratch_bytes = bytes;
    }
    require_cuda(cudaMemcpyAsync(g_scratch, inp, bytes, cudaMemcpyDeviceToDevice, stream),
                 "c2r copy");
    for (int64_t t = 0; t < ncol; t++)
      require_cufft(cufftExecC2R(h, (cufftComplex*)g_scratch + t, (cufftReal*)outp + t),
                    "C2R");
    if (k->inverse) scale_out((long long)prod_upto(odims, 0, (int)ndim - 1));
  }
}

// ---- op registration ------------------------------------------------------
void* ORT_API_CALL create_kernel(const OrtCustomOp*, const OrtApi* api,
                                 const OrtKernelInfo* info) {
  g_api = api;
  auto* k = new DftKernel();
  api->KernelInfoGetAttribute_int64(info, "axis", &k->axis);
  api->KernelInfoGetAttribute_int64(info, "inverse", &k->inverse);
  api->KernelInfoGetAttribute_int64(info, "onesided", &k->onesided);
  char buf[128] = {0};
  size_t sz = sizeof(buf);
  if (api->KernelInfoGetAttribute_string(info, "suiren_tag", buf, &sz) == nullptr)
    k->tag = buf;
  return k;
}

const char* ORT_API_CALL get_name(const OrtCustomOp*) { return "Dft"; }
const char* ORT_API_CALL get_provider(const OrtCustomOp*) { return "CUDAExecutionProvider"; }
size_t ORT_API_CALL get_in_count(const OrtCustomOp*) { return 2; }
ONNXTensorElementDataType ORT_API_CALL get_in_type(const OrtCustomOp*, size_t i) {
  return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
}
size_t ORT_API_CALL get_out_count(const OrtCustomOp*) { return 1; }
ONNXTensorElementDataType ORT_API_CALL get_out_type(const OrtCustomOp*, size_t) {
  return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
void ORT_API_CALL kernel_compute(void* op_kernel, OrtKernelContext* context) {
  try {
    compute(static_cast<DftKernel*>(op_kernel), context);
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    abort();
  }
}
void ORT_API_CALL kernel_destroy(void* op_kernel) {
  delete static_cast<DftKernel*>(op_kernel);
}
OrtCustomOpInputOutputCharacteristic ORT_API_CALL get_in_char(const OrtCustomOp*, size_t i) {
  return i == 0 ? INPUT_OUTPUT_REQUIRED : INPUT_OUTPUT_OPTIONAL;
}
OrtCustomOpInputOutputCharacteristic ORT_API_CALL get_out_char(const OrtCustomOp*, size_t) {
  return INPUT_OUTPUT_REQUIRED;
}
OrtMemType ORT_API_CALL get_in_memtype(const OrtCustomOp*, size_t) { return OrtMemTypeDefault; }

OrtCustomOp g_dft_op = [] {
  OrtCustomOp op{};
  op.version = ORT_API_VERSION;
  op.CreateKernel = create_kernel;
  op.GetName = get_name;
  op.GetExecutionProviderType = get_provider;
  op.GetInputType = get_in_type;
  op.GetInputTypeCount = get_in_count;
  op.GetOutputType = get_out_type;
  op.GetOutputTypeCount = get_out_count;
  op.KernelCompute = kernel_compute;
  op.KernelDestroy = kernel_destroy;
  op.GetInputCharacteristic = get_in_char;
  op.GetOutputCharacteristic = get_out_char;
  op.GetInputMemoryType = get_in_memtype;
  op.GetVariadicInputMinArity = [](const OrtCustomOp*) { return 0; };
  op.GetVariadicInputHomogeneity = [](const OrtCustomOp*) { return 0; };
  op.GetVariadicOutputMinArity = [](const OrtCustomOp*) { return 0; };
  op.GetVariadicOutputHomogeneity = [](const OrtCustomOp*) { return 0; };
  return op;
}();

OrtCustomOpDomain* g_domain = nullptr;

}  // namespace

extern "C" OrtStatus* RegisterCustomOps(OrtSessionOptions* options,
                                        const OrtApiBase* api_base) {
  g_api = api_base->GetApi(ORT_API_VERSION);
  if (!g_api) return nullptr;
  OrtStatus* st = g_api->CreateCustomOpDomain("ai.onnx.suiren", &g_domain);
  if (st) return st;
  st = g_api->CustomOpDomain_Add(g_domain, &g_dft_op);
  if (st) return st;
  return g_api->AddCustomOpDomain(options, g_domain);
}
