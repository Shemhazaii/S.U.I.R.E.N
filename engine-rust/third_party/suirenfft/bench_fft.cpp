// Bench/verification harness for the suirenfft custom op.
//   bench_fft <model.onnx> H W iters out.bin [--lib libsuirenfft.so] [--cpu]
// Loads a LaMa-style model (float NHWC-ish NCHW inputs), feeds seeded random
// data (name containing "mask" -> blobby 0/1 mask), times `iters` runs, and
// writes the first output tensor to out.bin (int64 ndim, dims..., raw floats).
#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 6) {
    fprintf(stderr, "usage: %s model.onnx H W iters out.bin [--lib lib.so] [--cpu]\n", argv[0]);
    return 2;
  }
  const char* model = argv[1];
  int H = atoi(argv[2]), W = atoi(argv[3]), iters = atoi(argv[4]);
  const char* outbin = argv[5];
  const char* lib = nullptr;
  bool cpu = false;
  for (int i = 6; i < argc; i++) {
    if (!strcmp(argv[i], "--lib") && i + 1 < argc) lib = argv[++i];
    else if (!strcmp(argv[i], "--cpu")) cpu = true;
  }

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "suirenfft-bench");
  Ort::SessionOptions opts;
  if (lib) {
    opts.RegisterCustomOpsLibrary(lib);
    printf("custom ops lib: %s\n", lib);
  }
  if (!cpu) {
    OrtCUDAProviderOptions cuda_opts{};
    cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    cuda_opts.gpu_mem_limit = (size_t)6 << 30;
    opts.AppendExecutionProvider_CUDA(cuda_opts);
    printf("provider: CUDA\n");
  } else {
    printf("provider: CPU\n");
  }

  Ort::Session sess(env, model, opts);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  size_t nin = sess.GetInputCount();
  Ort::AllocatorWithDefaultOptions defalloc;
  std::vector<std::string> names;
  std::vector<std::vector<float>> storage;  // keep input buffers alive
  std::vector<Ort::Value> inputs;
  std::mt19937 rng(1234);
  for (size_t i = 0; i < nin; i++) {
    names.emplace_back(sess.GetInputNameAllocated(i, defalloc).get());
    auto ti = sess.GetInputTypeInfo(i);
    auto t = ti.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> dims = t.GetShape();
    if (dims.size() == 4) {
      dims[0] = 1;
      if (dims[2] <= 0) dims[2] = H;
      if (dims[3] <= 0) dims[3] = W;
    }
    size_t cnt = 1;
    for (auto d : dims) cnt *= (size_t)d;
    std::vector<float> data(cnt);
    bool is_mask = names.back().find("mask") != std::string::npos;
    if (is_mask) {
      // smooth-ish blob mask: random blocks
      int bw = 64;
      for (int by = 0; by < (int)(dims[2] / bw) + 1; by++)
        for (int bx = 0; bx < (int)(dims[3] / bw) + 1; bx++) {
          float v = (rng() % 100) < 35 ? 1.f : 0.f;
          for (size_t y = (size_t)by * bw; y < (size_t)(by + 1) * bw && y < dims[2]; y++)
            for (size_t x = (size_t)bx * bw; x < (size_t)(bx + 1) * bw && x < dims[3]; x++)
              data[(size_t)(y * dims[3] + x)] = v;
        }
      printf("input %zu [%s] %zux%zu -> mask blob\n", i, names.back().c_str(), (size_t)dims[2],
             (size_t)dims[3]);
    } else {
      for (auto& v : data) v = (float)(rng() % 1000000) / 1000000.f;
      printf("input %zu [%s] -> noise\n", i, names.back().c_str());
    }
    storage.push_back(std::move(data));
    inputs.push_back(
        Ort::Value::CreateTensor<float>(mem, storage.back().data(), cnt, dims.data(), dims.size()));
  }

  std::vector<const char*> in_names;
  for (auto& n : names) in_names.push_back(n.c_str());
  size_t nout = sess.GetOutputCount();
  std::vector<std::string> outnames;
  for (size_t i = 0; i < nout; i++) outnames.emplace_back(sess.GetOutputNameAllocated(i, defalloc).get());
  std::vector<const char*> out_ptrs;
  for (auto& n : outnames) out_ptrs.push_back(n.c_str());

  Ort::Value result;
  double best = 1e9;
  for (int it = 0; it < iters; it++) {
    auto t0 = std::chrono::steady_clock::now();
    auto outs = sess.Run(Ort::RunOptions{nullptr}, in_names.data(), inputs.data(), nin,
                         out_ptrs.empty() ? nullptr : out_ptrs.data(), nout);
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    if (it > 0 && dt < best) best = dt;
    printf("iter %d: %.3f s\n", it, dt);
    if (it == iters - 1) result = std::move(outs[0]);
  }
  printf("BEST %.3f s\n", best);

  auto info = result.GetTensorTypeAndShapeInfo();
  auto dims = info.GetShape();
  size_t cnt = info.GetElementCount();
  const float* p = result.GetTensorData<float>();
  FILE* f = fopen(outbin, "wb");
  int64_t nd = (int64_t)dims.size();
  fwrite(&nd, 8, 1, f);
  for (auto d : dims) {
    int64_t v = d;
    fwrite(&v, 8, 1, f);
  }
  fwrite(p, 4, cnt, f);
  fclose(f);
  printf("wrote %s (%zu floats)\n", outbin, cnt);
  return 0;
}
