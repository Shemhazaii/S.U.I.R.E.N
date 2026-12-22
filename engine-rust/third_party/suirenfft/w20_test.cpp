// w20_test: feed the engine's real window-20 crop+mask dump into lama_large
// and report what the model returns under the mask.
//   w20_test model.onnx dumpdir (win id e.g. 20) [--lib x.so] [--fill black|white|keep]
#include <onnxruntime_cxx_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>

static std::vector<unsigned char> read_file(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(stderr, "open %s failed\n", p.c_str()); exit(1); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<unsigned char> b(n);
  fread(b.data(), 1, n, f); fclose(f);
  return b;
}
// engine raw dump: u16 w, u16 h, u8 ch, data
static void parse_raw(const std::vector<unsigned char>& b, int& w, int& h, int& ch, std::vector<unsigned char>& data) {
  w = b[0] | (b[1] << 8); h = b[2] | (b[3] << 8); ch = b[4];
  data.assign(b.begin() + 5, b.end());
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) { fprintf(stderr, "usage: %s model.onnx dumpdir winid [--lib x] [--fill black|white|keep]\n", argv[0]); return 2; }
  const char* model = argv[1];
  std::string dir = argv[2];
  char idbuf[8]; snprintf(idbuf, sizeof idbuf, "%02d", atoi(argv[3]));
  std::string wid = idbuf;
  const char* lib = nullptr; const char* fill = "black"; const char* norm = "01";
  for (int i = 4; i < argc; i++) {
    if (!strcmp(argv[i], "--lib") && i + 1 < argc) lib = argv[++i];
    else if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill = argv[++i];
    else if (!strcmp(argv[i], "--norm") && i + 1 < argc) norm = argv[++i];
  }
  int w, h, ch, mw, mh, mch;
  std::vector<unsigned char> img, msk;
  parse_raw(read_file(dir + "/w" + wid + "_input.png"), w, h, ch, img);
  parse_raw(read_file(dir + "/w" + wid + "_mask.png"), mw, mh, mch, msk);
  printf("crop %dx%d mask %dx%d fill=%s\n", w, h, mw, mh, fill);
  // hole fill choice (model-input pre-fill)
  if (strcmp(fill, "keep") != 0) {
    unsigned char v = strcmp(fill, "white") == 0 ? 255 : 0;
    for (int i = 0; i < w * h; i++) if (msk[i] > 127) { img[i*3]=v; img[i*3+1]=v; img[i*3+2]=v; }
  }
  // edge-pad to multiple of 8 (lama_add_border analog)
  int pw = (8 - w % 8) % 8, ph = (8 - h % 8) % 8;
  int W = w + pw, H = h + ph;
  std::vector<float> chw(3 * H * W);
  auto get = [&](int x, int y, int c) {
    x = x < w ? x : 2 * w - x - 1; // reflect
    y = y < h ? y : 2 * h - y - 1;
    if (x < 0) x = 0; if (y < 0) y = 0;
    return img[(y * w + x) * 3 + c];
  };
  for (int c = 0; c < 3; c++)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        chw[c * H * W + y * W + x] = strcmp(norm, "half") == 0
            ? (get(x, y, c) - 127.5f) / 127.5f
            : get(x, y, c) / 255.0f;
  std::vector<float> m(H * W);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      m[y * W + x] = (y < h && x < w && msk[y * w + x] > 127) ? 1.0f : 0.0f;

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "w20test");
  Ort::SessionOptions opts;
  if (lib) opts.RegisterCustomOpsLibrary(lib);
  OrtCUDAProviderOptions cuda_opts{};
  cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
  cuda_opts.gpu_mem_limit = (size_t)6 << 30;
  opts.AppendExecutionProvider_CUDA(cuda_opts);
  Ort::Session sess(env, model, opts);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::AllocatorWithDefaultOptions defalloc;
  size_t nin = sess.GetInputCount();
  std::vector<std::string> names;
  std::vector<Ort::Value> inputs;
  std::vector<int64_t> shape_img = {1, 3, H, W}, shape_msk = {1, 1, H, W};
  for (size_t i = 0; i < nin; i++) {
    std::string nm = sess.GetInputNameAllocated(i, defalloc).get();
    names.push_back(nm);
    if (nm.find("mask") != std::string::npos)
      inputs.push_back(Ort::Value::CreateTensor<float>(mem, m.data(), m.size(), shape_msk.data(), 4));
    else
      inputs.push_back(Ort::Value::CreateTensor<float>(mem, chw.data(), chw.size(), shape_img.data(), 4));
    printf("input %s\n", nm.c_str());
  }
  std::vector<const char*> names_c;
  for (auto& s : names) names_c.push_back(s.c_str());
  Ort::AllocatorWithDefaultOptions oa2;
  std::string outname = sess.GetOutputNameAllocated(0, oa2).get();
  const char* onames[] = {outname.c_str()};
  auto outs = sess.Run(Ort::RunOptions{nullptr}, names_c.data(), inputs.data(), nin, onames, 1);
  auto& o = outs[0];
  auto info = o.GetTensorTypeAndShapeInfo();
  auto dims = info.GetShape();
  printf("out dims:"); for (auto d : dims) printf(" %ld", (long)d); printf("\n");
  const float* outp = (const float*)o.GetTensorMutableData<std::uint8_t>();
  // stats inside original crop's mask region
  long nholes = 0, flat255 = 0; double sum = 0, minv = 9, maxv = -9;
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      if (msk[y * w + x] > 127) {
        for (int c = 0; c < 3; c++) {
          float v = outp[c * H * W + y * W + x];
      if (strcmp(norm, "half") == 0) v = v * 0.5f + 0.5f;
          sum += v; nholes++;
          if (v >= 0.999f) flat255++;
          if (v < minv) minv = v; if (v > maxv) maxv = v;
        }
      }
  printf("hole px=%ld  mean=%.4f min=%.4f max=%.4f  frac>=0.999: %.4f\n",
         nholes / 3, sum / nholes, minv, maxv, (double)flat255 / nholes);
  // sample some hole values (center)
  int cx = 0, cy = 0, cnt = 0;
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) if (msk[y*w+x]>127) { cx += x; cy += y; cnt++; }
  cx /= cnt; cy /= cnt;
  for (int d = -12; d <= 12; d += 4)
    printf("  out[y=%d x=%d] = %.4f %.4f %.4f\n", cy, cx + d,
           outp[0*H*W + cy*W + cx + d], outp[1*H*W + cy*W + cx + d], outp[2*H*W + cy*W + cx + d]);
  // input-vs-output grid across the window
  printf("grid (x,y): in->out mean over channels\n");
  for (int gy = 0; gy < 8; gy++) {
    for (int gx = 0; gx < 8; gx++) {
      int x = (gx * 2 + 1) * w / 16, y = (gy * 2 + 1) * h / 16;
      float in3 = 0, out3 = 0;
      for (int c = 0; c < 3; c++) {
        in3 += img[(y * w + x) * 3 + c] / 255.0f;
        float o = outp[c * H * W + y * W + x];
        if (strcmp(norm, "half") == 0) o = o * 0.5f + 0.5f;
        out3 += o;
      }
      printf(" (%.2f->%.2f)", in3 / 3, out3 / 3);
    }
    printf("\n");
  }
  return 0;
}
