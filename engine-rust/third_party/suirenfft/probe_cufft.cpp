// cufft layout probe: C2C batch=4 n=16, rows of 16 complex at stride 9 (cols 0..8)
#include <cufft.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <complex>
#include <vector>
#include <cmath>
int main() {
  const int N = 16, COLS = 9, BATCH = 4;
  std::vector<std::complex<float>> h(BATCH * N * COLS);
  for (size_t i = 0; i < h.size(); i++)
    h[i] = {std::sin(0.1f * i), std::cos(0.07f * i)};
  std::complex<float> *d_in, *d_out;
  cudaMalloc(&d_in, h.size() * sizeof(std::complex<float>));
  cudaMalloc(&d_out, h.size() * sizeof(std::complex<float>));
  cudaMemcpy(d_in, h.data(), h.size() * sizeof(std::complex<float>), cudaMemcpyHostToDevice);
  cudaMemset(d_out, 0xFF, h.size() * sizeof(std::complex<float>));
  cufftHandle p;
  int n = N, inembed = N, onembed = N, istride = COLS, idist = N * COLS;
  cufftPlanMany(&p, 1, &n, &inembed, istride, idist, &onembed, istride, idist, CUFFT_C2C, BATCH);
  cufftResult r = cufftExecC2C(p, (cufftComplex*)d_in, (cufftComplex*)d_out, CUFFT_FORWARD);
  cufftResult r2 = cufftExecC2C(p, (cufftComplex*)d_in + 1, (cufftComplex*)d_out + 1, CUFFT_FORWARD);
  printf("exec=%d exec2=%d\n", (int)r, (int)r2);
  std::vector<std::complex<float>> o(h.size());
  cudaMemcpy(o.data(), d_out, h.size() * sizeof(std::complex<float>), cudaMemcpyDeviceToHost);
  // reference: fft along the 16-strided rows for batch 0, col 0
  // row values: h[b*N*COLS? NO: layout index (b,e,t) = b*144 + e*9 + t
  auto at = [&](int b, int e, int t) { return h[b * 144 + e * 9 + t]; };
  for (int t = 0; t < 2; t++) {
    std::complex<double> acc = 0;
    for (int nn = 0; nn < N; nn++)
      acc += std::complex<double>(at(0, nn, t)) * std::exp(std::complex<double>(0, -2 * M_PI * 0 * nn / N));
    printf("t=%d ref[0]=%.4f,%.4f  got=%.4f,%.4f\n", t, acc.real(), acc.imag(),
           o[0 * 144 + 0 * 9 + t].real(), o[0 * 144 + 0 * 9 + t].imag());
  }
  // where did cufft write batch0 row1?
  printf("out[9]=%.4f out[1]=%.4f\n", o[9].real(), o[1].real());
  return 0;
}
