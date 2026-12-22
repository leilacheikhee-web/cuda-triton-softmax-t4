// softmax.cu: row-wise softmax, one thread block per row.
// Build and run on a Colab T4:  nvcc -O3 -arch=sm_75 softmax.cu -o softmax && ./softmax
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),     \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

constexpr int THREADS = 256;  // 8 warps per block

// Warp-level reductions with shuffles. Triton does this for you inside tl.max / tl.sum.
__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// Block-level reduction: each warp reduces, warp leaders meet in shared memory,
// then warp 0 reduces the partial results. Every thread gets the answer.
template <bool IS_MAX>
__device__ float block_reduce(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_warps = blockDim.x >> 5;
  v = IS_MAX ? warp_max(v) : warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float p = (lane < n_warps) ? smem[lane] : (IS_MAX ? -INFINITY : 0.0f);
    p = IS_MAX ? warp_max(p) : warp_sum(p);
    if (lane == 0) smem[0] = p;
  }
  __syncthreads();
  const float result = smem[0];
  __syncthreads();  // smem is reused by the next reduction
  return result;
}

// One block = one row. Same mapping as Triton: one program per row (program_id(0) == blockIdx.x).
__global__ void softmax_rows(const float* __restrict__ x, float* __restrict__ y, int n_cols) {
  __shared__ float smem[32];
  const float* row = x + static_cast<size_t>(blockIdx.x) * n_cols;
  float* out = y + static_cast<size_t>(blockIdx.x) * n_cols;

  // Pass 1: row max, for numerical stability.
  float m = -INFINITY;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) m = fmaxf(m, row[i]);
  m = block_reduce<true>(m, smem);

  // Pass 2: sum of exp(x - max).
  float s = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) s += expf(row[i] - m);
  s = block_reduce<false>(s, smem);

  // Pass 3: normalise and write.
  const float inv = 1.0f / s;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) out[i] = expf(row[i] - m) * inv;
}

// Version 2, online softmax (Milakov and Gimelshein, 2018): max and sum in ONE pass,
// so the row is read from global memory twice instead of three times.
// Each thread keeps a running max m and a running sum d of exp(x - m).
struct MD { float m; float d; };

__device__ __forceinline__ MD md_combine(MD a, MD b) {
  const float m = fmaxf(a.m, b.m);
  if (m == -INFINITY) return {m, 0.0f};  // both empty: avoid (-inf) - (-inf) = NaN
  return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}

__device__ __forceinline__ MD warp_md(MD v) {
  for (int off = 16; off > 0; off >>= 1) {
    MD o{__shfl_xor_sync(0xffffffffu, v.m, off), __shfl_xor_sync(0xffffffffu, v.d, off)};
    v = md_combine(v, o);
  }
  return v;
}

__global__ void softmax_rows_online(const float* __restrict__ x, float* __restrict__ y, int n_cols) {
  __shared__ float sm_m[32];
  __shared__ float sm_d[32];
  const float* row = x + static_cast<size_t>(blockIdx.x) * n_cols;
  float* out = y + static_cast<size_t>(blockIdx.x) * n_cols;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_warps = blockDim.x >> 5;

  // Pass 1: running max and running sum together.
  MD acc{-INFINITY, 0.0f};
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) acc = md_combine(acc, MD{row[i], 1.0f});
  acc = warp_md(acc);
  if (lane == 0) { sm_m[warp] = acc.m; sm_d[warp] = acc.d; }
  __syncthreads();
  if (warp == 0) {
    MD p = (lane < n_warps) ? MD{sm_m[lane], sm_d[lane]} : MD{-INFINITY, 0.0f};
    p = warp_md(p);
    if (lane == 0) { sm_m[0] = p.m; sm_d[0] = p.d; }
  }
  __syncthreads();
  const float m = sm_m[0];
  const float inv = 1.0f / sm_d[0];

  // Pass 2: normalise and write.
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) out[i] = expf(row[i] - m) * inv;
}

static void softmax_cpu(const std::vector<float>& x, std::vector<double>& y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* row = &x[static_cast<size_t>(r) * cols];
    double m = -INFINITY;
    for (int c = 0; c < cols; ++c) m = std::fmax(m, static_cast<double>(row[c]));
    double s = 0.0;
    for (int c = 0; c < cols; ++c) s += std::exp(row[c] - m);
    for (int c = 0; c < cols; ++c) y[static_cast<size_t>(r) * cols + c] = std::exp(row[c] - m) / s;
  }
}

using Kernel = void (*)(const float*, float*, int);

// Checks one kernel against the CPU reference, then times it. Returns false on a wrong result.
static bool run_kernel(const char* name, Kernel kernel, const float* d_x, float* d_y,
                       const std::vector<double>& ref, int rows, int cols) {
  const size_t n = static_cast<size_t>(rows) * cols;
  std::vector<float> h_y(n);
  kernel<<<rows, THREADS>>>(d_x, d_y, cols);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  for (size_t i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(h_y[i] - ref[i]));
  if (max_err > 1e-5) {
    fprintf(stderr, "FAILED: %s cols=%d max_abs_err=%g\n", name, cols, max_err);
    return false;
  }

  // Timing with CUDA events: warm up, then average over 100 launches.
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  for (int i = 0; i < 10; ++i) kernel<<<rows, THREADS>>>(d_x, d_y, cols);
  const int iters = 100;
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) kernel<<<rows, THREADS>>>(d_x, d_y, cols);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  const double us = 1000.0 * ms / iters;
  // Effective bandwidth counts one read and one write per element, the same rule as the Triton tutorial.
  const double gbps = 2.0 * n * sizeof(float) / (us * 1e-6) / 1e9;
  printf("%-8s %8d %8d %12.2e %10.1f %8.1f\n", name, rows, cols, max_err, us, gbps);
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return true;
}

int main() {
  const int rows = 4096;
  const int col_sizes[] = {128, 781, 1024, 4096, 8192, 16384};  // 781 tests a non power of two
  std::mt19937 gen(0);
  std::normal_distribution<float> dist(0.0f, 3.0f);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s\n", prop.name);
  printf("%-8s %8s %8s %12s %10s %8s\n", "kernel", "rows", "cols", "max_abs_err", "time_us", "GB/s");

  for (int cols : col_sizes) {
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> h_x(n);
    std::vector<double> ref(n);
    for (auto& v : h_x) v = dist(gen);
    softmax_cpu(h_x, ref, rows, cols);

    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const bool ok = run_kernel("3-pass", softmax_rows, d_x, d_y, ref, rows, cols) &&
                    run_kernel("online", softmax_rows_online, d_x, d_y, ref, rows, cols);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    if (!ok) return 1;
  }
  printf("All sizes passed.\n");
  return 0;
}
