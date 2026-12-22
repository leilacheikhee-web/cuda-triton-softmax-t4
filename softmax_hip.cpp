// softmax_hip.cpp: the three kernels of softmax.cu ported to AMD ROCm HIP for the MI300X (gfx942).
// The one real change: an AMD wavefront has 64 lanes, an NVIDIA warp has 32. Every shuffle loop,
// lane index and rows-per-block count below follows WAVE = 64.
// Build and run on an MI300X:  hipcc -O3 --offload-arch=gfx942 softmax_hip.cpp -o softmax_hip && ./softmax_hip
// Build as a library for bench_all.py:
//   hipcc -O3 --offload-arch=gfx942 -shared -fPIC -DSOFTMAX_NO_MAIN softmax_hip.cpp -o libsoftmax_hip.so
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cstdint>
#include <hip/hip_runtime.h>

#define HIP_CHECK(call)                                                       \
  do {                                                                         \
    hipError_t err_ = (call);                                                 \
    if (err_ != hipSuccess) {                                                 \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err_),       \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

constexpr int THREADS = 256;  // 4 wavefronts per block
constexpr int WAVE = 64;      // lanes per wavefront on CDNA3 (MI300X); a CUDA warp has 32

// Wavefront-level reductions with shuffles: 6 steps for 64 lanes instead of 5 for 32.
// HIP's __shfl_xor takes no mask because a wavefront always runs together.
__device__ __forceinline__ float warp_max(float v) {
  for (int off = WAVE / 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = WAVE / 2; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

// Block-level reduction: each warp reduces, warp leaders meet in shared memory,
// then warp 0 reduces the partial results. Every thread gets the answer.
template <bool IS_MAX>
__device__ float block_reduce(float v, float* smem) {
  const int lane = threadIdx.x % WAVE;
  const int warp = threadIdx.x / WAVE;
  const int n_warps = blockDim.x / WAVE;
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
  for (int off = WAVE / 2; off > 0; off >>= 1) {
    MD o{__shfl_xor(v.m, off), __shfl_xor(v.d, off)};
    v = md_combine(v, o);
  }
  return v;
}

__global__ void softmax_rows_online(const float* __restrict__ x, float* __restrict__ y, int n_cols) {
  __shared__ float sm_m[32];
  __shared__ float sm_d[32];
  const float* row = x + static_cast<size_t>(blockIdx.x) * n_cols;
  float* out = y + static_cast<size_t>(blockIdx.x) * n_cols;
  const int lane = threadIdx.x % WAVE;
  const int warp = threadIdx.x / WAVE;
  const int n_warps = blockDim.x / WAVE;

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

// Version 3, single pass: each row is read from global memory ONCE and kept in registers,
// exactly what the Triton kernel does with x = tl.load(...). Max, exp and sum all run on
// the register copy, and exp is computed once per element instead of twice.
//
// Loads are float4 (16 bytes per instruction). A float4 load needs a 16-byte aligned address,
// and when n_cols is not a multiple of 4 (781, 2049) most rows do not start on one. So each
// row is split into a HEAD of 0 to 3 floats up to the first aligned address, an aligned BODY
// of float4s, and a TAIL of 0 to 3 floats. Triton makes the same split for you when it
// vectorises a masked tl.load.
//
// ITEMS = float4 loads per thread, fixed at compile time so v[][] lives in registers: the same
//         reason Triton needs BLOCK_SIZE as a tl.constexpr.
// TPR   = threads per row: WAVE (one wavefront per row) or the block size (one block per row).
template <int ITEMS, int TPR>
__device__ __forceinline__ void softmax_row_regs(const float* __restrict__ row,
                                                 float* __restrict__ out, int n_cols, int t,
                                                 float* smem) {
  // x and y come from separate hipMalloc calls (256-byte aligned) and use the same row
  // offset, so row and out always have the same misalignment.
  const int mis = static_cast<int>((reinterpret_cast<uintptr_t>(row) >> 2) & 3);
  const int head = min((4 - mis) & 3, n_cols);
  const int n_vec = (n_cols - head) >> 2;
  const int tail_start = head + 4 * n_vec;
  const int tail = n_cols - tail_start;
  const float4* vrow = reinterpret_cast<const float4*>(row + head);
  float4* vout = reinterpret_cast<float4*>(out + head);

  // Masked loads: out-of-range slots get -inf, like other=-float("inf").
  float h = (t < head) ? row[t] : -INFINITY;
  float tl = (t < tail) ? row[tail_start + t] : -INFINITY;
  float v[ITEMS][4];
  float m = fmaxf(h, tl);
#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    const int vi = t + k * TPR;  // neighbouring threads read neighbouring 16-byte chunks
    if (vi < n_vec) {
      const float4 q = vrow[vi];
      v[k][0] = q.x; v[k][1] = q.y; v[k][2] = q.z; v[k][3] = q.w;
    } else {
      v[k][0] = v[k][1] = v[k][2] = v[k][3] = -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, v[k][j]);
  }
  m = (TPR == WAVE) ? warp_max(m) : block_reduce<true>(m, smem);  // tl.max(x, axis=0)

  h = expf(h - m);  // exp(-inf) = 0, so empty slots add nothing
  tl = expf(tl - m);
  float s = h + tl;
#pragma unroll
  for (int k = 0; k < ITEMS; ++k)
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[k][j] = expf(v[k][j] - m); s += v[k][j]; }
  s = (TPR == WAVE) ? warp_sum(s) : block_reduce<false>(s, smem);  // tl.sum(num, axis=0)

  const float inv = 1.0f / s;
  if (t < head) out[t] = h * inv;
  if (t < tail) out[tail_start + t] = tl * inv;
#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    const int vi = t + k * TPR;
    if (vi < n_vec) vout[vi] = make_float4(v[k][0] * inv, v[k][1] * inv, v[k][2] * inv, v[k][3] * inv);
  }
}

// 3a. Short rows (up to 1,024 columns): one WAVEFRONT per row, 4 rows per block of 256 threads.
//     The reduction is pure wavefront shuffles: no shared memory (LDS) and no __syncthreads().
template <int ITEMS>
__global__ void softmax_warp_regs(const float* __restrict__ x, float* __restrict__ y,
                                  int n_rows, int n_cols) {
  const int row_id = blockIdx.x * (blockDim.x / WAVE) + (threadIdx.x / WAVE);
  if (row_id >= n_rows) return;  // the whole wavefront exits together, so the shuffles stay safe
  const size_t off = static_cast<size_t>(row_id) * n_cols;
  softmax_row_regs<ITEMS, WAVE>(x + off, y + off, n_cols, threadIdx.x % WAVE, nullptr);
}

// 3b. Long rows: one BLOCK per row (as before), but each thread keeps its slice in registers.
template <int ITEMS, int BLOCK>
__global__ void __launch_bounds__(BLOCK) softmax_block_regs(const float* __restrict__ x,
                                                            float* __restrict__ y, int n_cols) {
  __shared__ float smem[32];
  const size_t off = static_cast<size_t>(blockIdx.x) * n_cols;
  softmax_row_regs<ITEMS, BLOCK>(x + off, y + off, n_cols, threadIdx.x, smem);
}

// Launchers. Every kernel is called through the same signature so it can be tested alike.
using Launcher = void (*)(const float*, float*, int, int);

static void launch_3pass(const float* x, float* y, int rows, int cols) {
  softmax_rows<<<rows, THREADS>>>(x, y, cols);
}
static void launch_online(const float* x, float* y, int rows, int cols) {
  softmax_rows_online<<<rows, THREADS>>>(x, y, cols);
}

template <int ITEMS>
static void warp_regs(const float* x, float* y, int rows, int cols) {
  constexpr int ROWS_PER_BLOCK = THREADS / WAVE;
  softmax_warp_regs<ITEMS><<<(rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, THREADS>>>(x, y, rows, cols);
}
template <int ITEMS>
static void block_regs(const float* x, float* y, int rows, int cols) {
  softmax_block_regs<ITEMS, THREADS><<<rows, THREADS>>>(x, y, cols);
}

// Picks the smallest compile-time ITEMS that covers the row. Triton makes the same choice
// when it rounds n_cols up to BLOCK_SIZE = next_power_of_2(n_cols).
static void launch_regs(const float* x, float* y, int rows, int cols) {
  const int n_vec = cols / 4;  // upper bound on float4 loads per row
  if (cols <= 1024) {
    const int need = (n_vec + WAVE - 1) / WAVE;  // at most 4 for 1,024 columns
    if (need <= 1) warp_regs<1>(x, y, rows, cols);
    else if (need <= 2) warp_regs<2>(x, y, rows, cols);
    else warp_regs<4>(x, y, rows, cols);
    return;
  }
  const int need = (n_vec + THREADS - 1) / THREADS;
  if (need <= 2) block_regs<2>(x, y, rows, cols);
  else if (need <= 4) block_regs<4>(x, y, rows, cols);
  else if (need <= 8) block_regs<8>(x, y, rows, cols);
  else if (need <= 16) block_regs<16>(x, y, rows, cols);
  else launch_online(x, y, rows, cols);  // rows over 16,384 columns: too long for registers
}

// C entry point, so Python can time these kernels with the same timer as Triton
// (build with -shared -DSOFTMAX_NO_MAIN, see bench_all_amd.py). Returns a hipError_t code.
extern "C" int softmax_launch(int which, const float* x, float* y, int rows, int cols) {
  const Launcher launchers[] = {launch_3pass, launch_online, launch_regs};
  if (which < 0 || which > 2) return static_cast<int>(hipErrorInvalidValue);
  launchers[which](x, y, rows, cols);
  return static_cast<int>(hipGetLastError());
}

#ifndef SOFTMAX_NO_MAIN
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

// Checks one kernel against the CPU reference, then times it. Returns false on a wrong result.
static bool run_kernel(const char* name, Launcher launch, const float* d_x, float* d_y,
                       const std::vector<double>& ref, int rows, int cols) {
  const size_t n = static_cast<size_t>(rows) * cols;
  std::vector<float> h_y(n);
  launch(d_x, d_y, rows, cols);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpy(h_y.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost));
  double max_err = 0.0;
  for (size_t i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(h_y[i] - ref[i]));
  if (max_err > 1e-5) {
    fprintf(stderr, "FAILED: %s cols=%d max_abs_err=%g\n", name, cols, max_err);
    return false;
  }

  // Timing with HIP events: warm up, then average over 100 launches.
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  for (int i = 0; i < 10; ++i) launch(d_x, d_y, rows, cols);
  const int iters = 100;
  HIP_CHECK(hipEventRecord(start));
  for (int i = 0; i < iters; ++i) launch(d_x, d_y, rows, cols);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipEventRecord(stop));
  HIP_CHECK(hipEventSynchronize(stop));
  float ms = 0.0f;
  HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
  const double us = 1000.0 * ms / iters;
  // Effective bandwidth counts one read and one write per element, the same rule as the Triton tutorial.
  const double gbps = 2.0 * n * sizeof(float) / (us * 1e-6) / 1e9;
  printf("%-8s %8d %8d %12.2e %10.1f %8.1f\n", name, rows, cols, max_err, us, gbps);
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return true;
}

// Correctness only, no timing: many awkward row lengths, including ones that are not a
// multiple of 4 and one past the register limit (16,385 falls back to the online kernel).
static bool check_odd_sizes() {
  const int rows = 37;
  const int sizes[] = {1, 3, 5, 31, 33, 127, 1023, 1025, 4097, 16383, 16385};
  const char* names[] = {"3-pass", "online", "1-pass"};
  std::mt19937 gen(1);
  std::normal_distribution<float> dist(0.0f, 3.0f);
  for (int cols : sizes) {
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> h_x(n), h_y(n);
    std::vector<double> ref(n);
    for (auto& v : h_x) v = dist(gen);
    softmax_cpu(h_x, ref, rows, cols);
    float *d_x = nullptr, *d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_x, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, n * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), n * sizeof(float), hipMemcpyHostToDevice));
    for (int k = 0; k < 3; ++k) {
      HIP_CHECK(hipMemset(d_y, 0, n * sizeof(float)));
      HIP_CHECK(static_cast<hipError_t>(softmax_launch(k, d_x, d_y, rows, cols)));
      HIP_CHECK(hipMemcpy(h_y.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost));
      double max_err = 0.0;
      for (size_t i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(h_y[i] - ref[i]));
      if (!(max_err <= 1e-5)) {
        fprintf(stderr, "FAILED odd-size check: %s cols=%d max_abs_err=%g\n", names[k], cols, max_err);
        return false;
      }
    }
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
  }
  printf("Odd-size check passed (1 to 16,385 columns, all 3 kernels).\n");
  return true;
}

int main(int argc, char** argv) {
  // 4,096 rows matches the T4 run. The MI300X has a 256 MB Infinity Cache, so pass a larger
  // count (for example ./softmax_hip 32768) to measure memory rather than cache.
  const int rows = (argc > 1) ? atoi(argv[1]) : 4096;
  const int col_sizes[] = {128, 781, 1024, 2049, 4096, 8192, 16384};  // 781 and 2049 test odd lengths
  std::mt19937 gen(0);
  std::normal_distribution<float> dist(0.0f, 3.0f);

  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  printf("GPU: %s\n", prop.name);
  if (!check_odd_sizes()) return 1;
  printf("%-8s %8s %8s %12s %10s %8s\n", "kernel", "rows", "cols", "max_abs_err", "time_us", "GB/s");

  for (int cols : col_sizes) {
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> h_x(n);
    std::vector<double> ref(n);
    for (auto& v : h_x) v = dist(gen);
    softmax_cpu(h_x, ref, rows, cols);

    float *d_x = nullptr, *d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_x, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, n * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), n * sizeof(float), hipMemcpyHostToDevice));

    const bool ok = run_kernel("3-pass", launch_3pass, d_x, d_y, ref, rows, cols) &&
                    run_kernel("online", launch_online, d_x, d_y, ref, rows, cols) &&
                    run_kernel("1-pass", launch_regs, d_x, d_y, ref, rows, cols);
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
    if (!ok) return 1;
  }
  printf("All sizes passed.\n");
  return 0;
}
#endif  // SOFTMAX_NO_MAIN
