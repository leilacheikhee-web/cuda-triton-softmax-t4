# Row softmax in CUDA and Triton on a Tesla T4

The same row-wise softmax written four ways (CUDA 3-pass, CUDA online, CUDA single-pass in registers, Triton), checked against a float64 reference and benchmarked against `torch.softmax` on a free Colab Tesla T4.

**Result:** the single-pass CUDA kernel reads each row once, like Triton, and now matches it. From 1,024 columns up it runs at 218 to 236 GB/s (68% to 74% of the T4's 320 GB/s peak), level with or slightly ahead of Triton at every size and 37% faster than `torch.softmax` at 16,384 columns. On rows of 4,096 columns and up it is 1.4x to 2.1x faster than my earlier CUDA kernels.

![Effective bandwidth by row length](results/bandwidth_t4.png)

## Files

| File | What it is |
|---|---|
| `softmax.cu` | Three CUDA versions (3-pass, online, single-pass in registers), a CPU float64 check and CUDA-event timing |
| `softmax_triton.py` | The Triton kernel, a correctness check against `torch.softmax` in float64, and a benchmark with `triton.testing.do_bench` |
| `results/cuda_t4.txt` | Raw output of `softmax.cu` on the T4 |
| `results/triton_t4.txt` | Raw output of `softmax_triton.py` on the T4 |
| `results/bandwidth_t4.png` | The chart above |

## Run it

On Colab, choose Runtime, Change runtime type, T4 GPU, upload both files, then:

```bash
!nvcc -O3 -arch=sm_75 softmax.cu -o softmax && ./softmax
!python softmax_triton.py
```

## The three CUDA versions

1. **3-pass:** read the row for the max, again for the sum of `exp(x - max)`, and a third time to write. 3 reads per element, 2 `expf` per element.
2. **Online** (Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018): each thread keeps a running max and a running sum, so max and sum come out of one pass. 2 reads per element.
3. **Single-pass in registers:** each thread loads its slice of the row once into a register array `v[ITEMS][VEC]`, then computes the max, the exponentials and the sum on that copy and writes the result. 1 read per element, 1 `expf` per element. Two shapes:
   - Up to 1,024 columns: **one warp per row**, 8 rows per 256-thread block. The reductions are warp shuffles only, with no shared memory and no `__syncthreads()`.
   - Above 1,024 columns: **one block per row**, 256 threads, with the warp-plus-shared-memory `block_reduce`.
   - When the row length is a multiple of 4 it loads and stores with `float4` (16 bytes per instruction); otherwise it falls back to 4-byte loads.
   - `ITEMS` is a template parameter, chosen at launch as the smallest size that covers the row, so the array stays in registers. `ptxas` reports no spills for any instance (22 to 90 registers per thread for the instances used here).

## CUDA concept to Triton equivalent

| CUDA (`softmax.cu`) | Triton (`softmax_triton.py`) | Why it matters |
|---|---|---|
| One block per row, `blockIdx.x` | One program per row, `tl.program_id(0)` | Same unit of parallel work |
| One warp per row for short rows, `row_id = blockIdx.x * 8 + threadIdx.x / 32` | No direct knob; Triton keeps one program per row and you pick `num_warps` | This is why my kernel wins at 128 columns and Triton does not |
| `float v[ITEMS][VEC]` held in registers | `x = tl.load(...)`: a block of values the compiler keeps in registers | Each element is read from memory once |
| `ITEMS` as a template parameter | `BLOCK_SIZE: tl.constexpr` | Sizes must be known at compile time to live in registers |
| Launcher picks the smallest `ITEMS` that covers the row | `BLOCK_SIZE = triton.next_power_of_2(n_cols)` | Same rounding up, then masking |
| `if (c < n_cols)` else fill `-INFINITY` | `mask = offs < n_cols`, `other=-float("inf")` | Handles lengths like 781 and 2,049 |
| `float4` loads and stores | Vectorised loads that the compiler emits on its own | Fewer, wider memory instructions |
| `warp_max` / `warp_sum` with `__shfl_xor_sync` | `tl.max(x, axis=0)` / `tl.sum(x, axis=0)` | Triton writes the shuffles for you |
| `block_reduce` with `__shared__ float smem[32]` and `__syncthreads()` | Same `tl.max` / `tl.sum`; the compiler adds shared memory when a program spans several warps | Cross-warp reduction |
| 256 threads per block | `num_warps=4`, `8` or `16` | Threads per unit of work |

## Method

- Hardware: Tesla T4, 15,360 MiB, driver 580.82.07, Google Colab.
- Software: CUDA 13.0 (nvcc V13.0.88), PyTorch 2.14.1+cu130, Triton 3.8.0.
- Input: 4,096 rows of float32, normal values with standard deviation 3, row lengths 128 to 16,384 (781 and 2,049 test lengths that are not a power of two or a multiple of 4).
- Correctness: maximum absolute error against a float64 reference, limit 1e-5. Every kernel passed at every size, with errors of at most 4.8e-7.
- Timing: CUDA events over 100 launches after 10 warm-up launches; Triton and PyTorch with `triton.testing.do_bench`.
- Bandwidth counts one read and one write per element, as in the Triton fused softmax tutorial, so kernels that read more than once are penalised by their own time.

## Results (GB/s)

| Columns | CUDA 3-pass | CUDA online | CUDA 1-pass | Triton | torch.softmax |
|---|---|---|---|---|---|
| 128 | 46.4 | 34.8 | 286.3* | 94.3 | 180.3 |
| 781 | 129.5 | 124.1 | 205.1 | 219.2 | 183.2 |
| 1,024 | 149.2 | 122.0 | 227.2 | 227.5 | 211.6 |
| 2,049 | 157.6 | 142.4 | 218.7 | 217.5 | 207.7 |
| 4,096 | 136.9 | 164.0 | 235.7 | 229.5 | 242.2 |
| 8,192 | 110.2 | 159.1 | 230.4 | 228.8 | 237.6 |
| 16,384 | 112.9 | 154.0 | 231.1 | 229.8 | 168.0 |

\* At 128 columns the whole problem is 4 MB, the size of the T4's L2 cache. My CUDA timing loop does not clear L2 between launches and `do_bench` does, so this number is not a fair comparison.

## Where it still loses, and what is not proven

- **781 columns:** 6% behind Triton (205 against 219 GB/s). 781 is not a multiple of 4, so my kernel falls back to 4-byte loads.
- **4,096 and 8,192 columns:** 2% to 3% behind `torch.softmax`.
- **128 columns:** the warp-per-row design is the right idea (Triton's one-program-per-row leaves most of its 4 warps idle on 128 values), but the timing gap is mixed with the L2 effect above, so I do not claim a number.
- **Very long rows:** the register kernel covers up to 16,384 columns with `float4` and 4,096 columns without; longer rows fall back to the online kernel.
- **Two timers:** CUDA events and `do_bench` are close but not identical methods. These are single runs; I have not measured run-to-run spread yet.

## Next

1. Time every kernel with the same harness (`do_bench` through a PyTorch extension) and flush L2 for the CUDA timings, then report spread over several runs.
2. Vectorise the odd-length case by handling the tail separately.
3. Rerun the same kernels on an AMD MI300X with ROCm and compare the two architectures.
