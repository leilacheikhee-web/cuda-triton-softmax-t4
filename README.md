# Row softmax in CUDA and Triton on a Tesla T4

The same row-wise softmax written four ways (CUDA 3-pass, CUDA online, CUDA single-pass in registers, Triton), checked against a float64 reference and benchmarked against `torch.softmax` on a free Colab Tesla T4. Every kernel is timed with the same timer, with the L2 cache cleared before each launch, over 5 runs.

**Result:** the single-pass CUDA kernel reads each row once, like Triton, and runs between 2.4% behind and 2.9% ahead of Triton at every row length from 128 to 16,384 columns (211.8 to 230.0 GB/s, up to 72% of the T4's 320 GB/s peak). It is 1.4x to 2.0x faster than my earlier CUDA kernels on rows of 8,192 columns and up, and 35% faster than `torch.softmax` at 16,384 columns. `torch.softmax` is still the fastest at 128, 4,096 and 8,192 columns.

![Effective bandwidth by row length](results/bandwidth_t4.png)

## How it fits together

![Softmax benchmark pipeline](results/softmax_pipeline.svg)

## Files

| File | What it is |
|---|---|
| `softmax.cu` | Three CUDA versions (3-pass, online, single-pass in registers), a CPU float64 check, an odd-length check and CUDA-event timing. Also builds as `libsoftmax.so` with a C entry point |
| `softmax_triton.py` | The Triton kernel, a correctness check against `torch.softmax` in float64, and its own benchmark |
| `bench_all.py` | Times all five kernels with `triton.testing.do_bench` (L2 cleared before every launch), 5 runs, and writes `bench_t4.csv` |
| `plot_results.py` | Draws the chart from `results/bench_t4.csv` |
| `softmax_hip.cpp` | The three kernels ported to AMD ROCm HIP for the MI300X (64-lane wavefronts) |
| `bench_all_amd.py` | The fair benchmark for AMD, with the HIP kernels in place of the CUDA ones |
| `results/bench_t4.txt`, `results/bench_t4.csv` | The fair comparison, the main result |
| `results/cuda_t4.txt` | Raw output of `softmax.cu` on its own (CUDA events, L2 not cleared) |
| `results/triton_t4.txt` | Raw output of `softmax_triton.py` on its own |
| `results/bandwidth_t4.png` | The chart above |

## Run it

On Colab, choose Runtime, Change runtime type, T4 GPU, upload `softmax.cu`, `softmax_triton.py` and `bench_all.py`, then:

```bash
!nvcc -O3 -arch=sm_75 softmax.cu -o softmax && ./softmax
!python bench_all.py
```

## The three CUDA versions

1. **3-pass:** read the row for the max, again for the sum of `exp(x - max)`, and a third time to write. 3 reads per element, 2 `expf` per element.
2. **Online** (Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018): each thread keeps a running max and a running sum, so max and sum come out of one pass. 2 reads per element.
3. **Single-pass in registers:** each thread loads its slice of the row once into a register array `v[ITEMS][4]`, then computes the max, the exponentials and the sum on that copy and writes the result. 1 read per element, 1 `expf` per element.
   - Up to 1,024 columns: **one warp per row**, 8 rows per 256-thread block. The reductions are warp shuffles only, with no shared memory and no `__syncthreads()`.
   - Above 1,024 columns: **one block per row**, 256 threads, with the warp-plus-shared-memory `block_reduce`.
   - Every load and store is `float4` (16 bytes per instruction). A `float4` access needs a 16-byte aligned address, and when the row length is not a multiple of 4 (781, 2,049) most rows do not start on one. So each row is split into a **head** of 0 to 3 floats up to the first aligned address, an aligned **body** of `float4`s, and a **tail** of 0 to 3 floats. This took 781 columns from 205 to 217 GB/s and 2,049 columns from 219 to 233 GB/s in the CUDA-event timing.
   - `ITEMS` is a template parameter, chosen at launch as the smallest size that covers the row, so the array stays in registers. `ptxas` reports no spills (28 to 80 registers per thread). Rows longer than 16,384 columns fall back to the online kernel.
   - An extra check in `softmax.cu` runs all three kernels on 37 rows of 1, 3, 5, 31, 33, 127, 1,023, 1,025, 4,097, 16,383 and 16,385 columns.

## CUDA concept to Triton equivalent

| CUDA (`softmax.cu`) | Triton (`softmax_triton.py`) | Why it matters |
|---|---|---|
| One block per row, `blockIdx.x` | One program per row, `tl.program_id(0)` | Same unit of parallel work |
| One warp per row for short rows, `row_id = blockIdx.x * 8 + threadIdx.x / 32` | No direct knob; Triton keeps one program per row and you pick `num_warps` | Keeps all 32 threads busy on a 128-value row; with the cache cleared both reach about 187 GB/s at 128 columns |
| `float v[ITEMS][4]` held in registers | `x = tl.load(...)`: a block of values the compiler keeps in registers | Each element is read from memory once |
| `ITEMS` as a template parameter | `BLOCK_SIZE: tl.constexpr` | Sizes must be known at compile time to live in registers |
| Launcher picks the smallest `ITEMS` that covers the row | `BLOCK_SIZE = triton.next_power_of_2(n_cols)` | Same rounding up, then masking |
| `if (c < n_cols)` else fill `-INFINITY` | `mask = offs < n_cols`, `other=-float("inf")` | Handles lengths like 781 and 2,049 |
| `float4` loads and stores, with a head and tail so the body is 16-byte aligned | Vectorised loads that the compiler emits on its own, including for masked rows | Fewer, wider memory instructions |
| `warp_max` / `warp_sum` with `__shfl_xor_sync` | `tl.max(x, axis=0)` / `tl.sum(x, axis=0)` | Triton writes the shuffles for you |
| `block_reduce` with `__shared__ float smem[32]` and `__syncthreads()` | Same `tl.max` / `tl.sum`; the compiler adds shared memory when a program spans several warps | Cross-warp reduction |
| 256 threads per block | `num_warps=4`, `8` or `16` | Threads per unit of work |
| `extern "C" softmax_launch` called through `ctypes` | `softmax_kernel[(n_rows,)](...)` | Lets one Python timer measure both |

## AMD MI300X port (built, not yet run)

`softmax_hip.cpp` is the same three kernels in ROCm HIP for the MI300X (CDNA3, `gfx942`), and `bench_all_amd.py` is the same fair benchmark for AMD. Both build cleanly with `hipcc --offload-arch=gfx942` (ROCm 5.7 toolchain) with no register spills (19 to 100 VGPRs per kernel). **They have not run on an MI300X yet, so there are no AMD numbers here.**

```bash
hipcc -O3 --offload-arch=gfx942 softmax_hip.cpp -o softmax_hip && ./softmax_hip 32768
python bench_all_amd.py 32768
```

| CUDA on the T4 | HIP on the MI300X | Triton on both |
|---|---|---|
| Warp of 32 threads | Wavefront of 64 threads (`WAVE = 64`) | `num_warps` counts warps on NVIDIA and 64-wide wavefronts on AMD |
| `__shfl_xor_sync(0xffffffff, v, off)`, 5 steps | `__shfl_xor(v, off)`, 6 steps, no mask | Hidden inside `tl.max` / `tl.sum` |
| One warp per row: 8 rows per 256-thread block | One wavefront per row: 4 rows per 256-thread block | One program per row |
| Shared memory, `__shared__` | LDS (local data share), same `__shared__` keyword | Managed by the compiler |
| Registers per thread | VGPRs per lane | Managed by the compiler |
| `nvcc -arch=sm_75` | `hipcc --offload-arch=gfx942` | Same `softmax_triton.py`, compiled for each GPU |
| 4 MB L2 | 256 MB Infinity Cache, so the AMD run uses 32,768 rows to measure memory, not cache | Same |

## Method

- Hardware: Tesla T4, 15,360 MiB, driver 580.82.07, Google Colab.
- Software: CUDA 13.0 (nvcc V13.0.88), PyTorch 2.14.1+cu130, Triton 3.8.0.
- Input: 4,096 rows of float32, normal values with standard deviation 3, row lengths 128 to 16,384 (781 and 2,049 test lengths that are not a power of two or a multiple of 4).
- Correctness: maximum absolute error against a float64 reference, limit 1e-5. Every kernel passed at every size.
- Main timing (`bench_all.py`): `triton.testing.do_bench`, which clears the L2 cache before each launch and returns the median, for all five kernels. The CUDA kernels are called through `ctypes` on the same default stream. The whole sweep ran 5 times; the table shows the median of the 5 runs, and the run-to-run range was under 2.2% for every point.
- Bandwidth counts one read and one write per element, as in the Triton fused softmax tutorial, so kernels that read more than once are penalised by their own time.

## Results (GB/s, same timer, L2 cleared, median of 5 runs)

| Columns | CUDA 3-pass | CUDA online | CUDA 1-pass | Triton | torch.softmax |
|---|---|---|---|---|---|
| 128 | 93.4 | 76.7 | 187.5 | 186.2 | 204.8 |
| 781 | 164.5 | 161.5 | 211.8 | 216.9 | 184.4 |
| 1,024 | 226.1 | 215.6 | 224.1 | 227.6 | 212.2 |
| 2,049 | 200.6 | 194.6 | 223.4 | 217.2 | 207.3 |
| 4,096 | 191.0 | 175.7 | 229.3 | 228.8 | 241.9 |
| 8,192 | 121.1 | 159.3 | 230.0 | 228.3 | 236.6 |
| 16,384 | 117.1 | 154.2 | 228.7 | 229.4 | 169.0 |

## What the fair timer changed

- **The 128-column number was the cache.** With CUDA events and no L2 clearing, my 1-pass kernel showed 286 to 324 GB/s at 128 columns, above anything else. That whole problem is 4 MB, the size of the T4's L2 cache. With L2 cleared it is 187.5 GB/s, level with Triton (186.2) and behind `torch.softmax` (204.8).
- **Triton at 128 columns** goes from 94 GB/s in its own script to 186 GB/s here. Its own script uses the same `do_bench` but reports the mean instead of the median, and runs each size once. I have not found why the gap is this large, so treat the 128-column Triton number in `results/triton_t4.txt` with care.
- **The 3-pass kernel looks strong at 1,024 columns** (226 GB/s). Most likely its second and third reads of each 4 KB row come from L2, not from memory. From 8,192 columns up those re-reads cost real memory traffic and it falls to 117 to 121 GB/s.

## Where it still loses

- **781 columns:** 2.4% behind Triton (211.8 against 216.9 GB/s), down from 6% before the aligned `float4` change.
- **1,024 columns:** 1.5% behind Triton.
- **128, 4,096 and 8,192 columns:** `torch.softmax` is 9%, 5.5% and 3% faster.
- **Very long rows** fall back to the online kernel above 16,384 columns.

## Next

1. Find what `torch.softmax` does differently at 128 and 4,096 columns, using Nsight Compute on the T4.
2. Run `softmax_hip.cpp` and `bench_all_amd.py` on an MI300X and compare the two architectures.

## Related

- [The Darija tokenizer tax](https://github.com/leilacheikhee-web/darija-tokenizer-tax): how many more tokens Moroccan Darija costs than English on 11 LLM tokenizers, and a Darija-aware tokenizer that closes most of the gap.

## Tests

```bash
python -m pytest -q
```

- `tests/test_split_model.py` runs anywhere: it checks, in NumPy, that the head/body/tail split covers every row once with an aligned body for all four misalignments, and that the online max-and-sum recurrence matches a float64 softmax. It tests the algorithms, not the kernels.
- `tests/test_kernels_gpu.py` needs a CUDA GPU and `nvcc` (Colab T4) and is skipped otherwise. It checks all three CUDA kernels and the Triton kernel against float64 at 16 row lengths from 1 to 16,385, on inputs up to 1,000 in size, and that rows sum to 1.
- To check a kernel of your own, export `extern "C" int student_softmax(const float* x, float* y, int rows, int cols)` from a shared library and run `STUDENT_SO=./libstudent.so python -m pytest -q -k student`.
- Known limitation, not tested: `cuda_1pass` assumes `x` and `y` share the same 16-byte misalignment, which holds for separate `cudaMalloc` or PyTorch allocations but not for a `y` view offset by one float.
