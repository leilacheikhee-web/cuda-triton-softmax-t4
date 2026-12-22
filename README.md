# Row softmax in CUDA and Triton on a Tesla T4

The same row-wise softmax written three ways (CUDA 3-pass, CUDA online, Triton), checked against a float64 reference and benchmarked against `torch.softmax` on a free Colab Tesla T4.

**Result:** the Triton kernel holds about 229 GB/s (about 71% of the T4's 320 GB/s peak) from 781 columns up, and beats `torch.softmax` at 781, 1,024 and 16,384 columns. My two CUDA kernels are correct but slower everywhere: the best reaches 174 GB/s.

![Effective bandwidth by row length](results/bandwidth_t4.png)

## Files

| File | What it is |
|---|---|
| `softmax.cu` | Two CUDA kernels (3-pass and online softmax), a CPU float64 check and CUDA-event timing |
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

## How the kernels work

| Idea | CUDA (`softmax.cu`) | Triton (`softmax_triton.py`) |
|---|---|---|
| One unit of work per row | One thread block, `blockIdx.x` | One program, `tl.program_id(0)` |
| Work inside the row | 256 threads, loop with stride `blockDim.x` | `tl.arange(0, BLOCK_SIZE)`, spread over `num_warps` by the compiler |
| Row max and sum | Warp shuffles plus shared memory, written by hand in `block_reduce` | `tl.max` and `tl.sum` |
| Rows that are not a power of two | Loop bound `i < n_cols` | `mask = offs < n_cols` |
| Global memory reads per element | 3 (3-pass) or 2 (online) | 1: the row is loaded once into registers |

The online kernel follows Milakov and Gimelshein, "Online normalizer calculation for softmax" (2018): each thread keeps a running max and a running sum, so max and sum come out of one pass.

## Method

- Hardware: Tesla T4, 15,360 MiB, driver 580.82.07, Google Colab.
- Software: CUDA 13.0 (nvcc V13.0.88), PyTorch 2.14.1+cu130, Triton 3.8.0.
- Input: 4,096 rows of float32, normal values with standard deviation 3, row lengths 128 to 16,384 (781 tests a length that is not a power of two).
- Correctness: maximum absolute error against a float64 reference, limit 1e-5. Every kernel passed at every size, with errors of at most 3.1e-7.
- Timing: CUDA events over 100 launches after 10 warm-up launches; Triton and PyTorch with `triton.testing.do_bench`.
- Bandwidth counts one read and one write per element, as in the Triton fused softmax tutorial, so kernels that read more than once are penalised by their own time.

## Results (GB/s)

| Columns | CUDA 3-pass | CUDA online | Triton | torch.softmax |
|---|---|---|---|---|
| 128 | 59.2 | 44.6 | 105.0 | 190.9 |
| 781 | 131.7 | 128.5 | 219.6 | 183.3 |
| 1,024 | 169.6 | 141.5 | 227.2 | 211.4 |
| 4,096 | 143.8 | 173.9 | 228.8 | 241.4 |
| 8,192 | 120.9 | 159.3 | 228.1 | 235.1 |
| 16,384 | 114.2 | 154.3 | 229.1 | 168.0 |

## Where my kernels lose

- **Both CUDA kernels lose to Triton at every size.** The Triton kernel reads each row once into registers; mine read it 2 or 3 times from global memory.
- **The online kernel only pays off on long rows.** It beats the 3-pass kernel by 21% to 35% from 4,096 columns up, because it saves one full read. On rows of 1,024 or fewer it is slower: each element costs an extra `expf` and every shuffle moves two values.
- **Short rows are bad for everyone but PyTorch.** At 128 columns Triton reaches 105 GB/s against 191 for `torch.softmax`. One program per row with 4 warps leaves most threads idle on a 128-value row; PyTorch's kernel handles short rows better.
- **Triton trails PyTorch by 2% to 5% at 4,096 and 8,192 columns**, and beats it by 36% at 16,384, where PyTorch drops to 168 GB/s.
- These are single runs; I have not measured run-to-run spread yet.

## Next

1. CUDA v3: keep the row in shared memory or registers so each element is read once, then compare with Triton.
2. Pack several short rows into one block or program for row lengths of 1,024 or fewer.
3. Rerun the same kernels on an AMD MI300X with ROCm and compare the two architectures.
