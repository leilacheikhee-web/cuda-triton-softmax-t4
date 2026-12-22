"""bench_all.py: times every softmax kernel with the SAME timer, so the comparison is fair.

All five kernels (CUDA 3-pass, CUDA online, CUDA 1-pass, Triton, torch.softmax) are timed with
triton.testing.do_bench, which clears the L2 cache before every launch and reports the median.
The whole sweep runs 5 times; the table shows the median of the 5 runs and their range.

On a Colab T4, with softmax.cu and softmax_triton.py in the same folder:  python bench_all.py
"""
import ctypes
import os
import statistics
import subprocess

import torch
import triton

from softmax_triton import softmax_triton

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "libsoftmax.so")
ROWS = 4096
COLS = (128, 781, 1024, 2049, 4096, 8192, 16384)
RUNS = 5
CUDA_KERNELS = {"cuda_3pass": 0, "cuda_online": 1, "cuda_1pass": 2}


def load_lib() -> ctypes.CDLL:
    subprocess.run(["nvcc", "-O3", "-arch=sm_75", "-shared", "-Xcompiler", "-fPIC",
                    "-DSOFTMAX_NO_MAIN", os.path.join(HERE, "softmax.cu"), "-o", LIB], check=True)
    lib = ctypes.CDLL(LIB)
    lib.softmax_launch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.softmax_launch.restype = ctypes.c_int
    return lib


def make_kernels(lib: ctypes.CDLL):
    def cuda_fn(which: int):
        def run(x: torch.Tensor, y: torch.Tensor) -> None:
            # The kernels launch on the default stream, the same stream do_bench times.
            err = lib.softmax_launch(which, x.data_ptr(), y.data_ptr(), x.shape[0], x.shape[1])
            if err != 0:
                raise RuntimeError(f"CUDA error {err}")
        return run

    kernels = {name: cuda_fn(i) for name, i in CUDA_KERNELS.items()}
    kernels["triton"] = lambda x, y: softmax_triton(x)
    kernels["torch"] = lambda x, y: torch.softmax(x, dim=1)
    return kernels


def main() -> None:
    assert torch.cuda.is_available(), "needs a GPU (Colab: Runtime > Change runtime type > T4 GPU)"
    lib = load_lib()
    kernels = make_kernels(lib)
    print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}  triton {triton.__version__}")
    torch.manual_seed(0)
    inputs = {c: 3.0 * torch.randn(ROWS, c, device="cuda", dtype=torch.float32) for c in COLS}

    # Correctness first, against float64.
    for c, x in inputs.items():
        ref = torch.softmax(x.double(), dim=1)
        for name, fn in kernels.items():
            y = torch.empty_like(x)
            out = fn(x, y)
            got = out if name in ("triton", "torch") else y
            torch.cuda.synchronize()
            err = (got.double() - ref).abs().max().item()
            assert err < 1e-5, f"{name} cols={c} max_abs_err={err}"
    print(f"Correct: all {len(kernels)} kernels at all {len(COLS)} sizes (max abs error < 1e-5)")

    # Timing: RUNS full sweeps, each point the do_bench median with L2 cleared before each launch.
    gbps = {(c, n): [] for c in COLS for n in kernels}
    for _ in range(RUNS):
        for c, x in inputs.items():
            y = torch.empty_like(x)
            nbytes = 2 * x.numel() * x.element_size()  # one read + one write, as in softmax.cu
            for name, fn in kernels.items():
                ms = triton.testing.do_bench(lambda: fn(x, y), return_mode="median")
                gbps[(c, name)].append(nbytes / (ms * 1e-3) / 1e9)

    names = list(kernels)
    print(f"\nGB/s, median of {RUNS} runs [min-max]")
    print(f"{'cols':>6} " + " ".join(f"{n:>18}" for n in names))
    lines = ["cols,kernel,median_gbps,min_gbps,max_gbps"]
    for c in COLS:
        cells = []
        for n in names:
            v = gbps[(c, n)]
            med = statistics.median(v)
            cells.append(f"{med:6.1f} [{min(v):5.1f}-{max(v):5.1f}]")
            lines.append(f"{c},{n},{med:.1f},{min(v):.1f},{max(v):.1f}")
        print(f"{c:>6} " + " ".join(f"{s:>18}" for s in cells))
    with open(os.path.join(HERE, "bench_t4.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
