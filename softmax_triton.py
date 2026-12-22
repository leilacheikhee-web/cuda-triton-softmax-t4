"""softmax_triton.py: row-wise softmax in Triton, checked and benchmarked against torch.softmax.

On a Colab T4 (Runtime > Change runtime type > T4 GPU):  python softmax_triton.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, x_row_stride, y_row_stride, BLOCK_SIZE: tl.constexpr):
    # One program per row, like one CUDA thread block per row in softmax.cu.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols  # handles row lengths that are not a power of two
    x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)  # Triton builds the warp shuffles and shared memory reduction
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(y_ptr + row * y_row_stride + offs, num / den, mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    num_warps = 4 if block <= 2048 else (8 if block <= 8192 else 16)
    y = torch.empty_like(x)
    softmax_kernel[(n_rows,)](x, y, n_cols, x.stride(0), y.stride(0), BLOCK_SIZE=block, num_warps=num_warps)
    return y


def check(device: str, shapes) -> None:
    torch.manual_seed(0)
    for rows, cols in shapes:
        x = 3.0 * torch.randn(rows, cols, device=device, dtype=torch.float32)
        y = softmax_triton(x)
        ref = torch.softmax(x.double(), dim=1).float()
        err = (y - ref).abs().max().item()
        assert err < 1e-5, f"rows={rows} cols={cols} max_abs_err={err}"
        print(f"ok  rows={rows:5d} cols={cols:6d} max_abs_err={err:.2e}")


def bench(rows: int = 4096, col_sizes=(128, 781, 1024, 2049, 4096, 8192, 16384)) -> None:
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"{'cols':>8} {'triton_us':>10} {'torch_us':>10} {'triton_GB/s':>12} {'torch_GB/s':>11}")
    for cols in col_sizes:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        t_ms = triton.testing.do_bench(lambda: softmax_triton(x))
        p_ms = triton.testing.do_bench(lambda: torch.softmax(x, dim=1))
        nbytes = 2 * x.numel() * x.element_size()  # one read + one write, same rule as softmax.cu
        print(f"{cols:>8} {t_ms * 1e3:>10.1f} {p_ms * 1e3:>10.1f} "
              f"{nbytes / (t_ms * 1e-3) / 1e9:>12.1f} {nbytes / (p_ms * 1e-3) / 1e9:>11.1f}")


if __name__ == "__main__":
    if torch.cuda.is_available():
        check("cuda", [(4096, c) for c in (128, 781, 1024, 2049, 4096, 8192, 16384)])
        bench()
    else:
        # No GPU: run Triton's interpreter on the CPU (set TRITON_INTERPRET=1 before running).
        check("cpu", [(8, 128), (8, 781), (4, 1024), (2, 4096)])
