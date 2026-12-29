"""GPU checks of every kernel against float64. Skipped without a CUDA GPU and nvcc.

On Colab (T4): pip install pytest, then from the repo folder run  python -m pytest -q

To check your own kernel (for example the baseline test), compile it into a shared library that
exports  extern "C" int student_softmax(const float* x, float* y, int rows, int cols)  returning
0 on success, and run with  STUDENT_SO=/path/to/libstudent.so python -m pytest -q -k student
"""
import ctypes
import os
import shutil

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or shutil.which("nvcc") is None:
    pytest.skip("needs a CUDA GPU and nvcc", allow_module_level=True)

from bench_all import CUDA_KERNELS, load_lib, make_kernels  # noqa: E402

ODD_COLS = [1, 3, 5, 31, 33, 127, 128, 781, 1023, 1024, 1025, 2049, 4097, 16383, 16384, 16385]
ATOL = 1e-5


@pytest.fixture(scope="module")
def kernels():
    return make_kernels(load_lib())


# Not tested here: cuda_1pass assumes x and y have the same 16-byte misalignment (see the
# comment in softmax_row_regs). A y view that starts one float past an aligned address would
# make its float4 stores misaligned, which is a sticky CUDA error that ends the process.


def run(name, fn, x):
    y = torch.empty_like(x)
    out = fn(x, y)
    torch.cuda.synchronize()
    return out if name in ("triton", "torch") else y


def max_err(got, x):
    return (got.double() - torch.softmax(x.double(), dim=1)).abs().max().item()


@pytest.mark.parametrize("cols", ODD_COLS)
@pytest.mark.parametrize("name", list(CUDA_KERNELS) + ["triton"])
def test_matches_float64(kernels, name, cols):
    torch.manual_seed(cols)
    x = 3.0 * torch.randn(37, cols, device="cuda")
    assert max_err(run(name, kernels[name], x), x) < ATOL


@pytest.mark.parametrize("name", list(CUDA_KERNELS) + ["triton"])
def test_large_magnitudes(kernels, name):
    x = torch.tensor([[1000.0, 999.0, -1000.0, 0.0]] * 8, device="cuda")
    got = run(name, kernels[name], x)
    assert torch.isfinite(got).all()
    assert max_err(got, x) < ATOL


@pytest.mark.parametrize("name", list(CUDA_KERNELS) + ["triton"])
def test_rows_sum_to_one(kernels, name):
    x = torch.randn(64, 2049, device="cuda")
    got = run(name, kernels[name], x)
    assert (got.double().sum(dim=1) - 1).abs().max().item() < 1e-5


STUDENT_SO = os.environ.get("STUDENT_SO")


@pytest.mark.skipif(not STUDENT_SO, reason="set STUDENT_SO to check your own kernel")
@pytest.mark.parametrize("cols", ODD_COLS)
def test_student(cols):
    lib = ctypes.CDLL(STUDENT_SO)
    lib.student_softmax.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.student_softmax.restype = ctypes.c_int
    torch.manual_seed(cols)
    x = 3.0 * torch.randn(37, cols, device="cuda")
    y = torch.empty_like(x)
    assert lib.student_softmax(x.data_ptr(), y.data_ptr(), 37, cols) == 0
    torch.cuda.synchronize()
    assert max_err(y, x) < ATOL
