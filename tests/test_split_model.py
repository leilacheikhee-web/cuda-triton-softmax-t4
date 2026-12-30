"""CPU checks of the two ideas softmax.cu is built on. These run anywhere and test the
algorithms in NumPy, not the CUDA kernels themselves (those are in test_kernels_gpu.py)."""
import numpy as np
import pytest


def split(mis: int, n_cols: int):
    """Python copy of the head/body/tail split in softmax_row_regs (softmax.cu)."""
    head = min((4 - mis) & 3, n_cols)
    n_vec = (n_cols - head) >> 2
    tail_start = head + 4 * n_vec
    return head, n_vec, n_cols - tail_start


@pytest.mark.parametrize("mis", range(4))
@pytest.mark.parametrize("n_cols", list(range(0, 70)) + [781, 1024, 2049, 16383, 16385])
def test_split_covers_row_once(mis, n_cols):
    head, n_vec, tail = split(mis, n_cols)
    assert head + 4 * n_vec + tail == n_cols
    assert 0 <= head <= 3 and 0 <= tail <= 3
    if n_vec:
        # the first float4 starts on a 16-byte boundary
        assert (mis + head) % 4 == 0


def online_softmax(row: np.ndarray) -> np.ndarray:
    """The running max and running sum recurrence (Milakov and Gimelshein, 2018)."""
    m, s = -np.inf, 0.0
    for v in row:
        m_new = max(m, v)
        s = s * np.exp(m - m_new) + np.exp(v - m_new)
        m = m_new
    return np.exp(row - m) / s


def reference(row: np.ndarray) -> np.ndarray:
    z = np.exp(row - row.max())
    return z / z.sum()


@pytest.mark.parametrize("n", [1, 3, 31, 33, 781, 2049])
def test_online_matches_reference(n):
    rng = np.random.default_rng(n)
    row = 3.0 * rng.standard_normal(n)
    np.testing.assert_allclose(online_softmax(row), reference(row), rtol=1e-12, atol=1e-15)


def test_large_values_do_not_overflow():
    row = np.array([1000.0, 999.0, -1000.0])
    out = online_softmax(row)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out.sum(), 1.0)
