"""The ULP harness, `numpy_sr.testing`, and what it stands on: the comparator,
the oracle and the float ranges the sweeps cover."""

import functools
import math

import numpy as np
import numpy_sr as sr
import pytest
from numpy_sr import utils
from numpy_sr.testing import assert_bits, assert_ulp, ulp_error
from numpy_sr.testing.record import Record
from pytest import mark

pytestmark = mark.core


def scored(sin, x, error) -> Record:
    """`sin`'s record of the float32 `x` with the errors `error`: the
    reference is the result itself, so an element's error is its residual."""
    x = np.asarray(x, np.float32)
    ref = sin(x, accuracy=sr.Accuracy.High), np.asarray(error, np.float64)
    record = Record(sin, (x,), (ref,), 1.0, accuracy=sr.Accuracy.High, label="test_x")
    record.score()
    return record


@pytest.fixture(scope="module")
def npsr():
    """An NPSR target: which one makes no difference here."""
    for target in sr.targets.values():
        if target.IS_SUPPORTED and not (target.IS_ORACLE or target.IS_REFERENCE):
            return target
    pytest.skip("no NPSR target on this CPU")


@mark.parametrize("dtype", [np.float32, np.float64])
def test_ulp_error(dtype):
    """The floats from the reference to the result, across zero too; a
    mismatch of nan or inf scores inf."""
    one, inf, nan = dtype(1), math.inf, math.nan
    big, tiny = np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal
    rows = [
        (np.nextafter(one, dtype(2)), one, 1),
        (np.nextafter(one, dtype(0)), one, -1),
        (tiny, -tiny, 2),
        (nan, nan, 0),
        (inf, inf, 0),
        (nan, one, inf),
        (one, nan, inf),
        (inf, big, inf),
        (inf, -inf, inf),
    ]
    got, ref, want = np.array(rows, np.float64).T
    error = sr.ulp_error(got.astype(dtype), ref.astype(dtype))
    assert error.tolist() == want.tolist()


def test_ulp_error_ref():
    """A reference wider than the result is refused, not rounded to it."""
    narrow, wide = np.array([1.5], np.float32), np.array([1.5], np.float64)
    assert ulp_error(wide, narrow) == 0
    with pytest.raises(TypeError, match="safe"):
        ulp_error(narrow, wide)


def test_assert_bits():
    """The first mismatch is shown, whatever the shape of the arrays."""
    got = np.zeros((2, 3), np.float32)
    want = got.copy()
    want[1, 2] = 1
    with pytest.raises(AssertionError, match=r"1/6 bit mismatches.* want .*1\.0"):
        assert_bits(got, want, got, "op")


@mark.parametrize("dtype", [np.float32, np.float64])
def test_binades(dtype):
    """No float is left out, from +0 to the largest."""
    lo, hi = utils.bits(np.array(utils.binades(dtype, subnormals=True))).T
    assert (lo[0], hi[-1]) == (0, utils.bits(np.finfo(dtype).max))
    assert (lo[1:] == hi[:-1] + 1).all()


def test_float_range():
    """Every float of a binade, both ends included."""
    x = utils.float_range(np.float32, 1.0, 2.0)
    assert (x[0], x[-1], x.size) == (1.0, 2.0, 2**23 + 1)


class TestUlp:
    operation = "sin"

    def test_oracle(self, oracle):
        """The float32 residual is how far `ref` is from the float64 result."""
        x = np.linspace(0.6, 1.5, 64, dtype=np.float32)
        ref, residual = oracle.sin(x)
        exact, _ = oracle.sin(x.astype(np.float64))
        ulp = 2.0**-24  # of a result in [0.5, 1)
        assert np.allclose(residual, (ref - exact) / ulp, rtol=0, atol=1e-6)

    def test_assert_ulp(self, npsr, oracle):
        """An element over the bound or outside the limits fails; a block with
        no elements is an error, and so is one that isn't 1-D."""
        check = functools.partial(
            assert_ulp, npsr.sin, maxulp=1.0, accuracy=sr.Accuracy.High
        )
        x = np.array([1.0, 1.5], np.float32)
        ref, residual = oracle.sin(x)
        check(x, (ref, residual), limits=(-1, 1))
        with pytest.raises(AssertionError, match="1/2 over"):
            check(x, (ref, residual + np.array([0, 3])))
        with pytest.raises(AssertionError, match="1/2 outside the limits"):
            check(x, (ref, residual), limits=(-0.9, 0.9))
        with pytest.raises(ValueError, match="no elements"):
            check(x[:0], (ref[:0], residual[:0]))
        with pytest.raises(ValueError, match="1-D"):
            check(x.reshape(1, 2), (ref, residual))

    def test_cap(self, npsr):
        """A block over the cap keeps its worst elements, worst first."""
        x = np.arange(1, 2001)
        record = scored(npsr.sin, x, x / 4000)
        assert record.worst
        assert record.worst.args[0].tolist() == x[::-1][: record.cap].tolist()

    def test_flags_kept(self, npsr):
        """A flag raised before the call survives it; `test_fp_errors` can't
        tell, as it starts from cleared flags."""
        inf, one = np.array([[np.inf], [1.0]], np.float32)
        with sr.FPEnv() as f:
            npsr.sin(inf)  # raises INVALID
            npsr.sin(one)
        assert f.errors == sr.FPEnv.INVALID

    def test_over_repeats(self, npsr):
        """A failure lists each input over the bound once, however often it
        was passed."""
        record = scored(npsr.sin, [1.0] * 20 + [2.0], [3.0] * 20 + [0.1])
        with pytest.raises(AssertionError, match="20/21 over") as failure:
            record.check()
        assert str(failure.value).count("  x=") == 1
