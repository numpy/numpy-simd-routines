"""Fractional-ULP error vs the exact value; correct rounding scores ~0.5.

``ulp.cpp`` maps each float to an integer key that orders like the float
(sign and magnitude to two's complement). Then:

.. code-block:: text

   error = key(computed) - key(ref) + residual
         = (computed - ref) + (ref - exact)
         = computed - exact          (in ULP)

The keys count floats, so this holds within a binade. Across a power of two the
floats above are twice as wide as the ones below, and the score is then a
count of floats, not the distance in ULP of the exact value.

Special cases: NaN against NaN and inf against the same inf score 0. Any
other mismatch of NaN or inf scores ``+inf``. f32 lanes are widened to f64 for
the arithmetic. The comparator is itself compiled per target and runs on the
best one the CPU supports.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy_sr as sr
from numpy_sr.testing.record import Record


def ulp_error(computed: Any, ref: Any) -> np.ndarray:
    """Signed fractional-ULP error.

    :param computed: the result to score.
    :param ref: the oracle's ``(ref, residual)`` tuple, or a plain array
        (residual 0) for comparisons that aren't against MPFR.
    """
    ref, residual = ref if isinstance(ref, tuple) and len(ref) == 2 else (ref, 0.0)
    a = np.asarray(computed)
    # sr.ulp_error is dtype-exact (SafeArg); only layout is its problem.
    a, b = np.broadcast_arrays(
        a, np.asarray(ref).astype(a.dtype, casting="safe", copy=False)
    )
    res = np.broadcast_to(np.asarray(residual, dtype=np.float64), a.shape)
    return sr.ulp_error(a, b, res if res.any() else None)


def assert_bits(got: np.ndarray, want: np.ndarray, x: np.ndarray, msg: str):
    """Fail unless `got` and `want` are bit-for-bit identical.

    :param got: the result.
    :param want: the expected result.
    :param x: the input, or a tuple with one array per argument; shown for the
        first mismatch.
    :param msg: prefix of the failure message.
    """
    __tracebackhide__ = True
    if np.shape(got) != np.shape(want):
        raise ValueError(f"shapes differ: {np.shape(got)} vs {np.shape(want)}")
    if np.asarray(got).dtype != np.asarray(want).dtype:
        raise ValueError(
            f"dtypes differ: {np.asarray(got).dtype} vs {np.asarray(want).dtype}"
        )
    bad = sr.utils.bits(got) != sr.utils.bits(want)
    if not bad.size:
        raise ValueError("no elements to compare")
    if bad.any():
        i = np.unravel_index(np.argmax(bad), bad.shape)
        xs = ", ".join(
            f"{v[i]!r} (0x{int(sr.utils.bits(v)[i]):x})"
            for v in (x if isinstance(x, tuple) else (x,))
        )
        raise AssertionError(
            f"{msg}: {int(bad.sum())}/{bad.size} bit mismatches; first at "
            f"x={xs} "
            f"got {got[i]!r} want {want[i]!r}"
        )


def assert_ulp(
    func: Callable[..., Any],
    args: np.ndarray | tuple[np.ndarray, ...],
    ref: tuple[np.ndarray, np.ndarray] | tuple[tuple[np.ndarray, np.ndarray], ...],
    maxulp: float,
    *,
    accuracy: sr.Accuracy,
    limits: tuple[Any, ...] | None = None,
) -> Any:
    """Call ``func(*args, accuracy=accuracy)``, score the result against
    `ref`, record it, and fail if an element is over `maxulp` or outside
    `limits`. A reference target is recorded, not asserted.

    :param func: an op of a target, ``target.sin``.
    :param args: the input, or a tuple with one array per argument.
    :param ref: the oracle's ``(ref, residual)`` tuple; for an op of several
        outputs, a tuple with one per output.
    :param maxulp: the bound, in ULP.
    :param accuracy: the accuracy passed to `func`.
    :param limits: ``(lo, hi)`` the result must stay within; for an op of
        several outputs, a tuple with one per output, None for an output
        free of it.
    :returns: the result of `func`.
    """
    __tracebackhide__ = True
    # local: importing numpy_sr must not need pytest
    from numpy_sr.testing.plugin import Plugin

    state = Plugin.state()
    args = args if isinstance(args, tuple) else (args,)
    single = not isinstance(ref[0], tuple)
    refs = cast("tuple[tuple[np.ndarray, np.ndarray], ...]", (ref,) if single else ref)
    limits = (limits,) if single and limits is not None else limits
    record = Record(
        func=func,
        args=args,
        ref=refs,
        maxulp=maxulp,
        accuracy=accuracy,
        limits=limits,
        label=state.label if state else "",
    )
    got = record.score()
    if state is not None:
        state.sink(record)
    if state is None or not record.target.IS_REFERENCE:
        record.check()
    return got
