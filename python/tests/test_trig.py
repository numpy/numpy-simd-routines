"""Trigonometric accuracy, IEEE specials, math identities and fenv discipline.

Bounds
------

========  ========  ============  ===============
Accuracy  float32   float64, FMA  float64, no FMA
========  ========  ============  ===============
High      0.6 ULP   0.54 ULP      0.58 ULP
Low       2 ULP     2.06 ULP      2.39 ULP
========  ========  ============  ===============

Every scored NPSR result must also stay within ``[-1, 1]``, and ``|sin(x)|``
within ``|x|``. The bound alone allows a result one float past these limits
when the true value is just inside: it scores about 1 ULP, inside the Low
bounds.

The hard inputs
---------------

There are too many inputs to sweep, so the tests aim at the ones where the
kernel is most likely to be wrong:

- ``test_random``: random inputs, log-uniform so every binade
  gets the same share, split into 8 binade groups. A new seed on every run.
- ``test_argred``: per binade, the float closest to a grid in
  each of 4 equal slices, computed exactly by ``python/argred.py`` with
  a 1300-bit π, with its ±2 ULP neighbors and both signs. The grids
  are kπ and (k+½)π, the zeros of sin and cos, where argument reduction
  loses the most bits, and the seams where the kernel picks a different
  branch or table entry: the same two grids for the other op, since Low and
  float32 High round x/π, (k+½)π/16 for the float64 High π/16 reduction,
  and the centres and seams of the Extended table, kπ/128 and (k+½)π/128
  for float32, kπ/256 and (k+½)π/256 for float64. ``test_argred.py``
  checks them against the published worst case (Muller) and brute force at
  low precisions.
- ``test_reduction`` (``slow``, float64): every zero and every
  extremum of the op below 2**25, which covers the fast paths (sin and High
  cos switch to Extended at 2**24, Low cos at about 2**24.65), rounded, with
  its ±1 ULP neighbors and both signs. At the extrema the true value rounds
  to ±1, so that is where a result can land past it. The same for every
  (k+½)π/16 seam below 2**21.
- ``test_argred_dense`` (``slow``, float64): ``test_argred`` with 64 slices
  per binade instead of 4.
- ``test_cutover`` (float64): floats spread across the inputs where a kernel
  switches path: where Low cos stops answering 1, the first extremum of each
  op, where the result is a few ULP under 1, and where Extended takes over,
  a period on each side. Also the ±2 ULP neighbors of each of them, of every
  power of two, where Extended moves to its next table row, and of the
  largest float. Both signs.
- ``test_worst_adaptive``: starts from the ``argred`` cases plus
  random ones and hill-climbs: score against the oracle, keep the worst 512, probe
  ±3 ULP around them and add fresh random inputs, 128 rounds. The winners are
  then checked with their ±2 ULP neighbors and both signs.
- ``test_basic``: named angles (π/6, π/4, ..., 2π), the smallest normal and
  subnormal, 10000 and 2**24 (where float32 and float64 switch to Extended),
  the three inputs where Low float32 sin rounded above 1 before the 10000
  cutover, their ±2 ULP neighbors and both signs.

Both dtypes: bit-exact
----------------------

- ``test_parity``: ``f(-x) == -f(x)`` for odd ops (sin) and ``f(-x) == f(x)``
  for even ones (cos).
- ``test_tiny``: ±0, subnormals and anything below half an ULP of π/2 give
  ``f(x) == x`` for odd ops and ``f(x) == 1`` for even ones.
- ``test_special``: inf, qNaN and sNaN all give a quiet NaN, and ±0 and
  subnormals in the same vectors still pass the ``test_tiny`` identity.
- ``test_context``: each result depends on its input alone: the same bits when
  the element is computed by itself, in a block at any lane or next to any
  neighbor, with tiny, fast-path, Extended and special inputs mixed.
- ``test_fp_errors``: across normals, zeros, subnormals, NaNs, inf and a mix
  of them, the only flag raised is ``INVALID``, and only when there is an inf
  or an sNaN in the input.
"""

import functools
import math
from itertools import product
from typing import Any, ClassVar

import numpy as np
import numpy_sr as sr
from numpy_sr import utils
from numpy_sr.testing import assert_bits, assert_ulp, ulp_error
from pytest import fixture, mark, param, skip


class Trig:
    """The tests of every trigonometric op; a subclass per op states what
    differs."""

    operation: str

    # What a test works with, set per test by `_tools` from the fixtures of
    # the same names.
    rand: utils.Rand
    oracle: Any
    targets: list
    accuracies: list

    # (with FMA, without), as the comment of Trig in npsr/trig/inl.h states them
    BOUNDS: ClassVar[dict] = {
        sr.Accuracy.High: {np.float32: (0.6, 0.6), np.float64: (0.54, 0.58)},
        sr.Accuracy.Low: {np.float32: (2.0, 2.0), np.float64: (2.06, 2.39)},
    }
    # Every grid point is tested up to this binade, the fast paths' range: sin
    # and High cos switch to Extended at 2**24, Low cos at 0x1.921fb22p+24.
    FAST_EMAX = 25
    # The pi/16 seams have 16 times the points: as many up to this binade.
    SEAM_EMAX = 21
    # Where a float64 kernel switches path, and how far on each side to sample.
    # Low cos answers 1 up to the first and stays a few ULP under 1 well past
    # it. Low rounds x/pi, which changes at the first extremum of sin and of
    # cos, where the result is a few ULP under 1 too. Low cos goes Extended past
    # 2**23 without FMA and past the last with it, sin and High cos past 2**24;
    # a period there covers every phase.
    CUTOVERS = (
        (float.fromhex("0x1.6a09e667f3bccp-27"), 2.0**-20),
        (math.pi / 2, 2.0**-20),
        (math.pi, 2.0**-20),
        (2.0**23, math.tau),
        (2.0**24, math.tau),
        (float.fromhex("0x1.921fb2200366fp+24"), math.tau),
    )
    # Floats spread across each cutover.
    CUTOVER_POINTS = 2**16
    # Hard for every op: Low and f32 High round x/pi, so each op's zeros are the
    # other's seams; f64 High reduces by pi/16; then the Extended tables.
    SEAMS: ClassVar[dict] = {
        np.float32: (
            sr.argred.Grid.PI,
            sr.argred.Grid.PI_HALF,
            sr.argred.Grid.PI_128,
            sr.argred.Grid.PI_128_HALF,
        ),
        np.float64: (
            sr.argred.Grid.PI,
            sr.argred.Grid.PI_HALF,
            sr.argred.Grid.PI_16_HALF,
            sr.argred.Grid.PI_256,
            sr.argred.Grid.PI_256_HALF,
        ),
    }
    DTYPES = (np.float32, np.float64)
    # Odd, so the last vector of the bit-exact and fenv blocks is partial on
    # every target and the tail path is tested: 7 lanes at 8 lanes or more, 3 at
    # 4, 1 at 2.
    MIN_BLOCK = 4096 + 7
    MAX_BLOCK = 2**16
    # Binades are dealt round-robin into this many cases, which xdist runs in
    # parallel.
    GROUPS = 8
    # Champions per binade, one per slice.
    SLICES = 4
    DENSE_SLICES = 64
    # Adaptive worst-ULP hunt
    HUNT_ROUNDS = 128
    HUNT_KEEP = 512
    HUNT_RADIUS = 3
    # Shifts up to the widest vector: 64 float32 lanes at 2048 bits (SVE, RVV).
    MAX_LANES = 64

    @fixture(autouse=True)
    def _tools(self, rand, oracle, targets, accuracies):
        self.rand, self.oracle = rand, oracle
        self.targets, self.accuracies = targets, accuracies

    def limits(self, x) -> tuple | None:
        """`(lo, hi)` the result must stay within, or None. The bound alone lets
        a result sit one float past the range when the true value is just inside."""
        return None

    def tiny(self, x):
        """The exact result for a tiny `x`."""
        raise NotImplementedError

    def mirror(self, y):
        """`op(-x)`, given `y = op(x)`."""
        raise NotImplementedError

    def kernel(self, target, accuracy):
        return functools.partial(getattr(target, self.operation), accuracy=accuracy)

    def ref(self, x):
        return getattr(self.oracle, self.operation)(x)

    def verify(self, target, accuracy, x, ref):
        """Score against the op's bound and, if it has one, its range."""
        __tracebackhide__ = True
        return assert_ulp(
            getattr(target, self.operation),
            x,
            ref,
            self.BOUNDS[accuracy][x.dtype.type][not target.HAVE_FMA],
            accuracy=accuracy,
            limits=self.limits(x),
        )

    def combos(self, dtype):
        name = np.dtype(dtype).name
        pairs = product(self.targets, self.accuracies)
        combos = [(t, a) for t, a in pairs if name in t.DTYPES]
        if not combos:
            skip(f"no selected target has {name}")
        return combos

    @classmethod
    def group(cls, dtype, group):
        return utils.binades(dtype, subnormals=True)[group :: cls.GROUPS]

    @classmethod
    def champions(cls, dtype, slices):
        """Per binade, the champion of each slice of the dtype's grids."""
        return np.concatenate(
            [
                ar.worst_cases(e, slices)
                for ar in (sr.argred.Argred(dtype, g) for g in cls.SEAMS[dtype])
                for e in ar.valid_binades()
            ]
        )

    @staticmethod
    def basic(dtype) -> np.ndarray:
        """Named args over the quadrant seams, both signs, +-2 ULP neighbors."""
        fi, pi = np.finfo(dtype), math.pi
        named = [0.0, pi / 6, pi / 4, pi / 3, pi / 2, 2 * pi / 3]
        named += [pi, 3 * pi / 2, 2 * pi, fi.tiny, fi.smallest_subnormal]
        named += [10000.0, 2.0**24]  # the f32 and f64 switches to Extended
        # Low f32 sin rounded above 1 here with its cutover past 2.2e6
        # (r = 0x1.92211ap+0)
        named += [27729.267578125, 187516.953125, 397582.6875]
        return utils.both_signs(utils.ulp_neighbors(np.array(named, dtype=dtype)))

    def hunt_worst(self, dtype, seeds):
        """Hill-climb the ULP landscape: score vs the oracle, keep top-KEEP, probe.
        Every NPSR target of this CPU climbs, at every accuracy, so --target and
        --accuracy don't change the inputs."""
        name = np.dtype(dtype).name
        combos = [
            (t, a)
            for t, a in product(sr.targets.values(), sr.Accuracy)
            if t.IS_SUPPORTED and not (t.IS_ORACLE or t.IS_REFERENCE)
            if name in t.DTYPES
        ]
        if not combos:
            skip(f"no NPSR target has {name}")
        binades = utils.binades(dtype)
        centers = pool = np.asarray(seeds, dtype=dtype)
        for _ in range(self.HUNT_ROUNDS):
            fresh = self.rand(dtype, binades, self.MAX_BLOCK, sign=utils.Rand.POSITIVE)
            pool = np.concatenate([pool, fresh])
            pool = np.unique(pool[np.isfinite(pool) & (pool > 0)])
            ref = self.ref(pool)  # one oracle pass, shared by every combo
            tops = []
            for target, accuracy in combos:
                err = np.abs(ulp_error(self.kernel(target, accuracy)(pool), ref))
                tops.append(pool[np.argsort(-err, kind="stable")[: self.HUNT_KEEP]])
            centers = np.unique(np.concatenate(tops))
            near = utils.ulp_neighbors(centers, self.HUNT_RADIUS)
            pool = np.concatenate([centers, near])
        return centers

    @mark.parametrize("dtype", DTYPES)
    def test_basic(self, target, accuracy, dtype):
        x = self.basic(dtype)
        self.verify(target, accuracy, x, self.ref(x))

    @mark.parametrize("dtype", DTYPES)
    def test_argred(self, target, accuracy, dtype):
        x = utils.both_signs(utils.ulp_neighbors(self.champions(dtype, self.SLICES)))
        self.verify(target, accuracy, x, self.ref(x))

    @mark.parametrize("dtype", DTYPES)
    @mark.parametrize("group", range(GROUPS))
    def test_random(self, target, accuracy, dtype, group):
        x = self.rand(dtype, self.group(dtype, group), self.MAX_BLOCK)
        self.verify(target, accuracy, x, self.ref(x))

    @mark.parametrize("dtype", [np.float64])
    def test_worst_adaptive(self, dtype):
        """`hunt_worst` seeded from `argred`'s champions, +-2 ULP window at the end."""
        combos = self.combos(dtype)
        seeds = self.champions(dtype, 1)
        champions = self.hunt_worst(dtype, seeds)

        x = utils.both_signs(utils.ulp_neighbors(champions, radius=2))
        ref = self.ref(x)
        for target, accuracy in combos:
            self.verify(target, accuracy, x, ref)

    @mark.slow
    @mark.parametrize("dtype", [np.float64])
    def test_argred_dense(self, dtype):
        """`test_argred` with `DENSE_SLICES` champions per binade."""
        combos = self.combos(dtype)
        champions = self.champions(dtype, self.DENSE_SLICES)
        x = utils.both_signs(utils.ulp_neighbors(champions))
        ref = self.ref(x)
        for target, accuracy in combos:
            self.verify(target, accuracy, x, ref)

    @mark.parametrize("dtype", [np.float64])
    def test_cutover(self, dtype):
        """Floats spread across each of `CUTOVERS`, and the +-2 ULP neighbors of
        each cutover, of every power of two and of the largest float."""
        combos = self.combos(dtype)
        fi = np.finfo(dtype)
        edges = [c for c, _ in self.CUTOVERS] + [fi.max]
        powers = np.ldexp(dtype(1), np.arange(fi.minexp, fi.maxexp))
        parts = [utils.ulp_neighbors(np.concatenate([np.array(edges, dtype), powers]))]
        for cutover, reach in self.CUTOVERS:
            # never below half the cutover: the first one has nothing under it
            window = [max(cutover - reach, cutover / 2), cutover + reach]
            lo, hi = (int(b) for b in utils.bits(np.array(window, dtype)))
            step = (hi - lo) // self.CUTOVER_POINTS
            spread = np.arange(lo, hi, step, dtype=utils.bits_dtype(dtype))
            parts.append(utils.from_bits(spread))
        x = utils.both_signs(np.concatenate(parts))
        ref = self.ref(x)
        for target, accuracy in combos:
            self.verify(target, accuracy, x, ref)

    @mark.exhaustive
    @mark.parametrize("group", range(GROUPS))
    @mark.parametrize("dtype", [np.float32])
    def test_exhaustive(self, dtype, group):
        """Every float of binade group `group`, scored for x >= 0; on an NPSR
        target, op(-x) must equal -op(x) (odd) or op(x) (even) bit for bit."""
        combos = self.combos(dtype)
        for lo, hi in self.group(dtype, group):
            x = utils.float_range(dtype, lo, hi)
            ref = self.ref(x)
            for target, accuracy in combos:
                got = self.verify(target, accuracy, x, ref)
                if not target.IS_REFERENCE:
                    where = f"on {target.NAME} {accuracy.name}"
                    assert_bits(
                        self.kernel(target, accuracy)(-x),
                        self.mirror(got),
                        -x,
                        f"{self.operation}(-x) parity {where}",
                    )
            del x, ref

    @mark.slow
    @mark.parametrize("group", range(GROUPS))
    @mark.parametrize("dtype", [np.float64])
    def test_reduction(self, dtype, group):
        """Every zero and extremum of the op in the fast paths' range, and every
        pi/16 seam up to `SEAM_EMAX`, rounded, +-1 ULP."""
        combos = self.combos(dtype)
        # the op's zeros, where reduction cancels the most bits, and its extrema,
        # the other op's zeros, where the result must round to +-1 and not past it;
        # one grid per block: a block of both would need twice the memory
        for grid, emax in (
            (sr.argred.Grid.PI, self.FAST_EMAX),
            (sr.argred.Grid.PI_HALF, self.FAST_EMAX),
            (sr.argred.Grid.PI_16_HALF, self.SEAM_EMAX),
        ):
            ar = sr.argred.Argred(dtype, grid)
            points = np.concatenate(
                [ar.nearest(e) for e in ar.valid_binades() if e <= emax]
            )
            # deal points, not binades: each binade has twice the points of the
            # one below
            points = points[group :: self.GROUPS]
            x = utils.both_signs(utils.ulp_neighbors(points, radius=1))
            ref = self.ref(x)
            for target, accuracy in combos:
                self.verify(target, accuracy, x, ref)
            del x, ref

    @mark.parametrize("dtype", DTYPES)
    def test_parity(self, npsr_target, accuracy, dtype):
        """Odd or even: op(-x) must equal +-op(x) bit for bit."""
        op = self.kernel(npsr_target, accuracy)
        binades = utils.binades(dtype)
        x = self.rand(
            dtype, binades, self.MIN_BLOCK, sign=utils.Rand.POSITIVE, subnormal=0.25
        )
        assert_bits(op(-x), self.mirror(op(x)), -x, f"{self.operation}(-x) parity")

    @mark.parametrize("dtype", DTYPES)
    def test_tiny(self, npsr_target, accuracy, dtype):
        """Below the round-to-1 branch, op(x) == x (odd) or 1.0 (even) bit-exactly."""
        # The stricter High round-to-1 threshold, |x| <= half ulp(pi/2).
        cap = np.finfo(dtype).eps / 2
        tiny = np.finfo(dtype).smallest_subnormal
        x = self.rand(dtype, [(tiny, cap)], self.MIN_BLOCK, subnormal=0.5, zero=0.1)
        # rand never draws the cap itself
        x = np.concatenate([x, np.array([cap, -cap], dtype)])
        got = self.kernel(npsr_target, accuracy)(x)
        assert_bits(got, self.tiny(x), x, f"{self.operation} tiny identity")

    @mark.parametrize("dtype", DTYPES)
    def test_special(self, npsr_target, accuracy, dtype):
        """Specials scattered through a normal block: inf, qNaN and sNaN give a
        quiet NaN, and ±0 and subnormals still give x (odd) or 1.0 (even)
        bit-exactly."""
        op = self.operation
        specials = dict.fromkeys(("zero", "subnormal", "qnan", "snan", "inf"), 0.15)
        x = self.rand(dtype, utils.binades(dtype), self.MIN_BLOCK, **specials)
        got = self.kernel(npsr_target, accuracy)(x)
        nonfinite = ~np.isfinite(x)
        assert np.isnan(got[nonfinite]).all(), f"{op}: non-finite input -> non-NaN"
        assert not utils.is_snan(got[nonfinite]).any(), (
            f"{op}: non-finite input -> sNaN"
        )
        small = np.isfinite(x) & (np.abs(x) < np.finfo(dtype).tiny)
        assert_bits(got[small], self.tiny(x[small]), x[small], f"{op} sub-tiny")

    @mark.parametrize("dtype", DTYPES)
    def test_context(self, npsr_target, accuracy, dtype):
        """Each result depends on its input alone: the same bits when the element
        is computed by itself, in a block at any lane or next to any neighbor."""
        op = self.kernel(npsr_target, accuracy)
        # tiny, fast-path and Extended inputs and the specials, mixed in one block
        mix = dict.fromkeys(("subnormal", "zero", "qnan", "inf"), 0.1)
        x = self.rand(dtype, utils.binades(dtype), self.MIN_BLOCK, **mix)
        block = op(x)
        alone = np.concatenate([op(x[i : i + 1]) for i in range(x.size)])
        assert_bits(block, alone, x, f"{self.operation} in a block vs alone")
        # x[k:] moves every element k lanes back and shortens the tail by k
        for k in range(1, self.MAX_LANES + 1):
            assert_bits(op(x[k:]), block[k:], x[k:], f"{self.operation} shifted by {k}")

    @mark.parametrize("dtype", DTYPES)
    # `rand` configs; INVALID is raised solely for inf and sNaN, so the expected
    # outcome is read off the block rather than tabulated per case.
    @mark.parametrize(
        "specials",
        [
            param({}, id="normals"),
            param({"zero": 1.0}, id="zeros"),
            param({"subnormal": 1.0}, id="subnormals"),
            param({"qnan": 1.0}, id="qnan"),
            param({"snan": 1.0}, id="snan"),
            param({"inf": 1.0}, id="inf"),
            param({"subnormal": 0.1, "qnan": 0.1, "snan": 0.1, "inf": 0.1}, id="mixed"),
        ],
    )
    def test_fp_errors(self, npsr_target, accuracy, dtype, specials):
        """fenv discipline: spurious flags suppressed, INVALID set only for inf
        and sNaN."""
        x = self.rand(dtype, utils.binades(dtype), self.MIN_BLOCK, **specials)
        with sr.FPEnv() as f:
            self.kernel(npsr_target, accuracy)(x)
        invalid = (np.isinf(x) | utils.is_snan(x)).any()
        assert f.errors == (sr.FPEnv.INVALID if invalid else 0)


class TestSin(Trig):
    operation = "sin"

    def limits(self, x):
        lim = np.minimum(1, np.abs(x))
        return -lim, lim

    def tiny(self, x):
        return x

    def mirror(self, y):
        return -y


class TestCos(Trig):
    operation = "cos"

    def limits(self, x):
        return -1, 1

    def tiny(self, x):
        return np.ones_like(x)

    def mirror(self, y):
        return y
