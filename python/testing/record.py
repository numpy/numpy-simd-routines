"""`Record`: a test case and its call; its worst elements are a `Worst`,
its counts `Stats`."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy_sr as sr


class Stats:
    """The counts of a `Worst` against a bound and the limits."""

    def __init__(
        self,
        worst: Worst,
        maxulp: float,
        limits: tuple[tuple[Any, Any] | None, ...] | None = None,
    ) -> None:
        """Count `worst` against the bound `maxulp`, and against `limits`:
        the `(lo, hi)` each output must stay within, None for one free of
        it."""
        abserr = worst.abs_error()
        finite = abserr[np.isfinite(abserr)]
        outside = Stats._outside(worst, limits)

        self.n = abserr.size  # the elements scored
        self.n_over = int(np.count_nonzero(abserr > maxulp))  # those over the bound
        self.n_misrounded = int(np.count_nonzero(abserr > 0.5))  # not correctly rounded
        # those with a finite error, and the sum of their |error|: the mean's parts
        self.n_finite = finite.size
        self.sum_error = float(finite.sum())
        self.n_outside = int(np.count_nonzero(outside))  # those outside the limits
        # the first 16 of them, an input passed again kept once
        shown = worst.take(np.flatnonzero(outside)[:16])
        self.outside = shown.take(shown.first())

    @staticmethod
    def _outside(
        worst: Worst, limits: tuple[tuple[Any, Any] | None, ...] | None
    ) -> np.ndarray:
        """Which elements have an output outside its `limits`."""
        outside = np.zeros(worst.errors[0].size, dtype=bool)
        if limits is None:
            return outside

        for got, rule in zip(worst.output, limits, strict=True):
            if rule is None:
                continue
            lo = np.asarray(rule[0]).astype(got.dtype, copy=False)
            hi = np.asarray(rule[1]).astype(got.dtype, copy=False)
            outside |= (got < lo) | (got > hi)
        return outside

    def __iadd__(self, other: Stats) -> Stats:
        """Add `other`'s counts, and its elements outside after this one's."""
        self.n += other.n
        self.n_over += other.n_over
        self.n_misrounded += other.n_misrounded
        self.n_finite += other.n_finite
        self.sum_error += other.sum_error
        self.n_outside += other.n_outside
        outside = self.outside + other.outside
        self.outside = outside.take(outside.first()).take(slice(16))
        return self

    def __str__(self) -> str:
        """The message of the elements outside the limits, if any."""
        if not self.n_outside:
            return ""
        return f"{self.n_outside}/{self.n} outside the limits\n{self.outside}"


@dataclasses.dataclass(eq=False)
class Worst:
    args: tuple[np.ndarray, ...]  # an array per input
    # the reference and its residual, a pair per output
    ref: tuple[tuple[np.ndarray, np.ndarray], ...]
    output: tuple[np.ndarray, ...]  # an array per output
    # the signed ulp error of each output against its `ref`; computed when
    # not given
    errors: tuple[np.ndarray, ...] = ()

    def __post_init__(self) -> None:
        if len(self.ref) != len(self.output):
            raise ValueError(
                f"{len(self.output)} outputs but {len(self.ref)} references"
            )
        if self.errors:
            return
        errors = []
        for got, (r, residual) in zip(self.output, self.ref, strict=True):
            error = sr.ulp_error(got, r, residual if residual.any() else None)
            error[np.isnan(error)] = np.inf  # NaN would compare false against a bound
            errors.append(error)
        self.errors = tuple(errors)

    def __gt__(self, maxulp: float) -> bool:
        """Whether an element of an output is over `maxulp`."""
        return any(bool(np.any(np.abs(error) > maxulp)) for error in self.errors)

    def sort(self) -> Worst:
        """The elements worst first, by the largest |error| of their
        outputs; the equally bad keep their order."""
        return self.take(np.argsort(-self.abs_error(), kind="stable"))

    def cap(self, n: int) -> Worst:
        """The `n` worst elements, in no set order."""
        worst = self.abs_error()
        if worst.size <= n:
            return self
        return self.take(np.argpartition(-worst, n - 1)[:n])

    def first(self) -> np.ndarray:
        """Which elements are the first of their inputs."""
        keys = np.stack([sr.utils.bits(x) for x in self.args], axis=1)
        first = np.zeros(keys.shape[0], dtype=bool)
        first[np.unique(keys, axis=0, return_index=True)[1]] = True
        return first

    def abs_error(self) -> np.ndarray:
        """Each element's largest |error| of its outputs."""
        worst = np.abs(self.errors[0])
        for error in self.errors[1:]:
            worst = np.maximum(worst, np.abs(error))
        return worst

    def take(self, index: Any) -> Worst:
        """The elements `index` selects, an array of indices, a mask or a
        slice, in its order."""
        return Worst(
            tuple(x[index] for x in self.args),
            tuple((r[index], residual[index]) for r, residual in self.ref),
            tuple(got[index] for got in self.output),
            tuple(error[index] for error in self.errors),
        )

    def __add__(self, other: Worst) -> Worst:
        """The elements of this one, then those of `other`."""

        def join(a: tuple, b: tuple) -> tuple:
            return tuple(np.concatenate(pair) for pair in zip(a, b, strict=True))

        ref = tuple(
            (np.concatenate([r, s]), np.concatenate([residual, t]))
            for (r, residual), (s, t) in zip(self.ref, other.ref, strict=True)
        )
        return Worst(
            join(self.args, other.args),
            ref,
            join(self.output, other.output),
            join(self.errors, other.errors),
        )

    def __str__(self) -> str:
        """The first 16 elements, a line each, as a failure's message shows
        them."""

        def text(a: np.ndarray, i: int) -> str:
            width = a.dtype.itemsize * 2
            return f"{a[i].item()!r} (0x{int(sr.utils.bits(a[i])):0{width}x})"

        lines = []
        for i in range(min(16, self.errors[0].size)):
            xs = ", ".join(text(x, i) for x in self.args)
            outs = "".join(
                f"  got{o}={got[i].item()!r}  ref{o}={r[i].item()!r}"
                f"  residual{o}={residual[i]:+.4f}  err{o}={error[i]}"
                for o, (got, (r, residual), error) in enumerate(
                    zip(self.output, self.ref, self.errors, strict=True)
                )
            )
            lines.append(f"  x={xs}{outs}")
        return "\n".join(lines)


@dataclasses.dataclass(eq=False)
class Record:
    """A test case, an op's call and what its result is scored against, and
    its result, or a chunk of it."""

    func: Callable[..., Any]  # the target's op
    args: tuple[np.ndarray, ...]  # an array per input
    # the reference and its residual, a pair per output
    ref: tuple[tuple[np.ndarray, np.ndarray], ...]
    maxulp: float  # the bound
    _: dataclasses.KW_ONLY
    accuracy: sr.Accuracy
    # the `(lo, hi)` each output must stay within, None for one free of it
    limits: tuple[tuple[Any, Any] | None, ...] | None = None
    label: str = ""  # the test's name
    # the worst `cap` elements, worst first, and the counts of all of them;
    # None until `score` fills them
    worst: Worst | None = None
    stats: Stats | None = None

    @property
    def target_name(self) -> str:
        """The name of the target `func` is an op of: its module's."""
        return self.func.__module__.rsplit(".", 1)[-1]

    @property
    def target(self) -> sr.target.Target:
        """The target `func` is an op of."""
        return sr.targets[self.target_name]

    @property
    def lead_dtype(self) -> np.dtype:
        """The type of the first input."""
        return np.asarray(self.args[0]).dtype

    @property
    def cap(self) -> int:
        """The most elements a record keeps, from the width of the first
        input: float32 is cheap to sweep in full, so it keeps fewer."""
        return 1_000 if self.lead_dtype.itemsize == 4 else 10_000

    def pack(self) -> dict[str, Any]:
        """The scored record as plain values: what the run's end needs of it."""
        assert self.worst is not None, "pack before score"
        return {
            "label": self.label,
            "operation": self.func.__name__,
            "target": self.target_name,
            "accuracy": self.accuracy.name,
            "dtype": self.lead_dtype.name,
            "maxulp": float(self.maxulp),
            "worst": self.worst,
            "stats": self.stats,
        }

    @classmethod
    def unpack(cls, packed: dict[str, Any]) -> Record:
        """The record `pack` gave `packed`. Its op is the target's by name;
        its inputs and reference are those of its worst elements, so it can
        be scored again."""
        worst = packed["worst"]
        return cls(
            getattr(sr.targets[packed["target"]], packed["operation"]),
            worst.args,
            worst.ref,
            packed["maxulp"],
            accuracy=sr.Accuracy[packed["accuracy"]],
            label=packed["label"],
            worst=worst,
            stats=packed["stats"],
        )

    def merge(self, other: Record) -> None:
        """Take in `other`, scored like this one: the same op, label,
        accuracy, bound and types. The worst elements are joined and capped,
        and the counts summed; `args` and `ref` stay as they are."""
        assert self.worst is not None and other.worst is not None, "merge before score"
        assert self.stats is not None and other.stats is not None
        self.stats += other.stats
        worst = (self.worst + other.worst).cap(self.cap).sort()
        self.worst = worst.take(worst.first())

    def score(self) -> Any:
        """Call ``func(*args, accuracy=accuracy)``, score each output against
        its `ref`, count the elements by their worst output, and keep the
        worst `cap` of them in `worst`. The elements with an output outside
        its `limits` are counted apart, in `stats`. Returns the result of
        `func`."""
        if any(np.ndim(x) != 1 for x in self.args):
            raise ValueError("the inputs must be 1-D arrays")
        result = self.func(*self.args, accuracy=self.accuracy)
        output = result if isinstance(result, tuple) else (result,)
        worst = Worst(args=self.args, ref=self.ref, output=output)
        if not worst.errors[0].size:
            raise ValueError("no elements to score")
        self.stats = Stats(worst, self.maxulp, self.limits)
        worst = worst.cap(self.cap).sort()
        # an input passed again is kept once, at its worst
        self.worst = worst.take(worst.first())
        return result

    def check(self) -> None:
        """Fail if an element was over `maxulp`, with the worst of them, or
        outside `limits`, with the first of them."""
        __tracebackhide__ = True
        assert self.stats is not None, "check before score"
        head = f"{self.label} on {self.target_name} {self.accuracy.name}: "
        failed = [head + text for text in (self._over(), str(self.stats)) if text]
        if failed:
            raise AssertionError("\n\n".join(failed))

    def _over(self) -> str:
        """What `check` says of the elements over `maxulp`, if any."""
        worst = self.worst
        stats = self.stats
        assert worst is not None and stats is not None, "check before score"
        if not stats.n_over:
            return ""
        abserr = worst.abs_error()
        # only those over the bound: fewer than 16 can be
        shown = worst.take(slice(0, np.count_nonzero(abserr[:16] > self.maxulp)))
        return (
            f"{stats.n_over}/{stats.n} over {self.maxulp} ULP "
            f"(max {abserr[0]}, {self.lead_dtype})\n{shown}"
        )
