"""The ULP report: every scored call of a run, as JSON for the HTML viewer.

`Report` is the file, written a record at a time. Its rows are display-ready,
so the viewer only renders. `Cell` is one error or bound of a record as a
row shows it."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import time
from typing import IO, Any, ClassVar

import numpy as np
import numpy_sr as sr
import pytest
from numpy_sr.testing.record import Record, Worst


@dataclasses.dataclass(frozen=True)
class Cell:
    """An error or a bound of a record."""

    value: float

    _SENTINEL: ClassVar[float] = 1e300  # a non-finite value as a sort key

    @property
    def rank(self) -> float:
        """`|value|`."""
        return abs(self.value)

    @property
    def text(self) -> str:
        """As shown: four significant digits, or ``inf``."""
        return f"{self.value:.4g}"

    @property
    def key(self) -> float:
        """A sort key strict JSON can hold: the value, or the sentinel with
        its sign when it is not finite."""
        value = self.value
        return value if math.isfinite(value) else math.copysign(self._SENTINEL, value)

    def over(self, bound: float) -> bool:
        """Whether this error breaks `bound`. A non-finite error always does."""
        return math.isinf(self.rank) or self.rank > bound

    def ratio(self, bound: float) -> float:
        """This error against `bound`: 1 is at the bound. A non-finite error
        is inf, and so is any error over a zero bound."""
        error = self.rank
        if math.isinf(error):
            return math.inf
        if math.isinf(bound) or error == 0:
            return 0.0
        return error / bound if bound else math.inf


@dataclasses.dataclass(eq=False)
class Report:
    """The ULP report of a run: the JSON at `path`, with `head`'s fields
    beside its rows. As a context manager it takes the run's records with
    `write`, a row each, and replaces the file when it leaves; without a
    record, or on an error, the file is left as it is."""

    path: pathlib.Path  # the JSON file
    head: dict[str, Any]  # written beside the rows: the seed and the oracle

    _OFFENDERS: ClassVar[int] = 10  # the offenders a row shows, and those outside
    # the viewer's filters: the order of a filter's values, or None for sorted
    _FILTERS: ClassVar[dict[str, tuple[str, ...] | None]] = {
        "operation": None,
        "target": None,
        "fma": ("FMA", "non-FMA"),
        "dtype": None,
        "accuracy": None,
        "status": ("pass", "fail"),
    }

    _file: IO[str] = dataclasses.field(init=False)
    _rows: int = dataclasses.field(init=False)
    # the values each filter has seen
    _seen: dict[str, set[str]] = dataclasses.field(init=False)

    @staticmethod
    def from_config(config: pytest.Config) -> Report:
        """The report of `config`'s run: `ulp-report.json` under the
        source tree's `doc/testing`, or under the rootdir if there is no such
        directory, with the run's --seed and --oracle in its head."""
        start = pathlib.Path(config.rootpath)
        out = next(
            (
                p / "doc/testing"
                for p in (start, *start.parents)
                if (p / "doc/testing").is_dir()
            ),
            start,
        )
        option = config.option
        head = {"seed": option.seed, "oracle": option.oracle}
        return Report(out / "ulp-report.json", head)

    @property
    def _draft(self) -> pathlib.Path:
        """What is written until the report is whole."""
        return self.path.with_name(self.path.name + ".part")

    def __enter__(self) -> Report:
        self._file = self._draft.open("w")
        self._rows, self._seen = 0, {field: set() for field in Report._FILTERS}
        head = json.dumps({**self.head, "created": time.time()})
        self._file.write(head[:-1] + ', "records": [')
        return self

    def __exit__(self, failure: type[BaseException] | None, *_: object) -> None:
        filter_by = {
            field: [v for v in Report._FILTERS[field] or sorted(seen) if v in seen]
            for field, seen in self._seen.items()
        }
        self._file.write(f'\n], "filter_by": {json.dumps(filter_by)}}}\n')
        self._file.close()
        if failure is None and self._rows:
            self._draft.replace(self.path)
        else:
            self._draft.unlink()

    def write(self, record: Record) -> None:
        """Write the row of `record`."""
        row = Report._row(record)
        for field, seen in self._seen.items():
            seen.add(row[field])
        self._file.write((",\n" if self._rows else "\n") + json.dumps(row))
        self._rows += 1

    @staticmethod
    def _operand(value: np.generic) -> dict:
        """An offender's input or result: its shortest round-tripping text
        and its IEEE bits."""
        bits = sr.utils.bits(value)
        width = bits.dtype.itemsize * 2
        return {
            "text": repr(value.item()),
            "bits": f"0x{int(bits):0{width}x}",
        }

    @staticmethod
    def _elements(worst: Worst, maxulp: float) -> list[dict[str, Any]]:
        """The first elements of `worst`, as a row's detail shows them."""
        abserr = worst.abs_error()
        return [
            {
                "x": [Report._operand(x[i]) for x in worst.args],
                "outputs": [
                    {
                        "actual": Report._operand(got[i]),
                        "expected": Report._operand(r[i]),
                        "residual": f"{residual[i]:+.4f}",
                        "error": Cell(float(error[i])).text,
                    }
                    for got, (r, residual), error in zip(
                        worst.output, worst.ref, worst.errors, strict=True
                    )
                ],
                "over": Cell(float(abserr[i])).over(maxulp),
            }
            for i in range(min(Report._OFFENDERS, abserr.size))
        ]

    @staticmethod
    def _row(record: Record) -> dict[str, Any]:
        """The row of the report `record` makes. The `*Sort` and `*Num`
        fields are what the viewer sorts by, the others what it shows."""
        worst, stats = record.worst, record.stats
        assert worst is not None and stats is not None, "report before score"
        abserr = worst.abs_error()
        bound = Cell(record.maxulp)
        top = Cell(float(abserr[0]) if abserr.size else 0.0)
        ratio = top.ratio(record.maxulp)
        mean = stats.sum_error / stats.n_finite if stats.n_finite else math.inf
        passed = not stats.n_over and not stats.n_outside
        return {
            "test": record.label,
            "operation": record.func.__name__,
            "target": record.target_name,
            "fma": "FMA" if record.target.HAVE_FMA else "non-FMA",
            "dtype": record.lead_dtype.name,
            "accuracy": record.accuracy.name,
            "status": "pass" if passed else "fail",
            "bound": bound.text,
            "boundSort": bound.key,
            "maxErr": top.text,
            "maxErrNum": top.key,
            "barPct": min(1.0, ratio) * 100 if math.isfinite(ratio) else 100.0,
            "barOver": ratio > 1,
            "mean": Cell(mean).text,
            "meanNum": Cell(mean).key,
            "misrounded": f"{stats.n_misrounded}/{stats.n}",
            "nMisrounded": stats.n_misrounded,
            "over": f"{stats.n_over}/{stats.n}",
            "nOver": stats.n_over,
            "outside": f"{stats.n_outside}/{stats.n}",
            "nOutside": stats.n_outside,
            "n": stats.n,
            "offenders": Report._elements(worst, record.maxulp),
            "outsiders": Report._elements(stats.outside, record.maxulp),
        }
