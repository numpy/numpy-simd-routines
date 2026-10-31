"""The ULP harness, `numpy_sr.testing`: a record's worst elements and the
report's file."""

import json
import math

import numpy as np
import numpy_sr as sr
import pytest
from numpy_sr.testing.record import Record
from numpy_sr.testing.report import Report
from pytest import mark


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


class TestUlp:
    operation = "sin"

    def test_over_repeats(self, npsr):
        """A failure lists each input over the bound once, however often it
        was passed."""
        record = scored(npsr.sin, [1.0] * 20 + [2.0], [3.0] * 20 + [0.1])
        with pytest.raises(AssertionError, match="20/21 over") as failure:
            record.check()
        assert str(failure.value).count("  x=") == 1

    @mark.parametrize("error", [math.nan, math.inf])
    def test_report_non_finite(self, tmp_path, npsr, error):
        """A nan or inf error is over any bound, and the report is still
        strict JSON."""
        path = tmp_path / "ulp-report.json"
        with Report(path, {}) as report:
            report.write(scored(npsr.sin, [1.0, 2.0], [error, 0.1]))

        def strict(token: str):
            raise ValueError(token)

        (row,) = json.loads(path.read_text(), parse_constant=strict)["records"]
        assert (row["maxErr"], row["barOver"], row["status"]) == ("inf", True, "fail")
