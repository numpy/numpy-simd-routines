"""`Plugin`: the pytest plugin of `numpy_sr.testing`."""

import collections
import contextvars
import dataclasses
import os
import pathlib
import pickle
from collections.abc import Callable, Generator, Iterator
from typing import Any, ClassVar

import pytest
from numpy_sr.testing import record
from numpy_sr.testing.report import Report


@dataclasses.dataclass(frozen=True)
class State:
    """The running pytest test."""

    label: str  # the test's name
    sink: Callable[[record.Record], None]  # takes the test's scored records


class Plugin:
    """The pytest plugin of `numpy_sr.testing`."""

    # the fields that tell the records of one call apart
    _KEY: ClassVar = ("label", "operation", "target", "accuracy", "dtype", "maxulp")
    _running: ClassVar[contextvars.ContextVar[State | None]] = contextvars.ContextVar(
        "running", default=None
    )

    @classmethod
    def state(cls) -> State | None:
        """The state of the running test; None outside pytest."""
        return cls._running.get()

    def pytest_configure(self, config: pytest.Config) -> None:
        """Give this process its records file in the run's directory,
        --records-dir."""
        self.dir: pathlib.Path = config.option.records_dir
        worker = getattr(config, "workerinput", None)
        name = "main" if worker is None else worker["workerid"]
        self.sink = self.dir / f"{name}.records"
        self.started = False  # whether this process took the directory

    @pytest.hookimpl(wrapper=True)
    def pytest_runtestloop(self, session: pytest.Session) -> Generator[None]:
        """Before the first test, the main process takes the run's directory:
        makes it, for this user alone, and empties it of the last run's
        records. A run that only lists its tests leaves it as it is."""
        config = session.config
        if not (hasattr(config, "workerinput") or config.option.collectonly):
            self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            # its name is fixed, so in a shared directory another user can make it
            if hasattr(os, "getuid") and self.dir.lstat().st_uid != os.getuid():
                raise pytest.UsageError(
                    f"--records-dir {self.dir} is another user's; give one of yours"
                )
            for old in self.dir.glob("*.records"):
                old.unlink()
            self.started = True
        return (yield)

    def _write(self, scored: record.Record) -> None:
        """Append `scored`, packed and pickled, to this process's records
        file."""
        with self.sink.open("ab") as file:
            file.write(pickle.dumps(scored.pack()))

    def _read(self) -> Iterator[record.Record]:
        """The records of the run's files, those of the same call merged
        into one. The files are read twice, to count each call's records and
        then to merge them, so a call is yielded when its last record is
        read and only the unfinished ones are held."""

        def stored() -> Iterator[tuple[tuple, dict[str, Any]]]:
            for path in sorted(self.dir.glob("*.records")):
                with path.open("rb") as file:
                    while True:
                        try:
                            packed = pickle.load(file)
                        except EOFError:
                            break
                        yield tuple(packed[field] for field in self._KEY), packed

        left = collections.Counter(call for call, _ in stored())
        merged: dict[tuple, record.Record] = {}
        for call, packed in stored():
            scored = record.Record.unpack(packed)
            if merged.setdefault(call, scored) is not scored:
                merged[call].merge(scored)
            left[call] -= 1
            if not left[call]:
                yield merged.pop(call)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        """Write the run's records, one at a time, to the report. Only the
        process that took the directory does, and not for a run that was
        interrupted or broke."""
        broken = (
            pytest.ExitCode.INTERRUPTED,
            pytest.ExitCode.INTERNAL_ERROR,
            pytest.ExitCode.USAGE_ERROR,
        )
        # under xdist, a run that `-x` stopped ends as an interrupt
        if exitstatus == pytest.ExitCode.INTERRUPTED and session.shouldfail:
            exitstatus = pytest.ExitCode.TESTS_FAILED
        if not self.started or exitstatus in broken:
            return
        with Report.from_config(session.config) as report:
            for scored in self._read():
                report.write(scored)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Generator[None]:
        """Remember the running test, `state`, for the records it makes."""
        name = getattr(item, "originalname", item.name)
        token = self._running.set(State(name, self._write))
        try:
            return (yield)
        finally:
            self._running.reset(token)
