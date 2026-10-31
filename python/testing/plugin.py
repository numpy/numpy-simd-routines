"""`Plugin`: the pytest plugin of `numpy_sr.testing`."""

import contextvars
import dataclasses
from collections.abc import Generator
from typing import ClassVar

import pytest


@dataclasses.dataclass(frozen=True)
class State:
    """The running pytest test."""

    label: str  # the test's name


class Plugin:
    """The pytest plugin of `numpy_sr.testing`."""

    _running: ClassVar[contextvars.ContextVar[State | None]] = contextvars.ContextVar(
        "running", default=None
    )

    @classmethod
    def state(cls) -> State | None:
        """The state of the running test; None outside pytest."""
        return cls._running.get()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Generator[None]:
        """Remember the running test, `state`, for the records it makes."""
        name = getattr(item, "originalname", item.name)
        token = self._running.set(State(name))
        try:
            return (yield)
        finally:
            self._running.reset(token)
