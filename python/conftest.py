import argparse
import inspect
import pathlib
import tempfile
import zlib
from typing import cast

import numpy as np
import numpy_sr as sr
import pytest
from numpy_sr.testing.plugin import Plugin

__all__ = [
    "MARKERS",
    "accuracies",
    "accuracy",
    "npsr_target",
    "oracle",
    "rand",
    "target",
    "targets",
]

#: The markers ``--run`` selects by; a test with none is ``regular``.
MARKERS = {
    "core": "tests of the harness itself; run with --run core",
    "exhaustive": "full sweeps, minutes per op; run with --run exhaustive",
    "slow": "heavy worst-case generation; run with --run slow",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    def csv_choice(choices: dict, label: str, unsupported=(), drop=False):
        """An argparse `type` splitting on commas and validating each name.
        A name in `unsupported` is an error, or left out with `drop`."""
        by_lower = {n.lower(): v for n, v in choices.items()}
        unsupported = {n.lower() for n in unsupported}

        def parse(arg: str) -> list:
            out, dropped = [], []
            for raw in filter(None, (s.strip() for s in arg.split(","))):
                if raw.lower() in unsupported:
                    if drop:
                        dropped.append(raw)
                        continue
                    raise argparse.ArgumentTypeError(
                        f"{label} {raw!r} is not supported by this CPU"
                    )
                if raw.lower() not in by_lower:
                    raise argparse.ArgumentTypeError(
                        f"unknown {label} {raw!r}; choose from {', '.join(choices)}"
                    )
                out.append(by_lower[raw.lower()])
            if dropped and not out:
                raise argparse.ArgumentTypeError(
                    f"no {label} of {', '.join(dropped)} is supported by this CPU"
                )
            if not out:
                raise argparse.ArgumentTypeError(
                    f"no {label} given; choose from {', '.join(choices)}"
                )
            return list(dict.fromkeys(out))  # --target avx2,avx2 runs it once

        return parse

    def seed(arg: str) -> int:
        """`--seed 42` or `--seed 0x2a`."""
        try:
            value = int(arg, 0)
        except ValueError:
            value = -1
        if value < 0:
            raise argparse.ArgumentTypeError(f"not a non-negative integer: {arg!r}")
        return value

    dtypes = ["float32", "float64"]
    operations = list(sr.target.OPERATIONS)
    accuracies = {a.name.lower(): a for a in sr.Accuracy}

    supported = {n: t for n, t in sr.targets.items() if t.IS_SUPPORTED}
    unsupported = [n for n in sr.targets if n not in supported]
    # The oracles return tuples, so they aren't targets.
    oracles = [n for n, t in supported.items() if t.IS_ORACLE]
    references = {n: t for n, t in supported.items() if t.IS_REFERENCE}
    npsr_targets = {
        n: t for n, t in supported.items() if n not in oracles and n not in references
    }
    targets = npsr_targets | references
    # `regular` is every test without a marker
    runs = ["regular", *MARKERS]

    options = {
        "--target": {
            "default": list(npsr_targets.values()),
            "metavar": "NAMES",
            "type": csv_choice(targets, "target", unsupported, drop=True),
            "help": "target names to run, comma-separated "
            f"(default: {', '.join(npsr_targets)})",
        },
        "--accuracy": {
            "default": list(sr.Accuracy),
            "metavar": "NAMES",
            "type": csv_choice(accuracies, "accuracy"),
            "help": "accuracy names to run, comma-separated "
            f"(default: {', '.join(accuracies)})",
        },
        "--operation": {
            "default": operations,
            "metavar": "NAMES",
            "type": csv_choice({n: n for n in operations}, "operation"),
            "help": "operation names to run, comma-separated "
            f"(default: {', '.join(operations)})",
        },
        "--dtype": {
            "default": dtypes,
            "metavar": "NAMES",
            "type": csv_choice({n: n for n in dtypes}, "dtype"),
            "help": "dtype names to run, comma-separated "
            f"(default: {', '.join(dtypes)})",
        },
        "--required-target": {
            "metavar": "NAMES",
            "type": csv_choice(targets, "required target", unsupported),
            "help": "targets this CPU must support, comma-separated; --target alone "
            "drops the ones it doesn't",
        },
        "--oracle": {
            "default": "mpfr",
            "choices": oracles,
            "help": "the one oracle every test scores against, a single name "
            "(default: mpfr)",
        },
        "--run": {
            "default": ["regular"],
            "metavar": "NAMES",
            "type": csv_choice({n: n for n in runs}, "run"),
            "help": "kinds of tests to run, comma-separated: "
            f"{', '.join(runs)} (default: regular)",
        },
        "--seed": {
            "default": int(np.random.SeedSequence().generate_state(1)[0]),
            "metavar": "INT",
            "type": seed,
            "help": "root seed for every random stream "
            "(default: drawn fresh, echoed at the end of the run)",
        },
        "--records-dir": {
            "default": pathlib.Path(tempfile.gettempdir()) / "npsr-tests-records",
            "metavar": "DIR",
            "type": pathlib.Path,
            "help": "where the run's records go, replacing the last run's "
            "(default: npsr-tests-records in the temporary directory)",
        },
    }
    for name, opt in options.items():
        parser.addoption(name, **opt)


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> None:
    """With `-n`, xdist's default `--dist` is `worksteal`."""
    option = config.option
    if getattr(option, "numprocesses", None) and getattr(option, "dist", None) == "no":
        option.dist = "worksteal"


def pytest_configure(config: pytest.Config) -> None:
    for name, doc in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {doc}")
    # Without --seed, every xdist worker would draw its own default;
    # `npsr_seed` gives them all the controller's.
    wi = getattr(config, "workerinput", None)
    if wi is not None:
        if "npsr_seed" not in wi:
            raise pytest.UsageError(
                "the xdist controller didn't load numpy_sr's conftest; "
                "give the suite as a path, not --pyargs"
            )
        config.option.seed = wi["npsr_seed"]
    config.pluginmanager.register(Plugin())


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Give the `target`, `npsr_target` and `accuracy` fixtures the selected
    values. Rejects a test that takes both `target` and `npsr_target`, or
    that gets one of them or `accuracy` through another fixture: it would run
    once per value without saying so."""
    names = metafunc.fixturenames
    if {"target", "npsr_target"} <= set(names):
        pytest.fail(
            f"{metafunc.function.__name__}: takes both `target` and "
            "`npsr_target`; pick one",
            pytrace=False,
        )
    named = inspect.signature(metafunc.function).parameters
    hidden = [
        name
        for name in ("target", "npsr_target", "accuracy")
        if name in names and name not in named
    ]
    if hidden:
        pytest.fail(
            f"{metafunc.function.__name__}: gets {', '.join(hidden)} through a "
            "fixture; name it in the test's signature",
            pytrace=False,
        )
    option = metafunc.config.option
    params = {
        "target": option.target,
        "npsr_target": [t for t in option.target if not t.IS_REFERENCE],
    }
    for name, targets in params.items():
        if name in names:
            ids = [t.NAME for t in targets]
            metafunc.parametrize(name, targets, indirect=True, ids=ids)
    if "accuracy" in names:
        ids = [a.name for a in option.accuracy]
        metafunc.parametrize("accuracy", option.accuracy, indirect=True, ids=ids)


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    """Deselect the tests of an unselected --operation, --dtype or --run, and
    of a dtype the test's target doesn't support, and those left with no
    target."""
    operations, dtypes = config.option.operation, config.option.dtype
    runs = config.option.run
    kept, dropped = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        params = callspec.params if callspec else {}
        # a test class names its op as an attribute
        operation = getattr(getattr(item, "cls", None), "operation", None)
        operation = params.get("operation", operation)
        dtype = params.get("dtype")
        ok = operation is None or operation in operations
        if dtype is not None:
            ok = ok and np.dtype(dtype).name in dtypes
            target = params.get("target", params.get("npsr_target"))
            # an empty target list parametrizes with a placeholder
            supported = getattr(target, "DTYPES", None)
            if supported is not None:
                ok = ok and np.dtype(dtype).name in supported
        # `npsr_target` with only references selected: an empty parameter set
        ok = ok and all(
            hasattr(params.get(name), "NAME")
            for name in ("target", "npsr_target")
            if name in getattr(item, "fixturenames", ())
        )
        kind = next((m for m in MARKERS if item.get_closest_marker(m)), "regular")
        ok = ok and kind in runs
        (kept if ok else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def pytest_report_header(config: pytest.Config) -> list:
    """The selection, with the run's --oracle and --seed."""
    option = config.option
    targets = [
        t.NAME + (" (reference)" if t.IS_REFERENCE else "") for t in option.target
    ]
    return [
        f"targets:    {', '.join(targets)}",
        f"accuracies: {', '.join(a.name for a in option.accuracy)}",
        f"operations: {', '.join(option.operation)}",
        f"dtypes:     {', '.join(option.dtype)}",
        f"oracle:     {option.oracle}",
        f"seed:       {option.seed}",
    ]


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    """The header again, so it is next to the failures."""
    terminalreporter.write_sep("-", "selection")
    for line in pytest_report_header(config):
        terminalreporter.write_line(line)


# optionalhook: the specs live in xdist, which need not be installed.
@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node) -> None:
    """Controller -> worker: the one seed every random stream derives from."""
    node.workerinput["npsr_seed"] = node.config.option.seed


@pytest.fixture(scope="session")
def oracle(pytestconfig: pytest.Config) -> sr.target.Oracle:
    """The ``--oracle`` the tests score against; ops return ``(ref, residual)``."""
    return cast("sr.target.Oracle", sr.targets[pytestconfig.option.oracle])


@pytest.fixture(scope="session")
def targets(pytestconfig: pytest.Config) -> list:
    """Every selected target at once, for tests that compare backends."""
    return pytestconfig.option.target


@pytest.fixture(scope="session")
def accuracies(pytestconfig: pytest.Config) -> list:
    """Every selected accuracy at once, for tests that sweep them internally."""
    return pytestconfig.option.accuracy


@pytest.fixture
def accuracy(request: pytest.FixtureRequest) -> sr.Accuracy:
    """The `sr.Accuracy` under test, one per ``--accuracy``."""
    return request.param


@pytest.fixture
def target(request: pytest.FixtureRequest):
    """The backend under test, one per ``--target``; never the oracle."""
    return request.param


@pytest.fixture
def npsr_target(request: pytest.FixtureRequest):
    """An NPSR target under test: ``target`` without the references."""
    return request.param


@pytest.fixture
def rand(request: pytest.FixtureRequest) -> sr.utils.Rand:
    """Per-test `sr.utils.Rand`, seeded with ``(--seed, crc32(salt))``.

    The salt is the file name, the test's class, if any, the test name and its
    parameter ids, without any that is a target's name. So:

    - every target gets the same data in a test;
    - the data doesn't depend on which worker runs the test or in which order;
    - rerunning with the printed seed reproduces a failure.
    """
    node = request.node
    # `test_x[SSE4-Low-sin]` -> "test_x", ["SSE4", "Low", "sin"]
    base, sep, bracket = node.name.partition("[")
    segments = bracket.rstrip("]").split("-") if sep else []
    # every target's name, not just the selected ones: --target mustn't change the data
    segments = [s for s in segments if s not in sr.targets]
    if node.cls is not None:
        base = f"{node.cls.__name__}.{base}"
    salt = zlib.crc32("|".join([node.path.name, base, *segments]).encode())
    return sr.utils.Rand(request.config.option.seed, salt)
