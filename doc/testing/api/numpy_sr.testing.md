# `numpy_sr.testing`

## A run

1. **Configure.** The plugin parses `--target`, `--required-target`,
   `--accuracy`, `--operation`, `--dtype`, `--oracle`, `--run` and `--seed`.
2. **Collect.** The `target`, `npsr_target` and `accuracy` fixtures
   parametrize over the selected targets and accuracies. Collection then
   deselects the tests of an unselected `--operation`, `--dtype` or `--run`.
3. **Tests.** Before the first test, the main process deletes the last run's
   records from `--records-dir`, where each process writes its own. Each test
   computes inputs, gets the reference from the oracle and
   passes both with the target's op to `assert_ulp`, which calls the op,
   appends the scored record to its process's records file, and asserts the
   bound and the limits.
4. **Finish.** The main process (the controller, under xdist) reads every
   records file, merges the records of the same call, writes
   `doc/testing/ulp-report.json`.

## Terms

- **Target**: an NPSR, oracle or reference target, see
  {mod}`numpy_sr.target`.
- **Accuracy**: the kernel's precision profile, `sr.Accuracy.High` or
  `Low`. Each test module defines its own bound per accuracy and dtype.
- **ULP error**: the signed distance from the computed value to the exact
  value, in units in the last place, as a float. A correctly rounded result
  scores at most 0.5.
- **FMA / non-FMA**: NPSR targets differ in whether they have native FMA
  (`HAVE_FMA`). The kernels take different paths for each.

## Target and accuracy selection

`--target` chooses from the targets the host supports, without the oracles:
the NPSR targets, then the references. `numpy` isn't built into the extension,
so `numpy_sr/__init__.py` adds it. `--target` drops a target the
host doesn't support; `--required-target` selects nothing and stops the run
when one of its targets is not supported.

`pytest_generate_tests` parametrizes the `target` and `accuracy` fixtures
over the selection; `npsr_target` is `target` without
the references. Tests that score with `assert_ulp`
take `target`, the others take `npsr_target`; a test can't take both,
and it has to name them, and `accuracy`, in its own signature.
`pytest_collection_modifyitems` then deselects the items of an unselected
`--operation`, `--dtype` or `--run`, and of a dtype the item's target doesn't
support. Unselected targets don't show up as skips.

Tests that compare all targets in one pass (to share one oracle call) use the
session fixtures `targets` and `accuracies`, which return the selection
itself.

### Reference targets

Selected next to NPSR targets (`--target avx2,numpy`), they show up side by
side in the ULP report. Their ULP errors are reported but never fail a test.
The bit-exact tests take `npsr_target`, so they don't run on them.

## xdist

`assert_ulp` pickles each scored record into its process's file in
`--records-dir`: `main.records`, or `<worker id>.records` on an xdist worker.
At the end of the session the main process reads them all, merges the
records of the same call, and writes the report from them.
`pytest_configure_node` sends every worker the same seed.

This is the same path with or without xdist: only the main process writes
the report, and nothing goes through execnet but the seed.

## The ULP report

`Report` writes `doc/testing/ulp-report.json` at the end of the session
(outside a checkout, `ulp-report.json` in the rootdir), a row per record: its
test, operation, target, FMA class, dtype and accuracy. Each row has the
bound, the max and mean error, the counts over the bound and outside the
limits, and the 10 worst inputs with their bits, then the first 10 outside
the limits, if any.
`spin docs` renders it on the ULP report page of the testing docs, if it
exists. The page uses the vendored Tabulator in `doc/_static/tabulator/`.

The grouping and formatting stay in Python. The page only renders the JSON,
so the viewer library can be replaced without touching the report.

```{eval-rst}
.. automodule:: numpy_sr.testing
```

```{eval-rst}
.. automodule:: numpy_sr.conftest
   :no-members:
```
