import os
import pathlib
import shutil
import signal
import sys

import click
import spin.cmds.meson as _meson

curdir = pathlib.Path(__file__).parent
rootdir = curdir.parent
toolsdir = rootdir / "tools"
sys.path.insert(0, str(toolsdir))

PACKAGE = "numpy_sr"

LINT_PATHS = ("python", ".spin", "tools/sollya")


@click.command(
    context_settings={"ignore_unknown_options": True},
    help="""🔧 Run tests

    Runs pytest on the built package. Every option goes to pytest as it is,
    the suite's own (`spin test -- --help`) and pytest's:

    \b
      spin test --target avx2,sse4
      spin test --accuracy high --seed 12345
      spin test --operation sin --dtype float32
      spin test --run regular,slow
      spin test --target sse2 -k trig -x -n auto
    """,
)
@click.argument("pytest_args", nargs=-1, type=click.UNPROCESSED)
@_meson.build_option
@_meson.build_dir_option
@click.pass_context
def test(ctx, *, pytest_args, build, build_dir):
    if build:
        ctx.invoke(_meson._get_configured_command("build"), build_dir=build_dir)
    site = _meson._set_pythonpath(build_dir)
    # Ctrl-C is pytest's to handle: it reports the failures so far
    signal.signal(signal.SIGINT, lambda *_: None)
    cmd = [sys.executable, "-P", "-m", "pytest", os.path.join(site, PACKAGE)]
    records = os.path.abspath(os.path.join(build_dir, "npsr-tests-records"))
    cmd.append(f"--records-dir={records}")
    raise SystemExit(_meson._run([*cmd, *pytest_args], sys_exit=False).returncode)


def _build(ctx, *, meson_args, build_dir, clean, **kwargs):
    # spin hands MESON_ARGS to `meson setup` only on a fresh build dir.
    configured = os.path.isdir(os.path.join(build_dir, "meson-info"))
    if meson_args and configured and not clean:
        _meson._run([*_meson._meson_cli(), "configure", build_dir, *meson_args])
    ctx.invoke(
        _meson.build, meson_args=meson_args, build_dir=build_dir, clean=clean, **kwargs
    )


build = click.Command(
    "build",
    callback=click.pass_context(_build),
    params=_meson.build.params,
    help=f"""{_meson.build.help}

    Unlike upstream, MESON_ARGS also apply to an already configured build
    dir, e.g. to narrow what the tests build:

    \b
      spin build -- -Doperation=sin
    """,
)


@click.command(help="Generate sollya c++/python based files")
@click.option("-f", "--force", is_flag=True, help="Force regenerate all files")
def sollya(*, force):
    import sollya  # type: ignore[import]

    sollya.main(force=force)


@click.command(help="📖 Build the HTML docs into doc/_build/html")
@click.argument("sphinx_args", nargs=-1)
@click.option("--clean", is_flag=True, help="Remove doc/_build before building")
@_meson.build_option
@_meson.build_dir_option
@click.pass_context
def docs(ctx, *, sphinx_args, clean, build, build_dir):
    out = rootdir / "doc" / "_build"
    if clean and out.exists():
        shutil.rmtree(out)
    sphinx = ("-m", "sphinx", "-M", "html", "doc", "doc/_build", "-W")
    ctx.invoke(
        _meson.python,
        python_args=(*sphinx, *sphinx_args),
        build=build,
        build_dir=build_dir,
    )


# TODO: lint the C++ too (clang-format), once npsr and python/_numpy_sr are clean.
@click.command(help="🧹 Run ruff and pyright")
@click.option("--fix", is_flag=True, help="Apply ruff's fixes and format in place")
@click.pass_context
def lint(ctx, *, fix):
    ruff = ("check", "--fix"), ("format",)
    if not fix:
        ruff = ("check",), ("format", "--check")
    cmds = [("ruff", *args, *LINT_PATHS) for args in ruff] + [("pyright",)]
    missing = sorted({c[0] for c in cmds if shutil.which(c[0]) is None})
    if missing:
        raise click.ClickException(f"not installed: {', '.join(missing)}")
    # pyright resolves numpy_sr and the generated _ops.py from build-install/.
    ctx.invoke(build)
    failed = [c for c in cmds if _meson._run(c, sys_exit=False).returncode]
    if failed:
        raise click.ClickException(
            f"failed: {', '.join(' '.join(c[:2]) for c in failed)}"
        )
