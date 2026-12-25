# Expand tests

Getting a new kernel `npsr::HWY_NAMESPACE::<Op>(prec, v)` in `npsr/` tested
takes two phases: bind it to Python, then test it. `<op>` is the op's
Python name and `<Op>` its kernel name.

## 1. Bind it to Python

1. `python/meson.build`: add `'<op>': '<Signature>'` to `signatures`, where
   `<Signature>` is one of the signatures in `operations.h`.
2. `meson_options.txt`: add `'<op>'` to the default of `operation`. A build
   directory that is already configured keeps its old list, so give it the
   new one: `spin build -- -Doperation=sin,cos,<op>`.

That's all the binding needs. The build adds `Operation::<Op>` (meson
passes the list to the compiler as `NPSR_OPERATIONS`), generates the op's
TU, holding every target, from `npsr-op.tmpl.cpp`, and the typed `<op>` of
`Target` and `Oracle` in `numpy_sr.target`.

The name is the Python name and the name of the NumPy ufunc the `numpy`
reference calls, so use the NumPy name, without `_`.
`operation-inl.h` binds `sr::<Op>(prec, v...)`, one vector per input of the
signature, so the kernel needs that signature.

`mpfr.cpp` binds every op through `mpfr_<op>`.

## 2. Test it

A new test module is only needed when the op needs a new test strategy.
Otherwise, add the op to the existing module that already tests its family.

The op's tests need at least:

- a bound per accuracy and dtype;
- accuracy tests that call `assert_ulp(target.<op>, x, oracle.<op>(x), bound,
  accuracy=...)`, with the `oracle` fixture;
- an `exhaustive` sweep, see [Test strategies](strategies.md);
- bit-exact tests for what must hold exactly: specials, symmetry, tiny
  inputs, and FP flags with `sr.FPEnv`.

`python/utils.py` has the input generators (`Rand`, `binades`,
`float_range`, `ulp_neighbors`, `both_signs`).

For a new module:

- write its strategy in the module docstring and add it to
  [Test strategies](strategies.md) with an `automodule`;
- add it to the `tests/` `install_sources` in `python/meson.build`. Tests
  that aren't installed don't run.
