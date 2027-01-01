hwy_proj = subproject(
  'highway',
  default_options: [
    'contrib=disabled',
    'examples=disabled',
    # 'tests' alone still pulls googletest; 'test_standalone' cuts it too.
    'tests=disabled',
    'test_standalone=true',
  ],
)
hwy_dep = hwy_proj.get_variable('hwy_dep')

cpp = meson.get_compiler('cpp')
mpfr_dep = dependency('mpfr', required: false)
mpfr_rpath = ''
if mpfr_dep.found()
  mpfr_rpath = mpfr_dep.get_variable(pkgconfig: 'libdir', default_value: '')
else
  mpfr_dep = cpp.find_library('mpfr', has_headers: ['mpfr.h'])
endif


pybind11_dep = dependency('pybind11', version: '>=3.0')

# One foreach_target TU per op, generated from npsr-op.tmpl.cpp (ops build in
# parallel and touching one op recompiles only that op), and
# NPSR_OPERATIONS for operations.h.
op_sources = []
op_list = ''
op_specs = []
foreach op, sig : operations
  op_name = op.substring(0, 1).to_upper() + op.substring(1)
  op_list += 'NPSR_OPERATION(@0@,@1@,@2@)'.format(op_name, op, sig)
  op_specs += op + ':' + sig
  op_file = 'npsr_' + op + '.cpp'
  op_sources += configure_file(
    input: 'npsr-op.tmpl.cpp',
    output: op_file,
    configuration: {
      'OP': op_name,
      # Found through npsr_inc's build-root include dir.
      'SELF': 'python/_numpy_sr' / op_file,
    },
  )
endforeach
op_cpp_args = ['-DNPSR_OPERATIONS=' + op_list]
# Highway's meson build keeps this define to itself; without it Arm and POWER
# on the BSDs get no runtime dispatch, only the baseline target.
if cpp.has_function('elf_aux_info', prefix: '#include <sys/auxv.h>')
  op_cpp_args += '-DHWY_HAVE_ELF_AUX_INFO'
endif
# We test with -fno-trapping-math: npsr handles its own FP errors, so the build
# has to be tested against this flag. Clang performs poorly with trapping math,
# and the design of npsr allows building NumPy with -fno-trapping-math.
op_cpp_args += cpp.get_supported_arguments('-fno-trapping-math')

# The ops as typed protocols, for numpy_sr.target.
custom_target(
  '_ops.py',
  output: '_ops.py',
  command: [py, files('gen_ops.py'), '@OUTPUT@', op_specs],
  install: true,
  install_dir: py.get_install_dir() / 'numpy_sr',
)

py.extension_module(
  '_numpy_sr',
  ['module.cpp', 'mpfr.cpp', 'ulp.cpp'] + op_sources,
  include_directories: npsr_inc,
  cpp_args: op_cpp_args,
  dependencies: [pybind11_dep, hwy_dep, mpfr_dep],
  install_rpath: mpfr_rpath,
  # pybind11's namespace is hidden; matching it keeps our own glue types from
  # out-scoping their members (PYBIND11_MODULE still exports PyInit_).
  gnu_symbol_visibility: 'hidden',
  subdir: 'numpy_sr',
  install: true,
)
