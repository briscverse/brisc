import os
import pickle
import shutil
import subprocess
import sys
import sysconfig
import platform
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import numpy as np


class BuildExt(build_ext):
    def build_extensions(self):
        # Cythonize each .pyx file once in parallel in a `python -c`
        # subprocess (avoiding worker processes re-running setup.py), then
        # reuse the generated .cpp across all architecture variants
        shared_module, = [ext for ext in self.extensions
                          if ext.name == 'brisc._cyshared']
        os.makedirs(self.build_temp, exist_ok=True)
        shared_module.sources = ['_cyshared.cpp']

        seen_sources = set()
        cython_modules = [shared_module]
        for ext in self.extensions:
            if ext is shared_module:
                continue
            source = ext.sources[0]
            if source not in seen_sources:
                seen_sources.add(source)
                base_name = ext.name.rsplit('.', 1)[-1]
                cython_modules.append(Extension(
                    name=f'brisc.{base_name}', sources=[source],
                    include_dirs=ext.include_dirs,
                    define_macros=ext.define_macros,
                    py_limited_api=ext.py_limited_api,
                    language=ext.language))

        cython_build_dir = os.path.join(self.build_temp, '_cython')
        sources_map_path = os.path.join(self.build_temp, '_cython_sources.pkl')
        subprocess.run(
            [sys.executable, '-c',
             'import pickle, sys; '
             'from Cython.Build import cythonize; '
             'from Cython.Compiler import Options; '
             'Options.emit_code_comments = False; '
             'kwargs, out_path = pickle.load(sys.stdin.buffer); '
             'exts = cythonize(**kwargs); '
             'open(out_path, "wb").write(pickle.dumps('
             '{e.name: e.sources for e in exts}))'],
            input=pickle.dumps((dict(
                module_list=cython_modules, build_dir=cython_build_dir,
                nthreads=self.parallel,
                shared_utility_qualified_name='brisc._cyshared',
                cplus=True, compiler_directives=cython_directives),
                sources_map_path)),
            check=True)
        with open(sources_map_path, 'rb') as f:
            cython_sources = pickle.load(f)

        for ext in self.extensions:
            if ext is shared_module:
                ext.sources = cython_sources['brisc._cyshared']
                continue
            parts = ext.name.split('.')
            base_name = parts[-1]
            variant_name = parts[1] if len(parts) == 3 else ''
            generated_cpp = cython_sources[f'brisc.{base_name}'][0]
            if variant_name:
                variant_dir = os.path.join(self.build_temp, variant_name)
                os.makedirs(variant_dir, exist_ok=True)
                variant_cpp = os.path.join(variant_dir, f'{base_name}.cpp')
                if not os.path.exists(variant_cpp) or \
                        os.path.getmtime(generated_cpp) != \
                        os.path.getmtime(variant_cpp):
                    shutil.copy2(generated_cpp, variant_cpp)
                ext.sources = [variant_cpp]
            else:
                ext.sources = [generated_cpp]

        # Compile largest .cpp files first (LPT scheduling) to minimize tail
        # latency during parallel builds
        self.extensions.sort(
            key=lambda ext: sum(os.path.getsize(s) for s in ext.sources),
            reverse=True)

        # Avoid "cl : Command line warning D9025 : overriding '/W3' with '/W4'"
        # on Windows, and skip /GL + /LTCG since each extension is a single
        # translation unit (so LTCG just adds link-time codegen overhead)
        if self.compiler.compiler_type == 'msvc':
            if not self.compiler.initialized:
                self.compiler.initialize()
            self.compiler.compile_options = [
                opt for opt in self.compiler.compile_options
                if opt not in ('/W3', '/GL')]
            self.compiler.ldflags_shared = [
                opt for opt in self.compiler.ldflags_shared
                if opt != '/LTCG']
        else:
            # Let the compiler assume signed integer overflow never happens by
            # removing -fwrapv and -fno-strict-overflow, which may be inherited
            # from Python's CFLAGS. (Removing them is more robust than
            # overriding them on Clang.)
            for attr in ('compiler', 'compiler_so', 'compiler_cxx',
                         'compiler_so_cxx'):
                command = getattr(self.compiler, attr, None)
                if command is None:
                    continue
                setattr(self.compiler, attr, [
                    arg for arg in command
                    if arg not in ('-fwrapv', '-fno-strict-overflow')])

        # Avoid "ld: warning: duplicate -rpath '<path>' ignored" on Mac
        for attr in ('linker_so', 'linker_so_cxx'):
            linker = getattr(self.compiler, attr, None)
            if linker is None:
                continue
            seen = set()
            deduplicated = []
            for arg in linker:
                if arg.startswith('-Wl,-rpath,'):
                    if arg in seen:
                        continue
                    seen.add(arg)
                deduplicated.append(arg)
            setattr(self.compiler, attr, deduplicated)
        super().build_extensions()


windows = sys.platform == 'win32'
mac = sys.platform == 'darwin'
linux = sys.platform == 'linux'
machine = platform.machine().lower()

if windows:
    # MSVC sets VSCMD_ARG_TGT_ARCH during cross-compilation (e.g. to `'arm64'`)
    win_target = os.environ.get('VSCMD_ARG_TGT_ARCH', machine).lower()
    if win_target in ['x86_64', 'amd64', 'x64']:  # 'x64' is for conda
        variants = [('x86_64_v2', ()),
                    ('x86_64_v3', ('/arch:AVX2',)),
                    ('x86_64_v4', ('/arch:AVX512', '/D__AVX512VNNI__'))]
    elif win_target == 'arm64':
        # MSVC doesn't define ARM feature macros so need to explicitly specify
        # /D__ARM_FEATURE_MATMUL_INT8
        variants = [('arm_v8_2a', ('/arch:armv8.2',)),
                    ('arm_v8_6a', ('/arch:armv8.6',
                                   '/D__ARM_FEATURE_MATMUL_INT8'))]
    else:
        raise RuntimeError(f'unsupported architecture {win_target!r}')
elif mac:
    # Once x86 Macs become obsolete, remove the if branch
    if os.environ.get('ARCHFLAGS', machine).endswith('x86_64'):
        variants = [('x86_64_v2', ('-march=x86-64-v2',)),
                    ('x86_64_v3', ('-march=x86-64-v3',)),
                    ('x86_64_v4', ('-march=x86-64-v4', '-mavx512vnni'))]
    else:
        # The baseline is M1; M2 and later are ARMv8.6-A
        variants = [('', ()), ('arm_v8_6a', ('-march=armv8.6-a',))]
elif linux:
    if machine in ['x86_64', 'amd64']:
        variants = [('x86_64_v2', ('-march=x86-64-v2',)),
                    ('x86_64_v3', ('-march=x86-64-v3',)),
                    ('x86_64_v4', ('-march=x86-64-v4', '-mavx512vnni'))]
    elif machine == 'aarch64':
        variants = [('arm_v8_2a', ('-march=armv8.2-a',)),
                    ('arm_v8_2a_sve_i8mm', ('-march=armv8.2-a+sve+i8mm',))]
    else:
        raise RuntimeError(f'unsupported architecture {machine!r}')
else:
    raise RuntimeError(f'unsupported platform {sys.platform!r}')

extensions = []
source_directory = 'brisc'
source_files = sorted(os.listdir(source_directory))
pyx_files = [f for f in source_files if f.endswith('.pyx')]
cython_directives = {'language_level': '3', 'boundscheck': False,
                     'wraparound': False, 'cdivision': True,
                     'initializedcheck': False, 'warn.undeclared': False}

# Use Cython's Limited API so we can get away with compiling a single wheel for
# all Python versions
limited_api = not sysconfig.get_config_var('Py_GIL_DISABLED')
define_macros = [('NPY_NO_DEPRECATED_API', 'NPY_1_17_API_VERSION')]
if limited_api:
    define_macros.append(('Py_LIMITED_API', '0x030B0000'))

try:
    for variant_name, march_flags in variants:
        if windows:
            compiler_flags = [
                '/O2', '/fp:fast', '/std:c++17', '/openmp:llvm',
                '/Zc:__cplusplus',
                # Baseline warnings
                '/W4', '/WX',
                # Don't warn inside Python and NumPy headers
                '/external:W0',
                f'/external:I{sysconfig.get_paths()["include"]}',
                f'/external:I{np.get_include()}',
                # Suppress specific warnings
                '/wd4018',  # signed/unsigned mismatch
                '/wd4060',  # switch statement contains no case/default labels
                '/wd4125',  # decimal digit terminates octal escape sequence
                '/wd4127',  # conditional expression is constant
                '/wd4146',  # unary minus applied to unsigned type
                '/wd4244',  # conversion with possible loss of data
                '/wd4245',  # signed/unsigned mismatch
                '/wd4267',  # conversion from size_t to int
                '/wd4310',  # cast truncates constant value
                '/wd4319',  # zero-extending the result of ~
                '/wd4389',  # signed/unsigned mismatch
                '/wd4456',  # declaration hides previous local declaration
                '/wd4551',  # function call missing argument list
                '/wd4701',  # potentially uninitialized local variable used
                '/wd4702',  # unreachable code
                '/wd4703',  # potentially uninitialized local pointer used
                '/wd4723']  # potential divide by 0
            linker_flags = ['/OPT:REF', '/OPT:ICF']
        elif mac:
            omp_base = os.environ.get('PREFIX')  # set by conda-build
            if not omp_base:
                # Point to the OpenMP folder downloaded in pyproject.toml
                # Once x86 Macs become obsolete, remove the 'openmp_x86_64'
                # branch and just do `os.path.abspath('openmp')`
                omp_base = os.path.abspath(
                    'openmp_x86_64'
                    if os.environ.get('ARCHFLAGS', machine).endswith('x86_64')
                    else 'openmp')
            compiler_flags = [
                '-O3', '-ffast-math', '-std=c++17', '-g0', '-Xpreprocessor',
                '-fopenmp', '-fvisibility=hidden',
                '-fvisibility-inlines-hidden',
                f'-I{omp_base}/include',
                # Baseline warnings
                '-Wall', '-Wextra', '-Werror', '-Wno-uninitialized',
                '-Wno-ignored-qualifiers', '-Wno-unreachable-code',
                '-Wno-missing-field-initializers',
                # Clang (but not GCC) warns on unused `static inline` functions
                '-Wno-unused-function',
                # Floating-point warnings
                '-Wfloat-conversion', '-Wimplicit-float-conversion',
                '-Wno-implicit-int-float-conversion']
            linker_flags = ['-lomp', f'-L{omp_base}/lib',
                            f'-Wl,-rpath,{omp_base}/lib', '-Wl,-S']
        else:
            compiler_flags = [
                '-Ofast', '-funroll-loops', '-std=c++17', '-g0', '-fopenmp',
                '-fvisibility=hidden', '-fvisibility-inlines-hidden',
                # Baseline warnings
                '-Wall', '-Wextra', '-Werror', '-Wno-uninitialized',
                '-Wno-maybe-uninitialized', '-Wno-ignored-qualifiers',
                '-Wno-missing-field-initializers',
                # Floating-point warnings
                '-Wdouble-promotion', '-Wfloat-conversion',
                # Typo/copy-paste warnings
                '-Wduplicated-cond', '-Wduplicated-branches', '-Wlogical-op',
                # Out-of-bounds warnings
                '-Warray-bounds=2', '-Wstringop-overflow=4',
                # C++ and optimizer warnings
                '-Wsign-promo']
            linker_flags = ['-fopenmp', '-s']
        if march_flags:
            compiler_flags.extend(march_flags)
        if variant_name == variants[0][0]:
            # Put Cython's runtime support code into a single shared module
            extensions.append(Extension(
                name='brisc._cyshared', sources=[],
                define_macros=define_macros, py_limited_api=limited_api,
                extra_compile_args=compiler_flags,
                extra_link_args=linker_flags))
        # normalize.pyx must be compiled without reassociation, which would
        # break log1p()'s rounding correction and can order the same sum
        # differently in the CSR and CSC loops, and without reciprocal math or
        # finite-math assumptions, which let Clang and GCC respectively replace
        # vectorized (but not scalar) division with a reciprocal approximation
        # that is less accurate and, in log1p(), slower. MSVC can't disable
        # these individually, so it uses /fp:precise instead of /fp:fast.
        if windows:
            normalize_compiler_flags = [
                '/fp:precise' if flag == '/fp:fast' else flag
                for flag in compiler_flags]
        else:
            normalize_compiler_flags = compiler_flags + [
                '-fno-associative-math', '-fno-reciprocal-math',
                '-fno-finite-math-only']
        if variant_name:
            # Create an empty package directory for this variant so setuptools
            # includes `brisc/<variant>/__init__.py` in the wheel
            variant_dir = os.path.join(source_directory, variant_name)
            os.makedirs(variant_dir, exist_ok=True)
            with open(os.path.join(variant_dir, '__init__.py'), 'w') as f:
                pass
        for pyx in pyx_files:
            base_name = pyx.removesuffix('.pyx')
            ext_name = f'brisc.{variant_name}.{base_name}' \
                if variant_name else f'brisc.{base_name}'
            source_path = os.path.join(source_directory, pyx)
            extensions.append(Extension(
                name=ext_name, sources=[source_path],
                include_dirs=[np.get_include()],
                define_macros=define_macros,
                py_limited_api=limited_api,
                extra_compile_args=normalize_compiler_flags \
                    if base_name == 'normalize' else compiler_flags,
                extra_link_args=linker_flags, language='c++'))
    # Build in parallel (setuptools defaults to serial)
    num_cpus = len(os.sched_getaffinity(0)) \
        if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    options = {'build_ext': {'parallel': num_cpus}}
    if limited_api:
        options['bdist_wheel'] = {'py_limited_api': 'cp311'}
    setup(ext_modules=extensions, cmdclass={'build_ext': BuildExt},
          options=options)
finally:
    # Remove the temporary variant package directories
    for variant_name, _ in variants:
        if variant_name:
            variant_dir = os.path.join(source_directory, variant_name)
            shutil.rmtree(variant_dir, ignore_errors=True)
