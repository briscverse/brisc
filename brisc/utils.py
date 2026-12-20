from __future__ import annotations

# Python utility functions

import ctypes
import h5py
import importlib
import numpy as np
import os
import platform
import polars as pl
import re
import signal
import sys
import threading
import warnings
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import reduce
from typing import Any, Literal, Sequence, Union
from .type_aliases import Color


FLOAT_DTYPES = pl.Float16, pl.Float32, pl.Float64
INTEGER_DTYPES = pl.Int8, pl.UInt8, pl.Int16, pl.UInt16, pl.Int32, pl.UInt32, \
    pl.Int64, pl.UInt64, pl.Int128, pl.UInt128
NUMERIC_DTYPES = FLOAT_DTYPES + INTEGER_DTYPES

# The NumPy data types supported for count matrices (`X`)
X_DTYPES = frozenset(map(np.dtype, (
    np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
    np.float32, np.float64)))

# The NumPy data types `cast()`, `concatenate()`, `sparse_major_stack()` and
# `sparse_minor_stack()` can cast between
CASTABLE_DTYPES = X_DTYPES | frozenset(map(np.dtype, (
    np.bool_, np.int8, np.uint8)))


def import_cython(imports: dict[str, Union[str, Sequence[str]]]) -> None:
    """
    Dynamically import Cython functions into the caller's namespace based on
    CPU architecture.

    Args:
        imports: a dictionary mapping module names to a function name or
                 sequence of function names to import
    """
    variant_name = ''
    machine = platform.machine().lower()
    if machine in ('x86_64', 'amd64'):
        from numpy._core._multiarray_umath import __cpu_features__ as cpu
        variant_name = 'x86_64_v4' \
            if (cpu.get('AVX512_SKX') and cpu.get('AVX512VNNI')) else \
            'x86_64_v3' if cpu.get('AVX2') else 'x86_64_v2'
    elif machine == 'aarch64':
        from numpy._core._multiarray_umath import __cpu_features__ as cpu
        if cpu.get('SVE') and cpu.get('ASIMDDP'):
            variant_name = 'sve'
    caller_globals = sys._getframe(1).f_globals
    prefix = f'brisc.{variant_name}' if variant_name else 'brisc'
    for module_name, function_names in imports.items():
        module = importlib.import_module(f'{prefix}.{module_name}')
        if isinstance(function_names, str):
            caller_globals[function_names] = getattr(module, function_names)
        else:
            for function_name in function_names:
                caller_globals[function_name] = getattr(module, function_name)


import_cython({'cyutils': (
    'bin_count', 'cast', 'concatenate_dense', 'concatenate_dense_cols',
    'csr_hstack', 'csr_hstack_indptr', 'csr_vstack_subset_cols',
    'csr_vstack_subset_cols_indptr', 'get_count_at_least_threshold_csr',
    'get_omp_dynamic', 'get_omp_thread_limit', 'getnnz_csr',
    'getnnz_at_least_threshold_csr', 'greater_than_or_equal', 'has_duplicates',
    'init_blas', 'numa_zeros', 'parallel_backproject_2d_cython',
    'parallel_cumsum', 'parallel_subset_1d_cython',
    'parallel_subset_2d_cython', 'split_by_group', 'subsample_grouped',
    'subsample_ungrouped', 'weighted_bin_count_float',
    'weighted_bin_count_uint')})
from .threadpoolctl import _resolve_blas_and_lapack
init_blas(*_resolve_blas_and_lapack()[1:])


def max_threads() -> int:
    """
    Return the maximum number of OpenMP threads available, equal to
    `min(os.cpu_count(), omp_get_thread_limit())`.
    """
    cpu_count = os.cpu_count() or 1
    omp_limit = get_omp_thread_limit()
    return min(cpu_count, omp_limit) if omp_limit > 0 else cpu_count


def process_num_threads(num_threads: int | np.integer | None,
                        *,
                        default: int | None = None,
                        allow_none: bool = False,
                        num_bytes: int | None = None) -> int:
    """
    Validate `num_threads` against `os.cpu_count()` and OpenMP's thread limit
    (`omp_get_thread_limit()`), returning the number of threads to use.

    Args:
        num_threads: a positive integer, -1 (use all available threads), or
                     `None` (use `default`, when `default` is not `None`)
        default: value to return when `num_threads is None`
        allow_none: whether to include `None` in error messages even if
                    `default` is `None`
        num_bytes: if specified, cap the returned thread count so each thread
                   handles at least `min_bytes_per_thread` bytes, avoiding
                   OpenMP overhead and NUMA huge-page splitting on small arrays

    Returns:
        The validated number of threads.
    """
    if num_threads is None and default is not None:
        num_threads = default
    expected = 'a positive integer, -1, or None' \
        if (default is not None or allow_none) else 'a positive integer or -1'
    check_type(num_threads, 'num_threads', int, expected)
    if num_threads == -1:
        num_threads = max_threads()
    cpu_count = os.cpu_count() or 1
    omp_limit = get_omp_thread_limit()
    num_threads = int(num_threads)
    if num_threads <= 0:
        error_message = \
            f'num_threads is {num_threads:,}, but must be {expected}'
        raise ValueError(error_message)
    if num_threads > cpu_count:
        error_message = (
            f'num_threads is {num_threads:,}, but must be at most '
            f'os.cpu_count() ({cpu_count:,})')
        raise ValueError(error_message)
    if omp_limit > 0 and num_threads > omp_limit:
        error_message = (
            f'num_threads is {num_threads:,}, but OpenMP is limited to '
            f'{omp_limit:,} {plural("thread", omp_limit)} (e.g. via the '
            f'OMP_THREAD_LIMIT environment variable)')
        raise ValueError(error_message)
    if num_threads > 1 and get_omp_dynamic():
        error_message = (
            'OpenMP dynamic thread adjustment is enabled (e.g. via the '
            'OMP_DYNAMIC environment variable), which is not supported when '
            'num_threads > 1 because it can silently give fewer threads than '
            'requested and cause hangs or incorrect results; unset '
            'OMP_DYNAMIC (or set OMP_DYNAMIC=false) before starting Python, '
            'or pass num_threads=1')
        raise RuntimeError(error_message)
    if num_bytes is not None:
        min_bytes_per_thread = 16 * 1024 * 1024
        num_threads = \
            min(num_threads, max(1, num_bytes // min_bytes_per_thread))
    return num_threads


def array_equal(a1: np.ndarray, a2: np.ndarray) -> bool:
    """
    Tests whether two NumPy arrays are equal. NaNs will always compare equal.

    Args:
        a1: the first input array
        a2: the second input array

    Returns:
        Whether the two arrays are equal.
    """
    return np.array_equal(
        a1, a2, equal_nan=a1.dtype.kind in 'fc' and a2.dtype.kind in 'fc')


def bincount(x: np.ndarray[np.dtype[np.integer]],
             *,
             num_bins: int | np.integer,
             num_threads: int | np.integer,
             counts: np.ndarray[np.dtype[np.uint32]] | None = None) -> \
        np.ndarray[np.uint32]:
    """
    A faster version of `numpy.bincount` for integer data that uses a fixed
    number of bins, lacks weights and supports multithreading.

    Args:
        x: a 1D NumPy array of non-negative 32- or 64-bit integers
        num_bins: the number of bins
        num_threads: the number of threads to use when counting
        counts: an optional preallocated array to store the bin counts in;
                assumed to be the correct size

    Returns:
        A 1D `uint32` NumPy array of length `num_bins`, containing the bin
        counts.
    """
    if counts is None:
        counts = np.empty(num_bins, dtype=np.uint32)
    bin_count(arr=bitview(x), counts=counts, num_threads=num_threads)
    return counts


def bitview(arr: np.ndarray) -> np.ndarray:
    """
    Creates a zero-copy view of a NumPy array as unsigned integers based on its
    bit width.

    This facilitates Cython "type erasure", allowing memory-movement operations
    to be compiled for just three fused types (uint16, uint32 and uint64)
    rather than generating separate machine code for every possible 16-, 32-
    and 64-bit numeric type (int16, uint16, float32, float64, int32, int64,
    uint32, uint64), vastly reducing Cython compilation time and binary size.

    Args:
        arr: the input array

    Returns:
        A view of the input array as `np.uint16` (if 16-bit), `np.uint32`
        (if 32-bit) or `np.uint64` (if 64-bit).
    """
    itemsize = arr.itemsize
    if itemsize == 2:
        return arr.view(np.uint16)
    elif itemsize == 4:
        return arr.view(np.uint32)
    elif itemsize == 8:
        return arr.view(np.uint64)
    else:
        error_message = (
            f'X has unsupported type {arr.dtype!r} (size {itemsize} bytes); '
            'use .cast_X(dtype) to cast to a 16-, 32- or 64-bit data type')
        raise TypeError(error_message)


def unsigned_view(arr: np.ndarray) -> np.ndarray:
    """
    Creates a zero-copy unsigned view of a signed integer NumPy array, leaving
    unsigned integer and floating-point arrays unchanged.

    This further facilitates Cython "type erasure": when operating on
    non-negative counts or sign-agnostic operations, we can compile for
    `unsigned_numeric` (5 types) instead of `numeric` (8 types), leaving out
    the 3 signed integer types.
    """
    return bitview(arr) if arr.dtype.kind == 'i' else arr


def bonferroni(pvalues: pl.Expr) -> pl.Expr:
    """
    Performs Bonferroni correction on a polars expression of p-values.

    Args:
        pvalues: a polars expression; may contain missing data

    Returns:
        A polars expression of Bonferroni-corrected p-values.
    """
    return (pvalues * (pvalues.len() - pvalues.null_count()))\
        .clip(upper_bound=1)


def cast_to_Enum(series: pl.Series, enum_type: pl.Enum) -> pl.Series:
    """
    Cast a polars Enum or Categorical Series to a new Enum type. All values
    present in the Series must be categories of the new Enum type (not
    checked); values that are not become `null`.

    Args:
        series: a polars Series of Enum or Categorical data type
        enum_type: the Enum data type to cast to

    Returns:
        The cast Series.
    """
    if series.dtype != pl.Enum:
        return series.cast(enum_type)

    # Look up each old category's code in the new Enum; unused old categories
    # that are absent from the new Enum map to `null`
    lookup = \
        series.dtype.categories.cast(enum_type, strict=False).to_physical()
    return lookup.gather(series.to_physical()).cat.to(enum_type)\
        .alias(series.name)


def check_bounds(variable: Any,
                 variable_name: str,
                 lower_bound: int | np.integer | None = None,
                 upper_bound: int | np.integer | None = None,
                 *,
                 left_open: bool = False,
                 right_open: bool = False) -> None:
    """
    Check whether `variable` is between lower bound and upper bound, inclusive.

    Args:
        variable: the variable to be checked
        variable_name: the name of the variable, used in the error message
        lower_bound: the smallest allowed value for variable, or None to only
                     require variable to be at least INT32_MIN (for integers)
                     or -FLT_MAX (for floats)
        upper_bound: the largest allowed value for variable, or None to only
                     require variable to be at most UINT32_MAX (for integers)
                     or FLT_MAX (for floats)
        left_open: if True, require variable to be strictly greater than
                   lower_bound, rather than >= lower_bound; has no effect if
                   lower_bound is None
        right_open: if True, require variable to be strictly less than
                    upper_bound, rather than <= upper_bound; has no effect if
                    upper_bound is None
    """
    if variable != variable:
        error_message = f'{variable_name} cannot be NaN'
        raise ValueError(error_message)
    if isinstance(variable, (int, np.integer)):
        if lower_bound is None and variable < -2_147_483_648:
            error_message = (
                f'{variable_name} is {variable:,}, but must be ≥ '
                f'-2,147,483,648 (INT32_MIN)')
            raise ValueError(error_message)
        if upper_bound is None and variable > 4_294_967_295:
            error_message = (
                f'{variable_name} is {variable:,}, but must be ≤ '
                f'4,294,967,295 (UINT32_MAX)')
            raise ValueError(error_message)
    else:
        if lower_bound is None and \
                variable < -340282346638528859811704183484516925440:
            error_message = (
                f'{variable_name} is {variable}, but must be ≥ -FLT_MAX '
                f'(~-3.4 × 10^38)')
            raise ValueError(error_message)
        if upper_bound is None and \
                variable > 340282346638528859811704183484516925440:
            error_message = (
                f'{variable_name} is {variable}, but must be ≤ FLT_MAX '
                f'(~3.4 × 10^38)')
            raise ValueError(error_message)
    if lower_bound is not None and (variable <= lower_bound if left_open
                                    else variable < lower_bound) or \
            upper_bound is not None and (variable >= upper_bound if right_open
                                         else variable > upper_bound):
        error_message = f'{variable_name} is {variable:,}, but must be'
        if lower_bound is not None:
            error_message += f' {">" if left_open else "≥"} {lower_bound:,}'
            if upper_bound is not None:
                error_message += ' and'
        if upper_bound is not None:
            error_message += f' {"<" if right_open else "≤"} {upper_bound:,}'
        raise ValueError(error_message)


def check_concatenable(dtypes: Iterable[np.dtype],
                        output_dtype: np.dtype) -> None:
    """
    Check that arrays with data types `dtypes` can be concatenated into an
    array with data type `output_dtype`. Any data type is allowed except
    object, which can't be copied without updating reference counts, but only
    data types in `CASTABLE_DTYPES` can be cast.

    Args:
        dtypes: the data types of the arrays to be concatenated
        output_dtype: the data type of the concatenated array
    """
    if output_dtype.hasobject:
        error_message = 'arrays with object data types cannot be concatenated'
        raise TypeError(error_message)
    for dtype in dtypes:
        if dtype != output_dtype and (dtype not in CASTABLE_DTYPES or
                                      output_dtype not in CASTABLE_DTYPES):
            error_message = (
                f'cannot cast {dtype} to {output_dtype} when concatenating: '
                f'only boolean, integer, float32 and float64 data types can '
                f'be cast')
            raise TypeError(error_message)


def check_dtype(series: pl.Series,
                series_name: str,
                expected_dtypes: pl.datatypes.classes.DataTypeClass | str |
                                 tuple[pl.datatypes.classes.DataTypeClass |
                                       str, ...]) -> None:
    """
    Check whether `series` has the expected polars dtype.

    Args:
        series: the polars Series to be checked
        series_name: the name of the variable, used in the error message
        expected_dtypes: the expected dtype or dtypes. Specify the string
                        `'integer'` to include all integer dtypes, and
                        `'floating-point'` to include all floating-point
                        dtypes.
    """
    base_type = series.dtype.base_type()
    if not isinstance(expected_dtypes, tuple):
        expected_dtypes = expected_dtypes,
    for expected_type in expected_dtypes:
        if base_type == expected_type or expected_type == 'integer' and \
                base_type in INTEGER_DTYPES or \
                expected_type == 'floating-point' and \
                base_type in FLOAT_DTYPES:
            return
    if len(expected_dtypes) == 1:
        expected_dtypes = str(expected_dtypes[0])
    elif len(expected_dtypes) == 2:
        expected_dtypes = ' or '.join(map(str, expected_dtypes))
    else:
        expected_dtypes = ', '.join(map(str, expected_dtypes[:-1])) + \
                          ', or ' + str(expected_dtypes[-1])
    error_message = (
        f'{series_name} must be {expected_dtypes}, but has data type '
        f'{base_type!r}')
    raise TypeError(error_message)


def check_R_variable_name(
        R_variable_name: str,
        variable_name: str,
        R_keywords: set[str] = {
            'if', 'else', 'repeat', 'while', 'function', 'for', 'in', 'next',
            'break', 'TRUE', 'FALSE', 'NULL', 'Inf', 'NaN', 'NA',
            'NA_integer_', 'NA_real_', 'NA_complex_', 'NA_character_',
            '...'}) -> None:
    """
    Check whether `R_variable_name` is a valid variable name in R.

    Args:
        R_variable_name: the R variable name to be checked
        variable_name: the name of the Python variable the R variable name
                       `R_variable_name` is stored in
        R_keywords: the set of R reserved keywords to check against
    """
    if not R_variable_name:
        error_message = f'{variable_name} is an empty string'
        raise ValueError(error_message)
    if R_variable_name[0] == '.':
        if len(R_variable_name) > 1 and R_variable_name[1].isdigit():
            error_message = (
                f'{variable_name} {R_variable_name!r} starts with a period '
                f'followed by a digit, which is not a valid R variable name')
            raise ValueError(error_message)
    elif not (R_variable_name[0].isascii() and R_variable_name[0].isalpha()):
        error_message = (
            f'{variable_name} {R_variable_name!r} must start with a letter or '
            f'period')
        raise ValueError(error_message)
    if not re.fullmatch(r'[\w.]*', R_variable_name[1:], re.ASCII):
        invalid_characters = \
            sorted(set(re.findall(r'[^\w.]',
                                  ''.join(dict.fromkeys(R_variable_name)),
                                  re.ASCII)))
        if len(invalid_characters) == 1:
            description = f"the character '{invalid_characters[0]}'"
        else:
            description = f"the characters " + ", ".join(
                f"'{character}'" for character in invalid_characters[:-1]) + \
                f" and '{invalid_characters[-1]}'"
        error_message = (
            f'{variable_name} {R_variable_name!r} contains {description}, but '
            f'must contain only letters, numbers, periods and underscores')
        raise ValueError(error_message)
    if R_variable_name in R_keywords or (R_variable_name.startswith('..') and
                                         R_variable_name[2:].isdigit()):
        error_message = (
            f'{variable_name} {R_variable_name!r} is a reserved keyword in R, '
            f'and cannot be used as a variable name')
        raise ValueError(error_message)


def check_seed(seed: Any,
               variable_name: str = 'seed',
               *,
               allow_negative: bool = True) -> None:
    """
    Check that `seed` is an integer within `[-2**63, 2**63 - 1]` (or
    `[0, 2**63 - 1]` when `allow_negative=False`).

    Args:
        seed: the seed to be checked
        variable_name: the name of the variable, used in the error message
        allow_negative: whether negative seeds are allowed
    """
    check_type(seed, variable_name, int, 'an integer')
    lower_bound = -9_223_372_036_854_775_808 if allow_negative else 0
    check_bounds(seed, variable_name, lower_bound, 9_223_372_036_854_775_807)


def check_type(variable: Any, variable_name: str,
               expected_types: type | tuple[type, ...],
               expected_type_name: str) -> None:
    """
    Check whether `variable` has the expected type.

    Args:
        variable: the variable to be checked
        variable_name: the name of the variable, used in the error message
        expected_types: the expected type or types (specifying int, float, or
                        bool also implicitly includes their NumPy equivalents)
        expected_type_name: the name of the expected type, used in the error
                            message (e.g. 'a polars DataFrame')
    """
    if isinstance(variable, expected_types):
        return
    if not isinstance(expected_types, tuple):
        expected_types = expected_types,
    for t in expected_types:
        if t is int:
            if isinstance(variable, np.integer):
                return
        elif t is float:
            if isinstance(variable, np.floating):
                return
        elif t is bool:
            if isinstance(variable, np.bool_):
                return
    error_message = (
        f'{variable_name} must be {expected_type_name}, but has type '
        f'{type(variable).__name__!r}')
    raise TypeError(error_message)


def check_types(variable: Iterable[Any],
                variable_name: str,
                expected_types: type | tuple[type, ...],
                expected_type_name: str):
    """
    Check whether all elements of `variable` are of the expected type(s).

    Args:
        variable: the variable to be checked
        variable_name: the name of the variable, used in the error message
        expected_types: the expected type or types
        expected_type_name: the name of the expected type, used in the error
                            message (e.g. 'polars DataFrames')
    """
    if not isinstance(expected_types, tuple):
        expected_types = expected_types,
    for element in variable:
        if not isinstance(element, expected_types):
            for t in expected_types:
                if t is int:
                    if isinstance(element, np.integer):
                        break
                elif t is float:
                    if isinstance(element, np.floating):
                        break
                elif t is bool:
                    if isinstance(element, np.bool_):
                        break
            else:
                error_message = (
                    f'all elements of {variable_name} must be '
                    f'{expected_type_name}, but it contains an element of '
                    f'type {type(element).__name__!r}')
                raise TypeError(error_message)


def check_unique_names(series: pl.Series,
                       series_name: str,
                       num_threads: int,
                       *,
                       suffix: str = ' after concatenation') -> None:
    """
    Verify that `series` has no duplicate values, raising `ValueError` with the
    exact duplicate count if it does. For large series with multiple threads,
    hashes chunks in parallel in Polars and checks for duplicate 64-bit hashes
    in parallel, falling back to exact `n_unique()` whenever a duplicate or
    hash collision is found.

    Args:
        series: the Series to be checked
        series_name: the name of the series (e.g. `obs_names` or `var_names`)
        num_threads: the number of threads to use when checking large Series
        suffix: optional suffix to append to the duplicate error message
    """
    length = len(series)
    min_elements_per_thread = 250_000
    num_workers = min(num_threads, length // min_elements_per_thread, 64)
    if num_workers > 1:
        chunk_size = (length + num_workers - 1) // num_workers
        slices = [
            chunk.slice(start, chunk_size)
            for chunk in series.get_chunks()
            for start in range(0, len(chunk), chunk_size)]
        has_nulls = series.null_count() > 0
        with ThreadPoolExecutor(
                max_workers=min(len(slices), num_workers)) as executor:
            hash_chunks = list(executor.map(
                lambda chunk: (chunk.hash().fill_null(0) if has_nulls else
                               chunk.hash()).to_numpy(),
                slices))
        hashes = concatenate(hash_chunks, num_threads=num_threads)
        if not has_duplicates(hashes, num_workers):
            return
    num_unique = series.rechunk().n_unique() \
        if series.n_chunks() > 1 else series.n_unique()
    if num_unique < length:
        error_message = (
            f'{series_name} contains {length - num_unique:,} duplicates'
            f'{suffix}')
        raise ValueError(error_message)


def concatenate(arrays: Sequence[np.ndarray] | Sequence[np.ndarray],
                *,
                num_threads: int,
                output_dtype: np.typing.DTypeLike | None = None,
                axis: int = 0,
                row_indices: Sequence[np.ndarray | None] | None = None,
                col_indices: Sequence[np.ndarray | None] | None = None) -> \
        np.ndarray | np.ndarray:
    """
    Concatenate 1D or 2D C-contiguous dense arrays.

    Equivalent to `np.concatenate(axis=axis)`, but supports multithreading and
    optional per-array row/column subsetting without intermediate copies.

    Args:
        arrays: the arrays to concatenate
        num_threads: the number of threads to use when concatenating
        output_dtype: an optional dtype to enforce for the output array. If
                      not specified, will be inferred via `np.result_type()`
        axis: axis along which to concatenate (0 or 1; axis=1 requires 2D
              arrays)
        row_indices: optional per-array `uint32` row index arrays (or `None` if
                     unchanged) for 2D arrays
        col_indices: optional per-array `uint32` column index arrays (or `None`
                     if unchanged) when `axis=0`

    Returns:
        The concatenated array.
    """
    ndim = arrays[0].ndim
    if ndim not in (1, 2):
        error_message = f'arrays must be 1D or 2D, but got {ndim:,}D'
        raise ValueError(error_message)
    arrays = [array if array.flags['C_CONTIGUOUS'] else
              np.ascontiguousarray(array) for array in arrays]
    dtypes = [array.dtype for array in arrays]
    output_dtype = np.result_type(*dtypes) if output_dtype is None else \
        np.dtype(output_dtype)
    check_concatenable(dtypes, output_dtype)

    if axis == 1:
        num_rows = len(arrays[0]) if row_indices is None else next(
            (len(indices) for indices in row_indices if indices is not None),
            len(arrays[0]))
        total_cols = sum(array.shape[1] for array in arrays)
        output = numa_zeros((num_rows, total_cols), dtype=output_dtype,
                            num_threads=num_threads)
        concatenate_dense_cols(
            arrays, output, num_threads,
            list(row_indices) if row_indices is not None else None)
        return output

    has_row_indices = row_indices is not None and \
        any(indices is not None for indices in row_indices)
    has_col_indices = col_indices is not None and \
        any(indices is not None for indices in col_indices)
    if has_row_indices or has_col_indices:
        num_cols = next(
            len(indices) for indices in col_indices if indices is not None) \
            if has_col_indices else arrays[0].shape[1]
        row_indices_list = [None] * len(arrays) if row_indices is None else \
            row_indices
        col_indices_list = [None] * len(arrays) if col_indices is None else \
            col_indices
        output = numa_zeros(
            (sum(len(array) if array_row_indices is None else
                 len(array_row_indices) for array, array_row_indices in
                 zip(arrays, row_indices_list)), num_cols),
            dtype=output_dtype, num_threads=num_threads)
        row_offset = 0
        for array, array_row_indices, array_col_indices in zip(
                arrays, row_indices_list, col_indices_list):
            num_rows = len(array) if array_row_indices is None else \
                len(array_row_indices)
            if num_rows > 0 and num_cols > 0:
                dest = output[row_offset:row_offset + num_rows]
                if array_row_indices is None and array_col_indices is None:
                    cast(array, dest, num_threads)
                elif array.dtype == output_dtype and \
                        array.itemsize in (2, 4, 8):
                    parallel_subset_2d_cython(
                        bitview(array), bitview(dest), num_threads,
                        array_row_indices, array_col_indices)
                else:
                    cast(parallel_subset_2d(array, array_row_indices,
                                            num_threads,
                                            col_indices=array_col_indices),
                         dest, num_threads)
            row_offset += num_rows
        return output

    trailing_shape = arrays[0].shape[1:]
    for array in arrays[1:]:
        if array.ndim != ndim:
            error_message = (
                f'all arrays must have the same number of dimensions, but got '
                f'{ndim:,}D and {array.ndim:,}D')
            raise ValueError(error_message)
        if array.shape[1:] != trailing_shape:
            error_message = (
                f'all 2D arrays must have the same number of columns, but got '
                f'{trailing_shape[0]:,} and {array.shape[1]:,}')
            raise ValueError(error_message)
    output = numa_zeros((sum(len(array) for array in arrays),) +
                        trailing_shape, dtype=output_dtype,
                        num_threads=num_threads)
    concatenate_dense(arrays, output, num_threads)
    return output


def fdr(pvalues: pl.Expr) -> pl.Expr:
    """
    Performs FDR correction on a polars expression of p-values.

    Args:
        pvalues: a polars expression; may contain missing data

    Returns:
        A polars expression of FDR q-values.
    """
    num_null = pvalues.null_count().cast(pl.Int64)
    num_non_null = pvalues.len() - pvalues.null_count()
    reverse_order = pvalues.arg_sort(descending=True, nulls_last=True)
    return (pvalues.gather(reverse_order) /
            (pl.int_range(num_non_null, -num_null, -1) / num_non_null))\
        .cum_min()\
        .gather(reverse_order.arg_sort())


def filter_columns(df: pl.DataFrame,
                   predicates: pl.Expr,
                   *more_predicates: pl.Expr) -> pl.DataFrame:
    """
    Selects columns from a polars DataFrame where all the Boolean expressions
    in `predicates` evaluate to `True`, like `filter()` but for columns instead
    of rows. Use it in method chains, e.g.
    `df.pipe(filter_columns, pl.all().n_unique() > 1)`.

    Args:
        df: a polars DataFrame
        predicates: the Boolean expressions to filter on
        *more_predicates: additional Boolean expressions, specified as
                          positional arguments

    Returns:
        `df`, filtered to the columns where all the Boolean expressions in
        `predicates` evaluate to `True`.
    """
    predicates = to_tuple(predicates) + more_predicates
    boolean_expression = reduce(lambda a, b: a & b, predicates)
    return df.pipe(lambda df: df.select(df.select(boolean_expression)
                                        .unpivot()
                                        .filter(pl.col.value)
                                        ['variable']
                                        .to_list()))


def generate_palette(num_colors: int | np.integer,
                     *,
                     lightness_range: tuple[
                         int | float | np.integer | np.floating,
                         int | float | np.integer | np.floating] =
                        (100 / 3, 200 / 3),
                     chroma_range: tuple[
                         int | float | np.integer | np.floating,
                         int | float | np.integer | np.floating] = (50, 100),
                     hue_range: tuple[
                        int | float | np.integer | np.floating,
                        int | float | np.integer | np.floating] | None = None,
                     first_color: Color = '#008cb9',
                     stride: int | np.integer = 5) -> \
        np.ndarray[np.dtype[np.float32]]:
    """
    Generate a maximally perceptually distinct color palette.

    The first color in the palette is `first_color`. The second color is the
    color that's most perceptually distinct from `first_color`, i.e. has the
    largest distance from it in the perceptually uniform CAM02-UCS color space.
    The third color is the color that has the largest distance from either of
    the first two colors, i.e. the color that maximizes the minimum distance
    to any of the colors currently in the palette. And so on.

    An optimized version of github.com/taketwo/glasbey that only generates R,
    G, and B values of (0, 5, 10, ..., 255) instead of (0, 1, 2, ..., 255).
    You can change this stride (by default 5) with the `stride` paramter.

    Args:
        num_colors: the number of colors to include in the palette
        lightness_range: a two-element tuple with the lightness range of colors
                         to generate, or None to take the full range:
                         `(0, 100)`
        chroma_range: a two-element tuple with the chroma range of colors to
                      generate, or None to take the full range: `(0, 100)`.
                      Grays have low chroma, and vivid colors have high chroma.
        hue_range: a two-element tuple with the hue range of colors to
                   generate, or None to take the full range: `(0, 360)`. Red is
                   at 0°, green at 120°, and blue at 240°. Because it wraps
                   around, the first element of the tuple can be greater than
                   the second, unlike for `lightness_range` and `chroma_range`.
        first_color: the first color of the palette. Can be any valid
                     Matplotlib color, like a hex string (e.g. `'#FF0000'`), a
                     named color (e.g. 'red'), a 3- or 4-element RGB/RGBA tuple
                     of floats 0-1, or a single float 0-1 for grayscale.
                     Transparency will be ignored!
        stride: as an optimization, consider only RGB colors where R, G, and B
                are all multiples of this value. Must be a small divisor of
                255: 1, 3, 5, 15, or 17. Set to 1 for the best possible
                solution, at orders of magnitude more computational cost.

    Returns:
        A 2D NumPy array of RGB triplets for each color in the colormap, with
        `first_color` as the first color.
    """
    from .colorspacious import cspace_convert
    from matplotlib.colors import is_color_like, to_rgb

    # Check ranges
    for argument, argument_name, max_value in (
            (lightness_range, 'lightness_range', 100),
            (chroma_range, 'chroma_range', 100),
            (hue_range, 'hue_range', 360)):
        if argument is not None:
            check_type(argument, argument_name, tuple, 'a two-element tuple')
            if len(argument) != 2:
                error_message = (
                    f'{argument_name} must be a two-element tuple, but has '
                    f'{len(argument):,} elements')
                raise ValueError(error_message)
            for i in range(2):
                check_type(argument[i], f'{argument_name}[{i}]', (int, float),
                           f'a number between 0 and {max_value}, inclusive')
                if argument[i] < 0:
                    error_message = f'{argument_name}[{i}] must be ≥ 0'
                    raise ValueError(error_message)
                if argument[i] > max_value:
                    error_message = \
                        f'{argument_name}[{i}] must be ≤ {max_value}'
                    raise ValueError(error_message)
            if argument_name != 'hue_range' and argument[0] > argument[1]:
                error_message = \
                    f'{argument_name}[0] must be ≤ {argument_name}[1]'
                raise ValueError(error_message)

    # Check that `first_color` is a valid Matplotlib color, and convert it to
    # RGB and then to the perceptually uniform CAM02-UCS color space
    if not is_color_like(first_color):
        error_message = 'first_color is not a valid Matplotlib color'
        raise ValueError(error_message)
    first_color = to_rgb(first_color)
    first_color = cspace_convert(first_color, 'sRGB1', 'CAM02-UCS')
    if lightness_range is not None or chroma_range is not None or \
            hue_range is not None:
        lightness, chroma, hue = \
            cspace_convert(first_color, 'CAM02-UCS', 'JCh')
        if lightness_range is not None and \
                not lightness_range[0] <= lightness <= lightness_range[1]:
            error_message = (
                f'first_color has a lightness of {lightness}, outside the '
                f'specified lightness_range of {lightness_range}')
            raise ValueError(error_message)
        if chroma_range is not None and \
                not chroma_range[0] <= chroma <= chroma_range[1]:
            error_message = (
                f'first_color has a chroma of {chroma}, outside the specified '
                f'chroma_range of {chroma_range}')
            raise ValueError(error_message)
        if hue_range is not None and not (hue_range[0] <= hue <= hue_range[1]
                                          if hue_range[0] <= hue_range[1] else
                                          hue_range[0] <= hue or
                                          hue <= hue_range[1]):
            error_message = (
                f'first_color has a hue of {hue}, outside the specified '
                f'hue_range of {hue_range}')
            raise ValueError(error_message)

    # Check `stride`
    check_type(stride, 'stride', int, 'one of the integers 1, 3, 5, 15, or 17')
    if stride not in (1, 3, 5, 15, 17):
        error_message = 'stride must be 1, 3, 5, 15, or 17'
        raise ValueError(error_message)

    # Generate a lookup table with all possible RGB colors where R, G and B are
    # multiples of 5, encoded in CAM02-UCS space. Table rows correspond to
    # individual RGB colors; columns correspond to J', a', and b' components.
    rgb = np.arange(0, 256, stride)
    colors = np.empty([len(rgb)] * 3 + [3])
    colors[..., 0] = rgb[:, None, None]
    colors[..., 1] = rgb[None, :, None]
    colors[..., 2] = rgb[None, None, :]
    colors = colors.reshape(-1, 3)
    colors = cspace_convert(colors, 'sRGB255', 'CAM02-UCS')

    # Remove colors outside the specified lightness, chroma and/or hue ranges
    if lightness_range is not None or chroma_range is not None or \
            hue_range is not None:
        jch = cspace_convert(colors, 'CAM02-UCS', 'JCh')
        mask = np.ones(len(colors), dtype=bool)
        if lightness_range is not None:
            mask &= (jch[:, 0] >= lightness_range[0]) & \
                    (jch[:, 0] <= lightness_range[1])
        if chroma_range is not None:
            mask &= (jch[:, 1] >= chroma_range[0]) & \
                    (jch[:, 1] <= chroma_range[1])
        if hue_range is not None:
            if hue_range[0] <= hue_range[1]:
                mask &= (jch[:, 2] >= hue_range[0]) & \
                        (jch[:, 2] <= hue_range[1])
            else:
                mask &= (jch[:, 2] >= hue_range[0]) | \
                        (jch[:, 2] <= hue_range[1])
        colors = colors[mask]
    if len(colors) == 0:
        error_message = \
            'no colors exist within the specified lightness/chroma/hue ranges'
        raise ValueError(error_message)

    # Initialize the palette to `first_color`, then iteratively add the color
    # that's farthest away from all other colors (i.e. with the maximum min
    # distance to any color already in the palette)
    palette = [first_color]
    distances = np.full(len(colors), np.inf)
    while len(palette) < num_colors:
        # Update palette-colors distances to account for the color just added
        distance_to_newest_color = \
            np.linalg.norm((colors - palette[-1]), axis=1)
        np.minimum(distances, distance_to_newest_color, out=distances)

        # Add the color with the new maximum distance
        palette.append(colors[distances.argmax()])

    # Convert the generated palette to sRGB1 format
    palette = cspace_convert(palette, 'CAM02-UCS', 'sRGB1')

    # Clip palette to [0, 1], in case some colors are slightly out of bounds
    palette = palette.clip(0, 1)

    # Cast to float32
    palette = palette.astype(np.float32)

    return palette


def get_count_at_least_threshold(
        sparse_matrix: 'csr_array' | 'csc_array',
        threshold: int,
        axis: Literal[0] | Literal[1] | None,
        num_threads: int | np.integer,
        output: np.ndarray[np.dtype[np.bool_]] | None = None) -> \
            np.ndarray[np.dtype[np.bool_]]:
    """
    Create a mask of whether the total sum of values in a sparse array along an
    axis is at least equal to a threshold. Equivalent to
    `np.asarray(sparse_matrix.sum(axis)).flatten() >= threshold`, but performs
    the `>=` internally and avoids intermediate dense arrays.

    Args:
        sparse_matrix: a CSR or CSC sparse array or matrix
        threshold: the non-negative threshold explicitly testing for `>=`
        axis: whether to sum the values within each column (`axis=0`), or
              within each row (`axis=1`)
        num_threads: the number of threads to use when counting; only used for
                     CSR when `axis=0` and for CSC when `axis=1`
        output: an optional preallocated array to store the mask in; assumed to
                be the correct size

    Returns:
        The mask, as a 1D array.
    """
    from .sparse import csr_array
    is_csr = isinstance(sparse_matrix, csr_array)
    if axis == is_csr:
        indptr = sparse_matrix.indptr
        data = sparse_matrix.data
        if output is None:
            output = np.empty(len(indptr) - 1, dtype=bool)
        get_count_at_least_threshold_csr(
            data=unsigned_view(data), indptr=indptr, threshold=threshold,
            output=output, num_threads=num_threads)
    else:
        # Sum integer counts in an unsigned 64-bit accumulator to avoid
        # overflow
        dtype = sparse_matrix.dtype
        if dtype.kind in 'iu':
            counts = np.zeros(sparse_matrix.shape[is_csr], dtype=np.uint64)
            weighted_bin_count_uint(arr=sparse_matrix.indices,
                                    weights=bitview(sparse_matrix.data),
                                    counts=counts, num_threads=num_threads)
        else:
            counts = np.zeros(sparse_matrix.shape[is_csr], dtype=dtype)
            weighted_bin_count_float(arr=sparse_matrix.indices,
                                     weights=sparse_matrix.data,
                                     counts=counts, num_threads=num_threads)
        if output is None:
            output = np.empty(len(counts), dtype=bool)
        greater_than_or_equal(values=counts, threshold=threshold,
                              output=output, num_threads=num_threads)
    return output


def getnnz(sparse_matrix: 'csr_array' | 'csc_array',
           axis: Literal[0] | Literal[1] | None,
           num_threads: int | np.integer,
           output: np.ndarray[np.dtype[np.integer]] | None = None) -> \
        np.ndarray[np.dtype[np.integer]]:
    """
    Count the number of stored values in a sparse array along an axis,
    including explicitly stored zeros. Matches the behavior of the
    now-deprecated `getnnz()` function for scipy sparse arrays, but differs
    from `sparse_matrix.count_nonzero()`, which excludes explicit zeros.

    Args:
        sparse_matrix: a CSR or CSC sparse array or matrix
        axis: whether to count the number of stored values within each column
              (`axis=0`), or within each row (`axis=1`)
        num_threads: the number of threads to use when counting; only used for
                     CSR when `axis=0` and for CSC when `axis=1`
        output: an optional preallocated array to store the number of stored
                values in; assumed to be the correct size

    Returns:
        The number of stored values as a 1D array.
    """
    from .sparse import csr_array
    is_csr = isinstance(sparse_matrix, csr_array)
    if axis == is_csr:
        # The code below is equivalent to
        # `output = np.diff(sparse_matrix.indptr)`
        indptr = sparse_matrix.indptr
        if output is None:
            output = numa_zeros(len(indptr) - 1, dtype=np.uint32,
                                num_threads=num_threads)
        getnnz_csr(indptr=indptr, output=output, num_threads=num_threads)
        return output
    else:
        return bincount(sparse_matrix.indices,
                        num_bins=sparse_matrix.shape[is_csr],
                        num_threads=num_threads, counts=output)


def getnnz_at_least_threshold(
        sparse_matrix: 'csr_array' | 'csc_array',
        threshold: int,
        axis: Literal[0] | Literal[1] | None,
        num_threads: int | np.integer,
        output: np.ndarray[np.dtype[np.integer]] | None = None) -> \
            np.ndarray[np.dtype[np.bool_]]:
    """
    Create a mask of whether the number of non-zero values in a sparse array
    along an axis is at least equal to a threshold, counting explicitly stored
    zeros as non-zero. Equivalent to
    `getnnz(sparse_matrix, axis) >= threshold`, but performs the `>=`
    internally.

    Args:
        sparse_matrix: a CSR or CSC sparse array or matrix
        threshold: the threshold
        axis: whether to count the fraction of non-zero values within each
              column (`axis=0`), or within each row (`axis=1`)
        num_threads: the number of threads to use when counting; only used for
                     CSR when `axis=0` and for CSC when `axis=1`
        output: an optional preallocated array to store the mask in; assumed to
                be the correct size

    Returns:
        The mask, as a 1D array.
    """
    from .sparse import csr_array
    is_csr = isinstance(sparse_matrix, csr_array)
    if axis == is_csr:
        # The code below is equivalent to
        # `output = np.diff(sparse_matrix.indptr) >= threshold`
        indptr = sparse_matrix.indptr
        if output is None:
            output = np.empty(len(indptr) - 1, dtype=bool)
        getnnz_at_least_threshold_csr(
            indptr=indptr, threshold=threshold, output=output,
            num_threads=num_threads)
    else:
        nnz = bincount(sparse_matrix.indices,
                       num_bins=sparse_matrix.shape[is_csr],
                       num_threads=num_threads)
        if output is None:
            output = np.empty(len(nnz), dtype=bool)
        greater_than_or_equal(values=nnz, threshold=threshold, output=output,
                              num_threads=num_threads)
    return output


@contextmanager
def ignore_sigint(handler=signal.SIG_IGN):
    """
    Context manager that temporarily replaces the `SIGINT` handler (ignoring it
    by default) when called from the main thread, and is a no-op in worker
    threads.
    """
    if threading.current_thread() is threading.main_thread():
        original_sigint_handler = signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, original_sigint_handler)
    else:
        yield


def is_in(series: pl.Series, other: pl.Series) -> pl.Series:
    """
    Check which elements of `series` are present in `other`. Unlike
    `series.is_in(other.implode())`, this also works when the two have
    different data types (e.g. Enums with different categories, or an Enum
    and a String), by comparing them as strings.

    Args:
        series: the Series to check the elements of
        other: the Series to check for the elements in

    Returns:
        A Boolean Series of the same length as `series`.
    """
    if series.dtype != other.dtype:
        if series.dtype != pl.String:
            series = series.cast(pl.String)
        if other.dtype != pl.String:
            other = other.cast(pl.String)
    return series.is_in(other.implode())


def is_iterable(variable: Any) -> bool:
    """
    Check if a variable is iterable, excluding strings and bytes.

    Safely evaluates to `False` for non-iterables, strings, bytes, and
    objects that define a dummy `__iter__` method that raises a `TypeError`
    (like SingleCell datasets!).

    Args:
        variable: a variable

    Returns:
        `True` if `variable` is an iterable (and not `str` or `bytes`), `False`
        otherwise.
    """
    if isinstance(variable, (str, bytes)):
        return False
    try:
        iter(variable)
        return True
    except TypeError:
        return False


def ix_symmetric(indexer: np.ndarray) -> \
        tuple[np.ndarray[np.dtype[np.integer]],
              np.ndarray[np.dtype[np.integer]]]:
    """
    A faster drop-in replacement for `np.ix_(indexer, indexer)`, where
    `indexer` is 1D and the array it indexes is 2D.

    Args:
        indexer: a NumPy array to use as the indexer

    Returns:
        The indices to index with along each of the two dimensions.
    """
    if indexer.dtype == bool:
        indexer = np.flatnonzero(indexer)
    return indexer[:, None], indexer[None]


def parallel_backproject_2d(
        array: np.ndarray,
        mask: np.ndarray[np.dtype[np.bool_]],
        fill_value: int | float | np.integer | np.floating,
        num_threads: int,
        *,
        source_order: np.ndarray[np.dtype[np.integer]] | None = None) -> \
        np.ndarray:
    """
    Back-project a 2D C-contiguous NumPy array from rows where `mask` is `True`
    into a full-sized NUMA-aware array of shape `(len(mask), array.shape[1])`,
    filling `False` rows with `fill_value` in parallel. If `source_order` is
    specified, reads row `source_order[i]` of `array` for the `i`th `True` row
    of `mask` (fusing un-permuting with back-projection).
    """
    num_rows = len(mask)
    num_cols = array.shape[1]
    if array.dtype.hasobject or array.itemsize not in (2, 4, 8) or \
            not array.flags['C_CONTIGUOUS']:
        output = np.full((num_rows, num_cols), fill_value, dtype=array.dtype)
        output[mask] = array if source_order is None else array[source_order]
        return output
    output = numa_zeros((num_rows, num_cols), dtype=array.dtype,
                        num_threads=num_threads)
    if num_rows > 0 and num_cols > 0:
        mask_uint8 = np.ascontiguousarray(mask, dtype=np.bool_).view(np.uint8)
        fill_bits = bitview(np.array([fill_value], dtype=array.dtype))[0]
        source_uint32 = None if source_order is None else (
            source_order.view(np.uint32)
            if source_order.dtype == np.int32 and
            source_order.flags['C_CONTIGUOUS'] else
            np.ascontiguousarray(source_order, dtype=np.uint32))
        parallel_backproject_2d_cython(
            bitview(array), mask_uint8, bitview(output), fill_bits,
            num_threads, source_uint32)
    return output


def parallel_copy(array: np.ndarray,
                  num_threads: int,
                  dtype: np.typing.DTypeLike | None = None) -> np.ndarray:
    """
    Copy (and optionally cast) a C-contiguous NumPy array in parallel into a
    NUMA-aware buffer.
    """
    output_dtype = array.dtype if dtype is None else np.dtype(dtype)
    if array.dtype.hasobject or array.size == 0 or \
            not array.flags['C_CONTIGUOUS'] or \
            (output_dtype != array.dtype and
             (array.dtype not in CASTABLE_DTYPES or
              output_dtype not in CASTABLE_DTYPES)):
        return array.copy() if dtype is None else \
            array.astype(output_dtype, copy=True)
    output = numa_zeros(array.shape, dtype=output_dtype,
                        num_threads=num_threads)
    cast(array, output, num_threads)
    return output


def parallel_split_2d(array: np.ndarray,
                      group_ids: np.ndarray[np.dtype[np.uint32]],
                      group_counts: Sequence[int],
                      num_threads: int) -> list[np.ndarray]:
    """
    Split a 2D C-contiguous NumPy array along axis 0 into `len(group_counts)`
    arrays in a single parallel pass.
    """
    num_cols = array.shape[1]
    outputs = [numa_zeros((count, num_cols), dtype=array.dtype,
                          num_threads=num_threads)
               for count in group_counts]
    if num_cols == 0:
        return outputs
    split_by_group(group_ids, len(group_counts), outputs, num_threads,
                   input_arr=array.view(np.uint8).reshape(len(array), -1))
    return outputs


def parallel_subset_1d(array: np.ndarray[np.dtype[np.integer | np.floating]],
                       indices: np.ndarray[np.dtype[np.integer]],
                       num_threads: int) -> \
        np.ndarray[np.dtype[np.integer | np.floating]]:
    """
    Subset a 1D NumPy array to the specified integer indices in parallel.
    Though subsetting in parallel is rarely faster except for massive arrays,
    this function is necessary to ensure optimal memory distribution of the
    subset array on NUMA machines, to avoid memory bandwidth slowdowns on
    subsequent steps.

    Args:
        array: the array to subset
        indices: the indices to subset to
        num_threads: the number of threads to use when subsetting

    Returns:
        `array[indices]`.
    """
    subset_array = numa_zeros(len(indices), dtype=array.dtype,
                              num_threads=num_threads)
    parallel_subset_1d_cython(bitview(array), bitview(indices),
                              bitview(subset_array), num_threads)
    return subset_array


def parallel_subset_2d(array: np.ndarray,
                       indices: np.ndarray[np.dtype[np.integer]] | None,
                       num_threads: int,
                       *,
                       col_indices: np.ndarray[np.dtype[np.integer]] |
                                    None = None) -> np.ndarray:
    """
    Subset a 2D C-contiguous NumPy array along rows, columns, or both in
    parallel. Though subsetting in parallel is rarely faster except for large
    arrays, this function ensures optimal memory distribution of the subset
    array on NUMA machines, avoiding memory bandwidth slowdowns on subsequent
    steps.

    Args:
        array: the array to subset
        indices: the row indices to subset to, or `None` to keep all rows when
                 `col_indices` is specified
        num_threads: the number of threads to use when subsetting
        col_indices: optional column indices to subset to

    Returns:
        The subsetted 2D array.
    """
    if array.dtype.hasobject or array.itemsize not in (2, 4, 8) or \
            not array.flags['C_CONTIGUOUS']:
        if col_indices is None:
            return np.ascontiguousarray(array[indices])
        return np.ascontiguousarray(
            array[:, col_indices] if indices is None else
            array[np.ix_(indices, col_indices)])
    num_rows = array.shape[0] if indices is None else len(indices)
    num_cols = array.shape[1] if col_indices is None else len(col_indices)
    subset_array = numa_zeros((num_rows, num_cols), dtype=array.dtype,
                              num_threads=num_threads)
    if num_rows > 0 and num_cols > 0:
        row_uint32 = None if indices is None else (
            indices.view(np.uint32)
            if indices.dtype == np.int32 and indices.flags['C_CONTIGUOUS'] else
            np.ascontiguousarray(indices, dtype=np.uint32))
        col_uint32 = None if col_indices is None else (
            col_indices.view(np.uint32)
            if col_indices.dtype == np.int32 and
            col_indices.flags['C_CONTIGUOUS'] else
            np.ascontiguousarray(col_indices, dtype=np.uint32))
        parallel_subset_2d_cython(
            bitview(array), bitview(subset_array), num_threads, row_uint32,
            col_uint32)
    return subset_array


def plural(string: str, count: int | np.integer) -> str:
    """
    Adds an s to the end of string, unless `count` is 1 or -1.

    Args:
        string: a string
        count: a count

    Returns:
        `string`, with an s at the end if `count` is 1 or -1
    """
    return string if abs(count) == 1 else f'{string}s'


def read_dataset_worker(filename: str,
                        tasks: list[tuple[str, slice, Any]]) -> None:
    """
    Read one or more (ranges of) datasets from an HDF5 file. This function is
    run by each worker process during parallel HDF5 file reading.

    Args:
        filename: the HDF5 filename
        tasks: a list of (name, row range, destination buffer) tuples for each
               dataset to load
    """
    try:
        # To stop all workers from using the same core when `OMP_PLACES=cores`
        # is set, disable CPU pinning in the workers with
        # `os.sched_setaffinity()`. (This works even if cgroups limit the
        # available cores, e.g. on Slurm: the OS will take the intersection of
        # what we asked for and what the cgroup allows.)
        if hasattr(os, 'sched_setaffinity'):
            os.sched_setaffinity(0, range(os.cpu_count()))
        with h5py.File(filename, 'r') as hdf5_file:
            for dataset_name, row_slice, buffer in tasks:
                dataset = hdf5_file[dataset_name]
                if dataset.size == 0:
                    continue
                dest = np.frombuffer(
                    buffer, dtype=dataset.dtype, count=dataset.size)\
                    .reshape(dataset.shape)
                dataset.read_direct(dest, source_sel=row_slice,
                                    dest_sel=row_slice)
    except OSError as e:
        if getattr(e, 'errno', None) == 14:  # SIGBUS - likely out of memory
            sys.exit(2)  # our special error code for out of memory
        raise
    except KeyboardInterrupt:
        pass


def read_parallel_multiprocessing(
        datasets_to_preload: tuple[list[tuple[str, tuple[int, ...], np.dtype,
                                              int | None]],
                                   list[tuple[str, tuple[int, ...], np.dtype,
                                              int | None]]],
        filename: str,
        *,
        num_threads: int | np.integer) -> dict[str, np.ndarray]:
    """
    Read a sequence of HDF5 datasets into a dictionary of 1D NumPy arrays in
    parallel using the fallback multiprocessing-based reader. This is used when
    any dataset is chunked or compressed, and thus not compatible with the
    basic thread-based reader.

    Args:
        datasets_to_preload: two lists of (name, shape, dtype, file offset)
                             tuples of datasets to preload: the first is for
                             fixed-length datasets, the second for
                             variable-length string datasets.
        filename: the HDF5 filename
        num_threads: the number of worker processes to spawn when reading

    Returns:
        A dictionary of NumPy arrays with the contents of the datasets; the
        keys are taken from each dataset's `name` attribute.
    """
    # Separate the datasets to preload into fixed-length vs variable-length
    fixed_datasets, vlen_datasets = datasets_to_preload

    # If there are no fixed-length datasets to preload, skip preloading
    # entirely
    if len(fixed_datasets) == 0:
        return {}

    # `os.fork()` and the `resource` module are Unix-only, so the fork +
    # shared-memory reader below cannot run on Windows. Read the preload
    # datasets serially there instead.
    if sys.platform == 'win32':
        with h5py.File(filename) as hdf5_file:
            return {name: hdf5_file[name][:]
                    for name, *_ in (*fixed_datasets, *vlen_datasets)}

    import multiprocessing
    import resource
    from multiprocessing.sharedctypes import _new_value

    # Increase the maximum number of possible file descriptors this process
    # can use, since dataframes with hundreds of columns can easily exhaust
    # the common default limit of 1024 file descriptors (`ulimit -n`)
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit < hard_limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard_limit, hard_limit))

    # Subtract 1 from the number of workers if there are string datasets to
    # preload, since these will be loaded in the main process
    if len(vlen_datasets) > 0:
        num_threads -= 1

    # Allocate shared memory for each dataset. Use `_new_value()` instead of
    # `multiprocessing.Array()` to avoid the memset at github.com/python/
    # cpython/blob/main/Lib/multiprocessing/sharedctypes.py#L62
    buffers = {}
    tasks_by_worker = [[] for _ in range(num_threads)]
    processes = None
    try:
        for name, shape, dtype, _ in fixed_datasets:
            buffers[name] = _new_value(
                ctypes.c_char * max(1, int(np.prod(shape)) * dtype.itemsize))

        # Assign (chunks of) datasets for each worker process to read, using a
        # best-fit decreasing (BFD) bin-packing algorithm
        info = []
        total_bytes = 0
        for name, shape, dtype, _ in fixed_datasets:
            rows = shape[0]
            bytes_per_row = int(np.prod(shape[1:])) * dtype.itemsize
            bytes_per_dataset = rows * bytes_per_row
            info.append((name, rows, bytes_per_row, bytes_per_dataset))
            total_bytes += bytes_per_dataset

        target = (total_bytes + num_threads - 1) // num_threads
        target = min(max(target, 4_194_304), 67_108_864)  # 4 MB to 64 MB
        target = (target // 4096) * 4096 or 4096  # multiple of 4096 bytes

        task_records = []
        for name, rows, bytes_per_row, bytes_per_dataset in info:
            if bytes_per_dataset <= target:
                task_records.append((bytes_per_dataset, name, 0, rows))
            else:
                rows_per_chunk = min(max(1, target // bytes_per_row), rows)
                for start in range(0, rows, rows_per_chunk):
                    end = min(start + rows_per_chunk, rows)
                    chunk_bytes = (end - start) * bytes_per_row
                    task_records.append((chunk_bytes, name, start, end))

        task_records.sort(reverse=True)  # sort by decreasing size

        loads = np.zeros(num_threads, dtype=np.int64)
        for size, name, start, end in task_records:
            best_slack = None
            for index, load in enumerate(loads):
                slack = target - (load + size)
                if slack >= 0 and (best_slack is None or slack < best_slack):
                    best_index = index
                    best_slack = slack
            if best_slack is None:  # overflow → lightest bin
                best_index = loads.argmin()
            tasks_by_worker[best_index].append(
                (name, slice(start, end), buffers[name]))
            loads[best_index] += size

        with warnings.catch_warnings():
            # Ignore polars warning about using `os.fork()`
            warnings.filterwarnings('ignore', category=RuntimeWarning,
                                    module='multiprocessing')

            # Spawn `num_threads` worker processes, each of which will read
            # their assigned datasets. Because the chunks loaded by each worker
            # process are non-overlapping, there's no need to lock.
            ctx = multiprocessing.get_context('fork')
            processes = []
            for thread_index, task_list in enumerate(tasks_by_worker):
                process = ctx.Process(target=read_dataset_worker,
                                      args=(filename, task_list))
                processes.append(process)
                process.start()

            # While we are waiting for the workers to finish, preload the
            # variable-length string datasets on the main thread. (This could
            # be optimized to use the same string handling as the thread-based
            # reader, but in our experience it's not the bottleneck here.)
            with h5py.File(filename) as hdf5_file:
                arrays = {name: hdf5_file[name][:]
                          for name, shape, dtype, _ in vlen_datasets}

            # Wait until all workers finish
            for process in processes:
                process.join()
                exit_code = process.exitcode
                if exit_code == 2:  # our special exit code for out of memory
                    raise MemoryError
                elif exit_code != 0:
                    error_message = (
                        f'a dataset-reading worker process failed with exit '
                        f'code {exit_code}')
                    raise RuntimeError(error_message)
    except:
        # Avoid shared memory leaks on KeyboardInterrupt or other errors, by
        # clearing all objects that contain references to the shared-memory
        # buffers once all processes exit. The `process.pid is not None` check
        # avoids joining processes that haven't started yet, which is not
        # allowed.
        with ignore_sigint():
            if processes is not None:
                for process in processes:
                    if process.is_alive():
                        process.kill()
                for process in processes:
                    if process.pid is not None:
                        process.join()
                processes.clear()
            buffers.clear()
            tasks_by_worker.clear()
        raise

    # Wrap the shared memory in NumPy arrays
    arrays.update({
        name: np.frombuffer(
            buffer, dtype=dtype, count=int(np.prod(shape))).reshape(shape)
        for (name, shape, dtype, _), buffer
        in zip(fixed_datasets, buffers.values())})
    return arrays


def sparse_equal(a1: 'csr_array' | 'csc_array',
                 a2: 'csr_array' | 'csc_array') -> bool:
    """
    Tests whether two SciPy sparse arrays or matrices OF THE SAME FORMAT (e.g.
    CSR) are equal. NaNs will always compare equal.

    Args:
        a1: the first input array or matrix
        a2: the second input array or matrix

    Returns:
        Whether the two arrays or matrices are equal.
    """
    return a1.shape == a2.shape and a1.nnz == a2.nnz and \
        array_equal(a1.indptr, a2.indptr) and \
        array_equal(a1.data, a2.data) and array_equal(a1.indices, a2.indices)


def sparse_major_stack(
        arrays: Sequence['csr_array'] | Sequence['csc_array'],
        *,
        num_threads: int,
        column_maps: Sequence[np.ndarray | None] | None = None,
        num_minor: int | None = None) -> 'csr_array' | 'csc_array':
    """
    Concatenate sparse arrays along their major axis. Equivalent to
    `scipy.sparse.vstack()` for CSR arrays and `scipy.sparse.hstack()` for CSC
    arrays, but supports multithreading.

    Args:
        arrays: the sparse arrays to concatenate
        num_threads: the number of threads to use when concatenating. Does not
                     affect the concatenated array's `num_threads`; this will
                     always be the same as the first array's `num_threads`.
        column_maps: optional per-array `int32` column remapping tables (with
                     `-1` for dropped columns, or `None` for arrays whose
                     columns are unchanged), fusing minor-axis subsetting/
                     reordering into the stack without intermediate sparse
                     copies
        num_minor: number of minor-axis elements in the output when
                   `column_maps` is specified

    Returns:
        The concatenated sparse array.
    """
    from .sparse import csc_array, csr_array
    first_array = arrays[0]
    is_csr = isinstance(first_array, csr_array)
    total_major = sum(array.shape[not is_csr] for array in arrays)

    if column_maps is not None:
        # Subset and reorder columns while stacking along the major axis so we
        # avoid allocating intermediate copies of `X`
        dtypes = [array.dtype for array in arrays]
        data_dtype = np.result_type(*dtypes)
        check_concatenable(dtypes, data_dtype)
        indptr = numa_zeros(total_major + 1, dtype=np.int64,
                            num_threads=num_threads)
        csr_vstack_subset_cols_indptr(list(arrays), list(column_maps), indptr,
                                      num_threads)
        total_nnz = int(indptr[-1])
        index_dtype = np.int64 \
            if (num_minor > 2_147_483_647 or total_major > 2_147_483_647 or
                total_nnz > 2_147_483_647) else np.int32
        if index_dtype == np.int32:
            indptr_32 = numa_zeros(total_major + 1, dtype=np.int32,
                                   num_threads=num_threads)
            cast(indptr, indptr_32, num_threads)
            indptr = indptr_32
        data = numa_zeros(total_nnz, dtype=data_dtype, num_threads=num_threads)
        indices = numa_zeros(total_nnz, dtype=index_dtype,
                             num_threads=num_threads)
        csr_vstack_subset_cols(list(arrays), list(column_maps), data, indices,
                               indptr, num_threads)
    else:
        # Determine whether the output sparse array can get away with using
        # int32 instead of int64 `indices` and `indptr`
        nnz = [int(array.indptr[-1]) for array in arrays]
        total_nnz = sum(nnz)
        num_minor = first_array.shape[is_csr]
        index_dtype = np.int64 \
            if (num_minor > 2_147_483_647 or total_major > 2_147_483_647 or
                total_nnz > 2_147_483_647) else np.int32

        # Concatenate `data`, `indices` and `indptr`
        data = concatenate([array.data for array in arrays],
                           num_threads=num_threads)
        indices = concatenate([array.indices for array in arrays],
                              num_threads=num_threads,
                              output_dtype=index_dtype)
        # For `indptr`, skip each array's leading 0 and add the nnz of the
        # arrays before it
        indptr = numa_zeros(total_major + 1, dtype=index_dtype,
                            num_threads=num_threads)
        concatenate_dense([array.indptr[1:] for array in arrays], indptr[1:],
                          num_threads,
                          np.cumsum([0] + nnz[:-1], dtype=np.int64))

    # Construct the final sparse array
    num_major = len(indptr) - 1
    if is_csr:
        shape = num_major, num_minor
        result = csr_array((data, indices, indptr), shape=shape)
    else:
        shape = num_minor, num_major
        result = csc_array((data, indices, indptr), shape=shape)
    result._num_threads = first_array._num_threads
    return result


def sparse_minor_stack(arrays: Sequence['csr_array'] | Sequence['csc_array'],
                       *,
                       num_threads: int,
                       row_indices: Sequence[np.ndarray | None] | None = None,
                       num_major: int | None = None) -> \
        'csr_array' | 'csc_array':
    """
    Concatenate sparse arrays along their minor axis. Equivalent to
    `scipy.sparse.hstack()` for CSR arrays and `scipy.sparse.vstack()` for CSC
    arrays, but supports multithreading.

    Args:
        arrays: the sparse arrays to concatenate
        num_threads: the number of threads to use when concatenating. Does not
                     affect the concatenated array's `num_threads`; this will
                     always be the same as the first array's `num_threads`.
        row_indices: optional per-array `uint32` major-axis index arrays (or
                     `None` if unchanged), fusing major-axis subsetting/
                     reordering into the stack without intermediate copies
        num_major: number of major-axis elements in the output when
                   `row_indices` is specified

    Returns:
        The concatenated sparse array.
    """
    # Get the offset of each array along the minor axis
    from .sparse import csc_array, csr_array
    first_array = arrays[0]
    is_csr = isinstance(first_array, csr_array)
    offsets = np.cumsum([0] + [array.shape[is_csr] for array in arrays[:-1]],
                        dtype=np.int64)
    num_minor = int(offsets[-1]) + arrays[-1].shape[is_csr]

    dtypes = [array.dtype for array in arrays]
    data_dtype = np.result_type(*dtypes)
    check_concatenable(dtypes, data_dtype)

    if row_indices is not None:
        indptr = numa_zeros(num_major + 1, dtype=np.int64,
                            num_threads=num_threads)
        csr_hstack_indptr(list(arrays), list(row_indices), indptr, num_threads)
        total_nnz = int(indptr[-1])
        index_dtype = np.int64 \
            if (num_major > 2_147_483_647 or num_minor > 2_147_483_647 or
                total_nnz > 2_147_483_647) else np.int32
        if index_dtype == np.int32:
            indptr_32 = numa_zeros(num_major + 1, dtype=np.int32,
                                   num_threads=num_threads)
            cast(indptr, indptr_32, num_threads)
            indptr = indptr_32
    else:
        total_nnz = sum(array.nnz for array in arrays)
        num_major = first_array.shape[not is_csr]
        index_dtype = np.int64 \
            if (num_major > 2_147_483_647 or num_minor > 2_147_483_647 or
                total_nnz > 2_147_483_647) else np.int32
        indptr = numa_zeros(num_major + 1, dtype=index_dtype,
                            num_threads=num_threads)

    data = numa_zeros(total_nnz, dtype=data_dtype, num_threads=num_threads)
    indices = numa_zeros(total_nnz, dtype=index_dtype, num_threads=num_threads)

    # Perform the concatenation, filling `data`, `indices`, and `indptr`
    csr_hstack(list(arrays), offsets.astype(index_dtype, copy=False), data,
               indices, indptr, num_threads,
               list(row_indices) if row_indices is not None else None)

    # Construct the final sparse array
    if is_csr:
        shape = num_major, num_minor
        result = csr_array((data, indices, indptr), shape=shape)
    else:
        shape = num_minor, num_major
        result = csc_array((data, indices, indptr), shape=shape)
    result._num_threads = first_array._num_threads
    return result


def subsample(num_elements: int,
              *,
              n: int | None,
              fraction: float | None,
              by_column: pl.Series | None,
              seed: int | np.integer,
              return_indices: bool,
              num_threads: int,
              QC_mask: np.ndarray | None = None,
              seed_offset: int = 0,
              entity_name: str = 'values',
              suffix: str = '') -> np.ndarray:
    """
    Uniformly subsample `0..num_elements - 1` without replacement, optionally
    stratified by `by_column` and restricted to `QC_mask`, in parallel and
    deterministically across thread counts.

    Returns either sorted `uint32` selected indices (when `return_indices` is
    `True`) or a `bool` NumPy array of length `num_elements`.
    """
    n_value = -1 if n is None else int(n)
    fraction_value = 0 if fraction is None else float(fraction)
    seed_value = int(seed)
    mask = None if QC_mask is None else QC_mask.view(np.uint8)
    if by_column is None:
        return subsample_ungrouped(
            num_elements, n_value, fraction_value, seed_value, return_indices,
            num_threads, mask, seed_offset, entity_name, suffix)

    # Encode non-null `by_column` values into unsigned group IDs
    # `0..num_groups - 1` (with nulls mapped to `num_groups`)
    if by_column.dtype == pl.Enum:
        num_groups = len(by_column.dtype.categories)
        physical = by_column.to_physical()
        group_ids = physical.to_numpy() if by_column.null_count() == 0 else \
            physical.cast(pl.UInt32).fill_null(num_groups).to_numpy()
    else:
        physical = by_column.cast(pl.Categorical).to_physical() \
            if by_column.dtype == pl.String else \
            by_column.to_physical() if by_column.dtype == pl.Categorical else \
            by_column
        min_code = physical.min()
        if min_code is None:
            num_groups = 0
            group_ids = np.empty(0, dtype=np.uint32)
        else:
            span = int(physical.max()) - int(min_code) + 1
            # Shift physical codes directly when dense; fall back to remapping
            # for sparse IDs (e.g. large integers) so the group-count array
            # stays bounded
            if span <= min(num_elements, 1_000_000):
                num_groups = span
                if min_code == 0 and physical.null_count() == 0 and \
                        physical.dtype in (pl.UInt8, pl.UInt16, pl.UInt32):
                    group_ids = physical.to_numpy()
                else:
                    shifted = physical if min_code == 0 else \
                        physical.cast(pl.Int64) - int(min_code)
                    group_ids = shifted.cast(pl.UInt32)\
                        .fill_null(num_groups).to_numpy()
            else:
                values = by_column.unique().drop_nulls()
                num_groups = len(values)
                group_ids = by_column.replace_strict(
                    values,
                    pl.int_range(num_groups, dtype=pl.UInt32, eager=True),
                    default=num_groups, return_dtype=pl.UInt32)\
                    .fill_null(num_groups).to_numpy()

    return subsample_grouped(
        group_ids, num_groups, n_value, fraction_value, seed_value,
        return_indices, num_threads, mask, seed_offset, entity_name, suffix)


def to_tuple(variable: Any) -> tuple[Any, ...]:
    """
    Cast Iterables (except str/bytes) to tuple, but box non-Iterables (and
    str/bytes) in a length-1 tuple.

    Args:
        variable: a variable

    Returns:
        `variable` as a tuple
    """
    return tuple(variable) if is_iterable(variable) else (variable,)


def to_tuple_checked(variable: Any,
                     variable_name: str,
                     expected_types: type | tuple[type, ...],
                     expected_type_name: str,
                     *,
                     unique: bool = False) -> tuple[Any, ...]:
    """
    Like `to_tuple`, but check that `variable` or its elements are of the
    expected type(s) and that it is non-empty.

    Args:
        variable: the variable to be checked and expanded
        variable_name: the name of the variable, used in error messages
        expected_types: the expected type or types
        expected_type_name: the name of the expected type, used in error
                            messages (e.g. `'polars DataFrames'`)
        unique: if True, raise a `ValueError` if `variable` contains duplicate
                values

    Returns:
        `variable` as a tuple.
    """
    if is_iterable(variable):
        variable = tuple(variable)
        if len(variable) == 0:
            error_message = f'{variable_name} is empty'
            raise ValueError(error_message)
        check_types(variable, variable_name, expected_types,
                    expected_type_name)
        if unique:
            seen = set()
            for element in variable:
                if element in seen:
                    error_message = \
                        f'{variable_name} contains duplicate value {element!r}'
                    raise ValueError(error_message)
                seen.add(element)
    else:
        check_type(variable, variable_name, expected_types,
                   f'{expected_type_name} (or a sequence thereof)')
        variable = variable,
    return variable
