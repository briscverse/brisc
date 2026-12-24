from __future__ import annotations

# Custom sparse array classes that support parallel operations

import abc
import functools
import importlib.util
import numpy as np
import os
import operator
import sys
import types
from typing import Any
from .utils import bitview, CASTABLE_DTYPES, get_indices_dtype, \
    import_cython, max_threads, numa_zeros, optional_dependencies, \
    parallel_copy, process_num_threads, sparse_equal, split_by_width, \
    unsigned_view, X_DTYPES
import_cython({'cysparse': (
    'check_indices', 'csr_build_column_map', 'csr_column_index1',
    'csr_column_index1_unique', 'csr_column_index2',
    'csr_column_index2_unique', 'csr_eliminate_zeros',
    'csr_has_canonical_format', 'csr_has_sorted_indices', 'csr_row_index',
    'csr_row_index_lengths', 'csr_row_slice', 'csr_row_slice_lengths',
    'csr_sample_values', 'csr_sort_indices', 'csr_split_major1',
    'csr_split_major2', 'csr_split_minor1', 'csr_split_minor2', 'csr_tocsc',
    'dense_to_csr1', 'dense_to_csr2', 'get_csr_submatrix1',
    'get_csr_submatrix1_check', 'get_csr_submatrix1_sorted',
    'get_csr_submatrix2', 'get_csr_submatrix2_sorted'),
    'cyutils': ('cast', 'parallel_cumsum')})


def _finalize_indptr(Bp: np.ndarray,
                     num_threads: int,
                     total_nnz: int | None = None) -> np.ndarray:
    if total_nnz is None:
        parallel_cumsum(Bp, num_threads)
        total_nnz = int(Bp[-1])
        needs_cumsum = False
    else:
        needs_cumsum = True
    indptr_dtype = np.int64 if total_nnz > 2_147_483_647 else np.int32
    if Bp.dtype != indptr_dtype:
        Bp_cast = numa_zeros(len(Bp), dtype=indptr_dtype,
                             num_threads=num_threads)
        cast(Bp, Bp_cast, num_threads)
        Bp = Bp_cast
    if needs_cumsum:
        parallel_cumsum(Bp, num_threads)
    return Bp


def _split_by_type(Bj: np.ndarray,
                   Aj: np.ndarray) -> tuple[np.ndarray | None,
                                            np.ndarray | None]:
    # Get the `Bj` and `Bj32` arguments of Cython functions that take their
    # output `indices` as the former if they have the same data type as the
    # input `indices`, `Aj`, and as the latter if they are int32 instead
    return (Bj, None) if Bj.dtype == Aj.dtype else (None, Bj)


def dense_to_csr(dense: np.ndarray,
                 num_threads: int,
                 *,
                 shrink_indices: bool = False) -> \
        tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a dense matrix to CSR.

    Args:
        dense: a 2D C-contiguous array with one of the data types in `X_DTYPES`
        num_threads: the number of threads to use
        shrink_indices: whether to use `uint16` `indices` if they fit, instead
                        of the same data type as `indptr`

    Returns:
        The CSR array's `data`, `indices` and `indptr`.
    """
    num_rows, num_cols = dense.shape
    is_float = dense.dtype.kind == 'f'
    dense_bits = bitview(dense)
    indptr = numa_zeros(num_rows + 1, dtype=np.int32, num_threads=num_threads)
    nnz = dense_to_csr1(dense_bits, is_float, indptr, num_threads)
    indptr = _finalize_indptr(indptr, num_threads, nnz)
    indices = numa_zeros(
        nnz, num_threads=num_threads,
        dtype=np.uint16 if shrink_indices and num_cols <= 65_536 else
        indptr.dtype)
    data = numa_zeros(nnz, dtype=dense.dtype, num_threads=num_threads)
    dense_to_csr2(dense_bits, is_float, indptr, indices, bitview(data),
                  num_threads)
    return data, indices, indptr


def get_csr_submatrix(Ap, Aj, Ax, ir0, ir1, ic0, ic1, num_threads,
                      has_canonical_format, has_sorted_indices):
    Bp = numa_zeros(ir1 - ir0 + 1, dtype=np.int32, num_threads=num_threads)

    # Count non-zeros and populate indptr.
    # The _sorted path uses binary search and works whenever indices are sorted.
    # The _check path discovers canonicalness/sortedness on the result matrix,
    # more or less for free.
    Ap_split = split_by_width(Ap=Ap)
    if has_canonical_format:
        new_nnz = get_csr_submatrix1_sorted(
            Aj, ir0, ir1, ic0, ic1, Bp, num_threads, **Ap_split)
        has_sorted_indices = True
    elif has_canonical_format is None:
        new_nnz, has_canonical_format, has_sorted_indices = \
            get_csr_submatrix1_check(Aj, ir0, ir1, ic0, ic1, Bp, num_threads,
                                     **Ap_split)
    elif has_sorted_indices:
        # Not canonical (has duplicates) but sorted; binary search still works
        new_nnz = get_csr_submatrix1_sorted(
            Aj, ir0, ir1, ic0, ic1, Bp, num_threads, **Ap_split)
    else:
        new_nnz = get_csr_submatrix1(
            Aj, ir0, ir1, ic0, ic1, Bp, num_threads, **Ap_split)

    # Prefix-sum counts into `Bp`, after upcasting to `int64` if `new_nnz`
    # doesn't fit in `int32`
    Bp = _finalize_indptr(Bp, num_threads, new_nnz)

    # Allocate indices and data
    Bj = numa_zeros(new_nnz, dtype=get_indices_dtype([Aj], Bp, ic1 - ic0),
                    num_threads=num_threads)
    Bx = numa_zeros(new_nnz, dtype=Ax.dtype, num_threads=num_threads)

    # Populate indices and data
    populate = get_csr_submatrix2_sorted if has_sorted_indices else \
        get_csr_submatrix2
    populate(Aj, bitview(Ax), ir0, ir1, ic0, ic1, *_split_by_type(Bj, Aj),
             bitview(Bx), num_threads, **split_by_width(Ap=Ap, Bp=Bp))
    return Bp, Bj, Bx, has_canonical_format, has_sorted_indices


def isintlike(x) -> bool:
    """Is x appropriate as an index into a sparse matrix? Returns True
    if it can be cast safely to a machine int.
    """
    # Fast-path check to eliminate non-scalar values. operator.index would
    # catch this case too, but the exception catching is slow.
    if np.ndim(x) != 0:
        return False
    try:
        operator.index(x)
    except (TypeError, ValueError):
        try:
            loose_int = bool(int(x) == x)
        except (TypeError, ValueError):
            return False
        if loose_int:
            error_message = \
                'inexact indices into sparse matrices are not allowed'
            raise ValueError(error_message)
        return loose_int
    return True


def _process_slice(sl, num):
    if sl is None:
        i0, i1 = 0, num
    elif isinstance(sl, slice):
        i0, i1, stride = sl.indices(num)
        if stride != 1:
            error_message = 'slicing with step != 1 not supported'
            raise ValueError(error_message)
        i0 = min(i0, i1)  # give an empty slice when i0 > i1
    elif isintlike(sl):
        if sl < 0:
            sl += num
        i0, i1 = sl, sl + 1
        if i0 < 0 or i1 > num:
            error_message = f'index out of bounds: 0 <= {i0} < {i1} <= {num}'
            raise IndexError(error_message)
    else:
        error_message = 'expected slice or scalar'
        raise TypeError(error_message)

    return i0, i1


# Special methods provided by `scipy.sparse._compressed._cs_matrix` that are
# not natively implemented here. Because Python looks up dunders on the type
# directly (bypassing `__getattr__`), temporary stubs are installed on
# `cs_matrix` until `scipy.sparse` is loaded and patched into `__bases__`.
_DEFERRED_DUNDERS = (
    '__abs__', '__add__', '__bool__', '__eq__', '__ge__', '__gt__', '__iadd__',
    '__imul__', '__isub__', '__iter__', '__itruediv__', '__le__', '__len__',
    '__lt__', '__matmul__', '__mul__', '__ne__', '__neg__', '__pow__',
    '__radd__', '__rmatmul__', '__rmul__', '__round__', '__rsub__',
    '__rtruediv__', '__setitem__', '__sub__', '__truediv__')

# None (not yet loaded), 'attaching', 'attached' (`__bases__` patched), or
# 'fallback' (older SciPy < 1.16 whose `_cs_matrix` object layout differs)
_scipy_state = None
_scipy_hook = None


class _DeferredSparseMeta(abc.ABCMeta):
    def __getattr__(cls, name):
        if _scipy_state == 'attached' or \
                (name.startswith('__') and name.endswith('__')):
            error_message = \
                f'type object {cls.__name__!r} has no attribute {name!r}'
            raise AttributeError(error_message)
        try:
            _attach_scipy_sparse(f'{cls.__name__}.{name}')
        except ModuleNotFoundError as e:
            # Raise an `AttributeError` so that `hasattr()` works without SciPy
            raise AttributeError(str(e)) from None
        if _scipy_state == 'attached':
            return getattr(cls, name)
        sparse = sys.modules['scipy.sparse']
        target = sparse.csr_array if cls is csr_array else \
            sparse.csc_array if cls is csc_array else \
            sys.modules['scipy.sparse._compressed']._cs_matrix
        return getattr(target, name)


# Inherits from `abc.ABC` so `cs_matrix` matches the C object layout
# (`tp_base = abc.ABC`, `basicsize = 16`) of SciPy >= 1.16's `_cs_matrix`
# (which inherits from `scipy._lib._sparse.SparseABC(abc.ABC)`), allowing
# in-place `__bases__` assignment when `scipy.sparse` is imported later.
class _SparsePlaceholder(abc.ABC, metaclass=_DeferredSparseMeta):
    pass


class cs_matrix(_SparsePlaceholder):
    __array_priority__ = 10.1
    __hash__ = None
    _num_threads = max_threads()
    _has_sorted_indices = None
    _has_canonical_format = None

    def __init__(self, arg1, shape=None, dtype=None, copy=False, *,
                 maxprint=None):
        self.maxprint = 50 if maxprint is None else maxprint

        if isinstance(arg1, tuple) and len(arg1) == 3:
            data, indices, indptr = arg1
            data = np.array(data, dtype=dtype) if copy \
                else np.asarray(data, dtype=dtype)
            indices = np.array(indices) if copy else np.asarray(indices)
            indptr = np.array(indptr) if copy else np.asarray(indptr)
            if shape is None:
                shape = self._swap((
                    len(indptr) - 1,
                    int(indices.max()) + 1 if len(indices) else 0))
            else:
                shape = tuple(int(s) for s in shape)
                if len(shape) not in (1, 2) or any(s < 0 for s in shape):
                    error_message = f'invalid shape {shape!r}'
                    raise ValueError(error_message)
            self._shape = shape
            major, minor = self._swap(self._shape_as_2d)
            if len(indptr) != major + 1:
                error_message = (
                    f'index pointer size ({len(indptr)}) should be '
                    f'({major + 1})')
                raise ValueError(error_message)
            if len(data) != len(indices):
                error_message = (
                    f'indices and data should have the same size '
                    f'({len(indices)} vs {len(data)})')
                raise ValueError(error_message)
            # `indices` can be narrower than `indptr`, but not wider
            if indices.dtype not in (np.uint16, np.int32, np.int64) or \
                    indptr.dtype not in (np.int32, np.int64) or \
                    indices.itemsize > indptr.itemsize:
                index_dtype = np.int64 if (
                    max(major, minor, len(indices)) > 2_147_483_647 or
                    indices.dtype == np.int64 or indptr.dtype == np.int64) \
                    else np.int32
                indices = indices.astype(index_dtype, copy=False)
                indptr = indptr.astype(index_dtype, copy=False)
        elif isinstance(arg1, tuple) and len(arg1) in (1, 2) and \
                all(isintlike(x) for x in arg1):
            new_shape = tuple(int(x) for x in arg1)
            if any(s < 0 for s in new_shape):
                error_message = f'invalid shape {new_shape!r}'
                raise ValueError(error_message)
            self._shape = new_shape
            major, minor = self._swap(self._shape_as_2d)
            index_dtype = np.int64 if max(major, minor) > 2_147_483_647 \
                else np.int32
            data = np.zeros(0, dtype=np.float64 if dtype is None else dtype)
            indices = np.zeros(0, dtype=index_dtype)
            indptr = np.zeros(major + 1, dtype=index_dtype)
            self._has_sorted_indices = self._has_canonical_format = True
        elif isinstance(arg1, tuple):
            # 2-tuple COO format `(data, (row, col))`
            _attach_scipy_sparse(
                f'constructing a {type(self).__name__} from COO format')
            sparse = sys.modules['scipy.sparse']
            scipy_cls = sparse.csr_array if self.format == 'csr' \
                else sparse.csc_array
            converted = scipy_cls(arg1, shape=shape, dtype=dtype, copy=copy,
                                  maxprint=maxprint)
            self._shape = converted.shape
            data, indices, indptr = \
                converted.data, converted.indices, converted.indptr
            self._has_sorted_indices = converted._has_sorted_indices
            self._has_canonical_format = converted._has_canonical_format
        elif isinstance(arg1, cs_matrix) or (
                'scipy.sparse' in sys.modules and
                sys.modules['scipy.sparse'].issparse(arg1)):
            if arg1.format != self.format:
                arg1 = arg1.tocsr() if self.format == 'csr' else arg1.tocsc()
                copy = False
            self._shape = arg1.shape if shape is None else \
                tuple(int(s) for s in shape)
            data = np.array(arg1.data, dtype=dtype) if copy \
                else np.asarray(arg1.data, dtype=dtype)
            indices = arg1.indices.copy() if copy else arg1.indices
            indptr = arg1.indptr.copy() if copy else arg1.indptr
            if isinstance(arg1, cs_matrix):
                self._num_threads = arg1._num_threads
            self._has_sorted_indices = getattr(
                arg1, '_has_sorted_indices', None)
            self._has_canonical_format = getattr(
                arg1, '_has_canonical_format', None)
        else:
            # Dense array-like input
            arr = np.asarray(arg1, dtype=dtype)
            if arr.ndim == 0:
                arr = arr.reshape(1, 1)
            if shape is not None:
                arr = arr.reshape(tuple(int(s) for s in shape))
            if arr.ndim not in (1, 2):
                error_message = f'expected 1D or 2D array, got {arr.ndim}D'
                raise ValueError(error_message)
            if arr.ndim == 1 and self.format == 'csc':
                error_message = '1D arrays are not supported for csc_array'
                raise ValueError(error_message)
            self._shape = arr.shape
            major_arr = arr.reshape(1, -1) if arr.ndim == 1 else \
                (arr if self.format == 'csr' else arr.T)
            M, N = major_arr.shape
            if arr.dtype in X_DTYPES and arr.size > 0 and \
                    max(M, N) <= 2_147_483_647:
                if major_arr.flags.c_contiguous or \
                        not major_arr.flags.f_contiguous:
                    data, indices, indptr = dense_to_csr(
                        np.ascontiguousarray(major_arr), self._num_threads)
                else:
                    # Convert to the format that matches the order `arr` is
                    # stored in, then from there to this one
                    other_class = \
                        csc_array if self.format == 'csr' else csr_array
                    data, indices, indptr = other_class(arr)._convert_format()
            else:
                nz_major, nz_minor = np.nonzero(major_arr)
                data = major_arr[nz_major, nz_minor]
                index_dtype = np.int64 \
                    if max(M, N, len(data)) > 2_147_483_647 else np.int32
                indptr = np.empty(M + 1, dtype=index_dtype)
                indptr[0] = 0
                if M > 0:
                    np.cumsum(np.bincount(nz_major, minlength=M),
                              out=indptr[1:])
                indices = nz_minor.astype(index_dtype, copy=False)
            self._has_sorted_indices = self._has_canonical_format = True

        self.data = np.ascontiguousarray(data)
        self.indices = np.ascontiguousarray(indices)
        self.indptr = np.ascontiguousarray(indptr)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def _shape_as_2d(self) -> tuple[int, int]:
        return (1, self._shape[0]) if len(self._shape) == 1 else self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])

    @property
    def size(self) -> int:
        return self.nnz

    @property
    def T(self):
        return self.transpose()

    def _check_scipy_compatible(self, name):
        """
        Raise an error if SciPy can't use this array, because its `indices` and
        `indptr` have different data types.
        """
        if self.indices.dtype != self.indptr.dtype:
            error_message = (
                f'{name}() is implemented by SciPy, which requires indices '
                f'and indptr to have the same data type, but this '
                f'{type(self).__name__} has {self.indices.dtype} indices and '
                f'{self.indptr.dtype} indptr; use expand_indices() to convert '
                f'the indices to {self.indptr.dtype} first')
            raise TypeError(error_message)

    def _scipy_call(self, name, *args, **kwargs):
        self._check_scipy_compatible(name)
        _attach_scipy_sparse(f'{type(self).__name__}.{name}()')
        if _scipy_state == 'attached':
            return getattr(super(cs_matrix, self), name)(*args, **kwargs)
        unwrapped = tuple(
            arg._to_scipy_view() if isinstance(arg, cs_matrix) else arg
            for arg in args)
        return getattr(self._to_scipy_view(), name)(*unwrapped, **kwargs)

    def transpose(self, axes=None, copy=False):
        if axes is not None and tuple(axes) != (1, 0):
            return self._scipy_call('transpose', axes=axes, copy=copy)
        if self.ndim == 1:
            return self.copy() if copy else self
        M, N = self._shape
        target_class = csc_array if self.format == 'csr' else csr_array
        arrays = (parallel_copy(a, self._num_threads)
                  for a in (self.data, self.indices, self.indptr)) if copy \
            else (self.data, self.indices, self.indptr)
        result = target_class(tuple(arrays), shape=(N, M))
        result._num_threads = self._num_threads
        result._has_sorted_indices = self._has_sorted_indices
        result._has_canonical_format = self._has_canonical_format
        return result

    def _with_data(self, data, copy=True):
        indices = self.indices.copy() if copy else self.indices
        indptr = self.indptr.copy() if copy else self.indptr
        result = self.__class__((data, indices, indptr), shape=self._shape)
        result._num_threads = self._num_threads
        return result

    def reshape(self, *args, order='C', copy=False):
        raw_shape = args[0] \
            if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        new_shape = tuple(int(s) for s in raw_shape)
        if new_shape == self._shape:
            return self.copy() if copy else self
        # Fast path for trivial 1D <-> (1, N) CSR reshapes (used by
        # `__getitem__` and `_getrow`) without importing SciPy
        if self.format == 'csr' and order == 'C' and (
                len(self._shape) == 2 and self._shape[0] == 1 and
                new_shape == (self._shape[1],) or
                len(self._shape) == 1 and new_shape == (1, self._shape[0])):
            arrays = (parallel_copy(a, self._num_threads)
                      for a in (self.data, self.indices, self.indptr)) \
                if copy else (self.data, self.indices, self.indptr)
            result = self.__class__(tuple(arrays), shape=new_shape)
            result._num_threads = self._num_threads
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
            return result
        return self._scipy_call('reshape', *args, order=order, copy=copy)

    def __repr__(self) -> str:
        name = 'Row' if self.format == 'csr' else 'Column'
        return (
            f'<Compressed Sparse {name} sparse array of dtype '
            f'{self.dtype!r}\n\twith {self.nnz} stored elements and shape '
            f'{self.shape}>')

    def __str__(self) -> str:
        # SciPy's `__str__()` also prints the array's elements
        return super().__str__() \
            if self.indices.dtype == self.indptr.dtype else repr(self)

    def _to_scipy_view(self):
        sparse = sys.modules['scipy.sparse']
        scipy_cls = sparse.csr_array if self.format == 'csr' \
            else sparse.csc_array
        # Set the arrays after construction, since the constructor scans 64-bit
        # indices and copies them if they fit in 32 bits
        view = scipy_cls(self._shape, dtype=self.dtype)
        view.data, view.indices, view.indptr = \
            self.data, self.indices, self.indptr
        # `None` means unknown here, but SciPy would treat it as `False`
        for flag in '_has_sorted_indices', '_has_canonical_format':
            value = getattr(self, flag)
            if value is None:
                view.__dict__.pop(flag, None)
            else:
                setattr(view, flag, value)
        return view

    def __getattr__(self, name):
        # Never trigger SciPy on internal Python protocol probes (e.g.
        # `__getstate__`, `__deepcopy__`, `__array_interface__`); real SciPy
        # sparse dunders are handled by `_DEFERRED_DUNDERS` stubs below.
        if name.startswith('__') and name.endswith('__'):
            error_message = \
                f'{type(self).__name__!r} object has no attribute {name!r}'
            raise AttributeError(error_message)
        try:
            _attach_scipy_sparse(f'{type(self).__name__}.{name}')
        except ModuleNotFoundError as e:
            # Raise an `AttributeError` so that `hasattr()` works without SciPy
            raise AttributeError(str(e)) from None
        if _scipy_state == 'attached':
            return getattr(self, name)
        self._check_scipy_compatible(name)
        return getattr(self._to_scipy_view(), name)

    def __getitem__(self, key):
        index, new_shape = self._validate_indices(key)
        INT_TYPES = int, np.integer

        # 1D array
        if len(index) == 1:
            idx = index[0]
            if isinstance(idx, np.ndarray):
                if idx.shape == ():
                    idx = idx.item()
            if isinstance(idx, INT_TYPES):
                res = self._get_int(idx)
            elif isinstance(idx, slice):
                res = self._get_slice(idx)
            else:  # assume array idx
                res = self._get_array(idx)

            # handle np.newaxis in idx when result would otherwise be a scalar
            if res.shape == () and new_shape != ():
                if len(new_shape) == 1:
                    return self.__class__([res], shape=new_shape,
                                          dtype=self.dtype)
                if len(new_shape) == 2:
                    return self.__class__([[res]], shape=new_shape,
                                          dtype=self.dtype)
            return res.reshape(new_shape)

        # 2D array
        row, col = index

        # Dispatch to specialized methods.
        if isinstance(row, INT_TYPES):
            if isinstance(col, INT_TYPES):
                res = self._get_intXint(row, col)
            elif isinstance(col, slice):
                res = self._get_intXslice(row, col)
            elif col.ndim == 1:
                res = self._get_intXarray(row, col)
            elif col.ndim == 2:
                res = self._get_intXarray(row, col)
            else:
                error_message = 'index results in >2 dimensions'
                raise IndexError(error_message)
        elif isinstance(row, slice):
            if isinstance(col, INT_TYPES):
                res = self._get_sliceXint(row, col)
            elif isinstance(col, slice):
                if row == slice(None) and row == col:
                    res = self.copy()
                else:
                    res = self._get_sliceXslice(row, col)
            elif col.ndim == 1:
                res = self._get_sliceXarray(row, col)
            else:
                error_message = 'index results in >2 dimensions'
                raise IndexError(error_message)
        else:
            if isinstance(col, INT_TYPES):
                res = self._get_arrayXint(row, col)
            elif isinstance(col, slice):
                res = self._get_arrayXslice(row, col)
            # arrayXarray preprocess
            elif row.ndim == 2 and row.shape[1] == 1 and \
                    (col.ndim == 1 or col.shape[0] == 1):
                # outer indexing
                res = self._get_columnXarray(
                    np.ascontiguousarray(row[:, 0]),
                    np.ascontiguousarray(col.ravel()))
            else:
                # inner indexing
                row, col = self._broadcast_arrays(row, col)
                if row.shape != col.shape:
                    error_message = 'number of row and column indices differ'
                    raise IndexError(error_message)
                if row.size == 0:
                    res = self.__class__(np.atleast_2d(row).shape,
                                         dtype=self.dtype)
                else:
                    res = self._get_arrayXarray(row, col)
        # Keep shrunk `indices` as small as possible: they may fit in `uint16`
        # now that there are fewer columns (or rows, for `csc_array`)
        if isinstance(res, cs_matrix) and \
                self.indices.dtype != self.indptr.dtype:
            res = res.shrink_indices()
        if getattr(res, 'shape', ()) != new_shape:
            # SciPy does the reshaping, except from (1, N) to (N,) when CSR
            if isinstance(res, cs_matrix) and not (
                    res.format == 'csr' and res.shape[0] == 1):
                res = res.expand_indices()
            res = res.reshape(new_shape)
        return res

    @property
    def _smallest_indices_dtype(self):
        """
        The smallest data type `indices` can have, given this array's shape.
        """
        num_minor = self._swap(self._shape_as_2d)[1]
        return np.dtype(np.uint16 if num_minor <= 65_536 else np.int32)

    def _with_indices_dtype(self, dtype):
        """
        Get a version of this array with `indices` converted to `dtype`, which
        shares `data` and `indptr` with this array.
        """
        if self.indices.dtype == dtype:
            return self
        result = self.__class__(
            (self.data, parallel_copy(self.indices, self._num_threads, dtype),
             self.indptr), shape=self.shape)
        result._num_threads = self._num_threads
        result._has_sorted_indices = self._has_sorted_indices
        result._has_canonical_format = self._has_canonical_format
        return result

    def expand_indices(self) -> cs_matrix:
        """
        Convert `indices` to the same data type as `indptr` (`int32` or
        `int64`). This is necessary for the array to be used with ScanPy or
        other libraries that expect SciPy sparse arrays. Has no effect if
        `indices` already has the same data type as `indptr`.

        Returns:
            The array with expanded indices. It shares `data` and `indptr` with
            the original array, so reordering or removing elements of one array
            in-place (e.g. with `sort_indices()` or `eliminate_zeros()`) may
            corrupt the other. To copy them too, use
            `X.copy(expand_indices=True)`.
        """
        return self._with_indices_dtype(self.indptr.dtype)

    def shrink_indices(self) -> cs_matrix:
        """
        Convert `indices` to the smallest possible data type: `uint16` if the
        array has at most 65,536 columns (for `csr_array`) or rows (for
        `csc_array`), and `int32` otherwise. This reduces memory usage and
        makes most operations faster, and is done automatically when loading a
        SingleCell dataset from a file unless `shrink_indices=False` is
        specified. Has no effect if `indices` already has the smallest possible
        data type.

        Returns:
            The array with shrunk indices. It shares `data` and `indptr` with
            the original array, so reordering or removing elements of one array
            in-place (e.g. with `sort_indices()` or `eliminate_zeros()`) may
            corrupt the other. To copy them too, use
            `X.copy(shrink_indices=True)`.
        """
        return self._with_indices_dtype(self._smallest_indices_dtype)

    @staticmethod
    def _broadcast_arrays(a, b):
        """
        Same as np.broadcast_arrays(a, b) but old writeability rules.

        NumPy >= 1.17.0 transitions broadcast_arrays to return
        read-only arrays. Set writeability explicitly to avoid warnings.
        Retain the old writeability rules, as our Cython code assumes
        the old behavior.
        """
        x, y = np.broadcast_arrays(a, b)
        x.flags.writeable = a.flags.writeable
        y.flags.writeable = b.flags.writeable
        return x, y

    @staticmethod
    def _compatible_boolean_index(idx, desired_ndim):
        """Check for boolean array or array-like. peek before asarray for
        array-like"""
        # use attribute ndim to indicate a compatible array and check dtype
        # if not, look at 1st element as quick rejection of bool, else slower
        # asanyarray
        if not hasattr(idx, 'ndim'):
            # is first element boolean?
            try:
                ix = next(iter(idx), None)
                for _ in range(desired_ndim):
                    if isinstance(ix, bool):
                        break
                    ix = next(iter(ix), None)
                else:
                    return None
            except TypeError:
                return None
            # since first is boolean, construct array and check all elements
            idx = np.asanyarray(idx)

        if idx.dtype.kind == 'b':
            return idx
        return None

    def _asindices(self, idx, length):
        """Convert `idx` to a valid index for an axis with a given length.
        """
        try:
            x = np.asarray(idx)
        except (ValueError, TypeError, MemoryError) as e:
            error_message = 'invalid index'
            raise IndexError(error_message) from e

        if x.ndim not in (1, 2):
            error_message = 'Index dimension must be 1 or 2'
            raise IndexError(error_message)

        if x.size == 0:
            return x

        # Check bounds. Negative indices also look out of bounds when viewed as
        # unsigned, so if any index is out of bounds and the indices are
        # signed, check again after wrapping negative indices around.
        num_threads = self._num_threads
        if x.dtype == np.int32 and length > 2_147_483_647:
            x = x.astype(np.int64)
        unsigned_x = bitview(x.ravel())
        out_of_bounds = check_indices(unsigned_x, length, None, num_threads)
        if out_of_bounds and x.dtype.kind == 'i':
            x = np.empty(x.shape, dtype=x.dtype)
            out_of_bounds = check_indices(unsigned_x, length,
                                          bitview(x.ravel()), num_threads)
        if out_of_bounds:
            error_message = 'index out of range'
            raise IndexError(error_message)
        return x

    def _validate_indices(self, key):
        """Returns two tuples: (index tuple, requested shape tuple)"""
        # single ellipsis
        if key is Ellipsis:
            return (slice(None),) * self.ndim, self.shape

        if not isinstance(key, tuple):
            key = [key]

        ellps_pos = None
        index_1st = []
        prelim_ndim = 0
        for i, idx in enumerate(key):
            if idx is ...:
                if ellps_pos is not None:
                    error_message = \
                        'an index can only have a single ellipsis'
                    raise IndexError(error_message)
                ellps_pos = i
            elif idx is None:
                index_1st.append(idx)
            elif isinstance(idx, slice) or isintlike(idx):
                index_1st.append(idx)
                prelim_ndim += 1
            else:
                ix = self._compatible_boolean_index(idx, self.ndim)
                if ix is not None:
                    index_1st.append(ix)
                    prelim_ndim += ix.ndim
                elif isinstance(idx, cs_matrix) or (
                        'scipy.sparse' in sys.modules and
                        sys.modules['scipy.sparse'].issparse(idx)):
                    raise IndexError(
                        'Indexing with sparse matrices is not supported '
                        'except boolean indexing where matrix and index '
                        'are equal shapes.')
                else:  # dense array
                    index_1st.append(np.asarray(idx))
                    prelim_ndim += 1
        ellip_slices = (self.ndim - prelim_ndim) * [slice(None)]
        if ellip_slices:
            if ellps_pos is None:
                index_1st.extend(ellip_slices)
            else:
                index_1st = index_1st[:ellps_pos] + ellip_slices + \
                            index_1st[ellps_pos:]

        # second pass (have processed ellipsis and preprocessed arrays)
        idx_shape = []
        index_ndim = 0
        index = []
        array_indices = []
        for i, idx in enumerate(index_1st):
            if idx is None:
                idx_shape.append(1)
            elif isinstance(idx, slice):
                index.append(idx)
                Ms = self._shape[index_ndim]
                len_slice = len(range(*idx.indices(Ms)))
                idx_shape.append(len_slice)
                index_ndim += 1
            elif isintlike(idx):
                N = self._shape[index_ndim]
                if not -N <= idx < N:
                    error_message = f'index ({idx}) out of range'
                    raise IndexError(error_message)
                idx = int(idx + N if idx < 0 else idx)
                index.append(idx)
                index_ndim += 1
            # bool array (checked in first pass)
            elif idx.dtype.kind == 'b':
                ix = idx
                tmp_ndim = index_ndim + ix.ndim
                mid_shape = self._shape[index_ndim:tmp_ndim]
                if ix.shape != mid_shape:
                    error_message = (
                        f'bool index {i} has shape {ix.shape} instead of '
                        f'{mid_shape}')
                    raise IndexError(error_message)
                index.extend(ix.nonzero())
                array_indices.extend(range(index_ndim, tmp_ndim))
                index_ndim = tmp_ndim
            # Integer array, or empty array (e.g. `np.asarray([])` is float64)
            elif idx.dtype.kind in 'iu' or \
                    idx.size == 0 and idx.dtype.kind == 'f':
                N = self._shape[index_ndim]
                if idx.size == 0:
                    idx = idx.astype(np.intp)
                elif idx.dtype.itemsize < 4:
                    if idx.dtype.kind == 'u':
                        idx = idx.astype(np.uint32)
                    else:
                        idx = idx.astype(
                            np.int64 if N > 2_147_483_647 else np.int32)
                idx = self._asindices(idx, N)
                index.append(idx)
                array_indices.append(index_ndim)
                index_ndim += 1
            else:
                error_message = f'invalid index dtype {idx.dtype}'
                raise TypeError(error_message)
        if index_ndim > self.ndim:
            error_message = (
                f'invalid index ndim. Array is {self.ndim}D. Index needs '
                f'{index_ndim}D')
            raise IndexError(error_message)
        if len(array_indices) > 1:
            idx_arrays = \
                self._broadcast_arrays(*(index[i] for i in array_indices))
            if any(idx_arrays[0].shape != ix.shape
                   for ix in idx_arrays[1:]):
                shapes = ' '.join(str(ix.shape) for ix in idx_arrays)
                error_message = (
                    f'shape mismatch: indexing arrays could not be broadcast '
                    f'together with shapes {shapes}')
                raise IndexError(error_message)
            idx_shape = list(idx_arrays[0].shape) + idx_shape
        elif len(array_indices) == 1:
            arr_index = array_indices[0]
            arr_shape = list(index[arr_index].shape)
            idx_shape = idx_shape[:arr_index] + arr_shape + \
                        idx_shape[arr_index:]
        ndim = len(idx_shape)
        if ndim > 2:
            error_message = \
                f'Only 1D or 2D arrays allowed. Index makes {ndim}D'
            raise IndexError(error_message)
        return tuple(index), tuple(idx_shape)

    @property
    def num_threads(self) -> int:
        """
        The number of threads used for sparse array operations.
        """
        return self._num_threads

    @num_threads.setter
    def num_threads(self, num_threads: int | np.integer) -> None:
        """
        Set the number of threads used for sparse array operations.

        Args:
            num_threads: the new number of threads to use for sparse array
                         operations. Set `num_threads=-1` to use all available
                         cores, as determined by `os.cpu_count()`.
        """
        self._num_threads = process_num_threads(num_threads)

    def _get_intXint(self, row, col):
        major, minor = self._swap((row, col))
        indptr = self.indptr
        start, end = indptr[major], indptr[major + 1]
        indices = self.indices
        data = self.data
        if self._has_sorted_indices is True:
            offset = np.searchsorted(indices[start:end], minor) + start
            if self._has_canonical_format:
                if offset < end and indices[offset] == minor:
                    return data[offset]
                return self.dtype.type(0)
            else:
                # sorted with duplicates: sum all
                result = self.dtype.type(0)
                while offset < end and indices[offset] == minor:
                    result += data[offset]
                    offset += 1
                return result
        else:
            result = self.dtype.type(0)
            for k in range(start, end):
                if indices[k] == minor:
                    result += data[k]
            return result

    def _get_sliceXslice(self, row, col):
        major, minor = self._swap((row, col))
        if major.step in (1, None) and minor.step in (1, None):
            return self._get_submatrix(major, minor, copy=True)
        return self._major_slice(major)._minor_slice(minor)

    def _get_arrayXarray(self, row, col):
        # inner indexing
        major, minor = self._swap((row, col))
        val = np.empty(major.size, dtype=self.dtype)
        # Binary search requires sorted `indices`. If we don't know whether they
        # are, find out if there are at least as many lookups as rows, since
        # scanning every row once is no slower than scanning one per lookup.
        if major.size >= len(self.indptr) - 1:
            is_canonical = self.has_canonical_format
            is_sorted = self.has_sorted_indices
        else:
            is_canonical = bool(self._has_canonical_format)
            is_sorted = is_canonical or bool(self._has_sorted_indices)
        # Values are only copied, not summed, if there are no duplicates
        view = bitview if is_canonical else unsigned_view
        csr_sample_values(self.indices, view(self.data), major.size,
                          bitview(major.ravel()), bitview(minor.ravel()),
                          view(val), self._num_threads, is_sorted,
                          **split_by_width(Ap=self.indptr))
        if major.ndim == 1:
            return val
        result = self.__class__(val.reshape(major.shape))
        result._num_threads = self._num_threads
        result._has_sorted_indices = self._has_sorted_indices
        result._has_canonical_format = self._has_canonical_format
        return result

    def _index_minor(self, col, row=None):
        indices = self.indices
        indptr = self.indptr
        M, N = self._swap(self._shape_as_2d)
        num_rows = M if row is None else len(row)
        k = len(col)
        new_shape = self._swap((num_rows, k)) if self.ndim == 2 else (k,)
        if k == 0:
            result = self.__class__(new_shape, dtype=self.dtype)
            result._num_threads = self._num_threads
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
            return result

        num_threads = self._num_threads
        row_uint32 = None if row is None else (
            row.view(np.uint32) if row.dtype == np.int32 else
            row.astype(np.uint32, copy=False))
        column_map = np.empty(N, dtype=np.int32)
        has_duplicates, col_sorted, col_strictly_increasing = \
            csr_build_column_map(bitview(col), column_map)
        if not has_duplicates:
            res_indptr = numa_zeros(num_rows + 1, dtype=np.int32,
                                    num_threads=num_threads)
            nnz = csr_column_index1_unique(
                column_map, indices, res_indptr, num_threads, row_uint32,
                **split_by_width(Ap=indptr))
            res_indptr = _finalize_indptr(res_indptr, num_threads, nnz)
            res_indices = numa_zeros(
                nnz, dtype=get_indices_dtype([indices], res_indptr, k),
                num_threads=num_threads)
            res_data = numa_zeros(nnz, dtype=self.dtype,
                                  num_threads=num_threads)
            csr_column_index2_unique(
                column_map, indices, bitview(self.data), res_indptr,
                *_split_by_type(res_indices, indices), bitview(res_data),
                num_threads, row_uint32, **split_by_width(Ap=indptr))
        else:
            # If columns are repeated so often that `k > 65_536`, the output's
            # `indices` don't fit in uint16 even though the input's do. This is
            # rare, so convert the input's to int32 first, rather than
            # compiling a uint16-to-int32 version of `csr_column_index2()`
            if k > 65_536 and indices.dtype == np.uint16:
                indices = parallel_copy(indices, num_threads, np.int32)

            # Pass 1: count selected column entries and compute new indptr
            col_offsets = np.empty(N, dtype=np.int64)
            res_indptr = numa_zeros(num_rows + 1, dtype=np.int64,
                                    num_threads=num_threads)
            csr_column_index1(N, indices, col_offsets, res_indptr, num_threads,
                              row_uint32, **split_by_width(
                                  col_idxs=bitview(col), Ap=indptr))
            res_indptr = _finalize_indptr(res_indptr, num_threads)

            # Pass 2: copy indices and data for selected columns
            col_order = np.argsort(col, kind='stable')
            nnz = int(res_indptr[-1])
            res_indices = numa_zeros(
                nnz, dtype=get_indices_dtype([indices], res_indptr, k),
                num_threads=num_threads)
            res_data = numa_zeros(nnz, dtype=self.dtype,
                                  num_threads=num_threads)
            csr_column_index2(
                col_order, col_offsets, indices, bitview(self.data),
                res_indptr, *_split_by_type(res_indices, indices),
                bitview(res_data), num_threads, row_uint32,
                **split_by_width(Ap=indptr))
        result = self.__class__((res_data, res_indices, res_indptr),
                                shape=new_shape)
        result._num_threads = num_threads
        # With a stable sort, `result` preserves sortedness/canonicalness when
        # `col` is strictly increasing, and is both sorted and canonical when
        # `col` is sorted (with repeats) and the parent is canonical
        if col_strictly_increasing:
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
        elif col_sorted and self._has_canonical_format:
            result._has_sorted_indices = True
            result._has_canonical_format = True
        else:
            result._has_sorted_indices = None
            result._has_canonical_format = None
        return result

    def _get_columnXarray(self, row, col):
        # outer indexing
        row, col = self._swap((row, col))
        return self._index_minor(col, row)

    def _major_index_fancy(self, idx):
        """Index along the major axis where idx is an array of ints.
        """
        data = self.data
        indices = self.indices
        indptr = self.indptr
        idx = idx.ravel()
        N = self._swap(self._shape_as_2d)[1]
        M = len(idx)
        new_shape = self._swap((M, N)) if self.ndim == 2 else (M,)
        if M == 0:
            result = self.__class__(new_shape, dtype=self.dtype)
            result._num_threads = self._num_threads
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
            return result
        num_threads = self._num_threads
        res_indptr = numa_zeros(M + 1, dtype=np.int32, num_threads=num_threads)
        nnz = csr_row_index_lengths(bitview(idx), indptr, res_indptr,
                                    num_threads)
        res_indptr = _finalize_indptr(res_indptr, num_threads, nnz)
        res_indices = numa_zeros(
            nnz, dtype=get_indices_dtype([indices], res_indptr, N),
            num_threads=num_threads)
        res_data = numa_zeros(nnz, dtype=self.dtype, num_threads=num_threads)
        check_canonical = self._has_canonical_format is None
        has_canonical_format, has_sorted_indices = csr_row_index(
            bitview(idx), indices, data.view(np.uint8), res_indptr,
            *_split_by_type(res_indices, indices), res_data.view(np.uint8),
            data.itemsize, num_threads, check_canonical,
            **split_by_width(Ap=indptr))
        if check_canonical:
            # Propagate: can't confirm parent is canonical from a subset, but
            # can confirm it's non-canonical
            if has_canonical_format is False:
                self._has_canonical_format = False
            if has_sorted_indices is False:
                self._has_sorted_indices = False
        elif not self._has_canonical_format:
            has_canonical_format = False
            has_sorted_indices = self._has_sorted_indices

        result = self.__class__((res_data, res_indices, res_indptr),
                                shape=new_shape)
        result._num_threads = num_threads
        result._has_sorted_indices = has_sorted_indices
        result._has_canonical_format = has_canonical_format
        return result

    def _major_slice(self, idx, copy=False):
        """Index along the major axis where idx is a slice object.
        """
        if idx == slice(None):
            return self.copy() if copy else self

        M, N = self._swap(self._shape_as_2d)
        start, stop, step = idx.indices(M)
        M = len(range(start, stop, step))
        new_shape = self._swap((M, N)) if self.ndim == 2 else (M,)
        if M == 0:
            result = self.__class__(new_shape, dtype=self.dtype)
            result._num_threads = self._num_threads
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
            return result

        num_threads = self._num_threads
        if step == 1:
            all_idx = slice(int(self.indptr[start]), int(self.indptr[stop]))
            nnz = all_idx.stop - all_idx.start
            if copy:
                res_indptr = (
                    self.indptr[start:stop + 1] - self.indptr[start]).astype(
                    np.int64 if nnz > 2_147_483_647 else np.int32, copy=False)
                res_indices = numa_zeros(
                    nnz, num_threads=num_threads,
                    dtype=get_indices_dtype([self.indices], res_indptr, N))
                res_data = numa_zeros(nnz, dtype=self.dtype,
                                      num_threads=num_threads)
                if nnz > 0:
                    cast(self.indices[all_idx], res_indices, num_threads)
                    cast(self.data[all_idx], res_data, num_threads)
            else:
                res_indptr = self.indptr[start:stop + 1] - self.indptr[start]
                res_indices = self.indices[all_idx]
                res_data = self.data[all_idx]
            has_canonical_format = self._has_canonical_format
            has_sorted_indices = self._has_sorted_indices
        else:
            if M == 1:
                step = 1
            res_indptr = numa_zeros(M + 1, dtype=np.int32,
                                    num_threads=num_threads)
            nnz = csr_row_slice_lengths(
                start, step, M, self.indptr, res_indptr, num_threads)
            res_indptr = _finalize_indptr(res_indptr, num_threads, nnz)
            res_indices = numa_zeros(
                nnz, num_threads=num_threads,
                dtype=get_indices_dtype([self.indices], res_indptr, N))
            res_data = numa_zeros(nnz, dtype=self.dtype,
                                  num_threads=num_threads)
            check_canonical = self._has_canonical_format is None
            has_canonical_format, has_sorted_indices = csr_row_slice(
                start, step, M, self.indices, self.data.view(np.uint8),
                *_split_by_type(res_indices, self.indices),
                res_data.view(np.uint8), self.data.itemsize, num_threads,
                check_canonical,
                **split_by_width(Ap=self.indptr, Bp=res_indptr))
            if check_canonical:
                # Propagate non-canonicalness to parent
                if has_canonical_format is False:
                    self._has_canonical_format = False
                if has_sorted_indices is False:
                    self._has_sorted_indices = False
            elif not self._has_canonical_format:
                has_canonical_format = False
                has_sorted_indices = self._has_sorted_indices

        result = self.__class__((res_data, res_indices, res_indptr),
                                shape=new_shape)
        result._num_threads = num_threads
        result._has_sorted_indices = has_sorted_indices
        result._has_canonical_format = has_canonical_format
        return result

    def _minor_index_fancy(self, idx):
        """Index along the minor axis where idx is an array of ints.
        """
        return self._index_minor(idx.ravel())

    def _minor_slice(self, idx, copy=False):
        """Index along the minor axis where idx is a slice object.
        """
        if idx == slice(None):
            return self.copy() if copy else self

        M, N = self._swap(self._shape_as_2d)
        start, stop, step = idx.indices(N)
        N = len(range(start, stop, step))
        if N == 0:
            result = self.__class__(self._swap((M, N)), dtype=self.dtype)
            result._num_threads = self._num_threads
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
            return result
        if step == 1:
            return self._get_submatrix(minor=idx, copy=copy)
        return self._minor_index_fancy(np.arange(start, stop, step))

    def _get_submatrix(self, major=None, minor=None, copy=False):
        """Return a submatrix of this matrix.

        major, minor: None, int, or slice with step 1
        """
        M, N = self._swap(self._shape_as_2d)
        i0, i1 = _process_slice(major, M)
        j0, j1 = _process_slice(minor, N)

        if i0 == 0 and j0 == 0 and i1 == M and j1 == N:
            return self.copy() if copy else self

        indptr, indices, data, has_canonical_format, has_sorted_indices = \
            get_csr_submatrix(self.indptr, self.indices, self.data, i0, i1, j0,
                              j1, self._num_threads,
                              self._has_canonical_format,
                              self._has_sorted_indices)

        # Propagate discovered status back to parent.
        # _check scans rows [i0, i1) of the parent, so:
        # - full range → result determines parent completely
        # - partial range, found non-canonical → parent is non-canonical
        # - partial range, found canonical → can't conclude about parent
        if self._has_canonical_format is None:
            if i0 == 0 and i1 == M:
                self._has_canonical_format = has_canonical_format
                self._has_sorted_indices = has_sorted_indices
            else:
                if has_canonical_format is False:
                    self._has_canonical_format = False
                if has_sorted_indices is False:
                    self._has_sorted_indices = False

        shape = self._swap((i1 - i0, j1 - j0))
        if self.ndim == 1:
            shape = shape[1],
        result = self.__class__((data, indices, indptr), shape=shape,
                                dtype=self.dtype)
        result._num_threads = self._num_threads
        result._has_sorted_indices = has_sorted_indices
        result._has_canonical_format = has_canonical_format
        return result

    def eliminate_zeros(self):
        """Remove zero entries from the array/matrix

        This is an *in place* operation.
        """
        M, N = self._swap(self._shape_as_2d)
        csr_eliminate_zeros(M, N, self.indices, bitview(self.data),
                            self.dtype.kind == 'f',
                            **split_by_width(Ap=self.indptr))
        self.indices = self.indices[:self.nnz]
        self.data = self.data[:self.nnz]

    @property
    def has_canonical_format(self) -> bool:
        """Whether the array/matrix has sorted indices and no duplicates

        Returns
            - `True`: if the above applies
            - `False`: otherwise

        `has_canonical_format` implies `has_sorted_indices`, so if the latter
        flag is `False`, so will the former be; if the former is found `True`,
        the latter flag is also set.
        """
        # first check to see if result was cached
        if self._has_sorted_indices is False:
            # not sorted => not canonical
            self._has_canonical_format = False
        elif self._has_canonical_format is None:
            self._has_canonical_format = bool(
                csr_has_canonical_format(
                    len(self.indptr) - 1, self.indices, self._num_threads,
                    **split_by_width(Ap=self.indptr)))
            if self._has_canonical_format:
                self._has_sorted_indices = True
        return self._has_canonical_format

    @has_canonical_format.setter
    def has_canonical_format(self, val: bool):
        self._has_canonical_format = bool(val)
        if val:
            self._has_sorted_indices = True

    @property
    def has_sorted_indices(self) -> bool:
        """Whether the indices are sorted

        Returns
            - True: if the indices of the array/matrix are in sorted order
            - False: otherwise
        """
        # first check to see if result was cached
        if self._has_sorted_indices is None:
            self._has_sorted_indices = bool(
                csr_has_sorted_indices(
                    len(self.indptr) - 1, self.indices, self._num_threads,
                    **split_by_width(Ap=self.indptr)))
        return self._has_sorted_indices

    @has_sorted_indices.setter
    def has_sorted_indices(self, val: bool):
        self._has_sorted_indices = bool(val)

    def sort_indices(self):
        """Sort the indices of this array/matrix *in place*
        """
        if not self.has_sorted_indices:
            self._has_canonical_format = csr_sort_indices(
                len(self.indptr) - 1, self.indices, bitview(self.data),
                self._num_threads, **split_by_width(Ap=self.indptr))
            self._has_sorted_indices = True

    def sum_duplicates(self):
        """Sum duplicate entries of this array/matrix *in place*
        """
        if self.has_canonical_format:
            return
        # SciPy does the summing, so temporarily expand `indices` if necessary
        indices_dtype = self.indices.dtype
        self.indices = self.expand_indices().indices
        self._scipy_call('sum_duplicates')
        self.indices = \
            self._with_indices_dtype(indices_dtype).indices

    def astype(self, dtype, casting='unsafe', copy=True):
        dtype = np.dtype(dtype)
        if self.dtype == dtype:
            return self.copy() if copy else self
        old_data = self.data
        old_dtype = old_data.dtype
        if old_dtype not in CASTABLE_DTYPES or dtype not in CASTABLE_DTYPES:
            error_message = (
                f'cannot cast from {old_dtype} to {dtype}: only boolean, '
                f'integer, float32 and float64 dtypes can be cast')
            raise TypeError(error_message)
        if not np.can_cast(old_dtype, dtype, casting):
            error_message = (
                f'cannot cast from {old_dtype} to {dtype} according to the '
                f'rule {casting!r}')
            raise TypeError(error_message)
        if not copy and dtype.kind in 'iu' and old_dtype.kind in 'biu' and \
                dtype.itemsize == old_dtype.itemsize:
            # Same-width integers (and bools to 1-byte integers) have the same
            # bits, so return a view
            new_data = old_data.view(dtype)
        else:
            new_data = numa_zeros(old_data.shape, dtype=dtype,
                                  num_threads=self._num_threads)
            if old_data.size > 0:
                cast(old_data, new_data, self._num_threads)
        if copy:
            new_indices = parallel_copy(self.indices, self._num_threads)
            new_indptr = parallel_copy(self.indptr, self._num_threads)
            result = self.__class__((new_data, new_indices, new_indptr),
                                    shape=self.shape)
        else:
            result = self._with_data(new_data, copy=False)
        result._num_threads = self._num_threads
        result._has_sorted_indices = self._has_sorted_indices
        result._has_canonical_format = self._has_canonical_format
        return result

    def copy(self,
             *,
             expand_indices: bool = False,
             shrink_indices: bool = False) -> cs_matrix:
        """
        Make a copy of this array.

        Args:
            expand_indices: whether to convert `indices` to the same data type
                            as `indptr` while copying, like `expand_indices()`.
                            Mutually exclusive with `shrink_indices`.
            shrink_indices: whether to convert `indices` to the smallest
                            possible data type while copying, like
                            `shrink_indices()`. Mutually exclusive with
                            `expand_indices`.

        Returns:
            A copy of the array.
        """
        if expand_indices and shrink_indices:
            error_message = \
                'expand_indices and shrink_indices cannot both be True'
            raise ValueError(error_message)
        indices_dtype = self.indptr.dtype if expand_indices else \
            self._smallest_indices_dtype if shrink_indices else \
            self.indices.dtype
        num_threads = self._num_threads
        result = self.__class__(
            (parallel_copy(self.data, num_threads),
             parallel_copy(self.indices, num_threads, indices_dtype),
             parallel_copy(self.indptr, num_threads)),
            shape=self.shape)
        result._num_threads = num_threads
        result._has_sorted_indices = self._has_sorted_indices
        result._has_canonical_format = self._has_canonical_format
        return result

    def _convert_format(self):
        """
        Get the `data`, `indices` and `indptr` of this array when converted
        from CSR to CSC, or vice versa.
        """
        num_threads = self._num_threads
        M, N = self._swap(self.shape)
        # If `indices` are as wide as `indptr`, keep them that way so that
        # SciPy can use the converted array too
        if self.indices.dtype == self.indptr.dtype:
            indices_dtype = self.indptr.dtype
        else:
            indices_dtype = np.uint16 if M <= 65_536 else np.int32
        indptr = numa_zeros(N + 1, dtype=self.indptr.dtype,
                            num_threads=num_threads)
        indices = numa_zeros(self.nnz, dtype=indices_dtype,
                             num_threads=num_threads)
        data = numa_zeros(self.nnz, dtype=self.dtype, num_threads=num_threads)
        csr_tocsc(M, N, self.indices, bitview(self.data),
                  indices if indices.itemsize == 2 else None,
                  indices if indices.itemsize == 4 else None,
                  indices if indices.itemsize == 8 else None, bitview(data),
                  num_threads, **split_by_width(Ap=self.indptr, Bp=indptr))
        return data, indices, indptr

    def split_major(self,
                    group_ids: np.ndarray,
                    num_groups: int,
                    num_threads: int | None = None):
        """Split along the major axis into `num_groups` sparse arrays in a
        single parallel pass. Also returns each group's sorted `uint32` row
        indices.
        """
        M, N = self._swap(self._shape_as_2d)
        if num_threads is None:
            num_threads = self._num_threads
        num_threads = min(num_threads, max(M, 1))
        stride = max(num_groups, 16)
        thread_row_offsets = np.zeros((num_threads + 1, stride),
                                      dtype=np.uint32)
        thread_nnz_offsets = np.zeros((num_threads + 1, stride),
                                      dtype=np.uint64)
        if M > 0:
            csr_split_major1(group_ids, num_groups, self.indptr,
                             thread_row_offsets, thread_nnz_offsets,
                             num_threads)
        group_num_rows = thread_row_offsets[num_threads, :num_groups].tolist()
        group_nnz = thread_nnz_offsets[num_threads, :num_groups].tolist()
        row_indices_list = [
            numa_zeros(row_count, dtype=np.uint32, num_threads=num_threads)
            for row_count in group_num_rows]
        Bp_list = [
            numa_zeros(
                row_count + 1, num_threads=num_threads,
                dtype=np.int64 if nnz_count > 2_147_483_647 else np.int32)
            for row_count, nnz_count in zip(group_num_rows, group_nnz)]
        Bj_list = [
            numa_zeros(nnz_count, num_threads=num_threads,
                       dtype=get_indices_dtype([self.indices], Bp, N))
            for Bp, nnz_count in zip(Bp_list, group_nnz)]
        Bx_list = [
            numa_zeros(nnz_count, dtype=self.dtype, num_threads=num_threads)
            for nnz_count in group_nnz]

        check_canonical = self._has_canonical_format is None
        group_canonical = \
            np.ones(num_groups, dtype=np.uint8) if check_canonical else None
        group_sorted = \
            np.ones(num_groups, dtype=np.uint8) if check_canonical else None
        if M > 0:
            csr_split_major2(
                group_ids, num_groups, self.indices, self.data.view(np.uint8),
                self.data.itemsize, thread_row_offsets, thread_nnz_offsets,
                row_indices_list, Bp_list, Bj_list, Bx_list, group_canonical,
                group_sorted, num_threads, **split_by_width(Ap=self.indptr))
        if check_canonical:
            all_rows_included = sum(group_num_rows) == M
            if not group_canonical.all():
                self._has_canonical_format = False
            elif all_rows_included:
                self._has_canonical_format = True
            if not group_sorted.all():
                self._has_sorted_indices = False
            elif all_rows_included:
                self._has_sorted_indices = True
        results = []
        for group in range(num_groups):
            new_shape = self._swap((group_num_rows[group], N)) \
                if self.ndim == 2 else (group_num_rows[group],)
            result = self.__class__(
                (Bx_list[group], Bj_list[group], Bp_list[group]),
                shape=new_shape)
            result._num_threads = self._num_threads
            if check_canonical:
                result._has_canonical_format = bool(group_canonical[group])
                result._has_sorted_indices = bool(group_sorted[group])
            elif self._has_canonical_format:
                result._has_canonical_format = True
                result._has_sorted_indices = True
            else:
                result._has_canonical_format = False
                result._has_sorted_indices = self._has_sorted_indices
            results.append(result)
        return row_indices_list, results

    def split_minor(self,
                    column_group: np.ndarray,
                    column_local_index: np.ndarray,
                    group_num_columns: np.ndarray,
                    num_groups: int,
                    num_threads: int | None = None):
        """Split along the minor axis into `num_groups` sparse arrays in two
        parallel passes over the matrix.
        """
        M = self._swap(self._shape_as_2d)[0]
        if num_threads is None:
            num_threads = self._num_threads
        Bp_list = [numa_zeros(M + 1, dtype=np.int32, num_threads=num_threads)
                   for _ in range(num_groups)]
        group_nnz = np.zeros(num_groups, dtype=np.uint64)
        if M > 0 and self.nnz > 0:
            csr_split_minor1(column_group, self.indices, Bp_list, group_nnz,
                             num_threads, **split_by_width(Ap=self.indptr))
        group_num_columns_list = group_num_columns.tolist()
        group_nnz_list = group_nnz.tolist()
        Bp_list = [_finalize_indptr(Bp, num_threads, nnz_count)
                   for Bp, nnz_count in zip(Bp_list, group_nnz_list)]
        Bj_list = [
            numa_zeros(nnz_count, num_threads=num_threads,
                       dtype=get_indices_dtype([self.indices], Bp,
                                               num_columns))
            for Bp, num_columns, nnz_count in zip(
                Bp_list, group_num_columns_list, group_nnz_list)]
        Bx_list = [
            numa_zeros(nnz_count, dtype=self.dtype, num_threads=num_threads)
            for nnz_count in group_nnz_list]
        if M > 0 and self.nnz > 0:
            csr_split_minor2(
                column_group, column_local_index, self.indices,
                bitview(self.data), Bp_list, Bj_list, Bx_list, num_threads,
                **split_by_width(Ap=self.indptr))
        results = []
        for group in range(num_groups):
            new_shape = self._swap((M, group_num_columns_list[group])) \
                if self.ndim == 2 else (group_num_columns_list[group],)
            result = self.__class__(
                (Bx_list[group], Bj_list[group], Bp_list[group]),
                shape=new_shape)
            result._num_threads = self._num_threads
            result._has_sorted_indices = self._has_sorted_indices
            result._has_canonical_format = self._has_canonical_format
            # Keep shrunk `indices` as small as possible, like `__getitem__()`
            if self.indices.dtype != self.indptr.dtype:
                result = result.shrink_indices()
            results.append(result)
        return results


class csr_array(cs_matrix):
    format = 'csr'

    def _swap(self, x):
        return x[0], x[1]

    def tocsr(self, copy=False):
        return self.copy() if copy else self

    def tocsc(self, copy=False):
        result = csc_array(self._convert_format(), shape=self.shape)
        result._num_threads = self._num_threads
        # Conversion visits rows in order, so result indices are always sorted.
        # Thus, the result is canonical iff the input had no duplicate
        # (row, col) pairs; if the input is canonical that's guaranteed,
        # otherwise unknown.
        result._has_sorted_indices = True
        result._has_canonical_format = \
            True if self._has_canonical_format else self._has_canonical_format
        return result

    def equals(self, other: Any) -> bool:
        """
        Determine whether this `csr_array` equals another object.

        Args:
            other: another object

        Returns:
            `True` if `other` is a `csr_array` and has `data`, `indices` and
            `indptr` all equal to this one's, `False` otherwise. NaNs will
            always compare equal.
        """
        return isinstance(other, csr_array) and sparse_equal(self, other)

    def _getrow(self, i):
        """Returns a copy of row i of the matrix, as a (1 x n)
        CSR matrix (row vector).
        """
        if self.ndim == 1:
            if i not in (0, -1):
                error_message = f'index ({i}) out of range'
                raise IndexError(error_message)
            return self.reshape((1, self.shape[0]), copy=True)

        M, N = self.shape
        i = int(i)
        if i < 0:
            i += M
        if i < 0 or i >= M:
            error_message = f'index ({i}) out of range'
            raise IndexError(error_message)
        indptr, indices, data, has_canonical_format, has_sorted_indices = \
            get_csr_submatrix(self.indptr, self.indices, self.data, i, i + 1,
                              0, N, self._num_threads,
                              self._has_canonical_format,
                              self._has_sorted_indices)
        # Propagate non-canonicalness discovered on this row
        if self._has_canonical_format is None:
            if has_canonical_format is False:
                self._has_canonical_format = False
            if has_sorted_indices is False:
                self._has_sorted_indices = False
        result = self.__class__((data, indices, indptr), shape=(1, N),
                                dtype=self.dtype)
        result._num_threads = self._num_threads
        result._has_sorted_indices = has_sorted_indices
        result._has_canonical_format = has_canonical_format
        return result

    def _getcol(self, i):
        """Returns a copy of column i. A (m x 1) sparse array (column vector).
        """
        if self.ndim == 1:
            error_message = \
                'getcol not provided for 1d arrays. Use indexing A[j]'
            raise ValueError(error_message)
        M, N = self.shape
        i = int(i)
        if i < 0:
            i += N
        if i < 0 or i >= N:
            error_message = f'index ({i}) out of range'
            raise IndexError(error_message)
        indptr, indices, data, has_canonical_format, has_sorted_indices = \
            get_csr_submatrix(self.indptr, self.indices, self.data, 0, M, i,
                              i + 1, self._num_threads,
                              self._has_canonical_format,
                              self._has_sorted_indices)
        # Full row scan - propagate to parent unconditionally
        if self._has_canonical_format is None:
            self._has_canonical_format = has_canonical_format
            self._has_sorted_indices = has_sorted_indices
        result = self.__class__((data, indices, indptr), shape=(M, 1),
                                dtype=self.dtype)
        result._num_threads = self._num_threads
        result._has_sorted_indices = has_sorted_indices
        result._has_canonical_format = has_canonical_format
        return result

    def _get_int(self, idx):
        spot = np.flatnonzero(self.indices == idx)
        if spot.size:
            return self.data[spot[0]]
        return self.data.dtype.type(0)

    def _get_slice(self, idx):
        if idx == slice(None):
            return self.copy()
        if idx.step in (1, None):
            ret = self._get_submatrix(0, idx, copy=True)
            return ret.reshape(ret.shape[-1])
        return self._minor_slice(idx)

    def _get_intXarray(self, row, col):
        return self._getrow(row)._minor_index_fancy(col)

    def _get_intXslice(self, row, col):
        if col.step in (1, None):
            return self._get_submatrix(row, col, copy=True)

        M, N = self.shape
        start, stop, stride = col.indices(N)

        ii, jj = self.indptr[row:row+2]
        # Avoid overflow when subtracting `start`
        row_indices = self.indices[ii:jj].astype(np.int64, copy=False)
        row_data = self.data[ii:jj]

        if stride > 0:
            ind = (row_indices >= start) & (row_indices < stop)
        else:
            ind = (row_indices <= start) & (row_indices > stop)

        if abs(stride) > 1:
            ind &= (row_indices - start) % stride == 0

        row_indices = (row_indices[ind] - start) // stride
        row_data = row_data[ind]
        row_indptr = np.array([0, len(row_indices)], dtype=self.indptr.dtype)

        if stride < 0:
            row_data = row_data[::-1]
            row_indices = abs(row_indices[::-1])
        row_indices = row_indices.astype(self.indices.dtype, copy=False)

        shape = (1, max(0, int(np.ceil(float(stop - start) / stride))))
        result = self.__class__((row_data, row_indices, row_indptr),
                                shape=shape, dtype=self.dtype)
        result._num_threads = self._num_threads
        result._has_sorted_indices = self._has_sorted_indices
        result._has_canonical_format = self._has_canonical_format
        return result

    def _get_sliceXint(self, row, col):
        if row.step in (1, None):
            return self._get_submatrix(row, col, copy=True)
        return self._major_slice(row)._get_submatrix(minor=col)

    def _get_sliceXarray(self, row, col):
        return self._major_slice(row)._minor_index_fancy(col)

    def _get_arrayXint(self, row, col):
        return self._major_index_fancy(row)._get_submatrix(minor=col)

    def _get_arrayXslice(self, row, col):
        if col.step not in (1, None):
            col = np.arange(*col.indices(self.shape[1]))
            return self._get_arrayXarray(row, col)
        return self._major_index_fancy(row)._get_submatrix(minor=col)


class csc_array(cs_matrix):
    format = 'csc'

    def _swap(self, x):
        return x[1], x[0]

    def tocsc(self, copy=False):
        return self.copy() if copy else self

    def tocsr(self, copy=False):
        result = csr_array(self._convert_format(), shape=self.shape)
        result._num_threads = self._num_threads
        result._has_sorted_indices = True
        result._has_canonical_format = \
            True if self._has_canonical_format else self._has_canonical_format
        return result

    def equals(self, other: Any) -> bool:
        """
        Determine whether this `csc_array` equals another object.

        Args:
            other: another object

        Returns:
            `True` if `other` is a `csc_array` and has `data`, `indices` and
            `indptr` all equal to this one's, `False` otherwise. NaNs will
            always compare equal.
        """
        return isinstance(other, csc_array) and sparse_equal(self, other)

    def _getrow(self, i):
        """Returns a copy of row i of the matrix, as a (1 x n)
        CSR matrix (row vector).
        """
        M, N = self.shape
        i = int(i)
        if i < 0:
            i += M
        if i < 0 or i >= M:
            error_message = f'index ({i}) out of range'
            raise IndexError(error_message)
        return self._get_submatrix(minor=i).tocsr()

    def _getcol(self, i):
        """Returns a copy of column i of the matrix, as a (m x 1)
        CSC matrix (column vector).
        """
        M, N = self.shape
        i = int(i)
        if i < 0:
            i += N
        if i < 0 or i >= N:
            error_message = f'index ({i}) out of range'
            raise IndexError(error_message)
        return self._get_submatrix(major=i, copy=True)

    def _get_intXarray(self, row, col):
        return self._major_index_fancy(col)._get_submatrix(minor=row)

    def _get_intXslice(self, row, col):
        if col.step in (1, None):
            return self._get_submatrix(major=col, minor=row, copy=True)
        return self._major_slice(col)._get_submatrix(minor=row)

    def _get_sliceXint(self, row, col):
        if row.step in (1, None):
            return self._get_submatrix(major=col, minor=row, copy=True)
        return self._get_submatrix(major=col)._minor_slice(row)

    def _get_sliceXarray(self, row, col):
        return self._major_index_fancy(col)._minor_slice(row)

    def _get_arrayXint(self, row, col):
        return self._get_submatrix(major=col)._minor_index_fancy(row)

    def _get_arrayXslice(self, row, col):
        return self._major_slice(col)._minor_index_fancy(row)


def _make_deferred_dunder(name):
    def deferred(self, *args, **kwargs):
        return self._scipy_call(name, *args, **kwargs)
    deferred.__name__ = name
    return deferred


for _dunder_name in _DEFERRED_DUNDERS:
    setattr(cs_matrix, _dunder_name, _make_deferred_dunder(_dunder_name))
del _dunder_name


def _check_before_calling(scipy_method):
    @functools.wraps(scipy_method)
    def method(self, *args, **kwargs):
        for array in (self,) + args:
            if isinstance(array, cs_matrix):
                array._check_scipy_compatible(scipy_method.__name__)
        return scipy_method(self, *args, **kwargs)
    return method


def _attach_scipy_sparse(purpose='this operation'):
    """
    Attach `scipy.sparse._compressed._cs_matrix`, `scipy.sparse.csr_array`,
    and `scipy.sparse.csc_array` into the class hierarchy in place so that
    both existing and future `brisc.sparse` instances become genuine SciPy
    sparse arrays (passing `isinstance(..., scipy.sparse.sparray)` and
    `scipy.sparse.issparse(...)`). If SciPy isn't installed, raise an error
    saying that `purpose` requires it.
    """
    global _scipy_state, _scipy_hook
    if _scipy_state is not None:
        return
    _scipy_state = 'attaching'
    try:
        if _scipy_hook in sys.meta_path:
            sys.meta_path.remove(_scipy_hook)
        _scipy_hook = None
        with optional_dependencies(purpose, 'scipy'):
            from scipy import sparse
            from scipy.sparse._compressed import _cs_matrix
        try:
            cs_matrix.__bases__ = (_cs_matrix,)
            csr_array.__bases__ = (cs_matrix, sparse.csr_array)
            csc_array.__bases__ = (cs_matrix, sparse.csc_array)
        except TypeError:
            # Older SciPy (< 1.16) where `_spbase` did not inherit from
            # `SparseABC(abc.ABC)` has a different C object layout, so CPython
            # rejects in-place `__bases__` mutation. Leave `__getattr__` and
            # the dunder stubs installed to delegate seamlessly to a zero-copy
            # SciPy view instead.
            _scipy_state = 'fallback'
            return
        for name in ('__getattr__',) + _DEFERRED_DUNDERS:
            delattr(cs_matrix, name)
        # Raise an error when calling SciPy's methods on arrays it can't use,
        # except those that only use the array's `data`
        for cls in csr_array, csc_array:
            for name in dir(cls):
                method = getattr(cls, name)
                if isinstance(method, types.FunctionType) and \
                        method.__module__.startswith('scipy.sparse') and \
                        method.__module__ != 'scipy.sparse._data' and \
                        (name[0] != '_' or name in _DEFERRED_DUNDERS):
                    setattr(cls, name, _check_before_calling(method))
        _scipy_state = 'attached'
    finally:
        if _scipy_state == 'attaching':
            _scipy_state = None


class _ScipySparseImportHook:
    """
    One-shot `sys.meta_path` hook that fires as soon as anything imports
    `scipy.sparse`, patching `cs_matrix`/`csr_array`/`csc_array.__bases__`
    before the import returns.
    """
    def find_spec(self, fullname, path, target=None):
        if fullname != 'scipy.sparse':
            return None
        global _scipy_hook
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        _scipy_hook = None
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def wrapped_exec_module(module):
            exec_module(module)
            _attach_scipy_sparse()

        spec.loader.exec_module = wrapped_exec_module
        return spec


if 'scipy.sparse' in sys.modules:
    _attach_scipy_sparse()
else:
    _scipy_hook = _ScipySparseImportHook()
    sys.meta_path.insert(0, _scipy_hook)