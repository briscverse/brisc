# Cython utility functions, many of which underlie utils.py

import numpy as np
import threading
cimport numpy as np
np.import_array()
from cpython.buffer cimport PyBuffer_FillInfo
from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.math cimport M_PI
from libc.signal cimport SIGINT, SIG_IGN, raise_, sig_atomic_t
from libc.string cimport memcpy, memset
from libcpp cimport bool
from .cyutils cimport abs, atomic_or, betacf, cos, erfc, exp, \
    get_thread_offset, hypergeometric, lgamma, log, log1p, mix, nearbyint, \
    randint, sin, sort, sqrt
from .numa cimport numa_allocate, numa_free, numa_vector, uninitialized_vector
from .types cimport bit_width, castable, floating, indices_type, \
    indices_type2, indptr_type, unsigned_, unsigned_char_, unsigned_code, \
    unsigned_index, unsigned_long_long_, unsigned_numeric


cdef extern from "<omp.h>" nogil:
    int omp_get_dynamic() noexcept
    int omp_get_proc_bind() noexcept
    int omp_get_thread_limit() noexcept


cdef extern from "Python.h" nogil:
    ctypedef void (*PyOS_sighandler_t)(int) noexcept
    PyOS_sighandler_t PyOS_getsig(int)
    PyOS_sighandler_t PyOS_setsig(int, PyOS_sighandler_t)
    unsigned long PyThread_get_thread_ident()


ctypedef void (*sgemm_lp64_t)(
    const char*, const char*, const int*, const int*, const int*,
    const float*, const float*, const int*, const float*, const int*,
    const float*, float*, const int*, size_t, size_t) noexcept nogil
ctypedef void (*sgemm_ilp64_t)(
    const char*, const char*, const long long*, const long long*,
    const long long*, const float*, const float*, const long long*,
    const float*, const long long*, const float*, float*,
    const long long*, size_t, size_t) noexcept nogil
ctypedef void (*dgemm_lp64_t)(
    const char*, const char*, const int*, const int*, const int*,
    const double*, const double*, const int*, const double*, const int*,
    const double*, double*, const int*, size_t, size_t) noexcept nogil
ctypedef void (*dgemm_ilp64_t)(
    const char*, const char*, const long long*, const long long*,
    const long long*, const double*, const double*, const long long*,
    const double*, const long long*, const double*, double*, const long long*,
    size_t, size_t) noexcept nogil
ctypedef void (*dpotrf_lp64_t)(
    const char*, const int*, double*, const int*, int*, size_t) noexcept nogil
ctypedef void (*dpotrf_ilp64_t)(
    const char*, const long long*, double*, const long long*, long long*,
    size_t) noexcept nogil
ctypedef void (*dsyevd_lp64_t)(
    const char*, const char*, const int*, double*, const int*, double*,
    double*, const int*, int*, const int*, int*, size_t, size_t) \
    noexcept nogil
ctypedef void (*dsyevd_ilp64_t)(
    const char*, const char*, const long long*, double*,
    const long long*, double*, double*, const long long*, long long*,
    const long long*, long long*, size_t, size_t) noexcept nogil
ctypedef void (*dsyrk_lp64_t)(
    const char*, const char*, const int*, const int*, const double*,
    const double*, const int*, const double*, double*, const int*, size_t,
    size_t) noexcept nogil
ctypedef void (*dsyrk_ilp64_t)(
    const char*, const char*, const long long*, const long long*,
    const double*, const double*, const long long*, const double*, double*,
    const long long*, size_t, size_t) noexcept nogil
ctypedef void (*dtrsm_lp64_t)(
    const char*, const char*, const char*, const char*, const int*, const int*,
    const double*, const double*, const int*, double*, const int*, size_t,
    size_t, size_t, size_t) noexcept nogil
ctypedef void (*dtrsm_ilp64_t)(
    const char*, const char*, const char*, const char*, const long long*,
    const long long*, const double*, const double*, const long long*, double*,
    const long long*, size_t, size_t, size_t, size_t) noexcept nogil


# BLAS/LAPACK function pointers resolved from NumPy's loaded libraries
cdef void* sgemm_ptr = NULL
cdef bint sgemm_ilp64 = False
cdef void* dgemm_ptr = NULL
cdef bint dgemm_ilp64 = False
cdef void* dpotrf_ptr = NULL
cdef bint dpotrf_ilp64 = False
cdef void* dsyevd_ptr = NULL
cdef bint dsyevd_ilp64 = False
cdef void* dsyrk_ptr = NULL
cdef bint dsyrk_ilp64 = False
cdef void* dtrsm_ptr = NULL
cdef bint dtrsm_ilp64 = False


# State for `SigintChecker`, shared by all instances
cdef volatile sig_atomic_t sigint_received = 0
cdef PyOS_sighandler_t previous_sigint_handler = NULL
cdef unsigned nesting_depth = 0
cdef unsigned long main_thread_ident = threading.main_thread().ident


cdef void sigint_handler(int signal_number) noexcept nogil:
    global sigint_received
    sigint_received = 1
    # Reinstall the handler, since Windows resets it after each signal
    PyOS_setsig(SIGINT, sigint_handler)


cdef class SigintChecker:
    """
    A context manager for checking for KeyboardInterrupts inside parallel
    regions without acquiring the GIL:

    cdef SigintChecker checker
    with SigintChecker() as checker:
        for i in prange(n, nogil=True, num_threads=num_threads):
            ...
            if i % 8192 == 8191 and checker.interrupted():
                break

    On entry, it replaces the SIGINT handler with one that just records that a
    SIGINT arrived, which `interrupted()` reads. On exit, it restores the
    previous handler and, if a SIGINT arrived, re-sends it to that handler,
    which raises KeyboardInterrupt. If the previous handler does not raise,
    it raises KeyboardInterrupt anyway, since the interrupted loop's outputs
    are incomplete.

    Only the main thread runs Python's signal handlers, so on other threads,
    and when SIGINT is ignored, it does nothing and `interrupted()` always
    returns False.
    """
    def __enter__(self):
        global previous_sigint_handler, sigint_received, nesting_depth
        self.active = PyThread_get_thread_ident() == main_thread_ident and \
            PyOS_getsig(SIGINT) != <PyOS_sighandler_t> SIG_IGN
        if self.active:
            if nesting_depth == 0:
                sigint_received = 0
                previous_sigint_handler = PyOS_setsig(SIGINT, sigint_handler)
            nesting_depth += 1
        return self

    def __exit__(self, exception_type, exception, traceback):
        global nesting_depth
        if not self.active:
            return
        nesting_depth -= 1
        if nesting_depth == 0:
            PyOS_setsig(SIGINT, previous_sigint_handler)
            if sigint_received and exception_type is None:
                raise_(SIGINT)
                PyErr_CheckSignals()
                raise KeyboardInterrupt
        elif sigint_received and exception_type is None:
            raise KeyboardInterrupt

    cdef bint interrupted(self) noexcept nogil:
        return self.active and sigint_received


def bin_count(const bit_width[::1] arr,
              unsigned[::1] counts,
              unsigned num_threads):
    cdef unsigned long long start, end, i, num_bins, chunk_size, \
        num_elements = arr.shape[0]
    cdef unsigned thread_index
    cdef numa_vector[unsigned] thread_counts
    cdef unsigned* counts_pointer

    num_threads = min(num_threads, num_elements)
    if num_threads <= 1:
        counts[:] = 0
        for i in range(num_elements):
            counts[arr[i]] += 1
    else:
        # Store counts for each thread in a temporary buffer, then aggregate at
        # the end. As an optimization, put the counts for the last thread
        # (`thread_index == num_threads - 1`) directly into the final `counts`
        # array.
        num_bins = counts.shape[0]
        # Allocate outside the parallel region, since allocating inside would
        # make each thread acquire the GIL
        thread_counts = numa_vector[unsigned_](num_threads)
        thread_counts.resize((num_threads - 1) * num_bins)
        chunk_size = (num_elements + num_threads - 1) / num_threads
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start = thread_index * chunk_size
            if thread_index == num_threads - 1:
                end = num_elements
                counts[:] = 0
                for i in range(start, end):
                    counts[arr[i]] += 1
            else:
                counts_pointer = thread_counts.data() + thread_index * num_bins
                end = min(start + chunk_size, num_elements)
                for i in range(start, end):
                    counts_pointer[arr[i]] += 1

        # Aggregate counts from all threads except the last
        for thread_index in range(num_threads - 1):
            counts_pointer = thread_counts.data() + thread_index * num_bins
            for i in range(num_bins):
                counts[i] += counts_pointer[i]


def cast(np.ndarray input,
         np.ndarray output,
         const unsigned num_threads):
    # Cast `input` to `output`'s dtype, writing to `output`. Both must be
    # C-contiguous with the same number of elements.

    cdef unsigned thread_index, itemsize = output.itemsize, \
        input_itemsize = input.itemsize
    cdef unsigned long long start, end, num_elements = input.size
    cdef char* input_pointer = <char*> np.PyArray_DATA(input)
    cdef char* output_pointer = <char*> np.PyArray_DATA(output)
    cdef char input_kind = input.descr.kind, \
        output_kind = output.descr.kind

    if num_threads == 1:
        copy_cast_to(output_pointer, output_kind, itemsize, input_pointer,
                     input_kind, input_itemsize, num_elements, 0)
    else:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start = thread_index * num_elements / num_threads
            end = (thread_index + 1) * num_elements / num_threads
            copy_cast_to(output_pointer + start * itemsize, output_kind,
                         itemsize, input_pointer + start * input_itemsize,
                         input_kind, input_itemsize, end - start, 0)


def check_finite(const float[:, ::1] array,
                 unsigned num_threads,
                 num_cols=None):
    # Check finiteness of a 2D float32 array (or its first `num_cols` columns)
    # with bit-level checks `-Ofast` / `-ffinite-math-only` can't optimize out
    cdef unsigned row, col, bits, max_abs, thread_index, start, end, \
        num_rows = array.shape[0], num_checked_cols = array.shape[1]
    cdef bint has_nan = False, has_pos_inf = False, has_neg_inf = False, \
        thread_nan, thread_pos_inf, thread_neg_inf

    if num_cols is not None:
        num_checked_cols = num_cols

    num_threads = min(num_threads, num_rows)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start = <unsigned> (<unsigned long long> thread_index * num_rows /
                            num_threads)
        end = <unsigned> (<unsigned long long> (thread_index + 1) * num_rows /
                          num_threads)

        # Single branchless pass over the thread's slice: in IEEE-754 float32,
        # clearing the sign bit gives `< 0x7f800000` for every finite value,
        # `== 0x7f800000` for `±inf`, and `> 0x7f800000` for any `NaN`
        max_abs = 0
        for row in range(start, end):
            for col in range(num_checked_cols):
                # (Assigned first so Cython makes it thread-private)
                bits = 0
                memcpy(&bits, &array[row, col], sizeof(unsigned))
                max_abs = max(max_abs, bits & 0x7fffffffu)

        # Cold path: only rescan this thread's slice to distinguish `NaN`,
        # `+inf`, and `-inf` if a non-finite value was seen
        if max_abs >= 0x7f800000u:
            thread_nan = thread_pos_inf = thread_neg_inf = False
            for row in range(start, end):
                for col in range(num_checked_cols):
                    bits = 0
                    memcpy(&bits, &array[row, col], sizeof(unsigned))
                    thread_nan = thread_nan | \
                        ((bits & 0x7fffffffu) > 0x7f800000u)
                    thread_pos_inf = thread_pos_inf | (bits == 0x7f800000u)
                    thread_neg_inf = thread_neg_inf | (bits == 0xff800000u)
            atomic_or(has_nan, thread_nan)
            atomic_or(has_pos_inf, thread_pos_inf)
            atomic_or(has_neg_inf, thread_neg_inf)

    if has_nan:
        return True, np.nan
    elif has_pos_inf:
        return True, np.inf
    elif has_neg_inf:
        return True, -np.inf
    else:
        return False, 0


def concatenate_dense(list arrays,
                      np.ndarray output,
                      unsigned num_threads,
                      const long long[::1] offsets=None):
    # Copy `arrays` into `output`, casting any without `output`'s dtype and
    # adding `offsets[i]` to each element of `arrays[i]`, if specified (only
    # for int32 and int64 `output`, e.g. when concatenating indptrs)

    # Chunks are 64 bytes' worth of elements (or one element, for dtypes
    # wider than 64 bytes, like long strings)
    cdef unsigned array_index, thread_index, src_itemsize, \
        itemsize = output.itemsize, chunk_size = max(64 / itemsize, 1), \
        num_arrays = len(arrays)
    cdef unsigned long long num_elements, num_chunks, start_chunk, end_chunk, \
        current_chunk, array_offset, prev_chunk, start, end, \
        total_elements = 0, total_chunks = 0
    cdef uninitialized_vector[unsigned long long] element_count_buffer, \
        chunk_count_buffer, element_offset_buffer, chunk_offset_buffer
    cdef uninitialized_vector[char*] array_pointers
    cdef uninitialized_vector[char] kinds
    cdef uninitialized_vector[unsigned] itemsizes
    cdef unsigned long long[::1] element_count, chunk_count, element_offset, \
        chunk_offset
    cdef char* output_pointer = <char*> np.PyArray_DATA(output)
    cdef char* src
    cdef char* dest
    cdef const long long* offsets_pointer = NULL
    cdef np.ndarray array
    cdef char output_kind = output.descr.kind
    cdef SigintChecker checker

    if offsets is not None:
        offsets_pointer = &offsets[0]
    if num_threads == 1:
        # Copy each array, in 32-MB chunks to allow interrupt checks
        chunk_size = max(33_554_432 / itemsize, 1)
        for array_index in range(num_arrays):
            array = arrays[array_index]
            src = <char*> np.PyArray_DATA(array)
            src_itemsize = array.itemsize
            num_elements = array.size
            start = 0
            while start < num_elements:
                end = min(start + chunk_size, num_elements)
                copy_cast_to(output_pointer, output_kind, itemsize,
                             src + start * src_itemsize, array.descr.kind,
                             src_itemsize, end - start,
                             offsets_pointer[array_index]
                             if offsets_pointer != NULL else 0)
                output_pointer += (end - start) * itemsize
                start = end
                PyErr_CheckSignals()
    else:
        # Cache relevant information from each array:
        array_pointers.resize(num_arrays)
        kinds.resize(num_arrays)
        itemsizes.resize(num_arrays)
        element_count_buffer.resize(num_arrays)
        element_count = \
            <unsigned long long[:num_arrays]> element_count_buffer.data()
        chunk_count_buffer.resize(num_arrays)
        chunk_count = \
            <unsigned long long[:num_arrays]> chunk_count_buffer.data()
        element_offset_buffer.resize(num_arrays)
        element_offset = \
            <unsigned long long[:num_arrays]> element_offset_buffer.data()
        chunk_offset_buffer.resize(num_arrays)
        chunk_offset = \
            <unsigned long long[:num_arrays]> chunk_offset_buffer.data()

        for array_index in range(num_arrays):
            array = arrays[array_index]

            # 1) the pointer to each array's data, and its dtype's kind and
            # itemsize
            array_pointers[array_index] = <char*> np.PyArray_DATA(array)
            kinds[array_index] = array.descr.kind
            itemsizes[array_index] = array.itemsize

            # 2) the number of elements per array
            num_elements = array.size
            element_count[array_index] = num_elements

            # 3) the number of `chunk_size`-element chunks per array, rounding
            # up
            num_chunks = (num_elements + chunk_size - 1) / chunk_size
            chunk_count[array_index] = num_chunks

            # 4) the total number of elements and chunks up to the start of
            # each array
            element_offset[array_index] = total_elements
            chunk_offset[array_index] = total_chunks

            # 5) the total number of elements and chunks across all arrays
            total_elements += num_elements
            total_chunks += num_chunks

        if total_chunks == 0:
            return

        # Ensure each thread has at least one chunk to work on
        num_threads = min(num_threads, total_chunks)

        # Distribute threads across arrays, proportional to their number of
        # chunks. Each thread operates on a contiguous range of chunks, which
        # may span multiple arrays.
        with SigintChecker() as checker, nogil, \
                parallel(num_threads=num_threads):
            # Get the thread index
            thread_index = threadid()

            # Calculate the range of chunks this thread is responsible for
            start_chunk = (thread_index * total_chunks) / num_threads
            end_chunk = ((thread_index + 1) * total_chunks) / num_threads

            # Find the (first) array that corresponds to this thread's
            # chunk range, using a simple linear scan
            array_index = 0
            while chunk_offset[array_index] + \
                    chunk_count[array_index] <= start_chunk:
                array_index = array_index + 1

            # Copy data from the input arrays to the output array
            current_chunk = start_chunk
            while current_chunk < end_chunk:
                # Calculate the chunk offset within the current array
                array_offset = current_chunk - chunk_offset[array_index]

                # Calculate the destination pointer
                start = array_offset * chunk_size
                dest = output_pointer + \
                    (element_offset[array_index] + start) * itemsize

                # Calculate the number of chunks to copy from the current
                # array: min(remaining in array, remaining in thread)
                num_chunks = min(chunk_count[array_index] - array_offset,
                                 end_chunk - current_chunk)

                # Get the number of elements to copy from the current
                # array: min(num_chunks * chunk_size, remaining elements in
                # array)
                num_elements = min(num_chunks * chunk_size,
                                   element_count[array_index] - start)

                # Copy the data, casting if needed
                copy_cast_to(dest, output_kind, itemsize,
                             array_pointers[array_index] +
                             start * itemsizes[array_index],
                             kinds[array_index], itemsizes[array_index],
                             num_elements,
                             offsets_pointer[array_index]
                             if offsets_pointer != NULL else 0)

                # Update the position and array index
                prev_chunk = current_chunk
                current_chunk = current_chunk + num_chunks
                array_index = array_index + 1

                # Check for interrupts every 2^19 chunks (32 MB)
                if (prev_chunk >> 19) != (current_chunk >> 19):
                    if checker.interrupted():
                        break


def concatenate_dense_cols(list arrays,
                           np.ndarray output,
                           unsigned num_threads,
                           list row_indices=None):
    # Concatenate 2D C-contiguous arrays horizontally into `output`, casting
    # dtypes if needed, with optional per-array `uint32` row subsetting
    cdef unsigned array_index, i, row, num_arrays = len(arrays), \
        num_rows = output.shape[0], itemsize = output.itemsize
    cdef unsigned long long total_cols = output.shape[1], col_offset = 0
    cdef char output_kind = output.descr.kind
    cdef char* output_pointer = <char*> np.PyArray_DATA(output)
    cdef np.ndarray array
    cdef uninitialized_vector[char*] array_pointers
    cdef uninitialized_vector[const unsigned*] row_index_pointers
    cdef uninitialized_vector[char] kinds
    cdef uninitialized_vector[unsigned] itemsizes
    cdef uninitialized_vector[unsigned long long] num_cols, col_offsets, \
        row_bytes

    array_pointers.resize(num_arrays)
    row_index_pointers.resize(num_arrays)
    kinds.resize(num_arrays)
    itemsizes.resize(num_arrays)
    num_cols.resize(num_arrays)
    col_offsets.resize(num_arrays)
    row_bytes.resize(num_arrays)
    for array_index in range(num_arrays):
        array = arrays[array_index]
        array_pointers[array_index] = <char*> np.PyArray_DATA(array)
        kinds[array_index] = array.descr.kind
        itemsizes[array_index] = array.itemsize
        num_cols[array_index] = array.shape[1]
        col_offsets[array_index] = col_offset
        row_bytes[array_index] = \
            <unsigned long long> array.shape[1] * array.itemsize
        col_offset += array.shape[1]
        if row_indices is None or row_indices[array_index] is None:
            row_index_pointers[array_index] = NULL
        else:
            row_index_pointers[array_index] = \
                <const unsigned*> np.PyArray_DATA(row_indices[array_index])

    num_threads = min(num_threads, num_rows)
    if num_threads <= 1:
        with nogil:
            for i in range(num_rows):
                for array_index in range(num_arrays):
                    if num_cols[array_index] > 0:
                        row = i if row_index_pointers[array_index] == NULL \
                            else row_index_pointers[array_index][i]
                        copy_cast_to(
                            output_pointer +
                            (i * total_cols + col_offsets[array_index]) *
                            itemsize,
                            output_kind, itemsize,
                            array_pointers[array_index] +
                            row * row_bytes[array_index],
                            kinds[array_index], itemsizes[array_index],
                            num_cols[array_index], 0)
    else:
        for i in prange(num_rows, nogil=True, num_threads=num_threads):
            for array_index in range(num_arrays):
                if num_cols[array_index] > 0:
                    row = i if row_index_pointers[array_index] == NULL else \
                        row_index_pointers[array_index][i]
                    copy_cast_to(
                        output_pointer +
                        (i * total_cols + col_offsets[array_index]) * itemsize,
                        output_kind, itemsize,
                        array_pointers[array_index] +
                        row * row_bytes[array_index],
                        kinds[array_index], itemsizes[array_index],
                        num_cols[array_index], 0)


cdef inline void copy_cast(castable* dest,
                           const char* src,
                           const char src_kind,
                           const unsigned src_size,
                           const unsigned long long n,
                           const castable offset) noexcept nogil:
    # Copy `n` elements from `src` to `dest`, casting from the numpy dtype with
    # kind `src_kind` and itemsize `src_size`, and adding `offset`

    cdef unsigned long long j
    if src_kind == c'f':
        if castable is not bool and sizeof(castable) <= 2:
            # Convert floats to 1- and 2-byte integers via int (like compilers
            # do anyway), so the bits are the same whether they're signed or
            # unsigned
            if src_size == 4:
                for j in range(n):
                    dest[j] = <castable> <int> (<const float*> src)[j] + offset
            else:
                for j in range(n):
                    dest[j] = \
                        <castable> <int> (<const double*> src)[j] + offset
        elif src_size == 4:
            for j in range(n):
                dest[j] = <castable> (<const float*> src)[j] + offset
        else:
            for j in range(n):
                dest[j] = <castable> (<const double*> src)[j] + offset
    elif src_kind == c'i':
        if src_size == 8:
            for j in range(n):
                dest[j] = <castable> (<const long long*> src)[j] + offset
        elif src_size == 4:
            for j in range(n):
                dest[j] = <castable> (<const int*> src)[j] + offset
        elif src_size == 2:
            for j in range(n):
                dest[j] = <castable> (<const short*> src)[j] + offset
        else:
            for j in range(n):
                dest[j] = <castable> (<const signed char*> src)[j] + offset
    else:  # unsigned integers and bools
        if src_size == 4:
            for j in range(n):
                dest[j] = <castable> (<const unsigned*> src)[j] + offset
        elif src_size == 2:
            for j in range(n):
                dest[j] = <castable> (<const unsigned short*> src)[j] + offset
        elif src_size == 8:
            for j in range(n):
                dest[j] = \
                    <castable> (<const unsigned long long*> src)[j] + offset
        else:
            for j in range(n):
                dest[j] = <castable> (<const unsigned char*> src)[j] + offset


cdef void copy_cast_to(char* dest,
                       const char dest_kind,
                       const unsigned dest_size,
                       const char* src,
                       const char src_kind,
                       const unsigned src_size,
                       const unsigned long long n,
                       const long long offset) noexcept nogil:
    # `copy_cast()` to a `dest` whose type is only known at runtime. A non-zero
    # `offset` is only supported for int32 and int64 `dest`.

    cdef unsigned long long j
    if offset:
        if dest_size == 8:
            copy_cast(<long long*> dest, src, src_kind, src_size, n, offset)
        else:
            copy_cast(<int*> dest, src, src_kind, src_size, n, <int> offset)
    elif dest_size == src_size and (
            dest_kind == src_kind or
            (dest_kind == c'i' or dest_kind == c'u') and src_kind != c'f'):
        # Same dtype, or same-width integers (including bools to integers),
        # which have the same bits, so no cast is needed
        memcpy(dest, src, n * src_size)
    elif dest_kind == c'f':
        if dest_size == 4:
            copy_cast(<float*> dest, src, src_kind, src_size, n, 0)
        else:
            copy_cast(<double*> dest, src, src_kind, src_size, n, 0)
    elif dest_kind == c'b':
        copy_cast(<bool*> dest, src, src_kind, src_size, n, 0)
    elif src_kind != c'f' or dest_kind == c'i' or dest_size <= 2:
        # An integer's bits don't depend on whether we write it as signed or
        # unsigned, unless it comes from a float and is wider than 2 bytes
        # (see `copy_cast()`)
        if dest_size == 8:
            copy_cast(<long long*> dest, src, src_kind, src_size, n, 0)
        elif dest_size == 4:
            copy_cast(<int*> dest, src, src_kind, src_size, n, 0)
        elif dest_size == 2:
            copy_cast(<short*> dest, src, src_kind, src_size, n, 0)
        else:
            copy_cast(<signed char*> dest, src, src_kind, src_size, n, 0)
    elif dest_size == 4:
        # Floats to 4- and 8-byte unsigned integers are the only casts that
        # need unsigned `dest` types, so write them here rather than adding
        # these types to `castable`
        if src_size == 4:
            for j in range(n):
                (<unsigned*> dest)[j] = <unsigned> (<const float*> src)[j]
        else:
            for j in range(n):
                (<unsigned*> dest)[j] = <unsigned> (<const double*> src)[j]
    elif src_size == 4:
        for j in range(n):
            (<unsigned long long*> dest)[j] = \
                <unsigned long long> (<const float*> src)[j]
    else:
        for j in range(n):
            (<unsigned long long*> dest)[j] = \
                <unsigned long long> (<const double*> src)[j]


cdef void count_subset_cols(const indptr_type[::1] Ap,
                            const indices_type[::1] Aj,
                            const int[::1] column_map,
                            long long[::1] indptr,
                            const unsigned row_offset,
                            unsigned num_threads) noexcept:
    cdef unsigned i, thread_index, start_row, end_row, \
        num_rows = Ap.shape[0] - 1
    cdef indptr_type jj
    cdef long long row_nnz

    num_threads = min(num_threads, num_rows)
    if column_map is None:
        for i in prange(num_rows, nogil=True, num_threads=num_threads):
            indptr[row_offset + i + 1] = Ap[i + 1] - Ap[i]
    elif Ap[num_rows] > 0:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(Ap, thread_index, num_threads)
            for i in range(start_row, end_row):
                row_nnz = 0
                for jj in range(Ap[i], Ap[i + 1]):
                    if column_map[Aj[jj]] >= 0:
                        row_nnz = row_nnz + 1
                indptr[row_offset + i + 1] = row_nnz


cdef void _csr_hstack(list arrays,
                      const long long[::1] offsets,
                      np.ndarray data,
                      indices_type[::1] indices,
                      indptr_type[::1] indptr,
                      unsigned num_threads,
                      list row_indices) except *:
    # Closely based on SciPy's `csr_hstack()` function from sparsetools/csr.h,
    # but cast each array's `data` and `indices` to the output's dtypes, with
    # optional per-array row subsetting

    cdef unsigned array_index, i, thread_index, start_row, end_row, row, \
        num_arrays = len(arrays), num_major = indptr.shape[0] - 1, \
        itemsize = data.itemsize
    cdef char data_kind = data.descr.kind
    cdef long long total_nnz, start, end
    cdef char* data_pointer = <char*> np.PyArray_DATA(data)
    cdef const int* indptr32
    cdef const long long* indptr64
    cdef np.ndarray array_data, array_indices, array_indptr
    cdef uninitialized_vector[char*] data_pointers, indices_pointers, \
        indptr_pointers
    cdef uninitialized_vector[const unsigned*] row_index_pointers
    cdef uninitialized_vector[char] data_kinds
    cdef uninitialized_vector[unsigned] data_itemsizes, indices_itemsizes, \
        indptr_itemsizes
    cdef SigintChecker checker

    data_pointers.resize(num_arrays)
    indices_pointers.resize(num_arrays)
    indptr_pointers.resize(num_arrays)
    row_index_pointers.resize(num_arrays)
    data_kinds.resize(num_arrays)
    data_itemsizes.resize(num_arrays)
    indices_itemsizes.resize(num_arrays)
    indptr_itemsizes.resize(num_arrays)

    # Get pointers to the start of each sparse array's `data`, `indices` and
    # `indptr`, and their dtypes' kinds and itemsizes
    for array_index in range(num_arrays):
        array_data = arrays[array_index].data
        array_indices = arrays[array_index].indices
        array_indptr = arrays[array_index].indptr
        data_pointers[array_index] = <char*> np.PyArray_DATA(array_data)
        indices_pointers[array_index] = <char*> np.PyArray_DATA(array_indices)
        indptr_pointers[array_index] = <char*> np.PyArray_DATA(array_indptr)
        data_kinds[array_index] = array_data.descr.kind
        data_itemsizes[array_index] = array_data.itemsize
        indices_itemsizes[array_index] = array_indices.itemsize
        indptr_itemsizes[array_index] = array_indptr.itemsize
        if row_indices is None or row_indices[array_index] is None:
            row_index_pointers[array_index] = NULL
        else:
            row_index_pointers[array_index] = \
                <const unsigned*> np.PyArray_DATA(row_indices[array_index])

    if num_major == 0:
        indptr[0] = 0
        return

    num_threads = min(num_threads, num_major)
    with SigintChecker() as checker, nogil:
        # Compute `indptr` directly when rows are not subsetted; when
        # `row_indices` is provided, the caller already computed `indptr`
        if row_indices is None:
            indptr[0] = 0
            for i in prange(num_major, num_threads=num_threads):
                total_nnz = 0
                for array_index in range(num_arrays):
                    if indptr_itemsizes[array_index] == 8:
                        total_nnz = total_nnz + \
                            (<long long*> indptr_pointers[array_index])[i + 1]
                    else:
                        total_nnz = total_nnz + \
                            (<int*> indptr_pointers[array_index])[i + 1]
                indptr[i + 1] = total_nnz

        if indptr[num_major] > 0:
            # Copy rows across threads balanced by output nnz
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                start_row, end_row = \
                    get_thread_offset(indptr, thread_index, num_threads)
                for i in range(start_row, end_row):
                    total_nnz = indptr[i]
                    for array_index in range(num_arrays):
                        row = i if row_index_pointers[array_index] == NULL \
                            else row_index_pointers[array_index][i]
                        if indptr_itemsizes[array_index] == 8:
                            indptr64 = \
                                <const long long*> indptr_pointers[array_index]
                            start = indptr64[row]
                            end = indptr64[row + 1]
                        else:
                            indptr32 = \
                                <const int*> indptr_pointers[array_index]
                            start = indptr32[row]
                            end = indptr32[row + 1]
                        if end > start:
                            copy_cast_to(
                                data_pointer + total_nnz * itemsize, data_kind,
                                itemsize, data_pointers[array_index] +
                                start * data_itemsizes[array_index],
                                data_kinds[array_index],
                                data_itemsizes[array_index], end - start, 0)
                            copy_cast(
                                &indices[total_nnz],
                                indices_pointers[array_index] +
                                start * indices_itemsizes[array_index], c'u',
                                indices_itemsizes[array_index], end - start,
                                offsets[array_index])
                            total_nnz = total_nnz + end - start
                    if i % 8192 == 8191 and checker.interrupted():
                        break


def csr_hstack(list arrays,
               const long long[::1] offsets,
               np.ndarray data,
               indices_type[::1] indices,
               int[::1] indptr32,
               long long[::1] indptr64,
               unsigned num_threads,
               list row_indices):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _csr_hstack(arrays, offsets, data, indices, indptr64, num_threads,
                    row_indices)
    else:
        _csr_hstack(arrays, offsets, data, indices, indptr32, num_threads,
                    row_indices)


def csr_hstack_indptr(list arrays,
                      list row_indices,
                      long long[::1] indptr,
                      unsigned num_threads):
    # Compute output `indptr` for `csr_hstack()` when rows are subsetted or
    # reordered per input array, avoiding intermediate copies of `X`
    cdef unsigned array_index, i, row, num_arrays = len(arrays), \
        num_major = indptr.shape[0] - 1
    cdef long long row_nnz
    cdef np.ndarray array_indptr
    cdef const int* indptr32
    cdef const long long* indptr64
    cdef uninitialized_vector[const int*] indptr32_pointers
    cdef uninitialized_vector[const long long*] indptr64_pointers
    cdef uninitialized_vector[const unsigned*] row_index_pointers

    indptr32_pointers.resize(num_arrays)
    indptr64_pointers.resize(num_arrays)
    row_index_pointers.resize(num_arrays)
    for array_index in range(num_arrays):
        array_indptr = arrays[array_index].indptr
        if array_indptr.itemsize == 8:
            indptr64_pointers[array_index] = \
                <const long long*> np.PyArray_DATA(array_indptr)
            indptr32_pointers[array_index] = NULL
        else:
            indptr32_pointers[array_index] = \
                <const int*> np.PyArray_DATA(array_indptr)
            indptr64_pointers[array_index] = NULL
        if row_indices[array_index] is None:
            row_index_pointers[array_index] = NULL
        else:
            row_index_pointers[array_index] = \
                <const unsigned*> np.PyArray_DATA(row_indices[array_index])

    if num_major == 0:
        indptr[0] = 0
        return
    num_threads = min(num_threads, num_major)
    for i in prange(num_major, nogil=True, num_threads=num_threads):
        row_nnz = 0
        for array_index in range(num_arrays):
            row = i if row_index_pointers[array_index] == NULL else \
                row_index_pointers[array_index][i]
            indptr64 = indptr64_pointers[array_index]
            if indptr64 != NULL:
                row_nnz = row_nnz + indptr64[row + 1] - indptr64[row]
            else:
                indptr32 = indptr32_pointers[array_index]
                row_nnz = row_nnz + indptr32[row + 1] - indptr32[row]
        indptr[i + 1] = row_nnz
    parallel_cumsum(indptr, num_threads)


cdef void _csr_vstack_subset_cols(list arrays,
                                  list column_maps,
                                  np.ndarray data,
                                  indices_type[::1] indices,
                                  const indptr_type[::1] indptr,
                                  unsigned num_threads) except *:
    # Concatenate CSR arrays vertically while subsetting and reordering columns
    # on the fly using per-array `column_maps` (`None` if unchanged), avoiding
    # intermediate copies of `X`
    cdef unsigned array_index, thread_index, start_row, end_row, row, \
        local_row, src_itemsize, num_arrays = len(arrays), \
        total_major = indptr.shape[0] - 1, itemsize = data.itemsize
    cdef char src_kind, data_kind = data.descr.kind
    cdef long long start, end, dest
    cdef char* data_pointer = <char*> np.PyArray_DATA(data)
    cdef const char* src_data
    cdef const int* indptr32
    cdef const int* column_map
    cdef const long long* indptr64
    cdef np.ndarray array_data, array_indices, array_indptr
    cdef uninitialized_vector[char*] data_pointers, indices_pointers, \
        indptr_pointers
    cdef uninitialized_vector[const int*] column_map_pointers
    cdef uninitialized_vector[char] data_kinds, data_same
    cdef uninitialized_vector[unsigned] data_itemsizes, indices_itemsizes, \
        indptr_itemsizes, row_offsets
    cdef SigintChecker checker

    data_pointers.resize(num_arrays)
    indices_pointers.resize(num_arrays)
    indptr_pointers.resize(num_arrays)
    column_map_pointers.resize(num_arrays)
    data_kinds.resize(num_arrays)
    data_same.resize(num_arrays)
    data_itemsizes.resize(num_arrays)
    indices_itemsizes.resize(num_arrays)
    indptr_itemsizes.resize(num_arrays)
    row_offsets.resize(num_arrays + 1)

    row_offsets[0] = 0
    for array_index in range(num_arrays):
        array_data = arrays[array_index].data
        array_indices = arrays[array_index].indices
        array_indptr = arrays[array_index].indptr
        data_pointers[array_index] = <char*> np.PyArray_DATA(array_data)
        indices_pointers[array_index] = <char*> np.PyArray_DATA(array_indices)
        indptr_pointers[array_index] = <char*> np.PyArray_DATA(array_indptr)
        data_kinds[array_index] = array_data.descr.kind
        data_itemsizes[array_index] = array_data.itemsize
        indices_itemsizes[array_index] = array_indices.itemsize
        indptr_itemsizes[array_index] = array_indptr.itemsize
        data_same[array_index] = data_itemsizes[array_index] == itemsize and (
            data_kinds[array_index] == data_kind or
            (data_kind == c'i' or data_kind == c'u') and
            data_kinds[array_index] != c'f')
        if column_maps[array_index] is None:
            column_map_pointers[array_index] = NULL
        else:
            column_map_pointers[array_index] = \
                <const int*> np.PyArray_DATA(column_maps[array_index])
        row_offsets[array_index + 1] = \
            row_offsets[array_index] + array_indptr.shape[0] - 1

    if indptr[total_major] == 0:
        return

    num_threads = min(num_threads, total_major)
    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = \
            get_thread_offset(indptr, thread_index, num_threads)
        array_index = 0
        while array_index + 1 < num_arrays and \
                row_offsets[array_index + 1] <= start_row:
            array_index = array_index + 1

        for row in range(start_row, end_row):
            while row >= row_offsets[array_index + 1]:
                array_index = array_index + 1
            local_row = row - row_offsets[array_index]
            if indptr_itemsizes[array_index] == 8:
                indptr64 = <const long long*> indptr_pointers[array_index]
                start = indptr64[local_row]
                end = indptr64[local_row + 1]
            else:
                indptr32 = <const int*> indptr_pointers[array_index]
                start = indptr32[local_row]
                end = indptr32[local_row + 1]
            if start == end:
                continue
            dest = indptr[row]
            column_map = column_map_pointers[array_index]
            src_data = data_pointers[array_index]
            src_itemsize = data_itemsizes[array_index]
            src_kind = data_kinds[array_index]
            if column_map == NULL:
                copy_cast_to(
                    data_pointer + dest * itemsize, data_kind, itemsize,
                    src_data + start * src_itemsize, src_kind, src_itemsize,
                    end - start, 0)
                if indices_itemsizes[array_index] == sizeof(indices_type):
                    memcpy(&indices[dest],
                           indices_pointers[array_index] +
                           start * sizeof(indices_type),
                           (end - start) * sizeof(indices_type))
                else:
                    copy_cast(&indices[dest],
                              indices_pointers[array_index] +
                              start * indices_itemsizes[array_index], c'u',
                              indices_itemsizes[array_index], end - start, 0)
            elif indices_itemsizes[array_index] == 2:
                scatter_subset_row(
                    <const unsigned short*> indices_pointers[array_index],
                    start, end, column_map, src_data, src_kind, src_itemsize,
                    data_same[array_index], data_pointer, data_kind, itemsize,
                    indices, dest)
            elif indices_itemsizes[array_index] == 8:
                scatter_subset_row(
                    <const long long*> indices_pointers[array_index], start,
                    end, column_map, src_data, src_kind, src_itemsize,
                    data_same[array_index], data_pointer, data_kind, itemsize,
                    indices, dest)
            else:
                scatter_subset_row(
                    <const int*> indices_pointers[array_index], start, end,
                    column_map, src_data, src_kind, src_itemsize,
                    data_same[array_index], data_pointer, data_kind, itemsize,
                    indices, dest)
            if row % 8192 == 8191 and checker.interrupted():
                break


def csr_vstack_subset_cols(list arrays,
                           list column_maps,
                           np.ndarray data,
                           indices_type[::1] indices,
                           const int[::1] indptr32,
                           const long long[::1] indptr64,
                           unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _csr_vstack_subset_cols(arrays, column_maps, data, indices, indptr64,
                                num_threads)
    else:
        _csr_vstack_subset_cols(arrays, column_maps, data, indices, indptr32,
                                num_threads)


def csr_vstack_subset_cols_indptr(list arrays,
                                  list column_maps,
                                  long long[::1] indptr,
                                  unsigned num_threads):
    # Compute output `indptr` for `csr_vstack_subset_cols()`
    cdef unsigned array_index, num_rows, itemsize, row_offset = 0, \
        num_arrays = len(arrays)
    cdef const unsigned short[::1] Aj16
    cdef const int[::1] Ap32, Aj32, column_map
    cdef const long long[::1] Ap64, Aj64

    for array_index in range(num_arrays):
        num_rows = arrays[array_index].indptr.shape[0] - 1
        if num_rows == 0:
            continue
        column_map = column_maps[array_index]
        itemsize = arrays[array_index].indices.itemsize
        if itemsize == 2:
            Aj16 = arrays[array_index].indices
        elif itemsize == 4:
            Aj32 = arrays[array_index].indices
        else:
            Aj64 = arrays[array_index].indices
        if arrays[array_index].indptr.itemsize == 8:
            Ap64 = arrays[array_index].indptr
            if itemsize == 2:
                count_subset_cols(Ap64, Aj16, column_map, indptr, row_offset,
                                  num_threads)
            elif itemsize == 4:
                count_subset_cols(Ap64, Aj32, column_map, indptr, row_offset,
                                  num_threads)
            else:
                count_subset_cols(Ap64, Aj64, column_map, indptr, row_offset,
                                  num_threads)
        else:
            Ap32 = arrays[array_index].indptr
            if itemsize == 2:
                count_subset_cols(Ap32, Aj16, column_map, indptr, row_offset,
                                  num_threads)
            else:
                count_subset_cols(Ap32, Aj32, column_map, indptr, row_offset,
                                  num_threads)
        row_offset += num_rows
    parallel_cumsum(indptr, num_threads)


cdef void dgemm(const char transa,
                const char transb,
                const int m,
                const int n,
                const int k,
                const double alpha,
                const double* a,
                const int lda,
                const double* b,
                const int ldb,
                const double beta,
                double* c,
                const int ldc) noexcept nogil:
    cdef long long m64, n64, k64, lda64, ldb64, ldc64

    if dgemm_ilp64:
        m64 = m
        n64 = n
        k64 = k
        lda64 = lda
        ldb64 = ldb
        ldc64 = ldc
        (<dgemm_ilp64_t> dgemm_ptr)(
            &transa, &transb, &m64, &n64, &k64, &alpha, a, &lda64, b, &ldb64,
            &beta, c, &ldc64, 1, 1)
        return
    (<dgemm_lp64_t> dgemm_ptr)(
        &transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c,
        &ldc, 1, 1)


cdef int dpotrf(const char uplo,
                const int n,
                double* a,
                const int lda) noexcept nogil:
    cdef int info = 0
    cdef long long n64, lda64, info64 = 0

    if dpotrf_ilp64:
        n64 = n
        lda64 = lda
        (<dpotrf_ilp64_t> dpotrf_ptr)(&uplo, &n64, a, &lda64, &info64, 1)
        return <int> info64
    (<dpotrf_lp64_t> dpotrf_ptr)(&uplo, &n, a, &lda, &info, 1)
    return info


cdef int dsyevd(const char jobz,
                const char uplo,
                const int n,
                double* a,
                const int lda,
                double* w,
                double* work,
                const int lwork,
                long long* iwork,
                const int liwork) noexcept nogil:
    cdef int info = 0
    cdef long long n64, lda64, lwork64, liwork64, info64 = 0

    if dsyevd_ilp64:
        n64 = n
        lda64 = lda
        lwork64 = lwork
        liwork64 = liwork
        (<dsyevd_ilp64_t> dsyevd_ptr)(
            &jobz, &uplo, &n64, a, &lda64, w, work, &lwork64, iwork,
            &liwork64, &info64, 1, 1)
        return <int> info64
    (<dsyevd_lp64_t> dsyevd_ptr)(
        &jobz, &uplo, &n, a, &lda, w, work, &lwork, <int*> iwork, &liwork,
        &info, 1, 1)
    if liwork == -1:
        iwork[0] = (<int*> iwork)[0]
    return info


cdef void dsyrk(const char uplo,
                const char trans,
                const int n,
                const int k,
                const double alpha,
                const double* a,
                const int lda,
                const double beta,
                double* c,
                const int ldc) noexcept nogil:
    cdef long long n64, k64, lda64, ldc64

    if dsyrk_ilp64:
        n64 = n
        k64 = k
        lda64 = lda
        ldc64 = ldc
        (<dsyrk_ilp64_t> dsyrk_ptr)(
            &uplo, &trans, &n64, &k64, &alpha, a, &lda64, &beta, c, &ldc64, 1,
            1)
        return
    (<dsyrk_lp64_t> dsyrk_ptr)(
        &uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c, &ldc, 1, 1)


cdef void dtrsm(const char side,
                const char uplo,
                const char transa,
                const char diag,
                const int m,
                const int n,
                const double alpha,
                const double* a,
                const int lda,
                double* b,
                const int ldb) noexcept nogil:
    cdef long long m64, n64, lda64, ldb64

    if dtrsm_ilp64:
        m64 = m
        n64 = n
        lda64 = lda
        ldb64 = ldb
        (<dtrsm_ilp64_t> dtrsm_ptr)(
            &side, &uplo, &transa, &diag, &m64, &n64, &alpha, a, &lda64, b,
            &ldb64, 1, 1, 1, 1)
        return
    (<dtrsm_lp64_t> dtrsm_ptr)(
        &side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb, 1, 1,
        1, 1)


def get_count_at_least_threshold_csr(const unsigned_numeric[::1] data,
                                     const indptr_type[::1] indptr,
                                     const unsigned threshold,
                                     char[::1] output,
                                     unsigned num_threads):
    cdef unsigned long long i, j, num_major = output.shape[0]
    cdef unsigned thread_index
    cdef unsigned_numeric count
    cdef unsigned long long unsigned_count
    cdef unsigned start_row, end_row

    # Integer counts are summed in an unsigned 64-bit accumulator to avoid
    # overflow; floating-point counts are summed in their own data type
    # (`count`). The branches on `unsigned_numeric` are resolved at compile
    # time.
    num_threads = min(num_threads, num_major)
    if num_threads <= 1:
        for i in range(num_major):
            if unsigned_numeric is float or unsigned_numeric is double:
                count = 0
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    count += data[j]
                output[i] = count >= <unsigned_numeric> threshold
            else:
                unsigned_count = 0
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    unsigned_count += data[j]
                output[i] = unsigned_count >= threshold
    else:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(indptr, thread_index, num_threads)

            for i in range(start_row, end_row):
                if unsigned_numeric is float or unsigned_numeric is double:
                    count = 0
                    for j in range(<unsigned long long> indptr[i],
                                   <unsigned long long> indptr[i + 1]):
                        count = count + data[j]
                    output[i] = count >= <unsigned_numeric> threshold
                else:
                    unsigned_count = 0
                    for j in range(<unsigned long long> indptr[i],
                                   <unsigned long long> indptr[i + 1]):
                        unsigned_count = unsigned_count + data[j]
                    output[i] = unsigned_count >= threshold


def get_omp_dynamic():
    return omp_get_dynamic()


def get_omp_proc_bind():
    return omp_get_proc_bind()


def get_omp_thread_limit():
    return omp_get_thread_limit()


def getnnz_at_least_threshold_csr(
        const indptr_type[::1] indptr,
        const indptr_type threshold,
        char[::1] output,
        unsigned num_threads):
    cdef unsigned long long i, num_major = output.shape[0]

    num_threads = min(num_threads, num_major)
    if num_threads <= 1:
        for i in range(num_major):
            output[i] = (indptr[i + 1] - indptr[i]) >= threshold
    else:
        for i in prange(num_major, nogil=True,
                        num_threads=num_threads):
            output[i] = (indptr[i + 1] - indptr[i]) >= threshold


def getnnz_csr(const indptr_type[::1] indptr,
               unsigned[::1] output,
               unsigned num_threads):
    cdef unsigned long long i, num_major = output.shape[0]

    num_threads = min(num_threads, num_major)
    if num_threads <= 1:
        for i in range(num_major):
            output[i] = indptr[i + 1] - indptr[i]
    else:
        for i in prange(num_major, nogil=True,
                        num_threads=num_threads):
            output[i] = indptr[i + 1] - indptr[i]


def greater_than_or_equal(const unsigned_numeric[::1] values,
                          const unsigned_numeric threshold,
                          char[::1] output,
                          unsigned num_threads):
    cdef unsigned long long i, num_major = output.shape[0]

    num_threads = min(num_threads, num_major)
    if num_threads <= 1:
        for i in range(num_major):
            output[i] = values[i] >= threshold
    else:
        for i in prange(num_major, nogil=True,
                        num_threads=num_threads):
            output[i] = values[i] >= threshold


def has_all_zero_columns(const unsigned_numeric[:, ::1] X):
    cdef unsigned i, j
    for j in range(X.shape[1]):
        for i in range(X.shape[0]):
            if X[i, j]:
                break
        else:
            return True
    return False


def has_duplicates(const unsigned long long[::1] values,
                   unsigned num_threads):
    # Check whether `values` contains any duplicate 64-bit hashes using a
    # 1024-way parallel radix partition on the top 10 bits followed by
    # per-bucket sorting
    cdef unsigned thread_index, bucket, num_buckets = 1024
    cdef unsigned long long i, start, end, running_offset, count, value, \
        bucket_start, bucket_end, num_elements = values.shape[0]
    cdef bint has_duplicate = False
    cdef numa_vector[unsigned long long] buckets_buffer, thread_offsets_buffer
    cdef uninitialized_vector[unsigned long long] bucket_offsets_buffer
    cdef unsigned long long[::1] buckets, bucket_offsets
    cdef unsigned long long[:, ::1] thread_offsets

    num_threads = min(num_threads, num_elements)
    buckets_buffer = numa_vector[unsigned_long_long_](num_threads)
    buckets_buffer.resize(num_elements)
    buckets = <unsigned long long[:num_elements]> buckets_buffer.data()
    thread_offsets_buffer = numa_vector[unsigned_long_long_](num_threads)
    thread_offsets_buffer.resize(
        <unsigned long long> (num_threads + 1) * num_buckets)
    thread_offsets = \
        <unsigned long long[:num_threads + 1, :num_buckets]> \
        thread_offsets_buffer.data()
    bucket_offsets_buffer.resize(num_buckets + 1)
    bucket_offsets = \
        <unsigned long long[:num_buckets + 1]> bucket_offsets_buffer.data()

    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = thread_index * num_elements / num_threads
            end = (thread_index + 1) * num_elements / num_threads
            for i in range(start, end):
                thread_offsets[thread_index + 1, values[i] >> 54] += 1
        running_offset = 0
        for bucket in range(num_buckets):
            bucket_offsets[bucket] = running_offset
            for thread_index in range(num_threads):
                count = thread_offsets[thread_index + 1, bucket]
                thread_offsets[thread_index, bucket] = running_offset
                running_offset += count
        bucket_offsets[num_buckets] = num_elements
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = thread_index * num_elements / num_threads
            end = (thread_index + 1) * num_elements / num_threads
            for i in range(start, end):
                value = values[i]
                bucket = value >> 54
                buckets[thread_offsets[thread_index, bucket]] = value
                thread_offsets[thread_index, bucket] += 1
        for bucket in prange(num_buckets, num_threads=num_threads):
            if has_duplicate:
                continue
            bucket_start = bucket_offsets[bucket]
            bucket_end = bucket_offsets[bucket + 1]
            if bucket_end - bucket_start > 1:
                sort(&buckets[0] + bucket_start, &buckets[0] + bucket_end)
                for i in range(bucket_start + 1, bucket_end):
                    if buckets[i] == buckets[i - 1]:
                        atomic_or(has_duplicate, True)
                        break
    return has_duplicate


def init_blas(const unsigned long long sgemm_address,
              const bint sgemm_is_ilp64,
              const unsigned long long dgemm_address,
              const bint dgemm_is_ilp64,
              const unsigned long long dpotrf_address,
              const bint dpotrf_is_ilp64,
              const unsigned long long dsyevd_address,
              const bint dsyevd_is_ilp64,
              const unsigned long long dsyrk_address,
              const bint dsyrk_is_ilp64,
              const unsigned long long dtrsm_address,
              const bint dtrsm_is_ilp64):
    global sgemm_ptr, sgemm_ilp64, dgemm_ptr, dgemm_ilp64, dpotrf_ptr, \
        dpotrf_ilp64, dsyevd_ptr, dsyevd_ilp64, dsyrk_ptr, dsyrk_ilp64, \
        dtrsm_ptr, dtrsm_ilp64
    sgemm_ptr = <void*> sgemm_address
    sgemm_ilp64 = sgemm_is_ilp64
    dgemm_ptr = <void*> dgemm_address
    dgemm_ilp64 = dgemm_is_ilp64
    dpotrf_ptr = <void*> dpotrf_address
    dpotrf_ilp64 = dpotrf_is_ilp64
    dsyevd_ptr = <void*> dsyevd_address
    dsyevd_ilp64 = dsyevd_is_ilp64
    dsyrk_ptr = <void*> dsyrk_address
    dsyrk_ilp64 = dsyrk_is_ilp64
    dtrsm_ptr = <void*> dtrsm_address
    dtrsm_ilp64 = dtrsm_is_ilp64


cdef class NumaBuffer:
    """
    Zeroed memory from `numa_allocate()`, exposed via the buffer protocol so
    `numa_zeros()` in utils.py can wrap it in a NumPy array without copying.
    The memory is freed when the last array referencing it is deleted.
    """
    cdef void* pointer
    cdef size_t num_bytes

    def __cinit__(self, const size_t num_bytes, const unsigned num_threads):
        self.pointer = numa_allocate(num_bytes, num_threads)
        self.num_bytes = num_bytes

    def __dealloc__(self):
        if self.pointer != NULL:
            numa_free(self.pointer, self.num_bytes)

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        PyBuffer_FillInfo(buffer, self, self.pointer, self.num_bytes, 0, flags)


def numa_zeros(shape: int | np.integer | tuple[int | np.integer, ...],
               dtype: np.typing.DTypeLike = np.float64,
               *,
               num_threads: int | np.integer) -> np.ndarray:
    """
    Drop-in replacement for `np.zeros()` that allocates memory in a NUMA-aware
    way, via `numa_allocate()` in cyutils.pxd.

    On Linux, arrays of at least 1 MB get fresh, unmapped virtual memory via
    `mmap()`, bypassing glibc's malloc arena to guarantee NUMA first-touch
    placement. They also get Transparent Huge Pages (THP), unless
    `num_threads > 1`, there are multiple NUMA nodes, and each thread's chunk
    is under 16 MB; see cyutils.pxd for the rationale. Smaller arrays, and all
    arrays on other platforms, are allocated with `calloc()`.

    Args:
        shape: the desired shape of the resulting array
        dtype: the desired data-type for the array
        num_threads: the number of threads that will first touch (write to)
                     the array, each touching a contiguous chunk

    Returns:
        A zero-initialized NumPy array with the desired shape and data type.
    """
    dtype = np.dtype(dtype)
    num_bytes = int(np.prod(shape)) * dtype.itemsize
    return np.ndarray(shape, dtype=dtype,
                      buffer=NumaBuffer(num_bytes, num_threads))


def parallel_backproject_2d_cython(const bit_width[:, ::1] input_arr,
                                   const unsigned char[::1] mask,
                                   bit_width[:, ::1] output_arr,
                                   const bit_width fill_value,
                                   unsigned num_threads,
                                   const unsigned[::1] source_order=None):
    cdef unsigned i, j, input_row, thread_index, start, end, count, \
        running_offset, num_rows = output_arr.shape[0], \
        num_cols = output_arr.shape[1], source_row = 0
    cdef uninitialized_vector[unsigned_] thread_offsets_buffer
    cdef unsigned[::1] thread_offsets

    num_threads = min(num_threads, num_rows)
    if num_threads <= 1:
        if source_order is None:
            for i in range(num_rows):
                if mask[i]:
                    for j in range(num_cols):
                        output_arr[i, j] = input_arr[source_row, j]
                    source_row += 1
                else:
                    for j in range(num_cols):
                        output_arr[i, j] = fill_value
        else:
            for i in range(num_rows):
                if mask[i]:
                    input_row = source_order[source_row]
                    for j in range(num_cols):
                        output_arr[i, j] = input_arr[input_row, j]
                    source_row += 1
                else:
                    for j in range(num_cols):
                        output_arr[i, j] = fill_value
        return

    thread_offsets_buffer.resize(num_threads)
    thread_offsets = <unsigned[:num_threads]> thread_offsets_buffer.data()
    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_rows / num_threads
            end = <unsigned long long> (thread_index + 1) * num_rows / \
                num_threads
            count = 0
            for i in range(start, end):
                count = count + (mask[i] != 0)
            thread_offsets[thread_index] = count

        running_offset = 0
        for thread_index in range(num_threads):
            count = thread_offsets[thread_index]
            thread_offsets[thread_index] = running_offset
            running_offset += count

        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_rows / num_threads
            end = <unsigned long long> (thread_index + 1) * num_rows / \
                num_threads
            source_row = thread_offsets[thread_index]
            if source_order is None:
                for i in range(start, end):
                    if mask[i]:
                        for j in range(num_cols):
                            output_arr[i, j] = input_arr[source_row, j]
                        source_row = source_row + 1
                    else:
                        for j in range(num_cols):
                            output_arr[i, j] = fill_value
            else:
                for i in range(start, end):
                    if mask[i]:
                        input_row = source_order[source_row]
                        for j in range(num_cols):
                            output_arr[i, j] = input_arr[input_row, j]
                        source_row = source_row + 1
                    else:
                        for j in range(num_cols):
                            output_arr[i, j] = fill_value


def parallel_cumsum(indptr_type[::1] values,
                    unsigned num_threads):
    # In-place exclusive prefix sum of counts stored in `values[1..num_rows]`,
    # setting `values[0] = 0`
    cdef unsigned i, thread_index, start, end, num_rows = values.shape[0] - 1
    cdef indptr_type running_sum, offset
    cdef uninitialized_vector[indptr_type] thread_totals_buffer
    cdef indptr_type[::1] thread_totals

    values[0] = 0
    if num_rows == 0:
        return
    num_threads = min(num_threads, num_rows)
    if num_threads <= 1:
        running_sum = 0
        for i in range(num_rows):
            running_sum += values[i + 1]
            values[i + 1] = running_sum
        return

    thread_totals_buffer.resize(num_threads)
    thread_totals = <indptr_type[:num_threads]> thread_totals_buffer.data()
    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_rows / num_threads
            end = <unsigned long long> (thread_index + 1) * num_rows / \
                num_threads
            running_sum = 0
            for i in range(start, end):
                running_sum = running_sum + values[i + 1]
                values[i + 1] = running_sum
            thread_totals[thread_index] = running_sum

        offset = 0
        for thread_index in range(num_threads):
            running_sum = thread_totals[thread_index]
            thread_totals[thread_index] = offset
            offset += running_sum

        with parallel(num_threads=num_threads):
            thread_index = threadid()
            offset = thread_totals[thread_index]
            if offset != 0:
                start = \
                    <unsigned long long> thread_index * num_rows / num_threads
                end = <unsigned long long> (thread_index + 1) * num_rows / \
                    num_threads
                for i in range(start, end):
                    values[i + 1] = values[i + 1] + offset


def parallel_subset_1d_cython(const bit_width[::1] input_arr,
                              const unsigned_index[::1] indices,
                              bit_width[::1] output_arr,
                              unsigned num_threads):
    cdef unsigned i, input_row, num_rows = indices.shape[0]

    num_threads = min(num_threads, num_rows)
    if num_threads <= 1:
        for i in range(num_rows):
            output_arr[i] = input_arr[indices[i]]
    else:
        for i in prange(num_rows, num_threads=num_threads, nogil=True):
            input_row = indices[i]
            output_arr[i] = input_arr[input_row]


def parallel_subset_2d_cython(const bit_width[:, ::1] input_arr,
                              bit_width[:, ::1] output_arr,
                              unsigned num_threads,
                              const unsigned[::1] row_indices=None,
                              const unsigned[::1] col_indices=None):
    cdef unsigned i, input_row, j, num_rows = output_arr.shape[0], \
        num_cols = output_arr.shape[1]

    num_threads = min(num_threads, num_rows)
    if num_threads <= 1:
        if col_indices is None:
            for i in range(num_rows):
                input_row = row_indices[i]
                for j in range(num_cols):
                    output_arr[i, j] = input_arr[input_row, j]
        elif row_indices is None:
            for i in range(num_rows):
                for j in range(num_cols):
                    output_arr[i, j] = input_arr[i, col_indices[j]]
        else:
            for i in range(num_rows):
                input_row = row_indices[i]
                for j in range(num_cols):
                    output_arr[i, j] = input_arr[input_row, col_indices[j]]
    elif col_indices is None:
        for i in prange(num_rows, num_threads=num_threads, nogil=True):
            input_row = row_indices[i]
            for j in range(num_cols):
                output_arr[i, j] = input_arr[input_row, j]
    elif row_indices is None:
        for i in prange(num_rows, num_threads=num_threads, nogil=True):
            for j in range(num_cols):
                output_arr[i, j] = input_arr[i, col_indices[j]]
    else:
        for i in prange(num_rows, num_threads=num_threads, nogil=True):
            input_row = row_indices[i]
            for j in range(num_cols):
                output_arr[i, j] = input_arr[input_row, col_indices[j]]


cdef inline void scatter_subset_row(const indices_type* src_indices,
                                    const long long start,
                                    const long long end,
                                    const int* column_map,
                                    const char* src_data,
                                    const char src_kind,
                                    const unsigned src_itemsize,
                                    const bint same_data,
                                    char* dest_data,
                                    const char dest_kind,
                                    const unsigned dest_itemsize,
                                    indices_type2[::1] dest_indices,
                                    long long dest) noexcept nogil:
    cdef long long jj
    cdef int new_column

    if same_data and dest_itemsize == 4:
        for jj in range(start, end):
            new_column = column_map[src_indices[jj]]
            if new_column >= 0:
                dest_indices[dest] = new_column
                (<unsigned*> dest_data)[dest] = \
                    (<const unsigned*> src_data)[jj]
                dest = dest + 1
    elif same_data and dest_itemsize == 8:
        for jj in range(start, end):
            new_column = column_map[src_indices[jj]]
            if new_column >= 0:
                dest_indices[dest] = new_column
                (<unsigned long long*> dest_data)[dest] = \
                    (<const unsigned long long*> src_data)[jj]
                dest = dest + 1
    elif same_data and dest_itemsize == 2:
        for jj in range(start, end):
            new_column = column_map[src_indices[jj]]
            if new_column >= 0:
                dest_indices[dest] = new_column
                (<unsigned short*> dest_data)[dest] = \
                    (<const unsigned short*> src_data)[jj]
                dest = dest + 1
    elif same_data:
        for jj in range(start, end):
            new_column = column_map[src_indices[jj]]
            if new_column >= 0:
                dest_indices[dest] = new_column
                memcpy(dest_data + dest * dest_itemsize,
                       src_data + jj * dest_itemsize, dest_itemsize)
                dest = dest + 1
    else:
        for jj in range(start, end):
            new_column = column_map[src_indices[jj]]
            if new_column >= 0:
                dest_indices[dest] = new_column
                copy_cast_to(dest_data + dest * dest_itemsize, dest_kind,
                             dest_itemsize, src_data + jj * src_itemsize,
                             src_kind, src_itemsize, 1, 0)
                dest = dest + 1


cdef void sgemm(const char transa,
                const char transb,
                const int m,
                const int n,
                const int k,
                const float alpha,
                const float* a,
                const int lda,
                const float* b,
                const int ldb,
                const float beta,
                float* c,
                const int ldc) noexcept nogil:
    cdef long long m64, n64, k64, lda64, ldb64, ldc64

    if sgemm_ilp64:
        m64 = m
        n64 = n
        k64 = k
        lda64 = lda
        ldb64 = ldb
        ldc64 = ldc
        (<sgemm_ilp64_t> sgemm_ptr)(
            &transa, &transb, &m64, &n64, &k64, &alpha, a, &lda64, b, &ldb64,
            &beta, c, &ldc64, 1, 1)
        return
    (<sgemm_lp64_t> sgemm_ptr)(
        &transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c,
        &ldc, 1, 1)


def split_by_group(const unsigned[::1] group_ids,
                   const unsigned num_groups,
                   list outputs,
                   unsigned num_threads,
                   const unsigned char[:, ::1] input_arr=None,
                   unsigned[::1] local_indices=None):
    # Partition `0..len(group_ids) - 1` into `num_groups` preallocated output
    # arrays in two parallel passes. If `input_arr` is provided (a 2D
    # C-contiguous array viewed as bytes of shape `(num_rows, row_bytes)`),
    # copy its rows into `outputs`; otherwise write the sorted row indices into
    # `uint32` `outputs` and optionally record each row's within-group index in
    # `local_indices`.
    cdef unsigned group, thread_index, start, end, i, dest_row, \
        num_rows = group_ids.shape[0], stride = max(num_groups, 16u)
    cdef unsigned long long row_bytes = 0
    cdef uninitialized_vector[unsigned char*] byte_output_pointers
    cdef uninitialized_vector[unsigned*] index_output_pointers
    cdef numa_vector[unsigned] thread_offsets_buffer
    cdef unsigned[:, ::1] thread_offsets

    if input_arr is not None:
        row_bytes = input_arr.shape[1]
        byte_output_pointers.resize(num_groups)
        for group in range(num_groups):
            byte_output_pointers[group] = \
                <unsigned char*> np.PyArray_DATA(outputs[group])
    else:
        index_output_pointers.resize(num_groups)
        for group in range(num_groups):
            index_output_pointers[group] = \
                <unsigned*> np.PyArray_DATA(outputs[group])

    num_threads = min(num_threads, num_rows)
    thread_offsets_buffer = numa_vector[unsigned_](num_threads)
    thread_offsets_buffer.resize(
        <unsigned long long> (num_threads + 1) * stride)
    thread_offsets = \
        <unsigned[:num_threads + 1, :stride]> thread_offsets_buffer.data()
    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_rows / num_threads
            end = <unsigned long long> (thread_index + 1) * num_rows / \
                num_threads
            for i in range(start, end):
                group = group_ids[i]
                if group < num_groups:
                    thread_offsets[thread_index + 1, group] += 1

        for group in prange(num_groups,
                            num_threads=min(num_threads, num_groups)):
            for thread_index in range(num_threads):
                thread_offsets[thread_index + 1, group] += \
                    thread_offsets[thread_index, group]

        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_rows / num_threads
            end = <unsigned long long> (thread_index + 1) * num_rows / \
                num_threads
            if input_arr is not None:
                for i in range(start, end):
                    group = group_ids[i]
                    if group < num_groups:
                        dest_row = thread_offsets[thread_index, group]
                        thread_offsets[thread_index, group] = dest_row + 1
                        memcpy(
                            byte_output_pointers[group] + dest_row * row_bytes,
                            &input_arr[i, 0], row_bytes)
            elif local_indices is None:
                for i in range(start, end):
                    group = group_ids[i]
                    if group < num_groups:
                        dest_row = thread_offsets[thread_index, group]
                        thread_offsets[thread_index, group] = dest_row + 1
                        index_output_pointers[group][dest_row] = i
            else:
                for i in range(start, end):
                    group = group_ids[i]
                    if group < num_groups:
                        dest_row = thread_offsets[thread_index, group]
                        thread_offsets[thread_index, group] = dest_row + 1
                        index_output_pointers[group][dest_row] = i
                        local_indices[i] = dest_row


def stdtrit(const double[::1] df,
            const double p,
            double[::1] output):
    # Inverse CDF of Student's t distribution at probability `p` (caller
    # guarantees `0 < p < 1`, `p != 0.5`).
    cdef unsigned long long i, bits = 0, n = df.shape[0]
    cdef int iteration
    cdef double r, z, err, u, z2, g1, g2, g3, g4, d, inv_d, t, a, log_beta, \
        x, lo, hi, log_bt, betainc, f, fp, step, ratio, denom, x_new, \
        sign = -1 if p < 0.5 else 1, q = p if p < 0.5 else 1 - p, y = 2 * q, \
        sqrt_2_pi = 2.5066282746310005, inv_sqrt_2 = 0.70710678118654752, \
        lgamma_half = 0.5723649429247001

    # Standard normal upper quantile `z = -ndtri(q)` via Acklam's rational
    # approximation (~1e-9) plus one Halley refinement step (~1e-16)
    if q < 0.02425:
        r = sqrt(-2 * log(q))
        z = -(((((-7.784894002430293e-03 * r - 3.223964580411365e-01) * r -
                 2.400758277161838) * r - 2.549732539343734) * r +
               4.374664141464968) * r + 2.938163982698783) / \
            ((((7.784695709041462e-03 * r + 3.224671290700398e-01) * r +
               2.445134137142996) * r + 3.754408661907416) * r + 1)
    else:
        r = (q - 0.5) * (q - 0.5)
        z = -(((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r -
                 2.759285104469687e+02) * r + 1.383577518672690e+02) * r -
               3.066479806614716e+01) * r + 2.506628277459239) * (q - 0.5) / \
            (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r -
                 1.556989798598866e+02) * r + 6.680131188771972e+01) * r -
               1.328068155288572e+01) * r + 1)
    err = 0.5 * erfc(z * inv_sqrt_2) - q
    u = err * sqrt_2_pi * exp(0.5 * z * z)
    z += u / (1 - 0.5 * z * u)

    # Cornish-Fisher expansion coefficients (depend only on `z`)
    z2 = z * z
    g1 = (z2 + 1) * z / 4
    g2 = ((5 * z2 + 16) * z2 + 3) * z / 96
    g3 = (((3 * z2 + 19) * z2 + 17) * z2 - 15) * z / 384
    g4 = ((((79 * z2 + 776) * z2 + 1482) * z2 - 1920) * z2 - 945) * z / 92160

    for i in range(n):
        d = df[i]
        if i > 0 and d == df[i - 1]:
            output[i] = output[i - 1]
            continue
        # Bitwise Inf/NaN check (safe under -Ofast / -ffinite-math-only);
        # limma's `eBayes()` can set `df.total` to Inf (or NaN for degenerate
        # genes)
        memcpy(&bits, &d, sizeof(double))
        if (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL:
            output[i] = d if (bits & 0x000fffffffffffffULL) != 0 else sign * z
            continue
        if d == 1:
            output[i] = sign * cos(M_PI * q) / sin(M_PI * q)
            continue
        if d == 2:
            output[i] = sign * (1 - 2 * q) / sqrt(2 * q * (1 - q))
            continue

        inv_d = 1 / d
        t = z + inv_d * (g1 + inv_d * (g2 + inv_d * (g3 + inv_d * g4)))
        if d >= 1e5 and z < 10:
            output[i] = sign * t
            continue

        # Solve I_x(d / 2, 1 / 2) = 2 * q for x = d / (d + t^2) in (0, 1)
        # using bracketed Halley iteration
        a = 0.5 * d
        log_beta = lgamma(a) + lgamma_half - lgamma(a + 0.5)
        if d > 2 and t > 0:
            x = d / (d + t * t)
        else:
            x = (log(y * a) + log_beta) / a
            if x < -690:
                output[i] = sign * sqrt(d) * exp(-0.5 * x)
                continue
            x = exp(x)
        x = min(max(x, 1e-300), 1 - 1e-15)

        lo = 0
        hi = 1
        for iteration in range(64):
            log_bt = a * log(x) + 0.5 * log1p(-x) - log_beta
            if x < (a + 1) / (a + 2.5):
                betainc = exp(log_bt) * betacf(a, 0.5, x) / a
            else:
                betainc = 1 - 2 * exp(log_bt) * betacf(0.5, a, 1 - x)
            f = betainc - y
            if f < 0:
                lo = x
            else:
                hi = x
            if abs(f) <= 1e-15 * y or hi - lo <= 1e-15 * x:
                break
            fp = exp((a - 1) * log(x) - 0.5 * log1p(-x) - log_beta)
            step = f / fp
            ratio = (a - 1) / x + 0.5 / (1 - x)
            denom = 1 - 0.5 * step * ratio
            if denom > 0:
                step /= denom
            x_new = x - step
            if abs(step) <= 1e-10 * x:
                # Halley's method converges cubically, so `x_new` is accurate
                # to machine precision. Check this before the bracket, since
                # rounding error can put `x_new` slightly outside it.
                x = x_new
                break
            if not (lo < x_new < hi):
                x_new = 0.5 * (lo + hi)
            x = x_new

        output[i] = sign * sqrt(d * (1 - x) / x)


def subsample_grouped(const unsigned_code[::1] group_ids,
                      const unsigned num_groups,
                      const long long n,
                      const double fraction,
                      unsigned long long seed,
                      const bint return_indices,
                      unsigned num_threads,
                      const unsigned char[::1] mask=None,
                      const unsigned seed_offset=0,
                      str entity_name='values',
                      str suffix=''):
    # Grouped uniform subsampling without replacement. Counts group sizes in
    # one pass (retaining per-thread histograms), splits each group into
    # fixed-size blocks with hypergeometric targets, samples blocks in parallel
    # into `group_selected` (Knuth Algorithm S), and maps back to row order.
    cdef unsigned i, group, thread_index, start, end, group_total, \
        group_target, j, group_size, block_threads, block, remaining_total, \
        remaining_target, group_offset, block_count, block_target, remaining, \
        needed, position, output_index, local_count, block_size = 65_536, \
        max_buffer_entries = 8_388_608, num_elements = group_ids.shape[0], \
        stride = max(num_groups, 16u), \
        histogram_threads = min(num_threads, min(
            num_elements, max(1u, max_buffer_entries / stride))), \
        non_null_count = 0, total_target = 0, num_blocks = 0
    cdef long long diff
    cdef unsigned long long rng_state, state
    cdef double scale
    cdef uninitialized_vector[unsigned] group_sizes_buffer, \
        group_offsets_buffer, group_targets_buffer, block_starts_buffer, \
        block_counts_buffer, block_targets_buffer, \
        thread_selected_counts_buffer
    cdef uninitialized_vector[unsigned long long] order_buffer
    cdef uninitialized_vector[unsigned char] group_selected_buffer
    cdef numa_vector[unsigned] thread_offsets_buffer
    cdef numa_vector[unsigned char] selected_buffer
    cdef unsigned[::1] group_sizes, group_offsets, group_targets, \
        block_starts, block_counts, block_targets, thread_selected_counts, \
        indices_output = None
    cdef unsigned long long[::1] order
    cdef unsigned char[::1] group_selected, flag_output = None
    cdef unsigned[:, ::1] thread_offsets
    cdef np.ndarray output
    cdef str error_message

    if num_groups > 0 and num_elements > 0:
        group_sizes_buffer.resize(num_groups)
        group_sizes = <unsigned[:num_groups]> group_sizes_buffer.data()
        if histogram_threads <= 1:
            group_sizes[:] = 0
            with nogil:
                if mask is None:
                    for i in range(num_elements):
                        group = group_ids[i]
                        if group < num_groups:
                            group_sizes[group] += 1
                else:
                    for i in range(num_elements):
                        if not mask[i]:
                            continue
                        group = group_ids[i]
                        if group < num_groups:
                            group_sizes[group] += 1
        else:
            thread_offsets_buffer = numa_vector[unsigned_](histogram_threads)
            thread_offsets_buffer.resize(
                <unsigned long long> (histogram_threads + 1) * stride)
            thread_offsets = \
                <unsigned[:histogram_threads + 1, :stride]> \
                thread_offsets_buffer.data()
            with nogil:
                with parallel(num_threads=histogram_threads):
                    thread_index = threadid()
                    start = \
                        <unsigned long long> thread_index * num_elements / \
                        histogram_threads
                    end = \
                        <unsigned long long> (thread_index + 1) * \
                        num_elements / histogram_threads
                    if mask is None:
                        for i in range(start, end):
                            group = group_ids[i]
                            if group < num_groups:
                                thread_offsets[thread_index + 1, group] += 1
                    else:
                        for i in range(start, end):
                            if not mask[i]:
                                continue
                            group = group_ids[i]
                            if group < num_groups:
                                thread_offsets[thread_index + 1, group] += 1
                for group in prange(num_groups,
                                    num_threads=min(histogram_threads,
                                                    num_groups)):
                    group_total = 0
                    for thread_index in range(histogram_threads):
                        group_total = \
                            group_total + \
                            thread_offsets[thread_index + 1, group]
                    group_sizes[group] = group_total

        group_offsets_buffer.resize(num_groups + 1)
        group_offsets = <unsigned[:num_groups + 1]> group_offsets_buffer.data()
        group_offsets[0] = 0
        for group in range(num_groups):
            group_offsets[group + 1] = \
                group_offsets[group] + group_sizes[group]
        non_null_count = group_offsets[num_groups]

    if non_null_count == 0:
        error_message = (
            f'by_column contains only null values{suffix}' if suffix else
            'by_column is all-null')
        raise ValueError(error_message)

    if n > <long long> non_null_count:
        error_message = (
            f'n ({n:,}) must be at most the number of non-null '
            f'{entity_name} in by_column{suffix} ({non_null_count:,})')
        raise ValueError(error_message)

    group_targets_buffer.resize(num_groups)
    group_targets = <unsigned[:num_groups]> group_targets_buffer.data()
    scale = <double> n / non_null_count if n >= 0 else fraction
    for group in range(num_groups):
        group_target = min(
            group_sizes[group],
            <unsigned> nearbyint(scale * group_sizes[group]))
        group_targets[group] = group_target
        total_target += group_target

    if n >= 0:
        diff = n - <long long> total_target
        if diff != 0:
            order_buffer.resize(num_groups)
            order = <unsigned long long[:num_groups]> order_buffer.data()
            for group in range(num_groups):
                order[group] = \
                    (<unsigned long long> group_sizes[group] << 32) | group
            sort(order_buffer.begin(), order_buffer.end())
            while diff != 0:
                for j in range(num_groups):
                    group = order[
                        j if diff > 0 else num_groups - 1 - j] & 0xffffffffu
                    if (diff > 0 and
                            group_targets[group] < group_sizes[group]) or \
                            (diff < 0 and group_targets[group] > 0):
                        group_targets[group] = \
                            group_targets[group] + 1 if diff > 0 else \
                            group_targets[group] - 1
                        diff += -1 if diff > 0 else 1
                        if diff == 0:
                            break
        total_target = n

    if total_target == 0:
        return np.empty(0, dtype=np.uint32) if return_indices else \
            numa_zeros(num_elements, dtype=np.bool_, num_threads=num_threads)

    for group in range(num_groups):
        group_size = group_sizes[group]
        if group_size > 0:
            num_blocks += (group_size + block_size - 1) / block_size

    block_starts_buffer.resize(num_blocks)
    block_starts = <unsigned[:num_blocks]> block_starts_buffer.data()
    block_counts_buffer.resize(num_blocks)
    block_counts = <unsigned[:num_blocks]> block_counts_buffer.data()
    block_targets_buffer.resize(num_blocks)
    block_targets = <unsigned[:num_blocks]> block_targets_buffer.data()
    block_threads = min(num_threads, num_blocks)

    group_selected_buffer.resize(non_null_count)
    group_selected = \
        <unsigned char[:non_null_count]> group_selected_buffer.data()
    if return_indices:
        output = numa_zeros(total_target, dtype=np.uint32,
                            num_threads=num_threads)
        indices_output = output
    else:
        output = numa_zeros(num_elements, dtype=np.bool_,
                            num_threads=num_threads)
        flag_output = output.view(np.uint8)

    if histogram_threads > 1 and return_indices:
        selected_buffer = numa_vector[unsigned_char_](histogram_threads)
        selected_buffer.resize(num_elements)
        flag_output = <unsigned char[:num_elements]> selected_buffer.data()
        thread_selected_counts_buffer.resize(histogram_threads + 1)
        thread_selected_counts = \
            <unsigned[:histogram_threads + 1]> \
            thread_selected_counts_buffer.data()

    with nogil:
        seed = mix(seed ^ mix(seed_offset + 1))
        rng_state = seed
        block = 0
        for group in range(num_groups):
            remaining_total = group_sizes[group]
            remaining_target = group_targets[group]
            group_offset = group_offsets[group]
            while remaining_total > 0:
                block_count = min(block_size, remaining_total)
                block_target = remaining_target \
                    if block_count == remaining_total else \
                    hypergeometric(block_count, remaining_total - block_count,
                                   remaining_target, &rng_state)
                block_starts[block] = group_offset
                block_counts[block] = block_count
                block_targets[block] = block_target
                block += 1
                group_offset += block_count
                remaining_total -= block_count
                remaining_target -= block_target

        for block in prange(num_blocks, num_threads=block_threads):
            start = block_starts[block]
            remaining = block_counts[block]
            needed = block_targets[block]
            state = mix(seed ^ mix(block + 1)) if 0 < needed < remaining else 0
            for position in range(start, start + remaining):
                if needed == 0:
                    memset(&group_selected[position], 0, remaining)
                    break
                if needed == remaining:
                    memset(&group_selected[position], 1, remaining)
                    break
                if randint(remaining, &state) < needed:
                    group_selected[position] = 1
                    needed = needed - 1
                else:
                    group_selected[position] = 0
                remaining = remaining - 1

        if histogram_threads <= 1:
            output_index = 0
            if return_indices and mask is None:
                for i in range(num_elements):
                    group = group_ids[i]
                    if group < num_groups:
                        position = group_offsets[group]
                        group_offsets[group] = position + 1
                        if group_selected[position]:
                            indices_output[output_index] = i
                            output_index = output_index + 1
            elif return_indices:
                for i in range(num_elements):
                    if not mask[i]:
                        continue
                    group = group_ids[i]
                    if group < num_groups:
                        position = group_offsets[group]
                        group_offsets[group] = position + 1
                        if group_selected[position]:
                            indices_output[output_index] = i
                            output_index = output_index + 1
            elif mask is None:
                for i in range(num_elements):
                    group = group_ids[i]
                    if group < num_groups:
                        position = group_offsets[group]
                        group_offsets[group] = position + 1
                        if group_selected[position]:
                            flag_output[i] = 1
            else:
                for i in range(num_elements):
                    if not mask[i]:
                        continue
                    group = group_ids[i]
                    if group < num_groups:
                        position = group_offsets[group]
                        group_offsets[group] = position + 1
                        if group_selected[position]:
                            flag_output[i] = 1
        else:
            for group in prange(num_groups,
                                num_threads=min(histogram_threads,
                                                num_groups)):
                thread_offsets[0, group] = group_offsets[group]
                for thread_index in range(histogram_threads):
                    thread_offsets[thread_index + 1, group] += \
                        thread_offsets[thread_index, group]

            with parallel(num_threads=histogram_threads):
                thread_index = threadid()
                start = \
                    <unsigned long long> thread_index * num_elements / \
                    histogram_threads
                end = \
                    <unsigned long long> (thread_index + 1) * num_elements / \
                    histogram_threads
                local_count = 0
                if mask is None:
                    for i in range(start, end):
                        group = group_ids[i]
                        if group < num_groups:
                            position = thread_offsets[thread_index, group]
                            thread_offsets[thread_index, group] = position + 1
                            if group_selected[position]:
                                flag_output[i] = 1
                                local_count = local_count + 1
                else:
                    for i in range(start, end):
                        if not mask[i]:
                            continue
                        group = group_ids[i]
                        if group < num_groups:
                            position = thread_offsets[thread_index, group]
                            thread_offsets[thread_index, group] = position + 1
                            if group_selected[position]:
                                flag_output[i] = 1
                                local_count = local_count + 1
                if return_indices:
                    thread_selected_counts[thread_index + 1] = local_count

            if return_indices:
                thread_selected_counts[0] = 0
                for thread_index in range(histogram_threads):
                    thread_selected_counts[thread_index + 1] += \
                        thread_selected_counts[thread_index]
                with parallel(num_threads=histogram_threads):
                    thread_index = threadid()
                    start = \
                        <unsigned long long> thread_index * num_elements / \
                        histogram_threads
                    end = \
                        <unsigned long long> (thread_index + 1) * \
                        num_elements / histogram_threads
                    output_index = thread_selected_counts[thread_index]
                    for i in range(start, end):
                        if flag_output[i]:
                            indices_output[output_index] = i
                            output_index = output_index + 1

    return output


def subsample_ungrouped(const unsigned num_elements,
                        const long long n,
                        const double fraction,
                        unsigned long long seed,
                        const bint return_indices,
                        unsigned num_threads,
                        const unsigned char[::1] mask=None,
                        const unsigned seed_offset=0,
                        str entity_name='values',
                        str suffix=''):
    # Ungrouped uniform subsampling without replacement across fixed-size
    # blocks (Knuth Algorithm S), returning sorted `uint32` indices or a `bool`
    # mask
    cdef unsigned num_blocks, block_threads, block, start, end, i, \
        block_count, target, remaining_total, remaining_target, remaining, \
        needed, output_index, block_size = 65_536, population_size = 0
    cdef unsigned long long rng_state, state
    cdef uninitialized_vector[unsigned] block_counts_buffer, \
        block_targets_buffer, block_offsets_buffer
    cdef unsigned[::1] block_counts, block_targets, block_offsets, \
        indices_output = None
    cdef unsigned char[::1] mask_output = None
    cdef np.ndarray output
    cdef str error_message

    if num_elements > 0:
        num_blocks = (num_elements + block_size - 1) / block_size
        block_threads = min(num_threads, num_blocks)
        block_counts_buffer.resize(num_blocks)
        block_counts = <unsigned[:num_blocks]> block_counts_buffer.data()
        if mask is None:
            population_size = num_elements
            for block in range(num_blocks):
                block_counts[block] = \
                    min(block_size, num_elements - block * block_size)
        else:
            for block in prange(num_blocks, nogil=True,
                                num_threads=block_threads):
                start = block * block_size
                end = min(start + block_size, num_elements)
                block_count = 0
                for i in range(start, end):
                    block_count = block_count + (mask[i] != 0)
                block_counts[block] = block_count
            for block in range(num_blocks):
                population_size += block_counts[block]

    if n < 0:
        target = <unsigned> nearbyint(fraction * population_size)
    else:
        if n > <long long> population_size:
            error_message = (
                f'n ({n:,}) must be at most the number of '
                f'{entity_name}{suffix} ({population_size:,})')
            raise ValueError(error_message)
        target = n
    if target == 0:
        return np.empty(0, dtype=np.uint32) if return_indices else \
            numa_zeros(num_elements, dtype=np.bool_, num_threads=num_threads)

    block_targets_buffer.resize(num_blocks)
    block_targets = <unsigned[:num_blocks]> block_targets_buffer.data()
    if return_indices:
        output = numa_zeros(target, dtype=np.uint32, num_threads=num_threads)
        indices_output = output
        block_offsets_buffer.resize(num_blocks + 1)
        block_offsets = <unsigned[:num_blocks + 1]> block_offsets_buffer.data()
    else:
        output = numa_zeros(num_elements, dtype=np.bool_,
                            num_threads=num_threads)
        mask_output = output.view(np.uint8)

    with nogil:
        seed = mix(seed ^ mix(seed_offset + 1))
        rng_state = seed
        remaining_total = population_size
        remaining_target = target
        for block in range(num_blocks - 1):
            block_targets[block] = hypergeometric(
                block_counts[block], remaining_total - block_counts[block],
                remaining_target, &rng_state)
            remaining_total -= block_counts[block]
            remaining_target -= block_targets[block]
        block_targets[num_blocks - 1] = remaining_target

        if return_indices:
            block_offsets[0] = 0
            for block in range(num_blocks):
                block_offsets[block + 1] = \
                    block_offsets[block] + block_targets[block]

        for block in prange(num_blocks, num_threads=block_threads):
            start = block * block_size
            end = min(start + block_size, num_elements)
            remaining = block_counts[block]
            needed = block_targets[block]
            if needed == 0:
                continue
            output_index = block_offsets[block] if return_indices else 0
            if mask is None and needed == remaining:
                if return_indices:
                    for i in range(start, end):
                        indices_output[output_index] = i
                        output_index = output_index + 1
                else:
                    memset(&mask_output[start], 1, remaining)
                continue
            state = mix(seed ^ mix(block + 1)) if needed < remaining else 0
            if return_indices and mask is None:
                for i in range(start, end):
                    if needed == remaining or \
                            randint(remaining, &state) < needed:
                        indices_output[output_index] = i
                        output_index = output_index + 1
                        needed = needed - 1
                        if needed == 0:
                            break
                    remaining = remaining - 1
            elif return_indices:
                for i in range(start, end):
                    if not mask[i]:
                        continue
                    if needed == remaining or \
                            randint(remaining, &state) < needed:
                        indices_output[output_index] = i
                        output_index = output_index + 1
                        needed = needed - 1
                        if needed == 0:
                            break
                    remaining = remaining - 1
            elif mask is None:
                for i in range(start, end):
                    if needed == remaining or \
                            randint(remaining, &state) < needed:
                        mask_output[i] = 1
                        needed = needed - 1
                        if needed == 0:
                            break
                    remaining = remaining - 1
            else:
                for i in range(start, end):
                    if not mask[i]:
                        continue
                    if needed == remaining or \
                            randint(remaining, &state) < needed:
                        mask_output[i] = 1
                        needed = needed - 1
                        if needed == 0:
                            break
                    remaining = remaining - 1

    return output


def weighted_bin_count_float(const indices_type[::1] arr,
                             const floating[::1] weights,
                             floating[::1] counts,
                             unsigned num_threads):
    cdef unsigned long long start, end, i, num_bins, chunk_size, \
        num_elements = arr.shape[0]
    cdef unsigned thread_index
    cdef numa_vector[floating] thread_counts
    cdef floating* counts_pointer

    num_threads = min(num_threads, num_elements)
    if num_threads <= 1:
        counts[:] = 0
        for i in range(num_elements):
            counts[arr[i]] += weights[i]
    else:
        # Store sums for each thread in a temporary buffer, then aggregate at
        # the end. As an optimization, put the sums for the last thread
        # directly into the final `counts` array.
        num_bins = counts.shape[0]
        # Allocate outside the parallel region, since allocating inside would
        # make each thread acquire the GIL
        thread_counts = numa_vector[floating](num_threads)
        thread_counts.resize((num_threads - 1) * num_bins)
        chunk_size = (num_elements + num_threads - 1) / num_threads
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start = thread_index * chunk_size
            if thread_index == num_threads - 1:
                end = num_elements
                counts[:] = 0
                for i in range(start, end):
                    counts[arr[i]] += weights[i]
            else:
                counts_pointer = thread_counts.data() + thread_index * num_bins
                end = min(start + chunk_size, num_elements)
                for i in range(start, end):
                    counts_pointer[arr[i]] += weights[i]

        # Aggregate counts from all threads except the last
        for thread_index in range(num_threads - 1):
            counts_pointer = thread_counts.data() + thread_index * num_bins
            for i in range(num_bins):
                counts[i] += counts_pointer[i]


def weighted_bin_count_uint(const indices_type[::1] arr,
                            const bit_width[::1] weights,
                            unsigned long long[::1] counts,
                            unsigned num_threads):
    # Identical to `weighted_bin_count_float()` except for the types
    cdef unsigned long long start, end, i, num_bins, chunk_size, \
        num_elements = arr.shape[0]
    cdef unsigned thread_index
    cdef numa_vector[unsigned long long] thread_counts
    cdef unsigned long long* counts_pointer

    num_threads = min(num_threads, num_elements)
    if num_threads <= 1:
        counts[:] = 0
        for i in range(num_elements):
            counts[arr[i]] += weights[i]
    else:
        # Store sums for each thread in a temporary buffer, then aggregate at
        # the end. As an optimization, put the sums for the last thread
        # directly into the final `counts` array.
        num_bins = counts.shape[0]
        # Allocate outside the parallel region, since allocating inside would
        # make each thread acquire the GIL
        thread_counts = numa_vector[unsigned_long_long_](num_threads)
        thread_counts.resize((num_threads - 1) * num_bins)
        chunk_size = (num_elements + num_threads - 1) / num_threads
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start = thread_index * chunk_size
            if thread_index == num_threads - 1:
                end = num_elements
                counts[:] = 0
                for i in range(start, end):
                    counts[arr[i]] += weights[i]
            else:
                counts_pointer = thread_counts.data() + thread_index * num_bins
                end = min(start + chunk_size, num_elements)
                for i in range(start, end):
                    counts_pointer[arr[i]] += weights[i]

        # Aggregate counts from all threads except the last
        for thread_index in range(num_threads - 1):
            counts_pointer = thread_counts.data() + thread_index * num_bins
            for i in range(num_bins):
                counts[i] += counts_pointer[i]
