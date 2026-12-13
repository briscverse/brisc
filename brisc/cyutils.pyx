# Cython utility functions, many of which underlie utils.py

import numpy as np
import threading
cimport numpy as np
np.import_array()
from cpython.buffer cimport PyBuffer_FillInfo
from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.signal cimport SIGINT, SIG_IGN, raise_, sig_atomic_t
from libc.string cimport memcpy
from libcpp cimport bool
from .cyutils cimport atomic_or, get_thread_offset, sort
from .numa cimport numa_allocate, numa_free, numa_vector, uninitialized_vector
from .types cimport bit_width, castable, count_type, floating, \
    signed_integer, unsigned_, unsigned_integer, unsigned_long_long_, \
    unsigned_numeric


cdef extern from "<omp.h>" nogil:
    int omp_get_dynamic() noexcept
    int omp_get_thread_limit() noexcept


cdef extern from "Python.h" nogil:
    ctypedef void (*PyOS_sighandler_t)(int) noexcept
    PyOS_sighandler_t PyOS_getsig(int)
    PyOS_sighandler_t PyOS_setsig(int, PyOS_sighandler_t)
    unsigned long PyThread_get_thread_ident()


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


def bin_count(const unsigned_integer[::1] arr,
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


def csr_hstack(list arrays,
               const signed_integer[::1] offsets,
               np.ndarray data,
               signed_integer[::1] indices,
               signed_integer[::1] indptr,
               const unsigned num_threads):
    # Closely based on SciPy's `csr_hstack()` function from sparsetools/csr.h,
    # but casts each array's `data` and `indices` to the output's dtypes

    cdef unsigned array_index, i, num_arrays = len(arrays), \
        num_major = indptr.shape[0] - 1, itemsize = data.itemsize
    cdef char data_kind = data.descr.kind
    cdef long long start, end, total_nnz
    cdef char* data_pointer = <char*> np.PyArray_DATA(data)
    cdef np.ndarray array_data, array_indices
    cdef uninitialized_vector[char*] data_pointers, indices_pointers, \
        indptr_pointers
    cdef uninitialized_vector[char] data_kinds
    cdef uninitialized_vector[unsigned] data_itemsizes, index_itemsizes
    data_pointers.resize(num_arrays)
    indices_pointers.resize(num_arrays)
    indptr_pointers.resize(num_arrays)
    data_kinds.resize(num_arrays)
    data_itemsizes.resize(num_arrays)
    index_itemsizes.resize(num_arrays)

    # Get pointers to the start of each sparse array's `data`, `indices` and
    # `indptr`, and their dtypes' kinds and itemsizes
    for array_index in range(num_arrays):
        array_data = arrays[array_index].data
        array_indices = arrays[array_index].indices
        data_pointers[array_index] = <char*> np.PyArray_DATA(array_data)
        indices_pointers[array_index] = <char*> np.PyArray_DATA(array_indices)
        indptr_pointers[array_index] = \
            <char*> np.PyArray_DATA(arrays[array_index].indptr)
        data_kinds[array_index] = array_data.descr.kind
        data_itemsizes[array_index] = array_data.itemsize
        index_itemsizes[array_index] = array_indices.itemsize

    indptr[0] = 0
    for i in prange(num_major, nogil=True, num_threads=num_threads):
        # Row i's position in the output is the total nnz before row i
        # across all arrays
        total_nnz = 0
        for array_index in range(num_arrays):
            if index_itemsizes[array_index] == 8:
                total_nnz = total_nnz + \
                    (<long long*> indptr_pointers[array_index])[i]
            else:
                total_nnz = total_nnz + \
                    (<int*> indptr_pointers[array_index])[i]

        # Append each array's row i, adding the array's offset to its indices
        for array_index in range(num_arrays):
            if index_itemsizes[array_index] == 8:
                start = (<long long*> indptr_pointers[array_index])[i]
                end = (<long long*> indptr_pointers[array_index])[i + 1]
            else:
                start = (<int*> indptr_pointers[array_index])[i]
                end = (<int*> indptr_pointers[array_index])[i + 1]
            copy_cast_to(data_pointer + total_nnz * itemsize, data_kind,
                         itemsize, data_pointers[array_index] +
                         start * data_itemsizes[array_index],
                         data_kinds[array_index], data_itemsizes[array_index],
                         end - start, 0)
            copy_cast(&indices[total_nnz], indices_pointers[array_index] +
                      start * index_itemsizes[array_index], c'i',
                      index_itemsizes[array_index], end - start,
                      offsets[array_index])
            total_nnz = total_nnz + end - start
        indptr[i + 1] = total_nnz


def get_count_at_least_threshold_csr(const unsigned_numeric[::1] data,
                                     const signed_integer[::1] indptr,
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


def get_omp_thread_limit():
    return omp_get_thread_limit()


def getnnz_at_least_threshold_csr(
        const signed_integer[::1] indptr,
        const signed_integer threshold,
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


def getnnz_csr(const signed_integer[::1] indptr,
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


def greater_than_or_equal(
        const count_type[::1] values,
        const count_type threshold,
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


def parallel_subset_1d_cython(const bit_width[::1] input_arr,
                              const unsigned_integer[::1] indices,
                              bit_width[::1] output_arr,
                              const unsigned num_threads):
    cdef unsigned i, j, input_row, num_rows = indices.shape[0]

    for i in prange(num_rows, num_threads=num_threads, nogil=True):
        input_row = indices[i]
        output_arr[i] = input_arr[input_row]


def parallel_subset_2d_cython(const bit_width[:, ::1] input_arr,
                              const unsigned_integer[::1] indices,
                              bit_width[:, ::1] output_arr,
                              const unsigned num_threads):
    cdef unsigned i, j, input_row, num_rows = indices.shape[0], \
        num_cols = input_arr.shape[1]

    for i in prange(num_rows, num_threads=num_threads, nogil=True):
        input_row = indices[i]
        for j in range(num_cols):
            output_arr[i, j] = input_arr[input_row, j]


def weighted_bin_count_float(const signed_integer[::1] arr,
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


def weighted_bin_count_uint(const signed_integer[::1] arr,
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
