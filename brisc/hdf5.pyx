# Functionality for loading and saving HDF5 files (contiguous, chunked, and
# compressed) without h5py

cimport numpy as np
np.import_array()
from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.ref cimport PyObject, Py_INCREF, Py_XDECREF
from cython.parallel cimport parallel, prange, threadid
from libc.stdlib cimport calloc, free
from libc.string cimport memcmp, memcpy, memset
from libcpp.vector cimport vector
from .cyutils cimport SigintChecker, copy_cast_to, sort
from .numa cimport uninitialized_vector
from .types cimport unsigned_code, unsigned_integer

import math
import mmap
import os
import struct
import sys
import numpy as np
import polars as pl
from brisc.utils import numa_zeros


cdef extern from "Python.h":
    ctypedef void (*PyCapsule_Destructor)(PyObject*) noexcept
    object PyCapsule_New(void* pointer, const char* name,
                         PyCapsule_Destructor destructor)
    void* PyCapsule_GetPointer(PyObject* capsule, const char* name) noexcept


cdef extern from * nogil:
    """
    #if defined(_WIN32)
        #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
        #endif
        #ifndef NOMINMAX
        #define NOMINMAX
        #endif
        #include <windows.h>
        #include <io.h>

        // Thread-safe pread equivalent for Windows using native Win32 API
        static inline long long cython_pread(int fd, void *buf, size_t count,
                                             long long offset) {
            HANDLE h = (HANDLE)_get_osfhandle(fd);
            if (h == INVALID_HANDLE_VALUE) {
                errno = EBADF;
                return -1;
            }

            OVERLAPPED o = {0};
            o.Offset = (DWORD)(offset & 0xFFFFFFFF);
            o.OffsetHigh = (DWORD)(offset >> 32);

            DWORD bytesRead = 0;
            if (!ReadFile(h, buf, (DWORD)count, &bytesRead, &o)) {
                if (GetLastError() == ERROR_HANDLE_EOF) {
                    return 0; // End of file reached gracefully
                }
                return -1; // Actual read error
            }
            return (long long)bytesRead;
        }
        #define CYTHON_PREAD cython_pread

        // Thread-safe pwrite equivalent for Windows using native Win32 API
        static inline long long cython_pwrite(int fd, const void *buf,
                                              size_t count, long long offset) {
            OVERLAPPED o = {0};
            o.Offset = (DWORD)(offset & 0xFFFFFFFF);
            o.OffsetHigh = (DWORD)(offset >> 32);

            DWORD bytesWritten = 0;
            if (!WriteFile((HANDLE)_get_osfhandle(fd), buf, (DWORD)count,
                           &bytesWritten, &o)) {
                errno = GetLastError() == ERROR_DISK_FULL ? ENOSPC : EIO;
                return -1;
            }
            return (long long)bytesWritten;
        }
        #define CYTHON_PWRITE cython_pwrite
        static inline void prefetch(int, long long, long long) {}
        static inline void sleep_ms(int ms) {
            Sleep(ms);
        }
    #else
        #include <unistd.h>
        #include <time.h>
        #include <fcntl.h>

        #define CYTHON_PREAD pread
        #define CYTHON_PWRITE pwrite

        // Start reading part of a file into the page cache, without waiting
        static inline void prefetch(int fd, long long offset, long long size) {
            #ifdef __APPLE__
                struct radvisory advice = {offset, (int) size};
                fcntl(fd, F_RDADVISE, &advice);
            #else
                posix_fadvise(fd, offset, size, POSIX_FADV_WILLNEED);
            #endif
        }
        static inline void sleep_ms(int ms) {
            usleep(ms * 1000);
        }

    #endif
    """
    long long pread "CYTHON_PREAD"(int fd, void *buf, size_t count,
                                   long long offset) noexcept
    long long pwrite "CYTHON_PWRITE"(int fd, const void *buf, size_t count,
                                     long long offset) noexcept
    void sleep_ms(int ms) noexcept nogil
    void prefetch(int fd, long long offset, long long size) noexcept


cdef extern from "<errno.h>" nogil:
    int errno
    int EINTR
    int EAGAIN
    int EIO


cdef extern from "<atomic>" namespace "std" nogil:
    cdef cppclass atomic_int "std::atomic<int>":
        atomic_int()
        void store(int)
        int load()
        int exchange(int)
    cdef cppclass atomic_ull "std::atomic<unsigned long long>":
        atomic_ull()
        void store(unsigned long long)
        unsigned long long fetch_add(unsigned long long)


cdef extern from * nogil:
    """
    struct AddressCompare {
        const unsigned long long* data;
        AddressCompare() noexcept {}
        AddressCompare(const unsigned long long* d) noexcept : data(d) {}
        bool operator()(unsigned a, unsigned b) const noexcept {
            return data[a] < data[b];
        }
    };
    """
    cdef cppclass AddressCompare:
        AddressCompare(const unsigned long long*) noexcept
        bint operator()(unsigned, unsigned) noexcept


###############################################################################
# Arrow C Data Interface
###############################################################################

cdef struct ArrowSchema:
    const char* format
    const char* name
    const char* metadata
    long long flags
    long long n_children
    ArrowSchema** children
    ArrowSchema* dictionary
    void (*release)(ArrowSchema*) noexcept nogil
    void* private_data


cdef struct ArrowArray:
    long long length
    long long null_count
    long long offset
    long long n_buffers
    long long n_children
    const void** buffers
    ArrowArray** children
    ArrowArray* dictionary
    void (*release)(ArrowArray*) noexcept nogil
    void* private_data


cdef void release_arrow_schema(ArrowSchema* schema) noexcept nogil:
    schema.release = NULL


cdef void release_arrow_array(ArrowArray* array) noexcept nogil:
    array.release = NULL
    with gil:
        Py_XDECREF(<PyObject*> array.private_data)


cdef void destroy_arrow_schema(PyObject* capsule) noexcept:
    cdef ArrowSchema* schema = \
        <ArrowSchema*> PyCapsule_GetPointer(capsule, b'arrow_schema')
    if schema.release != NULL:
        schema.release(schema)
    free(schema)


cdef void destroy_arrow_array(PyObject* capsule) noexcept:
    cdef ArrowArray* array = \
        <ArrowArray*> PyCapsule_GetPointer(capsule, b'arrow_array')
    if array.release != NULL:
        array.release(array)
    free(array)


cdef class _ArrowArray:
    """
    Zero-copy Arrow C Data Interface wrapper for an array backed by NumPy
    `arrays` (or `None`, for an absent validity bitmap), consumable by
    `polars.from_arrow()` without importing `pyarrow`.
    """
    cdef bytes format_code
    cdef list arrays
    cdef long long length, null_count
    cdef const void* buffers[3]

    def __cinit__(self,
                  bytes format_code,
                  list arrays,
                  const long long length,
                  const long long null_count=0):
        cdef unsigned i
        self.format_code = format_code
        self.arrays = arrays
        self.length = length
        self.null_count = null_count
        for i in range(len(arrays)):
            self.buffers[i] = NULL if arrays[i] is None else \
                np.PyArray_DATA(<np.ndarray> arrays[i])

    def __arrow_c_array__(self, requested_schema=None):
        cdef ArrowSchema* schema = \
            <ArrowSchema*> calloc(1, sizeof(ArrowSchema))
        cdef ArrowArray* array = <ArrowArray*> calloc(1, sizeof(ArrowArray))

        if schema == NULL or array == NULL:
            free(schema)
            free(array)
            raise MemoryError()

        schema.format = self.format_code
        schema.name = b''
        schema.release = release_arrow_schema

        # Keep `self`, which owns the buffers, alive until the array's release
        Py_INCREF(self)
        array.private_data = <PyObject*> self
        array.length = self.length
        array.null_count = self.null_count
        array.n_buffers = len(self.arrays)
        array.buffers = self.buffers
        array.release = release_arrow_array

        return PyCapsule_New(schema, b'arrow_schema', destroy_arrow_schema), \
            PyCapsule_New(array, b'arrow_array', destroy_arrow_array)


def convert_categorical_codes(
        const unsigned_integer[::1] codes,
        unsigned_code[::1] physical,
        const unsigned num_threads):
    """
    Convert signed integer categorical codes, where negative codes denote
    missing values, to a polars Series of the codes' physical representation,
    where missing values are null.

    Args:
        codes: the codes, bit-viewed as unsigned integers
        physical: an array of the same length as `codes`, which will back the
                  returned Series. If its data type is as wide as `codes`',
                  must be `codes` itself, which is then converted in-place.
        num_threads: the number of threads to use

    Returns:
        An unsigned integer polars Series of the same data type as `physical`.
    """
    cdef unsigned thread_index, bit_index, \
        sign_shift = 8 * sizeof(unsigned_integer) - 1
    cdef unsigned char validity_byte
    cdef unsigned long long i, start, end, is_missing, thread_null_count, \
        num_codes = codes.shape[0], num_bytes = (num_codes + 7) / 8, \
        null_count = 0
    cdef unsigned char[::1] validity
    cdef vector[unsigned long long] null_counts
    cdef bytes format_code = b'C' if sizeof(unsigned_code) == 1 else \
        b'S' if sizeof(unsigned_code) == 2 else b'I'

    null_counts.resize(num_threads)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start = thread_index * num_codes / num_threads
        end = (thread_index + 1) * num_codes / num_threads
        thread_null_count = 0
        for i in range(start, end):
            is_missing = codes[i] >> sign_shift
            thread_null_count = thread_null_count + is_missing
            if sizeof(unsigned_integer) != sizeof(unsigned_code):
                physical[i] = 0 if is_missing else codes[i]
        null_counts[thread_index] = thread_null_count

    for thread_index in range(num_threads):
        null_count += null_counts[thread_index]
    if null_count == 0:
        return pl.from_arrow(_ArrowArray(
            format_code, [None, np.asarray(physical)], num_codes))

    validity_array = numa_zeros(num_bytes, np.uint8, num_threads=num_threads)
    validity = validity_array
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start = thread_index * num_bytes / num_threads
        end = (thread_index + 1) * num_bytes / num_threads
        for i in range(start, end):
            validity_byte = 0
            for bit_index in range(min(8ULL, num_codes - 8 * i)):
                validity_byte = validity_byte | (
                    (codes[8 * i + bit_index] >> sign_shift ^ 1) << bit_index)
            validity[i] = validity_byte
        if sizeof(unsigned_integer) == sizeof(unsigned_code):
            # Zero out missing codes, now that their signs are in `validity`
            for i in range(8 * start, min(8 * end, num_codes)):
                physical[i] &= (physical[i] >> sign_shift) - 1

    return pl.from_arrow(_ArrowArray(
        format_code, [validity_array, np.asarray(physical)], num_codes,
        null_count))


def make_nullable_series(values, np.ndarray mask):
    """
    Convert an array of values to a polars Series, with nulls where `mask` is
    `True`. Unlike `pl.Series(values).set(pl.Series(mask), None)`, share memory
    with `values` instead of copying it, unless it is Boolean or strings.

    Args:
        values: the values, as a NumPy array or (for strings) polars Series
        mask: a Boolean array of the same length as `values`

    Returns:
        A polars Series of the values.
    """
    format_code = {
        '|b1': b'b', '|i1': b'c', '|u1': b'C', '<i2': b's', '<u2': b'S',
        '<i4': b'i', '<u4': b'I', '<i8': b'l', '<u8': b'L', '<f4': b'f',
        '<f8': b'g'}.get(values.dtype.str) \
        if isinstance(values, np.ndarray) else None
    if format_code is None:
        return pl.Series(values).set(pl.Series(mask), None)
    if format_code == b'b':
        values = np.packbits(values, bitorder='little')
    null_count = np.count_nonzero(mask)
    validity = None if null_count == 0 else \
        ~np.packbits(mask, bitorder='little')
    return pl.from_arrow(_ArrowArray(
        format_code, [validity, values], len(mask), null_count))


###############################################################################
# File I/O
###############################################################################

cdef inline bint pread_all(
        const int fd,
        char* buffer,
        const unsigned long long size,
        const unsigned long long offset,
        const unsigned long long max_read_size,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Reads at most `max_read_size` bytes at a time, to allow interrupt checks.
    # Returns whether to keep going, i.e. False if this or any other thread
    # encountered an error or was interrupted
    cdef unsigned eagain_retries = 0, eio_retries = 0
    cdef unsigned long long total = 0
    cdef long long bytes_read

    while total < size:
        bytes_read = pread(fd, buffer + total,
                           min(size - total, max_read_size), offset + total)
        if bytes_read < 0:
            if errno == EINTR:
                # Interrupted by signal. No delay, instant retry.
                continue
            elif errno == EAGAIN and eagain_retries < 50:
                # Network queue full. Small backoff, many retries.
                eagain_retries += 1
                sleep_ms(1 + eagain_retries)  # 2ms, 3ms, 4ms...
                continue
            elif errno == EIO and eio_retries < 6:
                # Transient Lustre OST disconnect or lock revocation.
                # Heavier exponential backoff, fewer retries.
                eio_retries += 1
                sleep_ms(10 * (1 << eio_retries))  # 20ms, 40ms, 80ms, 160ms...
                continue
            # Fatal OS/alignment/memory error (EBADF, EFAULT, EINVAL, etc.)
            error.exchange(errno)
            return False
        elif bytes_read == 0:
            # Reached true EOF before expected size (truncated/corrupted file)
            error.exchange(-1)
            return False
        total += bytes_read
        if checker.interrupted():
            return False
    return not error.load()


cdef void _raise_error(const int error_code) except *:
    if error_code == -1:
        error_message = 'unexpected end of HDF5 file; the file is truncated'
        raise EOFError(error_message)
    elif error_code == -2:
        error_message = 'corrupted HDF5 chunk or unexpected uncompressed size'
        raise ValueError(error_message)
    elif error_code == -3:
        error_message = 'corrupted HDF5 variable-length string'
        raise ValueError(error_message)
    elif error_code == -4:
        error_message = 'corrupted HDF5 v1 B-tree chunk index'
        raise ValueError(error_message)
    elif error_code == -5:
        raise MemoryError()
    else:
        error_message = \
            f'HDF5 file I/O failed: {os.strerror(error_code)}'
        raise OSError(error_code, error_message)


cdef class _ParallelFile:
    """A file that can be read or written with one descriptor per thread."""
    cdef str filename
    cdef int access_mode, direct_flags
    cdef vector[int] direct_fds
    cdef unsigned max_requests
    cdef unsigned long long nfs_num_slots, nfs_request_size

    cdef unsigned long long open_direct(self,
                                        const unsigned num_threads) except 0:
        """
        Open one file descriptor per thread for reading or writing data, with
        `O_DIRECT` if the file system supports it for unaligned data, and
        otherwise with buffered I/O. Threads only share descriptors if the
        process runs out of them: Linux's NFS client updates the open file's
        reference counts for every page read or written with `O_DIRECT`, a
        severe bottleneck when many threads share a descriptor.

        Returns:
            The maximum number of bytes each thread should read or write at a
            time.
        """
        cdef int fd
        cdef unsigned num_open, i
        if self.direct_fds.empty():
            self.direct_flags = self.access_mode | getattr(os, 'O_BINARY', 0)
            if hasattr(os, 'O_DIRECT'):
                try:
                    fd = os.open(self.filename,
                                 self.access_mode | os.O_DIRECT)
                except OSError:
                    pass
                else:
                    try:
                        with mmap.mmap(-1, 4096) as buffer, \
                                memoryview(buffer) as view, \
                                view[1:2] as unaligned:
                            if self.access_mode == os.O_RDONLY:
                                os.preadv(fd, [unaligned], 1)
                            else:  # the superblock is not written yet
                                os.pwritev(fd, [unaligned], 1)
                        self.direct_flags = self.access_mode | os.O_DIRECT
                    except OSError:
                        pass
                    finally:
                        os.close(fd)
        num_open = self.direct_fds.size()
        if num_open < num_threads:
            # Open in parallel, since this is slow on network file systems
            self.direct_fds.resize(num_threads, -1)
            for i in prange(num_open, num_threads, nogil=True,
                            num_threads=min(num_threads, self.max_requests)):
                with gil:
                    try:
                        self.direct_fds[i] = \
                            os.open(self.filename, self.direct_flags)
                    except OSError:
                        pass
            fds = [fd for fd in self.direct_fds if fd != -1]
            if len(fds) < num_threads:
                # Leave some descriptors for the rest of the process
                for fd in fds[len(fds) // 2 + 1:]:
                    os.close(fd)
                self.direct_fds = fds = fds[:len(fds) // 2 + 1]
                if not fds:  # raise the error, unless it was temporary
                    self.direct_fds.push_back(
                        os.open(self.filename, self.direct_flags))
            for fd in fds:
                if sys.platform == 'darwin':
                    import fcntl
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                if hasattr(os, 'posix_fadvise'):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        if self.nfs_num_slots == 0:
            return 33_554_432
        return min(max((self.nfs_num_slots - 1) / num_threads, 1ULL) *
                   self.nfs_request_size, 33_554_432ULL)

    cdef void find_nfs_limits(self) except *:
        """
        If the file is on NFS over RDMA, find the number of requests the mount
        can have in flight at once, and the size of each. When it runs out of
        slots for requests, Linux makes the next one sleep for 250 ms (see
        `xprt_rdma_alloc_slot()` and `call_reserveresult()` in net/sunrpc).
        """
        self.nfs_num_slots = 0
        self.max_requests = ~0U
        if sys.platform != 'linux':
            return
        device = os.stat(self.filename).st_dev
        device = f'{os.major(device)}:{os.minor(device)}'
        try:
            with open('/proc/self/mountinfo') as mounts:
                for line in mounts:
                    mount, _, file_system = line.partition(' - ')
                    if mount.split()[2] == device:
                        break
                else:
                    return
            file_system_type, *_, options = file_system.split()
            options = dict(option.partition('=')[::2]
                           for option in options.split(','))
            if not file_system_type.startswith('nfs') or \
                    options.get('proto') not in ('rdma', 'rdma6'):
                return
            with open('/proc/sys/sunrpc/rdma_slot_table_entries') as slots:
                # Requests other than reads or writes of data may all use one
                # connection
                self.max_requests = int(slots.read())
            self.nfs_num_slots = \
                self.max_requests * int(options.get('nconnect', 1))
            self.nfs_request_size = \
                min(int(options['rsize']), int(options['wsize']))
        except OSError:
            pass  # /proc is not available

    cdef void close_direct(self) except *:
        while not self.direct_fds.empty():
            os.close(self.direct_fds.back())
            self.direct_fds.pop_back()


cdef inline unsigned long long read_uint(
        const unsigned char* source,
        const unsigned num_bytes) noexcept nogil:
    # Read a `num_bytes`-byte little-endian unsigned integer
    cdef unsigned long long value = 0
    memcpy(&value, source, num_bytes)
    return value


###############################################################################
# Decompression
###############################################################################

cdef inline unsigned make_huffman_entry(
        const unsigned symbol,
        const unsigned num_bits,
        const bint is_distance) noexcept nogil:
    # Each entry of a Huffman decoding table is a bit-packed integer:
    # - bits 0-7: the number of bits to consume, including extra bits
    # - bits 8-23: the literal, base length, base distance, or subtable offset
    # - bits 24-27: the number of extra length or distance bits
    # - bit 29: is the symbol the end of the block?
    # - bit 30: is the entry a pointer to a subtable? If so, bits 0-7 are the
    #   number of bits used to index the subtable.
    # - bit 31: is the symbol a literal?
    # Invalid codes have an entry of 0.
    cdef unsigned base, num_extra_bits
    if is_distance:
        if symbol >= 30:
            return 0
        num_extra_bits = 0 if symbol < 4 else (symbol - 2) >> 1
        base = symbol + 1 if symbol < 4 else \
            ((2 + (symbol & 1)) << num_extra_bits) + 1
    elif symbol < 256:
        return 0x80000000U | (symbol << 8) | num_bits
    elif symbol == 256:
        return 0x20000000U | num_bits
    elif symbol >= 286:
        return 0
    elif symbol == 285:
        num_extra_bits = 0
        base = 258
    else:
        num_extra_bits = 0 if symbol < 265 else (symbol - 261) >> 2
        base = symbol - 254 if symbol < 265 else \
            ((4 + ((symbol - 1) & 3)) << num_extra_bits) + 3
    return (num_extra_bits << 24) | (base << 8) | (num_bits + num_extra_bits)


cdef inline bint build_huffman_table(
        const unsigned char* code_lengths,
        const unsigned num_symbols,
        const unsigned table_bits,
        const bint is_distance,
        unsigned* table) noexcept nogil:
    # Build a table to decode Huffman codes of up to 15 bits, `table_bits` at a
    # time. Codes longer than this are decoded via subtables, stored after the
    # main table and indexed with the codes' remaining bits. Returns whether
    # the code lengths are valid.
    cdef unsigned i, bits, symbol, code, reversed_code, entry, subtable, \
        subtable_bits, max_bits = 15, num_codes_left = 1, \
        table_size = 1U << table_bits, next_subtable = table_size
    cdef unsigned[16] counts
    cdef unsigned[17] next_code
    memset(counts, 0, sizeof(counts))
    memset(table, 0, table_size * sizeof(unsigned))
    for symbol in range(num_symbols):
        counts[code_lengths[symbol]] += 1
    counts[0] = 0
    while max_bits > 0 and counts[max_bits] == 0:
        max_bits -= 1
    if max_bits == 0:
        return True  # no codes; valid as long as the table is never used

    next_code[1] = 0
    for bits in range(1, 16):
        num_codes_left <<= 1
        if counts[bits] > num_codes_left:
            return False
        num_codes_left -= counts[bits]
        next_code[bits + 1] = (next_code[bits] + counts[bits]) << 1
    # Incomplete codes are only valid if there is a single one-bit code. Since
    # the code is otherwise complete, each subtable has at least two codes.
    if num_codes_left > 0 and (max_bits > 1 or counts[1] > 1):
        return False

    subtable_bits = max_bits - table_bits if max_bits > table_bits else 0
    for symbol in range(num_symbols):
        bits = code_lengths[symbol]
        if bits == 0:
            continue
        code = next_code[bits]
        next_code[bits] += 1
        reversed_code = 0
        for i in range(bits):
            reversed_code |= ((code >> i) & 1) << (bits - 1 - i)
        if bits <= table_bits:
            entry = make_huffman_entry(symbol, bits, is_distance)
            while reversed_code < table_size:
                table[reversed_code] = entry
                reversed_code += 1U << bits
        else:
            i = reversed_code & (table_size - 1)
            if table[i] == 0:
                table[i] = 0x40000000U | (next_subtable << 8) | subtable_bits
                next_subtable += 1U << subtable_bits
            subtable = (table[i] >> 8) & 65535
            entry = make_huffman_entry(symbol, bits - table_bits, is_distance)
            i = reversed_code >> table_bits
            while i < 1U << subtable_bits:
                table[subtable + i] = entry
                i += 1U << (bits - table_bits)
    return True


cdef inline void refill_bits(
        const unsigned char*& source,
        const unsigned char* source_end,
        unsigned long long& bit_buffer,
        unsigned& num_bits) noexcept nogil:
    # Refill `bit_buffer` to at least 57 bits, one byte at a time. Past the end
    # of the input, refill with zeros but keep incrementing `source`, so that
    # the caller can check for overruns once at the end.
    while num_bits <= 56:
        if source < source_end:
            bit_buffer |= <unsigned long long> source[0] << num_bits
        source += 1
        num_bits += 8


cdef inline void refill_bits_fast(
        const unsigned char*& source,
        unsigned long long& bit_buffer,
        unsigned& num_bits) noexcept nogil:
    # Refill `bit_buffer` to at least 56 bits without branching, when there are
    # at least 8 bytes of input left
    cdef unsigned long long word
    memcpy(&word, source, 8)
    bit_buffer |= word << num_bits
    source += (63 - num_bits) >> 3
    num_bits |= 56


cdef inline unsigned take_bits(
        const unsigned count,
        unsigned long long& bit_buffer,
        unsigned& num_bits) noexcept nogil:
    # Consume `count` bits from `bit_buffer`
    cdef unsigned bits = bit_buffer & ((1ULL << count) - 1)
    bit_buffer >>= count
    num_bits -= count
    return bits


cdef inline unsigned decode_symbol(
        const unsigned* table,
        const unsigned table_bits,
        unsigned long long& bit_buffer,
        unsigned& num_bits,
        unsigned& value) noexcept nogil:
    # Consume a Huffman code from `bit_buffer`, along with any extra bits.
    # Return its table entry, and set `value` to the literal, length or
    # distance it represents.
    cdef unsigned num_extra_bits, \
        entry = table[bit_buffer & ((1U << table_bits) - 1)]
    cdef unsigned long long bits
    if entry & 0x40000000U:
        take_bits(table_bits, bit_buffer, num_bits)
        entry = table[((entry >> 8) & 65535) +
                      (bit_buffer & ((1U << (entry & 255)) - 1))]
    # Consume the code and its extra bits in one step, instead of one after the
    # other, since decoding can't go faster than the updates to `bit_buffer`
    bits = bit_buffer
    take_bits(entry & 63, bit_buffer, num_bits)
    num_extra_bits = (entry >> 24) & 15
    value = ((entry >> 8) & 65535) + (
        (bits >> ((entry & 63) - num_extra_bits)) &
        ((1U << num_extra_bits) - 1))
    return entry


cdef inline void copy_match(
        unsigned char* output,
        const unsigned distance,
        const unsigned length) noexcept nogil:
    # Copy `length` bytes from `distance` bytes before `output`, 8 or 4 at a
    # time if this does not involve reading bytes that have not been written
    # yet. May write up to 16 bytes too many.
    cdef unsigned i, value
    cdef unsigned long long pattern
    cdef const unsigned char* match = output - distance
    if distance >= 8:
        memcpy(output, match, 8)
        memcpy(output + 8, match + 8, 8)
        for i in range(16, length, 8):
            memcpy(output + i, match + i, 8)
    elif distance == 4:
        # Repeats of the same 4-byte value (e.g. a count) are very common, so
        # write two at a time instead of reading back what was just written
        memcpy(&value, match, 4)
        pattern = value * 0x100000001ULL
        for i in range(0, length, 8):
            memcpy(output + i, &pattern, 8)
    elif distance > 4:
        for i in range(0, length, 4):
            memcpy(output + i, match + i, 4)
    elif distance == 1:
        memset(output, match[0], length)
    else:
        for i in range(length):
            output[i] = match[i]


cdef long long zlib_decompress(
        const unsigned char* source,
        const unsigned long long source_size,
        unsigned char* output,
        const unsigned long long capacity) noexcept nogil:
    # Decompress a zlib stream (RFC 1950/1951) into `output`. Returns the
    # decompressed size, or -1 if the stream is corrupted or longer than
    # `capacity`.
    cdef unsigned i, entry, length, distance, count, value, num_lengths, \
        num_distances, num_code_lengths, block_type, bits, next_entry, \
        is_literal, has_length, num_literal_bits, num_code_bits, \
        num_extra_bits, element_size, match_bits, num_match_bits, \
        match_mask, num_bits = 0, is_final = 0, checksum_1 = 1, checksum_2 = 0
    cdef unsigned long long element, position, block_size, output_size, \
        bit_buffer = 0
    cdef const unsigned char* source_end = source + source_size - 4
    cdef const unsigned char* checksum = source_end
    cdef const unsigned char* fast_source_end = \
        source_end - 16 if source_size > 22 else source
    cdef const unsigned char* code_length_order = \
        b'\x10\x11\x12\x00\x08\x07\x09\x06\x0a\x05\x0b\x04\x0c\x03\x0d\x02' \
        b'\x0e\x01\x0f'
    cdef unsigned char* output_start = output
    cdef unsigned char* output_end = output + capacity
    cdef unsigned char* fast_output_end = \
        output_end - 274 if capacity > 274 else output
    # Each table has room for a full-size subtable for every two symbols
    cdef unsigned[2048 + 143 * 16] length_table
    cdef unsigned[2048] combined_table
    cdef unsigned[256 + 15 * 128] distance_table
    cdef unsigned[128] code_length_table
    cdef unsigned char[288 + 32] code_lengths

    # Check the header: deflate, with no preset dictionary
    if source_size < 6 or (source[0] & 15) != 8 or (source[1] & 32) != 0 or \
            ((source[0] << 8) | source[1]) % 31 != 0:
        return -1
    source += 2

    while not is_final:
        refill_bits(source, source_end, bit_buffer, num_bits)
        is_final = take_bits(1, bit_buffer, num_bits)
        block_type = take_bits(2, bit_buffer, num_bits)
        if block_type == 0:  # uncompressed
            source -= num_bits >> 3
            bit_buffer = 0
            num_bits = 0
            if source + 4 > source_end:
                return -1
            length = read_uint(source, 2)
            if (length ^ 65535) != read_uint(source + 2, 2) or \
                    length > source_end - source - 4 or \
                    length > output_end - output:
                return -1
            memcpy(output, source + 4, length)
            source += 4 + length
            output += length
            continue
        elif block_type == 1:  # fixed Huffman codes
            num_lengths = 288
            num_distances = 32
            memset(code_lengths, 8, 144)
            memset(code_lengths + 144, 9, 112)
            memset(code_lengths + 256, 7, 24)
            memset(code_lengths + 280, 8, 8)
            memset(code_lengths + 288, 5, 32)
        elif block_type == 2:  # dynamic Huffman codes
            num_lengths = take_bits(5, bit_buffer, num_bits) + 257
            num_distances = take_bits(5, bit_buffer, num_bits) + 1
            num_code_lengths = take_bits(4, bit_buffer, num_bits) + 4
            if num_lengths > 286 or num_distances > 30:
                return -1
            memset(code_lengths, 0, 19)
            for i in range(num_code_lengths):
                refill_bits(source, source_end, bit_buffer, num_bits)
                code_lengths[code_length_order[i]] = \
                    take_bits(3, bit_buffer, num_bits)
            if not build_huffman_table(
                    code_lengths, 19, 7, False, code_length_table):
                return -1
            i = 0
            while i < num_lengths + num_distances:
                refill_bits(source, source_end, bit_buffer, num_bits)
                entry = decode_symbol(
                    code_length_table, 7, bit_buffer, num_bits, value)
                count = 1
                if entry == 0 or (value == 16 and i == 0):
                    return -1
                elif value == 16:
                    value = code_lengths[i - 1]
                    count = 3 + take_bits(2, bit_buffer, num_bits)
                elif value == 17:
                    value = 0
                    count = 3 + take_bits(3, bit_buffer, num_bits)
                elif value == 18:
                    value = 0
                    count = 11 + take_bits(7, bit_buffer, num_bits)
                if i + count > num_lengths + num_distances:
                    return -1
                memset(code_lengths + i, value, count)
                i += count
        else:
            return -1
        if not build_huffman_table(
                code_lengths, num_lengths, 11, False, length_table) or \
                not build_huffman_table(code_lengths + num_lengths,
                                        num_distances, 8, True,
                                        distance_table):
            return -1

        # Build a second table for the fast loop, where each entry combines an
        # optional literal with the match length after it, if they fit in 11
        # bits including the length's extra bits:
        # - bits 0-5: the number of bits to consume
        # - bit 6: does the entry need to be looked up in `length_table`?
        # - bits 8-15: the literal, if any
        # - bits 16-24: the match length, or 0 if none
        # - bit 31: is there a literal?
        for i in range(2048):
            entry = length_table[i]
            is_literal = entry >> 31
            num_literal_bits = (entry & 255) * is_literal
            bits = i >> num_literal_bits
            next_entry = length_table[bits]
            num_extra_bits = (next_entry >> 24) & 15
            num_code_bits = (next_entry & 255) - num_extra_bits
            count = num_literal_bits + (next_entry & 255)
            length = ((next_entry >> 8) & 511) + \
                ((bits >> num_code_bits) & ((1U << num_extra_bits) - 1))
            has_length = (next_entry - 1 < 0x1FFFFFFFU) & (count <= 11)
            combined_table[i] = \
                is_literal * (0x80000000U | (entry & 65280)) | (
                    (length << 16) | count if has_length else
                    num_literal_bits if is_literal else 64)

        # In sorted `indices`, usually only the lowest byte of each element
        # differs from the element before. This is encoded as a literal, then a
        # match that copies the other 3 or 7 bytes. If this match has a short
        # code, handle these elements separately in the fast loop: checking
        # whether the next bits are this exact match is much faster than
        # decoding them, since the CPU can predict the outcome and move on to
        # the next element without waiting for table lookups.
        element_size = 0
        entry = distance_table[0]
        num_extra_bits = (entry >> 24) & 15
        distance = ((entry >> 8) & 65535) + (1U << num_extra_bits) - 1
        if (entry & 63) == num_extra_bits + 1 and \
                (distance == 4 or distance == 8) and \
                distance + 253 < num_lengths:
            num_code_bits = code_lengths[distance + 253]
            if 0 < num_code_bits <= 3:
                element_size = distance
                next_entry = \
                    make_huffman_entry(distance + 253, num_code_bits, False)
                match_bits = 0
                while length_table[match_bits] != next_entry:
                    match_bits += 1
                match_bits |= \
                    ((1U << num_extra_bits) - 1) << (num_code_bits + 1)
                num_match_bits = num_code_bits + num_extra_bits + 1
                match_mask = (1U << num_match_bits) - 1

        # Fast loop, used until near the end of the input or output. Bits of
        # `bit_buffer` past the first `num_bits` are always either zero or the
        # stream's actual next bits, so they do not need to be masked out.
        while source < fast_source_end and output < fast_output_end:
            if element_size > 0 and output - output_start >= 8:
                memcpy(&element, output - element_size, 8)
                # Stop early enough to leave room for the rest of the fast
                # loop's iteration
                while source + 8 < fast_source_end and \
                        output + 24 < fast_output_end:
                    refill_bits_fast(source, bit_buffer, num_bits)
                    # Three elements need up to 3 * (11 + 3 + 2) = 48 bits
                    for i in range(3):
                        entry = length_table[bit_buffer & 2047]
                        count = entry & 63
                        if not entry & 0x80000000U or \
                                ((bit_buffer >> count) & match_mask) != \
                                match_bits:
                            break
                        take_bits(count + num_match_bits, bit_buffer, num_bits)
                        element = (element & ~255ULL) | ((entry >> 8) & 255)
                        memcpy(output, &element, 8)
                        output += element_size
                    else:
                        continue
                    break
            refill_bits_fast(source, bit_buffer, num_bits)

            # Decode up to three literals, until reaching a length
            for i in range(3):
                entry = combined_table[bit_buffer & 2047]
                length = (entry >> 16) & 511
                if entry & 64:
                    break
                output[0] = entry >> 8
                output += entry >> 31
                take_bits(entry & 63, bit_buffer, num_bits)
                if length > 0:
                    break
            if entry & 64:
                entry = decode_symbol(
                    length_table, 11, bit_buffer, num_bits, length)
                if entry & 0x80000000U:
                    output[0] = entry >> 8
                    output += 1
                    continue
                if entry & 0x20000000U:
                    break
            elif length == 0:
                continue

            # Decode a distance, which needs up to 28 bits
            if num_bits < 28:
                refill_bits_fast(source, bit_buffer, num_bits)
            decode_symbol(distance_table, 8, bit_buffer, num_bits, distance)
            if distance == 0 or \
                    distance > <unsigned long long> (output - output_start):
                return -1

            copy_match(output, distance, length)
            output += length
        else:
            # Careful loop for the end of the input or output
            while True:
                refill_bits(source, source_end, bit_buffer, num_bits)
                entry = decode_symbol(
                    length_table, 11, bit_buffer, num_bits, length)
                if entry & 0x20000000U:
                    break
                if entry == 0 or output == output_end:
                    return -1
                if entry & 0x80000000U:
                    output[0] = entry >> 8
                    output += 1
                    continue
                decode_symbol(
                    distance_table, 8, bit_buffer, num_bits, distance)
                if distance == 0 or distance > output - output_start or \
                        length > output_end - output:
                    return -1
                for i in range(length):
                    output[i] = output[<long long> i - distance]
                output += length

    # Verify the Adler-32 checksum. 5552 is the most bytes that can be summed
    # without overflow. Weighting each byte by its distance to the end of the
    # block, instead of taking a running sum, allows auto-vectorization.
    output_size = output - output_start
    position = 0
    while position < output_size:
        block_size = min(output_size - position, 5552ULL)
        checksum_2 += checksum_1 * <unsigned> block_size
        for i in range(<unsigned> block_size):
            checksum_1 += output_start[position + i]
            checksum_2 += \
                (<unsigned> block_size - i) * output_start[position + i]
        checksum_1 %= 65521
        checksum_2 %= 65521
        position += block_size
    if source - (num_bits >> 3) > source_end or checksum_2 != (
            (<unsigned> checksum[0] << 8) | checksum[1]) or checksum_1 != (
            (<unsigned> checksum[2] << 8) | checksum[3]):
        return -1
    return output_size


cdef long long lzf_decompress(
        const unsigned char* source,
        const unsigned long long source_size,
        unsigned char* output,
        const unsigned long long capacity) noexcept nogil:
    # Decompress an LZF stream into `output`. Returns the decompressed size, or
    # -1 if the stream is corrupted or longer than `capacity`.
    cdef unsigned long long i, length, distance, control, position = 0, \
        output_position = 0
    while position < source_size:
        control = source[position]
        position += 1
        if control < 32:  # `control + 1` literals
            length = control + 1
            if length > source_size - position or \
                    length > capacity - output_position:
                return -1
            # Copying a fixed number of bytes is faster, if there is room
            if source_size - position >= 32 and \
                    capacity - output_position >= 32:
                memcpy(output + output_position, source + position, 32)
            else:
                memcpy(output + output_position, source + position, length)
            position += length
        else:  # a match
            length = (control >> 5) + 2
            if position + (length == 9) >= source_size:
                return -1
            if length == 9:
                length += source[position]
                position += 1
            distance = ((control & 31) << 8) + source[position] + 1
            position += 1
            if distance > output_position or \
                    length > capacity - output_position:
                return -1
            if capacity - output_position >= length + 16:
                copy_match(output + output_position, distance, length)
            else:
                for i in range(output_position, output_position + length):
                    output[i] = output[i - distance]
        output_position += length
    return output_position


cdef inline void unshuffle(
        const unsigned char* source,
        unsigned char* output,
        const unsigned long long num_elements,
        const unsigned itemsize) noexcept nogil:
    # Invert HDF5's byte-shuffle filter, which stores the first byte of every
    # element, then the second byte of every element, and so on
    cdef unsigned byte_index
    cdef unsigned long long i
    for i in range(num_elements):
        for byte_index in range(itemsize):
            output[i * itemsize + byte_index] = \
                source[byte_index * num_elements + i]


cdef void unshuffle_items(
        const unsigned char* source,
        unsigned char* output,
        const unsigned long long num_elements,
        const unsigned itemsize) noexcept nogil:
    # Specialize `unshuffle()` for common sizes, to allow auto-vectorization
    if itemsize == 4:
        unshuffle(source, output, num_elements, 4)
    elif itemsize == 8:
        unshuffle(source, output, num_elements, 8)
    elif itemsize == 2:
        unshuffle(source, output, num_elements, 2)
    else:
        unshuffle(source, output, num_elements, itemsize)


cdef bint apply_filters(
        const unsigned char* source,
        unsigned long long size,
        unsigned char* output,
        const unsigned long long output_size,
        uninitialized_vector[unsigned char]& scratch,
        unsigned num_filters,
        const unsigned* filter_ids,
        const unsigned* filter_params,
        const unsigned filter_mask) noexcept nogil:
    # Decompress a chunk by running its filters in reverse order, skipping
    # those in `filter_mask`. Alternate between writing to `scratch` and
    # `output`, so that the last filter writes to `output`. Returns whether the
    # chunk decompressed to exactly `output_size` bytes.
    cdef unsigned filter_id, itemsize, filter_index, num_active = 0
    cdef unsigned long long capacity, num_elements
    cdef unsigned char* target
    if num_filters > 0 and filter_ids[num_filters - 1] == 3:
        # Fletcher-32, when it is the last filter, as is usual: just ignore the
        # trailing 4-byte checksum
        num_filters -= 1
        if not (filter_mask >> num_filters) & 1:
            if size < 4:
                return False
            size -= 4
    for filter_index in range(num_filters):
        num_active += ((filter_mask >> filter_index) & 1) ^ 1
    if num_active == 0:
        if size != output_size:
            return False
        memcpy(output, source, size)
        return True
    capacity = max(size, output_size) + 16
    if num_active > 1 and scratch.size() < capacity and \
            not scratch.try_resize(capacity):
        return False

    filter_index = num_filters
    while filter_index > 0:
        filter_index -= 1
        if (filter_mask >> filter_index) & 1:
            continue
        num_active -= 1
        target = scratch.data() if num_active & 1 else output
        capacity = scratch.size() if num_active & 1 else output_size
        filter_id = filter_ids[filter_index]
        if filter_id == 1:
            size = zlib_decompress(source, size, target, capacity)
        elif filter_id == 32000:
            size = lzf_decompress(source, size, target, capacity)
        elif filter_id == 2:
            itemsize = filter_params[filter_index]
            if size > capacity:
                return False
            num_elements = size / itemsize
            unshuffle_items(source, target, num_elements, itemsize)
            # Any leftover bytes at the end are not shuffled
            num_elements *= itemsize
            memcpy(target + num_elements, source + num_elements,
                   size - num_elements)
        else:  # Fletcher-32
            size -= 4
            if size > capacity:  # also true if `size` was less than 4
                return False
            memcpy(target, source, size)
        if size > capacity:  # also true if `size` is -1, i.e. on failure
            return False
        source = target
    return size == output_size


###############################################################################
# Parallel dataset reading
###############################################################################

# A read of `size` bytes. If `itemsize > 1`, the bytes are shuffled: the first
# byte of each element is at `file_offset`, the second is `stride` bytes later,
# and so on. If `indices_itemsize > 0`, the bytes are integers of this size,
# and must be converted to 16-bit.
cdef struct ReadTask:
    char* destination
    unsigned long long file_offset
    unsigned long long size
    unsigned long long stride
    unsigned itemsize
    unsigned indices_itemsize


cdef struct ChunkedDataset:
    unsigned char* destination
    unsigned ndim
    unsigned num_filters
    bint full_width
    bint shrink_indices
    unsigned long long itemsize
    unsigned long long raw_chunk_size
    unsigned long long first_row
    unsigned long long[8] shape
    unsigned long long[8] chunk_shape
    unsigned[8] filter_ids
    unsigned[8] filter_params


# A chunk, or a node of a v1 B-tree indexing a dataset's chunks
cdef struct ChunkTask:
    unsigned dataset_index
    unsigned filter_mask
    unsigned long long file_offset
    unsigned long long stored_size
    unsigned long long[8] origin


cdef struct ChunkRun:
    unsigned first_chunk
    unsigned last_chunk
    unsigned long long file_offset
    unsigned long long size


cdef struct StringRun:
    unsigned dataset_index
    unsigned long long collection_address
    unsigned long long start
    unsigned long long end


cdef void read_b_tree_node(
        const int fd,
        const ChunkTask& node,
        const unsigned ndim,
        const unsigned offset_size,
        const unsigned long long base_address,
        const unsigned long long file_size,
        uninitialized_vector[unsigned char]& buffer,
        uninitialized_vector[ChunkTask]& children,
        uninitialized_vector[ChunkTask]& chunk_tasks,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read a v1 B-tree node and append its entries to `chunk_tasks` if it is a
    # leaf, or to `children` otherwise
    cdef unsigned i, dimension, num_entries, key_size = 8 + 8 * (ndim + 1), \
        header_size = 8 + 2 * offset_size
    cdef unsigned long long read_size = 0, node_size = header_size
    cdef const unsigned char* entry
    cdef ChunkTask task
    cdef uninitialized_vector[ChunkTask]* tasks

    # Start by reading 4 KB, which is almost always enough for the whole node
    while read_size < node_size:
        read_size = max(node_size, min(4096ULL, file_size - node.file_offset))
        if not buffer.try_resize(read_size):
            error.exchange(-5)
            return
        if not pread_all(fd, <char*> buffer.data(), read_size,
                         node.file_offset, 33_554_432, error, checker):
            return
        if memcmp(buffer.data(), b'TREE\x01', 5) != 0:
            error.exchange(-4)
            return
        num_entries = read_uint(buffer.data() + 6, 2)
        node_size = header_size + key_size + \
            num_entries * (key_size + offset_size)

    tasks = &children if buffer[5] > 0 else &chunk_tasks
    task.dataset_index = node.dataset_index
    for i in range(num_entries):
        entry = buffer.data() + header_size + i * (key_size + offset_size)
        task.stored_size = read_uint(entry, 4)
        task.filter_mask = read_uint(entry + 4, 4)
        for dimension in range(ndim):
            task.origin[dimension] = read_uint(entry + 8 + 8 * dimension, 8)
        task.file_offset = read_uint(entry + key_size, offset_size)
        if task.file_offset == ~0ULL >> (64 - 8 * offset_size):
            continue
        task.file_offset += base_address
        if tasks.size() == tasks.capacity() and \
                not tasks.try_reserve(max(2 * tasks.capacity(), 256ULL)):
            error.exchange(-5)
            return
        tasks.push_back(task)


cdef void read_b_trees(
        const int fd,
        vector[ChunkTask]& nodes,
        const vector[ChunkedDataset]& datasets,
        vector[ChunkTask]& chunk_tasks,
        const unsigned offset_size,
        const unsigned long long base_address,
        const unsigned long long file_size,
        const unsigned max_requests,
        const unsigned num_threads) except *:
    """
    Append all chunks in the v1 B-trees with roots `nodes` to `chunk_tasks`,
    via a parallel breadth-first search across all trees simultaneously.
    """
    cdef unsigned thread_index, active_threads, i
    cdef unsigned long long node_index, start, end, distance
    cdef const ChunkTask* node
    cdef vector[uninitialized_vector[unsigned char]] buffers
    cdef vector[uninitialized_vector[ChunkTask]] thread_children, thread_tasks
    cdef SigintChecker checker
    cdef atomic_int error

    error.store(0)
    buffers.resize(num_threads)
    thread_children.resize(num_threads)
    thread_tasks.resize(num_threads)
    with SigintChecker() as checker:
        while not nodes.empty() and not checker.interrupted():
            active_threads = min(num_threads, nodes.size())
            with nogil, parallel(num_threads=active_threads):
                thread_index = threadid()
                start = thread_index * nodes.size() / active_threads
                end = (thread_index + 1) * nodes.size() / active_threads
                # Prefetch each node while reading the `distance` nodes before
                distance = min(max_requests / active_threads, end - start)
                for node_index in range(start, end + distance):
                    if node_index < end:
                        prefetch(fd, nodes[node_index].file_offset, 4096)
                    if node_index >= start + distance:
                        node = &nodes[node_index - distance]
                        read_b_tree_node(
                            fd, node[0], datasets[node.dataset_index].ndim,
                            offset_size, base_address, file_size,
                            buffers[thread_index],
                            thread_children[thread_index],
                            thread_tasks[thread_index], error, checker)
                    if error.load() or checker.interrupted():
                        break
            if error.load():
                _raise_error(error.load())
            nodes.clear()
            for thread_index in range(active_threads):
                for i in range(thread_children[thread_index].size()):
                    nodes.push_back(thread_children[thread_index][i])
                thread_children[thread_index].clear()
    for thread_index in range(num_threads):
        for i in range(thread_tasks[thread_index].size()):
            chunk_tasks.push_back(thread_tasks[thread_index][i])


cdef void copy_chunk(
        const unsigned char* chunk,
        const ChunkedDataset& dataset,
        const unsigned long long* origin) noexcept nogil:
    # Copy the part of an N-dimensional chunk that lies within the dataset's
    # bounds, one row (i.e. slice along the last dimension) at a time
    cdef unsigned dimension, last = dataset.ndim - 1
    cdef unsigned long long row, remainder, coordinate, chunk_offset, \
        dataset_offset, chunk_stride, dataset_stride, num_rows = 1
    cdef unsigned long long[8] num_valid
    for dimension in range(dataset.ndim):
        num_valid[dimension] = \
            min(dataset.chunk_shape[dimension],
                dataset.shape[dimension] - origin[dimension])
        if dimension < last:
            num_rows *= num_valid[dimension]
    for row in range(num_rows):
        remainder = row
        chunk_offset = 0
        dataset_offset = origin[last]
        chunk_stride = dataset.chunk_shape[last]
        dataset_stride = dataset.shape[last]
        dimension = last
        while dimension > 0:
            dimension -= 1
            coordinate = remainder % num_valid[dimension]
            remainder /= num_valid[dimension]
            chunk_offset += coordinate * chunk_stride
            dataset_offset += \
                (origin[dimension] + coordinate) * dataset_stride
            chunk_stride *= dataset.chunk_shape[dimension]
            dataset_stride *= dataset.shape[dimension]
        memcpy(dataset.destination + dataset_offset * dataset.itemsize,
               chunk + chunk_offset * dataset.itemsize,
               num_valid[last] * dataset.itemsize)


cdef void read_piece(
        const int fd,
        const ReadTask& task,
        uninitialized_vector[unsigned char]& buffer,
        const unsigned long long max_read_size,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read part of an uncompressed dataset, unshuffling it and/or converting it
    # to 16-bit if necessary. If both, only read each element's first two bytes
    cdef unsigned byte_index, num_bytes = 2 \
        if task.itemsize > 1 and task.indices_itemsize > 0 else task.itemsize
    cdef unsigned long long num_elements = task.size / task.itemsize, \
        size = num_elements * num_bytes
    cdef char* target = task.destination
    if num_bytes > 1 or task.indices_itemsize > 0:
        if buffer.size() < size and not buffer.try_resize(size):
            error.exchange(-5)
            return
        target = <char*> buffer.data()
    for byte_index in range(num_bytes):
        if not pread_all(fd, target + byte_index * num_elements, num_elements,
                         task.file_offset + byte_index * task.stride,
                         max_read_size, error, checker):
            return
    if num_bytes > 1:
        unshuffle_items(buffer.data(), <unsigned char*> task.destination,
                        num_elements, num_bytes)
    elif task.indices_itemsize > 0:
        copy_cast_to(task.destination, c'u', 2, <char*> buffer.data(), c'u',
                     task.indices_itemsize, size / task.indices_itemsize, 0)


cdef void read_chunk_run(
        const int fd,
        const ChunkRun& run,
        const vector[ChunkedDataset]& datasets,
        const vector[ChunkTask]& chunk_tasks,
        const vector[unsigned]& chunk_order,
        uninitialized_vector[unsigned char]& buffer,
        uninitialized_vector[unsigned char]& chunk_buffer,
        uninitialized_vector[unsigned char]& filter_buffer,
        const unsigned long long max_read_size,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read a run of nearby chunks with a single `pread()`, then decompress them
    cdef unsigned i
    cdef bint is_contiguous
    cdef unsigned char* output
    cdef const ChunkTask* task
    cdef const ChunkedDataset* dataset

    if buffer.size() < run.size and not buffer.try_resize(run.size):
        error.exchange(-5)
        return
    if not pread_all(fd, <char*> buffer.data(), run.size, run.file_offset,
                     max_read_size, error, checker):
        return
    for i in range(run.first_chunk, run.last_chunk):
        task = &chunk_tasks[chunk_order[i]]
        dataset = &datasets[task.dataset_index]
        # Decompress directly into the dataset if the chunk maps to a
        # contiguous region of it, and otherwise into a temporary buffer
        is_contiguous = dataset.full_width and \
            not dataset.shrink_indices and \
            task.origin[0] + dataset.chunk_shape[0] <= dataset.shape[0]
        if is_contiguous:
            output = dataset.destination + task.origin[0] * (
                dataset.raw_chunk_size / dataset.chunk_shape[0])
        else:
            if chunk_buffer.size() < dataset.raw_chunk_size and \
                    not chunk_buffer.try_resize(dataset.raw_chunk_size):
                error.exchange(-5)
                return
            output = chunk_buffer.data()
        if not apply_filters(
                buffer.data() + (task.file_offset - run.file_offset),
                task.stored_size, output, dataset.raw_chunk_size,
                filter_buffer, dataset.num_filters, dataset.filter_ids,
                dataset.filter_params, task.filter_mask):
            error.exchange(-2)
            return
        if dataset.shrink_indices:
            copy_cast_to(<char*> dataset.destination + task.origin[0] * 2,
                         c'u', 2, <char*> output, c'u', dataset.itemsize,
                         min(dataset.chunk_shape[0],
                             dataset.shape[0] - task.origin[0]), 0)
        elif not is_contiguous:
            copy_chunk(output, dataset[0], task.origin)


cdef inline unsigned long long get_output_size(
        const ReadTask& task) noexcept nogil:
    # The number of bytes `task` will write to its destination
    return task.size if task.indices_itemsize == 0 else \
        task.size / task.indices_itemsize * 2


cdef inline unsigned long long get_piece_size(
        const unsigned long long size,
        const unsigned long long max_read_size,
        const unsigned num_threads) noexcept nogil:
    # Split each thread's share of `size` bytes into 16 pieces, so that all
    # threads finish at about the same time, while reading as much as possible
    # at once. Use whole megabytes, the largest request size of most file
    # systems, but at most `max_read_size` bytes.
    return min(((size / (16ULL * num_threads) >> 20) + 1) << 20, max_read_size)


cdef void read_datasets(
        const vector[int]& fds,
        vector[ReadTask]& read_tasks,
        const vector[ChunkedDataset]& chunked_datasets,
        const vector[ChunkTask]& chunk_tasks,
        const unsigned long long file_size,
        const unsigned long long max_read_size,
        const unsigned num_threads) except *:
    """
    Read contiguous datasets (`read_tasks`) and chunked ones in parallel. Split
    large contiguous reads evenly among all threads. Split everything else into
    pieces, each read by a single thread: either part of a contiguous read, or
    a run of nearby compressed chunks.
    """
    cdef int fd
    cdef unsigned i, dimension, thread_index
    cdef unsigned long long start, end, task_index, size, piece_size, \
        row_size, run_end = 0, total_size = 0
    cdef bint in_bounds, is_shuffled
    cdef const ChunkTask* task
    cdef const ChunkedDataset* dataset
    cdef ChunkRun run
    cdef ReadTask read_task
    cdef ReadTask* last_task
    cdef vector[ReadTask] large_tasks, pieces
    cdef vector[unsigned] chunk_order, runs_order
    cdef vector[unsigned long long] chunk_offsets
    cdef vector[ChunkRun] runs
    cdef vector[uninitialized_vector[unsigned char]] buffers, chunk_buffers, \
        filter_buffers
    cdef SigintChecker checker
    cdef atomic_int error
    cdef atomic_ull next_piece, next_run

    error.store(0)
    next_piece.store(0)
    next_run.store(0)
    buffers.resize(num_threads)
    chunk_buffers.resize(num_threads)
    filter_buffers.resize(num_threads)

    # Sort chunks by file offset, skipping those outside the dataset's bounds
    for i in range(chunk_tasks.size()):
        task = &chunk_tasks[i]
        dataset = &chunked_datasets[task.dataset_index]
        chunk_offsets.push_back(task.file_offset)
        in_bounds = True
        for dimension in range(dataset.ndim):
            if task.origin[dimension] >= dataset.shape[dimension]:
                in_bounds = False
        if in_bounds:
            if task.stored_size > file_size or \
                    task.file_offset > file_size - task.stored_size:
                _raise_error(-1)
            chunk_order.push_back(i)
            total_size += task.stored_size
    sort(chunk_order.begin(), chunk_order.end(),
         AddressCompare(chunk_offsets.data()))

    for i in range(read_tasks.size()):
        total_size += read_tasks[i].size
    piece_size = get_piece_size(total_size, max_read_size, num_threads)

    for i in range(chunk_order.size()):
        task = &chunk_tasks[chunk_order[i]]
        dataset = &chunked_datasets[task.dataset_index]
        end = task.file_offset + task.stored_size

        # Read chunks directly into the dataset if uncompressed, coalescing
        # those that are adjacent in both the file and the dataset. Do the same
        # for large chunks that are shuffled but not compressed.
        row_size = dataset.raw_chunk_size / dataset.chunk_shape[0]
        is_shuffled = dataset.num_filters == 1 and \
            dataset.filter_ids[0] == 2 and task.filter_mask == 0 and \
            row_size % dataset.filter_params[0] == 0 and \
            (not dataset.shrink_indices or
             dataset.filter_params[0] == dataset.itemsize) and \
            task.stored_size > piece_size
        if (dataset.num_filters == 0 or is_shuffled) and \
                dataset.full_width and \
                task.stored_size == dataset.raw_chunk_size:
            read_task.destination = \
                <char*> dataset.destination + task.origin[0] * (
                    2 if dataset.shrink_indices else row_size)
            read_task.file_offset = task.file_offset
            read_task.size = row_size * min(
                dataset.chunk_shape[0], dataset.shape[0] - task.origin[0])
            read_task.itemsize = dataset.filter_params[0] if is_shuffled else 1
            read_task.stride = task.stored_size / read_task.itemsize
            read_task.indices_itemsize = \
                dataset.itemsize if dataset.shrink_indices else 0
            if not (is_shuffled or read_tasks.empty()):
                last_task = &read_tasks.back()
                if last_task.itemsize == 1 and read_task.file_offset == \
                        last_task.file_offset + last_task.size and \
                        read_task.indices_itemsize == \
                        last_task.indices_itemsize and \
                        read_task.destination == last_task.destination + \
                        get_output_size(last_task[0]):
                    last_task.size += read_task.size
                    continue
            read_tasks.push_back(read_task)
            continue

        # Coalesce compressed chunks less than 64 KB apart into runs
        if runs.empty() or task.file_offset > run_end + 65_536 or \
                end > runs.back().file_offset + piece_size:
            run.first_chunk = runs_order.size()
            run.file_offset = task.file_offset
            runs.push_back(run)
            run_end = 0
        runs_order.push_back(chunk_order[i])
        run_end = max(run_end, end)
        runs.back().last_chunk = runs_order.size()
        runs.back().size = run_end - runs.back().file_offset

    for i in range(read_tasks.size()):
        read_task = read_tasks[i]
        size = read_task.size
        if read_task.itemsize == 1 and read_task.indices_itemsize == 0 and \
                size >= num_threads * piece_size:
            large_tasks.push_back(read_task)
            continue
        while size > 0:
            read_task.size = min(size, read_task.itemsize * max(
                piece_size / read_task.itemsize, 1ULL))
            pieces.push_back(read_task)
            size -= read_task.size
            read_task.destination += get_output_size(read_task)
            read_task.file_offset += read_task.size / read_task.itemsize

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        fd = fds[thread_index % fds.size()]
        for i in range(large_tasks.size()):
            start = thread_index * large_tasks[i].size / num_threads
            end = (thread_index + 1) * large_tasks[i].size / num_threads
            if not pread_all(fd, large_tasks[i].destination + start,
                             end - start, large_tasks[i].file_offset + start,
                             max_read_size, error, checker):
                break

        while not (error.load() or checker.interrupted()):
            task_index = next_piece.fetch_add(1)
            if task_index >= pieces.size():
                break
            read_piece(fd, pieces[task_index], buffers[thread_index],
                       max_read_size, error, checker)

        while not (error.load() or checker.interrupted()):
            task_index = next_run.fetch_add(1)
            if task_index >= runs.size():
                break
            read_chunk_run(fd, runs[task_index], chunked_datasets,
                           chunk_tasks, runs_order, buffers[thread_index],
                           chunk_buffers[thread_index],
                           filter_buffers[thread_index], max_read_size, error,
                           checker)

    if error.load():
        _raise_error(error.load())


cdef bint find_string_runs(
        const unsigned char* references,
        const unsigned dataset_index,
        const unsigned long long start,
        const unsigned long long end,
        const unsigned offset_size,
        uninitialized_vector[StringRun]& runs) noexcept nogil:
    # Append all runs of consecutive strings stored in the same global heap
    # collection to `runs`. Returns False if out of memory.
    cdef unsigned long long i, address, previous_address = 0
    cdef StringRun run
    run.dataset_index = dataset_index
    run.end = end
    for i in range(start, end):
        address = read_uint(references + i * (8 + offset_size) + 4,
                            offset_size)
        if address == previous_address:
            continue
        if previous_address != 0:
            runs.back().end = i
        if address != 0:
            if runs.size() == runs.capacity() and \
                    not runs.try_reserve(max(2 * runs.capacity(), 256ULL)):
                return False
            run.collection_address = address
            run.start = i
            runs.push_back(run)
        previous_address = address
    return True


cdef void read_heap_collections(
        const int fd,
        const vector[unsigned long long]& collection_offsets,
        const vector[unsigned]& collection_runs,
        const vector[unsigned]& run_order,
        const vector[StringRun]& runs,
        const vector[const unsigned char*]& references,
        const vector[long long*]& offsets,
        vector[uninitialized_vector[const unsigned char*]]& strings,
        vector[uninitialized_vector[unsigned char]]& buffers,
        unsigned collection_index,
        const unsigned last_collection,
        const unsigned offset_size,
        const unsigned length_size,
        const unsigned long long file_size,
        const unsigned long long max_read_size,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read the global heap collections from `collection_index` up to
    # `last_collection`. For each string `i` in each dataset, store its length
    # in `offsets[dataset_index][i + 1]` and its address in memory in
    # `strings[dataset_index][i]`.
    cdef unsigned i, dataset_index, object_index, \
        reference_size = 8 + offset_size, \
        header_size = (8 + length_size + 7) & ~7U
    cdef unsigned long long start, end, position, length, string_index, \
        collection_size = 0
    cdef const unsigned char* collection
    cdef const unsigned char* string
    # The address in memory of each object in the collection. Objects not in
    # the collection point to outside it, since they are from a different one.
    cdef vector[const unsigned char*] objects
    objects.resize(65536)

    while collection_index < last_collection:
        # Read all the collections at once. They are usually at most 64 KB; if
        # larger, the loop below sets `collection_size` to the correct size and
        # we try again.
        start = collection_offsets[collection_index]
        if start >= file_size or file_size - start < header_size:
            error.exchange(-3)
            return
        end = min(max(start + collection_size,
                      collection_offsets[last_collection - 1] + 65_536),
                  file_size)
        if not buffers[collection_index].try_resize(end - start):
            error.exchange(-5)
            return
        collection = buffers[collection_index].data()
        if not pread_all(fd, <char*> collection, end - start, start,
                         max_read_size, error, checker):
            return

        while collection_index < last_collection and \
                collection_offsets[collection_index] + header_size <= end:
            collection += collection_offsets[collection_index] - start
            start = collection_offsets[collection_index]
            collection_size = read_uint(collection + 8, length_size)
            if memcmp(collection, b'GCOL', 4) != 0 or \
                    collection_size > file_size - start:
                error.exchange(-3)
                return
            if collection_size > end - start:
                break

            # Get each object's address
            position = header_size
            while position + header_size <= collection_size:
                object_index = read_uint(collection + position, 2)
                length = read_uint(collection + position + 8, length_size)
                position += header_size
                if object_index == 0 or length > collection_size - position:
                    break
                objects[object_index] = collection + position
                position += (length + 7) & ~7ULL

            # Look up each string
            for i in range(collection_runs[collection_index],
                           collection_runs[collection_index + 1]):
                dataset_index = runs[run_order[i]].dataset_index
                for string_index in range(runs[run_order[i]].start,
                                          runs[run_order[i]].end):
                    object_index = read_uint(
                        references[dataset_index] + 4 + offset_size +
                        string_index * reference_size, 4)
                    if object_index == 0:
                        continue
                    if object_index >= 65536 or \
                            objects[object_index] <= collection or \
                            objects[object_index] > \
                            collection + collection_size:
                        error.exchange(-3)
                        return
                    string = objects[object_index]
                    length = read_uint(string - header_size + 8, length_size)
                    if length > 0 and string[length - 1] == 0:
                        length -= 1
                    strings[dataset_index][string_index] = string
                    offsets[dataset_index][string_index + 1] = length
            collection_index += 1
            collection_size = 0


cdef list read_strings(
        const vector[int]& fds,
        list reference_arrays,
        const unsigned offset_size,
        const unsigned length_size,
        const unsigned long long base_address,
        const unsigned long long file_size,
        const unsigned long long max_read_size,
        const unsigned num_threads):
    """
    Read datasets of variable-length strings, given each dataset's references
    to its strings. A reference is the string's length (4 bytes), the address
    of the global heap collection it is stored in, and its index within the
    collection (4 bytes).

    Returns:
        A list of String Series, one per dataset.
    """
    cdef int fd
    cdef unsigned i, dataset_index, thread_index, \
        num_datasets = len(reference_arrays)
    cdef unsigned long long j, start, end, piece_size
    cdef np.ndarray array
    cdef list offsets_arrays = [], data_arrays = []
    cdef vector[const unsigned char*] references
    cdef vector[unsigned long long] num_strings, run_addresses, \
        collection_offsets
    cdef vector[unsigned] run_order, collection_runs, pieces
    cdef vector[long long*] offsets
    cdef vector[unsigned char*] data
    cdef vector[StringRun] runs
    cdef vector[uninitialized_vector[StringRun]] thread_runs
    cdef vector[uninitialized_vector[const unsigned char*]] strings
    cdef vector[uninitialized_vector[unsigned char]] buffers
    cdef SigintChecker checker
    cdef atomic_int error
    cdef atomic_ull next_piece

    error.store(0)
    next_piece.store(0)
    strings.resize(num_datasets)
    for dataset_index in range(num_datasets):
        array = reference_arrays[dataset_index]
        references.push_back(<const unsigned char*> np.PyArray_DATA(array))
        num_strings.push_back(array.size)
        strings[dataset_index].resize(array.size)
        array = numa_zeros(array.size + 1, np.int64, num_threads=num_threads)
        offsets.push_back(<long long*> np.PyArray_DATA(array))
        offsets_arrays.append(array)

    # Find runs of consecutive strings stored in the same collection. There are
    # far fewer runs than strings, since strings are usually stored in order.
    thread_runs.resize(num_threads)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        for dataset_index in range(num_datasets):
            if not find_string_runs(
                    references[dataset_index], dataset_index,
                    thread_index * num_strings[dataset_index] / num_threads,
                    (thread_index + 1) * num_strings[dataset_index] /
                    num_threads, offset_size, thread_runs[thread_index]):
                error.exchange(-5)
                break
    if error.load():
        _raise_error(error.load())

    # Group runs by collection, across all datasets
    for thread_index in range(num_threads):
        for i in range(thread_runs[thread_index].size()):
            run_order.push_back(runs.size())
            runs.push_back(thread_runs[thread_index][i])
            run_addresses.push_back(runs.back().collection_address)
    sort(run_order.begin(), run_order.end(),
         AddressCompare(run_addresses.data()))
    for i in range(runs.size()):
        if i == 0 or run_addresses[run_order[i]] != \
                run_addresses[run_order[i - 1]]:
            collection_offsets.push_back(
                base_address + run_addresses[run_order[i]])
            collection_runs.push_back(i)
    collection_runs.push_back(runs.size())
    buffers.resize(collection_offsets.size())

    # Coalesce nearby collections into pieces
    piece_size = get_piece_size(collection_offsets.size() * 65_536ULL,
                                max_read_size, num_threads)
    for i in range(collection_offsets.size()):
        if i == 0 or \
                collection_offsets[i] > collection_offsets[i - 1] + 65_536 or \
                collection_offsets[i] + 65_536 > \
                collection_offsets[pieces.back()] + piece_size:
            pieces.push_back(i)
    pieces.push_back(collection_offsets.size())

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        fd = fds[thread_index % fds.size()]
        while not (error.load() or checker.interrupted()):
            start = next_piece.fetch_add(1)
            if start + 1 >= pieces.size():
                break
            read_heap_collections(
                fd, collection_offsets, collection_runs, run_order, runs,
                references, offsets, strings, buffers, pieces[start],
                pieces[start + 1], offset_size, length_size, file_size,
                max_read_size, error, checker)
    if error.load():
        _raise_error(error.load())

    # Cumulatively sum string lengths to get offsets, then concatenate strings
    for dataset_index in range(num_datasets):
        for j in range(num_strings[dataset_index]):
            offsets[dataset_index][j + 1] += offsets[dataset_index][j]
        array = numa_zeros(
            offsets[dataset_index][num_strings[dataset_index]], np.uint8,
            num_threads=num_threads)
        data.push_back(<unsigned char*> np.PyArray_DATA(array))
        data_arrays.append(array)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        for dataset_index in range(num_datasets):
            start = thread_index * num_strings[dataset_index] / num_threads
            end = (thread_index + 1) * num_strings[dataset_index] / num_threads
            for j in range(start, end):
                if offsets[dataset_index][j + 1] > offsets[dataset_index][j]:
                    memcpy(data[dataset_index] + offsets[dataset_index][j],
                           strings[dataset_index][j],
                           offsets[dataset_index][j + 1] -
                           offsets[dataset_index][j])

    return [pl.from_arrow(_ArrowArray(
                b'U', [None, offsets_arrays[dataset_index],
                       data_arrays[dataset_index]],
                num_strings[dataset_index]))
            for dataset_index in range(num_datasets)]


###############################################################################
# Metadata parsing
###############################################################################

cdef class HDF5Empty:
    """An HDF5 dataset or attribute with no data (like `h5py.Empty`)."""
    cdef public object dtype

    def __cinit__(self, dtype='f'):
        self.dtype = np.dtype(dtype)


cdef class HDF5ObjectReference:
    """A reference to an HDF5 object, i.e. a group or dataset."""
    cdef unsigned long long address

    def __cinit__(self, const unsigned long long address):
        self.address = address


cdef unsigned long long _get_uint(
        bytes buffer,
        const unsigned long long position,
        const unsigned num_bytes) except? 0:
    """Read a little-endian unsigned integer at `position` in `buffer`."""
    if num_bytes > 8 or position + num_bytes > <unsigned long long> \
            len(buffer):
        error_message = 'corrupted HDF5 metadata'
        raise ValueError(error_message)
    return read_uint(<const unsigned char*> buffer + position, num_bytes)


cdef str _get_string(bytes buffer, const unsigned long long position):
    """Decode the null-terminated UTF-8 string at `position` in `buffer`."""
    return buffer[position:buffer.index(0, position)].decode(errors='replace')


cdef tuple _parse_datatype(bytes buffer, unsigned long long position=0):
    """
    Parse a datatype message.

    Returns:
        A length-3 tuple of the NumPy data type; the kind of data, for data
        that needs special handling (`'string'` for variable-length strings,
        `'null_terminated'`, `'null_padded'` or `'space_padded'` for
        fixed-length strings, and `'reference'` for object references) or
        otherwise `None`; and the position of the end of the message.
    """
    cdef unsigned i, num_members, class_and_version = \
        _get_uint(buffer, position, 1), datatype_class = \
        class_and_version & 15, version = class_and_version >> 4, \
        flags = _get_uint(buffer, position + 1, 3), \
        size = _get_uint(buffer, position + 4, 4)
    kind = None
    position += 8
    if datatype_class == 0 or datatype_class == 4:  # integer or bit field
        dtype = f'{">" if flags & 1 else "<"}' \
                f'{"i" if datatype_class == 0 and flags & 8 else "u"}{size}' \
            if size in (1, 2, 4, 8) else f'V{size}'
        position += 4
    elif datatype_class == 1:  # floating-point
        dtype = f'{">" if flags & 1 else "<"}f{size}' if size in (2, 4, 8) \
            else f'V{size}'
        position += 12
    elif datatype_class == 3:  # fixed-length string
        dtype = f'S{size}'
        kind = ('null_terminated', 'null_padded', 'space_padded')[
            min(flags & 15, 2)]
    elif datatype_class == 5:  # opaque
        dtype = f'V{size}'
        position += flags & 255
    elif datatype_class == 6:  # compound
        dtype = {'names': [], 'formats': [], 'offsets': [], 'itemsize': size}
        for i in range(flags & 65535):
            name = _get_string(buffer, position)
            num_bytes = buffer.index(0, position) - position + 1
            if version < 3:
                position += (num_bytes + 7) & ~7
                offset = _get_uint(buffer, position, 4)
                position += 32 if version == 1 else 4
            else:
                position += num_bytes
                num_bytes = (size.bit_length() + 7) // 8
                offset = _get_uint(buffer, position, num_bytes)
                position += num_bytes
            member_dtype, _, position = _parse_datatype(buffer, position)
            dtype['names'].append(name)
            dtype['formats'].append(member_dtype)
            dtype['offsets'].append(offset)
    elif datatype_class == 7:  # reference
        dtype = f'V{size}'
        kind = 'reference'
    elif datatype_class == 8:  # enumerated
        num_members = flags & 65535
        dtype, _, position = _parse_datatype(buffer, position)
        names = []
        for i in range(num_members):
            names.append(_get_string(buffer, position))
            num_bytes = buffer.index(0, position) - position + 1
            position += num_bytes if version >= 3 else (num_bytes + 7) & ~7
        # h5py stores Booleans as enums
        if size == 1 and names == ['FALSE', 'TRUE'] and \
                _get_uint(buffer, position, 2) == 256:
            dtype = np.bool_
        position += num_members * size
    elif datatype_class == 9 and flags & 15 == 1:  # variable-length string
        dtype = object
        kind = 'string'
        _, _, position = _parse_datatype(buffer, position)
    elif datatype_class == 10:  # array
        num_dimensions = _get_uint(buffer, position, 1)
        position += 1 if version >= 3 else 4
        shape = struct.unpack_from(f'<{num_dimensions}I', buffer, position)
        position += num_dimensions * (4 if version >= 3 else 8)
        dtype, _, position = _parse_datatype(buffer, position)
        dtype = (dtype, shape)
    else:
        type_name = {2: 'time', 9: 'variable-length'}.get(
            datatype_class, f'class {datatype_class}')
        error_message = f'unsupported HDF5 datatype: {type_name}'
        raise NotImplementedError(error_message)
    return np.dtype(dtype), kind, position


cdef tuple _parse_dataspace(bytes buffer, const unsigned length_size):
    """
    Parse a dataspace message.

    Returns:
        A length-2 tuple of the shape and maximum shape, which are both `None`
        for null dataspaces.
    """
    cdef unsigned version = _get_uint(buffer, 0, 1), \
        num_dimensions = _get_uint(buffer, 1, 1), \
        has_maximum = _get_uint(buffer, 2, 1) & 1, \
        position = 8 if version == 1 else 4
    if version not in (1, 2):
        error_message = f'unsupported HDF5 dataspace version {version}'
        raise NotImplementedError(error_message)
    if version == 2 and _get_uint(buffer, 3, 1) == 2:
        return None, None
    sizes = tuple([_get_uint(buffer, position + i * length_size, length_size)
                   for i in range(num_dimensions * (1 + has_maximum))])
    return sizes[:num_dimensions], sizes[num_dimensions * has_maximum:]


cdef list _parse_filters(bytes buffer):
    """
    Parse a filter pipeline message.

    Returns:
        A list of `(filter_id, parameters)` tuples.
    """
    cdef unsigned i, filter_id, name_size, num_parameters, \
        version = _get_uint(buffer, 0, 1), position = 8 if version == 1 else 2
    filters = []
    for i in range(_get_uint(buffer, 1, 1)):
        filter_id = _get_uint(buffer, position, 2)
        position += 2
        name_size = 0
        if version == 1 or filter_id >= 256:
            name_size = _get_uint(buffer, position, 2)
            position += 2
        num_parameters = _get_uint(buffer, position + 2, 2)
        position += 4
        if filter_id not in (1, 2, 3, 32000):
            name = f' ({_get_string(buffer, position)})' if name_size else ''
            error_message = (
                f'unsupported HDF5 compression filter {filter_id}{name}; '
                f'supported filters are deflate (1), shuffle (2), fletcher32 '
                f'(3), and lzf (32000)')
            raise NotImplementedError(error_message)
        position += (name_size + 7) & ~7U if version == 1 else name_size
        filters.append((filter_id, struct.unpack_from(
            f'<{num_parameters}I', buffer, position)))
        position += 4 * num_parameters
        if version == 1 and num_parameters & 1:
            position += 4
    return filters


cdef class _HDF5Reader(_ParallelFile):
    """Parses the metadata of an HDF5 file that is open for reading."""
    cdef int fd
    cdef unsigned offset_size, length_size
    cdef unsigned long long file_size, base_address, root_address, \
        undefined_address
    cdef dict header_cache, link_cache, attribute_cache, dataset_cache, \
        collection_cache
    cdef SigintChecker checker

    def __cinit__(self, str filename):
        cdef unsigned version
        cdef unsigned long long superblock_address = 0, position
        self.filename = filename
        # Use a buffered file descriptor for metadata, and lazily opened
        # O_DIRECT ones (if supported) for data
        self.fd = os.open(filename, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
        self.access_mode = os.O_RDONLY
        self.find_nfs_limits()
        self.file_size = os.fstat(self.fd).st_size
        self.base_address = 0
        self.header_cache = {}
        self.link_cache = {}
        self.attribute_cache = {}
        self.dataset_cache = {}
        self.collection_cache = {}
        self.checker = SigintChecker()

        # The superblock may be preceded by a user block of 512, 1024, 2048...
        # bytes
        while superblock_address + 48 <= self.file_size and self.read_at(
                superblock_address, 8) != b'\x89HDF\r\n\x1a\n':
            superblock_address = max(512ULL, 2 * superblock_address)
        if superblock_address + 48 > self.file_size:
            self.close()
            error_message = f'{filename!r} is not a valid HDF5 file'
            raise OSError(error_message)
        superblock = self.read_at(
            superblock_address,
            min(100ULL, self.file_size - superblock_address))
        version = superblock[8]
        if version > 3:
            self.close()
            error_message = f'unsupported HDF5 superblock version {version}'
            raise NotImplementedError(error_message)
        self.offset_size = superblock[9 if version >= 2 else 13]
        self.length_size = superblock[10 if version >= 2 else 14]
        if self.offset_size not in (2, 4, 8) or \
                self.length_size not in (2, 4, 8):
            self.close()
            error_message = f'{filename!r} has a corrupted HDF5 superblock'
            raise ValueError(error_message)
        self.undefined_address = ~0ULL >> (64 - 8 * self.offset_size)
        position = 12 if version >= 2 else 28 if version == 1 else 24
        self.base_address = self.get_address(superblock, position)
        self.root_address = self.get_address(
            superblock,
            position + (3 if version >= 2 else 5) * self.offset_size)

    def close(self):
        self.close_direct()
        if self.fd != -1:
            os.close(self.fd)
            self.fd = -1

    cdef bytes read_at(self,
                       const unsigned long long address,
                       const unsigned long long size,
                       bytes signature=b''):
        """
        Read `size` bytes at `address`, checking that they start with
        `signature`.
        """
        cdef unsigned long long file_offset = self.base_address + address
        cdef atomic_int error
        cdef bytes buffer
        if file_offset > self.file_size or \
                size > self.file_size - file_offset:
            _raise_error(-1)
        buffer = PyBytes_FromStringAndSize(NULL, size)
        error.store(0)
        pread_all(self.fd, buffer, size, file_offset, 33_554_432, error,
                  self.checker)
        if error.load():
            _raise_error(error.load())
        if not buffer.startswith(signature):
            error_message = (
                f'corrupted HDF5 metadata: expected {signature.decode()!r} at '
                f'address {address:#x}')
            raise ValueError(error_message)
        return buffer

    cdef unsigned long long get_address(
            self,
            bytes buffer,
            const unsigned long long position) except? 0:
        return _get_uint(buffer, position, self.offset_size)

    cdef unsigned long long get_length(
            self,
            bytes buffer,
            const unsigned long long position) except? 0:
        return _get_uint(buffer, position, self.length_size)

    cdef list read_object_header(self, const unsigned long long address):
        """
        Get a list of `(message_type, message)` tuples for each message in the
        object header at `address`.
        """
        cdef unsigned flags, num_bytes, message_type, message_size, \
            prefix_size = 8
        cdef unsigned long long position = 16, header_size
        cdef bint is_v2
        cdef bytes block, message
        cdef list blocks, messages
        if address in self.header_cache:
            return self.header_cache[address]
        # Almost all headers fit in 4 KB
        block = self.read_at(address, min(
            4096ULL, self.file_size - self.base_address - address))
        is_v2 = block.startswith(b'OHDR')
        if is_v2:
            flags = _get_uint(block, 5, 1)
            position = 6 + (16 if flags & 32 else 0) + (4 if flags & 16 else 0)
            num_bytes = 1 << (flags & 3)
            header_size = _get_uint(block, position, num_bytes)
            position += num_bytes
            prefix_size = 6 if flags & 4 else 4
        elif block.startswith(b'\x01'):
            header_size = _get_uint(block, 8, 4)
        else:
            error_message = f'invalid HDF5 object header at {address:#x}'
            raise ValueError(error_message)
        if position + header_size > <unsigned long long> len(block):
            block = self.read_at(address, position + header_size)

        messages = []
        blocks = [block[position:position + header_size]]
        for block in blocks:
            position = 0
            while position + prefix_size <= <unsigned long long> len(block):
                message_type = _get_uint(block, position, 1 if is_v2 else 2)
                position += 1 if is_v2 else 2
                message_size = _get_uint(block, position, 2)
                flags = _get_uint(block, position + 2, 1)
                position += prefix_size - (1 if is_v2 else 2)
                message = block[position:position + message_size]
                position += message_size
                if message_type == 0x10:  # the header continues elsewhere
                    block_address = self.get_address(message, 0)
                    block_size = self.get_length(message, self.offset_size)
                    # Version 2 blocks have a signature and checksum
                    blocks.append(
                        self.read_at(block_address, block_size, b'OCHK')[
                            4:block_size - 4]
                        if is_v2 else self.read_at(block_address, block_size))
                elif message_type != 0:
                    if flags & 2:
                        message = self.read_shared_message(
                            message_type, message)
                    messages.append((message_type, message))
        self.header_cache[address] = messages
        return messages

    cdef bytes read_shared_message(self,
                                   const unsigned message_type,
                                   bytes pointer):
        """
        Read a message, usually a named datatype, stored in another object's
        header.
        """
        cdef unsigned version = _get_uint(pointer, 0, 1)
        if version == 3 and _get_uint(pointer, 1, 1) != 2:
            error_message = \
                'HDF5 files with shared message tables are not supported'
            raise NotImplementedError(error_message)
        address = self.get_address(pointer, 8 if version == 1 else 2)
        for other_message_type, message in self.read_object_header(address):
            if other_message_type == message_type:
                return message
        error_message = f'missing shared HDF5 message at {address:#x}'
        raise ValueError(error_message)

    cdef list read_v2_b_tree(self, const unsigned long long address):
        """Get a list of all records in a version 2 B-tree."""
        cdef unsigned i, level, record_size, num_records, pointer_size, \
            position
        header = self.read_at(
            address, 18 + self.offset_size, b'BTHD')
        node_size = _get_uint(header, 6, 4)
        record_size = _get_uint(header, 10, 2)
        nodes = [(self.get_address(header, 16),
                  _get_uint(header, 16 + self.offset_size, 2))]
        records = []
        if nodes[0][0] == self.undefined_address:
            return records

        # Child pointers contain the number of records in the child and, above
        # the lowest internal level, in all its descendants. The number of
        # bytes used for each depends on the most records there could be.
        num_records_sizes = [0]
        pointer_sizes = [0]
        max_records = max_total_records = (node_size - 10) // record_size
        for level in range(1, _get_uint(header, 12, 2) + 1):
            num_records_sizes.append((max_records.bit_length() + 7) // 8)
            pointer_sizes.append(
                self.offset_size + num_records_sizes[level] +
                ((max_total_records.bit_length() + 7) // 8 if level > 1
                 else 0))
            max_records = (node_size - 10 - pointer_sizes[level]) // \
                (record_size + pointer_sizes[level])
            max_total_records = \
                (max_records + 1) * max_total_records + max_records

        for level in range(len(pointer_sizes) - 1, -1, -1):
            children = []
            pointer_size = pointer_sizes[level]
            for node_address, num_records in nodes:
                node = self.read_at(
                    node_address, 6 + num_records * record_size +
                    (num_records + 1) * pointer_size,
                    b'BTIN' if level > 0 else b'BTLF')
                for i in range(num_records):
                    position = 6 + i * record_size
                    records.append(node[position:position + record_size])
                for i in range(num_records + 1 if level > 0 else 0):
                    position = 6 + num_records * record_size + i * pointer_size
                    children.append((
                        self.get_address(node, position),
                        _get_uint(node, position + self.offset_size,
                                  num_records_sizes[level])))
            nodes = children
        return records

    cdef list read_dense_messages(self,
                                  bytes info_message,
                                  const unsigned position,
                                  const unsigned id_position):
        """
        Read messages from "dense storage", used for groups with many links and
        objects with many or large attributes. The messages are stored in a
        "fractal heap", with their heap IDs stored in a version 2 B-tree.

        Args:
            info_message: the message describing the dense storage
            position: the position of the heap's address in `info_message`,
                      followed by the B-tree's address
            id_position: the position of the heap ID in each B-tree record

        Returns:
            A list of the messages.
        """
        cdef unsigned id_size, table_width, num_rows, max_direct_rows, \
            offset_bytes, length_bytes, row, column, heap_position, \
            id_type
        cdef unsigned long long starting_block_size, max_direct_size, \
            block_size, offset, length, block_address
        heap_address = self.get_address(info_message, position)
        if heap_address == self.undefined_address:
            return []
        heap = self.read_at(
            heap_address, 22 + 12 * self.length_size + 3 * self.offset_size,
            b'FRHP')
        id_size = _get_uint(heap, 5, 2)
        if _get_uint(heap, 7, 2) != 0:
            error_message = \
                'HDF5 files with compressed groups are not supported'
            raise NotImplementedError(error_message)
        heap_position = 14 + self.length_size
        huge_b_tree_address = self.get_address(heap, heap_position)
        heap_position += 2 * self.offset_size + 9 * self.length_size
        table_width = _get_uint(heap, heap_position, 2)
        starting_block_size = self.get_length(heap, heap_position + 2)
        max_direct_size = \
            self.get_length(heap, heap_position + 2 + self.length_size)
        heap_position += 2 + 2 * self.length_size
        offset_bytes = (_get_uint(heap, heap_position, 2) + 7) / 8
        length_bytes = (min(max_direct_size, _get_uint(heap, 10, 4))
                        .bit_length() + 7) // 8
        max_direct_rows = max_direct_size.bit_length() - \
            starting_block_size.bit_length() + 2
        root_address = self.get_address(heap, heap_position + 4)
        root_num_rows = _get_uint(heap, heap_position + 4 + self.offset_size,
                                  2)
        messages = []
        huge_objects = None
        for record in self.read_v2_b_tree(
                self.get_address(info_message, position + self.offset_size)):
            heap_id = record[id_position:id_position + id_size]
            id_type = (heap_id[0] >> 4) & 3
            if id_type == 0:  # a "managed" object, in one of the heap's blocks
                offset = _get_uint(heap_id, 1, offset_bytes)
                length = _get_uint(heap_id, 1 + offset_bytes, length_bytes)
                block_address = root_address
                num_rows = root_num_rows
                # "Indirect" blocks are tables of pointers to child blocks.
                # Each row's blocks are twice as large as the previous row's,
                # except that the first two rows' blocks are the same size.
                # Blocks past the first `max_direct_rows` are also indirect.
                while num_rows > 0:
                    row = (offset // (starting_block_size * table_width))\
                        .bit_length()
                    block_size = starting_block_size << max(row, 1) - 1
                    if row > 0:
                        offset -= block_size * table_width
                    column = offset // block_size
                    offset -= column * block_size
                    block_address = self.get_address(self.read_at(
                        block_address + 5 + self.offset_size + offset_bytes +
                        (row * table_width + column) * self.offset_size,
                        self.offset_size), 0)
                    num_rows = 0 if row < max_direct_rows else \
                        (block_size // (starting_block_size * table_width))\
                        .bit_length()
                messages.append(self.read_at(block_address + offset, length))
            elif id_type == 2:  # a "tiny" object, stored in the heap ID itself
                messages.append(
                    heap_id[1:2 + (heap_id[0] & 15)] if id_size <= 18 else
                    heap_id[2:3 + ((heap_id[0] & 15) << 8 | heap_id[1])])
            elif id_size > self.offset_size + self.length_size:
                # A "huge" object, where the heap ID contains its address
                messages.append(self.read_at(
                    self.get_address(heap_id, 1),
                    self.get_length(heap_id, 1 + self.offset_size)))
            else:
                # A "huge" object, where the heap ID is a key into a B-tree
                if huge_objects is None:
                    huge_objects = {
                        self.get_length(
                            huge_record, self.offset_size + self.length_size):
                        huge_record for huge_record in
                        self.read_v2_b_tree(huge_b_tree_address)}
                huge_record = huge_objects[_get_uint(
                    heap_id, 1, min(id_size - 1, self.length_size))]
                messages.append(self.read_at(
                    self.get_address(huge_record, 0),
                    self.get_length(huge_record, self.offset_size)))
        return messages

    cdef dict read_links(self, const unsigned long long address):
        """
        Get a dictionary of the links in the group at `address`, sorted by
        name. Each link is either an address (for hard links) or a path (for
        soft links). External links are ignored.
        """
        cdef unsigned long long entry_size, position
        cdef unsigned i, flags, num_entries, num_bytes
        if address in self.link_cache:
            return self.link_cache[address]
        links = {}
        link_messages = []
        nodes = []
        for message_type, message in self.read_object_header(address):
            if message_type == 0x11:  # links are in a symbol table
                nodes.append(self.get_address(message, 0))
                heap_header = self.read_at(
                    self.get_address(message, self.offset_size),
                    8 + 2 * self.length_size + self.offset_size, b'HEAP')
                names = self.read_at(
                    self.get_address(heap_header, 8 + 2 * self.length_size),
                    self.get_length(heap_header, 8))
            elif message_type == 0x02:  # links are in dense storage
                link_messages += self.read_dense_messages(
                    message, 10 if message[1] & 1 else 2, 4)
            elif message_type == 0x06:
                link_messages.append(message)

        # Symbol tables consist of a version 1 B-tree with symbol table nodes,
        # which contain links, as leaves
        for node_address in nodes:
            header = self.read_at(node_address, 8)
            num_entries = _get_uint(header, 6, 2)
            if header.startswith(b'TREE'):
                position = 8 + 2 * self.offset_size
                entry_size = self.length_size + self.offset_size
                node = self.read_at(node_address,
                                    position + num_entries * entry_size)
                for i in range(num_entries):
                    nodes.append(self.get_address(
                        node, position + i * entry_size + self.length_size))
                continue
            entry_size = 2 * self.offset_size + 24
            node = self.read_at(node_address, 8 + num_entries * entry_size,
                                b'SNOD')
            for i in range(num_entries):
                position = 8 + i * entry_size
                name = _get_string(names, self.get_address(node, position))
                position += 2 * self.offset_size
                links[name] = \
                    _get_string(names, _get_uint(node, position + 8, 4)) \
                    if _get_uint(node, position, 4) == 2 else \
                    self.get_address(node, position - self.offset_size)

        for message in link_messages:
            flags = _get_uint(message, 1, 1)
            position = 2
            link_type = 0
            if flags & 8:
                link_type = _get_uint(message, position, 1)
                position += 1
            position += (8 if flags & 4 else 0) + (1 if flags & 16 else 0)
            num_bytes = 1 << (flags & 3)
            name_size = _get_uint(message, position, num_bytes)
            position += num_bytes
            name = message[position:position + name_size].decode(
                errors='replace')
            position += name_size
            if link_type == 0:
                links[name] = self.get_address(message, position)
            elif link_type == 1:
                num_bytes = _get_uint(message, position, 2)
                links[name] = message[
                    position + 2:position + 2 + num_bytes].decode(
                    errors='replace')
        self.link_cache[address] = links = dict(sorted(links.items()))
        # Prefetch the header of each object in the group
        for link in list(links.values())[:self.max_requests]:
            if not isinstance(link, str):
                prefetch(self.fd, self.base_address + link, 4096)
        return links

    cdef list read_heap_strings(self,
                                bytes references,
                                const unsigned long long count):
        """Read `count` variable-length strings, given references to them."""
        cdef unsigned object_index, \
            header_size = (8 + self.length_size + 7) & ~7U
        cdef unsigned long long i, position, size
        strings = []
        for i in range(count):
            position = i * (8 + self.offset_size) + 4
            address = self.get_address(references, position)
            object_index = \
                _get_uint(references, position + self.offset_size, 4)
            if address == 0 or object_index == 0:
                strings.append('')
                continue
            if address not in self.collection_cache:
                collection = self.read_at(address, self.get_length(
                    self.read_at(address, header_size, b'GCOL'), 8))
                self.collection_cache[address] = objects = {}
                position = header_size
                while position + header_size <= <unsigned long long> \
                        len(collection):
                    size = self.get_length(collection, position + 8)
                    objects[_get_uint(collection, position, 2)] = \
                        (collection, position + header_size, size)
                    position += header_size + ((size + 7) & ~7ULL)
            collection, position, size = \
                self.collection_cache[address][object_index]
            strings.append(collection[position:position + size]
                           .removesuffix(b'\0').decode(errors='replace'))
        return strings

    cdef dict read_attributes(self, const unsigned long long address):
        """Get a dictionary of the attributes of the object at `address`."""
        cdef unsigned long long position, count
        cdef unsigned version, name_size, datatype_size, dataspace_size, \
            padding
        if address in self.attribute_cache:
            return self.attribute_cache[address]
        messages = []
        for message_type, message in self.read_object_header(address):
            if message_type == 0x15:  # attributes are in dense storage
                messages += self.read_dense_messages(
                    message, 4 if message[1] & 1 else 2, 0)
            elif message_type == 0x0C:
                messages.append(message)

        attributes = {}
        for message in messages:
            version = _get_uint(message, 0, 1)
            padding = 7 if version == 1 else 0
            name_size = (_get_uint(message, 2, 2) + padding) & ~padding
            datatype_size = (_get_uint(message, 4, 2) + padding) & ~padding
            dataspace_size = (_get_uint(message, 6, 2) + padding) & ~padding
            position = 9 if version == 3 else 8
            name = _get_string(message, position)
            position += name_size
            datatype = message[position:position + datatype_size]
            if version > 1 and message[1] & 1:
                datatype = self.read_shared_message(0x03, datatype)
            dtype, kind, _ = _parse_datatype(datatype)
            position += datatype_size
            shape, _ = _parse_dataspace(
                message[position:position + dataspace_size], self.length_size)
            data = message[position + dataspace_size:]
            if shape is None:
                attributes[name] = HDF5Empty(dtype)
                continue
            count = math.prod(shape)
            itemsize = dtype.itemsize
            if kind is None:
                attributes[name] = np.frombuffer(data, dtype, count)\
                    .reshape(shape)[()].copy()
                continue
            elif kind == 'string':
                values = self.read_heap_strings(data, count)
            elif kind == 'reference':
                values = [HDF5ObjectReference(
                    self.get_address(data, i * itemsize))
                    for i in range(count)]
            else:
                values = [data[i * itemsize:(i + 1) * itemsize]
                          for i in range(count)]
                values = [(value.rstrip(b' ') if kind == 'space_padded' else
                           value.split(b'\0', 1)[0]).decode(errors='replace')
                          for value in values]
            attributes[name] = \
                np.array(values, dtype=object).reshape(shape) if shape \
                else values[0]
        self.attribute_cache[address] = attributes
        return attributes

    cdef dict read_dataset_metadata(self, const unsigned long long address):
        """
        Get a dictionary of metadata for the dataset at `address`, or `None` if
        the object at `address` is not a dataset.
        """
        cdef unsigned version, num_dimensions, num_bytes, position
        if address in self.dataset_cache:
            return self.dataset_cache[address]
        messages = dict(self.read_object_header(address))
        if 0x01 not in messages or 0x03 not in messages or \
                0x08 not in messages:
            self.dataset_cache[address] = None
            return None
        shape, max_shape = _parse_dataspace(messages[0x01], self.length_size)
        dtype, kind, _ = _parse_datatype(messages[0x03])
        metadata = {
            'shape': shape, 'max_shape': max_shape, 'dtype': dtype,
            'kind': kind, 'chunk_shape': None, 'fill_value': b'',
            'filters': _parse_filters(messages[0x0B])
                       if 0x0B in messages else []}

        # Fill value
        message = messages.get(0x05, b'\0')
        version = message[0]
        if version == 3 and message[1] & 32:
            metadata['fill_value'] = message[6:6 + _get_uint(message, 2, 4)]
        elif version in (1, 2) and message[3] and len(message) >= 8:
            metadata['fill_value'] = message[8:8 + _get_uint(message, 4, 4)]

        # Data layout
        message = messages[0x08]
        version = message[0]
        if version not in (1, 2, 3, 4, 5):
            error_message = f'unsupported HDF5 data layout version {version}'
            raise NotImplementedError(error_message)
        layout = message[1 if version >= 3 else 2]
        position = 2 if version >= 3 else 8
        if layout == 0:
            metadata['layout'] = 'compact'
            num_bytes = 2 if version >= 3 else 4
            # Before version 3, the dimensions precede the data
            if version < 3:
                position += 4 * message[1]
            size = _get_uint(message, position, num_bytes)
            position += num_bytes
            metadata['data'] = message[position:position + size]
        elif layout == 1:
            metadata['layout'] = 'contiguous'
        elif layout == 2 and version <= 3:
            metadata['layout'] = 'v1_b_tree'
            num_dimensions = message[2 if version == 3 else 1] - 1
            position = 3 if version == 3 else 8
            metadata['chunk_shape'] = struct.unpack_from(
                f'<{num_dimensions}I', message, position + self.offset_size)
        elif layout == 2:
            num_dimensions = message[3] - 1
            num_bytes = message[4]
            metadata['chunk_shape'] = tuple([
                _get_uint(message, 5 + i * num_bytes, num_bytes)
                for i in range(num_dimensions)])
            position = 5 + (num_dimensions + 1) * num_bytes
            index_type = message[position]
            position += 1
            # Skip each index type's creation parameters, which are repeated in
            # the index itself
            if index_type == 1:
                metadata['layout'] = 'single_chunk'
                metadata['chunk_info'] = b''
                if message[2] & 2:
                    # Filtered chunks have a size and filter mask
                    metadata['chunk_info'] = \
                        message[position:position + self.length_size + 4]
                    position += self.length_size + 4
            elif index_type == 2:
                metadata['layout'] = 'implicit'
            elif index_type == 3:
                metadata['layout'] = 'fixed_array'
                position += 1
            elif index_type == 4:
                metadata['layout'] = 'extensible_array'
                position += 5
            elif index_type == 5:
                metadata['layout'] = 'v2_b_tree'
                position += 6
        if 'layout' not in metadata:
            error_message = 'unsupported HDF5 data layout'
            raise NotImplementedError(error_message)
        metadata['address'] = self.undefined_address if layout == 0 else \
            self.get_address(message, position)
        self.dataset_cache[address] = metadata
        return metadata

    cdef void append_array_chunks(self,
                                  bytes entries,
                                  unsigned long long position,
                                  const unsigned entry_size,
                                  const unsigned long long first_entry,
                                  const unsigned long long num_entries,
                                  const unsigned dataset_index,
                                  const ChunkedDataset& dataset,
                                  list num_chunks,
                                  const unsigned growing_dimension,
                                  vector[ChunkTask]& chunk_tasks) except *:
        """
        Append chunks to `chunk_tasks` given `num_entries` consecutive entries,
        starting at `position` in `entries`, of an array of chunk addresses
        ordered by the chunks' positions within the dataset. If compressed,
        each address is followed by the chunk's stored size and filter mask.

        Args:
            num_chunks: the maximum number of chunks along each dimension
            growing_dimension: the dimension that varies slowest in the array;
                               the remaining dimensions are in row-major order
        """
        cdef unsigned dimension, i
        cdef unsigned long long entry_index, remainder, count
        cdef ChunkTask task
        task.dataset_index = dataset_index
        for entry_index in range(first_entry, first_entry + num_entries):
            task.file_offset = self.get_address(entries, position)
            if task.file_offset != self.undefined_address:
                task.file_offset += self.base_address
                task.stored_size = dataset.raw_chunk_size
                task.filter_mask = 0
                if entry_size > self.offset_size:
                    task.stored_size = _get_uint(
                        entries, position + self.offset_size,
                        entry_size - self.offset_size - 4)
                    task.filter_mask = \
                        _get_uint(entries, position + entry_size - 4, 4)
                remainder = entry_index
                for i in range(dataset.ndim):
                    dimension = dataset.ndim - 1 - i
                    if dimension == growing_dimension:
                        continue
                    count = num_chunks[dimension]
                    task.origin[dimension] = \
                        remainder % count * dataset.chunk_shape[dimension]
                    remainder /= count
                task.origin[growing_dimension] = \
                    remainder * dataset.chunk_shape[growing_dimension]
                chunk_tasks.push_back(task)
            position += entry_size

    cdef void read_chunk_index(self,
                               dict metadata,
                               const unsigned dataset_index,
                               const ChunkedDataset& dataset,
                               vector[ChunkTask]& b_tree_nodes,
                               vector[ChunkTask]& chunk_tasks) except *:
        """
        Append all of a dataset's chunks to `chunk_tasks`. If the chunks are
        indexed by a version 1 B-tree, instead append its root to
        `b_tree_nodes`, so that all such trees can be read in parallel.
        """
        cdef unsigned entry_size, dimension
        cdef unsigned long long position, num_entries, page_size, num_pages, \
            page, first_entry, address = metadata['address']
        cdef ChunkTask task
        layout = metadata['layout']
        if address == self.undefined_address:
            return
        task.dataset_index = dataset_index
        if layout == 'v1_b_tree':
            task.file_offset = self.base_address + address
            b_tree_nodes.push_back(task)
            return
        if layout == 'v2_b_tree':
            for record in self.read_v2_b_tree(address):
                # If compressed, the address is followed by the chunk's stored
                # size and filter mask
                task.file_offset = \
                    self.base_address + self.get_address(record, 0)
                task.stored_size = dataset.raw_chunk_size
                task.filter_mask = 0
                position = len(record) - 8 * dataset.ndim
                if position > self.offset_size:
                    task.stored_size = _get_uint(
                        record, self.offset_size,
                        position - self.offset_size - 4)
                    task.filter_mask = _get_uint(record, position - 4, 4)
                for dimension in range(dataset.ndim):
                    task.origin[dimension] = dataset.chunk_shape[dimension] * \
                        _get_uint(record, position + 8 * dimension, 8)
                chunk_tasks.push_back(task)
            return

        # The remaining chunk indexes are arrays, with one entry per chunk.
        # Chunks are numbered as if the dataset had its maximum shape.
        max_shape = metadata['max_shape']
        num_chunks = [
            (max_shape[dimension] - 1) // dataset.chunk_shape[dimension] + 1
            for dimension in range(dataset.ndim)]
        if layout == 'single_chunk':
            entries = address.to_bytes(self.offset_size, 'little') + \
                metadata['chunk_info']
            self.append_array_chunks(
                entries, 0, len(entries), 0, 1, dataset_index, dataset,
                num_chunks, 0, chunk_tasks)
        elif layout == 'implicit':
            # Chunks are stored consecutively, without an explicit index
            num_entries = math.prod(num_chunks)
            entries = (address + dataset.raw_chunk_size * np.arange(
                num_entries, dtype=np.uint64)).astype(
                f'<u{self.offset_size}').tobytes()
            self.append_array_chunks(
                entries, 0, self.offset_size, 0, num_entries, dataset_index,
                dataset, num_chunks, 0, chunk_tasks)
        elif layout == 'fixed_array':
            header = self.read_at(
                address, 8 + self.length_size + self.offset_size, b'FAHD')
            entry_size = header[6]
            page_size = 1ULL << header[7]
            num_entries = self.get_length(header, 8)
            address = self.get_address(header, 8 + self.length_size)
            if address == self.undefined_address:
                return
            position = 6 + self.offset_size
            if num_entries <= page_size:
                entries = self.read_at(
                    address, position + num_entries * entry_size, b'FADB')
                self.append_array_chunks(
                    entries, position, entry_size, 0, num_entries,
                    dataset_index, dataset, num_chunks, 0, chunk_tasks)
                return
            # The array is split into pages, each followed by a checksum. A
            # bitmap records which pages have been initialized.
            num_pages = (num_entries + page_size - 1) / page_size
            bitmap = self.read_at(
                address, position + (num_pages + 7) / 8, b'FADB')
            address += len(bitmap) + 4
            for page in range(num_pages):
                if bitmap[position + page / 8] & (128 >> (page & 7)):
                    first_entry = page * page_size
                    entries = self.read_at(
                        address + page * (page_size * entry_size + 4),
                        min(page_size, num_entries - first_entry) * entry_size)
                    self.append_array_chunks(
                        entries, 0, entry_size, first_entry,
                        len(entries) / entry_size, dataset_index, dataset,
                        num_chunks, 0, chunk_tasks)
        else:
            self.read_extensible_array(
                address, dataset_index, dataset, num_chunks,
                max_shape.index((~0ULL) >> (64 - 8 * self.length_size)),
                chunk_tasks)

    cdef void read_extensible_array(self,
                                    unsigned long long address,
                                    const unsigned dataset_index,
                                    const ChunkedDataset& dataset,
                                    list num_chunks,
                                    const unsigned growing_dimension,
                                    vector[ChunkTask]& chunk_tasks) except *:
        """
        Append all chunks in an Extensible Array chunk index to `chunk_tasks`.

        After the first few entries, which are in the index block, entries are
        stored in data blocks, which are grouped into "super blocks". Each
        super block has either twice as many data blocks, or twice as many
        entries per data block, as the previous one. The index block has the
        addresses of the first few super blocks' data blocks, then of the
        remaining super blocks, which have their own data blocks' addresses.
        """
        cdef unsigned entry_size, prefix_size, super_block, num_super_blocks, \
            min_entries, num_direct
        cdef unsigned long long first_entry, last_entry, page_size, \
            num_pages, num_blocks, num_entries, block, page, page_index, \
            block_position, address_position
        cdef bytes index_block, addresses
        header = self.read_at(
            address, 12 + 6 * self.length_size + self.offset_size, b'EAHD')
        entry_size = header[6]
        first_entry = header[8]
        min_entries = header[9]
        num_direct = 2 * (header[10].bit_length() - 1)
        page_size = 1ULL << header[11]
        num_super_blocks = 1 + header[7] - (min_entries.bit_length() - 1)
        last_entry = self.get_length(header, 12 + 4 * self.length_size)
        address = self.get_address(header, 12 + 6 * self.length_size)
        if address == self.undefined_address:
            return
        block_position = 6 + self.offset_size
        index_block = self.read_at(
            address, block_position + first_entry * entry_size +
            (2 * (header[10] - 1) + num_super_blocks - num_direct) *
            self.offset_size, b'EAIB')
        self.append_array_chunks(
            index_block, block_position, entry_size, 0, first_entry,
            dataset_index, dataset, num_chunks, growing_dimension, chunk_tasks)
        block_position += first_entry * entry_size

        prefix_size = 6 + self.offset_size + (header[7] + 7) // 8
        for super_block in range(num_super_blocks):
            if first_entry >= last_entry:
                break
            num_blocks = 1ULL << (super_block / 2)
            num_entries = \
                <unsigned long long> min_entries << ((super_block + 1) / 2)
            num_pages = num_entries / page_size if num_entries > page_size \
                else 0
            if super_block < num_direct:
                addresses = index_block
                address_position = block_position
                block_position += num_blocks * self.offset_size
            else:
                address = self.get_address(index_block, block_position)
                block_position += self.offset_size
                if address == self.undefined_address:
                    first_entry += num_blocks * num_entries
                    continue
                # If the data blocks are split into pages, a bitmap records
                # which pages have been initialized
                address_position = \
                    prefix_size + num_blocks * ((num_pages + 7) / 8)
                addresses = self.read_at(
                    address, address_position + num_blocks * self.offset_size,
                    b'EASB')
            for block in range(num_blocks):
                address = self.get_address(
                    addresses, address_position + block * self.offset_size)
                if address != self.undefined_address and num_pages == 0:
                    self.append_array_chunks(
                        self.read_at(address, prefix_size +
                                     num_entries * entry_size, b'EADB'),
                        prefix_size, entry_size, first_entry, num_entries,
                        dataset_index, dataset, num_chunks, growing_dimension,
                        chunk_tasks)
                elif address != self.undefined_address:
                    for page in range(num_pages):
                        page_index = block * num_pages + page
                        if addresses[prefix_size + page_index / 8] & \
                                (128 >> (page_index & 7)):
                            # Each page, and the prefix, ends with a checksum
                            self.append_array_chunks(
                                self.read_at(
                                    address + prefix_size + 4 +
                                    page * (page_size * entry_size + 4),
                                    page_size * entry_size),
                                0, entry_size, first_entry + page * page_size,
                                page_size, dataset_index, dataset, num_chunks,
                                growing_dimension, chunk_tasks)
                first_entry += num_entries


###############################################################################
# Reading
###############################################################################

cdef class HDF5Dataset:
    """A dataset in an HDF5 file that is open for reading."""
    cdef _HDF5Reader reader
    cdef unsigned long long address
    cdef dict metadata
    cdef public str name

    def __cinit__(self,
                  _HDF5Reader reader,
                  str name,
                  const unsigned long long address,
                  dict metadata):
        self.reader = reader
        self.name = name
        self.address = address
        self.metadata = metadata

    @property
    def attrs(self):
        return self.reader.read_attributes(self.address)

    @property
    def chunk_shape(self):
        return self.metadata['chunk_shape']

    @property
    def dtype(self):
        return self.metadata['dtype']

    @property
    def ndim(self):
        return len(self.shape or ())

    @property
    def shape(self):
        return self.metadata['shape']

    @property
    def size(self):
        return 0 if self.shape is None else math.prod(self.shape)

    def __getitem__(self, key):
        # `SingleCell.ls()` shows the first element of every matrix in a file;
        # reading the whole matrix just for that would be very slow
        cdef HDF5Dataset dataset = self
        shape = self.shape
        if shape is None:
            return None
        is_first = bool(shape) and self.size > 0 and \
            isinstance(key, (int, tuple)) and \
            key == (0 if len(shape) == 1 else (0,) * len(shape))
        if is_first:
            # Pretend the dataset only has one element
            shape = (1,) * len(shape)
            dataset = HDF5Dataset(self.reader, self.name, self.address,
                                  self.metadata | {'shape': shape})
        data = read_datasets_parallel(self.reader, [dataset], 0, 1)[self.name]
        if isinstance(data, pl.Series):
            data = data.to_numpy().reshape(shape)
            if not shape:
                return data[()].encode()
        elif not shape:
            data = data.reshape(())
        return data[(0,) * len(shape)] if is_first else data[key]

    def read_rows(self,
                  const unsigned long long start,
                  const unsigned long long end,
                  const unsigned num_threads):
        """
        Read rows `start` to `end`. For chunked datasets, `start` must be a
        multiple of the number of rows per chunk.
        """
        # Pretend the dataset only has these rows
        dataset = HDF5Dataset(
            self.reader, self.name, self.address, self.metadata | {
                'shape': (end - start, *self.shape[1:]), 'first_row': start})
        return read_datasets_parallel(
            self.reader, [dataset], 0, num_threads)[self.name]


cdef class HDF5Group:
    """A group in an HDF5 file that is open for reading."""
    cdef _HDF5Reader reader
    cdef unsigned long long address
    cdef public str name

    def __cinit__(self,
                  _HDF5Reader reader,
                  str name,
                  const unsigned long long address):
        self.reader = reader
        self.name = name
        self.address = address

    @property
    def attrs(self):
        return self.reader.read_attributes(self.address)

    cdef object open(self, str name, const unsigned long long address):
        """Open the group or dataset at `address`."""
        metadata = self.reader.read_dataset_metadata(address)
        return HDF5Group(self.reader, name, address) if metadata is None else \
            HDF5Dataset(self.reader, name, address, metadata)

    cdef object resolve(self, str path, unsigned num_soft_links=0):
        """Open the group or dataset at `path`, relative to this group."""
        cdef HDF5Group group
        item = self.open('/', self.reader.root_address) \
            if path.startswith('/') else self
        for name in path.split('/'):
            if name == '' or name == '.':
                continue
            links = {}
            if isinstance(item, HDF5Group):
                group = item
                links = self.reader.read_links(group.address)
            # Limit the number of nested soft links, in case they form a cycle
            if name not in links or num_soft_links > 16:
                error_message = f'{path!r} not found in HDF5 file'
                raise KeyError(error_message)
            link = links[name]
            item = group.resolve(link, num_soft_links + 1) \
                if isinstance(link, str) else \
                group.open(f'{group.name.rstrip("/")}/{name}', link)
        return item

    def __getitem__(self, key):
        cdef HDF5ObjectReference reference
        if isinstance(key, HDF5ObjectReference):
            reference = key
            return self.open(f'@{reference.address:#x}', reference.address)
        if key.startswith('@0x'):  # the name of an object opened by reference
            return self.open(key, int(key[1:], 16))
        return self.resolve(key)

    def __contains__(self, key):
        try:
            self.resolve(key)
            return True
        except KeyError:
            return False

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def keys(self):
        return self.reader.read_links(self.address).keys()

    def values(self):
        return [self[key] for key in self.keys()]

    def items(self):
        return [(key, self[key]) for key in self.keys()]


cdef dict read_datasets_parallel(
        _HDF5Reader reader,
        list datasets,
        const unsigned long long num_cells,
        const unsigned num_threads,
        list uint16_names=[]):
    """
    Read multiple datasets in parallel.

    Args:
        reader: the reader for the file containing the datasets
        datasets: a list of datasets to read
        num_cells: datasets with at least this many elements are allocated in
                   parallel, using all threads
        num_threads: the number of threads to use
        uint16_names: the names of 1D integer datasets to convert to `uint16`
                      while reading them, to avoid ever storing the whole
                      dataset with its original data type

    Returns:
        A dictionary mapping each dataset's name to its contents: a String
        Series for variable-length strings, and a NumPy array otherwise. For
        scalar datasets, these have length 1.
    """
    cdef unsigned i, num_dimensions
    cdef unsigned long long max_read_size, first_row, \
        first_element, chunk_index, num_kept = 0
    cdef bint shrink_indices
    cdef HDF5Dataset dataset
    cdef np.ndarray array
    cdef vector[ReadTask] read_tasks
    cdef vector[ChunkedDataset] chunked_datasets
    cdef vector[ChunkTask] b_tree_nodes, chunk_tasks
    cdef ChunkTask chunk_task
    cdef ReadTask task
    cdef ChunkedDataset chunked_dataset

    result = {}
    string_names = []
    string_references = []
    space_padded_names = []
    for dataset in datasets:
        # The same dataset may be listed twice, e.g. via a soft link
        if dataset.name in result:
            continue
        metadata = dataset.metadata
        if metadata['shape'] is None:
            result[dataset.name] = None
            continue
        shape = metadata['shape'] or (1,)
        count = math.prod(shape)
        first_row = metadata.get('first_row', 0)
        first_element = first_row * math.prod(shape[1:])
        dtype = metadata['dtype']
        layout = metadata['layout']
        address = metadata['address']
        fill_value = metadata['fill_value']
        if metadata['kind'] == 'string':
            # First read references to the strings, and then the strings
            shape = count if metadata['chunk_shape'] is None else shape
            dtype = np.dtype(f'V{8 + reader.offset_size}')
        shrink_indices = dataset.name in uint16_names and len(shape) == 1 and \
            dtype.kind in 'iu' and dtype.itemsize in (4, 8) and dtype.isnative
        output_dtype = np.uint16 if shrink_indices else dtype
        array = numa_zeros(
            shape, output_dtype, num_threads=num_threads) \
            if count >= num_cells else np.zeros(shape, output_dtype)
        result[dataset.name] = array
        if metadata['kind'] == 'string':
            string_names.append(dataset.name)
            string_references.append(array)
        elif metadata['kind'] == 'space_padded':
            space_padded_names.append(dataset.name)
        if count == 0:
            continue

        if layout == 'compact':
            array[...] = np.frombuffer(
                metadata['data'], dtype, count,
                first_element * dtype.itemsize).reshape(shape)
            continue
        if any(fill_value) and (address == reader.undefined_address or
                                layout != 'contiguous'):
            array[...] = np.frombuffer(fill_value, dtype, 1)
        if address == reader.undefined_address:
            continue
        if layout == 'contiguous':
            task.destination = <char*> np.PyArray_DATA(array)
            task.file_offset = reader.base_address + address + \
                first_element * dtype.itemsize
            task.size = count * dtype.itemsize
            task.itemsize = 1
            task.indices_itemsize = dtype.itemsize if shrink_indices else 0
            read_tasks.push_back(task)
            continue

        chunk_shape = metadata['chunk_shape']
        filters = metadata['filters']
        num_dimensions = len(shape)
        if num_dimensions > 8 or len(filters) > 8 or \
                len(chunk_shape) != len(shape) or 0 in chunk_shape:
            error_message = (
                f'HDF5 dataset {dataset.name!r} has corrupted chunk metadata, '
                f'or more than 8 dimensions or compression filters')
            raise ValueError(error_message)
        chunked_dataset.destination = \
            <unsigned char*> np.PyArray_DATA(array)
        chunked_dataset.ndim = num_dimensions
        chunked_dataset.num_filters = len(filters)
        chunked_dataset.full_width = \
            chunk_shape[1:num_dimensions] == shape[1:num_dimensions]
        chunked_dataset.shrink_indices = shrink_indices
        chunked_dataset.itemsize = dtype.itemsize
        chunked_dataset.first_row = first_row
        chunked_dataset.raw_chunk_size = \
            dtype.itemsize * math.prod(chunk_shape)
        for i in range(num_dimensions):
            chunked_dataset.shape[i] = shape[i]
            chunked_dataset.chunk_shape[i] = chunk_shape[i]
        for i in range(len(filters)):
            filter_id, parameters = filters[i]
            chunked_dataset.filter_ids[i] = filter_id
            chunked_dataset.filter_params[i] = \
                (parameters[0] if parameters else 0) or dtype.itemsize or 1
        reader.read_chunk_index(metadata, chunked_datasets.size(),
                                chunked_dataset, b_tree_nodes, chunk_tasks)
        chunked_datasets.push_back(chunked_dataset)

    if not b_tree_nodes.empty():
        read_b_trees(reader.fd, b_tree_nodes, chunked_datasets, chunk_tasks,
                     reader.offset_size, reader.base_address, reader.file_size,
                     reader.max_requests, num_threads)
    # When reading only some of a dataset's rows, the output array starts at
    # `first_row`, so drop the chunks before it and make the remaining chunks'
    # origins relative to it. `read_datasets()` skips those after the last row.
    for chunk_index in range(chunk_tasks.size()):
        chunk_task = chunk_tasks[chunk_index]
        first_row = chunked_datasets[chunk_task.dataset_index].first_row
        if chunk_task.origin[0] >= first_row:
            chunk_task.origin[0] -= first_row
            chunk_tasks[num_kept] = chunk_task
            num_kept += 1
    chunk_tasks.resize(num_kept)
    max_read_size = reader.open_direct(num_threads)
    read_datasets(reader.direct_fds, read_tasks, chunked_datasets, chunk_tasks,
                  reader.file_size, max_read_size, num_threads)
    if string_references:
        result.update(zip(string_names, read_strings(
            reader.direct_fds, string_references, reader.offset_size,
            reader.length_size, reader.base_address, reader.file_size,
            max_read_size, num_threads)))
    for name in space_padded_names:
        result[name] = np.char.rstrip(result[name], b' ')
    return result


###############################################################################
# Writing
###############################################################################

cdef unsigned hash_metadata(bytes metadata):
    """
    Compute the Jenkins lookup3 hash used for checksums of HDF5 metadata.
    """
    cdef unsigned a, b, c
    cdef unsigned[3] words
    cdef unsigned long long length = len(metadata)
    cdef const unsigned char* data = metadata
    a = b = c = 0xDEADBEEFU + <unsigned> length
    while length > 12:
        memcpy(words, data, 12)
        a += words[0]; b += words[1]; c += words[2]
        a -= c; a ^= (c << 4) | (c >> 28); c += b
        b -= a; b ^= (a << 6) | (a >> 26); a += c
        c -= b; c ^= (b << 8) | (b >> 24); b += a
        a -= c; a ^= (c << 16) | (c >> 16); c += b
        b -= a; b ^= (a << 19) | (a >> 13); a += c
        c -= b; c ^= (b << 4) | (b >> 28); b += a
        length -= 12
        data += 12
    memset(words, 0, 12)
    memcpy(words, data, length)
    a += words[0]; b += words[1]; c += words[2]
    c ^= b; c -= (b << 14) | (b >> 18)
    a ^= c; a -= (c << 11) | (c >> 21)
    b ^= a; b -= (a << 25) | (a >> 7)
    c ^= b; c -= (b << 16) | (b >> 16)
    a ^= c; a -= (c << 4) | (c >> 28)
    b ^= a; b -= (a << 14) | (a >> 18)
    c ^= b; c -= (b << 24) | (b >> 8)
    return c


cdef tuple _pack_strings(list strings, const unsigned long long address):
    """
    Pack a list of UTF-8-encoded strings into global heap collections, to be
    written starting at `address`.

    Returns:
        A length-2 tuple of two NumPy arrays: the collections' contents, and
        references to each string (16 bytes per string).
    """
    cdef unsigned collection_index, object_index
    cdef unsigned long long i, length, position, free_space, \
        num_strings = len(strings), collection_address = address
    cdef bytes string
    cdef np.ndarray collections_array, references_array
    cdef unsigned char* collection
    cdef unsigned char* reference
    cdef vector[unsigned long long] first_strings, sizes

    # Assign strings to collections of up to 64 KB, or more for collections
    # with a single long string. Collections must be at least 4 KB.
    position = 0
    for i in range(num_strings):
        length = 16 + ((len(strings[i]) + 7) & ~7)
        if i == 0 or position + length > 65536:
            first_strings.push_back(i)
            sizes.push_back(4096)
            position = 16
        position += length
        sizes[sizes.size() - 1] = max(position, 4096ULL)
    first_strings.push_back(num_strings)
    collections_array = np.zeros(sum(sizes), np.uint8)
    references_array = np.empty(16 * num_strings, np.uint8)
    collection = <unsigned char*> np.PyArray_DATA(collections_array)
    reference = <unsigned char*> np.PyArray_DATA(references_array)

    for collection_index in range(sizes.size()):
        memcpy(collection, b'GCOL\x01', 5)
        memcpy(collection + 8, &sizes[collection_index], 8)
        position = 16
        object_index = 1
        for i in range(first_strings[collection_index],
                       first_strings[collection_index + 1]):
            # Store the string's index, reference count, length and contents
            string = strings[i]
            length = len(string)
            memcpy(collection + position, &object_index, 2)
            collection[position + 2] = 1
            memcpy(collection + position + 8, &length, 8)
            memcpy(collection + position + 16, <const char*> string, length)
            position += 16 + ((length + 7) & ~7ULL)
            # Store the string's length, collection address and index
            memcpy(reference, &length, 4)
            memcpy(reference + 4, &collection_address, 8)
            memcpy(reference + 12, &object_index, 4)
            reference += 16
            object_index += 1
        # Mark any remaining space as free, with an object with an index of 0
        free_space = sizes[collection_index] - position
        if free_space >= 16:
            memcpy(collection + position + 8, &free_space, 8)
        collection += sizes[collection_index]
        collection_address += sizes[collection_index]
    return collections_array, references_array


cdef bytes _encode_datatype(object dtype):
    """Encode a NumPy data type as an HDF5 datatype message."""
    kind, size = dtype.kind, dtype.itemsize
    if kind == 'O':  # variable-length UTF-8 string
        return struct.pack('<4BI', 0x19, 1, 1, 0, 16) + \
            _encode_datatype(np.dtype(np.uint8))
    if kind == 'b':  # an enum, like h5py
        return struct.pack('<4BI', 0x38, 2, 0, 0, 1) + \
            _encode_datatype(np.dtype(np.int8)) + b'FALSE\0TRUE\0\0\1'
    if kind == 'i' or kind == 'u':
        return struct.pack('<4BI2H', 0x10, 8 if kind == 'i' else 0, 0, 0, size,
                           0, 8 * size)
    if kind == 'f' and size <= 8:
        exponent_size = {2: 5, 4: 8, 8: 11}[size]
        mantissa_size = 8 * size - exponent_size - 1
        return struct.pack('<4BI2H4BI', 0x11, 0x20, 8 * size - 1, 0, size, 0,
                           8 * size, mantissa_size, exponent_size, 0,
                           mantissa_size, (1 << (exponent_size - 1)) - 1)
    if kind == 'S':  # null-padded ASCII string
        return struct.pack('<4BI', 0x13, 1, 0, 0, max(size, 1))
    error_message = f'cannot save data type {str(dtype)!r} to an HDF5 file'
    raise TypeError(error_message)


cdef bytes _encode_dataspace(object shape):
    """Encode a shape, or `None` for a null dataspace, as an HDF5 message."""
    return struct.pack(
        f'<4B{len(shape or ())}Q', 2, len(shape or ()), 0,
        2 if shape is None else 1 if shape else 0, *(shape or ()))


cdef class HDF5WriterDataset:
    """A dataset in an HDF5 file that is open for writing."""
    cdef bytes datatype, dataspace
    cdef unsigned long long address, size
    cdef public dict attrs

    def __cinit__(self,
                  bytes datatype,
                  bytes dataspace,
                  const unsigned long long address,
                  const unsigned long long size):
        self.datatype = datatype
        self.dataspace = dataspace
        self.address = address
        self.size = size
        self.attrs = {}


cdef class HDF5WriterGroup:
    """A group in an HDF5 file that is open for writing."""
    cdef _HDF5Writer writer
    cdef dict children
    cdef public dict attrs

    def __cinit__(self, _HDF5Writer writer):
        self.writer = writer
        self.children = {}
        self.attrs = {}

    def create_group(self, str path):
        """Create a group, and any parent groups, if they don't exist."""
        cdef HDF5WriterGroup group = self
        for name in path.split('/'):
            if name:
                group = group.children.setdefault(
                    name, HDF5WriterGroup(self.writer))
        return group

    def create_dataset(self, str path, data, indices_dtype=None):
        """
        Create a dataset, and any parent groups, and write `data` to it. `data`
        must be convertible to a NumPy array, or `HDF5Empty`. If it is a sparse
        array's `indices`, convert it to `indices_dtype` while writing it, to
        avoid ever storing all of the converted `indices`.
        """
        cdef HDF5WriterGroup group
        cdef unsigned long long size, address = ~0ULL
        cdef unsigned itemsize = 0, output_itemsize = 0
        parent, _, name = path.rpartition('/')
        group = self.create_group(parent)
        datatype, dataspace, contents = self.writer.encode(data)
        size = len(contents)
        if indices_dtype is not None and data.dtype != indices_dtype:
            datatype = _encode_datatype(indices_dtype)
            itemsize = data.itemsize
            output_itemsize = indices_dtype.itemsize
            size = size / itemsize * output_itemsize
        if size > 0:
            address = self.writer.write(contents, itemsize, output_itemsize)
        dataset = HDF5WriterDataset(datatype, dataspace, address, size)
        group.children[name] = dataset
        return dataset


cdef class _HDF5Writer(_ParallelFile):
    """
    Writes an HDF5 file. Datasets are written immediately, but groups and
    attributes are only written when the file is closed.
    """
    cdef object file
    cdef unsigned num_threads
    cdef unsigned long long position
    cdef HDF5WriterGroup root

    def __cinit__(self, str filename, const unsigned num_threads):
        self.filename = filename
        self.file = open(filename, 'wb')
        self.access_mode = os.O_WRONLY
        self.find_nfs_limits()
        self.num_threads = num_threads
        if num_threads > 1:
            # Linux only lets one thread at a time make buffered writes to a
            # file, so using multiple threads is only faster with `O_DIRECT`
            self.open_direct(1)
            if not self.direct_flags & getattr(os, 'O_DIRECT', 0):
                self.num_threads = 1
        # Leave space for the superblock
        self.file.write(bytes(48))
        self.position = 48
        self.root = HDF5WriterGroup(self)

    cdef unsigned long long write(self,
                                  object data,
                                  unsigned itemsize=0,
                                  unsigned output_itemsize=0) except 0:
        """
        Write `data`, aligned to 8 bytes, and return its address. Write in
        parallel if the file system supports `O_DIRECT` for unaligned data and
        there is at least 1 MB of data per thread. If `itemsize > 0`, convert
        `data` from integers of `itemsize` bytes to `output_itemsize` bytes.
        """
        cdef int fd
        cdef unsigned thread_index
        cdef unsigned long long start, end, max_write_size, element, offset, \
            write_size, size = len(data), \
            address = (self.position + 7) & ~7ULL, chunk_size = 1 << 20
        cdef long long bytes_written
        cdef const unsigned char* source
        cdef const unsigned char[::1] contents
        cdef uninitialized_vector[unsigned char] buffer
        cdef vector[uninitialized_vector[unsigned char]] buffers
        cdef SigintChecker checker
        cdef atomic_int error
        if itemsize > 0:
            contents = data
            size = size / itemsize * output_itemsize
        if self.num_threads == 1 or size < self.num_threads * chunk_size:
            self.file.write(bytes(address - self.position))
            if itemsize == 0:
                self.file.write(data)
            else:
                buffer.resize(min(size, chunk_size))
                for start in range(0, size, chunk_size):
                    write_size = min(size - start, chunk_size)
                    copy_cast_to(
                        <char*> buffer.data(), c'u', output_itemsize,
                        <const char*>
                        &contents[start / output_itemsize * itemsize], c'u',
                        itemsize, write_size / output_itemsize, 0)
                    self.file.write(<unsigned char[:write_size]> buffer.data())
            self.position = address + size
            return address

        contents = data
        buffers.resize(self.num_threads)
        error.store(0)
        self.file.flush()
        max_write_size = self.open_direct(self.num_threads)
        with SigintChecker() as checker, nogil, \
                parallel(num_threads=self.num_threads):
            thread_index = threadid()
            fd = self.direct_fds[thread_index % self.direct_fds.size()]
            start = thread_index * size / self.num_threads
            end = (thread_index + 1) * size / self.num_threads
            if itemsize > 0 and not buffers[thread_index].try_resize(
                    min(end - start, max_write_size) + 2 * output_itemsize):
                error.exchange(-5)
            while start < end and not (error.load() or checker.interrupted()):
                write_size = min(end - start, max_write_size)
                if itemsize == 0:
                    source = &contents[start]
                else:
                    # `start` may be in the middle of an element
                    element = start / output_itemsize
                    offset = start % output_itemsize
                    copy_cast_to(
                        <char*> buffers[thread_index].data(), c'u',
                        output_itemsize,
                        <const char*> &contents[element * itemsize], c'u',
                        itemsize,
                        (offset + write_size + output_itemsize - 1) /
                        output_itemsize, 0)
                    source = buffers[thread_index].data() + offset
                bytes_written = pwrite(fd, source, write_size, address + start)
                if bytes_written >= 0:
                    start = start + bytes_written
                elif errno != EINTR:
                    error.exchange(errno)
        if error.load():
            _raise_error(error.load())
        self.position = address + size
        self.file.seek(self.position)
        return address

    cdef tuple encode(self, object data):
        """
        Get the encoded datatype, dataspace and contents of `data`. If `data`
        contains strings, write them to the file; its contents are then
        references to these strings.
        """
        if isinstance(data, HDF5Empty):
            return _encode_datatype(data.dtype), _encode_dataspace(None), b''
        array = np.asarray(data)
        shape = array.shape
        if array.dtype.kind in ('U', 'O'):
            strings = [string if isinstance(string, bytes) else
                       str(string).encode() for string in array.ravel()]
            array = np.empty(0, np.uint8)
            if strings:
                collections, array = \
                    _pack_strings(strings, (self.position + 7) & ~7ULL)
                self.write(collections)
            datatype = _encode_datatype(np.dtype(object))
        else:
            array = np.ascontiguousarray(
                array, array.dtype.newbyteorder('<'))
            datatype = _encode_datatype(array.dtype)
        return datatype, _encode_dataspace(shape), \
            array.reshape(-1).view(np.uint8)

    cdef unsigned long long write_object(self, object item) except 0:
        """
        Write a group's children, then the object header of a group or dataset.
        """
        cdef HDF5WriterDataset dataset
        cdef HDF5WriterGroup group
        if isinstance(item, HDF5WriterGroup):
            group = item
            # A link info message without dense storage, then an empty group
            # info message (without which the HDF5 library can't add to the
            # group), then one message per link
            messages = [(0x02, struct.pack('<2B2Q', 0, 0, ~0ULL, ~0ULL)),
                        (0x0A, struct.pack('<2B', 0, 0))]
            for name, child in group.children.items():
                address = self.write_object(child)
                name = name.encode()
                messages.append((0x06, struct.pack(
                    f'<3BI{len(name)}sQ', 1, 0x12, 1, len(name), name,
                    address)))
        else:
            dataset = item
            messages = [
                (0x01, dataset.dataspace), (0x03, dataset.datatype),
                (0x05, struct.pack('<2B', 3, 10)),  # no fill value
                (0x08, struct.pack('<2B2Q', 3, 1, dataset.address,
                                   dataset.size))]
        for name, value in item.attrs.items():
            datatype, dataspace, contents = self.encode(value)
            name = name.encode() + b'\0'
            messages.append((0x0C, struct.pack(
                '<2B3HB', 3, 0, len(name), len(datatype), len(dataspace), 1) +
                name + datatype + dataspace + bytes(contents)))
        body = b''.join([struct.pack('<BHB', message_type, len(message), 0) +
                         message for message_type, message in messages])
        header = struct.pack('<4s2BI', b'OHDR', 2, 2, len(body)) + body
        return self.write(header + struct.pack('<I', hash_metadata(header)))

    def close(self):
        if self.file.closed:
            return
        self.close_direct()
        with self.file:
            address = self.write_object(self.root)
            superblock = struct.pack(
                '<8s4B4Q', b'\x89HDF\r\n\x1a\n', 2, 8, 8, 0, 0, ~0ULL,
                self.position, address)
            self.file.seek(0)
            self.file.write(
                superblock + struct.pack('<I', hash_metadata(superblock)))


cdef class HDF5File:
    """
    An HDF5 file, open for either reading (`'r'`) or writing (`'w'`).
    `num_threads` is the number of threads to use when writing.
    """
    cdef _HDF5Reader reader
    cdef _HDF5Writer writer
    cdef object root

    def __cinit__(self,
                  filename,
                  str mode='r',
                  *,
                  const unsigned num_threads=1):
        filename = os.fspath(filename)
        if mode == 'r':
            self.reader = _HDF5Reader(filename)
            self.root = HDF5Group(self.reader, '/', self.reader.root_address)
        else:
            self.writer = _HDF5Writer(filename, num_threads)
            self.root = self.writer.root

    @property
    def attrs(self):
        return self.root.attrs

    def __getitem__(self, key):
        return self.root[key]

    def __contains__(self, key):
        return key in self.root

    def __iter__(self):
        return iter(self.root)

    def __len__(self):
        return len(self.root)

    def keys(self):
        return self.root.keys()

    def values(self):
        return self.root.values()

    def items(self):
        return self.root.items()

    def create_group(self, path):
        return self.root.create_group(path)

    def create_dataset(self, path, data):
        return self.root.create_dataset(path, data)

    def read_datasets_parallel(
            self,
            dataset_names,
            *,
            const unsigned long long num_cells,
            const unsigned num_threads,
            list uint16_names=[]):
        return read_datasets_parallel(
            self.reader, [self[name] for name in dataset_names], num_cells,
            num_threads, uint16_names)

    def close(self):
        (self.reader or self.writer).close()

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.close()
