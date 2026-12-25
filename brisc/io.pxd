# Functionality for reading and writing files in parallel and decompressing
# gzipped data, shared by hdf5.pyx and mtx.pyx

from cython.parallel cimport prange
from libc.string cimport memcpy, memset
from libcpp.vector cimport vector
from .cyutils cimport SigintChecker
from .numa cimport uninitialized_vector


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
    int EINVAL


cdef extern from "<atomic>" namespace "std" nogil:
    cdef cppclass atomic_int "std::atomic<int>":
        atomic_int()
        void store(int)
        int load()
        int exchange(int)
    cdef cppclass atomic_ull "std::atomic<unsigned long long>":
        atomic_ull()
        void store(unsigned long long)
        unsigned long long load()
        unsigned long long fetch_add(unsigned long long)


# If a file is on NFS over RDMA, the number of requests that can be in flight
# at once, per connection (`max_requests`) and in total (`num_slots`), and the
# size of each. Otherwise, `num_slots` is 0 and `max_requests` is unlimited.
cdef struct NFSLimits:
    unsigned max_requests
    unsigned long long num_slots, request_size


cdef inline void close_direct(vector[int]& fds) except *:
    import os
    while not fds.empty():
        os.close(fds.back())
        fds.pop_back()


cdef inline void find_nfs_limits(
        str filename,
        NFSLimits& nfs_limits) except *:
    """
    If the file is on NFS over RDMA, find the number of requests the mount
    can have in flight at once, and the size of each. When it runs out of
    slots for requests, Linux makes the next one sleep for 250 ms (see
    `xprt_rdma_alloc_slot()` and `call_reserveresult()` in net/sunrpc).
    """
    import os
    import sys
    nfs_limits.num_slots = 0
    nfs_limits.max_requests = ~0U
    if sys.platform != 'linux':
        return
    device = os.stat(filename).st_dev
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
        # Cython does not support generator expressions in .pxd files
        options = dict([option.partition('=')[::2]
                        for option in options.split(',')])
        if not file_system_type.startswith('nfs') or \
                options.get('proto') not in ('rdma', 'rdma6'):
            return
        with open('/proc/sys/sunrpc/rdma_slot_table_entries') as slots:
            # Requests other than reads or writes of data may all use one
            # connection
            nfs_limits.max_requests = int(slots.read())
        nfs_limits.num_slots = \
            nfs_limits.max_requests * int(options.get('nconnect', 1))
        nfs_limits.request_size = \
            min(int(options['rsize']), int(options['wsize']))
    except OSError:
        pass  # /proc is not available


cdef inline unsigned long long open_direct(
        str filename,
        const int access_mode,
        const NFSLimits& nfs_limits,
        const unsigned num_threads,
        int& flags,
        vector[int]& fds,
        unsigned& alignment) except 0:
    """
    Open one file descriptor per thread for reading or writing data, with
    `O_DIRECT` if the file system supports it (preferring unaligned, falling
    back to page-aligned for reads), and otherwise with buffered I/O. Threads
    only share descriptors if the process runs out of them: Linux's NFS client
    updates the open file's reference counts for every page read or written
    with `O_DIRECT`, a severe bottleneck when many threads share a descriptor.
    May be called again with the same `flags`, `fds`, and `alignment` to open
    descriptors for more threads.

    Returns:
        The maximum number of bytes each thread should read or write at a
        time.
    """
    import mmap
    import os
    import sys
    cdef int fd
    cdef unsigned num_open, i, page_size = mmap.PAGESIZE
    cdef unsigned long long max_size
    if fds.empty():
        flags = access_mode | getattr(os, 'O_BINARY', 0)
        alignment = 1
        if hasattr(os, 'O_DIRECT'):
            try:
                fd = os.open(filename, access_mode | os.O_DIRECT)
            except OSError:
                pass
            else:
                try:
                    with mmap.mmap(-1, page_size) as buffer, \
                            memoryview(buffer) as view:
                        try:
                            with view[1:2] as unaligned:
                                if access_mode == os.O_RDONLY:
                                    os.preadv(fd, [unaligned], 1)
                                else:  # the header is not written yet
                                    os.pwritev(fd, [unaligned], 1)
                            flags = access_mode | os.O_DIRECT
                        except OSError:
                            if access_mode == os.O_RDONLY:
                                try:
                                    os.preadv(fd, [view], 0)
                                    flags = access_mode | os.O_DIRECT
                                    alignment = page_size
                                except OSError:
                                    pass
                finally:
                    os.close(fd)
    num_open = fds.size()
    if num_open < num_threads:
        # Open in parallel, since this is slow on network file systems
        fds.resize(num_threads, -1)
        for i in prange(num_open, num_threads, nogil=True,
                        num_threads=min(num_threads, nfs_limits.max_requests)):
            with gil:
                try:
                    fds[i] = os.open(filename, flags)
                except OSError:
                    pass
        open_fds = [fd for fd in fds if fd != -1]
        if len(open_fds) < num_threads:
            # Leave some descriptors for the rest of the process
            for fd in open_fds[len(open_fds) // 2 + 1:]:
                os.close(fd)
            open_fds = open_fds[:len(open_fds) // 2 + 1]
            fds.clear()
            for fd in open_fds:
                fds.push_back(fd)
            if not open_fds:  # raise the error, unless it was temporary
                fds.push_back(os.open(filename, flags))
        for fd in open_fds:
            if sys.platform == 'darwin':
                import fcntl
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            if hasattr(os, 'posix_fadvise'):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
    if nfs_limits.num_slots == 0:
        max_size = 33_554_432
    else:
        max_size = min(max((nfs_limits.num_slots - 1) / num_threads, 1ULL) *
                       nfs_limits.request_size, 33_554_432ULL)
    if alignment > 1:
        max_size = max(max_size & ~(<unsigned long long> alignment - 1),
                       <unsigned long long> alignment)
    return max_size


cdef inline bint pread_all(
        const int fd,
        char* buffer,
        const unsigned long long size,
        const unsigned long long offset,
        const unsigned long long max_read_size,
        atomic_int& error,
        SigintChecker checker,
        unsigned long long request_size = 0) noexcept nogil:
    # Reads at least `size` bytes (requesting up to `request_size` if nonzero,
    # for aligned `O_DIRECT` reads that may extend past EOF), at most
    # `max_read_size` bytes at a time to allow interrupt checks. Returns
    # whether to keep going, i.e. False if this or any other thread
    # encountered an error or was interrupted
    cdef unsigned eagain_retries = 0, eio_retries = 0
    cdef unsigned long long total = 0, \
        target_size = request_size if request_size > size else size
    cdef long long bytes_read

    while total < size:
        bytes_read = pread(fd, buffer + total,
                           min(target_size - total, max_read_size),
                           offset + total)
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
            elif errno == EINVAL and total > 0 and request_size > size:
                # Previous aligned `O_DIRECT` read hit an unaligned EOF
                error.exchange(-1)
                return False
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


cdef inline bint pread_buffer(
        const int fd,
        uninitialized_vector[unsigned char]& buffer,
        const unsigned char*& data,
        const unsigned long long size,
        const unsigned long long offset,
        const unsigned long long max_read_size,
        const unsigned alignment,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read `size` bytes at `offset` into `buffer` and set `data` to their
    # start, using an aligned slice of `buffer` when `alignment > 1`
    cdef unsigned long long mask, offset_align, pad, aligned_offset, need, \
        aligned_size, address, aligned_address
    if alignment <= 1:
        if buffer.size() < size and not buffer.try_resize(size):
            error.exchange(-5)
            return False
        data = buffer.data()
        return pread_all(fd, <char*> data, size, offset, max_read_size, error,
                         checker)
    mask = <unsigned long long> alignment - 1
    # Align large reads to 256 KB so Linux's 1 MB `O_DIRECT` bios do not split
    # across NVMe `chunk_sectors` boundaries
    offset_align = 262_144 if size >= 4_194_304 and alignment < 262_144 \
        else alignment
    pad = offset & (offset_align - 1)
    aligned_offset = offset - pad
    need = pad + size
    aligned_size = (need + mask) & ~mask
    if buffer.size() < aligned_size + alignment and \
            not buffer.try_resize(aligned_size + alignment):
        error.exchange(-5)
        return False
    address = <unsigned long long> buffer.data()
    aligned_address = (address + mask) & ~mask
    data = <unsigned char*> aligned_address + pad
    return pread_all(fd, <char*> aligned_address, need, aligned_offset,
                     max_read_size, error, checker, aligned_size)


cdef inline bint pread_aligned(
        const int fd,
        char* destination,
        unsigned long long size,
        unsigned long long offset,
        const unsigned long long max_read_size,
        const unsigned alignment,
        uninitialized_vector[unsigned char]& scratch,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read `size` bytes at `offset` into `destination`, using `scratch` as an
    # aligned 1 MB bounce buffer when `alignment > 1`
    cdef unsigned long long mask, bounce_size, address, aligned_address, pad, \
        chunk, end_misalign, aligned_size
    cdef unsigned char* aligned_ptr
    if alignment <= 1 or size == 0:
        return pread_all(fd, destination, size, offset, max_read_size, error,
                         checker)
    mask = <unsigned long long> alignment - 1
    if ((<unsigned long long> destination | offset | size) & mask) == 0 and \
            (size < 1_048_576 or (offset & 1_048_575) == 0):
        return pread_all(fd, destination, size, offset, max_read_size, error,
                         checker)
    bounce_size = min(max_read_size, 1_048_576ULL)
    bounce_size = max(bounce_size & ~mask, <unsigned long long> alignment)
    if scratch.size() < bounce_size + alignment and \
            not scratch.try_resize(bounce_size + alignment):
        error.exchange(-5)
        return False
    address = <unsigned long long> scratch.data()
    aligned_address = (address + mask) & ~mask
    aligned_ptr = <unsigned char*> aligned_address
    while size > 0:
        pad = offset & mask
        chunk = min(size, bounce_size - pad)
        # End the first read on a 1 MB boundary so subsequent `O_DIRECT` reads
        # stay aligned to NVMe/RAID stripe sizes without extra bytes read
        if chunk < size and bounce_size >= 1_048_576:
            end_misalign = (offset + chunk) & 1_048_575
            if end_misalign < chunk:
                chunk -= end_misalign
        aligned_size = (pad + chunk + mask) & ~mask
        if not pread_all(fd, <char*> aligned_ptr, pad + chunk, offset - pad,
                         max_read_size, error, checker, aligned_size):
            return False
        memcpy(destination, aligned_ptr + pad, chunk)
        destination += chunk
        offset += chunk
        size -= chunk
    return True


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
