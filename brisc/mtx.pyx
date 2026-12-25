# Functionality for loading and saving Matrix Market (`.mtx` and `.mtx.gz`)
# files in parallel without SciPy

cimport numpy as np
np.import_array()
from cython.parallel cimport parallel, threadid
from libc.string cimport memcpy, memmove, memset
from libcpp.vector cimport vector
from .cyutils cimport CPU_PAUSE, SigintChecker, THREAD_STRIDE, copy_cast_to, \
    count_trailing_zeros, noinline_void, thread_yield, upper_bound
from .io cimport EINTR, NFSLimits, atomic_int, atomic_ull, \
    build_huffman_table, close_direct, copy_match, decode_symbol, errno, \
    find_nfs_limits, open_direct, pread_aligned, pwrite, read_uint, \
    refill_bits, refill_bits_fast, sleep_ms, take_bits
from .numa cimport uninitialized_vector
from .types cimport integer_or_floating, long_long_, unsigned_, \
    unsigned_gene, unsigned_or_double

import os
import re
import zlib
import numpy as np


cdef extern from * nogil:
    """
    #include <cstdio>
    #include <cstdlib>
    #include <charconv>

    // Not all compilers' standard libraries support floating-point numbers in
    // `from_chars()` and `to_chars()`
    #if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    static inline const char* parse_double(const char* text, const char* end,
                                           double& value) noexcept {
        std::from_chars_result result = std::from_chars(text, end, value);
        return result.ec == std::errc() ? result.ptr : text;
    }
    template<class T>
    static inline char* format_float(char* text, const T value) noexcept {
        return std::to_chars(text, text + 32, value).ptr;
    }
    #else
    static inline const char* parse_double(const char* text, const char*,
                                           double& value) noexcept {
        char* number_end;
        value = std::strtod(text, &number_end);
        return number_end;
    }
    template<class T>
    static inline char* format_float(char* text, const T value) noexcept {
        return text + std::snprintf(text, 32, sizeof(T) == 4 ? "%.9g" :
                                    "%.17g", static_cast<double>(value));
    }
    #endif
    static inline char* format_integer(char* text,
                                       const long long value) noexcept {
        return std::to_chars(text, text + 32, value).ptr;
    }
    """
    const char* parse_double(const char* text, const char* end, double& value)
    char* format_float(char* text, const float value)
    char* format_float(char* text, const double value)
    char* format_integer(char* text, const long long value)


# When reading a Matrix Market file, each buffer starts with the end of the
# previous block of text, since the first line of a block may start there. This
# is also as far back as gzip can refer to when copying earlier text.
cdef enum:
    HISTORY_SIZE = 32768


cdef struct HuffmanTables:
    # Each table has room for a full-size subtable for every two symbols. Put
    # `combined_table` first so its base address needs no offset in the loop.
    unsigned[2048] combined_table
    unsigned[2048 + 143 * 16] length_table
    unsigned[256 + 15 * 128] distance_table


cdef noinline_void read_huffman_tables(
        const unsigned block_type,
        const unsigned char*& source,
        const unsigned char* source_end,
        unsigned long long& bit_buffer,
        unsigned& num_bits,
        HuffmanTables& tables,
        int& status) noexcept nogil:
    # Build the tables for decoding a compressed block, reading its Huffman
    # codes from the start of the block unless it uses the fixed ones. Sets
    # `status` to 0, or -1 if the codes are invalid.
    cdef unsigned i, j, entry, length, count, value, num_lengths, \
        num_distances, num_code_lengths, bits, next_entry, is_literal, \
        next_is_literal, has_length, has_two_literals, literal_0, \
        num_literal_bits, num_code_bits, num_extra_bits
    cdef const unsigned char* code_length_order = \
        b'\x10\x11\x12\x00\x08\x07\x09\x06\x0a\x05\x0b\x04\x0c\x03\x0d\x02' \
        b'\x0e\x01\x0f'
    cdef unsigned[128] code_length_table
    cdef unsigned[32] entries
    cdef unsigned char[288 + 32] code_lengths

    status = -1
    if block_type == 1:  # fixed Huffman codes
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
            return
        memset(code_lengths, 0, 19)
        for i in range(num_code_lengths):
            refill_bits(source, source_end, bit_buffer, num_bits)
            code_lengths[code_length_order[i]] = \
                take_bits(3, bit_buffer, num_bits)
        if not build_huffman_table(
                code_lengths, 19, 7, False, code_length_table):
            return
        i = 0
        while i < num_lengths + num_distances:
            refill_bits(source, source_end, bit_buffer, num_bits)
            entry = decode_symbol(
                code_length_table, 7, bit_buffer, num_bits, value)
            count = 1
            if entry == 0 or (value == 16 and i == 0):
                return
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
                return
            memset(code_lengths + i, value, count)
            i += count
    else:
        return
    if not build_huffman_table(
            code_lengths, num_lengths, 11, False, tables.length_table) or \
            not build_huffman_table(code_lengths + num_lengths,
                                    num_distances, 8, True,
                                    tables.distance_table):
        return

    # Build a second table for the fast loop, where each entry combines up to
    # two literals, or an optional literal with the match length after it, if
    # they fit in 11 bits including the length's extra bits:
    # - bits 0-5: the number of bits to consume
    # - bit 6: does the entry need to be looked up in `length_table`?
    # - bit 7: is there a match length?
    # - bits 8-15: the first literal, if any
    # - bits 16-24: the match length (if bit 7 is set), or the second literal
    #   in bits 16-23 (if there are two literals)
    # - bits 30-31: the number of literals (0, 1, or 2)
    # Build 32 entries at a time in a local array, then copy them to `tables`:
    # the loop can only be vectorized if the compiler knows that it does not
    # modify `length_table`
    for i in range(0, 2048, 32):
        for j in range(32):
            entry = tables.length_table[i + j]
            is_literal = entry >> 31
            num_literal_bits = (entry & 255) * is_literal
            bits = (i + j) >> num_literal_bits
            next_entry = tables.length_table[bits]
            next_is_literal = next_entry >> 31
            num_extra_bits = (next_entry >> 24) & 15
            num_code_bits = (next_entry & 255) - num_extra_bits
            count = num_literal_bits + (next_entry & 255)
            length = ((next_entry >> 8) & 511) + \
                ((bits >> num_code_bits) & ((1U << num_extra_bits) - 1))
            has_length = (next_entry - 1 < 0x1FFFFFFFU) & (count <= 11)
            has_two_literals = is_literal & next_is_literal & (count <= 11)
            literal_0 = (entry & 65280) * is_literal
            entries[j] = \
                (is_literal << 30) | (length << 16) | literal_0 | 128 | count \
                if has_length else 0x80000000U | ((next_entry & 65280) << 8) \
                | literal_0 | count if has_two_literals else \
                0x40000000U | literal_0 | num_literal_bits \
                if is_literal else 64
        memcpy(&tables.combined_table[i], entries, sizeof(entries))

    status = 0


cdef noinline_void decode_symbols(
        const unsigned char*& source_reference,
        const unsigned char* fast_source_end,
        unsigned char*& output_reference,
        const unsigned char* output_start,
        const unsigned char* fast_output_end,
        unsigned long long& bit_buffer_reference,
        unsigned& num_bits_reference,
        const HuffmanTables& tables,
        int& status) noexcept nogil:
    # Decode a compressed block until its end (setting `status` to 1), or until
    # reaching `fast_source_end` or `fast_output_end` (setting it to 0). Sets
    # `status` to -1 if the block is corrupted. Reads up to 16 bytes past
    # `fast_source_end`, and writes up to 280 bytes past `fast_output_end`. Not
    # inlined, since the fast loop is measurably slower when it shares
    # registers with the code around it.
    cdef unsigned short two_literals
    cdef unsigned i, entry, length, distance = 0, \
        num_bits = num_bits_reference
    cdef unsigned long long bit_buffer = bit_buffer_reference
    cdef const unsigned char* source = source_reference
    cdef unsigned char* output = output_reference

    status = 0

    # Fast loop, used until near the end of the input or output. Bits of
    # `bit_buffer` past the first `num_bits` are always either zero or the
    # stream's actual next bits, so they do not need to be masked out.
    while source < fast_source_end and output < fast_output_end:
        refill_bits_fast(source, bit_buffer, num_bits)

        # Decode up to three table entries (up to six literals), until reaching
        # a length
        length = 0
        for i in range(3):
            entry = tables.combined_table[bit_buffer & 2047]
            if entry & 64:
                break
            two_literals = entry >> 8
            memcpy(output, &two_literals, 2)
            output += entry >> 30
            take_bits(entry & 63, bit_buffer, num_bits)
            if entry & 128:
                length = (entry >> 16) & 511
                break
        if entry & 64:
            entry = decode_symbol(
                tables.length_table, 11, bit_buffer, num_bits, length)
            if entry & 0x80000000U:
                output[0] = entry >> 8
                output += 1
                continue
            if entry & 0x20000000U:
                status = 1
                break
        elif length == 0:
            continue

        # Decode a distance, which needs up to 28 bits
        if num_bits < 28:
            refill_bits_fast(source, bit_buffer, num_bits)
        decode_symbol(tables.distance_table, 8, bit_buffer, num_bits, distance)
        if distance == 0 or \
                distance > <unsigned long long> (output - output_start):
            status = -1
            return

        copy_match(output, distance, length)
        output += length
    source_reference = source
    output_reference = output
    bit_buffer_reference = bit_buffer
    num_bits_reference = num_bits


cdef struct GzipStream:
    int fd
    unsigned long long file_offset, file_size, input_size, bit_buffer
    unsigned num_bits, num_members, stage, stored_size, alignment
    bint is_final
    unsigned char* input
    const unsigned char* source
    const unsigned char* source_end
    HuffmanTables tables


# Part of a gzip member that was decompressed by one thread
cdef struct GzipPiece:
    unsigned long long size
    unsigned checksum, expected_checksum, expected_size
    bint is_end


# The lines that end within a block of text, as parsed by one thread. `runs`
# are consecutive lines with the same major index.
cdef struct MtxBlock:
    unsigned long long index, first_line, num_lines, runs_start, runs_end, \
        pieces_start, pieces_end


cdef struct MtxRun:
    unsigned long long start
    unsigned major


# How far the threads have got through the file. Threads take turns to update
# this, in order of the blocks they are reading.
cdef struct MtxProgress:
    unsigned long long num_lines, history_size
    bint is_finished


cdef void _raise_error(const int error_code) except *:
    if error_code == -1:
        error_message = 'unexpected end of .mtx file; the file is truncated'
        raise EOFError(error_message)
    elif error_code == -2:
        error_message = 'corrupted gzip data in .mtx.gz file'
        raise ValueError(error_message)
    elif error_code == -3:
        error_message = (
            'the .mtx file has a corrupted line, or an index or count that is '
            'negative or out of bounds')
        raise ValueError(error_message)
    elif error_code == -4:
        error_message = \
            'the .mtx file has a count of more than 4,294,967,295 (UINT32_MAX)'
        raise OverflowError(error_message)
    elif error_code == -5:
        raise MemoryError()
    elif error_code == -6:
        error_message = \
            'the .mtx file has a different number of lines than expected'
        raise ValueError(error_message)
    else:
        error_message = f'.mtx file I/O failed: {os.strerror(error_code)}'
        raise OSError(error_code, error_message)


cdef inline bint wait_for_turn(
        atomic_ull& turn,
        const unsigned long long index,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Wait until `turn` reaches `index`. Returns False if any thread
    # encountered an error or was interrupted.
    cdef unsigned spins = 0
    cdef unsigned long long current
    while True:
        current = turn.load()
        if current == index:
            return not error.load()
        CPU_PAUSE()
        spins += 1
        if spins % 1024 == 0:
            if error.load() or checker.interrupted():
                return False
            # Sleep if turns are slow and the next turn is another thread's
            if spins > 65536 and current + 1 < index:
                sleep_ms(1)
            else:
                thread_yield()


cdef void build_crc32_table(vector[unsigned]& table) noexcept nogil:
    # `table[256 * i + j]` is the checksum of the byte `j`, then `i` zeros
    cdef unsigned i, j, value
    for i in range(256):
        value = i
        for j in range(8):
            value = (value >> 1) ^ (0xEDB88320U * (value & 1))
        table[i] = value
    for i in range(256, 2048):
        value = table[i - 256]
        table[i] = (value >> 8) ^ table[value & 255]


cdef unsigned crc32(
        const unsigned char* data,
        const unsigned long long size,
        const vector[unsigned]& table) noexcept nogil:
    # Calculate gzip's checksum, 8 bytes at a time
    cdef unsigned checksum = ~0U
    cdef unsigned long long i, word
    for i in range(0, size & ~7ULL, 8):
        memcpy(&word, data + i, 8)
        word ^= checksum
        checksum = table[1792 + (word & 255)] ^ \
            table[1536 + ((word >> 8) & 255)] ^ \
            table[1280 + ((word >> 16) & 255)] ^ \
            table[1024 + ((word >> 24) & 255)] ^ \
            table[768 + ((word >> 32) & 255)] ^ \
            table[512 + ((word >> 40) & 255)] ^ \
            table[256 + ((word >> 48) & 255)] ^ table[word >> 56]
    for i in range(size & ~7ULL, size):
        checksum = (checksum >> 8) ^ table[(checksum ^ data[i]) & 255]
    return ~checksum


cdef unsigned multiply_crc32(unsigned a, unsigned b) noexcept nogil:
    # Multiply two polynomials modulo the checksum's polynomial
    cdef unsigned product = 0
    while a != 0:
        if a & 0x80000000U:
            product ^= b
        a <<= 1
        b = (b >> 1) ^ (0xEDB88320U * (b & 1))
    return product


cdef unsigned combine_crc32(
        unsigned checksum_1,
        const unsigned checksum_2,
        unsigned long long size_2) noexcept nogil:
    # Get the checksum of two pieces of data, given the checksum of each and
    # the size of the second. Appending a byte multiplies the first's by x^8.
    cdef unsigned power = 1U << 23
    while size_2 > 0:
        if size_2 & 1:
            checksum_1 = multiply_crc32(checksum_1, power)
        power = multiply_crc32(power, power)
        size_2 >>= 1
    return checksum_1 ^ checksum_2


cdef bint read_gzip_header(
        const unsigned char*& source,
        const unsigned char* source_end) noexcept nogil:
    # Skip over the header of a gzip member. Returns whether it is valid.
    cdef unsigned flags, i
    if source_end - source < 10 or source[0] != 31 or source[1] != 139 or \
            source[2] != 8:
        return False
    flags = source[3]
    source += 10
    if flags & 4:  # extra field
        if source_end - source < 2:
            return False
        source += 2 + read_uint(source, 2)
    for i in range(3, 5):  # file name and comment
        if flags & (1 << i):
            while source < source_end and source[0] != 0:
                source += 1
            source += 1
    if flags & 2:  # header checksum
        source += 2
    return source < source_end


cdef bint decompress_gzip(
        GzipStream& stream,
        const unsigned char* output_start,
        unsigned char*& output,
        const unsigned char* output_target,
        uninitialized_vector[GzipPiece]& pieces,
        uninitialized_vector[unsigned char]& scratch,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Decompress more of a gzip file until reaching `output_target`, or up to
    # 280 bytes past it, or the end of the file. Matches may refer as far back
    # as `output_start`. Returns False on error.
    cdef int status
    cdef unsigned block_type
    cdef unsigned long long size
    cdef const unsigned char* fast_source_end
    cdef const unsigned char* piece_start = output
    cdef GzipPiece piece

    # Each stage needs much less input than this at once, except for reading
    # uncompressed data
    cdef unsigned long long min_input_size = 1 << 17

    while output < output_target and stream.stage != 5:
        if stream.source_end < stream.source + min_input_size and \
                stream.file_offset < stream.file_size:
            # Keep 8 bytes that were already read, since they may still be in
            # the bit buffer
            size = stream.source_end - stream.source + 8
            memmove(stream.input, stream.source - 8, size)
            stream.source = stream.input + 8
            stream.source_end = stream.input + size
            size = min(stream.input_size - size,
                       stream.file_size - stream.file_offset)
            if not pread_aligned(
                    stream.fd, <char*> stream.source_end, size,
                    stream.file_offset, size, stream.alignment, scratch, error,
                    checker):
                return False
            stream.source_end += size
            stream.file_offset += size
            if stream.file_offset == stream.file_size:
                memset(<unsigned char*> stream.source_end, 0, 64)
        if stream.stage == 0:  # start of member, or end of file
            if stream.num_members > 0 and stream.source[0] == 0:
                stream.stage = 5
                break
            if not read_gzip_header(stream.source, stream.source_end):
                error.exchange(-2)
                return False
            stream.num_members += 1
            stream.stage = 1
        elif stream.stage == 1:  # start of block
            refill_bits(stream.source, stream.source_end, stream.bit_buffer,
                        stream.num_bits)
            stream.is_final = \
                take_bits(1, stream.bit_buffer, stream.num_bits)
            block_type = take_bits(2, stream.bit_buffer, stream.num_bits)
            if block_type == 0:
                stream.source -= stream.num_bits >> 3
                stream.bit_buffer = 0
                stream.num_bits = 0
                stream.stored_size = read_uint(stream.source, 2)
                if (stream.stored_size ^ 65535) != \
                        read_uint(stream.source + 2, 2):
                    error.exchange(-2)
                    return False
                stream.source += 4
                stream.stage = 3
            else:
                read_huffman_tables(
                    block_type, stream.source, stream.source_end,
                    stream.bit_buffer, stream.num_bits, stream.tables, status)
                if status < 0:
                    error.exchange(-2)
                    return False
                stream.stage = 2
        elif stream.stage == 2:  # compressed block
            # At the end of the file, `source` can be up to 8 bytes ahead of
            # the bits that have been used
            fast_source_end = stream.source_end + 8 \
                if stream.file_offset == stream.file_size else \
                stream.source_end - 32
            decode_symbols(
                stream.source, fast_source_end, output, output_start,
                output_target, stream.bit_buffer, stream.num_bits,
                stream.tables, status)
            if status < 0 or \
                    status == 0 and stream.source >= fast_source_end and \
                    stream.file_offset == stream.file_size:
                error.exchange(-2 if status < 0 else -1)
                return False
            if status == 1:
                stream.stage = 4 if stream.is_final else 1
        elif stream.stage == 3:  # uncompressed block
            if stream.source >= stream.source_end:
                error.exchange(-1)
                return False
            size = min(
                min(<unsigned long long> stream.stored_size,
                    <unsigned long long> (stream.source_end - stream.source)),
                <unsigned long long> (output_target - output))
            memcpy(output, stream.source, size)
            stream.source += size
            stream.stored_size -= size
            output += size
            if stream.stored_size == 0:
                stream.stage = 4 if stream.is_final else 1
        else:  # end of member
            stream.source -= stream.num_bits >> 3
            stream.bit_buffer = 0
            stream.num_bits = 0
            if stream.source + 8 > stream.source_end:
                error.exchange(-1)
                return False
            piece.size = output - piece_start
            piece.expected_checksum = read_uint(stream.source, 4)
            piece.expected_size = read_uint(stream.source + 4, 4)
            piece.is_end = True
            if not pieces.try_resize(pieces.size() + 1):
                error.exchange(-5)
                return False
            pieces[pieces.size() - 1] = piece
            piece_start = output
            stream.source += 8
            stream.stage = 0
    if output > piece_start:
        piece.size = output - piece_start
        piece.is_end = False
        if not pieces.try_resize(pieces.size() + 1):
            error.exchange(-5)
            return False
        pieces[pieces.size() - 1] = piece
    return True


cdef inline unsigned long long parse_integer(
        const unsigned char*& text,
        bint& is_valid) noexcept nogil:
    # Parse a non-negative integer and advance `text` past it. Most are under 8
    # digits, so find where the digits end and convert them all at once.
    cdef unsigned num_digits
    cdef unsigned long long word, non_digits, value
    memcpy(&word, text, 8)
    non_digits = \
        ((word & 0xF0F0F0F0F0F0F0F0ULL) ^ 0x3030303030303030ULL) | \
        (((word + 0x0606060606060606ULL) & 0xF0F0F0F0F0F0F0F0ULL) ^
         0x3030303030303030ULL)
    if non_digits != 0:
        num_digits = count_trailing_zeros(non_digits) >> 3
        is_valid &= num_digits > 0
        text += num_digits
        word = (word << ((64 - 8 * num_digits) & 63)) & 0x0F0F0F0F0F0F0F0FULL
        word = (word * 2561) >> 8
        word = ((word & 0x00FF00FF00FF00FFULL) * 6553601) >> 16
        return ((word & 0x0000FFFF0000FFFFULL) * 42949672960001ULL) >> 32
    num_digits = 0
    value = 0
    while 48 <= text[0] <= 57:
        value = 10 * value + (text[0] - 48)
        text += 1
        num_digits += 1
    is_valid &= num_digits < 19
    return value


cdef inline void skip_separator(
        const unsigned char*& text,
        bint& is_valid) noexcept nogil:
    is_valid &= text[0] == 32 or text[0] == 9
    text += 1
    while text[0] == 32 or text[0] == 9:
        text += 1


# The text of the previous line's major index and the separator after it, to
# avoid parsing the same index again
cdef struct MajorIndex:
    unsigned long long[2] text, mask
    unsigned size, value


cdef inline bint parse_major(
        const unsigned char*& text,
        MajorIndex& major,
        bint& is_valid) noexcept nogil:
    # Parse a line's major index. Returns whether it differs from the last one.
    cdef unsigned i
    cdef unsigned long long value
    cdef unsigned long long[2] words
    cdef const unsigned char* start = text
    memcpy(words, text, 16)
    if ((words[0] ^ major.text[0]) & major.mask[0]) | \
            ((words[1] ^ major.text[1]) & major.mask[1]) == 0:
        text += major.size
        while text[0] == 32 or text[0] == 9:
            text += 1
        return False
    value = parse_integer(text, is_valid) - 1
    major.size = text - start + 1
    skip_separator(text, is_valid)
    is_valid &= value < 2_147_483_647 and major.size <= 16
    major.value = value
    for i in range(2):
        major.mask[i] = \
            0 if major.size <= 8 * i else ~0ULL if major.size >= 8 * i + 8 \
            else (1ULL << (8 * (major.size - 8 * i))) - 1
        major.text[i] = words[i] & major.mask[i]
    return True


cdef inline bint parse_value(
        const unsigned char*& text,
        const unsigned char* text_end,
        unsigned_or_double* value,
        unsigned long long& all_bits,
        bint& is_valid) noexcept nogil:
    # Parse the last number on a line and the end of the line. Returns whether
    # the whole line was valid.
    cdef bint is_integer = True
    cdef unsigned long long integer
    cdef double number
    cdef const unsigned char* start = text
    integer = parse_integer(text, is_integer)
    if unsigned_or_double is unsigned_:
        value[0] = integer
        all_bits |= integer
        is_valid &= is_integer
    else:
        value[0] = integer
        if not is_integer or text[0] == 46 or text[0] == 69 or \
                text[0] == 101:
            text = <const unsigned char*> parse_double(
                <const char*> start, <const char*> text_end, number)
            is_valid &= text != start
            value[0] = number
    if text[0] != 10:
        while text[0] == 32 or text[0] == 9 or text[0] == 13:
            text += 1
        is_valid &= text[0] == 10
    text += 1
    return is_valid


cdef noinline_void parse_mtx_block(
        const unsigned char* text,
        const unsigned char* text_end,
        const bint major_first,
        const unsigned num_major,
        const unsigned num_minor,
        MtxBlock& block,
        uninitialized_vector[MtxRun]& runs,
        unsigned& all_sorted,
        unsigned_gene[::1] indices,
        unsigned_or_double[::1] data,
        atomic_int& error) noexcept nogil:
    # Parse the lines of a block. Each is a row, a column, and a value.
    cdef bint is_new, is_valid = True, is_sorted = True
    cdef unsigned previous = 0
    cdef unsigned long long i, minor, all_bits = 0, \
        num_runs = runs.size()
    cdef MajorIndex major
    memset(&major, 0, sizeof(major))
    major.mask[0] = ~0ULL  # never matches, since the text is zero
    block.runs_start = num_runs
    if not runs.try_resize(num_runs + block.num_lines):
        error.exchange(-5)
        return
    if major_first:
        for i in range(block.first_line, block.first_line + block.num_lines):
            while text[0] == 32:
                text += 1
            is_new = parse_major(text, major, is_valid)
            minor = parse_integer(text, is_valid) - 1
            skip_separator(text, is_valid)
            is_valid &= minor < num_minor and major.value < num_major
            if not parse_value(text, text_end, &data[i], all_bits, is_valid):
                error.exchange(-3)
                return
            indices[i] = minor
            is_sorted &= is_new | (minor > previous)
            previous = minor
            if is_new:
                runs[num_runs].start = i
                runs[num_runs].major = major.value
                num_runs += 1
    else:
        for i in range(block.first_line, block.first_line + block.num_lines):
            while text[0] == 32:
                text += 1
            minor = parse_integer(text, is_valid) - 1
            skip_separator(text, is_valid)
            is_new = parse_major(text, major, is_valid)
            is_valid &= minor < num_minor and major.value < num_major
            if not parse_value(text, text_end, &data[i], all_bits, is_valid):
                error.exchange(-3)
                return
            indices[i] = minor
            is_sorted &= is_new | (minor > previous)
            previous = minor
            if is_new:
                runs[num_runs].start = i
                runs[num_runs].major = major.value
                num_runs += 1
    if all_bits >> 32:
        error.exchange(-4)
    all_sorted &= is_sorted
    runs.try_resize(num_runs)
    block.runs_end = num_runs


cdef void read_mtx_blocks(
        const int fd,
        const unsigned long long file_size,
        const unsigned long long header_size,
        const unsigned long long max_read_size,
        const unsigned alignment,
        const bint major_first,
        const unsigned num_major,
        const unsigned num_minor,
        const vector[unsigned]& crc32_table,
        GzipStream& stream,
        unsigned char[::1] history,
        MtxProgress& progress,
        uninitialized_vector[unsigned char]& text_buffer,
        uninitialized_vector[unsigned char]& scratch,
        uninitialized_vector[MtxRun]& runs,
        uninitialized_vector[MtxBlock]& blocks,
        uninitialized_vector[GzipPiece]& pieces,
        unsigned& all_sorted,
        unsigned_gene[::1] indices,
        unsigned_or_double[::1] data,
        atomic_ull& next_block,
        atomic_ull& turn,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Read blocks of text and parse the lines that end in them, until reaching
    # the end of the file. To know where to store each line without waiting for
    # the blocks before it to be parsed, threads take turns to count the lines
    # in their blocks.
    cdef bint is_finished
    cdef unsigned i
    cdef unsigned long long start, end, size, num_lines, \
        block_size = 1 << 22, num_entries = data.shape[0]
    cdef unsigned char* buffer
    cdef unsigned char* text_start
    cdef unsigned char* text_end
    cdef const unsigned char* source
    cdef const unsigned char* line_start
    cdef MtxBlock block
    cdef GzipPiece* piece

    if not text_buffer.try_resize(HISTORY_SIZE + block_size + 512):
        error.exchange(-5)
        return
    while True:
        block.index = next_block.fetch_add(1)
        block.pieces_start = pieces.size()
        buffer = text_buffer.data()
        text_start = buffer + HISTORY_SIZE
        if stream.fd == -1:
            # Read the block, along with the end of the one before
            start = header_size + block.index * block_size
            end = min(start + block_size, file_size)
            size = min(start - header_size, 1024ULL)
            is_finished = start >= file_size
            if is_finished:
                text_end = text_start
                size = 0
            else:
                if not pread_aligned(
                        fd, <char*> text_start - size, end - start + size,
                        start - size, max_read_size, alignment, scratch, error,
                        checker):
                    return
                text_end = text_start + (end - start)
                if end == file_size and (text_end - 1)[0] != 10:
                    text_end[0] = 10
                    text_end += 1
            text_start[-<long long> size - 1] = 10
        else:
            if not wait_for_turn(turn, block.index, error, checker):
                return
            is_finished = progress.is_finished
            size = progress.history_size
            text_end = text_start
            memcpy(text_start - size, &history[HISTORY_SIZE - size], size)
            if size < HISTORY_SIZE:
                text_start[-<long long> size - 1] = 10
            if not is_finished:
                if not decompress_gzip(
                        stream, text_start - size, text_end,
                        text_start + block_size, pieces, scratch, error,
                        checker):
                    return
                progress.is_finished = stream.stage == 5
                size = min(size + (text_end - text_start),
                           <unsigned long long> HISTORY_SIZE)
                memcpy(&history[HISTORY_SIZE - size], text_end - size, size)
                progress.history_size = size
                if progress.is_finished and size > 0 and \
                        (text_end - 1)[0] != 10:
                    text_end[0] = 10
                    text_end += 1
        memset(text_end, 0, 64)
        num_lines = 0
        for start in range(<unsigned long long> (text_end - text_start)):
            num_lines += text_start[start] == 10
        if stream.fd == -1 and \
                not wait_for_turn(turn, block.index, error, checker):
            return
        if stream.fd != -1 and block.index == 0:
            # The first block of a gzip file starts with the file's header
            line_start = text_start + header_size
            if line_start > text_end:
                error.exchange(-2)
                return
            for start in range(header_size):
                num_lines -= text_start[start] == 10
        else:
            line_start = NULL
        block.first_line = progress.num_lines
        progress.num_lines += num_lines
        turn.store(block.index + 1)
        if is_finished:
            return
        if line_start == NULL:
            # Find the start of the first line that ends in this block
            line_start = text_start
            while (line_start - 1)[0] != 10:
                line_start -= 1
                if line_start == buffer or line_start == \
                        text_start - 1024 and stream.fd == -1:
                    error.exchange(-3)
                    return

        # Ignore blank lines at the end of the file
        block.num_lines = num_lines
        if block.first_line + num_lines > num_entries:
            block.num_lines = num_entries - block.first_line \
                if block.first_line < num_entries else 0
            source = text_end
            for start in range(num_lines - block.num_lines):
                source -= 1
                while source > line_start and (
                        (source - 1)[0] == 32 or (source - 1)[0] == 13):
                    source -= 1
                if source > line_start and (source - 1)[0] != 10:
                    error.exchange(-6)
                    return
        parse_mtx_block(line_start, text_end, major_first, num_major,
                        num_minor, block, runs, all_sorted, indices, data,
                        error)
        if error.load() or checker.interrupted():
            return

        # Calculate the checksums of the text that this thread decompressed
        block.pieces_end = pieces.size()
        start = 0
        for i in range(block.pieces_start, block.pieces_end):
            piece = &pieces[i]
            piece.checksum = crc32(text_start + start, piece.size, crc32_table)
            start += piece.size
        if not blocks.try_resize(blocks.size() + 1):
            error.exchange(-5)
            return
        blocks[blocks.size() - 1] = block


def read_mtx_header(str filename):
    """
    Read the header of a Matrix Market file, and some of the lines after it.

    Args:
        filename: the name of the `.mtx` or `.mtx.gz` file

    Returns:
        A tuple of the number of rows, the number of columns, the number of
        entries, whether the entries are integers, whether they appear to be
        ordered by row instead of by column, and the size of the header.
    """
    cdef unsigned long long text_size = 1 << 17
    cdef uninitialized_vector[unsigned char] input_buffer, text_buffer, scratch
    cdef uninitialized_vector[GzipPiece] pieces
    cdef unsigned char* text_end
    cdef GzipStream stream
    cdef SigintChecker checker
    cdef atomic_int error

    with open(filename, 'rb') as f:
        text = f.read(text_size)
        if text.startswith(b'\x1f\x8b'):
            error.store(0)
            memset(&stream, 0, sizeof(stream))
            stream.fd = f.fileno()
            stream.file_size = os.path.getsize(filename)
            stream.input_size = 1 << 18
            input_buffer.resize(stream.input_size + 64)
            memset(input_buffer.data(), 0, 8)
            stream.input = input_buffer.data()
            stream.source = stream.source_end = stream.input + 8
            text_buffer.resize(text_size + 512)
            text_end = text_buffer.data()
            with SigintChecker() as checker, nogil:
                decompress_gzip(stream, text_buffer.data(), text_end,
                                text_buffer.data() + text_size, pieces,
                                scratch, error, checker)
            if error.load():
                _raise_error(error.load())
            text = text_buffer.data()[:text_end - text_buffer.data()]

    header = re.match(rb'(?:%.*\n|\s*\n)*(.*)\n?', text)
    banner = re.match(
        rb'%%MatrixMarket\s+matrix\s+coordinate\s+'
        rb'(integer|unsigned-integer|real)\s+general\s*\n', text,
        re.IGNORECASE)
    if banner is None:
        line = text[:1024].partition(b'\n')[0].decode(errors='replace')
        error_message = (
            f"{filename!r} must start with '%%MatrixMarket matrix coordinate "
            f"integer general' (or 'real' instead of 'integer'), but starts "
            f"with {line.rstrip()!r}")
        raise ValueError(error_message)
    size = [int(n) if n.isdigit() else -1 for n in header[1].split()]
    if len(size) != 3 or min(size) < 0 or max(size[:2]) > 2_147_483_647:
        line = header[1][:1024].decode(errors='replace')
        error_message = (
            f'{filename!r} has missing or invalid numbers of rows, columns '
            f'and entries: {line.rstrip()!r}')
        raise ValueError(error_message)

    # The last line may be cut off, so skip it
    lines = text[header.end():].rpartition(b'\n')[0].split(b'\n')
    lines = [line.split() for line in lines]
    rows, columns = [[int(line[i]) for line in lines
                      if len(line) == 3 and line[i].isdigit()]
                     for i in range(2)]
    by_row = rows == sorted(rows) and columns != sorted(columns)
    return *size, banner[1].lower() != b'real', by_row, header.end()


def read_mtx_body(
        str filename,
        const unsigned long long header_size,
        const bint major_first,
        const unsigned num_minor,
        unsigned_gene[::1] indices,
        unsigned_or_double[::1] data,
        long long[::1] indptr,
        const unsigned num_threads):
    """
    Read a Matrix Market file, other than its header, in parallel.

    Args:
        filename: the name of the `.mtx` or `.mtx.gz` file
        header_size: the size of the file's header, once decompressed
        major_first: whether each line starts with its major index
        num_minor: the length of the minor axis
        indices: the array to store the minor indices in
        data: the array to store the counts in
        indptr: the array to store the index pointers in
        num_threads: the number of threads to use

    Returns:
        `None` if the lines were ordered by major index. Otherwise, `indptr` is
        not filled in, and two arrays are returned instead: the start of each
        run of lines with the same major index, and the major index. Also
        returns whether the minor indices are sorted and without duplicates.
    """
    cdef bint is_ordered = True, is_sorted = True
    cdef unsigned thread_index, i, num_major = indptr.shape[0] - 1, \
        alignment = 1, checksum = 0, member_size = 0
    cdef unsigned long long j, max_read_size, num_blocks = 0, num_runs = 0, \
        next_major = 0, history_size = HISTORY_SIZE
    cdef uninitialized_vector[unsigned char] input_buffer
    cdef vector[unsigned] crc32_table
    cdef vector[uninitialized_vector[unsigned char]] text_buffers, \
        scratch_buffers
    cdef vector[uninitialized_vector[MtxRun]] runs
    cdef vector[uninitialized_vector[MtxBlock]] thread_blocks
    cdef vector[uninitialized_vector[GzipPiece]] pieces
    cdef vector[MtxBlock] blocks
    cdef vector[unsigned] block_threads, all_sorted
    cdef unsigned char[::1] history = np.zeros(history_size, dtype=np.uint8)
    cdef unsigned long long[::1] run_starts
    cdef unsigned[::1] run_majors
    cdef int flags
    cdef vector[int] fds
    cdef NFSLimits nfs_limits
    cdef GzipStream stream
    cdef GzipPiece piece
    cdef MtxProgress progress
    cdef MtxBlock block
    cdef MtxRun run
    cdef SigintChecker checker
    cdef atomic_int error
    cdef atomic_ull next_block, turn

    error.store(0)
    next_block.store(0)
    turn.store(0)
    crc32_table.resize(2048)
    build_crc32_table(crc32_table)
    text_buffers.resize(num_threads)
    scratch_buffers.resize(num_threads)
    runs.resize(num_threads)
    thread_blocks.resize(num_threads)
    pieces.resize(num_threads)
    all_sorted.resize(num_threads * THREAD_STRIDE, 1)
    memset(&progress, 0, sizeof(progress))
    stream.fd = -1
    find_nfs_limits(filename, nfs_limits)
    file_size = os.path.getsize(filename)
    with open(filename, 'rb') as f:
        is_gzipped = f.read(2) == b'\x1f\x8b'
    try:
        if is_gzipped:
            # Only one thread at a time decompresses
            max_read_size = open_direct(
                filename, os.O_RDONLY, nfs_limits, 1, flags, fds, alignment)
            memset(&stream, 0, sizeof(stream))
            stream.fd = fds[0]
            stream.alignment = alignment
            stream.file_size = file_size
            stream.input_size = 1 << 23
            input_buffer.resize(stream.input_size + 64)
            memset(input_buffer.data(), 0, 8)
            stream.input = input_buffer.data()
            stream.source = stream.source_end = stream.input + 8
        else:
            max_read_size = open_direct(
                filename, os.O_RDONLY, nfs_limits, num_threads, flags, fds,
                alignment)
        j = file_size
        with SigintChecker() as checker, nogil, \
                parallel(num_threads=num_threads):
            thread_index = threadid()
            read_mtx_blocks(
                fds[thread_index % fds.size()], j, header_size, max_read_size,
                alignment, major_first, num_major, num_minor, crc32_table,
                stream, history, progress, text_buffers[thread_index],
                scratch_buffers[thread_index], runs[thread_index],
                thread_blocks[thread_index], pieces[thread_index],
                all_sorted[thread_index * THREAD_STRIDE], indices, data,
                next_block, turn, error, checker)
    finally:
        close_direct(fds)
    if error.load():
        _raise_error(error.load())
    if progress.num_lines < <unsigned long long> data.shape[0]:
        _raise_error(-6)

    # Put the blocks back in order
    for thread_index in range(num_threads):
        num_blocks += thread_blocks[thread_index].size()
        num_runs += runs[thread_index].size()
        is_sorted &= all_sorted[thread_index * THREAD_STRIDE] != 0
    blocks.resize(num_blocks)
    block_threads.resize(num_blocks)
    for thread_index in range(num_threads):
        for j in range(thread_blocks[thread_index].size()):
            block = thread_blocks[thread_index][j]
            blocks[block.index] = block
            block_threads[block.index] = thread_index

    # Verify the checksums
    for i in range(num_blocks):
        for j in range(blocks[i].pieces_start, blocks[i].pieces_end):
            piece = pieces[block_threads[i]][j]
            checksum = combine_crc32(checksum, piece.checksum, piece.size)
            member_size += piece.size
            if piece.is_end:
                if checksum != piece.expected_checksum or \
                        member_size != piece.expected_size:
                    _raise_error(-2)
                checksum = 0
                member_size = 0

    # Get `indptr` from the start of each run. Runs may continue from one block
    # to the next.
    for i in range(num_blocks):
        for j in range(blocks[i].runs_start, blocks[i].runs_end):
            run = runs[block_threads[i]][j]
            if run.major + 1 == next_major and j == blocks[i].runs_start:
                is_sorted &= indices[run.start] > indices[run.start - 1]
            elif run.major < next_major:
                is_ordered = False
                break
            while next_major <= run.major:
                indptr[next_major] = run.start
                next_major += 1
        if not is_ordered:
            break
    if is_ordered:
        while next_major <= num_major:
            indptr[next_major] = data.shape[0]
            next_major += 1
        return None, is_sorted

    starts = np.empty(num_runs + 1, dtype=np.uint64)
    majors = np.empty(num_runs, dtype=np.uint32)
    run_starts = starts
    run_majors = majors
    num_runs = 0
    for i in range(num_blocks):
        for j in range(blocks[i].runs_start, blocks[i].runs_end):
            run = runs[block_threads[i]][j]
            run_starts[num_runs] = run.start
            run_majors[num_runs] = run.major
            num_runs += 1
    run_starts[num_runs] = data.shape[0]
    return (starts.astype(np.int64), majors), False


cdef inline unsigned format_index(
        const unsigned index,
        unsigned char* text) noexcept nogil:
    # Write a 1-based index and a space. Returns the length of the text.
    cdef char* end = \
        format_integer(<char*> text, <long long> index + 1)
    end[0] = 32
    return end + 1 - <char*> text


cdef noinline_void format_mtx_block(
        const unsigned long long start,
        const unsigned long long end,
        const unsigned* minor,
        const integer_or_floating* values,
        const long long[::1] indptr,
        const unsigned char[:, ::1] index_text,
        const unsigned char[::1] index_sizes,
        const unsigned char[:, ::1] value_text,
        const unsigned char[::1] value_sizes,
        unsigned char*& text) noexcept nogil:
    # Write a line for each count from `start` to `end`: the 1-based gene and
    # cell, and the count. Most of the text is copied: genes and small counts
    # from tables, and the cell from the line before.
    cdef unsigned cell, cell_size, small_value
    cdef unsigned long long i, cell_end
    cdef integer_or_floating value
    cdef unsigned char[32] cell_text
    cell = upper_bound(&indptr[0], &indptr[0] + indptr.shape[0],
                       <long long> start) - &indptr[0] - 1
    i = start
    while i < end:
        cell_size = format_index(cell, cell_text)
        cell_end = min(<unsigned long long> indptr[cell + 1], end)
        for i in range(i, cell_end):
            memcpy(text, &index_text[minor[i - start], 0], 16)
            text += index_sizes[minor[i - start]]
            memcpy(text, cell_text, 16)
            text += cell_size
            value = values[i - start]
            if value >= <integer_or_floating> 0 and \
                    value < <integer_or_floating> 1000 and \
                    value == <integer_or_floating> <unsigned> value:
                small_value = <unsigned> value
                memcpy(text, &value_text[small_value, 0], 4)
                text += value_sizes[small_value]
            else:
                if integer_or_floating is long_long_:
                    text = <unsigned char*> format_integer(<char*> text, value)
                else:
                    text = <unsigned char*> format_float(<char*> text, value)
                text[0] = 10
                text += 1
        i = cell_end
        cell += 1


cdef bint deflate(
        const unsigned char* data,
        const unsigned long long size,
        const unsigned compression_level,
        uninitialized_vector[unsigned char]& output) noexcept with gil:
    # Compress `data` into a gzip member. zlib releases the GIL while
    # compressing.
    cdef const unsigned char[::1] compressed
    try:
        compressed = zlib.compress(<const unsigned char[:size]> data,
                                   compression_level, 31)
        output.resize(compressed.shape[0])
        memcpy(output.data(), &compressed[0], compressed.shape[0])
        return True
    except BaseException:
        return False


cdef void write_mtx_blocks(
        const int fd,
        const unsigned long long max_write_size,
        const char* indices,
        const char indices_kind,
        const unsigned indices_size,
        const char* data,
        const char data_kind,
        const unsigned data_size,
        const long long[::1] indptr,
        const unsigned char[:, ::1] index_text,
        const unsigned char[::1] index_sizes,
        const unsigned char[:, ::1] value_text,
        const unsigned char[::1] value_sizes,
        const unsigned compression_level,
        uninitialized_vector[unsigned char]& text_buffer,
        uninitialized_vector[unsigned char]& compressed_buffer,
        uninitialized_vector[unsigned_]& minor,
        uninitialized_vector[long_long_]& values,
        unsigned long long& position,
        atomic_ull& next_block,
        atomic_ull& turn,
        atomic_int& error,
        SigintChecker checker) noexcept nogil:
    # Write blocks of lines until there are none left. Threads take turns to
    # decide where in the file to write each block, once they know its size.
    cdef unsigned num_lines
    cdef unsigned long long block, start, end, size, offset, written, \
        block_size = 1 << 18, max_line_size = 64, \
        num_counts = indptr[indptr.shape[0] - 1]
    cdef long long bytes_written
    cdef unsigned char* text
    cdef const unsigned char* source

    if not text_buffer.try_resize(block_size * max_line_size) or \
            not minor.try_resize(block_size) or \
            not values.try_resize(block_size):
        error.exchange(-5)
        return
    while True:
        block = next_block.fetch_add(1)
        start = block * block_size
        if start >= num_counts:
            return
        end = min(start + block_size, num_counts)
        num_lines = end - start
        copy_cast_to(<char*> minor.data(), c'u', 4,
                     indices + start * indices_size, indices_kind,
                     indices_size, num_lines, 0)
        text = text_buffer.data()
        if data_kind == c'f' and data_size == 4:
            format_mtx_block(
                start, end, minor.data(),
                <const float*> (data + start * data_size), indptr, index_text,
                index_sizes, value_text, value_sizes, text)
        elif data_kind == c'f':
            format_mtx_block(
                start, end, minor.data(),
                <const double*> (data + start * data_size), indptr, index_text,
                index_sizes, value_text, value_sizes, text)
        else:
            copy_cast_to(<char*> values.data(), c'i', 8,
                         data + start * data_size, data_kind, data_size,
                         num_lines, 0)
            format_mtx_block(
                start, end, minor.data(), <const long long*> values.data(),
                indptr, index_text, index_sizes, value_text, value_sizes, text)
        source = text_buffer.data()
        size = text - source
        if compression_level > 0:
            if not deflate(source, size, compression_level,
                           compressed_buffer):
                error.exchange(-5)
                return
            source = compressed_buffer.data()
            size = compressed_buffer.size()
        if not wait_for_turn(turn, block, error, checker):
            return
        offset = position
        position += size
        turn.store(block + 1)
        written = 0
        while written < size:
            if error.load() or checker.interrupted():
                return
            bytes_written = pwrite(fd, source + written,
                                   min(size - written, max_write_size),
                                   offset + written)
            if bytes_written >= 0:
                written += bytes_written
            elif errno != EINTR:
                error.exchange(errno)


def write_mtx(
        str filename,
        bytes header,
        indices,
        data,
        const long long[::1] indptr,
        const unsigned num_genes,
        const unsigned compression_level,
        const unsigned num_threads):
    """
    Write a CSR matrix to a Matrix Market file, with a row per gene and a
    column per cell, in parallel. The file does not depend on the number of
    threads, since each block has a fixed number of counts.

    Args:
        filename: the name of the `.mtx` or `.mtx.gz` file
        header: the file's header
        indices: the CSR matrix's indices
        data: the CSR matrix's data
        indptr: the CSR matrix's index pointers
        num_genes: the number of genes
        compression_level: the gzip compression level, or 0 to not compress.
                           Each block is a separate gzip member.
        num_threads: the number of threads to use
    """
    cdef unsigned thread_index, i, indices_size = indices.itemsize, \
        data_size = data.itemsize, alignment = 1
    cdef unsigned long long max_write_size, position
    cdef char indices_kind = ord(indices.dtype.kind), \
        data_kind = ord(data.dtype.kind)
    cdef const unsigned char[::1] indices_bytes = indices.view(np.uint8), \
        data_bytes = data.view(np.uint8)
    cdef unsigned char[:, ::1] index_text = \
        np.zeros((num_genes, 32), dtype=np.uint8), \
        value_text = np.zeros((1000, 4), dtype=np.uint8)
    cdef unsigned char[::1] \
        index_sizes = np.zeros(num_genes, dtype=np.uint8), \
        value_sizes = np.zeros(1000, dtype=np.uint8)
    cdef vector[uninitialized_vector[unsigned char]] text_buffers, \
        compressed_buffers
    cdef vector[uninitialized_vector[unsigned_]] minors
    cdef vector[uninitialized_vector[long_long_]] values
    cdef int flags
    cdef vector[int] fds
    cdef NFSLimits nfs_limits
    cdef SigintChecker checker
    cdef atomic_int error
    cdef atomic_ull next_block, turn

    if compression_level > 0:
        header = zlib.compress(header, compression_level, 31)
    position = len(header)
    error.store(0)
    next_block.store(0)
    turn.store(0)
    text_buffers.resize(num_threads)
    compressed_buffers.resize(num_threads)
    minors.resize(num_threads)
    values.resize(num_threads)
    for i in range(num_genes):
        index_sizes[i] = format_index(i, &index_text[i, 0])
    for i in range(1000):
        # Counts are followed by a line break rather than a space
        text = f'{i}\n'.encode()
        value_sizes[i] = len(text)
        memcpy(&value_text[i, 0], <const char*> text, len(text))
    with open(filename, 'wb'):
        pass
    find_nfs_limits(filename, nfs_limits)
    try:
        max_write_size = open_direct(
            filename, os.O_WRONLY, nfs_limits, num_threads, flags, fds,
            alignment)
        # `open_direct()` may overwrite the start of the file, so write the
        # header afterwards
        with open(filename, 'r+b') as f:
            f.write(header)
        if len(data) == 0:
            return
        with SigintChecker() as checker, nogil, \
                parallel(num_threads=num_threads):
            thread_index = threadid()
            write_mtx_blocks(
                fds[thread_index % fds.size()],
                max_write_size, <const char*> &indices_bytes[0], indices_kind,
                indices_size, <const char*> &data_bytes[0], data_kind,
                data_size, indptr, index_text, index_sizes, value_text,
                value_sizes, compression_level, text_buffers[thread_index],
                compressed_buffers[thread_index], minors[thread_index],
                values[thread_index], position, next_block, turn, error,
                checker)
    finally:
        close_direct(fds)
    if error.load():
        _raise_error(error.load())
