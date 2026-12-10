from cython.parallel cimport parallel, prange, threadid
from libc.string cimport memcpy
from .cyutils cimport get_thread_offset
from .numa cimport numa_vector, uninitialized_vector
from .types cimport signed_integer, unsigned_long_long_, unsigned_numeric


cdef extern from *:
    """
    // A fused multiply-add, a * b + c with a single rounding, on CPUs with
    // FMA instructions; elsewhere, a separate multiply and add
    #include <math.h>
    #if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
    #define brisc_fmaf(a, b, c) __builtin_fmaf(a, b, c)
    #elif defined(_MSC_VER) && defined(__AVX2__)
    #define brisc_fmaf(a, b, c) fmaf(a, b, c)
    #else
    #define brisc_fmaf(a, b, c) ((a) * (b) + (c))
    #endif
    """
    float fma "brisc_fmaf"(float a, float b, float c) noexcept nogil


cdef inline float log1p_scaled(const float value,
                               const float factor) noexcept nogil:
    # log1p(x) for x = value * factor, where x is finite and >= 0, adapted
    # from fdlibm's `log1pf()`. This version is consistently vectorized, unlike
    # the C++ stdlib's `log1p()`, which is only vectorized on GCC with glibc >=
    # 2.35. Must be compiled without reassociation (-fno-associative-math),
    # which would optimize away the rounding correction `c` and reorder the
    # final sum, and without reciprocal math or finite-math assumptions
    # (-fno-reciprocal-math, -fno-finite-math-only), which let Clang and GCC
    # respectively approximate its divisions in vectorized code only. Its
    # multiply-adds are fused explicitly where the CPU supports it, rather than
    # left to the compiler, which may fuse them differently for CSR versus CSC.
    #
    # log1p(x) is calculated as log(u) + c / u, where u is 1 + x rounded to a
    # float and c = x - (u - 1) is the part of x lost in that rounding, which
    # matters when x is small. (With fused multiply-adds, x itself is never
    # rounded.) To calculate log(u), u is split into m * 2^k
    # with m in [sqrt(1/2), sqrt(2)), so that log(u) = k * log(2) + log(m), and
    # log(m) is approximated with fdlibm's polynomial in s = (m - 1) / (m + 1).
    cdef float coefficient_1 = <float> 0.66666662693, \
        coefficient_2 = <float> 0.40000972152, \
        coefficient_3 = <float> 0.28498786688, \
        coefficient_4 = <float> 0.24279078841
    # log(2), split into a high part with trailing zero bits, so that
    # k * log2_high is exact, and a low part with the remainder
    cdef float log2_high = <float> 0.69313812256, \
        log2_low = <float> 9.0580006145e-06
    cdef float u, c, m, f, s, z, w, polynomial, f_squared
    cdef unsigned bits
    cdef int k  # int since x86 can't vectorize unsigned-to-float pre-AVX-512
    u = fma(value, factor, <float> 1)
    c = fma(value, factor, -(u - <float> 1)) / u
    # Shift u's bit pattern by the difference between the bit patterns of 1 and
    # sqrt(1/2), so that values of m in [sqrt(1/2), sqrt(2)) map to an exponent
    # of 0; k is then the exponent (u >= 1, so this can't wrap). memcpy() is
    # the portable way to read a float's bits, and compilers turn it into a
    # register move.
    memcpy(&bits, &u, sizeof(float))
    bits += 0x3f800000u - 0x3f3504f3u
    k = (bits >> 23) - 127
    # Reconstruct m from the mantissa bits, undoing the shift
    bits = (bits & 0x007fffffu) + 0x3f3504f3u
    memcpy(&m, &bits, sizeof(float))
    f = m - <float> 1
    s = f / (f + <float> 2)
    z = s * s
    w = z * z
    polynomial = fma(
        z, fma(w, coefficient_3, coefficient_1),
        w * fma(w, coefficient_4, coefficient_2))
    f_squared = f * f
    # Calculate s * (f^2 / 2 + polynomial) + (k * log2_low + c) - f^2 / 2 + f
    # + k * log2_high, adding the terms from smallest to largest, so that the
    # rounding errors of the small terms are absorbed before the large terms
    # are added. Multiplying by 1/2 or log2_high is exact, so fusing those
    # products into the adds changes no results but saves instructions.
    return fma(<float> k, log2_high, fma(-f_squared, <float> 0.5, fma(s, fma(
        f_squared, <float> 0.5, polynomial), fma(<float> k, log2_low, c))) + f)


# PFlog1pPF sums each cell's log1p-transformed values in fixed point, as
# integer multiples of 2^-32, rather than as floats. Integer sums are exact, so
# they don't depend on the order of summation: CSR and CSC give the same result
# no matter how the compiler vectorizes the sums or how they're split across
# threads. They're also more accurate than float sums: each value is rounded
# only once, by at most 2^-33.

cdef inline unsigned long long to_fixed_point(const float value) \
        noexcept nogil:
    # Round `value`, which must be in [0, 2^19), to the nearest multiple of
    # 2^-32. Adding 1.5 * 2^52 to `value * 2^32` (which is exact) rounds it to
    # an integer in the low bits of the double's mantissa, which are then
    # extracted by subtracting the bit pattern of 1.5 * 2^52. Unlike a
    # float-to-integer conversion, this vectorizes on x86 without AVX-512.
    cdef double shifted = <double> value * 4294967296.0 + 6755399441055744.0
    cdef unsigned long long bits
    memcpy(&bits, &shifted, sizeof(double))
    return bits - 0x4338000000000000ULL


cdef inline float from_fixed_point(const unsigned long long value) \
        noexcept nogil:
    # Convert a fixed-point sum back to a float
    return <float> (<double> value * 2.3283064365386963e-10)


cdef inline float fixed_point_mean(const unsigned long long* sums,
                                   char[::1] QC_column,
                                   const unsigned long long num_cells,
                                   const unsigned long long num_QCed_cells) \
        noexcept nogil:
    # Take the mean of the fixed-point `sums` (across cells passing QC, if
    # `QC_column` is non-empty), as a float. Sum the high and low 32 bits of
    # each sum separately, since the total could overflow 64 bits.
    cdef unsigned long long i, high = 0, low = 0
    if QC_column.shape[0] == 0:
        for i in range(num_cells):
            high += sums[i] >> 32
            low += sums[i] & 0xffffffffULL
    else:
        for i in range(num_cells):
            if QC_column[i]:
                high += sums[i] >> 32
                low += sums[i] & 0xffffffffULL
    return <float> ((<double> high + <double> low * 2.3283064365386963e-10) /
                    num_QCed_cells)


def normalize_csr(const unsigned_numeric[::1] data,
                  const signed_integer[::1] indices,
                  const signed_integer[::1] indptr,
                  char[::1] QC_column,
                  float[::1] normalized_data,
                  const unsigned long long num_cells,
                  const unsigned method_number,
                  unsigned num_threads):

    cdef bint has_QC_column = QC_column.shape[0] != 0
    cdef unsigned i, thread_index
    cdef unsigned long long row_sum, j, num_QCed_cells, thread_total_sum, \
        thread_num_QCed_cells, new_row_sum, total_sum = 0
    cdef float normalization_factor, inverse_size_factor, \
        new_normalization_factor, new_inverse_size_factor
    cdef unsigned start_row, end_row
    cdef uninitialized_vector[unsigned] thread_nums_QCed_cells
    cdef uninitialized_vector[unsigned long long] thread_total_sums
    cdef numa_vector[unsigned long long] row_sums_buffer, new_row_sums
    cdef unsigned long long[::1] row_sums

    num_threads = min(num_threads, num_cells)
    row_sums_buffer = numa_vector[unsigned_long_long_](num_threads)
    row_sums_buffer.resize(num_cells)
    if num_cells > 0:
        row_sums = <unsigned long long[:num_cells]> row_sums_buffer.data()
    if num_threads <= 1:
        if method_number == 0:  # 'logCP10k'
            # Step 1 and 2: since the normalization factor is a constant
            # 10,000, calculate each cell's row sum and inverse size factor,
            # then multiply its counts by it and log1p-transform them, while
            # the row is still in cache
            normalization_factor = 10000
            for i in range(num_cells):
                row_sum = 0
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    row_sum += <unsigned long long> data[j]
                row_sums[i] = row_sum
                inverse_size_factor = normalization_factor / row_sum
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    normalized_data[j] = \
                        log1p_scaled(<float> data[j], inverse_size_factor)
        else:
            # Step 1a and 1b: calculate row sums, and take their mean (across
            # cells passing QC, if `QC_column` was specified) as the
            # normalization factor for the size factor calculation
            if not has_QC_column:
                for i in range(num_cells):
                    row_sum = 0
                    for j in range(<unsigned long long> indptr[i],
                                   <unsigned long long> indptr[i + 1]):
                        row_sum += <unsigned long long> data[j]
                    row_sums[i] = row_sum
                    total_sum += row_sum
                num_QCed_cells = num_cells
            else:
                num_QCed_cells = 0
                for i in range(num_cells):
                    row_sum = 0
                    for j in range(<unsigned long long> indptr[i],
                                   <unsigned long long> indptr[i + 1]):
                        row_sum += <unsigned long long> data[j]
                    row_sums[i] = row_sum
                    if QC_column[i]:
                        total_sum += row_sum
                        num_QCed_cells += 1
            normalization_factor = <float> total_sum / num_QCed_cells

        if method_number == 1:  # 'log1pPF'
            # Step 1c and 2: calculate each cell's inverse size factor and
            # multiply all counts for that cell by it, then log1p-transform
            for i in range(num_cells):
                inverse_size_factor = normalization_factor / row_sums[i]
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    normalized_data[j] = \
                        log1p_scaled(<float> data[j], inverse_size_factor)
        elif method_number == 2:  # 'PFlog1pPF'
            # Step 1c, 2, and 3a: in addition to calculating each cell's
            # size factor and multiplying the counts by it, also calculate
            # the new row sums (in fixed point) and their mean, for a second
            # round of proportional fitting. Sum each cell's new row sum in a
            # separate loop from the log1p, while the row is still in cache,
            # so that the log1p loop stays simple enough to vectorize.
            new_row_sums.resize(num_cells)
            for i in range(num_cells):
                inverse_size_factor = normalization_factor / row_sums[i]
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    normalized_data[j] = \
                        log1p_scaled(<float> data[j], inverse_size_factor)
                new_row_sum = 0
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    new_row_sum += to_fixed_point(normalized_data[j])
                new_row_sums[i] = new_row_sum
            new_normalization_factor = fixed_point_mean(
                new_row_sums.data(), QC_column, num_cells, num_QCed_cells)

            # Step 3b: calculate each cell's new inverse size factor and
            # multiply all normalized counts for that cell by it
            for i in range(num_cells):
                new_inverse_size_factor = new_normalization_factor / \
                    from_fixed_point(new_row_sums[i])
                for j in range(<unsigned long long> indptr[i],
                               <unsigned long long> indptr[i + 1]):
                    normalized_data[j] *= new_inverse_size_factor
    else:
        with nogil:
            if method_number == 0:  # 'logCP10k'
                # Step 1 and 2: as in the single-threaded version, in a single
                # pass over each row
                normalization_factor = 10000
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    start_row, end_row = \
                        get_thread_offset(indptr, thread_index, num_threads)
                    for i in range(start_row, end_row):
                        row_sum = 0
                        for j in range(<unsigned long long> indptr[i],
                                       <unsigned long long> indptr[i + 1]):
                            row_sum = row_sum + <unsigned long long> data[j]
                        row_sums[i] = row_sum
                        inverse_size_factor = normalization_factor / row_sum
                        for j in range(<unsigned long long> indptr[i],
                                       <unsigned long long> indptr[i + 1]):
                            normalized_data[j] = log1p_scaled(
                                <float> data[j], inverse_size_factor)
            else:
                # Step 1a and 1b: calculate row sums, and take their mean
                # (across cells passing QC, if `QC_column` was specified) as
                # the normalization factor for the size factor calculation
                thread_total_sums.resize(num_threads)
                if not has_QC_column:
                    with parallel(num_threads=num_threads):
                        thread_index = threadid()
                        start_row, end_row = get_thread_offset(
                            indptr, thread_index, num_threads)
                        thread_total_sum = 0
                        for i in range(start_row, end_row):
                            row_sum = 0
                            for j in range(<unsigned long long> indptr[i],
                                           <unsigned long long> indptr[i + 1]):
                                row_sum = \
                                    row_sum + <unsigned long long> data[j]
                            row_sums[i] = row_sum
                            thread_total_sum = thread_total_sum + row_sum
                        thread_total_sums[thread_index] = thread_total_sum
                    for thread_index in range(num_threads):
                        total_sum += thread_total_sums[thread_index]
                    num_QCed_cells = num_cells
                else:
                    num_QCed_cells = 0
                    thread_nums_QCed_cells.resize(num_threads)
                    with parallel(num_threads=num_threads):
                        thread_index = threadid()
                        start_row, end_row = get_thread_offset(
                            indptr, thread_index, num_threads)
                        thread_total_sum = 0
                        thread_num_QCed_cells = 0
                        for i in range(start_row, end_row):
                            row_sum = 0
                            for j in range(<unsigned long long> indptr[i],
                                           <unsigned long long> indptr[i + 1]):
                                row_sum = \
                                    row_sum + <unsigned long long> data[j]
                            row_sums[i] = row_sum
                            if QC_column[i]:
                                thread_total_sum = thread_total_sum + row_sum
                                thread_num_QCed_cells = \
                                    thread_num_QCed_cells + 1
                        thread_total_sums[thread_index] = thread_total_sum
                        thread_nums_QCed_cells[thread_index] = \
                            thread_num_QCed_cells
                    for thread_index in range(num_threads):
                        total_sum += thread_total_sums[thread_index]
                        num_QCed_cells += thread_nums_QCed_cells[thread_index]
                normalization_factor = <float> total_sum / num_QCed_cells
            if method_number == 1:  # 'log1pPF'
                # Step 1c and 2: calculate each cell's inverse size factor and
                # multiply all counts for that cell by it, then log1p-transform
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    start_row, end_row = \
                        get_thread_offset(indptr, thread_index, num_threads)
                    for i in range(start_row, end_row):
                        inverse_size_factor = \
                            normalization_factor / row_sums[i]
                        for j in range(<unsigned long long> indptr[i],
                                       <unsigned long long> indptr[i + 1]):
                            normalized_data[j] = log1p_scaled(
                                <float> data[j], inverse_size_factor)
            elif method_number == 2:  # 'PFlog1pPF'
                # Step 1c, 2, and 3a: as in the single-threaded version
                new_row_sums = numa_vector[unsigned_long_long_](num_threads)
                new_row_sums.resize(num_cells)
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    start_row, end_row = \
                        get_thread_offset(indptr, thread_index, num_threads)
                    for i in range(start_row, end_row):
                        inverse_size_factor = \
                            normalization_factor / row_sums[i]
                        for j in range(<unsigned long long> indptr[i],
                                       <unsigned long long> indptr[i + 1]):
                            normalized_data[j] = log1p_scaled(
                                <float> data[j], inverse_size_factor)
                        new_row_sum = 0
                        for j in range(<unsigned long long> indptr[i],
                                       <unsigned long long> indptr[i + 1]):
                            new_row_sum = new_row_sum + \
                                to_fixed_point(normalized_data[j])
                        new_row_sums[i] = new_row_sum
                new_normalization_factor = fixed_point_mean(
                    new_row_sums.data(), QC_column, num_cells, num_QCed_cells)

                # Step 3b: calculate each cell's new inverse size factor and
                # multiply all normalized counts for that cell by it
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    start_row, end_row = \
                        get_thread_offset(indptr, thread_index, num_threads)
                    for i in range(start_row, end_row):
                        new_inverse_size_factor = new_normalization_factor / \
                            from_fixed_point(new_row_sums[i])
                        for j in range(<unsigned long long> indptr[i],
                                       <unsigned long long> indptr[i + 1]):
                            normalized_data[j] *= new_inverse_size_factor


def normalize_csc(const unsigned_numeric[::1] data,
                  const signed_integer[::1] indices,
                  const signed_integer[::1] indptr,
                  char[::1] QC_column,
                  float[::1] normalized_data,
                  const unsigned long long num_cells,
                  const unsigned method_number,
                  unsigned num_threads):
    # To give exactly the same result as `normalize_csr()`, compute each
    # cell's (new) inverse size factor in a separate pass, with the same
    # expression as `normalize_csr()`, rather than inline for each element

    cdef bint has_QC_column = QC_column.shape[0] != 0
    cdef unsigned i, thread_index
    cdef unsigned long long j, num_QCed_cells, start, end, chunk_size, \
        num_elements = data.shape[0], total_sum = 0
    cdef float normalization_factor, new_normalization_factor
    cdef numa_vector[unsigned long long] row_sums_buffer, new_row_sums
    cdef numa_vector[unsigned long long] thread_row_sums
    cdef unsigned long long* thread_row_sums_pointer
    cdef numa_vector[float] inverse_size_factors
    cdef unsigned long long[::1] row_sums

    num_threads = min(num_threads, min(num_cells, num_elements))

    # `row_sums` is filled by a single-threaded scatter (by the last thread,
    # when multithreaded)
    row_sums_buffer.resize(num_cells)
    if num_cells > 0:
        row_sums = <unsigned long long[:num_cells]> row_sums_buffer.data()
    inverse_size_factors = numa_vector[float](num_threads)
    inverse_size_factors.resize(num_cells)

    if num_threads <= 1:
        # Step 1a: calculate row sums
        for j in range(num_elements):
            row_sums[indices[j]] += <unsigned long long> data[j]

        # Step 1b: calculate the normalization factor for the size factor
        # calculation
        if method_number == 0:  # 'logCP10k'
            normalization_factor = 10000
        else:
            # Take the mean of the row sums (across cells passing QC, if
            # `QC_column` was specified) as the size factor
            if not has_QC_column:
                for i in range(num_cells):
                    total_sum += row_sums[i]
                num_QCed_cells = num_cells
            else:
                num_QCed_cells = 0
                for i in range(num_cells):
                    if QC_column[i]:
                        total_sum += row_sums[i]
                        num_QCed_cells += 1
            normalization_factor = <float> total_sum / num_QCed_cells

        # Step 1c and 2: calculate each cell's inverse size factor, then
        # multiply each count by its cell's inverse size factor and
        # log1p-transform
        for i in range(num_cells):
            inverse_size_factors[i] = normalization_factor / row_sums[i]
        for j in range(num_elements):
            normalized_data[j] = log1p_scaled(
                <float> data[j], inverse_size_factors[indices[j]])

        if method_number == 2:  # 'PFlog1pPF'
            # Step 3a: calculate the new row sums (in fixed point) and their
            # mean, for a second round of proportional fitting
            new_row_sums.resize(num_cells)
            for j in range(num_elements):
                new_row_sums[indices[j]] += to_fixed_point(normalized_data[j])
            new_normalization_factor = fixed_point_mean(
                new_row_sums.data(), QC_column, num_cells, num_QCed_cells)

            # Step 3b: calculate each cell's new inverse size factor and
            # multiply all normalized counts for that cell by it
            for i in range(num_cells):
                inverse_size_factors[i] = new_normalization_factor / \
                    from_fixed_point(new_row_sums[i])
            for j in range(num_elements):
                normalized_data[j] *= inverse_size_factors[indices[j]]
    else:
        with nogil:
            # Step 1a: calculate row sums. Store row sums for each thread in a
            # temporary buffer, then aggregate at the end. As an optimization,
            # put the row sums for the last thread
            # (`thread_index == num_threads - 1`) directly into the final
            # `row_sums` vector.
            # Allocate outside the parallel region, since allocating inside
            # would make each thread acquire the GIL
            thread_row_sums = numa_vector[unsigned_long_long_](num_threads)
            thread_row_sums.resize((num_threads - 1) * num_cells)
            chunk_size = (num_elements + num_threads - 1) / num_threads
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                start = thread_index * chunk_size
                if thread_index == num_threads - 1:
                    end = num_elements
                    for j in range(start, end):
                        row_sums[indices[j]] += <unsigned long long> data[j]
                else:
                    thread_row_sums_pointer = thread_row_sums.data() + \
                        thread_index * num_cells
                    end = min(start + chunk_size, num_elements)
                    for j in range(start, end):
                        thread_row_sums_pointer[indices[j]] += \
                            <unsigned long long> data[j]
            for thread_index in range(num_threads - 1):
                thread_row_sums_pointer = thread_row_sums.data() + \
                    thread_index * num_cells
                for i in range(num_cells):
                    row_sums[i] += thread_row_sums_pointer[i]
            thread_row_sums.clear()

            # Step 1b: calculate the normalization factor for the size factor
            # calculation
            if method_number == 0:  # 'logCP10k'
                normalization_factor = 10000
            else:
                # Take the mean of the row sums (across cells passing QC, if
                # `QC_column` was specified) as the size factor
                if not has_QC_column:
                    for i in prange(num_cells, num_threads=num_threads):
                        total_sum += row_sums[i]
                    num_QCed_cells = num_cells
                else:
                    num_QCed_cells = 0
                    for i in prange(num_cells, num_threads=num_threads):
                        if QC_column[i]:
                            total_sum += row_sums[i]
                            num_QCed_cells += 1
                normalization_factor = <float> total_sum / num_QCed_cells

            # Step 1c and 2: calculate each cell's inverse size factor, then
            # multiply each count by its cell's inverse size factor and
            # log1p-transform
            for i in prange(num_cells, num_threads=num_threads):
                inverse_size_factors[i] = normalization_factor / row_sums[i]
            for j in prange(num_elements, num_threads=num_threads):
                normalized_data[j] = log1p_scaled(
                    <float> data[j], inverse_size_factors[indices[j]])

            if method_number == 2:  # 'PFlog1pPF'
                # Step 3a: calculate the new row sums (in fixed point) and
                # their mean, for a second round of proportional fitting. As
                # in step 1a, use a temporary buffer for each thread but the
                # last.
                new_row_sums = numa_vector[unsigned_long_long_](num_threads)
                new_row_sums.resize(num_cells)
                # Allocate outside the parallel region, as in step 1a
                thread_row_sums.resize((num_threads - 1) * num_cells)
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    start = thread_index * chunk_size
                    if thread_index == num_threads - 1:
                        end = num_elements
                        for j in range(start, end):
                            new_row_sums[indices[j]] += \
                                to_fixed_point(normalized_data[j])
                    else:
                        thread_row_sums_pointer = thread_row_sums.data() + \
                            thread_index * num_cells
                        end = min(start + chunk_size, num_elements)
                        for j in range(start, end):
                            thread_row_sums_pointer[indices[j]] += \
                                to_fixed_point(normalized_data[j])
                for thread_index in range(num_threads - 1):
                    thread_row_sums_pointer = thread_row_sums.data() + \
                        thread_index * num_cells
                    for i in range(num_cells):
                        new_row_sums[i] += thread_row_sums_pointer[i]
                thread_row_sums.clear()
                new_normalization_factor = fixed_point_mean(
                    new_row_sums.data(), QC_column, num_cells, num_QCed_cells)

                # Step 3b: calculate each cell's new inverse size factor and
                # multiply all normalized counts for that cell by it
                for i in prange(num_cells, num_threads=num_threads):
                    inverse_size_factors[i] = new_normalization_factor / \
                        from_fixed_point(new_row_sums[i])
                for j in prange(num_elements, num_threads=num_threads):
                    normalized_data[j] *= inverse_size_factors[indices[j]]
