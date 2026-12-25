# Functionality for doublet detection

from cython.parallel cimport parallel, prange, threadid
from libc.float cimport FLT_MAX, FLT_MIN
from libc.limits cimport UINT_MAX
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport THREAD_STRIDE, SigintChecker, abs, atomic_add, \
    atomic_or, barrier, betacf, count_trailing_zeros, erfc, exp, \
    get_thread_offset_indptr, get_thread_offsets, lgamma, log, log1p, \
    max_heap_pop, max_heap_replace_top, nth_element, rand, randint, sort, \
    sqrt, srand
from .numa cimport numa_vector, uninitialized_vector
from .types cimport indices_type, unsigned_, unsigned_char_, unsigned_code, \
    unsigned_long_long_, unsigned_numeric, unsigned_short_


cdef extern from * nogil:
    """
    #if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    #include <intrin.h>
    #endif

    static inline unsigned popcount(unsigned long long x) noexcept {
    #if defined(__GNUC__) || defined(__clang__)
        return static_cast<unsigned>(__builtin_popcountll(x));
    #elif defined(_MSC_VER) && defined(_M_X64)
        return static_cast<unsigned>(__popcnt64(x));
    #elif defined(_MSC_VER) && defined(_M_ARM64)
        return _CountOneBits64(x);
    #else
        unsigned count = 0;
        while (x != 0) {
            x &= x - 1;
            count += 1;
        }
        return count;
    #endif
    }
    """
    # Return the number of set bits in a 64-bit integer
    unsigned popcount(unsigned long long x) noexcept


cdef inline double lr_logsf_upper(const double m,
                                  const double n,
                                  const double p,
                                  const double q,
                                  const bint complement) noexcept nogil:
    # Lugannani-Rice discrete saddlepoint approximation to
    # log P(Binomial(n, p) >= m) (or log(1 - P(...)) when `complement=True`)
    # for m > n * p (O(1) time, ~5e-4 max rel err for n * p * q > 100).
    # Uses a degree-10 Chebyshev approximation to erfcx(x) / t for
    # t = 3.75 / (3.75 + x), x >= 0 (max relative error 2.5e-8).
    cdef unsigned i
    cdef double erfcx_poly, val, q_tail, inv_n = 1.0 / n, phat = m * inv_n, \
        qhat = (n - m) * inv_n, \
        D = m * log(phat / p) + (n - m) * log(qhat / q), w = sqrt(2.0 * D), \
        inv_u = (q * phat) / ((phat - p) * sqrt(m * qhat)), \
        t = 3.75 / (3.75 + w * 0.70710678118654752)
    cdef double[11] erfcx_coef = [
        -0.070918736986816944, 0.24665835140170073, -0.2505712652429285,
        0.27356384247988774, -0.023667310554798489, 0.13092691145822899,
        0.11296493483929962, 0.13508050456999735, 0.14506067790863006,
        0.15045152832819303, 0.15045055162645429]

    erfcx_poly = erfcx_coef[0]
    for i in range(1, 11):
        erfcx_poly = erfcx_poly * t + erfcx_coef[i]
    val = 0.5 * t * erfcx_poly + 0.39894228040143268 * (inv_u - 1.0 / w)
    if not complement:
        return -D + log(val)
    q_tail = exp(-D) * val
    if q_tail < 1e-3:
        return -q_tail * (1.0 + q_tail * (0.5 + q_tail / 3.0))
    return log(1.0 - q_tail)


cdef inline double binom_logsf(const unsigned k,
                               const unsigned n,
                               const double p) noexcept nogil:
    # Log survival function: log P(Binomial(n, p) > k) = log I_p(k + 1, n - k).
    # Uses the O(1) Lugannani-Rice saddlepoint approximation (with an
    # Edgeworth-corrected normal right at the mean) when n * p * (1 - p) is
    # large and k is away from the endpoints (where betacf takes O(sqrt(n))
    # iterations), and exact betacf otherwise (which converges in <= ~25
    # iterations there). Requires k < n and p > 0.
    cdef double a, b, q, npq, mu, diff, sigma, z, z_corr, log_bt, log_q, \
        log_one_half = -0.6931471805599453, \
        one_over_sqrt_2 = 0.70710678118654752

    if p >= 1.0:
        return 0.0

    q = 1.0 - p
    npq = n * p * q
    mu = n * p
    diff = k + 0.5 - mu
    # Lower tail: by Bernstein's inequality, P(Binomial(n, p) <= k) <=
    # exp(-d^2 / (2 * (npq + d / 3))) for d = mu - (k + 0.5) > 0, so
    # -log(1 - P(<= k)) < 2e-48 < 0.5 * FLT_TRUE_MIN, rounding to 0.0f
    if diff < 0.0 and diff * diff > 220.0 * (npq - diff / 3.0):
        return 0.0
    if npq > 100.0 and k >= 10 and n - k >= 10:
        if diff * diff < 0.0025 * npq:
            sigma = sqrt(npq)
            z = diff / sigma
            z_corr = z + (1.0 - 2.0 * p) / (6.0 * sigma) * (1.0 - z * z)
            return log(erfc(z_corr * one_over_sqrt_2)) + log_one_half
        if k + 1 > mu:
            return lr_logsf_upper(k + 1, n, p, q, False)
        return lr_logsf_upper(n - k, n, q, p, True)

    a = k + 1
    b = n - k
    log_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + \
        a * log(p) + b * log1p(-p)
    if p < (a + 1.0) / (a + b + 2.0):
        return log_bt - log(a) + log(betacf(a, b, p))
    else:
        log_q = log_bt - log(b) + log(betacf(b, a, q))
        return log1p(-exp(log_q))


cdef extern from * nogil:
    """
    struct CompareGreater {
        const float* data;
        CompareGreater() noexcept {}
        CompareGreater(const float* d) noexcept : data(d) {}
        bool operator()(unsigned a, unsigned b) const noexcept {
            return data[a] != data[b] ? data[a] > data[b] : a > b;
        }
    };
    """
    cdef cppclass CompareGreater:
        CompareGreater(const float*) noexcept
        bint operator()(unsigned, unsigned) noexcept


cdef unsigned get_hvgs(const unsigned[::1] all_detection_counts,
                       unsigned[::1] detection_counts,
                       unsigned[::1] hvgs,
                       float[::1] distances,
                       const unsigned long long num_cells,
                       const unsigned num_total_genes,
                       unsigned num_genes) noexcept nogil:
    cdef unsigned gene, detection_count, i
    cdef float worst_distance, p, distance, \
        inverse_num_cells = <float> 1 / num_cells

    # Normalize `detection_count` by `num_cells` to get the detection rate `p`.
    # Get the `num_genes` most variable genes (those with detection rates
    # closest to 50%), using a min-heap to keep track of the `num_genes`
    # smallest "distances" from 50%.
    for gene in range(num_genes):
        distances[gene] = FLT_MAX
    worst_distance = FLT_MAX
    for gene in range(num_total_genes):
        detection_count = all_detection_counts[gene]
        p = detection_count * inverse_num_cells
        distance = abs(p - <float> 0.5)
        if distance < worst_distance:
            max_heap_replace_top(&hvgs[0], &distances[0], gene, distance,
                                 num_genes)
            worst_distance = distances[0]

    # Exclude genes with detection rates of 0% or 100%, in the rare case that
    # these make it into the top `num_genes` genes
    while num_genes > 0:
        gene = hvgs[0]
        detection_count = all_detection_counts[gene]
        if detection_count != 0 and detection_count != num_cells:
            break
        max_heap_pop(&hvgs[0], &distances[0], num_genes)
        num_genes -= 1

    # Sort the indices of the highly variable genes
    sort(&hvgs[0], &hvgs[0] + num_genes)

    # Populate `detection_counts` for the highly variable genes
    for i in range(num_genes):
        detection_counts[i] = all_detection_counts[hvgs[i]]

    # Return the number of genes (same as the input `num_genes` except in the
    # rare case mentioned above)
    return num_genes


cdef inline void transpose_bits(unsigned long long* rows) noexcept nogil:
    # Transpose a 64 × 64 bit matrix in-place, by swapping the off-diagonal
    # quadrants of each 64 × 64 block, then of each 32 × 32 block, etc.
    cdef unsigned block, row, shift = 32
    cdef unsigned long long difference, mask = 0x00000000FFFFFFFFULL

    while shift != 0:
        block = 0
        while block < 64:
            for row in range(block, block + shift):
                difference = ((rows[row] >> shift) ^ rows[row + shift]) & mask
                rows[row] ^= difference << shift
                rows[row + shift] ^= difference
            block += shift * 2
        shift >>= 1
        mask ^= mask << shift


cdef inline void get_gene_cells(const unsigned long long[:, ::1] expressed,
                                const unsigned first_cell,
                                const unsigned num_cells,
                                unsigned long long[:, ::1] gene_cells,
                                const unsigned thread_index) noexcept nogil:
    # Get a bitmask of which cells in a block of up to 64 cells express each
    # gene, by transposing the cells' bitsets
    cdef unsigned word, cell

    for word in range(expressed.shape[1]):
        for cell in range(num_cells):
            gene_cells[thread_index, word * 64 + cell] = \
                expressed[first_cell + cell, word]
        for cell in range(num_cells, 64):
            gene_cells[thread_index, word * 64 + cell] = 0
        transpose_bits(&gene_cells[thread_index, word * 64])


cdef inline void get_cell_genes(const unsigned long long[:, ::1] gene_blocks,
                                const unsigned block,
                                const unsigned start,
                                const unsigned end,
                                unsigned long long[:, ::1] gene_cells,
                                const unsigned thread_index,
                                unsigned long long[:, ::1] cell_genes) \
        noexcept nogil:
    # The reverse of `get_gene_cells()`: get a bitmask of which genes are
    # expressed by each cell in a block, by transposing column `block` of
    # `gene_blocks`
    cdef unsigned word, gene, cell

    for word in range(cell_genes.shape[1]):
        for gene in range(word * 64, word * 64 + 64):
            gene_cells[thread_index, gene] = gene_blocks[gene, block]
        transpose_bits(&gene_cells[thread_index, word * 64])
        for cell in range(start, end):
            cell_genes[cell, word] = \
                gene_cells[thread_index, word * 64 + cell - start]


cdef inline unsigned long long short_popcount(
        unsigned long long value) noexcept nogil:
    # Return the per-16-bit-lane popcount (0..16 in each short) of a 64-bit
    # integer
    value = value - ((value >> 1) & 0x5555555555555555ULL)
    value = (value & 0x3333333333333333ULL) + \
        ((value >> 2) & 0x3333333333333333ULL)
    value = (value + (value >> 4)) & 0x0F0F0F0F0F0F0F0FULL
    return (value & 0x00FF00FF00FF00FFULL) + \
        ((value >> 8) & 0x00FF00FF00FF00FFULL)


cdef inline void csa(unsigned long long& high,
                     unsigned long long& low,
                     const unsigned long long a,
                     const unsigned long long b,
                     const unsigned long long c) noexcept nogil:
    # Bitwise carry-save adder: `2 * high + low = a + b + c`
    cdef unsigned long long xor_ab = a ^ b

    high = (a & b) | (xor_ab & c)
    low = xor_ab ^ c


cdef inline unsigned popcount_and_harley_seal(
        const unsigned long long* row_i,
        const unsigned long long* row_j,
        const unsigned num_words) noexcept nogil:
    # Popcount of `row_i[:num_words] & row_j[:num_words]`. For a full 64-word
    # slab, use an 8-lane Harley-Seal carry-save adder tree (8 words per lane)
    # so the compiler auto-vectorizes across lanes without intrinsics.
    cdef unsigned lane, word, count = 0
    cdef unsigned long long value_0, value_1, twos_a, ones, fours_a, twos, \
        eights, fours, twos_b = 0, fours_b = 0, eights_sum = 0, \
        fours_sum = 0, twos_sum = 0, ones_sum = 0

    if num_words == 64:
        for lane in range(8):
            value_0 = row_i[lane] & row_j[lane]
            value_1 = row_i[8 + lane] & row_j[8 + lane]
            twos_a = value_0 & value_1
            ones = value_0 ^ value_1
            csa(twos_b, ones, ones,
                row_i[16 + lane] & row_j[16 + lane],
                row_i[24 + lane] & row_j[24 + lane])
            fours_a = twos_a & twos_b
            twos = twos_a ^ twos_b
            csa(twos_a, ones, ones,
                row_i[32 + lane] & row_j[32 + lane],
                row_i[40 + lane] & row_j[40 + lane])
            csa(twos_b, ones, ones,
                row_i[48 + lane] & row_j[48 + lane],
                row_i[56 + lane] & row_j[56 + lane])
            csa(fours_b, twos, twos, twos_a, twos_b)
            eights = fours_a & fours_b
            fours = fours_a ^ fours_b
            eights_sum += short_popcount(eights)
            fours_sum += short_popcount(fours)
            twos_sum += short_popcount(twos)
            ones_sum += short_popcount(ones)
        return <unsigned> (
            ((eights_sum * 0x0001000100010001ULL) >> 48) * 8 +
            ((fours_sum * 0x0001000100010001ULL) >> 48) * 4 +
            ((twos_sum * 0x0001000100010001ULL) >> 48) * 2 +
            ((ones_sum * 0x0001000100010001ULL) >> 48))

    for word in range(num_words):
        count += popcount(row_i[word] & row_j[word])
    return count


cdef inline void count_coexpression(
        const unsigned long long[:, :, ::1] gene_bits,
        const unsigned thread_index,
        const unsigned num_words,
        const unsigned num_genes,
        unsigned[:, ::1] coexpression,
        const unsigned batch) noexcept nogil:
    # Add the number of cells in `gene_bits[thread_index]` expressing both
    # genes `i` and `j` to upper-triangular `coexpression[batch]` (`j >= i`),
    # staggering the starting gene per thread to avoid atomic contention
    cdef unsigned step, i, j, count, \
        first_gene = (thread_index * 7) % num_genes
    cdef unsigned long long pair_offset
    cdef const unsigned long long* row_i

    for step in range(num_genes):
        i = step + first_gene
        if i >= num_genes:
            i -= num_genes
        pair_offset = \
            (<unsigned long long> i * (2 * num_genes - i + 1)) / 2
        row_i = &gene_bits[thread_index, i, 0]
        for j in range(i, num_genes):
            count = popcount_and_harley_seal(
                row_i, &gene_bits[thread_index, j, 0], num_words)
            if count != 0:
                atomic_add(coexpression[batch, pair_offset + j - i], count)


cdef inline void unpack_cell(const unsigned long long* cell_words,
                             const unsigned num_words,
                             float* mask_row) noexcept nogil:
    # Unpack a cell's bitset into 0/1 floats, 16 bits at a time so the compiler
    # auto-vectorizes the bit tests cleanly without lookup tables
    cdef unsigned word, quarter, bit, bits
    cdef unsigned[16] bit_masks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024,
                                   2048, 4096, 8192, 16384, 32768]

    for word in range(num_words):
        for quarter in range(4):
            bits = <unsigned> ((cell_words[word] >> (quarter * 16)) & 0xFFFF)
            for bit in range(16):
                mask_row[word * 64 + quarter * 16 + bit] = \
                    <float> 1 if (bits & bit_masks[bit]) != 0 else <float> 0


cdef inline void dot_1(const float* weights,
                       const float* mask_0,
                       const unsigned start,
                       const unsigned end,
                       float& score_0) noexcept nogil:
    cdef unsigned j
    cdef float sum_0 = 0

    for j in range(start, end):
        sum_0 += weights[j] * mask_0[j]
    score_0 -= sum_0


cdef inline void dot_2(const float* weights,
                       const float* mask_0,
                       const float* mask_1,
                       const unsigned start,
                       const unsigned end,
                       float& score_0,
                       float& score_1) noexcept nogil:
    cdef unsigned j
    cdef float weight, sum_0 = 0, sum_1 = 0

    for j in range(start, end):
        weight = weights[j]
        sum_0 += weight * mask_0[j]
        sum_1 += weight * mask_1[j]
    score_0 -= sum_0
    score_1 -= sum_1


cdef inline void dot_4(const float* weights,
                       const float* mask_0,
                       const float* mask_1,
                       const float* mask_2,
                       const float* mask_3,
                       const unsigned start,
                       const unsigned end,
                       float& score_0,
                       float& score_1,
                       float& score_2,
                       float& score_3) noexcept nogil:
    cdef unsigned j
    cdef float weight, sum_0 = 0, sum_1 = 0, sum_2 = 0, sum_3 = 0

    for j in range(start, end):
        weight = weights[j]
        sum_0 += weight * mask_0[j]
        sum_1 += weight * mask_1[j]
        sum_2 += weight * mask_2[j]
        sum_3 += weight * mask_3[j]
    score_0 -= sum_0
    score_1 -= sum_1
    score_2 -= sum_2
    score_3 -= sum_3


cdef inline void dot_6(const float* weights,
                       const float* mask_0,
                       const float* mask_1,
                       const float* mask_2,
                       const float* mask_3,
                       const float* mask_4,
                       const float* mask_5,
                       const unsigned start,
                       const unsigned end,
                       float& score_0,
                       float& score_1,
                       float& score_2,
                       float& score_3,
                       float& score_4,
                       float& score_5) noexcept nogil:
    cdef unsigned j
    cdef float weight, sum_0 = 0, sum_1 = 0, sum_2 = 0, sum_3 = 0, \
        sum_4 = 0, sum_5 = 0

    for j in range(start, end):
        weight = weights[j]
        sum_0 += weight * mask_0[j]
        sum_1 += weight * mask_1[j]
        sum_2 += weight * mask_2[j]
        sum_3 += weight * mask_3[j]
        sum_4 += weight * mask_4[j]
        sum_5 += weight * mask_5[j]
    score_0 -= sum_0
    score_1 -= sum_1
    score_2 -= sum_2
    score_3 -= sum_3
    score_4 -= sum_4
    score_5 -= sum_5


cdef inline void score_block(const unsigned long long[:, ::1] expressed,
                             const unsigned first_cell,
                             const unsigned num_cells,
                             const float[:, :, ::1] S,
                             const unsigned batch,
                             const unsigned num_batch_genes,
                             float[:, :, ::1] masks,
                             unsigned long long[:, ::1] gene_cells,
                             const unsigned thread_index,
                             float[::1] cxds_scores,
                             const unsigned first_score) noexcept nogil:
    # Calculate the cxds scores of a block of up to 64 cells: the sum of
    # `-S[batch, i, j]` across all pairs of genes `i < j` that are both
    # expressed by the cell. Since `S` is 0 on and below the diagonal, this is
    # the sum over expressed genes `i` of the dot product of row `i` of `S`
    # with the cell's 0/1 expression mask.
    cdef unsigned start, end, cell, gene, j_start, active, cell_0, cell_1, \
        cell_2, cell_3, cell_4, cell_5, \
        num_words = expressed.shape[1], stride = S.shape[2]
    cdef float[16] scores
    cdef const float* weights

    if num_batch_genes <= 1:
        for cell in range(num_cells):
            cxds_scores[first_score + cell] = 0
        return

    get_gene_cells(expressed, first_cell, num_cells, gene_cells, thread_index)

    # Score 16 cells at a time, so that their masks fit in the L1 cache
    for start in range(0, num_cells, 16):
        end = min(start + 16, num_cells)
        for cell in range(start, end):
            scores[cell - start] = 0
            unpack_cell(&expressed[first_cell + cell, 0], num_words,
                        &masks[thread_index, cell - start, 0])
        for gene in range(num_batch_genes - 1):
            active = (gene_cells[thread_index, gene] >> start) & 0xFFFF
            if active == 0:
                continue
            j_start = gene & ~<unsigned> 15
            weights = &S[batch, gene, 0]
            while popcount(active) >= 6:
                cell_0 = count_trailing_zeros(active)
                active &= active - 1
                cell_1 = count_trailing_zeros(active)
                active &= active - 1
                cell_2 = count_trailing_zeros(active)
                active &= active - 1
                cell_3 = count_trailing_zeros(active)
                active &= active - 1
                cell_4 = count_trailing_zeros(active)
                active &= active - 1
                cell_5 = count_trailing_zeros(active)
                active &= active - 1
                dot_6(weights,
                      &masks[thread_index, cell_0, 0],
                      &masks[thread_index, cell_1, 0],
                      &masks[thread_index, cell_2, 0],
                      &masks[thread_index, cell_3, 0],
                      &masks[thread_index, cell_4, 0],
                      &masks[thread_index, cell_5, 0],
                      j_start, stride,
                      scores[cell_0], scores[cell_1], scores[cell_2],
                      scores[cell_3], scores[cell_4], scores[cell_5])
            if popcount(active) >= 4:
                cell_0 = count_trailing_zeros(active)
                active &= active - 1
                cell_1 = count_trailing_zeros(active)
                active &= active - 1
                cell_2 = count_trailing_zeros(active)
                active &= active - 1
                cell_3 = count_trailing_zeros(active)
                active &= active - 1
                dot_4(weights,
                      &masks[thread_index, cell_0, 0],
                      &masks[thread_index, cell_1, 0],
                      &masks[thread_index, cell_2, 0],
                      &masks[thread_index, cell_3, 0],
                      j_start, stride,
                      scores[cell_0], scores[cell_1], scores[cell_2],
                      scores[cell_3])
            if popcount(active) >= 2:
                cell_0 = count_trailing_zeros(active)
                active &= active - 1
                cell_1 = count_trailing_zeros(active)
                active &= active - 1
                dot_2(weights,
                      &masks[thread_index, cell_0, 0],
                      &masks[thread_index, cell_1, 0],
                      j_start, stride, scores[cell_0], scores[cell_1])
            if active != 0:
                cell_0 = count_trailing_zeros(active)
                dot_1(weights, &masks[thread_index, cell_0, 0], j_start,
                      stride, scores[cell_0])
        for cell in range(start, end):
            cxds_scores[first_score + cell] = scores[cell - start]


cdef inline unsigned float_to_ordered_bits(const float value) noexcept nogil:
    # Scores are non-negative; clearing the sign bit normalizes -0.0f to +0.0f
    # and gives an unsigned integer order identical to float32 order
    cdef unsigned bits = 0
    memcpy(&bits, &value, sizeof(unsigned))
    return bits & 0x7FFFFFFFU


cdef inline float bits_to_float(const unsigned bits) noexcept nogil:
    cdef float value = 0
    memcpy(&value, &bits, sizeof(float))
    return value


cdef inline void parallel_select_kth(
        const float[::1] values,
        const unsigned start,
        const unsigned end,
        const unsigned rank,
        unsigned[:, ::1] radix_counts,
        unsigned[::1] shared_state,
        vector[unsigned_long_long_]& barrier_flags,
        const unsigned num_threads,
        const unsigned thread_index,
        unsigned long long& epoch) noexcept nogil:
    # Find the `rank`-th smallest value in `values[start:end]` (0-indexed) in
    # parallel using 3-pass (11, 11, 10-bit) radix select on IEEE-754 float32
    # bits. Stores the resulting bit pattern in `shared_state[0]` and the count
    # of elements strictly less than it in `shared_state[1]`.
    cdef unsigned pass_index, shift, num_bins, bin_mask, prefix_mask, \
        bin_index, i, bits, thread, total, prefix = 0, count_less = 0, \
        remaining = rank, length = end - start, \
        slice_start = start + <unsigned> (
            <unsigned long long> thread_index * length / num_threads), \
        slice_end = start + <unsigned> (
            <unsigned long long> (thread_index + 1) * length / num_threads)
    cdef unsigned[3] shifts = [21, 10, 0]
    cdef unsigned[3] bin_counts = [2048, 2048, 1024]
    cdef unsigned[3] prefix_masks = [0, 0xFFE00000U, 0xFFFFFC00U]

    for pass_index in range(3):
        shift = shifts[pass_index]
        num_bins = bin_counts[pass_index]
        bin_mask = num_bins - 1
        prefix_mask = prefix_masks[pass_index]
        for bin_index in range(num_bins):
            radix_counts[thread_index, bin_index] = 0
        for i in range(slice_start, slice_end):
            bits = float_to_ordered_bits(values[i])
            if (bits & prefix_mask) == prefix:
                radix_counts[thread_index, (bits >> shift) & bin_mask] += 1
        barrier(barrier_flags, num_threads, thread_index, epoch)
        if thread_index == 0:
            for bin_index in range(num_bins):
                total = 0
                for thread in range(num_threads):
                    total += radix_counts[thread, bin_index]
                if total > remaining:
                    shared_state[0] = prefix | (bin_index << shift)
                    shared_state[1] = count_less
                    shared_state[2] = remaining
                    break
                count_less += total
                remaining -= total
        barrier(barrier_flags, num_threads, thread_index, epoch)
        prefix = shared_state[0]
        count_less = shared_state[1]
        remaining = shared_state[2]


cdef float median(float[::1] values,
                  const unsigned start,
                  const unsigned end) noexcept nogil:
    # Get the median of `values[start:end]`, partially sorting it in-place
    cdef unsigned i, middle = start + (end - start) / 2
    cdef float lower

    nth_element(&values[start], &values[middle], &values[0] + end)
    if (end - start) % 2 == 1:
        return values[middle]
    lower = values[start]
    for i in range(start + 1, middle):
        lower = max(lower, values[i])
    return (lower + values[middle]) * <float> 0.5


cdef unsigned _group_cells_coded(const unsigned_code[::1] codes,
                                 const unsigned char[::1] QC_mask,
                                 unsigned[::1] cells,
                                 unsigned[::1] batch_offsets,
                                 unsigned num_threads):
    # Group QC-passing cell indices by compact integer batch code in two
    # parallel passes, preserving ascending cell order within each batch
    cdef unsigned thread_index, start, end, cell, code, count, \
        num_cells = codes.shape[0], num_codes = batch_offsets.shape[0] - 1, \
        code_stride = ((num_codes + 15) / 16) * 16, num_batches = 0, \
        offset = 0
    cdef bint has_QC = QC_mask is not None
    cdef numa_vector[unsigned] counts_buffer
    cdef unsigned[:, ::1] counts

    num_threads = min(num_threads, max(1U, num_cells / 4096U))
    if num_codes > 16384:
        num_threads = min(num_threads, max(1U, 16_777_216U / num_codes))
    counts_buffer = numa_vector[unsigned_](num_threads)
    counts_buffer.resize(<unsigned long long> num_threads * code_stride)
    counts = <unsigned[:num_threads, :code_stride]> counts_buffer.data()

    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_cells / \
                num_threads
            end = <unsigned long long> (thread_index + 1) * num_cells / \
                num_threads
            if has_QC:
                for cell in range(start, end):
                    if QC_mask[cell]:
                        counts[thread_index, codes[cell]] += 1
            else:
                for cell in range(start, end):
                    counts[thread_index, codes[cell]] += 1

        batch_offsets[0] = 0
        for code in range(num_codes):
            for thread_index in range(num_threads):
                count = counts[thread_index, code]
                counts[thread_index, code] = offset
                offset += count
            if offset > batch_offsets[num_batches]:
                num_batches += 1
                batch_offsets[num_batches] = offset

        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_cells / \
                num_threads
            end = <unsigned long long> (thread_index + 1) * num_cells / \
                num_threads
            if has_QC:
                for cell in range(start, end):
                    if QC_mask[cell]:
                        code = codes[cell]
                        cells[counts[thread_index, code]] = cell
                        counts[thread_index, code] += 1
            else:
                for cell in range(start, end):
                    code = codes[cell]
                    cells[counts[thread_index, code]] = cell
                    counts[thread_index, code] += 1

    return num_batches


def group_cells(codes,
                const unsigned char[::1] QC_mask,
                unsigned[::1] cells,
                unsigned[::1] batch_offsets,
                unsigned num_threads):
    # Group QC-passing cell indices by batch in parallel into `cells` and
    # `batch_offsets`, returning the number of non-empty batches
    cdef unsigned thread_index, start, end, cell, count, offset = 0, \
        num_cells = cells.shape[0]
    cdef uninitialized_vector[unsigned] thread_offsets

    if codes is not None:
        if codes.dtype.itemsize == 1:
            return _group_cells_coded[unsigned_char_](
                codes, QC_mask, cells, batch_offsets, num_threads)
        if codes.dtype.itemsize == 2:
            return _group_cells_coded[unsigned_short_](
                codes, QC_mask, cells, batch_offsets, num_threads)
        return _group_cells_coded[unsigned_](
            codes, QC_mask, cells, batch_offsets, num_threads)

    num_threads = min(num_threads, max(1U, num_cells / 4096U))
    if QC_mask is None:
        for cell in prange(num_cells, nogil=True, num_threads=num_threads):
            cells[cell] = cell
        batch_offsets[0] = 0
        batch_offsets[1] = num_cells
        return 1 if num_cells > 0 else 0

    thread_offsets.resize(num_threads)
    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_cells / \
                num_threads
            end = <unsigned long long> (thread_index + 1) * num_cells / \
                num_threads
            count = 0
            for cell in range(start, end):
                count = count + (QC_mask[cell] != 0)
            thread_offsets[thread_index] = count
        for thread_index in range(num_threads):
            count = thread_offsets[thread_index]
            thread_offsets[thread_index] = offset
            offset += count
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned long long> thread_index * num_cells / \
                num_threads
            end = <unsigned long long> (thread_index + 1) * num_cells / \
                num_threads
            count = thread_offsets[thread_index]
            for cell in range(start, end):
                if QC_mask[cell]:
                    cells[count] = cell
                    count = count + 1
    batch_offsets[0] = 0
    batch_offsets[1] = offset
    return 1 if offset > 0 else 0


cdef inline unsigned long long get_offset(
        const int[::1] indptr32,
        const long long[::1] indptr64,
        const unsigned i) noexcept nogil:
    return indptr32[i] if indptr64 is None else indptr64[i]


def find_doublets(const unsigned_numeric[::1] data,
                  const indices_type[::1] indices,
                  const int[::1] indptr32,
                  const long long[::1] indptr64,
                  const unsigned[::1] cells,
                  const unsigned[::1] batch_offsets,
                  const unsigned num_total_genes,
                  const unsigned num_genes,
                  const float doublet_fraction,
                  const bint is_csr,
                  char[::1] singlets,
                  float[::1] doublet_scores,
                  unsigned num_threads):
    # Each cell's expression of its batch's highly variable genes is stored as
    # a bitset. Bitsets are computed in blocks of 64 consecutive cells from the
    # same batch, so that a block can be cheaply transposed to get a 64-bit
    # integer per gene. Each thread is assigned a contiguous range of blocks. A
    # "segment" is the part of a thread's range that's from a single batch:
    # each segment gets its own gene detection counts, which are then summed
    # across each batch's segments.
    cdef unsigned thread_index, batch, block, cell, i, j, segment, \
        first_segment, first_block, last_block, first_batch, last_batch, \
        first_gene, last_gene, gene, hvg, slot, word, start, end, size, \
        row, cell_i, cell_j, count, num_active, num_slab_blocks, \
        num_doublets, tile_genes, tile_end, tile_offset, score_chunk, \
        chunk_start, chunk_end, bits, threshold_bits, lower_bits, \
        slice_start, slice_end, ties_before, ties_needed, num_score_chunks, \
        num_valid_slots, num_active_words, num_blocks = 0, num_segments = 0, \
        num_barrier_rounds = 0, num_batches = batch_offsets.shape[0] - 1, \
        num_words = (num_genes + 63) / 64, stride = num_words * 64, \
        slab_blocks = 64, num_rows = num_batches * num_genes, \
        score_chunk_blocks = 16, batch_stride = ((num_batches + 16) / 16) * 16
    cdef unsigned long long offset, epoch, state, random_bits, c_i, c_j, obs, \
        bit_mask, pair_offset, num_pairs = \
        (<unsigned long long> num_genes * (num_genes + 1)) / 2
    cdef long long block_size, active_nnz
    cdef double inverse_num_cells_squared, log_p
    cdef bint use_parallel_select, \
        simulate = doublet_fraction == <float> -1, \
        constant = False, duplicates = False, \
        use_byte_batch = (not is_csr) and num_batches > 1 and \
            num_batches <= 255, \
        use_short_batch = (not is_csr) and num_batches > 255 and \
            num_batches <= 65535, \
        all_cells_active = (not is_csr) and num_batches == 1 and \
            cells.shape[0] == singlets.shape[0], \
        use_active_bits = (not is_csr) and num_batches == 1 and \
            cells.shape[0] < singlets.shape[0]
    cdef str error_message
    cdef uninitialized_vector[unsigned] batch_blocks, batch_segments, \
        block_batches, block_starts, thread_blocks, thread_segments, \
        segment_blocks, batch_num_genes, detection_counts_buffer, \
        hvgs_buffer, batch_hvgs_buffer, order_buffer, active_gene_list, \
        thread_active_genes, shared_state_buffer
    cdef uninitialized_vector[float] distances_buffer, thresholds
    cdef uninitialized_vector[long long] block_offsets_buffer, \
        active_offsets_buffer
    cdef numa_vector[unsigned] counts_buffer, coexpression_buffer, \
        cell_slots, tile_counts_buffer, radix_counts_buffer
    cdef numa_vector[unsigned_char_] cell_batch_bytes_buffer
    cdef numa_vector[unsigned_short_] cell_batch_shorts_buffer
    cdef numa_vector[unsigned long long] expressed_buffer, multiple_buffer, \
        gene_expressed_buffer, gene_multiple_buffer, simulated_buffer, \
        gene_bits_buffer, gene_cells_buffer, cell_active_buffer
    cdef numa_vector[float] S_buffer, masks_buffer, scores_buffer, \
        simulated_scores_buffer
    cdef vector[unsigned_long_long_] barrier_flags
    cdef vector[unsigned] active_genes
    cdef unsigned[:, ::1] counts, detection_counts, hvgs, batch_hvgs, \
        coexpression, radix_counts = None
    cdef unsigned[:, :, ::1] tile_counts = None
    cdef unsigned[::1] order = None, shared_state = None
    cdef unsigned char[::1] cell_batch_bytes = None
    cdef unsigned short[::1] cell_batch_shorts = None
    cdef unsigned long long[:, ::1] expressed, gene_cells, multiple = None, \
        gene_expressed = None, gene_multiple = None, simulated = None
    cdef unsigned long long[:, :, ::1] gene_bits
    cdef unsigned long long[::1] cell_active = None
    cdef float[:, ::1] distances
    cdef float[:, :, ::1] S, masks
    cdef float[::1] cxds_scores, simulated_scores = None
    cdef long long[::1] block_offsets, active_offsets = None
    cdef SigintChecker checker

    # Split cells into blocks
    batch_blocks.resize(num_batches + 1)
    batch_blocks[0] = 0
    for batch in range(num_batches):
        num_blocks += \
            (batch_offsets[batch + 1] - batch_offsets[batch] + 63) / 64
        batch_blocks[batch + 1] = num_blocks
    block_batches.resize(num_blocks + 1)
    block_starts.resize(num_blocks + 1)
    for batch in range(num_batches):
        for block in range(batch_blocks[batch], batch_blocks[batch + 1]):
            block_batches[block] = batch
            block_starts[block] = \
                batch_offsets[batch] + (block - batch_blocks[batch]) * 64
    block_batches[num_blocks] = num_batches
    block_starts[num_blocks] = cells.shape[0]
    num_valid_slots = num_blocks * 64
    num_score_chunks = (num_blocks + score_chunk_blocks - 1) / \
        score_chunk_blocks

    # Assign blocks to threads, balancing the number of sparse matrix elements
    # per thread (for CSR) or the number of cells per thread (for CSC)
    num_threads = min(num_threads, num_blocks)
    block_offsets_buffer.resize(num_blocks + 1)
    block_offsets = <long long[:num_blocks + 1]> block_offsets_buffer.data()
    block_offsets[0] = 0
    for block in prange(num_blocks, nogil=True, num_threads=num_threads):
        if is_csr:
            block_size = 0
            for i in range(block_starts[block], block_starts[block + 1]):
                block_size = block_size + \
                    get_offset(indptr32, indptr64, cells[i] + 1) - \
                    get_offset(indptr32, indptr64, cells[i])
        else:
            block_size = block_starts[block + 1] - block_starts[block]
        block_offsets[block + 1] = block_size
    for block in range(num_blocks):
        block_offsets[block + 1] += block_offsets[block]
    thread_blocks.resize(num_threads + 1)
    get_thread_offsets(block_offsets, thread_blocks.data(), num_threads)

    # Split each thread's blocks into segments
    thread_segments.resize(num_threads + 1)
    batch_segments.resize(num_batches + 1)
    segment_blocks.resize(num_threads + num_batches + 1)
    for thread_index in range(num_threads):
        thread_segments[thread_index] = num_segments
        block = thread_blocks[thread_index]
        while block < thread_blocks[thread_index + 1]:
            batch = block_batches[block]
            if block == batch_blocks[batch]:
                batch_segments[batch] = num_segments
            segment_blocks[num_segments] = block
            num_segments += 1
            block = min(batch_blocks[batch + 1],
                        thread_blocks[thread_index + 1])
    thread_segments[num_threads] = num_segments
    batch_segments[num_batches] = num_segments
    segment_blocks[num_segments] = num_blocks

    use_parallel_select = num_threads > 1 and num_batches <= 16

    # Allocate outside the parallel region, since allocating inside would make
    # each thread acquire the GIL
    counts_buffer = numa_vector[unsigned_](num_threads)
    counts_buffer.resize(<unsigned long long> num_segments * num_total_genes)
    counts = <unsigned[:num_segments, :num_total_genes]> counts_buffer.data()
    batch_num_genes.resize(num_batches)
    detection_counts_buffer.resize(num_rows)
    detection_counts = <unsigned[:num_batches, :num_genes]> \
        detection_counts_buffer.data()
    hvgs_buffer.resize(num_rows)
    hvgs = <unsigned[:num_batches, :num_genes]> hvgs_buffer.data()
    distances_buffer.resize(<unsigned long long> num_threads * num_genes)
    distances = <float[:num_threads, :num_genes]> distances_buffer.data()
    expressed_buffer = numa_vector[unsigned_long_long_](num_threads)
    expressed_buffer.resize(<unsigned long long> cells.shape[0] * num_words)
    expressed = <unsigned long long[:cells.shape[0], :num_words]> \
        expressed_buffer.data()
    gene_cells_buffer = numa_vector[unsigned_long_long_](num_threads)
    gene_cells_buffer.resize(<unsigned long long> num_threads * stride)
    gene_cells = <unsigned long long[:num_threads, :stride]> \
        gene_cells_buffer.data()
    gene_bits_buffer = numa_vector[unsigned_long_long_](num_threads)
    gene_bits_buffer.resize(
        <unsigned long long> num_threads * stride * slab_blocks)
    gene_bits = <unsigned long long[:num_threads, :stride, :slab_blocks]> \
        gene_bits_buffer.data()
    coexpression_buffer = numa_vector[unsigned_](num_threads)
    coexpression_buffer.resize(<unsigned long long> num_batches * num_pairs)
    coexpression = <unsigned[:num_batches, :num_pairs]> \
        coexpression_buffer.data()
    S_buffer = numa_vector[float](num_threads)
    S_buffer.resize(<unsigned long long> num_rows * stride)
    S = <float[:num_batches, :num_genes, :stride]> S_buffer.data()
    masks_buffer = numa_vector[float](num_threads)
    masks_buffer.resize(<unsigned long long> num_threads * 16 * stride)
    masks = <float[:num_threads, :16, :stride]> masks_buffer.data()
    scores_buffer = numa_vector[float](num_threads)
    scores_buffer.resize(cells.shape[0])
    cxds_scores = <float[:cells.shape[0]]> scores_buffer.data()
    if simulate:
        multiple_buffer = numa_vector[unsigned_long_long_](num_threads)
        multiple_buffer.resize(<unsigned long long> cells.shape[0] * num_words)
        multiple = <unsigned long long[:cells.shape[0], :num_words]> \
            multiple_buffer.data()
        simulated_buffer = numa_vector[unsigned_long_long_](num_threads)
        simulated_buffer.resize(
            <unsigned long long> num_threads * 64 * num_words)
        simulated = <unsigned long long[:num_threads * 64, :num_words]> \
            simulated_buffer.data()
        simulated_scores_buffer = numa_vector[float](num_threads)
        simulated_scores_buffer.resize(cells.shape[0])
        simulated_scores = <float[:cells.shape[0]]> \
            simulated_scores_buffer.data()
        thresholds.resize(num_batches)
    elif not use_parallel_select:
        order_buffer.resize(cells.shape[0])
        order = <unsigned[:cells.shape[0]]> order_buffer.data()
    if use_parallel_select:
        radix_counts_buffer = numa_vector[unsigned_](num_threads)
        radix_counts_buffer.resize(<unsigned long long> num_threads * 2048)
        radix_counts = <unsigned[:num_threads, :2048]> \
            radix_counts_buffer.data()
        shared_state_buffer.resize(4)
        shared_state = <unsigned[:4]> shared_state_buffer.data()
    if not is_csr:
        cell_slots = numa_vector[unsigned_](num_threads)
        cell_slots.resize(singlets.shape[0])
        active_genes.resize(num_total_genes)
        active_gene_list.resize(num_total_genes)
        active_offsets_buffer.resize(num_total_genes + 1)
        active_offsets = <long long[:num_total_genes + 1]> \
            active_offsets_buffer.data()
        thread_active_genes.resize(num_threads + 1)
        if use_active_bits:
            num_active_words = (singlets.shape[0] + 63) / 64
            cell_active_buffer = numa_vector[unsigned_long_long_](num_threads)
            cell_active_buffer.resize(num_active_words)
            cell_active = <unsigned long long[:num_active_words]> \
                cell_active_buffer.data()
        elif use_byte_batch:
            cell_batch_bytes_buffer = numa_vector[unsigned_char_](num_threads)
            cell_batch_bytes_buffer.resize(singlets.shape[0])
            cell_batch_bytes = <unsigned char[:singlets.shape[0]]> \
                cell_batch_bytes_buffer.data()
        elif use_short_batch:
            cell_batch_shorts_buffer = \
                numa_vector[unsigned_short_](num_threads)
            cell_batch_shorts_buffer.resize(singlets.shape[0])
            cell_batch_shorts = <unsigned short[:singlets.shape[0]]> \
                cell_batch_shorts_buffer.data()
        if num_batches > 1:
            tile_genes = 16 if num_batches <= 128 else 8
            tile_counts_buffer = numa_vector[unsigned_](num_threads)
            tile_counts_buffer.resize(
                <unsigned long long> num_threads * tile_genes * batch_stride)
            tile_counts = \
                <unsigned[:num_threads, :tile_genes, :batch_stride]> \
                tile_counts_buffer.data()
        batch_hvgs_buffer.resize(
            <unsigned long long> num_threads * batch_stride)
        batch_hvgs = <unsigned[:num_threads, :batch_stride]> \
            batch_hvgs_buffer.data()
        gene_expressed_buffer = numa_vector[unsigned_long_long_](num_threads)
        gene_expressed_buffer.resize(<unsigned long long> stride * num_blocks)
        gene_expressed = <unsigned long long[:stride, :num_blocks]> \
            gene_expressed_buffer.data()
        if simulate:
            gene_multiple_buffer = \
                numa_vector[unsigned_long_long_](num_threads)
            gene_multiple_buffer.resize(
                <unsigned long long> stride * num_blocks)
            gene_multiple = <unsigned long long[:stride, :num_blocks]> \
                gene_multiple_buffer.data()
    while (1U << num_barrier_rounds) < num_threads:
        num_barrier_rounds += 1
    barrier_flags.resize(num_barrier_rounds * num_threads * THREAD_STRIDE)

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        epoch = 0
        first_block = thread_blocks[thread_index]
        last_block = thread_blocks[thread_index + 1]
        first_batch = <unsigned long long> thread_index * num_batches / \
            num_threads
        last_batch = <unsigned long long> (thread_index + 1) * num_batches / \
            num_threads

        # Get the detection count of each gene in each batch. For CSC, also map
        # each cell to its "slot", 64 times its block plus its index within the
        # block; cells failing QC get a slot in a dummy block and batch.
        if is_csr:
            for segment in range(thread_segments[thread_index],
                                 thread_segments[thread_index + 1]):
                for block in range(segment_blocks[segment],
                                   segment_blocks[segment + 1]):
                    for i in range(block_starts[block],
                                   block_starts[block + 1]):
                        for offset in range(
                                get_offset(indptr32, indptr64, cells[i]),
                                get_offset(indptr32, indptr64, cells[i] + 1)):
                            counts[segment, indices[offset]] += 1
                    if block % 128 == 127 and checker.interrupted():
                        break
            barrier(barrier_flags, num_threads, thread_index, epoch)
            first_gene = <unsigned long long> thread_index * \
                num_total_genes / num_threads
            last_gene = <unsigned long long> (thread_index + 1) * \
                num_total_genes / num_threads
            for batch in range(num_batches):
                first_segment = batch_segments[batch]
                for segment in range(first_segment + 1,
                                     batch_segments[batch + 1]):
                    for gene in range(first_gene, last_gene):
                        counts[first_segment, gene] += counts[segment, gene]
        else:
            for cell in range(
                    <unsigned long long> thread_index * singlets.shape[0] /
                    num_threads,
                    <unsigned long long> (thread_index + 1) *
                    singlets.shape[0] / num_threads):
                cell_slots[cell] = num_valid_slots
                if use_byte_batch:
                    cell_batch_bytes[cell] = num_batches
                elif use_short_batch:
                    cell_batch_shorts[cell] = num_batches
            barrier(barrier_flags, num_threads, thread_index, epoch)
            for block in range(first_block, last_block):
                start = block_starts[block]
                batch = block_batches[block]
                for i in range(start, block_starts[block + 1]):
                    cell = cells[i]
                    cell_slots[cell] = block * 64 + i - start
                    if use_byte_batch:
                        cell_batch_bytes[cell] = batch
                    elif use_short_batch:
                        cell_batch_shorts[cell] = batch
            if use_active_bits:
                barrier(barrier_flags, num_threads, thread_index, epoch)
                for word in range(
                        <unsigned long long> thread_index *
                        cell_active.shape[0] / num_threads,
                        <unsigned long long> (thread_index + 1) *
                        cell_active.shape[0] / num_threads):
                    bit_mask = 0
                    start = word * 64
                    end = min(start + 64, <unsigned> singlets.shape[0])
                    for cell in range(start, end):
                        if cell_slots[cell] < num_valid_slots:
                            bit_mask |= 1ULL << (cell - start)
                    cell_active[word] = bit_mask
            barrier(barrier_flags, num_threads, thread_index, epoch)
            if all_cells_active:
                first_gene = <unsigned long long> thread_index * \
                    num_total_genes / num_threads
                last_gene = <unsigned long long> (thread_index + 1) * \
                    num_total_genes / num_threads
                for gene in range(first_gene, last_gene):
                    counts[0, gene] = \
                        get_offset(indptr32, indptr64, gene + 1) - \
                        get_offset(indptr32, indptr64, gene)
            else:
                first_gene, last_gene = get_thread_offset_indptr(
                    indptr32, indptr64, thread_index, num_threads)
                if num_batches == 1:
                    for gene in range(first_gene, last_gene):
                        count = 0
                        for offset in range(
                                get_offset(indptr32, indptr64, gene),
                                get_offset(indptr32, indptr64, gene + 1)):
                            cell = indices[offset]
                            count = count + (
                                (cell_active[cell >> 6] >> (cell & 63)) & 1)
                        counts[0, gene] = count
                        if gene % 32 == 31 and checker.interrupted():
                            break
                else:
                    gene = first_gene
                    while gene < last_gene:
                        tile_end = min(gene + tile_genes, last_gene)
                        for tile_offset in range(tile_end - gene):
                            for batch in range(num_batches):
                                tile_counts[thread_index, tile_offset,
                                            batch] = 0
                            for offset in range(
                                    get_offset(indptr32, indptr64,
                                               gene + tile_offset),
                                    get_offset(indptr32, indptr64,
                                               gene + tile_offset + 1)):
                                cell = indices[offset]
                                if use_byte_batch:
                                    batch = cell_batch_bytes[cell]
                                elif use_short_batch:
                                    batch = cell_batch_shorts[cell]
                                else:
                                    batch = block_batches[
                                        cell_slots[cell] / 64]
                                tile_counts[thread_index, tile_offset,
                                            batch] += 1
                        for batch in range(num_batches):
                            first_segment = batch_segments[batch]
                            for tile_offset in range(tile_end - gene):
                                counts[first_segment, gene + tile_offset] = \
                                    tile_counts[thread_index, tile_offset,
                                                batch]
                        gene = tile_end
                        if checker.interrupted():
                            break
        barrier(barrier_flags, num_threads, thread_index, epoch)

        # Subset to the `num_genes` genes with detection rates closest to 50%
        # in each batch, excluding genes with detection rates of 0% or 100%.
        # Then, replace the batch's detection counts with a mapping from each
        # gene to its index in `hvgs`, or `UINT_MAX` if not highly variable.
        for batch in range(first_batch, last_batch):
            segment = batch_segments[batch]
            size = batch_offsets[batch + 1] - batch_offsets[batch]
            batch_num_genes[batch] = get_hvgs(
                counts[segment], detection_counts[batch], hvgs[batch],
                distances[thread_index], size, num_total_genes, num_genes)
            if batch_num_genes[batch] == 0 and size > 1:
                atomic_or(constant, True)
            for gene in range(num_total_genes):
                counts[segment, gene] = UINT_MAX
            for hvg in range(batch_num_genes[batch]):
                gene = hvgs[batch, hvg]
                counts[segment, gene] = hvg
                if not is_csr:
                    atomic_add(active_genes[gene], 1)
        barrier(barrier_flags, num_threads, thread_index, epoch)

        # For CSC, get bitmasks of which cells in each block have a count of at
        # least 1 (`gene_expressed`) and at least 2 (`gene_multiple`) for each
        # highly variable gene. Balance active genes across threads by column
        # nonzeros.
        if not is_csr:
            if thread_index == 0:
                num_active = 0
                active_offsets[0] = 0
                for gene in range(num_total_genes):
                    if active_genes[gene] != 0:
                        active_gene_list[num_active] = gene
                        active_nnz = \
                            get_offset(indptr32, indptr64, gene + 1) - \
                            get_offset(indptr32, indptr64, gene)
                        active_offsets[num_active + 1] = \
                            active_offsets[num_active] + active_nnz
                        num_active = num_active + 1
                get_thread_offsets(active_offsets[:num_active + 1],
                                   thread_active_genes.data(), num_threads)
            barrier(barrier_flags, num_threads, thread_index, epoch)
            batch_hvgs[thread_index, num_batches] = UINT_MAX
            for i in range(thread_active_genes[thread_index],
                           thread_active_genes[thread_index + 1]):
                gene = active_gene_list[i]
                if num_batches == 1:
                    hvg = counts[0, gene]
                    for offset in range(
                            get_offset(indptr32, indptr64, gene),
                            get_offset(indptr32, indptr64, gene + 1)):
                        slot = cell_slots[indices[offset]]
                        if slot < num_valid_slots:
                            block = slot >> 6
                            bit_mask = 1ULL << (slot & 63)
                            gene_expressed[hvg, block] |= bit_mask
                            if simulate:
                                gene_multiple[hvg, block] |= bit_mask & (
                                    0ULL - (data[offset] >
                                            <unsigned_numeric> 1))
                else:
                    for batch in range(num_batches):
                        batch_hvgs[thread_index, batch] = \
                            counts[batch_segments[batch], gene]
                    for offset in range(
                            get_offset(indptr32, indptr64, gene),
                            get_offset(indptr32, indptr64, gene + 1)):
                        cell = indices[offset]
                        if use_byte_batch:
                            batch = cell_batch_bytes[cell]
                        elif use_short_batch:
                            batch = cell_batch_shorts[cell]
                        else:
                            batch = block_batches[cell_slots[cell] / 64]
                        hvg = batch_hvgs[thread_index, batch]
                        if hvg != UINT_MAX:
                            slot = cell_slots[cell]
                            block = slot >> 6
                            bit_mask = 1ULL << (slot & 63)
                            gene_expressed[hvg, block] |= bit_mask
                            if simulate:
                                gene_multiple[hvg, block] |= bit_mask & (
                                    0ULL - (data[offset] >
                                            <unsigned_numeric> 1))
                if checker.interrupted():
                    break
            barrier(barrier_flags, num_threads, thread_index, epoch)

        # Get bitmasks of which highly variable genes have a count of at least
        # 1 (`expressed`) and at least 2 (`multiple`) in each cell. Then, count
        # how many cells co-express each pair of genes, `slab_blocks` blocks at
        # a time so that the blocks' bitmasks fit in the L2 cache.
        for segment in range(thread_segments[thread_index],
                             thread_segments[thread_index + 1]):
            last_block = segment_blocks[segment + 1]
            batch = block_batches[segment_blocks[segment]]
            first_segment = batch_segments[batch]
            num_slab_blocks = 0
            for block in range(segment_blocks[segment], last_block):
                start = block_starts[block]
                end = block_starts[block + 1]
                if is_csr:
                    for i in range(start, end):
                        for offset in range(
                                get_offset(indptr32, indptr64, cells[i]),
                                get_offset(indptr32, indptr64, cells[i] + 1)):
                            hvg = counts[first_segment, indices[offset]]
                            if hvg != UINT_MAX:
                                word = hvg >> 6
                                bit_mask = 1ULL << (hvg & 63)
                                expressed[i, word] |= bit_mask
                                if simulate:
                                    multiple[i, word] |= bit_mask & (
                                        0ULL - (data[offset] >
                                                <unsigned_numeric> 1))
                    get_gene_cells(expressed, start, end - start, gene_cells,
                                   thread_index)
                    for hvg in range(num_genes):
                        gene_bits[thread_index, hvg, num_slab_blocks] = \
                            gene_cells[thread_index, hvg]
                else:
                    for hvg in range(stride):
                        gene_bits[thread_index, hvg, num_slab_blocks] = \
                            gene_expressed[hvg, block]
                    get_cell_genes(gene_expressed, block, start, end,
                                   gene_cells, thread_index, expressed)
                    if simulate:
                        get_cell_genes(gene_multiple, block, start, end,
                                       gene_cells, thread_index, multiple)
                num_slab_blocks = num_slab_blocks + 1
                if num_slab_blocks == slab_blocks or block == last_block - 1:
                    count_coexpression(gene_bits, thread_index,
                                       num_slab_blocks, num_genes,
                                       coexpression, batch)
                    num_slab_blocks = 0
                if block % 128 == 127 and checker.interrupted():
                    break
        barrier(barrier_flags, num_threads, thread_index, epoch)

        # obs[i, j] is the number of cells in which exactly one of the two
        # genes i and j is expressed. If we define:
        # - (1) as the number of cells where gene i is expressed
        # - (2) as the number of cells where gene j is expressed
        # - (3) as the number of cells where both genes i and j are expressed
        # then obs[i, j] = (1) + (2) - 2 * (3).
        #
        # The probability that exactly one of genes i and j is detected,
        # p_i * (1 - p_j) + (1 - p_i) * p_j, where p_i and p_j are the genes'
        # detection rates, is computed from the integer detection counts c_i
        # and c_j as (c_i * (n - c_j) + (n - c_i) * c_j) / n^2.
        #
        # `S` contains the upper-tail log binomial p-values of `obs`.
        row = thread_index
        while row < num_rows:
            batch = row / num_genes
            i = row % num_genes
            row = row + num_threads
            if i >= batch_num_genes[batch]:
                continue
            pair_offset = \
                (<unsigned long long> i * (2 * num_genes - i + 1)) / 2
            c_i = detection_counts[batch, i]
            # A gene is only counted once per cell in `coexpression[i, i]`,
            # even if the cell has duplicate entries for it
            if coexpression[batch, pair_offset] != c_i:
                atomic_or(duplicates, True)
            size = batch_offsets[batch + 1] - batch_offsets[batch]
            inverse_num_cells_squared = \
                1.0 / (<unsigned long long> size * size)
            for j in range(i + 1, batch_num_genes[batch]):
                c_j = detection_counts[batch, j]
                obs = c_i + c_j - \
                    2ULL * coexpression[batch, pair_offset + j - i]
                log_p = 0 if obs == 0 else binom_logsf(
                    k=obs - 1, n=size,
                    p=(c_i * (size - c_j) + (size - c_i) * c_j) *
                    inverse_num_cells_squared)
                # Round to 0 if too small for a normal float. Due to
                # `-ffast-math`, only some threads flush denormal floats to 0,
                # so they'd make scores depend on which thread computed them.
                S[batch, i, j] = <float> log_p if log_p <= -<double> FLT_MIN \
                    else <float> 0
        barrier(barrier_flags, num_threads, thread_index, epoch)

        # Calculate each cell's cxds score: the sum of `-S[i, j]` across all
        # gene pairs `i` and `j` that are both expressed by the cell. If
        # `doublet_fraction is None`, also simulate as many doublets as there
        # are cells in the batch, and compute their cxds scores using the
        # original `S` matrix derived from the real data. Distribute blocks in
        # interleaved chunks of 16 blocks so scoring is balanced even when CSR
        # nonzeros or HVG densities vary across cells, while keeping `S[batch]`
        # hot in L2.
        score_chunk = thread_index
        while score_chunk < num_score_chunks:
            chunk_start = score_chunk * score_chunk_blocks
            chunk_end = min(chunk_start + score_chunk_blocks, num_blocks)
            score_chunk = score_chunk + num_threads
            for block in range(chunk_start, chunk_end):
                batch = block_batches[block]
                start = block_starts[block]
                end = block_starts[block + 1]
                score_block(expressed, start, end - start, S, batch,
                            batch_num_genes[batch], masks, gene_cells,
                            thread_index, cxds_scores, start)
                if simulate:
                    size = batch_offsets[batch + 1] - batch_offsets[batch]
                    for i in range(start, end):
                        state = srand(i - batch_offsets[batch])
                        cell_i = batch_offsets[batch] + randint(size, &state)
                        cell_j = batch_offsets[batch] + randint(size, &state)
                        for word in range(num_words):
                            # A simulated doublet expresses the genes that are
                            # expressed by both cells or have a count of at
                            # least 2 in either, and has a 50% chance of
                            # expressing those with a count of 1 in one cell
                            # and 0 in the other
                            random_bits = rand(&state)
                            random_bits = random_bits << 32 | rand(&state)
                            simulated[thread_index * 64 + i - start, word] = \
                                multiple[cell_i, word] | \
                                multiple[cell_j, word] | \
                                (expressed[cell_i, word] &
                                 expressed[cell_j, word]) | \
                                ((expressed[cell_i, word] ^
                                  expressed[cell_j, word]) & random_bits)
                    score_block(simulated, thread_index * 64, end - start, S,
                                batch, batch_num_genes[batch], masks,
                                gene_cells, thread_index, simulated_scores,
                                start)
            if checker.interrupted():
                break
        barrier(barrier_flags, num_threads, thread_index, epoch)

        if use_parallel_select:
            for batch in range(num_batches):
                start = batch_offsets[batch]
                end = batch_offsets[batch + 1]
                size = end - start
                if simulate:
                    parallel_select_kth(
                        simulated_scores, start, end, size / 2, radix_counts,
                        shared_state, barrier_flags, num_threads,
                        thread_index, epoch)
                    threshold_bits = shared_state[0]
                    if size % 2 == 1 or shared_state[1] < size / 2:
                        if thread_index == 0:
                            thresholds[batch] = bits_to_float(threshold_bits)
                    else:
                        slice_start = start + <unsigned> (
                            <unsigned long long> thread_index * size /
                            num_threads)
                        slice_end = start + <unsigned> (
                            <unsigned long long> (thread_index + 1) * size /
                            num_threads)
                        lower_bits = 0
                        for i in range(slice_start, slice_end):
                            bits = float_to_ordered_bits(simulated_scores[i])
                            if bits < threshold_bits and bits > lower_bits:
                                lower_bits = bits
                        radix_counts[thread_index, 0] = lower_bits
                        barrier(barrier_flags, num_threads, thread_index,
                                epoch)
                        if thread_index == 0:
                            lower_bits = 0
                            for i in range(num_threads):
                                if radix_counts[i, 0] > lower_bits:
                                    lower_bits = radix_counts[i, 0]
                            thresholds[batch] = \
                                (bits_to_float(lower_bits) +
                                 bits_to_float(threshold_bits)) * <float> 0.5
                    barrier(barrier_flags, num_threads, thread_index, epoch)
                else:
                    num_doublets = <unsigned> (size * doublet_fraction)
                    slice_start = start + <unsigned> (
                        <unsigned long long> thread_index * size / num_threads)
                    slice_end = start + <unsigned> (
                        <unsigned long long> (thread_index + 1) * size /
                        num_threads)
                    if num_doublets == 0:
                        for i in range(slice_start, slice_end):
                            singlets[cells[i]] = True
                    elif num_doublets < size:
                        parallel_select_kth(
                            cxds_scores, start, end, size - num_doublets,
                            radix_counts, shared_state, barrier_flags,
                            num_threads, thread_index, epoch)
                        threshold_bits = shared_state[0]
                        ties_needed = size - num_doublets - shared_state[1]
                        count = 0
                        for i in range(slice_start, slice_end):
                            if float_to_ordered_bits(cxds_scores[i]) == \
                                    threshold_bits:
                                count = count + 1
                        radix_counts[thread_index, 0] = count
                        barrier(barrier_flags, num_threads, thread_index,
                                epoch)
                        ties_before = 0
                        for i in range(thread_index):
                            ties_before = ties_before + radix_counts[i, 0]
                        for i in range(slice_start, slice_end):
                            bits = float_to_ordered_bits(cxds_scores[i])
                            if bits < threshold_bits:
                                singlets[cells[i]] = True
                            elif bits == threshold_bits and \
                                    ties_before < ties_needed:
                                singlets[cells[i]] = True
                                ties_before = ties_before + 1
                    barrier(barrier_flags, num_threads, thread_index, epoch)
        else:
            for batch in range(first_batch, last_batch):
                start = batch_offsets[batch]
                end = batch_offsets[batch + 1]
                if simulate:
                    thresholds[batch] = median(simulated_scores, start, end)
                else:
                    # Call a fixed fraction of cells as doublets
                    num_doublets = <unsigned> ((end - start) *
                                               doublet_fraction)
                    for i in range(start, end):
                        order[i] = i
                    nth_element(&order[start], &order[start] + num_doublets,
                                &order[0] + end,
                                CompareGreater(&cxds_scores[0]))
                    for i in range(start + num_doublets, end):
                        singlets[cells[order[i]]] = True
            barrier(barrier_flags, num_threads, thread_index, epoch)

        # If `doublet_fraction is None`, call doublets based on whether their
        # cxds score is above the median cxds score for simulated doublets
        for block in range(
                <unsigned long long> thread_index * num_blocks / num_threads,
                <unsigned long long> (thread_index + 1) * num_blocks /
                num_threads):
            batch = block_batches[block]
            for i in range(block_starts[block], block_starts[block + 1]):
                if simulate:
                    singlets[cells[i]] = cxds_scores[i] <= thresholds[batch]
                if doublet_scores is not None:
                    doublet_scores[cells[i]] = cxds_scores[i]

    if constant:
        error_message = 'all genes are present in either 0% or 100% of cells'
        raise ValueError(error_message)
    if duplicates:
        error_message = (
            'X contains duplicate entries; sum them with '
            'sc.X.sum_duplicates() first')
        raise ValueError(error_message)
