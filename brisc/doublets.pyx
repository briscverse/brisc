# Functionality for doublet detection

from cython.parallel cimport parallel, prange, threadid
from libc.float cimport FLT_MAX
from .cyutils cimport abs, betacf, exp, get_thread_offset, log, log1p, \
    max_heap_pop, max_heap_replace_top, nth_element, rand, randint, sort, \
    sqrt, srand
from .types cimport indices_type, indptr_type, indptr_type2, unsigned_numeric


cdef double log_one_half = -0.6931471805599453
cdef double log_sqrt_2_pi = 0.91893853320467274
cdef double one_over_sqrt_2 = 0.70710678118654752
cdef double one_over_sqrt_pi = 0.5641895835477563
cdef double one_over_sqrt_2_pi = 0.39894228040143268
cdef double[5] gamma_A = [
    8.11614167470508450300E-4, -5.95061904284301438324E-4,
    7.93650340457716943945E-4, -2.77777777730099687205E-3,
    8.33333333333331927722E-2]
cdef double[6] gamma_B = [
    -1.37825152569120859100E3, -3.88016315134637840924E4,
    -3.31612992738871184744E5, -1.16237097492762307383E6,
    -1.72173700820839662146E6, -8.53555664245765465627E5]
cdef double[6] gamma_C = [
    -3.51815701436523470549E2, -1.70642106651881159223E4,
    -2.20528590553854454839E5, -1.13933444367982507207E6,
    -2.53252307177582951285E6, -2.01889141433532773231E6]
# Degree-10 Chebyshev approximation to erfcx(x) / t for t = 3.75 / (3.75 + x),
# x >= 0 (max relative error 2.5e-8)
cdef double[11] erfcx_coef = [
    -0.070918736986816944,
    0.24665835140170073,
    -0.2505712652429285,
    0.27356384247988774,
    -0.023667310554798489,
    0.13092691145822899,
    0.11296493483929962,
    0.13508050456999735,
    0.14506067790863006,
    0.15045152832819303,
    0.15045055162645429]


cdef inline double p1evl(const double x,
                         const double* coef,
                         const unsigned N) noexcept nogil:
    cdef double ans
    cdef unsigned i

    ans = x + coef[0]
    for i in range(1, N):
        ans = ans * x + coef[i]
    return ans


cdef inline double polevl(const double x,
                          const double* coef,
                          const unsigned N) noexcept nogil:
    cdef double ans
    cdef unsigned i

    ans = coef[0]
    for i in range(1, N):
        ans = ans * x + coef[i]
    return ans


cdef inline double gammaln(double x) noexcept nogil:
    # Simplified from
    # github.com/scipy/scipy/blob/main/scipy/special/xsf/cephes/gamma.h, based
    # on the knowledge that `x` will always be positive and finite when
    # calculating terms in the binomial distribution

    cdef double p, q, u, z

    if x < 13:
        z = 1
        p = 0
        u = x
        while u >= 3:
            p -= 1
            u = x + p
            z *= u
        while u < 2:
            z /= u
            p += 1
            u = x + p
        z = abs(z)
        if u == 2:
            return log(z)
        p -= 2
        x = x + p
        p = x * polevl(x, &gamma_B[0], 6) / \
            p1evl(x, &gamma_C[0], 6)
        return log(z) + p
    elif x >= 1000:
        q = (x - 0.5) * log(x) - x + log_sqrt_2_pi
        if x > 1e8:
            return q
        p = 1.0 / (x * x)
        p = ((7.9365079365079365079365e-4 * p -
              2.7777777777777777777778e-3) *
             p + 0.0833333333333333333333) / x
        return q + p
    else:
        q = (x - 0.5) * log(x) - x + log_sqrt_2_pi
        p = 1.0 / (x * x)
        return q + polevl(p, &gamma_A[0], 5) / x


cdef inline double erfcx_fast(const double x) noexcept nogil:
    cdef double t = 3.75 / (3.75 + x)
    return t * polevl(t, &erfcx_coef[0], 11)


cdef inline double log_erfc_small(const double x) noexcept nogil:
    # Small-|x| Taylor series for log(erfc(x)) from GSL (valid for |x| < 0.15)
    cdef double y = x * one_over_sqrt_pi
    cdef double series = 0.02629651521057465
    series = y * series - 0.001829764677455021
    series = y * series - 0.09439510239319526
    series = y * series + 0.28613578213673563
    series = y * series + 1.0
    series = y * series + 1.0
    return -2.0 * y * series


cdef inline double lr_logsf_upper(const double m,
                                  const double n,
                                  const double p,
                                  const double q,
                                  const bint complement) noexcept nogil:
    # Lugannani-Rice discrete saddlepoint approximation to
    # log P(Binomial(n, p) >= m) (or log(1 - P(...)) when `complement=True`)
    # for m > n * p (O(1) time, ~5e-4 max rel err for n * p * q > 100).
    cdef double inv_n = 1.0 / n, phat = m * inv_n, qhat = (n - m) * inv_n
    cdef double D = m * log(phat / p) + (n - m) * log(qhat / q)
    cdef double w = sqrt(2.0 * D)
    cdef double inv_u = (q * phat) / ((phat - p) * sqrt(m * qhat))
    cdef double val = 0.5 * erfcx_fast(w * one_over_sqrt_2) + \
        one_over_sqrt_2_pi * (inv_u - 1.0 / w)
    cdef double q_tail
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
    cdef double a, b, q, npq, mu, diff, sigma, z, z_corr, log_bt, log_q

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
            return log_erfc_small(z_corr * one_over_sqrt_2) + log_one_half
        if k + 1 > mu:
            return lr_logsf_upper(k + 1, n, p, q, False)
        return lr_logsf_upper(n - k, n, q, p, True)

    a = k + 1
    b = n - k
    log_bt = gammaln(a + b) - gammaln(a) - gammaln(b) + \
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
            return data[a] > data[b];
        }
    };
    """
    cdef cppclass CompareGreater:
        CompareGreater(const float*) noexcept
        bint operator()(unsigned, unsigned) noexcept


def get_hvgs(unsigned[::1] all_detection_counts,
             unsigned[::1] detection_counts,
             unsigned[::1] hvgs,
             float[::1] distances,
             const unsigned long long num_cells,
             const unsigned num_total_genes,
             unsigned num_genes):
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
    while True:
        gene = hvgs[0]
        detection_count = all_detection_counts[gene]
        if detection_count != 0 and detection_count != num_cells:
            break
        max_heap_pop(&hvgs[0], &distances[0], num_genes)
        num_genes -= 1
        if num_genes == 0:
            error_message = (
                'all genes are present in either 0% or 100% of cells')
            raise ValueError(error_message)

    # Sort the indices of the highly variable genes
    sort(&hvgs[0], &hvgs[0] + num_genes)

    # Populate `detection_counts` for the highly variable genes
    for i in range(num_genes):
        detection_counts[i] = all_detection_counts[hvgs[i]]

    # Return the number of genes (same as the input `num_genes` except in the
    # rare case mentioned above)
    return num_genes


cdef void _compute_obs(const unsigned[::1] detection_counts,
                       const indices_type[::1] indices,
                       const indptr_type[::1] indptr,
                       unsigned[:, ::1] obs,
                       unsigned num_threads) noexcept:

    # obs[i, j] is the number of cells in which exactly one of the two genes i
    # and j is expressed. If we define:
    # - (1) as the number of cells where gene i is expressed
    # - (2) as the number of cells where gene j is expressed
    # - (3) as the number of cells where both genes i and j are expressed
    # then obs[i, j] = (1) + (2) - 2 * (3)
    cdef unsigned detection_counts_i, cell, thread_index, \
        num_genes = detection_counts.shape[0]
    cdef unsigned long long i, j, num_cells = indptr.shape[0] - 1
    cdef indices_type indices_i

    num_threads = min(num_threads, min(num_cells, num_genes))
    if num_threads <= 1:
        # Initialize the above-diagonal entries of obs to (1) + (2)
        for i in range(num_genes):
            detection_counts_i = detection_counts[i]
            for j in range(i + 1, num_genes):
                obs[i, j] = detection_counts_i + detection_counts[j]

        # Now subtract off 2 * (3) for the above-diagonal entries: iterate over
        # all pairs of genes i and j within each cell, and subtract 2 from
        # `obs[i, j]` for each pair
        for cell in range(num_cells):
            for i in range(<unsigned long long> indptr[cell],
                           <unsigned long long> indptr[cell + 1]):
                indices_i = indices[i]
                for j in range(i + 1,
                               <unsigned long long> indptr[cell + 1]):
                    obs[indices_i, indices[j]] -= 2
    else:
        with nogil:
            for i in prange(num_genes, num_threads=num_threads,
                            schedule='static', chunksize=1):
                detection_counts_i = detection_counts[i]
                for j in range(i + 1, num_genes):
                    obs[i, j] = detection_counts_i + detection_counts[j]

            # Each thread only processes specific genes `i`, for all genes `j`
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                for cell in range(num_cells):
                    for i in range(<unsigned long long> indptr[cell],
                                   <unsigned long long> indptr[cell + 1]):
                        indices_i = indices[i]
                        if indices_i % num_threads == thread_index:
                            for j in range(i + 1,
                                           <unsigned long long>
                                           indptr[cell + 1]):
                                obs[indices_i, indices[j]] -= 2


def compute_obs(const unsigned[::1] detection_counts,
                const indices_type[::1] indices,
                const int[::1] indptr32,
                const long long[::1] indptr64,
                unsigned[:, ::1] obs,
                unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _compute_obs(detection_counts, indices, indptr64, obs, num_threads)
    else:
        _compute_obs(detection_counts, indices, indptr32, obs, num_threads)


def compute_S(const unsigned[:, ::1] obs,
              const unsigned[::1] detection_counts,
              const unsigned long long num_cells,
              float[:, ::1] S,
              unsigned num_threads):

    cdef unsigned num_genes = detection_counts.shape[0]
    cdef unsigned i, j
    cdef unsigned long long c_i, c_j
    cdef double inverse_num_cells_squared = 1.0 / (num_cells * num_cells)

    # The probability that exactly one of genes i and j is detected,
    # p_i * (1 - p_j) + (1 - p_i) * p_j, where p_i and p_j are the genes'
    # detection rates, is computed from the integer detection counts c_i and
    # c_j as (c_i * (n - c_j) + (n - c_i) * c_j) / n^2
    num_threads = min(num_threads, num_genes)
    if num_threads <= 1:
        for i in range(num_genes):
            c_i = detection_counts[i]
            for j in range(i + 1, num_genes):
                c_j = detection_counts[j]
                S[i, j] = <float> 0 if obs[i, j] == 0 else <float> binom_logsf(
                    k=obs[i, j] - 1, n=num_cells,
                    p=(c_i * (num_cells - c_j) + (num_cells - c_i) * c_j) *
                    inverse_num_cells_squared)
    else:
        for i in prange(num_genes, nogil=True, num_threads=num_threads,
                        schedule='static', chunksize=1):
            c_i = detection_counts[i]
            for j in range(i + 1, num_genes):
                c_j = detection_counts[j]
                S[i, j] = <float> 0 if obs[i, j] == 0 else <float> binom_logsf(
                    k=obs[i, j] - 1, n=num_cells,
                    p=(c_i * (num_cells - c_j) + (num_cells - c_i) * c_j) *
                    inverse_num_cells_squared)


cdef void _compute_cxds(const indices_type[::1] indices,
                        const indptr_type[::1] indptr,
                        const float[:, ::1] S,
                        float[::1] cxds_scores,
                        unsigned num_threads) noexcept:

    cdef unsigned cell, thread_index
    cdef unsigned long long i, j, gene_i, gene_j, \
        num_cells = indptr.shape[0] - 1
    cdef float cxds_score
    cdef unsigned start_row, end_row

    # Iterate over all pairs of genes i and j within each cell, and
    # subtract `S[i, j]` from the cell's cxds score for each pair
    num_threads = min(num_threads, num_cells)
    if num_threads <= 1:
        for cell in range(num_cells):
            cxds_score = 0
            for gene_i in range(<unsigned long long> indptr[cell],
                                <unsigned long long> indptr[cell + 1]):
                i = indices[gene_i]
                for gene_j in range(gene_i + 1,
                                    <unsigned long long> indptr[cell + 1]):
                    j = indices[gene_j]
                    cxds_score = cxds_score - S[i, j]
            cxds_scores[cell] = cxds_score
    else:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(indptr, thread_index, num_threads)
            for cell in range(start_row, end_row):
                cxds_score = 0
                for gene_i in range(<unsigned long long> indptr[cell],
                                    <unsigned long long> indptr[cell + 1]):
                    i = indices[gene_i]
                    for gene_j in range(gene_i + 1,
                                        <unsigned long long> indptr[cell + 1]):
                        j = indices[gene_j]
                        cxds_score = cxds_score - S[i, j]
                cxds_scores[cell] = cxds_score


def compute_cxds(const indices_type[::1] indices,
                 const int[::1] indptr32,
                 const long long[::1] indptr64,
                 const float[:, ::1] S,
                 float[::1] cxds_scores,
                 unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _compute_cxds(indices, indptr64, S, cxds_scores, num_threads)
    else:
        _compute_cxds(indices, indptr32, S, cxds_scores, num_threads)


def get_simulated_doublets_max_nnz(const indptr_type[::1] indptr,
                                   const unsigned long long num_cells,
                                   const long long seed):
    cdef unsigned long long max_nnz = 0, state = srand(seed)
    cdef unsigned sim_index, cell_i, cell_j

    for sim_index in range(num_cells):
        cell_i = randint(num_cells, &state)
        cell_j = randint(num_cells, &state)
        # The absolute maximum nnz occurs if the two cells share zero genes
        max_nnz += (indptr[cell_i + 1] - indptr[cell_i]) + \
                   (indptr[cell_j + 1] - indptr[cell_j])

    return max_nnz


cdef void _simulate_doublets(const unsigned_numeric[::1] data,
                             const indices_type[::1] indices,
                             const indptr_type[::1] indptr,
                             indices_type[::1] sim_indices,
                             indptr_type2[::1] sim_indptr,
                             const unsigned long long num_cells,
                             const long long seed) noexcept:

    cdef unsigned long long i, j, i_end, j_end, nnz = 0, state = srand(seed), \
        coinflip_state = srand(<unsigned long long> seed + 1)
    cdef unsigned sim_index, cell_i, cell_j

    sim_indptr[0] = 0
    for sim_index in range(1, num_cells + 1):
        cell_i = randint(num_cells, &state)
        cell_j = randint(num_cells, &state)
        i = indptr[cell_i]
        i_end = indptr[cell_i + 1]
        j = indptr[cell_j]
        j_end = indptr[cell_j + 1]
        while i < i_end and j < j_end:
            if indices[i] == indices[j]:
                sim_indices[nnz] = indices[i]
                nnz = nnz + 1
                i = i + 1
                j = j + 1
            elif indices[i] < indices[j]:
                # `rand(&coinflip_state) & 1` gives a random Boolean; only
                # coin-flip if `data[i] == 1`
                if data[i] > <unsigned_numeric> 1 or rand(&coinflip_state) & 1:
                    sim_indices[nnz] = indices[i]
                    nnz = nnz + 1
                i = i + 1
            else:
                if data[j] > <unsigned_numeric> 1 or rand(&coinflip_state) & 1:
                    sim_indices[nnz] = indices[j]
                    nnz = nnz + 1
                j = j + 1
        # Process the tails
        while i < i_end:
            if data[i] > <unsigned_numeric> 1 or rand(&coinflip_state) & 1:
                sim_indices[nnz] = indices[i]
                nnz = nnz + 1
            i = i + 1
        while j < j_end:
            if data[j] > <unsigned_numeric> 1 or rand(&coinflip_state) & 1:
                sim_indices[nnz] = indices[j]
                nnz = nnz + 1
            j = j + 1
        sim_indptr[sim_index] = nnz


def simulate_doublets(const unsigned_numeric[::1] data,
                      const indices_type[::1] indices,
                      const int[::1] indptr32,
                      const long long[::1] indptr64,
                      indices_type[::1] sim_indices,
                      int[::1] sim_indptr32,
                      long long[::1] sim_indptr64,
                      const unsigned long long num_cells,
                      const long long seed):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _simulate_doublets(data, indices, indptr64, sim_indices, sim_indptr64,
                           num_cells, seed)
    elif sim_indptr64 is not None:
        _simulate_doublets(data, indices, indptr32, sim_indices, sim_indptr64,
                           num_cells, seed)
    else:
        _simulate_doublets(data, indices, indptr32, sim_indices, sim_indptr32,
                           num_cells, seed)


def call_doublets(const float[::1] cxds_scores,
                  const float median_cxds_score_sim,
                  const unsigned[::1] batch_indices,
                  unsigned[::1] doublet_indices,
                  char[::1] singlets,
                  float[::1] doublet_scores,
                  const float doublet_fraction,
                  unsigned num_threads):
    cdef unsigned i, num_doublets, \
        parallel_threshold = max(10_000, num_threads)
    cdef unsigned long long num_cells = cxds_scores.shape[0]

    if doublet_fraction == <float> -1:  # `doublet_fraction is None`
        # Call doublets based on whether their cxds score is above the median
        # cxds score for simulated doublets; `doublet_indices` is unused

        num_threads = min(num_threads, num_cells)
        if batch_indices.shape[0] == 0:  # `batch_column is None`
            if num_threads <= 1 or num_cells < parallel_threshold:
                for i in range(num_cells):
                    singlets[i] = cxds_scores[i] <= median_cxds_score_sim
            else:
                for i in prange(num_cells, nogil=True,
                                num_threads=num_threads):
                    singlets[i] = cxds_scores[i] <= median_cxds_score_sim
        else:  # `batch_column is not None`
            # Same as when `batch_column is None`, but use `batch_indices[i]`
            # instead of `i` on the left, and also assign `doublet_scores`

            if doublet_scores.shape[0] == 0:  # `not return_scores`
                if num_threads <= 1 or num_cells < parallel_threshold:
                    for i in range(num_cells):
                        singlets[batch_indices[i]] = \
                            cxds_scores[i] <= median_cxds_score_sim
                else:
                    for i in prange(num_cells, nogil=True,
                                    num_threads=num_threads):
                        singlets[batch_indices[i]] = \
                            cxds_scores[i] <= median_cxds_score_sim
            else:  # `return scores`
                if num_threads <= 1 or num_cells < parallel_threshold:
                    for i in range(num_cells):
                        singlets[batch_indices[i]] = \
                            cxds_scores[i] <= median_cxds_score_sim
                        doublet_scores[batch_indices[i]] = cxds_scores[i]
                else:
                    for i in prange(num_cells, nogil=True,
                                    num_threads=num_threads):
                        singlets[batch_indices[i]] = \
                            cxds_scores[i] <= median_cxds_score_sim
                        doublet_scores[batch_indices[i]] = cxds_scores[i]
    else:  # `doublet_fraction is not None`
        # Call a fixed fraction of cells as doublets; `median_cxds_score_sim`
        # is unused

        num_doublets = <unsigned>(num_cells * doublet_fraction)
        for i in range(num_cells):
            doublet_indices[i] = i
        nth_element(&doublet_indices[0], &doublet_indices[0] + num_doublets,
                    &doublet_indices[0] + num_cells,
                    CompareGreater(&cxds_scores[0]))

        if batch_indices.shape[0] == 0:  # `batch_column is None`
            num_threads = min(num_threads, num_doublets)
            if num_threads <= 1 or num_doublets < parallel_threshold:
                for i in range(num_doublets):
                    singlets[doublet_indices[i]] = False
            else:
                for i in prange(num_doublets, nogil=True,
                                num_threads=num_threads):
                    singlets[doublet_indices[i]] = False
            if num_threads <= 1 or \
                    num_cells - num_doublets < parallel_threshold:
                for i in range(num_doublets, num_cells):
                    singlets[doublet_indices[i]] = True
            else:
                for i in prange(num_doublets, num_cells, nogil=True,
                                num_threads=num_threads):
                    singlets[doublet_indices[i]] = True
        else:  # `batch_column is not None`
            # Same as when `batch_column is None`, but use
            # `batch_indices[doublet_indices[i]]` instead of
            # `doublet_indices[i]` and `batch_indices[i]` instead of `i` on the
            # left

            if num_threads <= 1 or num_doublets < parallel_threshold:
                for i in range(num_doublets):
                    singlets[batch_indices[doublet_indices[i]]] = False
            else:
                for i in prange(num_doublets, nogil=True,
                                num_threads=min(num_threads, num_doublets)):
                    singlets[batch_indices[doublet_indices[i]]] = False
            if num_threads <= 1 or \
                    num_cells - num_doublets < parallel_threshold:
                for i in range(num_doublets, num_cells):
                    singlets[batch_indices[doublet_indices[i]]] = True
            else:
                for i in prange(num_doublets, num_cells, nogil=True,
                                num_threads=min(num_threads, num_doublets)):
                    singlets[batch_indices[doublet_indices[i]]] = True
            if doublet_scores.shape[0] > 0:  # `return_scores`
                if num_threads <= 1 or num_cells < parallel_threshold:
                    for i in range(num_cells):
                        doublet_scores[batch_indices[i]] = cxds_scores[i]
                else:
                    for i in prange(num_cells, nogil=True,
                                    num_threads=min(num_threads, num_cells)):
                        doublet_scores[batch_indices[i]] = cxds_scores[i]
