# Code for calculating norm factors using the approach of edgeR's
# `calcNormFactors()`

from cython.parallel cimport parallel, threadid
from libc.math cimport M_LN2, nextafterf
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport abs, exp, exp2, fill, log, nth_element
from .numa cimport uninitialized_vector
from .types cimport unsigned_numeric


cdef inline unsigned get_bucket(const float value) noexcept nogil:
    # Assign non-negative floats to 4096 buckets, in increasing order, based on
    # their 8 exponent bits and top 4 mantissa bits. Mask out the sign bit so
    # that negative values (which are not supported) can't go out of bounds.
    cdef unsigned bits
    memcpy(&bits, &value, sizeof(float))
    return (bits >> 19) & 4095


cdef inline void get_histogram(uninitialized_vector[float]& values,
                               uninitialized_vector[unsigned]& histogram,
                               const unsigned n) noexcept nogil:
    # Count the number of `values` in each bucket
    cdef unsigned i
    fill(histogram.begin(), histogram.end(), 0)
    for i in range(n):
        histogram[get_bucket(values[i])] += 1


cdef inline float select(uninitialized_vector[float]& values,
                         uninitialized_vector[unsigned]& histogram,
                         uninitialized_vector[float]& scratch,
                         const unsigned n,
                         unsigned index) noexcept nogil:
    # Get the value that would be at `index` if `values` were sorted. This is
    # equivalent to `nth_element()`, but much faster since it avoids
    # unpredictable branches: use the histogram to find which bucket the value
    # is in, then run `nth_element()` on just that bucket.
    cdef unsigned i, bucket = 0, bucket_size = 0
    while index >= histogram[bucket]:
        index -= histogram[bucket]
        bucket += 1
    for i in range(n):
        scratch[bucket_size] = values[i]
        bucket_size += get_bucket(values[i]) == bucket
    nth_element(scratch.begin(), scratch.begin() + index,
                scratch.begin() + bucket_size)
    return scratch[index]


cdef inline void get_trim_bounds(uninitialized_vector[float]& values,
                                 uninitialized_vector[unsigned]& histogram,
                                 uninitialized_vector[float]& scratch,
                                 const unsigned n,
                                 const unsigned num_trimmed,
                                 float& lower,
                                 float& upper) noexcept nogil:
    # Get the range of `values` (inclusive on both ends) with ranks between
    # `num_trimmed + 1` and `n - num_trimmed`, where tied values all get their
    # average rank. Only the values at these two ranks can be tied with values
    # on the other side of the cutoff, so instead of ranking every value, just
    # select these two and calculate their average ranks: the number of smaller
    # values, plus half of one more than the number of equal values. Requires
    # `2 * num_trimmed < n`.
    cdef unsigned i, num_less, num_equal

    get_histogram(values, histogram, n)
    lower = select(values, histogram, scratch, n, num_trimmed)
    upper = select(values, histogram, scratch, n, n - num_trimmed - 1)

    num_less = 0
    num_equal = 0
    for i in range(n):
        num_less += values[i] < lower
        num_equal += values[i] == lower
    if 2 * num_less + num_equal + 1 < 2 * (num_trimmed + 1):
        lower = nextafterf(lower, <float> 3e38)

    num_less = 0
    num_equal = 0
    for i in range(n):
        num_less += values[i] < upper
        num_equal += values[i] == upper
    if 2 * num_less + num_equal + 1 > 2 * (n - num_trimmed):
        upper = nextafterf(upper, 0)


def calc_norm_factors(const unsigned_numeric[:, ::1] X,
                      const float logratio_trim,
                      const float sum_trim,
                      const float A_cutoff,
                      const unsigned ref_sample,
                      float[::1] norm_factors,
                      const float[::1] library_size,
                      unsigned num_threads):
    cdef unsigned i, j, n, loL, loS, thread_index, start_sample, end_sample, \
        num_samples = X.shape[0], num_genes = X.shape[1]
    cdef float count, inverse_relative_library_size, min_product, ref_count, \
        ratio, product, min_ratio, max_ratio, lower_product, upper_product, \
        total_inverse_library_size, norm_factor, total_weight, weight, scale, \
        ref_library_size = library_size[ref_sample], \
        min_deviation = <float> (1e-6 * M_LN2)
    cdef bint large_enough_logR
    cdef uninitialized_vector[float] ref_counts_buffer
    cdef vector[uninitialized_vector[float]] thread_ratios, thread_products, \
        thread_sums, thread_scratch
    cdef vector[uninitialized_vector[unsigned]] thread_histogram
    cdef float[::1] ref_counts

    ref_counts_buffer.resize(num_genes)
    ref_counts = <float[:num_genes]> ref_counts_buffer.data()
    for j in range(num_genes):
        ref_counts[j] = <float> X[ref_sample, j]

    # Calculate the normalization factor for each sample, in parallel across
    # samples. Run the same code (with one thread) when single-threaded, so
    # that the results can't depend on the number of threads.
    num_threads = min(num_threads, num_samples)
    thread_ratios.resize(num_threads)
    thread_products.resize(num_threads)
    thread_sums.resize(num_threads)
    thread_scratch.resize(num_threads)
    thread_histogram.resize(num_threads)
    # Allocate outside the parallel region, since allocating inside would make
    # each thread acquire the GIL
    for thread_index in range(num_threads):
        thread_ratios[thread_index].resize(num_genes)
        thread_products[thread_index].resize(num_genes)
        thread_sums[thread_index].resize(num_genes)
        thread_scratch[thread_index].resize(num_genes)
        thread_histogram[thread_index].resize(4096)

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()

        start_sample = (thread_index * num_samples) / num_threads
        end_sample = ((thread_index + 1) * num_samples) / num_threads \
            if thread_index != num_threads - 1 else num_samples
        for i in range(start_sample, end_sample):
            # Calculate the sample's library size relative to the reference
            # sample's
            inverse_relative_library_size = ref_library_size / library_size[i]

            # `logR`, the log ratio of expression accounting for library size,
            # is `log2(inverse_relative_library_size * count / ref_count)`.
            # `absE`, the average log2 expression of this gene between this
            # sample and the reference sample, is `0.5 * log2(count * ref_count
            # / (library_size[i] * ref_library_size))`. Since these increase
            # with `count / ref_count` and `count * ref_count`, we can trim on
            # the ratio and product directly, without taking logs. This also
            # guarantees that genes with equal ratios or products are tied.
            # Similarly, `absE > A_cutoff` is equivalent to:
            min_product = exp2(<float> 2 * A_cutoff) * library_size[i] * \
                ref_library_size

            # Store the ratio, product and sum of the count and reference count
            # for genes passing the `A_cutoff` filter, which also excludes
            # genes where either count is 0. Avoid branching by always storing
            # but only advancing `n` if the gene passes.
            large_enough_logR = False
            n = 0
            for j in range(num_genes):
                count = <float> X[i, j]
                ref_count = ref_counts[j]
                product = count * ref_count
                thread_ratios[thread_index][n] = count / ref_count
                thread_products[thread_index][n] = product
                thread_sums[thread_index][n] = count + ref_count
                n = n + (product > min_product)

            # Check whether any gene's `logR` is above 1e-6 in magnitude for
            # this sample. To avoid taking logs, use the fact that `log2(x)` is
            # approximately `(x - 1) / ln(2)` when `x` is close to 1, so
            # `abs(log2(x)) >= 1e-6` when `abs(x - 1) >= 1e-6 * ln(2)`.
            for j in range(n):
                large_enough_logR = large_enough_logR | (
                    abs(inverse_relative_library_size *
                        thread_ratios[thread_index][j] - <float> 1) >=
                    min_deviation)

            # If every gene's `logR` is below 1e-6 in magnitude for this sample
            # (i.e. expression is extremely low across the board), or every
            # gene would be trimmed, set the sample's norm factor to 1
            loL = <unsigned>(n * logratio_trim)
            loS = <unsigned>(n * sum_trim)
            if not large_enough_logR or 2 * loL >= n or 2 * loS >= n:
                norm_factors[i] = 1
                continue

            # Find the ranges of ratios and products to keep. Assign the bounds
            # first so that Cython makes them thread-local.
            min_ratio = max_ratio = lower_product = upper_product = 0
            get_trim_bounds(thread_ratios[thread_index],
                            thread_histogram[thread_index],
                            thread_scratch[thread_index], n, loL, min_ratio,
                            max_ratio)
            get_trim_bounds(thread_products[thread_index],
                            thread_histogram[thread_index],
                            thread_scratch[thread_index], n, loS,
                            lower_product, upper_product)

            # Calculate the norm factors themselves. Find genes with
            # intermediate ranks of both `logR` and `absE` (this is the
            # "trimmed" part, the "T" in "TMM"). The norm factors are 2 to the
            # power of the weighted average of the logRs for these
            # intermediate-ranked genes, where the weights are the inverse
            # asymptotic variances, `1 / (1 / count + 1 / ref_count -
            # total_inverse_library_size)`. Multiply the numerator and
            # denominator by `count * ref_count` to only divide once. Use
            # `log()` and `exp()` (base e) instead of `log2()` and `exp2()`:
            # the base cancels out, and older versions of glibc (before 2.35)
            # have a vectorized `log()` but not `log2()`.
            total_inverse_library_size = \
                <float> 1 / library_size[i] + <float> 1 / ref_library_size
            norm_factor = 0
            total_weight = 0
            for j in range(n):
                ratio = thread_ratios[thread_index][j]
                product = thread_products[thread_index][j]
                weight = product / (thread_sums[thread_index][j] -
                                    total_inverse_library_size * product)
                weight = weight if (ratio >= min_ratio) & \
                    (ratio <= max_ratio) & (product >= lower_product) & \
                    (product <= upper_product) else 0
                norm_factor = norm_factor + weight * log(
                    inverse_relative_library_size * ratio)
                total_weight = total_weight + weight
            # Results will be missing if no genes are intermediate-ranked for
            # both `logR` and `absE`; in this case, set to 1
            norm_factors[i] = \
                exp(norm_factor / total_weight) if total_weight else 1

    # Normalize factors across samples so that they multiply to 1
    scale = 0
    for i in range(num_samples):
        scale += log(norm_factors[i])
    scale = exp(-scale / num_samples)
    for i in range(num_samples):
        norm_factors[i] *= scale

    # Multiply norm factors by library sizes
    for i in range(num_samples):
        norm_factors[i] *= library_size[i]


def get_library_sizes(const unsigned_numeric[:, ::1] X,
                      double[::1] library_size,
                      double[::1] upper_quartile,
                      unsigned num_threads):
    # Get each sample's raw library size (total count) and the 75th percentile
    # of its counts, linearly interpolated like `np.quantile()`
    cdef unsigned i, j, thread_index, start_sample, end_sample, \
        num_samples = X.shape[0], num_genes = X.shape[1], \
        quartile_index = 3 * (num_genes - 1) / 4
    cdef double total, quartile, fraction = 0.25 * (3 * (num_genes - 1) % 4)
    cdef vector[uninitialized_vector[float]] thread_counts, thread_scratch
    cdef vector[uninitialized_vector[unsigned]] thread_histogram

    num_threads = min(num_threads, num_samples)
    thread_counts.resize(num_threads)
    thread_scratch.resize(num_threads)
    thread_histogram.resize(num_threads)
    for thread_index in range(num_threads):
        thread_counts[thread_index].resize(num_genes)
        thread_scratch[thread_index].resize(num_genes)
        thread_histogram[thread_index].resize(4096)

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()

        start_sample = (thread_index * num_samples) / num_threads
        end_sample = ((thread_index + 1) * num_samples) / num_threads \
            if thread_index != num_threads - 1 else num_samples
        for i in range(start_sample, end_sample):
            total = 0
            for j in range(num_genes):
                total = total + <double> X[i, j]
                thread_counts[thread_index][j] = <float> X[i, j]
            library_size[i] = total

            get_histogram(thread_counts[thread_index],
                          thread_histogram[thread_index], num_genes)
            quartile = select(
                thread_counts[thread_index], thread_histogram[thread_index],
                thread_scratch[thread_index], num_genes, quartile_index)
            if fraction:
                quartile = quartile + fraction * (<double> select(
                    thread_counts[thread_index],
                    thread_histogram[thread_index],
                    thread_scratch[thread_index], num_genes,
                    quartile_index + 1) - quartile)
            upper_quartile[i] = quartile
