# Functions for limma-voom differential expression and covariate regression

from cython.parallel cimport parallel, prange, threadid
from libc.math cimport M_PI
from libc.string cimport memcpy
from libcpp.pair cimport pair
from .cyutils cimport abs, atomic_or, betacf, cos, dgemm, exp, lgamma, \
    log, log1p, log2, nth_element, sort, sqrt
from .numa cimport numa_vector, uninitialized_vector
from .types cimport floating, unsigned_, unsigned_char_, \
    unsigned_long_long_, unsigned_numeric


# MKL's double-precision results depend on its inputs' alignment in memory: for
# instance, its dgemm can round differently depending on the inputs' addresses
# modulo 64. So that results don't depend on where the allocator happened to
# put each buffer, or on which thread is using which part of it, start every
# buffer passed to BLAS at a multiple of 64 bytes (via `align()`) and space out
# its columns by a multiple of 8 doubles (via `pad()`). The compiler can also
# vectorize sums differently depending on alignment, so do the same for the
# buffers we sum over ourselves.

cdef inline double* align(double* pointer) noexcept nogil:
    # Round `pointer` up to a multiple of 64 bytes; the buffer it points to
    # must have 8 extra elements
    return <double*> ((<unsigned long long> pointer + 63) / 64 * 64)


cdef inline unsigned pad(const unsigned n) noexcept nogil:
    # Round `n` up to a multiple of 8
    return (n + 7) / 8 * 8


cdef unsigned householder_qr(const double[:, ::1] matrix,
                             const unsigned offset,
                             const unsigned num_rows,
                             double[:, ::1] Q,
                             const unsigned num_Q_columns,
                             double[:, ::1] R,
                             double[:, ::1] reflectors,
                             double[::1] norms,
                             double[::1] tau) noexcept nogil:
    # QR decomposition with the same limited column pivoting as `dqrdc2`, the
    # modified LINPACK function underlying R's `qr()`, `lm.fit()` and thus
    # limma: columns that are nearly linear combinations of earlier columns are
    # moved to the end, and all others stay in order. LAPACK has no equivalent
    # (`dgeqp3` reorders all the columns). Returns the rank.
    #
    # `ns()` and `C()` in formula.py also rely on `Q` being exactly the same as
    # in R, including the columns past the rank, so this must use Householder
    # reflectors rather than e.g. Gram-Schmidt.
    #
    # All matrices are column-major, i.e. `matrix[j]` is column `j`. Only uses
    # rows `offset` to `offset + num_rows - 1` of `matrix` and `Q`. Sets `Q` to
    # the first `num_Q_columns` columns of the full `num_rows` × `num_rows`
    # orthogonal matrix.
    cdef unsigned i, j, k = 0, num_columns = matrix.shape[0], \
        end = num_columns
    cdef double norm, diagonal, total, temp, tolerance = 1e-7

    for j in range(num_columns):
        total = 0
        for i in range(num_rows):
            reflectors[j, i] = matrix[j, offset + i]
            total += reflectors[j, i] * reflectors[j, i]
        norms[j] = sqrt(total)

    while k < min(end, num_rows):
        total = 0
        for i in range(k, num_rows):
            total += reflectors[k, i] * reflectors[k, i]
        norm = sqrt(total)
        if norm == 0 or norm < tolerance * norms[k]:
            # Move this column to the end
            end -= 1
            for j in range(k, end):
                for i in range(num_rows):
                    temp = reflectors[j, i]
                    reflectors[j, i] = reflectors[j + 1, i]
                    reflectors[j + 1, i] = temp
                norms[j] = norms[j + 1]
            continue

        # Create a Householder reflector that zeroes out this column below the
        # diagonal. Store it below the diagonal and `R` on and above it.
        diagonal = -norm if reflectors[k, k] >= 0 else norm
        tau[k] = (diagonal - reflectors[k, k]) / diagonal
        temp = 1 / (reflectors[k, k] - diagonal)
        for i in range(k + 1, num_rows):
            reflectors[k, i] *= temp
        reflectors[k, k] = diagonal

        # Apply the reflector to the remaining columns
        for j in range(k + 1, end):
            total = reflectors[j, k]
            for i in range(k + 1, num_rows):
                total += reflectors[k, i] * reflectors[j, i]
            total *= tau[k]
            reflectors[j, k] -= total
            for i in range(k + 1, num_rows):
                reflectors[j, i] -= total * reflectors[k, i]
        k += 1

    for j in range(num_columns):
        for i in range(num_columns):
            R[j, i] = reflectors[j, i] if i <= j and j < k else 0

    # Apply the reflectors, in reverse order, to the identity matrix
    for j in range(num_Q_columns):
        for i in range(num_rows):
            Q[j, offset + i] = i == j
        for end in range(min(j + 1, k), 0, -1):
            total = Q[j, offset + end - 1]
            for i in range(end, num_rows):
                total += reflectors[end - 1, i] * Q[j, offset + i]
            total *= tau[end - 1]
            Q[j, offset + end - 1] -= total
            for i in range(end, num_rows):
                Q[j, offset + i] -= total * reflectors[end - 1, i]
    return k


def qr(const double[:, ::1] matrix,
       double[:, ::1] Q,
       double[:, ::1] R):
    # Python interface to `householder_qr()`; the matrices are column-major,
    # and the number of columns of `Q` to compute is taken from its shape
    cdef unsigned num_columns = matrix.shape[0], num_rows = matrix.shape[1], \
        stride = pad(num_rows)
    cdef uninitialized_vector[double] reflectors_buffer, norms_buffer, \
        tau_buffer
    cdef double[:, ::1] reflectors
    cdef double[::1] norms, tau

    reflectors_buffer.resize(<unsigned long long> num_columns * stride + 8)
    reflectors = \
        <double[:num_columns, :stride]> align(reflectors_buffer.data())
    norms_buffer.resize(num_columns)
    norms = <double[:num_columns]> norms_buffer.data()
    tau_buffer.resize(num_columns)
    tau = <double[:num_columns]> tau_buffer.data()
    return householder_qr(matrix, 0, num_rows, Q, Q.shape[0], R, reflectors,
                          norms, tau)


def regress_out(const floating[:, ::1] X,
                const double[:, ::1] Q,
                double[:, ::1] residuals,
                unsigned num_threads):
    # Calculate `X - Q @ Q.T @ X`; `Q` is column-major
    cdef unsigned i, j, tile, tile_start, tile_size, thread_index, \
        num_samples = X.shape[0], num_genes = X.shape[1], \
        num_columns = Q.shape[0], max_tile_size = 32, \
        num_tiles = (num_genes + max_tile_size - 1) / max_tile_size, \
        sample_stride = pad(num_samples), column_stride = pad(num_columns)
    cdef numa_vector[double] Q_buffer, expression_buffer, effects_buffer
    cdef double[:, ::1] aligned_Q
    cdef double[:, :, ::1] expression, effects

    Q_buffer.resize(<unsigned long long> num_columns * sample_stride + 8)
    aligned_Q = <double[:num_columns, :sample_stride]> align(Q_buffer.data())
    expression_buffer = numa_vector[double](num_threads)
    expression_buffer.resize(<unsigned long long> num_threads * max_tile_size *
                             sample_stride + 8)
    expression = <double[:num_threads, :max_tile_size, :sample_stride]> \
        align(expression_buffer.data())
    effects_buffer = numa_vector[double](num_threads)
    effects_buffer.resize(<unsigned long long> num_threads * max_tile_size *
                          column_stride + 8)
    effects = <double[:num_threads, :max_tile_size, :column_stride]> \
        align(effects_buffer.data())

    for j in range(num_columns):
        for i in range(num_samples):
            aligned_Q[j, i] = Q[j, i]

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        for tile in prange(num_tiles):
            tile_start = tile * max_tile_size
            tile_size = min(max_tile_size, num_genes - tile_start)
            for i in range(num_samples):
                for j in range(tile_size):
                    expression[thread_index, j, i] = X[i, tile_start + j]
            dgemm(b'T', b'N', num_columns, tile_size, num_samples, 1,
                  &aligned_Q[0, 0], sample_stride,
                  &expression[thread_index, 0, 0], sample_stride, 0,
                  &effects[thread_index, 0, 0], column_stride)
            dgemm(b'N', b'N', num_samples, tile_size, num_columns, -1,
                  &aligned_Q[0, 0], sample_stride,
                  &effects[thread_index, 0, 0], column_stride, 1,
                  &expression[thread_index, 0, 0], sample_stride)
            for i in range(num_samples):
                for j in range(tile_size):
                    residuals[i, tile_start + j] = \
                        expression[thread_index, j, i]


cdef double lowess_point(const double[::1] x,
                         const double[::1] y,
                         const unsigned n,
                         const unsigned i,
                         const unsigned left,
                         const unsigned right,
                         const bint use_robustness_weights,
                         const double[::1] robustness_weights) noexcept nogil:
    # Fit LOWESS at `x[i]`; a single-pass port of `lowest()` from R's lowess.c
    cdef unsigned j, start = left, end = right + 1
    cdef double inv_bandwidth, dx, dy, ratio, weight, mean_dx, mean_dy, \
        variance, covariance, total = 0, sum_dx = 0, sum_dx2 = 0, sum_dy = 0, \
        sum_dxdy = 0, xi = x[i], yi = y[i], \
        bandwidth = max(xi - x[left], x[right] - xi)

    # Find where the nonzero weights start and end; ties may extend to the
    # right of `right`
    while xi - x[start] > 0.999 * bandwidth:
        start += 1
    while end < n and x[end] - xi <= 0.999 * bandwidth:
        end += 1
    while x[end - 1] - xi > 0.999 * bandwidth:
        end -= 1

    if bandwidth <= 0:
        if use_robustness_weights:
            for j in range(start, end):
                weight = robustness_weights[j]
                total += weight
                sum_dy += weight * (y[j] - yi)
        else:
            for j in range(start, end):
                sum_dy += y[j] - yi
            total = end - start
        return yi if total <= 0 else yi + sum_dy / total

    inv_bandwidth = 1 / bandwidth
    if use_robustness_weights:
        for j in range(start, end):
            dx = x[j] - xi
            ratio = abs(dx) * inv_bandwidth
            ratio = 0 if ratio <= 0.001 else ratio
            ratio = 1 - ratio * ratio * ratio
            weight = ratio * ratio * ratio * robustness_weights[j]
            dy = y[j] - yi
            total += weight
            sum_dx += weight * dx
            sum_dx2 += weight * dx * dx
            sum_dy += weight * dy
            sum_dxdy += weight * dx * dy
    else:
        for j in range(start, end):
            dx = x[j] - xi
            ratio = abs(dx) * inv_bandwidth
            ratio = 0 if ratio <= 0.001 else ratio
            ratio = 1 - ratio * ratio * ratio
            weight = ratio * ratio * ratio
            dy = y[j] - yi
            total += weight
            sum_dx += weight * dx
            sum_dx2 += weight * dx * dx
            sum_dy += weight * dy
            sum_dxdy += weight * dx * dy

    if total <= 0:
        return yi
    mean_dx = sum_dx / total
    mean_dy = sum_dy / total
    variance = sum_dx2 / total - mean_dx * mean_dx
    if variance > 0 and sqrt(variance) > 0.001 * (x[n - 1] - x[0]):
        covariance = sum_dxdy / total - mean_dx * mean_dy
        return yi + mean_dy - (mean_dx / variance) * covariance
    return yi + mean_dy


cdef bint finish_lowess_iteration(const double[::1] x,
                                  const double[::1] y,
                                  const unsigned n,
                                  const unsigned[::1] anchor_index,
                                  const unsigned num_anchors,
                                  const bint compute_weights,
                                  double[::1] fitted,
                                  double[::1] residuals,
                                  double[::1] robustness_weights) \
        noexcept nogil:
    # Interpolate skipped points between LOWESS anchors, copy tied points, and
    # optionally update bisquare robustness weights for the next iteration.
    # Return True if LOWESS has converged early.
    cdef unsigned a, i, j, last = 0
    cdef double fraction, median, ratio, scale = 0

    for a in range(num_anchors):
        i = anchor_index[a]
        for j in range(last + 1, i):
            fraction = (x[j] - x[last]) / (x[i] - x[last])
            fitted[j] = fraction * fitted[i] + (1 - fraction) * fitted[last]
        last = i
        while last + 1 < n and x[last + 1] == x[i]:
            last += 1
            fitted[last] = fitted[i]
    if not compute_weights:
        return True
    for i in range(n):
        residuals[i] = abs(y[i] - fitted[i])
        robustness_weights[i] = residuals[i]
        scale += residuals[i]
    scale /= n
    median = calculate_median(robustness_weights, n)
    if 6 * median < 1e-7 * scale:
        return True
    for i in range(n):
        ratio = residuals[i] / (6 * median)
        if ratio <= 0.001:
            robustness_weights[i] = 1
        elif ratio <= 0.999:
            ratio = 1 - ratio * ratio
            robustness_weights[i] = ratio * ratio
        else:
            robustness_weights[i] = 0
    return False


cdef inline double calculate_median(double[::1] values,
                                    const unsigned n) noexcept nogil:
    # Calculate the median, partially sorting `values`
    cdef unsigned i, middle = n / 2
    cdef double lower

    nth_element(&values[0], &values[0] + middle, &values[0] + n)
    if n % 2 == 1:
        return values[middle]
    lower = values[0]
    for i in range(1, middle):
        lower = max(lower, values[i])
    return 0.5 * (lower + values[middle])


cdef inline double log_minus_digamma(double x) noexcept nogil:
    # `log(x) - digamma(x)`, using the asymptotic expansion for x >= 12 and
    # the recurrence relation below that
    cdef double inverse, inverse_squared, original_x = x, result = 0

    while x < 12:
        result += 1 / x
        x += 1
    inverse = 1 / x
    inverse_squared = inverse * inverse
    return result + log(original_x / x) + 0.5 * inverse + inverse_squared * (
        1.0 / 12 - inverse_squared * (
            1.0 / 120 - inverse_squared * (
                1.0 / 252 - inverse_squared * (
                    1.0 / 240 - inverse_squared * (
                        1.0 / 132 - inverse_squared * (
                            691.0 / 32760 - inverse_squared / 12))))))


cdef inline double trigamma(double x) noexcept nogil:
    cdef double inverse, inverse_squared, result = 0

    while x < 12:
        result += 1 / (x * x)
        x += 1
    inverse = 1 / x
    inverse_squared = inverse * inverse
    return result + inverse * (1 + 0.5 * inverse + inverse_squared * (
        1.0 / 6 - inverse_squared * (
            1.0 / 30 - inverse_squared * (
                1.0 / 42 - inverse_squared * (
                    1.0 / 30 - inverse_squared * (
                        5.0 / 66 - inverse_squared * (
                            691.0 / 2730 - inverse_squared * 7 / 6)))))))


cdef inline double tetragamma(double x) noexcept nogil:
    cdef double inverse, inverse_squared, result = 0

    while x < 12:
        result -= 2 / (x * x * x)
        x += 1
    inverse = 1 / x
    inverse_squared = inverse * inverse
    return result - inverse_squared * (1 + inverse + inverse_squared * (
        1.0 / 2 - inverse_squared * (
            1.0 / 6 - inverse_squared * (
                1.0 / 6 - inverse_squared * (
                    3.0 / 10 - inverse_squared * (
                        5.0 / 6 - inverse_squared * (
                            691.0 / 210 - inverse_squared * 35 / 2)))))))


cdef inline double trigamma_inverse(const double x) noexcept nogil:
    # A port of `limma::trigammaInverse()`
    cdef unsigned iteration
    cdef double value, difference, y

    if x > 1e7:
        return 1 / sqrt(x)
    if x < 1e-6:
        return 1 / x
    y = 0.5 + 1 / x
    for iteration in range(50):
        value = trigamma(y)
        difference = value * (1 - value / x) / tetragamma(y)
        y += difference
        if -difference < 1e-12 * y:
            break
    return y


cdef inline double log_beta(const double a, const double b) noexcept nogil:
    # The log of the beta function. When `a` or `b` is large, use Stirling's
    # series for `lgamma(large) - lgamma(large + small)`, which would otherwise
    # lose precision to cancellation.
    cdef double small = min(a, b), large = max(a, b), total = a + b

    if large < 100:
        return lgamma(a) + lgamma(b) - lgamma(total)
    return lgamma(small) + small - small * log(total) + \
        (large - 0.5) * log1p(-small / total) + \
        stirling_correction(large) - stirling_correction(total)


cdef inline double stirling_correction(const double x) noexcept nogil:
    cdef double inverse_squared = 1 / (x * x)
    return (1.0 / 12 - inverse_squared * (
        1.0 / 360 - inverse_squared / 1260)) / x


cdef double log_betainc(const double a,
                        const double b,
                        const double x,
                        const double y) noexcept nogil:
    # The log of the regularized incomplete beta function I_x(a, b), where
    # `y = 1 - x`. Taking both avoids losing precision when one is tiny.
    cdef double log_front

    if y <= 0:
        return 0
    log_front = a * (log1p(-y) if y < 0.5 else log(x)) + \
        b * (log1p(-x) if x < 0.5 else log(y)) - log_beta(a, b)
    if x < (a + 1) / (a + b + 2):
        return min(log_front + log(betacf(a, b, x) / a), <double> 0)
    return log1p(-min(exp(log_front) * betacf(b, a, y) / b, <double> 1))


cdef double chi2_tail(const double df, const double x) noexcept nogil:
    # The upper tail probability of the chi-squared distribution, i.e. the
    # regularized upper incomplete gamma function Q(df / 2, x / 2)
    cdef unsigned i
    cdef double a = 0.5 * df, z = 0.5 * x, term, total, b, c, d, \
        front = exp(a * log(z) - z - lgamma(a))

    if z < a + 1:
        # Series expansion of the lower tail
        term = 1 / a
        total = term
        for i in range(1, 100_000):
            term *= z / (a + i)
            total += term
            if term < total * 1e-16:
                break
        return max(1 - front * total, <double> 0)

    # Modified Lentz's method for the continued fraction of the upper tail
    b = z + 1 - a
    c = 1e300
    d = 1 / b
    total = d
    for i in range(1, 100_000):
        term = i * (a - i)
        b += 2
        d = term * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        d = 1 / d
        c = b + term / c
        if abs(c) < 1e-300:
            c = 1e-300
        total *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return front * total


cdef double log_F_density(const double f,
                          const double df1,
                          const double df2,
                          const bint infinite_df2) noexcept nogil:
    # The log density of the F distribution, or for infinite `df2`, of a
    # chi-squared random variable divided by its degrees of freedom, `df1`
    cdef double a = 0.5 * df1, b = 0.5 * df2

    if infinite_df2:
        return a * log(a) - lgamma(a) + (a - 1) * log(f) - a * f
    return a * log(df1 / df2) + (a - 1) * log(f) - \
        (a + b) * log1p(df1 * f / df2) - log_beta(a, b)


cdef double log_F_quantile(const double p,
                           const double df1,
                           const double df2,
                           const bint infinite_df2) noexcept nogil:
    # The log of the `p`th quantile of the F distribution, found with Newton's
    # method on the log scale, falling back to bisection
    cdef unsigned iteration
    cdef double f, difference, z_new, z = 0, low = -700, high = 700

    for iteration in range(200):
        f = exp(z)
        difference = (
            1 - chi2_tail(df1, df1 * f) if infinite_df2 else
            exp(log_betainc(0.5 * df1, 0.5 * df2, df1 * f / (df1 * f + df2),
                            df2 / (df1 * f + df2)))) - p
        if difference < 0:
            low = z
        else:
            high = z
        # The derivative of the CDF with respect to `z` is `f` times the
        # density
        z_new = z - difference * exp(
            -z - log_F_density(f, df1, df2, infinite_df2))
        if not low < z_new < high:
            z_new = 0.5 * (low + high)
        if abs(z_new - z) <= 1e-14 * max(abs(z), <double> 1):
            return z_new
        z = z_new
    return z


cdef (double, double) winsorized_moments(
        const double df1,
        const double df2,
        const bint infinite_df2,
        const double[::1] nodes,
        const double[::1] weights) noexcept nogil:
    # The mean and variance of the log of an F-distributed random variable,
    # after Winsorizing its bottom 5% and top 10%; a port of
    # `winsorizedMoments()` from `limma::fitFDistRobustly()`
    cdef unsigned i
    cdef double node, z, weight, mean, variance, \
        low = log_F_quantile(0.05, df1, df2, infinite_df2), \
        high = log_F_quantile(0.9, df1, df2, infinite_df2), \
        node_low = 1 / (1 + exp(-low)), \
        node_range = 1 / (1 + exp(-high)) - node_low

    # Integrate over `f / (1 + f)`, which is between 0 and 1
    mean = 0.05 * low + 0.1 * high
    for i in range(nodes.shape[0]):
        node = node_low + node_range * nodes[i]
        z = log(node / (1 - node))
        weight = node_range * weights[i] / ((1 - node) * (1 - node)) * \
            exp(log_F_density(node / (1 - node), df1, df2, infinite_df2))
        mean += weight * z
    variance = 0.05 * (low - mean) * (low - mean) + \
        0.1 * (high - mean) * (high - mean)
    for i in range(nodes.shape[0]):
        node = node_low + node_range * nodes[i]
        z = log(node / (1 - node))
        weight = node_range * weights[i] / ((1 - node) * (1 - node)) * \
            exp(log_F_density(node / (1 - node), df1, df2, infinite_df2))
        variance += weight * (z - mean) * (z - mean)
    return mean, variance


cdef void gauss_legendre(double[::1] nodes,
                         double[::1] weights) noexcept nogil:
    # Calculate the nodes and weights for Gauss-Legendre quadrature on [0, 1]
    cdef unsigned i, j, iteration, n = nodes.shape[0]
    cdef double x, current, previous, temp, derivative = 0

    for i in range(n):
        x = -cos(M_PI * (i + 0.75) / (n + 0.5))
        for iteration in range(20):
            # Evaluate the Legendre polynomial of degree `n` at `x`
            current = x
            previous = 1
            for j in range(2, n + 1):
                temp = ((2 * j - 1) * x * current - (j - 1) * previous) / j
                previous = current
                current = temp
            derivative = n * (x * current - previous) / (x * x - 1)
            x -= current / derivative
            if abs(current / derivative) < 1e-15:
                break
        nodes[i] = 0.5 * (1 + x)
        weights[i] = 1 / ((1 - x * x) * derivative * derivative)


cdef (double, double, bint) fit_F_distribution(
        const double[::1] variances,
        const double df,
        const double floor) noexcept nogil:
    # Estimate the prior variance and degrees of freedom of the genes' residual
    # variances, and whether the latter is infinite; a port of
    # `limma::fitFDist()`
    cdef unsigned gene, num_genes = variances.shape[0]
    cdef double value, half_df, excess, prior_variance, mean = 0, \
        variance = 0, arithmetic_mean = 0, \
        shift = log_minus_digamma(0.5 * df)

    for gene in range(num_genes):
        value = max(variances[gene], floor)
        arithmetic_mean += value
        mean += log(value) + shift
    arithmetic_mean /= num_genes
    mean /= num_genes
    for gene in range(num_genes):
        value = log(max(variances[gene], floor)) + shift - mean
        variance += value * value
    excess = variance / (num_genes - 1) - trigamma(0.5 * df)
    if excess <= 0:
        return arithmetic_mean, 0, True
    half_df = trigamma_inverse(excess)
    prior_variance = exp(mean - log_minus_digamma(half_df))
    return prior_variance, 2 * half_df, False


cdef (double, bint) fit_F_distribution_robustly(
        const double[::1] variances,
        const double df,
        const double median,
        const double[::1] nodes,
        const double[::1] weights,
        pair[double, unsigned]* order,
        double[::1] log_tails,
        double[::1] prior_dfs,
        const unsigned num_threads) noexcept nogil:
    # Estimate the prior variance of the genes' residual variances, and each
    # gene's prior degrees of freedom (stored in `prior_dfs`), which are lower
    # for outliers. Infinite degrees of freedom are stored as -1. Also return
    # whether all genes have infinite degrees of freedom. A port of
    # `limma::fitFDistRobustly()`.
    cdef unsigned gene, i, j, k, num_genes = variances.shape[0], \
        minimum_index = 0
    cdef double low, high, position, value, theoretical_mean, \
        theoretical_variance, prior_variance, prior_df, middle, outlier_df, \
        p_not_outlier, mean = 0, variance = 0, running_total = 0, \
        minimum = 0, log_half = -0.6931471805599453
    cdef bint infinite_df

    prior_variance, prior_df, infinite_df = \
        fit_F_distribution(variances, df, 1e-5 * median)
    if num_genes < 10:
        # Too few genes to Winsorize
        for gene in range(num_genes):
            prior_dfs[gene] = -1 if infinite_df else prior_df
        return prior_variance, infinite_df

    # Sort genes by descending log variance
    for gene in range(num_genes):
        order[gene].first = -log(max(variances[gene], 1e-12 * median))
        order[gene].second = gene
    sort(order, order + num_genes)

    # Winsorize the log variances' bottom 5% and top 10%, then calculate their
    # mean and variance
    position = 0.95 * (num_genes - 1)
    i = <unsigned> position
    low = -order[i].first - (position - i) * (
        order[i + 1].first - order[i].first)
    position = 0.1 * (num_genes - 1)
    i = <unsigned> position
    high = -order[i].first - (position - i) * (
        order[i + 1].first - order[i].first)
    for i in range(num_genes):
        mean += min(max(-order[i].first, low), high)
    mean /= num_genes
    for i in range(num_genes):
        value = min(max(-order[i].first, low), high) - mean
        variance += value * value
    variance /= num_genes - 1

    # If the variance is no larger than expected by chance, the prior degrees
    # of freedom is infinite except for outliers, i.e. genes with a larger
    # variance than expected given their rank
    theoretical_mean, theoretical_variance = \
        winsorized_moments(df, 0, True, nodes, weights)
    if variance <= theoretical_variance:
        prior_variance = exp(mean - theoretical_mean)
        prior_df = 0
        i = 0
        while i < num_genes:
            j = i + 1
            while j < num_genes and order[j].first == order[i].first:
                j += 1
            p_not_outlier = \
                chi2_tail(df, df * exp(-order[i].first) / prior_variance) / \
                (0.5 * (i + j) / num_genes)
            if p_not_outlier >= 1:
                break
            prior_df = max(prior_df, p_not_outlier * num_genes * df)
            for k in range(i, j):
                prior_dfs[order[k].second] = prior_df
            i = j
        for k in range(i, num_genes):
            prior_dfs[order[k].second] = -1
        return prior_variance, i == 0
    if infinite_df:
        for gene in range(num_genes):
            prior_dfs[gene] = -1
        return prior_variance, True

    # Find the prior degrees of freedom that gives the observed variance, using
    # the non-robust estimate as a lower bound. Do a binary search over
    # `prior_df / (1 + prior_df)`, which is between 0 and 1.
    theoretical_mean, theoretical_variance = \
        winsorized_moments(df, prior_df, False, nodes, weights)
    if variance < theoretical_variance:
        low = prior_df / (1 + prior_df)
        high = 1
        while high - low > 1e-12 * (1 - low) and 1 - low > 1e-8:
            middle = 0.5 * (low + high)
            prior_df = middle / (1 - middle)
            theoretical_mean, theoretical_variance = \
                winsorized_moments(df, prior_df, False, nodes, weights)
            if variance < theoretical_variance:
                low = middle
            else:
                high = middle
    prior_variance = exp(mean - theoretical_mean)

    # Get each gene's log tail probability, in order
    for i in prange(num_genes, num_threads=num_threads):
        log_tails[i] = log_F_tail(exp(-order[i].first) / prior_variance, df,
                                  prior_df)

    # Choose the outliers' prior degrees of freedom so that the largest
    # variance is the median of its distribution
    outlier_df = log_half / log_tails[0] * prior_df
    outlier_df *= log_half / log_F_tail(
        exp(-order[0].first) / prior_variance, df, outlier_df)

    # Interpolate between the outliers' and non-outliers' prior degrees of
    # freedom based on each gene's probability of being an outlier. Overwrite
    # the tail probabilities with the result.
    i = 0
    while i < num_genes:
        j = i + 1
        while j < num_genes and order[j].first == order[i].first:
            j += 1
        p_not_outlier = exp(min(
            log_tails[i] - log(0.5 * (i + j) / num_genes), <double> 0))
        for k in range(i, j):
            log_tails[k] = p_not_outlier * prior_df + \
                (1 - p_not_outlier) * outlier_df
        i = j

    # Make the prior degrees of freedom increase as variance decreases
    for i in range(num_genes):
        running_total += log_tails[i]
        if i == 0 or running_total / (i + 1) < minimum:
            minimum = running_total / (i + 1)
            minimum_index = i
    value = minimum
    for i in range(num_genes):
        if i > minimum_index:
            value = max(value, log_tails[i])
        prior_dfs[order[i].second] = value
    return prior_variance, False


cdef inline double log_F_tail(const double f,
                              const double df1,
                              const double df2) noexcept nogil:
    # The log of the upper tail probability of the F distribution
    return log_betainc(0.5 * df2, 0.5 * df1, df2 / (df2 + df1 * f),
                       df1 * f / (df2 + df1 * f))


cdef void fit_groups(const unsigned_numeric[:, ::1] X,
                     const unsigned[::1] samples,
                     const double[::1] log_library_size,
                     const double[:, ::1] group_Q,
                     const unsigned[::1] group_offsets,
                     const unsigned[::1] group_ranks,
                     const unsigned tile_start,
                     const unsigned tile_size,
                     const unsigned thread_index,
                     double[:, :, ::1] expression,
                     double[:, :, ::1] effects,
                     double[:, :, ::1] fitted) noexcept nogil:
    # Calculate the log CPMs of a tile of genes, with samples sorted by group,
    # and fit an unweighted linear model to each group
    cdef unsigned i, j, group, start, group_size

    for i in range(samples.shape[0]):
        for j in range(tile_size):
            expression[thread_index, j, i] = \
                log2(<double> X[samples[i], tile_start + j] + 0.5) - \
                log_library_size[i]
    for group in range(group_ranks.shape[0]):
        start = group_offsets[group]
        group_size = group_offsets[group + 1] - start
        dgemm(b'T', b'N', group_ranks[group], tile_size, group_size, 1,
              &group_Q[0, start], group_Q.shape[1],
              &expression[thread_index, 0, start], expression.shape[2], 0,
              &effects[thread_index, 0, 0], effects.shape[2])
        dgemm(b'N', b'N', group_size, tile_size, group_ranks[group], 1,
              &group_Q[0, start], group_Q.shape[1],
              &effects[thread_index, 0, 0], effects.shape[2], 0,
              &fitted[thread_index, 0, start], fitted.shape[2])


cdef void get_trend_points(const unsigned_numeric[:, ::1] X,
                           const unsigned[::1] samples,
                           const double[::1] group_log_library_size,
                           const unsigned[::1] group_offsets,
                           const unsigned[::1] group_ranks,
                           const unsigned tile_start,
                           const unsigned tile_size,
                           const unsigned thread_index,
                           const double[:, :, ::1] expression,
                           const double[:, :, ::1] fitted,
                           double[:, ::1] trend_x,
                           double[:, ::1] trend_y,
                           unsigned char[:, ::1] nonzero) noexcept nogil:
    # Calculate each group's mean log count and square root residual standard
    # deviation for a tile of genes, and whether any of its counts are nonzero
    cdef unsigned i, j, group, gene, group_size
    cdef double mean, variance, residual

    for group in range(group_ranks.shape[0]):
        group_size = group_offsets[group + 1] - group_offsets[group]
        for gene in range(tile_start, tile_start + tile_size):
            nonzero[group, gene] = 0
        for i in range(group_offsets[group], group_offsets[group + 1]):
            for gene in range(tile_start, tile_start + tile_size):
                nonzero[group, gene] |= \
                    X[samples[i], gene] != <unsigned_numeric> 0
        for j in range(tile_size):
            mean = 0
            variance = 0
            for i in range(group_offsets[group], group_offsets[group + 1]):
                mean += expression[thread_index, j, i]
                residual = expression[thread_index, j, i] - \
                    fitted[thread_index, j, i]
                variance += residual * residual
            trend_x[group, tile_start + j] = \
                mean / group_size + group_log_library_size[group]
            trend_y[group, tile_start + j] = \
                sqrt(sqrt(variance / (group_size - group_ranks[group])))


cdef void prepare_trend(const double[:, ::1] trend_x,
                        const double[:, ::1] trend_y,
                        const unsigned char[:, ::1] nonzero,
                        const unsigned group,
                        pair[double, double]* points,
                        double[:, ::1] sorted_x,
                        double[:, ::1] sorted_y,
                        double[:, ::1] line_x,
                        double[:, ::1] line_y,
                        unsigned[::1] line_lengths,
                        unsigned[:, ::1] anchor_index,
                        unsigned[:, ::1] anchor_left,
                        unsigned[:, ::1] anchor_right,
                        unsigned[::1] num_anchors,
                        unsigned char[::1] trend_done,
                        bint& zero_trend) noexcept nogil:
    # Sort a group's nonzero trend points and precompute the anchor points and
    # sliding windows used by R's `clowess()` (`f=0.5`, `delta=0.01 * range`)
    cdef unsigned i, gene, last, left, right, window, count, num_nonzero = 0
    cdef double cutoff, delta

    for gene in range(nonzero.shape[1]):
        if nonzero[group, gene]:
            points[num_nonzero].first = trend_x[group, gene]
            points[num_nonzero].second = trend_y[group, gene]
            num_nonzero += 1
    line_lengths[group] = num_nonzero
    if num_nonzero == 0:
        num_anchors[group] = 0
        trend_done[group] = 1
        atomic_or(zero_trend, True)
        return
    sort(points, points + num_nonzero)
    for i in range(num_nonzero):
        sorted_x[group, i] = points[i].first
        sorted_y[group, i] = points[i].second
        line_x[group, i] = points[i].first
    if num_nonzero < 2:
        line_y[group, 0] = sorted_y[group, 0]
        num_anchors[group] = 0
        trend_done[group] = 1
        return
    trend_done[group] = 0
    window = min(max(<unsigned> (0.5 * num_nonzero + 1e-7), 2u), num_nonzero)
    delta = 0.01 * (sorted_x[group, num_nonzero - 1] - sorted_x[group, 0])
    i = 0
    left = 0
    right = window - 1
    count = 0
    while True:
        while right < num_nonzero - 1 and \
                sorted_x[group, i] - sorted_x[group, left] > \
                sorted_x[group, right + 1] - sorted_x[group, i]:
            left += 1
            right += 1
        anchor_index[group, count] = i
        anchor_left[group, count] = left
        anchor_right[group, count] = right
        count += 1
        last = i
        cutoff = sorted_x[group, last] + delta
        i = last + 1
        while i < num_nonzero and sorted_x[group, i] <= cutoff:
            if sorted_x[group, i] == sorted_x[group, last]:
                last = i
            i += 1
        if last == num_nonzero - 1:
            break
        i = max(last + 1, i - 1)
    num_anchors[group] = count


cdef void finish_trend(const double[:, ::1] line_x,
                       const double[:, ::1] line_y,
                       const unsigned[::1] line_lengths,
                       const unsigned group,
                       unsigned[:, ::1] line_buckets,
                       double[::1] bucket_scales,
                       bint& zero_trend) noexcept nogil:
    # Check for zero trend values and divide the trend's range into
    # `4 * (num_nonzero - 1)` equal-width buckets, so that most have at most
    # one point, finding the first point in or to the right of each
    cdef unsigned i, bucket, j = 0, num_nonzero = line_lengths[group]
    cdef double width

    if num_nonzero == 0:
        return
    for i in range(num_nonzero):
        if line_y[group, i] == 0:
            atomic_or(zero_trend, True)
    width = line_x[group, num_nonzero - 1] - line_x[group, 0]
    bucket_scales[group] = 4 * (num_nonzero - 1) / width if width > 0 else 0
    for i in range(num_nonzero):
        bucket = <unsigned> (
            (line_x[group, i] - line_x[group, 0]) * bucket_scales[group])
        while j <= bucket:
            line_buckets[group, j] = i
            j += 1


cdef void fit_genes(const unsigned[::1] samples,
                    const double[::1] log_library_size,
                    const double[:, ::1] Q,
                    const double[:, ::1] R_inverse,
                    const double[:, ::1] contrasts,
                    const unsigned[::1] used_columns,
                    const unsigned num_used_columns,
                    const double[:, ::1] correlation_factor,
                    const unsigned[::1] group_offsets,
                    const double[:, ::1] line_x,
                    const double[:, ::1] line_y,
                    const unsigned[::1] line_lengths,
                    const unsigned[:, ::1] line_buckets,
                    const double[::1] bucket_scales,
                    const unsigned tile_start,
                    const unsigned tile_size,
                    const unsigned thread_index,
                    double[:, :, ::1] expression,
                    double[:, :, ::1] effects,
                    const double[:, :, ::1] fitted,
                    double[:, ::1] sqrt_weights,
                    double[:, :, ::1] weighted_Q,
                    double[:, :, ::1] gram,
                    double[:, :, ::1] solution,
                    double[:, ::1] log_fold_changes,
                    double[:, ::1] standard_errors,
                    double[::1] average_expression,
                    double[::1] variances,
                    double[:, ::1] voom_weights,
                    bint& failed) noexcept nogil:
    # Calculate voom weights for a tile of genes, then fit a weighted linear
    # model to each gene and calculate each contrast's log fold change and
    # unscaled standard error
    #
    # Fit each gene in terms of the orthonormal basis `Q` of the design matrix
    # `Q @ R`, for numerical stability. For the same reason, first subtract the
    # unweighted fit, `Q @ b` where `b = Q.T @ y`, leaving `r = y - Q @ b`.
    # With `W = diag(weights)`, the Cholesky decomposition of
    # `[Q r].T @ W @ [Q r]` is `[[L, 0], [z.T, s]]`, where `L @ L.T` is
    # `Q.T @ W @ Q`, `z` is `inv(L) @ Q.T @ W @ r` and `s ** 2` is the residual
    # sum of squares. The coefficients are then `inv(R) @ b + S.T @ z` and
    # their covariance is `S.T @ S`, where `S = inv(L) @ inv(R).T`.
    cdef unsigned i, j, k, l, m, group, gene, last, num_pivots, \
        num_samples = samples.shape[0], num_columns = Q.shape[0], \
        num_contrasts = contrasts.shape[0]
    cdef unsigned long long bits
    cdef double total, total_2, value, inv_diagonal, coefficient

    # Subtract the unweighted fit
    for j in range(tile_size):
        total = 0
        for i in range(num_samples):
            total += expression[thread_index, j, i]
        average_expression[tile_start + j] = total / num_samples
    dgemm(b'T', b'N', num_columns, tile_size, num_samples, 1, &Q[0, 0],
          Q.shape[1], &expression[thread_index, 0, 0], expression.shape[2], 0,
          &effects[thread_index, 0, 0], effects.shape[2])
    dgemm(b'N', b'N', num_samples, tile_size, num_columns, -1, &Q[0, 0],
          Q.shape[1], &effects[thread_index, 0, 0], effects.shape[2], 1,
          &expression[thread_index, 0, 0], expression.shape[2])

    for j in range(tile_size):
        gene = tile_start + j

        # Linearly interpolate the weights, clamping at the endpoints. To find
        # the first point to the right of each value, scan from the start of
        # the value's bucket.
        for group in range(line_lengths.shape[0]):
            last = line_lengths[group] - 1
            for i in range(group_offsets[group], group_offsets[group + 1]):
                value = fitted[thread_index, j, i] + log_library_size[i]
                if value < line_x[group, 0]:
                    value = line_y[group, 0]
                elif value >= line_x[group, last]:
                    value = line_y[group, last]
                else:
                    k = line_buckets[group, <unsigned> (
                        (value - line_x[group, 0]) * bucket_scales[group])]
                    while line_x[group, k] <= value:
                        k += 1
                    value = line_y[group, k - 1] + \
                        (line_y[group, k] - line_y[group, k - 1]) * (
                            (value - line_x[group, k - 1]) /
                            (line_x[group, k] - line_x[group, k - 1]))
                sqrt_weights[thread_index, i] = 1 / (value * value)
        if voom_weights is not None:
            for i in range(num_samples):
                voom_weights[samples[i], gene] = \
                    sqrt_weights[thread_index, i] * \
                    sqrt_weights[thread_index, i]

        # Fit the linear model
        for k in range(num_columns):
            for i in range(num_samples):
                weighted_Q[thread_index, k, i] = \
                    sqrt_weights[thread_index, i] * Q[k, i]
        for i in range(num_samples):
            weighted_Q[thread_index, num_columns, i] = \
                sqrt_weights[thread_index, i] * expression[thread_index, j, i]
        # These matrices are tiny, so BLAS and LAPACK's overhead would dominate
        # (OpenBLAS even locks a mutex in every call, so threads would mostly
        # wait for each other). Instead, calculate the lower triangle of the
        # Gram matrix (two columns at a time to halve loads of row `k`) and its
        # Cholesky decomposition ourselves, storing `1 / L[k, k]` on the
        # diagonal to avoid divisions during Cholesky and forward substitution.
        for k in range(num_columns + 1):
            l = 0
            while l + 1 <= k:
                total = 0
                total_2 = 0
                for i in range(num_samples):
                    value = weighted_Q[thread_index, k, i]
                    total += value * weighted_Q[thread_index, l, i]
                    total_2 += value * weighted_Q[thread_index, l + 1, i]
                gram[thread_index, l, k] = total
                gram[thread_index, l + 1, k] = total_2
                l += 2
            if l <= k:
                total = 0
                for i in range(num_samples):
                    total += weighted_Q[thread_index, k, i] * \
                        weighted_Q[thread_index, l, i]
                gram[thread_index, l, k] = total
        num_pivots = 0
        while num_pivots < num_columns:
            k = num_pivots
            value = gram[thread_index, k, k]
            # Stop unless the pivot is positive and finite; check its bits,
            # since -ffast-math assumes there are no infinities or `NaN`s
            memcpy(&bits, &value, sizeof(double))
            if bits - 1 >= 0x7fefffffffffffffULL:
                break
            value = 1 / sqrt(value)
            gram[thread_index, k, k] = value
            for i in range(k + 1, num_columns + 1):
                gram[thread_index, k, i] *= value
            for l in range(k + 1, num_columns + 1):
                value = gram[thread_index, k, l]
                for i in range(l, num_columns + 1):
                    gram[thread_index, l, i] -= \
                        value * gram[thread_index, k, i]
            num_pivots += 1
        if num_pivots < num_columns:
            atomic_or(failed, True)
            continue
        # If the last diagonal entry isn't positive and finite, the model fits
        # perfectly
        value = gram[thread_index, num_columns, num_columns]
        memcpy(&bits, &value, sizeof(double))
        variances[gene] = 0 if bits - 1 >= 0x7fefffffffffffffULL else \
            value / (num_samples - num_columns)
        # Only solve columns of `S = inv(L) @ inv(R).T` referenced by at least
        # one contrast, skipping the first `k` zero entries of each column
        for m in range(num_used_columns):
            k = used_columns[m]
            for l in range(k, num_columns):
                solution[thread_index, k, l] = R_inverse[k, l]
        if num_used_columns > 0:
            for l in range(used_columns[0], num_columns):
                inv_diagonal = gram[thread_index, l, l]
                for m in range(num_used_columns):
                    k = used_columns[m]
                    if k > l:
                        break
                    value = solution[thread_index, k, l] * inv_diagonal
                    solution[thread_index, k, l] = value
                    for i in range(l + 1, num_columns):
                        solution[thread_index, k, i] -= \
                            value * gram[thread_index, l, i]

        # Overwrite each used column of `S` with the corresponding coefficient
        # and unscaled standard error
        for m in range(num_used_columns):
            k = used_columns[m]
            coefficient = 0
            total = 0
            for l in range(k, num_columns):
                value = solution[thread_index, k, l]
                coefficient += \
                    R_inverse[k, l] * effects[thread_index, j, l] + \
                    value * gram[thread_index, l, num_columns]
                total += value * value
            solution[thread_index, k, 0] = coefficient
            solution[thread_index, k, 1] = sqrt(total)

        # Calculate log fold changes and unscaled standard errors for each
        # contrast. Like `limma::contrasts.fit()`, approximate the correlations
        # between coefficients as being the same as without weights. Use the
        # last row of `solution` as scratch space.
        for i in range(num_contrasts):
            coefficient = 0
            for l in range(num_columns):
                solution[thread_index, num_columns, l] = 0
            for m in range(num_used_columns):
                k = used_columns[m]
                if contrasts[i, k] != 0:
                    coefficient += \
                        contrasts[i, k] * solution[thread_index, k, 0]
                    value = contrasts[i, k] * solution[thread_index, k, 1]
                    for l in range(num_columns):
                        solution[thread_index, num_columns, l] += \
                            value * correlation_factor[k, l]
            log_fold_changes[i, gene] = coefficient
            total = 0
            for l in range(num_columns):
                total += solution[thread_index, num_columns, l] * \
                    solution[thread_index, num_columns, l]
            standard_errors[i, gene] = sqrt(total)


cdef void adjust_p_values(const double[:, ::1] p_values,
                          const unsigned i,
                          pair[unsigned_long_long_, unsigned_]* order,
                          double[:, ::1] bonferroni,
                          double[:, ::1] fdr) noexcept nogil:
    # Calculate Bonferroni- and FDR-corrected p-values for contrast `i`
    #
    # Sort p-values by their bit patterns: this gives the same order as sorting
    # by value, since they're non-negative, but is also safe when some are NaN.
    # These sort last, stay NaN, and don't affect other genes' FDRs.
    cdef unsigned rank, gene, num_genes = p_values.shape[1]
    cdef unsigned long long infinity = 0x7ff0000000000000ULL
    cdef double minimum = 1

    for gene in range(num_genes):
        memcpy(&order[gene].first, &p_values[i, gene], sizeof(double))
        order[gene].second = gene
    sort(order, order + num_genes)
    for rank in range(num_genes, 0, -1):
        gene = order[rank - 1].second
        if order[rank - 1].first > infinity:
            bonferroni[i, gene] = p_values[i, gene]
            fdr[i, gene] = p_values[i, gene]
            continue
        bonferroni[i, gene] = min(p_values[i, gene] * num_genes, 1)
        minimum = min(minimum, p_values[i, gene] * num_genes / rank)
        fdr[i, gene] = minimum


def limma_voom(const unsigned_numeric[:, ::1] X,
               const double[::1] library_size,
               const double[:, ::1] design_matrix,
               const double[:, ::1] full_Q,
               const double[:, ::1] R,
               const double[:, ::1] contrasts,
               const unsigned[::1] group_ids,
               const bint robust,
               double[:, ::1] log_fold_changes,
               double[:, ::1] standard_errors,
               double[:, ::1] p_values,
               double[:, ::1] bonferroni,
               double[:, ::1] fdr,
               double[::1] average_expression,
               double[::1] total_dfs,
               double[:, ::1] trend_x,
               double[:, ::1] trend_y,
               unsigned char[:, ::1] nonzero,
               double[:, ::1] line_x,
               double[:, ::1] line_y,
               double[:, ::1] voom_weights,
               unsigned num_threads):
    # Run voom (or voomByGroup, if there are multiple groups), `lmFit()`,
    # `contrasts.fit()`, and `eBayes()`. `design_matrix` and its QR
    # decomposition, `full_Q` and `R`, are column-major. `voom_weights` may be
    # `None`. Returns 0 if successful, 1 if the mean-variance trend is 0 for
    # some genes (giving infinite weights), 2 if a weighted linear model is
    # numerically singular, or 3 if most residual variances are 0.
    cdef unsigned i, j, k, group, gene, tile, tile_start, tile_size, \
        thread_index, start, group_size, num_used_columns, iteration, \
        anchor_task, total_anchors, anchor_group, anchor_pos, \
        num_samples = X.shape[0], num_genes = X.shape[1], \
        num_columns = full_Q.shape[0], num_groups = nonzero.shape[0], \
        num_contrasts = contrasts.shape[0], max_tile_size = 32, \
        num_tiles = (num_genes + max_tile_size - 1) / max_tile_size
    cdef unsigned long long sample_stride = pad(num_samples), \
        column_stride = pad(num_columns + 1), gene_stride = pad(num_genes)
    cdef double total, value, df, median, prior_df, prior_variance, variance, \
        t_squared
    cdef bint infinite_df, failed = False, zero_trend = False
    cdef uninitialized_vector[unsigned_char_] trend_done_buffer
    cdef uninitialized_vector[unsigned_] samples_buffer, used_columns_buffer, \
        group_offsets_buffer, group_ranks_buffer, line_lengths_buffer, \
        num_anchors_buffer, anchor_offsets_buffer, anchor_index_buffer, \
        anchor_left_buffer, anchor_right_buffer
    cdef uninitialized_vector[double] log_library_size_buffer, \
        group_log_library_size_buffer, norms_buffer, tau_buffer, \
        bucket_scales_buffer, variances_buffer, scratch_buffer, \
        prior_dfs_buffer, nodes_buffer, weights_buffer
    cdef uninitialized_vector[pair[double, unsigned_]] order
    cdef numa_vector[pair[unsigned_long_long_, unsigned_]] \
        p_value_order_buffer
    cdef numa_vector[unsigned_] line_buckets_buffer
    cdef numa_vector[double] Q_buffer, design_buffer, group_Q_buffer, \
        group_R_buffer, reflectors_buffer, R_inverse_buffer, \
        correlation_factor_buffer, sorted_x_buffer, sorted_y_buffer, \
        robustness_weights_buffer, residuals_buffer, expression_buffer, \
        effects_buffer, fitted_buffer, sqrt_weights_buffer, \
        weighted_Q_buffer, gram_buffer, solution_buffer
    cdef numa_vector[pair[double, double]] points_buffer
    cdef unsigned char[::1] trend_done
    cdef unsigned[::1] samples, used_columns, group_offsets, group_ranks, \
        line_lengths, num_anchors, anchor_offsets
    cdef unsigned[:, ::1] line_buckets, anchor_index, anchor_left, anchor_right
    cdef double[::1] log_library_size, group_log_library_size, norms, tau, \
        bucket_scales, variances, scratch, prior_dfs, nodes, weights
    cdef double[:, ::1] Q, design, group_Q, group_R, reflectors, R_inverse, \
        correlation_factor, sorted_x, sorted_y, robustness_weights, \
        residuals, sqrt_weights
    cdef double[:, :, ::1] expression, effects, fitted, weighted_Q, gram, \
        solution

    # Allocate buffers
    samples_buffer.resize(num_samples)
    samples = <unsigned[:num_samples]> samples_buffer.data()
    used_columns_buffer.resize(num_columns)
    used_columns = <unsigned[:num_columns]> used_columns_buffer.data()
    group_offsets_buffer.resize(num_groups + 1)
    group_offsets = <unsigned[:num_groups + 1]> group_offsets_buffer.data()
    group_ranks_buffer.resize(num_groups)
    group_ranks = <unsigned[:num_groups]> group_ranks_buffer.data()
    line_lengths_buffer.resize(num_groups)
    line_lengths = <unsigned[:num_groups]> line_lengths_buffer.data()
    trend_done_buffer.resize(num_groups)
    trend_done = <unsigned char[:num_groups]> trend_done_buffer.data()
    num_anchors_buffer.resize(num_groups)
    num_anchors = <unsigned[:num_groups]> num_anchors_buffer.data()
    anchor_offsets_buffer.resize(num_groups + 1)
    anchor_offsets = \
        <unsigned[:num_groups + 1]> anchor_offsets_buffer.data()
    anchor_index_buffer.resize(num_groups * num_genes)
    anchor_index = \
        <unsigned[:num_groups, :num_genes]> anchor_index_buffer.data()
    anchor_left_buffer.resize(num_groups * num_genes)
    anchor_left = \
        <unsigned[:num_groups, :num_genes]> anchor_left_buffer.data()
    anchor_right_buffer.resize(num_groups * num_genes)
    anchor_right = \
        <unsigned[:num_groups, :num_genes]> anchor_right_buffer.data()
    log_library_size_buffer.resize(num_samples)
    log_library_size = <double[:num_samples]> log_library_size_buffer.data()
    group_log_library_size_buffer.resize(num_groups)
    group_log_library_size = \
        <double[:num_groups]> group_log_library_size_buffer.data()
    norms_buffer.resize(num_columns)
    norms = <double[:num_columns]> norms_buffer.data()
    tau_buffer.resize(num_columns)
    tau = <double[:num_columns]> tau_buffer.data()
    bucket_scales_buffer.resize(num_groups)
    bucket_scales = <double[:num_groups]> bucket_scales_buffer.data()
    variances_buffer.resize(num_genes)
    variances = <double[:num_genes]> variances_buffer.data()
    if robust:
        scratch_buffer.resize(num_genes)
        scratch = <double[:num_genes]> scratch_buffer.data()
        prior_dfs_buffer.resize(num_genes)
        prior_dfs = <double[:num_genes]> prior_dfs_buffer.data()
        nodes_buffer.resize(128)
        nodes = <double[:128]> nodes_buffer.data()
        weights_buffer.resize(128)
        weights = <double[:128]> weights_buffer.data()
        order.resize(num_genes)
    Q_buffer.resize(num_columns * sample_stride + 8)
    Q = <double[:num_columns, :sample_stride]> align(Q_buffer.data())
    design_buffer.resize(num_columns * sample_stride + 8)
    design = <double[:num_columns, :sample_stride]> align(design_buffer.data())
    group_Q_buffer.resize(num_columns * sample_stride + 8)
    group_Q = <double[:num_columns, :sample_stride]> \
        align(group_Q_buffer.data())
    group_R_buffer.resize(num_columns * num_columns)
    group_R = <double[:num_columns, :num_columns]> group_R_buffer.data()
    reflectors_buffer.resize(num_columns * sample_stride + 8)
    reflectors = <double[:num_columns, :sample_stride]> \
        align(reflectors_buffer.data())
    R_inverse_buffer.resize(num_columns * column_stride + 8)
    R_inverse = <double[:num_columns, :column_stride]> \
        align(R_inverse_buffer.data())
    correlation_factor_buffer.resize(num_columns * column_stride + 8)
    correlation_factor = <double[:num_columns, :column_stride]> \
        align(correlation_factor_buffer.data())
    sorted_x_buffer = numa_vector[double](num_threads)
    sorted_x_buffer.resize(num_groups * gene_stride + 8)
    sorted_x = <double[:num_groups, :gene_stride]> \
        align(sorted_x_buffer.data())
    sorted_y_buffer = numa_vector[double](num_threads)
    sorted_y_buffer.resize(num_groups * gene_stride + 8)
    sorted_y = <double[:num_groups, :gene_stride]> \
        align(sorted_y_buffer.data())
    robustness_weights_buffer = numa_vector[double](num_threads)
    robustness_weights_buffer.resize(num_groups * gene_stride + 8)
    robustness_weights = <double[:num_groups, :gene_stride]> \
        align(robustness_weights_buffer.data())
    residuals_buffer = numa_vector[double](num_threads)
    residuals_buffer.resize(num_groups * gene_stride + 8)
    residuals = <double[:num_groups, :gene_stride]> \
        align(residuals_buffer.data())
    p_value_order_buffer = \
        numa_vector[pair[unsigned_long_long_, unsigned_]](num_threads)
    p_value_order_buffer.resize(num_contrasts * gene_stride)
    line_buckets_buffer = numa_vector[unsigned_](num_threads)
    line_buckets_buffer.resize(num_groups * 4 * gene_stride)
    line_buckets = <unsigned[:num_groups, :(4 * gene_stride)]> \
        line_buckets_buffer.data()
    points_buffer = numa_vector[pair[double, double]](num_threads)
    points_buffer.resize(num_groups * gene_stride)
    expression_buffer = numa_vector[double](num_threads)
    expression_buffer.resize(
        num_threads * max_tile_size * sample_stride + 8)
    expression = <double[:num_threads, :max_tile_size, :sample_stride]> \
        align(expression_buffer.data())
    effects_buffer = numa_vector[double](num_threads)
    effects_buffer.resize(num_threads * max_tile_size * column_stride + 8)
    effects = <double[:num_threads, :max_tile_size, :column_stride]> \
        align(effects_buffer.data())
    fitted_buffer = numa_vector[double](num_threads)
    fitted_buffer.resize(num_threads * max_tile_size * sample_stride + 8)
    fitted = <double[:num_threads, :max_tile_size, :sample_stride]> \
        align(fitted_buffer.data())
    sqrt_weights_buffer = numa_vector[double](num_threads)
    sqrt_weights_buffer.resize(num_threads * sample_stride + 8)
    sqrt_weights = <double[:num_threads, :sample_stride]> \
        align(sqrt_weights_buffer.data())
    weighted_Q_buffer = numa_vector[double](num_threads)
    weighted_Q_buffer.resize(
        num_threads * (num_columns + 1) * sample_stride + 8)
    weighted_Q = \
        <double[:num_threads, :(num_columns + 1), :sample_stride]> \
        align(weighted_Q_buffer.data())
    gram_buffer = numa_vector[double](num_threads)
    gram_buffer.resize(
        num_threads * (num_columns + 1) * column_stride + 8)
    gram = <double[:num_threads, :(num_columns + 1), :column_stride]> \
        align(gram_buffer.data())
    solution_buffer = numa_vector[double](num_threads)
    solution_buffer.resize(
        num_threads * (num_columns + 1) * column_stride + 8)
    solution = \
        <double[:num_threads, :(num_columns + 1), :column_stride]> \
        align(solution_buffer.data())

    with nogil:
        # Sort samples by group
        group_offsets[0] = 0
        if group_ids is None:
            group_offsets[1] = num_samples
            for i in range(num_samples):
                samples[i] = i
        else:
            j = 0
            for group in range(num_groups):
                for i in range(num_samples):
                    if group_ids[i] == group:
                        samples[j] = i
                        j += 1
                group_offsets[group + 1] = j

        # Log-transform library sizes; subtract `log2(1e6)` in advance
        for i in range(num_samples):
            log_library_size[i] = \
                log2(library_size[samples[i]] + 1) - log2(<double> 1e6)
        for group in range(num_groups):
            total = 0
            for i in range(group_offsets[group], group_offsets[group + 1]):
                total += log_library_size[i]
            group_log_library_size[group] = \
                total / (group_offsets[group + 1] - group_offsets[group])

        # Get an orthonormal basis for each group's rows of the design matrix,
        # or just an intercept if this leaves no residual degrees of freedom
        for k in range(num_columns):
            for i in range(num_samples):
                Q[k, i] = full_Q[k, samples[i]]
                design[k, i] = design_matrix[k, samples[i]]
        if group_ids is None:
            group_Q = Q
            group_ranks[0] = num_columns
        else:
            for group in range(num_groups):
                start = group_offsets[group]
                group_size = group_offsets[group + 1] - start
                group_ranks[group] = householder_qr(
                    design, start, group_size, group_Q,
                    min(num_columns, group_size), group_R, reflectors, norms,
                    tau)
                if group_ranks[group] == group_size:
                    group_ranks[group] = 1
                    for i in range(start, start + group_size):
                        group_Q[0, i] = 1 / sqrt(<double> group_size)

        # Get the transpose of the inverse of `R`. Then normalize to get a
        # matrix `factor` where `factor @ factor.T` is the correlation matrix
        # of the coefficients without weights.
        for k in range(num_columns):
            for j in range(num_columns):
                R_inverse[k, j] = j == k
            for j in range(k, num_columns):
                value = R_inverse[k, j] / R[j, j]
                R_inverse[k, j] = value
                for i in range(j + 1, num_columns):
                    R_inverse[k, i] -= value * R[i, j]
        for k in range(num_columns):
            total = 0
            for j in range(num_columns):
                total += R_inverse[k, j] * R_inverse[k, j]
            for j in range(num_columns):
                correlation_factor[k, j] = R_inverse[k, j] / sqrt(total)

        # Record which design columns appear in at least one contrast
        num_used_columns = 0
        for k in range(num_columns):
            for i in range(num_contrasts):
                if contrasts[i, k] != 0:
                    used_columns[num_used_columns] = k
                    num_used_columns += 1
                    break

        # Always use all `num_threads` threads, even if there are fewer tiles,
        # groups or genes. Changing the number of threads from one parallel
        # region or cell type to the next would make OpenMP destroy and
        # recreate threads, which is slow, especially since MKL allocates and
        # frees memory for each one.
        with parallel(num_threads=num_threads):
            thread_index = threadid()

            # Calculate each gene's mean and standard deviation in each group
            for tile in prange(num_tiles):
                tile_start = tile * max_tile_size
                tile_size = min(max_tile_size, num_genes - tile_start)
                fit_groups(X, samples, log_library_size, group_Q,
                           group_offsets, group_ranks, tile_start, tile_size,
                           thread_index, expression, effects, fitted)
                get_trend_points(X, samples, group_log_library_size,
                                 group_offsets, group_ranks, tile_start,
                                 tile_size, thread_index, expression, fitted,
                                 trend_x, trend_y, nonzero)

            # Fit each group's mean-variance trend, parallelizing LOWESS across
            # all anchor points of all groups
            for group in prange(num_groups):
                prepare_trend(trend_x, trend_y, nonzero, group,
                              points_buffer.data() + group * gene_stride,
                              sorted_x, sorted_y, line_x, line_y, line_lengths,
                              anchor_index, anchor_left, anchor_right,
                              num_anchors, trend_done, zero_trend)
            for iteration in range(4):
                for group in prange(1):
                    anchor_offsets[0] = 0
                    for i in range(num_groups):
                        anchor_offsets[i + 1] = anchor_offsets[i] + \
                            (0 if trend_done[i] else num_anchors[i])
                total_anchors = anchor_offsets[num_groups]
                for anchor_task in prange(total_anchors):
                    anchor_group = 0
                    while anchor_offsets[anchor_group + 1] <= anchor_task:
                        anchor_group = anchor_group + 1
                    anchor_pos = anchor_task - anchor_offsets[anchor_group]
                    line_y[anchor_group,
                           anchor_index[anchor_group, anchor_pos]] = \
                        lowess_point(
                            sorted_x[anchor_group], sorted_y[anchor_group],
                            line_lengths[anchor_group],
                            anchor_index[anchor_group, anchor_pos],
                            anchor_left[anchor_group, anchor_pos],
                            anchor_right[anchor_group, anchor_pos],
                            iteration > 0, robustness_weights[anchor_group])
                for group in prange(num_groups):
                    if not trend_done[group]:
                        trend_done[group] = finish_lowess_iteration(
                            sorted_x[group], sorted_y[group],
                            line_lengths[group], anchor_index[group],
                            num_anchors[group], iteration < 3, line_y[group],
                            residuals[group], robustness_weights[group])
            for group in prange(num_groups):
                finish_trend(line_x, line_y, line_lengths, group, line_buckets,
                             bucket_scales, zero_trend)

            # Calculate voom weights and fit each gene's weighted linear model
            if not zero_trend:
                for tile in prange(num_tiles):
                    tile_start = tile * max_tile_size
                    tile_size = min(max_tile_size, num_genes - tile_start)
                    fit_groups(X, samples, log_library_size, group_Q,
                               group_offsets, group_ranks, tile_start,
                               tile_size, thread_index, expression, effects,
                               fitted)
                    fit_genes(samples, log_library_size, Q, R_inverse,
                              contrasts, used_columns, num_used_columns,
                              correlation_factor, group_offsets,
                              line_x, line_y, line_lengths, line_buckets,
                              bucket_scales, tile_start, tile_size,
                              thread_index, expression, effects, fitted,
                              sqrt_weights, weighted_Q, gram, solution,
                              log_fold_changes, standard_errors,
                              average_expression, variances, voom_weights,
                              failed)
        if zero_trend:
            with gil:
                return 1
        if failed:
            with gil:
                return 2

        # Estimate the prior variance and degrees of freedom, which are 0 with
        # fewer than 3 genes, like in `limma::squeezeVar()`
        df = num_samples - num_columns
        prior_variance = 0
        prior_df = 0
        infinite_df = False
        if num_genes >= 3:
            for gene in range(num_genes):
                total_dfs[gene] = variances[gene]
            median = calculate_median(total_dfs, num_genes)
            if robust:
                if median == 0:
                    with gil:
                        return 3
                gauss_legendre(nodes, weights)
                prior_variance, infinite_df = fit_F_distribution_robustly(
                    variances, df, median, nodes, weights, order.data(),
                    scratch, prior_dfs, num_threads)
            else:
                prior_variance, prior_df, infinite_df = fit_F_distribution(
                    variances, df, 1e-5 * (median if median > 0 else 1))
        elif robust:
            for gene in range(num_genes):
                prior_dfs[gene] = 0

        with parallel(num_threads=num_threads):
            # Moderate the variances, then calculate standard errors and
            # p-values
            for gene in prange(num_genes):
                total = prior_dfs[gene] if robust else \
                    -1 if infinite_df else prior_df
                if total < 0:
                    variance = prior_variance
                    total_dfs[gene] = df * num_genes
                else:
                    variance = (df * variances[gene] +
                                total * prior_variance) / (df + total)
                    total_dfs[gene] = min(df + total, df * num_genes)
                for i in range(num_contrasts):
                    standard_errors[i, gene] = \
                        standard_errors[i, gene] * sqrt(variance)
                    t_squared = log_fold_changes[i, gene] / \
                        standard_errors[i, gene]
                    t_squared = t_squared * t_squared
                    p_values[i, gene] = exp(log_betainc(
                        0.5 * total_dfs[gene], 0.5,
                        total_dfs[gene] / (total_dfs[gene] + t_squared),
                        t_squared / (total_dfs[gene] + t_squared)))

            # Correct the p-values for multiple testing
            for i in prange(num_contrasts):
                adjust_p_values(
                    p_values, i,
                    p_value_order_buffer.data() + i * gene_stride, bonferroni,
                    fdr)
    return 0
