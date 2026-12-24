# Functionality for highly-variable gene identification (including 1D LOESS)

from cython.parallel cimport parallel, prange, threadid
from libc.limits cimport UINT_MAX
from libc.string cimport memcpy, memset
from libcpp.utility cimport pair
from .cyutils cimport abs, ceil, floor, get_thread_offset, \
    get_thread_offset_indptr, log10, lower_bound, nth_element, pow, sort, \
    sqrt, upper_bound
from .numa cimport numa_num_sockets, numa_vector, uninitialized_vector
from .types cimport indices_type, indptr_type, unsigned_, unsigned_code, \
    unsigned_short_, unsigned_long_long_, unsigned_numeric


ctypedef pair[double, unsigned_] point_pair
ctypedef pair[float, unsigned_] score_pair
ctypedef pair[unsigned_long_long_, unsigned_] rank_pair
ctypedef pair[unsigned_, unsigned_] index_pair


cdef inline void compute_bin_moments(const uninitialized_vector[double]& xs,
                                     const uninitialized_vector[double]& ys,
                                     const unsigned long long start,
                                     const unsigned long long end,
                                     double& mean_x,
                                     double& mean_y,
                                     double& sum_xx,
                                     double& sum_xy) noexcept nogil:
    # Mean `(x, y)` and within-bin centered second moments for `xs[start:end]`
    cdef unsigned long long i
    cdef double dx, sum_x = 0, sum_y = 0

    for i in range(start, end):
        sum_x += xs[i]
        sum_y += ys[i]
    mean_x = sum_x / (end - start)
    mean_y = sum_y / (end - start)
    sum_xx = sum_xy = 0
    for i in range(start, end):
        dx = xs[i] - mean_x
        sum_xx += dx * dx
        sum_xy += dx * (ys[i] - mean_y)


cdef inline double pchip_endpoint_slope(const double dx0,
                                        const double dx1,
                                        const double d0,
                                        const double d1) noexcept nogil:
    # Shape-preserving Fritsch-Carlson one-sided endpoint slope
    cdef double slope = ((2 * dx0 + dx1) * d0 - dx0 * d1) / (dx0 + dx1)

    if d0 == 0 or (slope > 0) != (d0 > 0):
        return 0
    if (d0 > 0) != (d1 > 0) and abs(slope) > 3 * abs(d0):
        return 3 * d0
    return slope


cdef int fit_loess_for_batch(unsigned long long[:, :, ::1] sums,
                             const unsigned sum_index,
                             const unsigned batch,
                             const bint is_gene_major,
                             const unsigned num_cells,
                             const double span,
                             float[:, ::1] mean,
                             float[:, ::1] stddev,
                             float[:, ::1] clip_val,
                             uninitialized_vector[point_pair]& points,
                             uninitialized_vector[double]& xs,
                             uninitialized_vector[double]& ys,
                             const unsigned long long offset,
                             unsigned long long[:, ::1] thread_nonzero,
                             const unsigned thread_index) noexcept nogil:
    # Compute mean and variance from exact integer sums, fit 1D degree-2
    # tricube LOESS (hybrid 256-bin 2nd-order Taylor normal equations, direct
    # Cramer solve with degree-1/degree-0/tie-mean fallback, and monotone
    # PCHIP cubic Hermite interpolation), and write `stddev` and `clip_val`.
    # For CSR, also accumulate `sums[sum_index, :, 2]` + variance indicator
    # into `thread_nonzero[thread_index]` and zero `sums[sum_index, :, 2]`
    # while `sums` is hot in L1. Returns 0 on success, 2 if <3 genes are
    # variable, 3 if `span` gives <3 neighbors, and 4 if all variable genes
    # share a mean.
    cdef unsigned i, num_neighbors, num_quantile_bins, num_bins, num_knots, \
        left, bin_left, bin_right, knot_index, right, sub_start, sub_end, \
        num_genes = mean.shape[1], num_points = 0
    cdef unsigned edges[640]
    cdef unsigned long long gene_sum, \
        any_var_bit = <unsigned long long> 1 << 63
    cdef float gene_variance, inv_num_cells = <float> 1 / num_cells, \
        sqrt_num_cells = sqrt(<float> num_cells)
    cdef double x_span, scale, query, inv_radius, mean_x, sum_xx, sum_xy, \
        y_reference, s0, s1, s2, s3, s4, b0, b1, b2, mean_y, t, u, u3, \
        one_minus_u3, one_minus_u3_sq, weight, dy, w1, a0, a1, a2, m1, m2, \
        c0, c1, c2, determinant, linear_determinant, left_weight, \
        right_weight, h, m0, \
        inv_num_pairs = 1 / (<double> num_cells * (num_cells - 1))
    cdef double eval_x[642]
    cdef double bin_x[640]
    cdef double bin_y[640]
    cdef double bin_sum_xx[640]
    cdef double bin_sum_xy[640]
    cdef double eval_value[642]
    cdef double knot_dx[641]
    cdef double knot_secant[641]
    cdef double slopes[642]

    for i in range(num_genes):
        gene_sum = sums[i, sum_index, 0] if is_gene_major else \
            sums[sum_index, i, 0]
        if not is_gene_major:
            thread_nonzero[thread_index, i] += sums[sum_index, i, 2]
            sums[sum_index, i, 2] = 0
        mean[batch, i] = gene_sum * inv_num_cells
        gene_variance = <float> (inv_num_pairs * (
            <double> num_cells * (sums[i, sum_index, 1] if is_gene_major else
                                  sums[sum_index, i, 1]) -
            <double> gene_sum * gene_sum))
        if gene_variance > <float> 0:
            if not is_gene_major:
                thread_nonzero[thread_index, i] |= any_var_bit
            points[offset + num_points] = point_pair(
                log10(<double> mean[batch, i]), i)
            xs[offset + i] = log10(<double> gene_variance)
            num_points += 1

    if num_points < 3:
        return 2
    num_neighbors = min(num_points, <unsigned> floor(num_points * span + 1e-5))
    if num_neighbors < 3:
        return 3

    sort(points.data() + offset, points.data() + offset + num_points)
    for i in range(num_points):
        ys[offset + i] = xs[offset + points[offset + i].second]
    for i in range(num_points):
        xs[offset + i] = points[offset + i].first

    x_span = xs[offset + num_points - 1] - xs[offset]
    if x_span <= 0:
        return 4
    scale = sqrt(max(1, span))

    # Build hybrid quantile + uniform bin edges on sorted `xs` (<= 640 edges)
    num_quantile_bins = max(128, min(512, <unsigned> ceil(32 / min(span, 1))))
    for i in range(num_quantile_bins + 1):
        edges[i] = <unsigned long long> i * num_points / num_quantile_bins
    for i in range(1, 128):
        edges[num_quantile_bins + i] = lower_bound(
            xs.data() + offset, xs.data() + offset + num_points,
            xs[offset] + x_span * (<double> i / 128)) - (xs.data() + offset)
    sort(&edges[0], &edges[0] + num_quantile_bins + 128)
    num_bins = 0
    for i in range(1, num_quantile_bins + 128):
        if edges[i] > edges[num_bins]:
            num_bins += 1
            edges[num_bins] = edges[i]

    # Bin moments + strictly increasing evaluation knots (x_min, bin_x, x_max)
    eval_x[0] = xs[offset]
    num_knots = 1
    for i in range(num_bins):
        compute_bin_moments(xs, ys, offset + edges[i], offset + edges[i + 1],
                            bin_x[i], bin_y[i], bin_sum_xx[i], bin_sum_xy[i])
        if bin_x[i] > eval_x[num_knots - 1]:
            eval_x[num_knots] = bin_x[i]
            num_knots += 1
    if xs[offset + num_points - 1] > eval_x[num_knots - 1]:
        eval_x[num_knots] = xs[offset + num_points - 1]
        num_knots += 1

    # Fit local quadratic at each knot (falling back to line -> mean -> tie)
    left = bin_left = bin_right = 0
    for knot_index in range(num_knots):
        query = eval_x[knot_index]
        while left + num_neighbors < num_points and \
                (query - xs[offset + left]) > \
                (xs[offset + left + num_neighbors] - query):
            left += 1
        right = left + num_neighbors
        inv_radius = max(query - xs[offset + left],
                         xs[offset + right - 1] - query)
        if inv_radius <= 0:
            # Window sits inside a single tie group; average y across all ties
            sub_start = lower_bound(
                xs.data() + offset, xs.data() + offset + num_points,
                query) - (xs.data() + offset)
            sub_end = upper_bound(
                xs.data() + offset, xs.data() + offset + num_points,
                query) - (xs.data() + offset)
            compute_bin_moments(xs, ys, offset + sub_start, offset + sub_end,
                                mean_x, eval_value[knot_index], sum_xx, sum_xy)
            continue
        inv_radius = 1 / (inv_radius * scale)

        while bin_left + 1 < num_bins and edges[bin_left + 1] <= left:
            bin_left += 1
        while bin_right < num_bins and edges[bin_right] < right:
            bin_right += 1

        y_reference = bin_y[(bin_left + bin_right) / 2]
        s0 = s1 = s2 = s3 = s4 = b0 = b1 = b2 = 0

        for i in range(bin_left, bin_right):
            sub_start = max(edges[i], left)
            sub_end = min(edges[i + 1], right)
            if sub_start > edges[i] or sub_end < edges[i + 1]:
                compute_bin_moments(xs, ys, offset + sub_start,
                                    offset + sub_end, mean_x, mean_y, sum_xx,
                                    sum_xy)
            else:
                mean_x = bin_x[i]
                mean_y = bin_y[i]
                sum_xx = bin_sum_xx[i]
                sum_xy = bin_sum_xy[i]

            t = (mean_x - query) * inv_radius
            u = min(abs(t), 1)
            u3 = u * u * u
            one_minus_u3 = 1 - u3
            one_minus_u3_sq = one_minus_u3 * one_minus_u3
            weight = one_minus_u3_sq * one_minus_u3
            dy = mean_y - y_reference

            # Branchless 2nd-order within-bin Taylor correction in Horner form
            sum_xx *= inv_radius * inv_radius
            sum_xy *= inv_radius
            w1 = -9 * t * u * one_minus_u3_sq
            a0 = (sub_end - sub_start) * weight + \
                9 * u * one_minus_u3 * (4 * u3 - 1) * sum_xx
            a1 = w1 * sum_xx
            a2 = weight * sum_xx
            m1 = a0 * t + a1
            m2 = (a0 * t + 2 * a1) * t + a2
            s0 += a0
            s1 += m1
            s2 += m2
            s3 += ((a0 * t + 3 * a1) * t + 3 * a2) * t
            s4 += ((a0 * t + 4 * a1) * t + 6 * a2) * (t * t)

            w1 *= sum_xy
            weight *= sum_xy
            b0 += a0 * dy + w1
            b1 += m1 * dy + w1 * t + weight
            b2 += m2 * dy + (w1 * t + 2 * weight) * t

        # Solve 3x3 normal equations directly for the intercept via Cramer's
        # rule, degrading to a local line or unweighted window mean if singular
        if s0 <= 0:
            compute_bin_moments(xs, ys, offset + left, offset + right, mean_x,
                                eval_value[knot_index], sum_xx, sum_xy)
        else:
            c0 = s2 * s4 - s3 * s3
            c1 = s2 * s3 - s1 * s4
            c2 = s1 * s3 - s2 * s2
            determinant = s0 * c0 + s1 * c1 + s2 * c2
            linear_determinant = s0 * s2 - s1 * s1
            eval_value[knot_index] = y_reference + (
                (c0 * b0 + c1 * b1 + c2 * b2) / determinant
                if s2 > 0 and s4 > 0 and determinant > 1e-6 * s0 * s2 * s4 else
                (s2 * b0 - s1 * b1) / linear_determinant
                if s2 > 0 and linear_determinant > 1e-10 * s0 * s2 else
                b0 / s0)

    # Compute Fritsch-Carlson PCHIP slopes (`num_knots >= 2` since x_span > 0)
    for i in range(num_knots - 1):
        knot_dx[i] = eval_x[i + 1] - eval_x[i]
        knot_secant[i] = (eval_value[i + 1] - eval_value[i]) / knot_dx[i]
    for i in range(1, num_knots - 1):
        slopes[i] = 0
        if knot_secant[i - 1] * knot_secant[i] > 0:
            left_weight = 2 * knot_dx[i] + knot_dx[i - 1]
            right_weight = knot_dx[i] + 2 * knot_dx[i - 1]
            slopes[i] = (left_weight + right_weight) / (
                left_weight / knot_secant[i - 1] +
                right_weight / knot_secant[i])
    if num_knots == 2:
        slopes[0] = slopes[1] = knot_secant[0]
    else:
        slopes[0] = pchip_endpoint_slope(
            knot_dx[0], knot_dx[1], knot_secant[0], knot_secant[1])
        slopes[num_knots - 1] = pchip_endpoint_slope(
            knot_dx[num_knots - 2], knot_dx[num_knots - 3],
            knot_secant[num_knots - 2], knot_secant[num_knots - 3])

    # Evaluate Horner Hermite at variable genes, then store `clip_val`
    memset(&stddev[batch, 0], 0, num_genes * sizeof(float))
    knot_index = 0
    for i in range(num_points):
        while knot_index + 2 < num_knots and \
                xs[offset + i] > eval_x[knot_index + 1]:
            knot_index += 1
        h = (xs[offset + i] - eval_x[knot_index]) / knot_dx[knot_index]
        dy = eval_value[knot_index + 1] - eval_value[knot_index]
        m0 = slopes[knot_index] * knot_dx[knot_index]
        m1 = slopes[knot_index + 1] * knot_dx[knot_index]
        stddev[batch, points[offset + i].second] = sqrt(pow(
            <float> 10, <float> (eval_value[knot_index] + h * (
                m0 + h * (3 * dy - 2 * m0 - m1 + h * (m0 + m1 - 2 * dy))))))

    for i in range(num_genes):
        clip_val[i if is_gene_major else batch,
                 batch if is_gene_major else i] = \
            mean[batch, i] + stddev[batch, i] * sqrt_num_cells
    return 0


cdef inline void accumulate_pass1(const unsigned_numeric[::1] data,
                                  const indices_type[::1] indices,
                                  const long long start,
                                  const long long end,
                                  const unsigned row,
                                  unsigned long long[:, :, ::1] sums) \
        noexcept nogil:
    # Pass-1 CSR scatter
    cdef unsigned gene
    cdef long long i
    cdef unsigned long long value

    for i in range(start, end):
        gene = indices[i]
        value = <unsigned long long> data[i]
        sums[row, gene, 0] += value
        sums[row, gene, 1] += value * value
        sums[row, gene, 2] += 1


cdef inline void accumulate_pass2(const unsigned_numeric[::1] data,
                                  const indices_type[::1] indices,
                                  const long long start,
                                  const long long end,
                                  const unsigned row,
                                  const unsigned batch,
                                  const bint subtract,
                                  const float[:, ::1] clip_val,
                                  unsigned long long[:, :, ::1] sums) \
        noexcept nogil:
    # Pass-2 CSR outlier scatter
    cdef unsigned gene
    cdef long long i
    cdef unsigned long long value

    if subtract:
        for i in range(start, end):
            gene = indices[i]
            value = <unsigned long long> data[i]
            if value > clip_val[batch, gene]:
                sums[row, gene, 0] -= value
                sums[row, gene, 1] -= value * value
                sums[row, gene, 2] += 1
    else:
        for i in range(start, end):
            gene = indices[i]
            value = <unsigned long long> data[i]
            if value > clip_val[batch, gene]:
                sums[row, gene, 0] += value
                sums[row, gene, 1] += value * value
                sums[row, gene, 2] += 1


cdef inline void combine_sums(unsigned long long[:, :, ::1] sums,
                              const unsigned dst_row,
                              const unsigned src_row,
                              const unsigned gene_start,
                              const unsigned gene_end,
                              const bint subtract) noexcept nogil:
    # Add `sums[src_row]` into `sums[dst_row]` (or subtract `[0..1]` and add
    # outlier counts in `[2]` when `subtract` is True).
    cdef unsigned gene

    if subtract:
        for gene in range(gene_start, gene_end):
            sums[dst_row, gene, 0] -= sums[src_row, gene, 0]
            sums[dst_row, gene, 1] -= sums[src_row, gene, 1]
            sums[dst_row, gene, 2] += sums[src_row, gene, 2]
    else:
        for gene in range(gene_start, gene_end):
            sums[dst_row, gene, 0] += sums[src_row, gene, 0]
            sums[dst_row, gene, 1] += sums[src_row, gene, 1]
            sums[dst_row, gene, 2] += sums[src_row, gene, 2]


cdef inline void scan_csc_column(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const long long col_start,
        const long long col_end,
        const unsigned gene,
        const unsigned chunk_batches,
        const bint is_pass2,
        const bint is_unbatched,
        const bint has_QC,
        const unsigned char[::1] QC_mask,
        const uninitialized_vector[unsigned_short_]& local_batch,
        const float[:, ::1] clip_val,
        unsigned long long[:, :, ::1] sums) noexcept nogil:
    # Scan one CSC column
    cdef unsigned batch
    cdef long long i
    cdef unsigned long long value, packed, gene_sum = 0, gene_sq_sum = 0, \
        gene_max = 0, gene_count = 0, max_u32 = UINT_MAX
    cdef float clip

    if is_unbatched:
        if not is_pass2:
            if has_QC:
                for i in range(col_start, col_end):
                    if not QC_mask[indices[i]]:
                        continue
                    value = <unsigned long long> data[i]
                    gene_sum += value
                    gene_sq_sum += value * value
                    if value > gene_max:
                        gene_max = value
                    gene_count += 1
            else:
                for i in range(col_start, col_end):
                    value = <unsigned long long> data[i]
                    gene_sum += value
                    gene_sq_sum += value * value
                    if value > gene_max:
                        gene_max = value
                    gene_count += 1
            sums[gene, 0, 0] = gene_sum
            sums[gene, 0, 1] = gene_sq_sum
            sums[gene, 0, 2] = (min(gene_max, max_u32) << 32) | gene_count
        else:
            clip = clip_val[gene, 0]
            if has_QC:
                for i in range(col_start, col_end):
                    if not QC_mask[indices[i]]:
                        continue
                    value = <unsigned long long> data[i]
                    if value > clip:
                        gene_sum += value
                        gene_sq_sum += value * value
                        gene_count += 1
            else:
                for i in range(col_start, col_end):
                    value = <unsigned long long> data[i]
                    if value > clip:
                        gene_sum += value
                        gene_sq_sum += value * value
                        gene_count += 1
            sums[gene, 0, 0] -= gene_sum
            sums[gene, 0, 1] -= gene_sq_sum
            sums[gene, 0, 2] += gene_count
    elif not is_pass2:
        for i in range(col_start, col_end):
            batch = local_batch[indices[i]]
            if batch < chunk_batches:
                value = <unsigned long long> data[i]
                sums[gene, batch, 0] += value
                sums[gene, batch, 1] += value * value
                packed = sums[gene, batch, 2] + 1
                if value > (packed >> 32):
                    packed = (min(value, max_u32) << 32) | (packed & max_u32)
                sums[gene, batch, 2] = packed
    else:
        for i in range(col_start, col_end):
            batch = local_batch[indices[i]]
            if batch < chunk_batches:
                value = <unsigned long long> data[i]
                if value > clip_val[gene, batch]:
                    sums[gene, batch, 0] -= value
                    sums[gene, batch, 1] -= value * value
                    sums[gene, batch, 2] += 1


def group_cells_by_batch(const unsigned_code[::1] codes,
                         const unsigned char[::1] QC_mask,
                         const int[::1] indptr32,
                         const long long[::1] indptr64,
                         unsigned[::1] cell_map,
                         unsigned[::1] batch_num_cells,
                         unsigned[::1] segment_offsets,
                         unsigned[::1] segment_batch,
                         const unsigned max_chunk_batches,
                         unsigned num_threads):
    """
    Validate batch sizes (>= 3 QC-passing cells), compact active integer batch
    codes into `0..num_batches - 1`, and populate `batch_num_cells` plus either
    `(cell_map, segment_offsets, segment_batch)` (CSR cell indices partitioned
    into equal-nnz per-socket row panels) or `cell_map` (CSC per-cell batch
    IDs). Returns `(num_batches, num_segments)`.
    """
    cdef unsigned thread_index, start, end, cell, code, count, active_panels, \
        offset, panel, num_cells = codes.shape[0], \
        num_codes = batch_num_cells.shape[0], num_batches = 0, num_segments = 0
    cdef bint is_csr = segment_offsets is not None, \
        has_QC = QC_mask is not None
    cdef str error_message
    cdef uninitialized_vector[unsigned] counts_buffer, code_to_batch
    cdef unsigned[:, ::1] counts

    num_threads = min(num_threads, max(1, num_cells / 4096))
    counts_buffer.resize(<unsigned long long> num_threads * num_codes)
    counts = <unsigned[:num_threads, :num_codes]> counts_buffer.data()
    code_to_batch.resize(num_codes)

    # Pass 1: count QC-passing cells per batch code in parallel
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        if is_csr:
            start, end = get_thread_offset_indptr(
                indptr32, indptr64, thread_index, num_threads)
        else:
            start = <unsigned long long> thread_index * num_cells / num_threads
            end = (<unsigned long long> thread_index + 1) * num_cells / \
                num_threads
        memset(&counts[thread_index, 0], 0, num_codes * sizeof(unsigned))
        if has_QC:
            for cell in range(start, end):
                if QC_mask[cell]:
                    counts[thread_index, codes[cell]] += 1
        else:
            for cell in range(start, end):
                counts[thread_index, codes[cell]] += 1

    for code in range(num_codes):
        count = 0
        for thread_index in range(num_threads):
            count += counts[thread_index, code]
        if count == 0:
            continue
        if count < 3:
            error_message = (
                'there are fewer than 3 cells in at least one batch, so '
                'highly variable genes cannot be calculated')
            raise ValueError(error_message)
        code_to_batch[code] = num_batches
        batch_num_cells[num_batches] = count
        num_batches += 1

    if not is_csr:
        if has_QC:
            for cell in prange(num_cells, nogil=True, num_threads=num_threads):
                cell_map[cell] = code_to_batch[codes[cell]] \
                    if QC_mask[cell] else num_batches
        else:
            for cell in prange(num_cells, nogil=True, num_threads=num_threads):
                cell_map[cell] = code_to_batch[codes[cell]]
        return num_batches, 0

    # Partition into 1 equal-nnz row panel per physical socket when batches
    # fit the single-chunk budget (keeping CSR reads socket-local)
    active_panels = numa_num_sockets() if num_batches <= max_chunk_batches \
        else 1
    while active_panels > 1 and (
            active_panels > num_threads or
            <unsigned long long> num_batches * active_panels >
            min(<unsigned long long> segment_batch.shape[0],
                2 * <unsigned long long> max_chunk_batches)):
        active_panels /= 2

    # Emit non-empty panel segments while converting `counts` in place into
    # per-thread scatter offsets
    offset = segment_offsets[0] = 0
    for panel in range(active_panels):
        start = panel * num_threads / active_panels
        end = (panel + 1) * num_threads / active_panels
        for code in range(num_codes):
            for thread_index in range(start, end):
                count = counts[thread_index, code]
                counts[thread_index, code] = offset
                offset += count
            if offset > segment_offsets[num_segments]:
                segment_batch[num_segments] = code_to_batch[code]
                num_segments += 1
                segment_offsets[num_segments] = offset

    # Pass 2 (CSR): scatter cell indices into contiguous ascending segments
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start, end = get_thread_offset_indptr(
            indptr32, indptr64, thread_index, num_threads)
        if has_QC:
            for cell in range(start, end):
                if QC_mask[cell]:
                    code = codes[cell]
                    cell_map[counts[thread_index, code]] = cell
                    counts[thread_index, code] += 1
        else:
            for cell in range(start, end):
                code = codes[cell]
                cell_map[counts[thread_index, code]] = cell
                counts[thread_index, code] += 1

    return num_batches, num_segments


cdef void _hvg(const unsigned_numeric[::1] data,
               const indices_type[::1] indices,
               const indptr_type[::1] indptr,
               const unsigned char[::1] QC_mask,
               const unsigned[::1] batch_num_cells,
               const unsigned[::1] segment_offsets,
               const unsigned[::1] segment_batch,
               const unsigned[::1] cell_map,
               const bint is_csr,
               const unsigned max_chunk_batches,
               const double span,
               float[:, ::1] norm_gene_vars,
               unsigned long long[::1] nonzero_count,
               unsigned char[::1] any_variable,
               unsigned num_threads) except *:
    """
    Compute per-batch normalized gene variances, total detected cell counts,
    and non-constant gene indicators for a CSR or CSC dataset.
    """
    cdef unsigned total_sum_rows, chunk_threads, num_cells, \
        max_batch_threads, chunk_end, chunk_batches, active_segments, batch, \
        j, segment, \
        cell_start, cell_end, num_blocks, block, cell, active_threads, \
        thread_index, start, end, slot, row, blocks_per_split, split_index, \
        sub_block, first_thread, gene, batch_threads, batch_size, \
        gene_threads, num_batches = norm_gene_vars.shape[0], \
        num_genes = norm_gene_vars.shape[1], \
        chunk_limit = segment_batch.shape[0] if segment_batch is not None \
            else num_batches, \
        max_batches = min(num_batches, max_chunk_batches), \
        segment_rows = chunk_limit if num_batches <= max_batches else \
            max_batches, \
        chunk_start = 0, num_splits = 1, num_active = 0
    cdef unsigned long long loess_offset, packed, \
        segment_bytes = \
            <unsigned long long> num_genes * 3 * sizeof(unsigned long long), \
        any_var_bit = <unsigned long long> 1 << 63, max_u32 = UINT_MAX
    cdef long long block_nnz
    cdef float sqrt_num_cells, num_cells_m1_f, num_cells_f, gene_stddev, \
        gene_mean, clip, clip_sum
    cdef int is_pass2, status = 0
    cdef bint is_split, subtract, is_unbatched = cell_map is None, \
        has_QC = QC_mask is not None
    cdef str error_message
    cdef numa_vector[unsigned long long] sums_buffer
    cdef numa_vector[float] float_buffers
    cdef uninitialized_vector[int] batch_status
    cdef uninitialized_vector[index_pair] splits, thread_segments
    cdef uninitialized_vector[unsigned] batch_first, segment_next, \
        thread_cells, active_genes
    cdef uninitialized_vector[point_pair] loess_points
    cdef uninitialized_vector[double] loess_xs, loess_ys
    cdef uninitialized_vector[unsigned_long_long_] thread_nonzero_buffer
    cdef uninitialized_vector[long long] prefix_buffer
    cdef uninitialized_vector[unsigned_short_] local_batch
    cdef unsigned long long[:, :, ::1] sums
    cdef unsigned long long[:, ::1] thread_nonzero = None
    cdef float[:, :, ::1] float_views
    cdef float[:, ::1] mean, stddev, clip_val
    cdef const unsigned[::1] chunk_offsets = None, chunk_batch = None
    cdef long long[::1] prefix, active_prefix

    if is_csr and is_unbatched:
        num_threads = min(<long long> num_threads,
                          max(1, <long long> indices.shape[0] / 4096))
    elif not is_csr:
        num_threads = min(num_threads, num_genes)

    total_sum_rows = segment_rows + (
        (1 + (not is_unbatched)) * num_threads if is_csr else 0)
    sums_buffer = numa_vector[unsigned_long_long_](num_threads)
    sums_buffer.resize(<unsigned long long> total_sum_rows * num_genes * 3)
    if is_csr:
        sums = <unsigned long long[:total_sum_rows, :num_genes, :3]> \
            sums_buffer.data()
        batch_first.resize(max_batches)
        segment_next.resize(segment_rows)
        splits.resize(num_threads)
        if is_unbatched:
            chunk_threads = num_threads
            batch_first[0] = 0
            segment_next[0] = UINT_MAX
            splits[0] = index_pair(0, num_threads - 1)
        else:
            thread_cells.resize(num_threads + 1)
            thread_segments.resize(num_threads)
    else:
        sums = <unsigned long long[:num_genes, :max_batches, :3]> \
            sums_buffer.data()
        active_genes.resize(num_genes)
        if not is_unbatched:
            num_cells = cell_map.shape[0]
            local_batch.resize(num_cells)

    float_buffers = numa_vector[float](num_threads)
    float_buffers.resize(<unsigned long long> 3 * max_batches * num_genes)
    float_views = <float[:3, :max_batches, :num_genes]> float_buffers.data()
    mean = float_views[0]
    stddev = float_views[1]
    clip_val = float_views[2] if is_csr else \
        <float[:num_genes, :max_batches]> &float_views[2, 0, 0]
    batch_status.resize(max_batches)
    max_batch_threads = min(num_threads, max_batches)
    loess_points.resize(<unsigned long long> max_batch_threads * num_genes)
    loess_xs.resize(<unsigned long long> max_batch_threads * num_genes)
    loess_ys.resize(<unsigned long long> max_batch_threads * num_genes)
    if is_csr:
        thread_nonzero_buffer.resize(
            <unsigned long long> max_batch_threads * num_genes)
        thread_nonzero = <unsigned long long[:max_batch_threads, :num_genes]> \
            thread_nonzero_buffer.data()
    if not is_csr or not is_unbatched:
        prefix_buffer.resize((cell_map.shape[0] + 255) / 256 + 1 if is_csr
                             else num_genes + 1)
        prefix = <long long[:prefix_buffer.size()]> prefix_buffer.data()
        prefix[0] = 0

    with nogil:
        while chunk_start < chunk_limit and status == 0:
            chunk_end = min(chunk_start + segment_rows, chunk_limit)
            chunk_batches = min(num_batches, chunk_end - chunk_start)
            if is_csr and not is_unbatched:
                active_segments = chunk_end - chunk_start
                chunk_offsets = segment_offsets[chunk_start:chunk_end + 1]
                chunk_batch = segment_batch[chunk_start:chunk_end]

                for batch in range(chunk_batches):
                    batch_first[batch] = UINT_MAX
                for j in range(active_segments):
                    segment = active_segments - 1 - j
                    batch = chunk_batch[segment] - chunk_start
                    segment_next[segment] = batch_first[batch]
                    batch_first[batch] = segment

                # Partition flat cell stream [cell_start, cell_end) by nnz
                cell_start = chunk_offsets[0]
                cell_end = chunk_offsets[active_segments]
                num_blocks = (cell_end - cell_start + 255) / 256
                for block in prange(num_blocks,
                                    num_threads=min(num_threads, num_blocks)):
                    block_nnz = 0
                    for j in range(cell_start + block * 256,
                                   min(cell_start + (block + 1) * 256,
                                       cell_end)):
                        cell = cell_map[j]
                        block_nnz = block_nnz + indptr[cell + 1] - indptr[cell]
                    prefix[block + 1] = block_nnz
                for block in range(num_blocks):
                    prefix[block + 1] += prefix[block]
                chunk_threads = min(<long long> min(num_threads, num_blocks),
                                    max(1, prefix[num_blocks] / 65536))
                active_prefix = prefix[:num_blocks + 1]
                thread_cells[0] = cell_start
                active_threads = 0
                for thread_index in range(chunk_threads):
                    start, end = get_thread_offset(
                        active_prefix, thread_index, chunk_threads)
                    if end > start:
                        active_threads += 1
                        thread_cells[active_threads] = \
                            min(cell_start + end * 256, cell_end)
                chunk_threads = active_threads

                # Map active threads to segment spans and record splits
                thread_segments[0].first = segment = num_splits = 0
                for thread_index in range(1, chunk_threads):
                    cell = thread_cells[thread_index]
                    while chunk_offsets[segment + 1] <= cell:
                        segment += 1
                    thread_segments[thread_index].first = segment
                    thread_segments[thread_index - 1].second = segment - (
                        cell == chunk_offsets[segment])
                    if cell > chunk_offsets[segment]:
                        if num_splits > 0 and segment == thread_segments[
                                splits[num_splits - 1].first].second:
                            splits[num_splits - 1].second = thread_index
                        else:
                            splits[num_splits] = index_pair(
                                thread_index - 1, thread_index)
                            num_splits += 1
                thread_segments[chunk_threads - 1].second = active_segments - 1
            elif not is_unbatched:
                for cell in prange(num_cells,
                                   num_threads=min(num_threads, num_cells)):
                    batch = cell_map[cell]
                    local_batch[cell] = batch - chunk_start if \
                        chunk_start <= batch < chunk_end else chunk_batches

            # Pass 1 (`is_pass2 == 0`): total sums + LOESS + nonzero counts
            # Pass 2 (`is_pass2 == 1`): outlier sums + normalized variances
            for is_pass2 in range(2):
                if is_csr:
                    with parallel(num_threads=chunk_threads):
                        thread_index = threadid()
                        if is_unbatched:
                            slot = segment_rows + thread_index
                            memset(&sums[slot, 0, 0], 0, segment_bytes)
                            start, end = get_thread_offset(
                                indptr, thread_index, chunk_threads)
                            if not has_QC:
                                if not is_pass2:
                                    accumulate_pass1(
                                        data, indices, indptr[start],
                                        indptr[end], slot, sums)
                                else:
                                    accumulate_pass2(
                                        data, indices, indptr[start],
                                        indptr[end], slot, 0, False, clip_val,
                                        sums)
                            elif not is_pass2:
                                for cell in range(start, end):
                                    if QC_mask[cell]:
                                        accumulate_pass1(
                                            data, indices, indptr[cell],
                                            indptr[cell + 1], slot, sums)
                            else:
                                for cell in range(start, end):
                                    if QC_mask[cell]:
                                        accumulate_pass2(
                                            data, indices, indptr[cell],
                                            indptr[cell + 1], slot, 0, False,
                                            clip_val, sums)
                        else:
                            row = thread_segments[thread_index].first
                            for segment in range(
                                    row,
                                    thread_segments[thread_index].second + 1):
                                batch = chunk_batch[segment] - chunk_start
                                start = max(thread_cells[thread_index],
                                            chunk_offsets[segment])
                                end = min(thread_cells[thread_index + 1],
                                          chunk_offsets[segment + 1])
                                is_split = (start > chunk_offsets[segment] or
                                            end < chunk_offsets[segment + 1])
                                slot = segment_rows + 2 * thread_index + (
                                    segment != row) if is_split else segment
                                subtract = not is_split and is_pass2 and \
                                    segment == batch_first[batch]
                                if not subtract:
                                    memset(&sums[slot, 0, 0], 0, segment_bytes)
                                if not is_pass2:
                                    for j in range(start, end):
                                        cell = cell_map[j]
                                        accumulate_pass1(
                                            data, indices, indptr[cell],
                                            indptr[cell + 1], slot, sums)
                                else:
                                    for j in range(start, end):
                                        cell = cell_map[j]
                                        accumulate_pass2(
                                            data, indices, indptr[cell],
                                            indptr[cell + 1], slot, batch,
                                            subtract, clip_val, sums)

                    # Reduce split segments with split-outer, gene-inner
                    # partitioning so each thread faults and reduces contiguous
                    # socket-local gene ranges directly into `sums[segment]`
                    if num_splits > 0:
                        blocks_per_split = min(
                            num_genes,
                            (chunk_threads + num_splits - 1) / num_splits)
                        num_blocks = num_splits * blocks_per_split
                        for block in prange(
                                num_blocks,
                                num_threads=min(chunk_threads, num_blocks)):
                            split_index = block / blocks_per_split
                            sub_block = block % blocks_per_split
                            first_thread = splits[split_index].first
                            segment = 0 if is_unbatched else \
                                thread_segments[first_thread].second
                            start = <unsigned long long> sub_block * \
                                num_genes / blocks_per_split
                            end = (<unsigned long long> sub_block + 1) * \
                                num_genes / blocks_per_split
                            subtract = is_pass2 and (
                                is_unbatched or segment == batch_first[
                                    chunk_batch[segment] - chunk_start])
                            if not subtract:
                                memset(&sums[segment, start, 0], 0,
                                       (end - start) * 3 *
                                       sizeof(unsigned long long))
                            for j in range(first_thread,
                                           splits[split_index].second + 1):
                                slot = segment_rows + (
                                    j if is_unbatched else 2 * j + (
                                        j == first_thread and segment !=
                                        thread_segments[first_thread].first))
                                combine_sums(sums, segment, slot, start,
                                             end, subtract)
                elif not is_pass2 or num_active > 0:
                    # CSC column scan: Pass 1 packs `(max << 32) | count`,
                    # Pass 2 subtracts outliers over active genes only
                    chunk_threads = num_threads if not is_pass2 else \
                        min(num_threads, num_active)
                    if is_pass2:
                        active_prefix = prefix[:num_active + 1]
                    with parallel(num_threads=chunk_threads):
                        if not is_pass2:
                            start, end = get_thread_offset(
                                indptr, threadid(), chunk_threads)
                            for gene in range(start, end):
                                if not is_unbatched:
                                    memset(&sums[gene, 0, 0], 0,
                                           chunk_batches * 3 *
                                           sizeof(unsigned long long))
                                scan_csc_column(
                                    data, indices, indptr[gene],
                                    indptr[gene + 1], gene, chunk_batches,
                                    False, is_unbatched, has_QC, QC_mask,
                                    local_batch, clip_val, sums)
                        else:
                            start, end = get_thread_offset(
                                active_prefix, threadid(), chunk_threads)
                            for j in range(start, end):
                                gene = active_genes[j]
                                scan_csc_column(
                                    data, indices, indptr[gene],
                                    indptr[gene + 1], gene, chunk_batches,
                                    True, is_unbatched, has_QC, QC_mask,
                                    local_batch, clip_val, sums)

                # Per-batch LOESS (Pass 1) or normalized variances (Pass 2)
                batch_threads = min(num_threads, chunk_batches)
                with parallel(num_threads=batch_threads):
                    thread_index = threadid()
                    loess_offset = <unsigned long long> thread_index * \
                        num_genes
                    start = <unsigned long long> thread_index * \
                        chunk_batches / batch_threads
                    end = (<unsigned long long> thread_index + 1) * \
                        chunk_batches / batch_threads
                    if not is_pass2 and is_csr:
                        memset(&thread_nonzero[thread_index, 0], 0,
                               num_genes * sizeof(unsigned long long))
                    for batch in range(start, end):
                        row = batch_first[batch] if is_csr else batch
                        if is_csr:
                            segment = segment_next[row]
                            while segment != UINT_MAX:
                                combine_sums(sums, row, segment, 0, num_genes,
                                             is_pass2)
                                segment = segment_next[segment]
                        batch_size = batch_num_cells[chunk_start + batch]
                        if not is_pass2:
                            batch_status[batch] = fit_loess_for_batch(
                                sums, row, batch, not is_csr, batch_size, span,
                                mean, stddev, clip_val, loess_points, loess_xs,
                                loess_ys, loess_offset, thread_nonzero,
                                thread_index)
                        else:
                            sqrt_num_cells = sqrt(<float> batch_size)
                            num_cells_m1_f = <float> (batch_size - 1)
                            num_cells_f = <float> batch_size
                            slot = chunk_start + batch
                            for gene in range(num_genes):
                                gene_stddev = stddev[batch, gene]
                                if gene_stddev == <float> 0:
                                    norm_gene_vars[slot, gene] = <float> 0
                                    continue
                                gene_mean = mean[batch, gene]
                                clip = gene_mean + gene_stddev * sqrt_num_cells
                                segment = row if is_csr else gene
                                j = gene if is_csr else batch
                                clip_sum = <float> (
                                    <unsigned> sums[segment, j, 2]) * clip
                                norm_gene_vars[slot, gene] = (
                                    <float> 1 / (num_cells_m1_f * gene_stddev *
                                                 gene_stddev)) * (
                                    num_cells_f * gene_mean * gene_mean +
                                    (<float> sums[segment, j, 1] +
                                     clip_sum * clip) -
                                    <float> 2 * (<float> sums[segment, j, 0] +
                                                 clip_sum) * gene_mean)

                if is_pass2:
                    continue
                for batch in range(chunk_batches):
                    status = batch_status[batch]
                    if status != 0:
                        break
                if status != 0:
                    break
                if is_csr:
                    # Reduce per-thread counts/flags instead of rescanning the
                    # multi-GB `sums` buffer
                    gene_threads = min(num_threads, (num_genes + 63) / 64)
                    with parallel(num_threads=gene_threads):
                        thread_index = threadid()
                        start = (<unsigned long long> thread_index *
                                 ((num_genes + 63) / 64) / gene_threads) * 64
                        end = min(
                            ((<unsigned long long> thread_index + 1) *
                             ((num_genes + 63) / 64) / gene_threads) * 64,
                            num_genes)
                        for batch in range(batch_threads):
                            for gene in range(start, end):
                                packed = thread_nonzero[batch, gene]
                                nonzero_count[gene] += packed & ~any_var_bit
                                if packed & any_var_bit:
                                    any_variable[gene] = 1
                else:
                    for gene in prange(
                            num_genes,
                            num_threads=min(num_threads, num_genes)):
                        active_genes[gene] = 0
                        for batch in range(chunk_batches):
                            packed = sums[gene, batch, 2]
                            sums[gene, batch, 2] = 0
                            nonzero_count[gene] += packed & max_u32
                            if stddev[batch, gene] > <float> 0:
                                any_variable[gene] = 1
                                if (packed >> 32) == max_u32 or \
                                        (packed >> 32) > clip_val[gene, batch]:
                                    active_genes[gene] = 1
                    num_active = 0
                    for gene in range(num_genes):
                        if active_genes[gene]:
                            active_genes[num_active] = gene
                            prefix[num_active + 1] = prefix[num_active] + \
                                indptr[gene + 1] - indptr[gene]
                            num_active += 1

            chunk_start = chunk_end

    if status != 0:
        error_message = (
            'LOESS model fitting failed: ' + (
                'fewer than 3 genes have non-zero variance' if status == 2 else
                'span is too small for the number of variable genes'
                if status == 3 else
                'all variable genes have identical mean expression') +
            (' in at least one batch' if num_batches > 1 else '') +
            ('; increase span' if status == 3 else ''))
        raise ValueError(error_message)


def hvg(const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const int[::1] indptr32,
        const long long[::1] indptr64,
        const unsigned char[::1] QC_mask,
        const unsigned[::1] batch_num_cells,
        const unsigned[::1] segment_offsets,
        const unsigned[::1] segment_batch,
        const unsigned[::1] cell_map,
        const bint is_csr,
        const unsigned max_chunk_batches,
        const double span,
        float[:, ::1] norm_gene_vars,
        unsigned long long[::1] nonzero_count,
        unsigned char[::1] any_variable,
        unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _hvg(data, indices, indptr64, QC_mask, batch_num_cells,
             segment_offsets, segment_batch, cell_map, is_csr,
             max_chunk_batches, span, norm_gene_vars, nonzero_count,
             any_variable, num_threads)
    else:
        _hvg(data, indices, indptr32, QC_mask, batch_num_cells,
             segment_offsets, segment_batch, cell_map, is_csr,
             max_chunk_batches, span, norm_gene_vars, nonzero_count,
             any_variable, num_threads)


def rank_hvgs(const float[:, ::1] norm_gene_vars,
              const unsigned[::1] passing_indices,
              const unsigned num_genes,
              const bint is_seurat_v3_paper,
              unsigned[::1] hvg_rank,
              unsigned num_threads):
    """
    Rank genes per batch, aggregate top-`num_genes` counts and median ranks
    across batches, and write 1-based ordinal ranks of the selected `num_genes`
    highly variable genes into `hvg_rank`.
    """
    cdef unsigned thread_index, start, end, batch, num_valid, j, bits, count, \
        median_sum, num_batches = norm_gene_vars.shape[0], \
        num_passing = passing_indices.shape[0], \
        rank_threads = min(num_threads, num_batches), \
        gene_threads = min(num_threads, num_passing), \
        num_selected = min(num_genes, num_passing)
    cdef unsigned long long offset
    cdef float score, cutoff_score
    cdef numa_vector[unsigned] ranks_buffer
    cdef unsigned[:, ::1] ranks
    cdef uninitialized_vector[score_pair] scores
    cdef uninitialized_vector[unsigned] thread_ranks
    cdef uninitialized_vector[rank_pair] final_scores

    ranks_buffer = numa_vector[unsigned_](num_threads)
    ranks_buffer.resize(<unsigned long long> num_passing * num_batches)
    ranks = <unsigned[:num_passing, :num_batches]> ranks_buffer.data()
    scores.resize(<unsigned long long> rank_threads * num_passing)
    thread_ranks.resize(<unsigned long long> gene_threads * num_batches)
    final_scores.resize(num_passing)

    with nogil:
        # Step 1: per-batch `'min'` descending rank for top `num_genes` (+ties)
        with parallel(num_threads=rank_threads):
            thread_index = threadid()
            offset = <unsigned long long> thread_index * num_passing
            start = <unsigned long long> thread_index * num_batches / \
                rank_threads
            end = (<unsigned long long> thread_index + 1) * num_batches / \
                rank_threads
            for batch in range(start, end):
                num_valid = 0
                for j in range(num_passing):
                    score = norm_gene_vars[batch, passing_indices[j]]
                    bits = 0  # Assign so Cython marks `bits` thread-private
                    memcpy(&bits, &score, sizeof(unsigned))
                    if (bits & 0x7fffffff) <= 0x7f800000:
                        scores[offset + num_valid] = score_pair(-score, j)
                        num_valid += 1
                if num_valid > num_genes:
                    nth_element(scores.data() + offset,
                                scores.data() + offset + num_genes - 1,
                                scores.data() + offset + num_valid)
                    cutoff_score = scores[offset + num_genes - 1].first
                    count = num_genes
                    for j in range(num_genes, num_valid):
                        if scores[offset + j].first == cutoff_score:
                            scores[offset + count] = scores[offset + j]
                            count += 1
                    num_valid = count
                sort(scores.data() + offset,
                     scores.data() + offset + num_valid)
                count = 1
                for j in range(num_valid):
                    if j > 0 and scores[offset + j].first > \
                            scores[offset + j - 1].first:
                        count = j + 1
                    ranks[scores[offset + j].second, batch] = count

        # Step 2: collect non-zero ranks into L1-local `thread_ranks`, sort,
        # and pack `(nbatches, median_rank)` without mutating `ranks`
        with parallel(num_threads=gene_threads):
            thread_index = threadid()
            offset = <unsigned long long> thread_index * num_batches
            start = <unsigned long long> thread_index * num_passing / \
                gene_threads
            end = (<unsigned long long> thread_index + 1) * num_passing / \
                gene_threads
            for j in range(start, end):
                count = 0
                for batch in range(num_batches):
                    if ranks[j, batch] > 0:
                        thread_ranks[offset + count] = ranks[j, batch]
                        count += 1
                sort(thread_ranks.data() + offset,
                     thread_ranks.data() + offset + count)
                median_sum = UINT_MAX if count == 0 else (
                    thread_ranks[offset + (count - 1) / 2] +
                    thread_ranks[offset + count / 2])
                count = num_batches - count
                final_scores[j] = rank_pair(
                    (<unsigned long long> count << 32) | median_sum
                    if is_seurat_v3_paper else
                    (<unsigned long long> median_sum << 32) | count,
                    passing_indices[j])

        # Step 3: select top `num_genes` and assign 1-based ordinal ranks
        nth_element(final_scores.data(), final_scores.data() + num_selected,
                    final_scores.data() + num_passing)
        sort(final_scores.data(), final_scores.data() + num_selected)
        for j in range(num_selected):
            hvg_rank[final_scores[j].second] = j + 1
