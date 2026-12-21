# Functions for embedding with UMAP

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.float cimport FLT_MAX
from libc.limits cimport UINT_MAX
from libc.math cimport M_PI
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport PREFETCH, atan2, atomic_or, ceil, cos, exp, fill, \
    floor, get_thread_offsets, log, log10, log2, nearbyint, noinline_void, \
    nth_element, pow, randint, random_uniform, sin, sort, sqrt, srand, tanh, \
    update_cell_embedding_adam, upper_bound
from .numa cimport numa_vector, uninitialized_vector
from .types cimport long_long_, unsigned_, unsigned_long_long_


# UMAP. brisc's implementation follows umap-learn 0.6's new pipeline
# (`compatibility_layout=False`): a recursive initialization that lays out
# successively coarser versions of the nearest-neighbor graph, then an Adam
# optimizer that updates every cell's position synchronously each epoch. Since
# each cell's update only reads the previous epoch's positions and only writes
# its own position, and all random numbers are drawn from per-cell streams, the
# results do not depend on the number of threads. Sums over cells are
# calculated over fixed-size chunks of `chunk_size` cells, which are then
# combined in order, for the same reason.

cdef inline void umap_group_by_key(const unsigned[::1] keys,
                                   const unsigned num_keys,
                                   numa_vector[long long]& group_indptr,
                                   numa_vector[unsigned long long]& groups,
                                   unsigned num_threads):
    # Group the items `0, 1, ..., len(keys) - 1` by their keys, which are all
    # less than `num_keys`: `groups[group_indptr[k]:group_indptr[k + 1]]` will
    # contain the items whose key is `k`, in ascending order. Do this
    # deterministically and in parallel by first bucketing items by which of
    # `num_threads` contiguous ranges of keys their key falls in, with the
    # buckets for each range of keys laid out consecutively and ordered by
    # which of `num_threads` contiguous chunks of items they come from.

    cdef unsigned key, item_chunk, key_range, thread_index, \
        stride = num_threads + 16
    cdef unsigned long long item, start, end, position, count, total, \
        num_items = keys.shape[0], \
        item_chunk_size = (num_items + num_threads - 1) / num_threads, \
        key_range_size = (num_keys + num_threads - 1) / num_threads
    cdef uninitialized_vector[unsigned long long] cursors, range_offsets
    cdef numa_vector[unsigned long long] buckets_buffer, key_cursors_buffer
    cdef unsigned long long[::1] buckets, key_cursors

    buckets_buffer = numa_vector[unsigned_long_long_](num_threads)
    buckets_buffer.resize(num_items)
    buckets = <unsigned long long[:num_items]> buckets_buffer.data()
    key_cursors_buffer = numa_vector[unsigned_long_long_](num_threads)
    key_cursors_buffer.resize(num_keys)
    key_cursors = <unsigned long long[:num_keys]> key_cursors_buffer.data()
    with nogil:
        # Count the items going from each chunk of items to each range of keys
        cursors.resize(<unsigned long long> num_threads * stride)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            for key_range in range(num_threads):
                cursors[thread_index * stride + key_range] = 0
            start = min(thread_index * item_chunk_size, num_items)
            end = min(start + item_chunk_size, num_items)
            for item in range(start, end):
                cursors[
                    thread_index * stride + keys[item] / key_range_size] += 1

        # Lay out the buckets, and convert the counts to each bucket's start
        range_offsets.resize(num_threads + 1)
        total = 0
        for key_range in range(num_threads):
            range_offsets[key_range] = total
            for item_chunk in range(num_threads):
                count = cursors[item_chunk * stride + key_range]
                cursors[item_chunk * stride + key_range] = total
                total += count
        range_offsets[num_threads] = total

        # Fill in the buckets
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = min(thread_index * item_chunk_size, num_items)
            end = min(start + item_chunk_size, num_items)
            for item in range(start, end):
                key_range = keys[item] / key_range_size
                position = cursors[thread_index * stride + key_range]
                cursors[thread_index * stride + key_range] = position + 1
                buckets[position] = item

        # Count the items with each key and cumsum the counts in
        # `group_indptr`; each thread handles one range of keys, whose cumsum
        # starts at `range_offsets[thread_index]`
        group_indptr = numa_vector[long_long_](num_threads)
        group_indptr.resize(num_keys + 1)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = min(thread_index * key_range_size, num_keys)
            end = min(start + key_range_size, num_keys)
            for position in range(range_offsets[thread_index],
                                  range_offsets[thread_index + 1]):
                group_indptr[keys[buckets[position]] + 1] += 1
            total = range_offsets[thread_index]
            for key in range(start, end):
                total = total + group_indptr[key + 1]
                group_indptr[key + 1] = total

        # Fill in each key's group, in ascending order of item
        groups = numa_vector[unsigned_long_long_](num_threads)
        groups.resize(num_items)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = min(thread_index * key_range_size, num_keys)
            end = min(start + key_range_size, num_keys)
            for key in range(start, end):
                key_cursors[key] = group_indptr[key]
            for position in range(range_offsets[thread_index],
                                  range_offsets[thread_index + 1]):
                item = buckets[position]
                key = keys[item]
                groups[key_cursors[key]] = item
                key_cursors[key] += 1


cdef inline void umap_union_weights(const unsigned[:, ::1] neighbors,
                                    const float[::1] directed_weights,
                                    const unsigned long long[::1] reverse,
                                    const long long[::1] reverse_indptr,
                                    const unsigned cell,
                                    float* forward_weights) noexcept nogil:
    # Calculate `cell`'s fuzzy-union weights to each of its own nearest
    # neighbors `j`: `w_ij + w_ji - w_ij * w_ji` if `cell` is also one of `j`'s
    # nearest neighbors, and just `w_ij` otherwise.
    # `reverse[reverse_indptr[cell]:reverse_indptr[cell + 1]]` holds the flat
    # indices `j * num_neighbors + k` of every directed edge pointing to
    # `cell`. (`forward_weights` is a pointer into a per-thread buffer, since
    # Cython does not allow slicing a memoryview per thread in a parallel
    # block.)

    cdef unsigned neighbor_index, source, num_neighbors = neighbors.shape[1]
    cdef long long position
    cdef unsigned long long edge
    cdef float weight

    for neighbor_index in range(num_neighbors):
        forward_weights[neighbor_index] = directed_weights[
            <unsigned long long> cell * num_neighbors + neighbor_index]
    for position in range(reverse_indptr[cell], reverse_indptr[cell + 1]):
        edge = reverse[position]
        source = <unsigned> (edge / num_neighbors)
        neighbor_index = 0
        while neighbor_index < num_neighbors and \
                neighbors[cell, neighbor_index] != source:
            neighbor_index += 1
        if neighbor_index < num_neighbors:
            weight = directed_weights[edge]
            forward_weights[neighbor_index] = \
                forward_weights[neighbor_index] + weight - \
                forward_weights[neighbor_index] * weight


cdef noinline_void umap_smooth_knn_dist(const unsigned[:, ::1] neighbors,
                                        const float[:, ::1] distances,
                                        float[::1] directed_weights,
                                        bint& too_large,
                                        bint& self_neighbors,
                                        const unsigned num_threads) \
        noexcept nogil:
    # Convert each cell's nearest-neighbor distances to directed membership
    # weights, as in umap-learn's `smooth_knn_dist()`: subtract the distance to
    # the nearest neighbor (`rho`), then find the bandwidth (`middle`) at which
    # the weights sum to `target` via safeguarded Newton iteration in
    # `beta = 1 / middle` (falling back to the `[low, high]` bisection bracket
    # whenever a Newton step leaves it). Also check that nearest-neighbor
    # indices are valid.

    cdef unsigned thread_index, start, end, cell, neighbor_index, neighbor, \
        iteration, num_cells = neighbors.shape[0], \
        num_neighbors = neighbors.shape[1]
    cdef unsigned long long edge
    cdef float distance_sum, distance, rho, mean_distance, low, middle, high, \
        weight_sum, derivative_sum, inverse_middle, weight, candidate, beta, \
        target = log2(<float> (num_neighbors + 1))

    with parallel(num_threads=num_threads):
        thread_index = threadid()
        start = <unsigned> (<unsigned long long> thread_index * num_cells /
                            num_threads)
        end = <unsigned> (<unsigned long long> (thread_index + 1) *
                          num_cells / num_threads)
        for cell in range(start, end):
            edge = <unsigned long long> cell * num_neighbors
            distance_sum = 0
            for neighbor_index in range(num_neighbors):
                distance = sqrt(max(distances[cell, neighbor_index],
                                    <float> 0))
                directed_weights[edge + neighbor_index] = distance
                distance_sum = distance_sum + distance
                neighbor = neighbors[cell, neighbor_index]
                if neighbor >= num_cells:
                    atomic_or(too_large, True)
                elif neighbor == cell:
                    atomic_or(self_neighbors, True)
            rho = 0
            for neighbor_index in range(num_neighbors):
                if directed_weights[edge + neighbor_index] > <float> 0:
                    rho = directed_weights[edge + neighbor_index]
                    break
            mean_distance = distance_sum / (num_neighbors + 1)
            for neighbor_index in range(num_neighbors):
                directed_weights[edge + neighbor_index] = max(
                    directed_weights[edge + neighbor_index] - rho, <float> 0)
            low = 0
            middle = 1
            high = FLT_MAX
            for iteration in range(64):
                weight_sum = 0
                derivative_sum = 0
                inverse_middle = <float> 1 / middle
                for neighbor_index in range(num_neighbors):
                    distance = directed_weights[edge + neighbor_index]
                    weight = exp(-distance * inverse_middle)
                    weight_sum = weight_sum + weight
                    derivative_sum = derivative_sum + distance * weight
                if abs(weight_sum - target) < <float> 1e-5:
                    break
                if weight_sum > target:
                    high = middle
                else:
                    low = middle
                candidate = -1
                if derivative_sum > <float> 0:
                    beta = inverse_middle + \
                        (weight_sum - target) / derivative_sum
                    if beta > <float> 0:
                        candidate = <float> 1 / beta
                if low < candidate < high:
                    middle = candidate
                elif high == FLT_MAX:
                    middle = middle * <float> 2
                else:
                    middle = <float> 0.5 * (low + high)
            if middle < <float> 0.001 * mean_distance:
                middle = <float> 0.001 * mean_distance
            inverse_middle = <float> 1 / middle
            for neighbor_index in range(num_neighbors):
                directed_weights[edge + neighbor_index] = \
                    exp(-directed_weights[edge + neighbor_index] *
                        inverse_middle)


cdef inline void umap_fuzzy_graph(const unsigned[:, ::1] neighbors,
                                  const float[:, ::1] distances,
                                  const unsigned num_pruning_iterations,
                                  numa_vector[long long]& indptr,
                                  numa_vector[unsigned]& indices,
                                  numa_vector[float]& weights,
                                  bint& too_large,
                                  bint& self_neighbors,
                                  unsigned num_threads):
    # Build UMAP's fuzzy simplicial set: convert each cell's nearest-neighbor
    # distances to directed membership weights `w_ij`, symmetrize them with the
    # fuzzy union `w_ij + w_ji - w_ij * w_ji`, and prune small weights. Each
    # row of the resulting CSR graph lists the cell's own nearest neighbors (in
    # order), followed by the cells that have it as a nearest neighbor but are
    # not among its own nearest neighbors (in ascending order).

    cdef unsigned thread_index, cell, neighbor_index, source, \
        num_cells = neighbors.shape[0], num_neighbors = neighbors.shape[1]
    cdef long long position
    cdef unsigned long long total, num_kept, edge, output_position, \
        num_edges = <unsigned long long> num_cells * num_neighbors
    cdef float threshold
    cdef float* forward_weights
    cdef uninitialized_vector[float] forward_weights_buffer
    cdef uninitialized_vector[unsigned] thread_offsets
    cdef uninitialized_vector[unsigned long long] thread_num_edges
    cdef numa_vector[float] directed_weights_buffer
    cdef numa_vector[long long] reverse_indptr_buffer
    cdef numa_vector[unsigned long long] reverse_buffer
    cdef float[::1] directed_weights
    cdef long long[::1] reverse_indptr
    cdef unsigned long long[::1] reverse

    # Convert each cell's nearest-neighbor distances to directed weights and
    # check that nearest-neighbor indices are valid
    directed_weights_buffer = numa_vector[float](num_threads)
    directed_weights_buffer.resize(num_edges)
    directed_weights = <float[:num_edges]> directed_weights_buffer.data()
    with nogil:
        umap_smooth_knn_dist(neighbors, distances, directed_weights, too_large,
                             self_neighbors, num_threads)
    if too_large or self_neighbors:
        return
    PyErr_CheckSignals()

    # Get the directed edges pointing to each cell, in ascending order of
    # source cell
    umap_group_by_key(
        <unsigned[:num_edges]> <unsigned*> &neighbors[0, 0], num_cells,
        reverse_indptr_buffer, reverse_buffer, num_threads)
    reverse_indptr = <long long[:num_cells + 1]> reverse_indptr_buffer.data()
    reverse = <unsigned long long[:num_edges]> reverse_buffer.data()
    PyErr_CheckSignals()

    # Symmetrizing a cell's edges takes time proportional to the number of
    # edges pointing to it, which varies widely (e.g. for hubs), so balance
    # work across threads by that number
    thread_offsets.resize(num_threads + 1)
    get_thread_offsets(reverse_indptr, thread_offsets.data(), num_threads)

    # Prune weights below `1 / num_pruning_iterations`. Like umap-learn, this
    # is the maximum weight divided by the number of iterations, but the
    # maximum weight is always 1 (up to rounding): each cell's directed weight
    # to its nearest neighbor is `exp(0) = 1`, and the fuzzy union of weights
    # between 0 and 1 is also between 0 and 1. So pruning removes the edges
    # that would be sampled less than once in expectation during optimization,
    # and each remaining edge is sampled as many times in expectation as in
    # umap-learn.
    threshold = <float> 1 / num_pruning_iterations
    forward_weights_buffer.resize(num_threads * (num_neighbors + 16))

    # Count the edges each cell keeps after pruning, then cumsum the counts in
    # `indptr`
    with nogil:
        indptr = numa_vector[long_long_](num_threads)
        indptr.resize(num_cells + 1)
        thread_num_edges.resize(num_threads * 16)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            forward_weights = forward_weights_buffer.data() + \
                thread_index * (num_neighbors + 16)
            total = 0
            for cell in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                umap_union_weights(neighbors, directed_weights, reverse,
                                   reverse_indptr, cell, forward_weights)
                num_kept = 0
                for neighbor_index in range(num_neighbors):
                    if forward_weights[neighbor_index] >= threshold:
                        num_kept = num_kept + 1
                for position in range(reverse_indptr[cell],
                                      reverse_indptr[cell + 1]):
                    edge = reverse[position]
                    source = <unsigned> (edge / num_neighbors)
                    neighbor_index = 0
                    while neighbor_index < num_neighbors and \
                            neighbors[cell, neighbor_index] != source:
                        neighbor_index = neighbor_index + 1
                    if neighbor_index == num_neighbors and \
                            directed_weights[edge] >= threshold:
                        num_kept = num_kept + 1
                total = total + num_kept
                indptr[cell + 1] = total
            thread_num_edges[thread_index * 16] = total
        total = 0
        for thread_index in range(num_threads):
            num_kept = thread_num_edges[thread_index * 16]
            thread_num_edges[thread_index * 16] = total
            total += num_kept
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            for cell in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                indptr[cell + 1] += thread_num_edges[thread_index * 16]
    PyErr_CheckSignals()

    # Fill in the pruned graph
    indices = numa_vector[unsigned_](num_threads)
    indices.resize(total)
    weights = numa_vector[float](num_threads)
    weights.resize(total)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        forward_weights = \
            forward_weights_buffer.data() + thread_index * (num_neighbors + 16)
        for cell in range(thread_offsets[thread_index],
                          thread_offsets[thread_index + 1]):
            umap_union_weights(neighbors, directed_weights, reverse,
                               reverse_indptr, cell, forward_weights)
            output_position = indptr[cell]
            for neighbor_index in range(num_neighbors):
                if forward_weights[neighbor_index] >= threshold:
                    indices[output_position] = neighbors[cell, neighbor_index]
                    weights[output_position] = forward_weights[neighbor_index]
                    output_position = output_position + 1
            for position in range(reverse_indptr[cell],
                                  reverse_indptr[cell + 1]):
                edge = reverse[position]
                source = <unsigned> (edge / num_neighbors)
                neighbor_index = 0
                while neighbor_index < num_neighbors and \
                        neighbors[cell, neighbor_index] != source:
                    neighbor_index = neighbor_index + 1
                if neighbor_index == num_neighbors and \
                        directed_weights[edge] >= threshold:
                    indices[output_position] = source
                    weights[output_position] = directed_weights[edge]
                    output_position = output_position + 1


cdef inline (float, float) umap_projection_range(
        const float[::1] positions,
        const float cos_angle,
        const float sin_angle,
        const unsigned num_threads) except * nogil:
    # Return the minimum and maximum over cells of the projection of their
    # positions onto the direction (`cos_angle`, `sin_angle`). `positions` is
    # flattened: cell `i`'s position is `positions[2 * i:2 * i + 2]`. Minima
    # and maxima are exact, so unlike sums, they do not depend on how cells are
    # split across threads.

    cdef unsigned cell, thread_index, start, end, \
        num_cells = positions.shape[0] / 2
    cdef float projection, minimum, maximum
    cdef uninitialized_vector[float] thread_minima, thread_maxima
    thread_minima.resize(num_threads * 16)
    thread_maxima.resize(num_threads * 16)
    with parallel(num_threads=num_threads):
        thread_index = threadid()
        start = <unsigned> (<unsigned long long> thread_index * num_cells /
                            num_threads)
        end = <unsigned> (<unsigned long long> (thread_index + 1) *
                          num_cells / num_threads)
        minimum = FLT_MAX
        maximum = -FLT_MAX
        for cell in range(start, end):
            projection = positions[2 * cell] * cos_angle + \
                positions[2 * cell + 1] * sin_angle
            minimum = min(minimum, projection)
            maximum = max(maximum, projection)
        thread_minima[thread_index * 16] = minimum
        thread_maxima[thread_index * 16] = maximum
    minimum = FLT_MAX
    maximum = -FLT_MAX
    for thread_index in range(num_threads):
        minimum = min(minimum, thread_minima[thread_index * 16])
        maximum = max(maximum, thread_maxima[thread_index * 16])
    return minimum, maximum


cdef inline (float, float) umap_mean(const float[:, ::1] positions,
                                     const unsigned chunk_size,
                                     const unsigned num_threads) \
        except * nogil:
    # Return the mean of each column of the `num_rows` × 2 array `positions`

    cdef unsigned row, chunk, num_rows = positions.shape[0], \
        num_chunks = (num_rows + chunk_size - 1) / chunk_size
    cdef float sum_x, sum_y, total_x = 0, total_y = 0
    cdef uninitialized_vector[float] chunk_sums
    chunk_sums.resize(2 * num_chunks)
    for chunk in prange(num_chunks, num_threads=num_threads):
        sum_x = 0
        sum_y = 0
        for row in range(chunk * chunk_size,
                         min((chunk + 1) * chunk_size, num_rows)):
            sum_x = sum_x + positions[row, 0]
            sum_y = sum_y + positions[row, 1]
        chunk_sums[2 * chunk] = sum_x
        chunk_sums[2 * chunk + 1] = sum_y
    for chunk in range(num_chunks):
        total_x += chunk_sums[2 * chunk]
        total_y += chunk_sums[2 * chunk + 1]
    return total_x / num_rows, total_y / num_rows


cdef inline float sorted_quantile(const float* values,
                                  const unsigned num_values,
                                  const float quantile) noexcept nogil:
    # Linearly interpolated quantile of an already-sorted array, as in
    # `np.quantile()`

    cdef float position = (num_values - 1) * quantile
    cdef unsigned low = <unsigned> position, \
        high = min(low + 1, num_values - 1)
    return values[low] + (position - low) * (values[high] - values[low])


cdef inline float umap_negative_force_ratio(
        const float[::1] sorted_positions,
        const unsigned window,
        const float a,
        const float b,
        const float gamma,
        unsigned long long* state) noexcept nogil:
    # Estimate how much larger the resultant repulsive force on a cell is from
    # uniformly sampled negatives than from negatives sampled from its window,
    # as in umap-learn's `_sample_negative_force_ratio()`: for 128 random
    # cells, compute the resultants of the forces from 5 negatives sampled from
    # the cell's window and 5 sampled uniformly, and return the exponentiated
    # mean log ratio of the two, after clipping the log ratios to their 10th
    # and 90th percentiles. Forces are softly clipped to a norm of at most
    # `gamma`. `sorted_positions` contains cells' (flattened) positions in the
    # current projection order.

    cdef unsigned source_index, sample, position, negative, window_start, \
        num_cells = sorted_positions.shape[0] / 2, num_valid = 0
    cdef float dx, dy, dist_squared, distance, coefficient, scale, \
        local_resultant, global_resultant, lower, upper, total = 0
    cdef float resultant_x[2]
    cdef float resultant_y[2]
    cdef float log_ratios[128]

    for source_index in range(128):
        position = randint(num_cells, state)
        window_start = min(position - min(position, window / 2),
                           num_cells - window)
        resultant_x[0] = resultant_x[1] = resultant_y[0] = resultant_y[1] = 0

        # Samples 0-4 are from the window (and contribute to resultant 0) and
        # samples 5-9 are uniform (and contribute to resultant 1)
        for sample in range(10):
            negative = window_start + randint(window, state) \
                if sample < 5 else randint(num_cells, state)
            dx = sorted_positions[2 * position] - \
                sorted_positions[2 * negative]
            dy = sorted_positions[2 * position + 1] - \
                sorted_positions[2 * negative + 1]
            dist_squared = dx * dx + dy * dy
            if dist_squared > <float> 0:
                distance = sqrt(dist_squared)
                coefficient = <float> 2 * gamma * b / (
                    (<float> 0.001 + dist_squared) *
                    (a * pow(dist_squared, b) + <float> 1))
                scale = gamma * tanh(coefficient * distance / gamma) / distance
                resultant_x[sample / 5] += scale * dx
                resultant_y[sample / 5] += scale * dy
        local_resultant = sqrt(resultant_x[0] * resultant_x[0] +
                               resultant_y[0] * resultant_y[0])
        global_resultant = sqrt(resultant_x[1] * resultant_x[1] +
                                resultant_y[1] * resultant_y[1])
        if local_resultant > <float> 0 and \
                global_resultant > <float> 0:
            log_ratios[num_valid] = \
                log(global_resultant) - log(local_resultant)
            num_valid += 1
    if num_valid == 0:
        return <float> 1
    sort(&log_ratios[0], &log_ratios[num_valid])
    lower = sorted_quantile(log_ratios, num_valid, <float> 0.1)
    upper = sorted_quantile(log_ratios, num_valid, <float> 0.9)
    for sample in range(num_valid):
        total += min(max(log_ratios[sample], lower), upper)
    return exp(total / num_valid)


cdef inline void umap_make_repulsion_table(
        float* table,
        const float a,
        const float b,
        const float repulsion_constant,
        const float clip_constant,
        const float inverse_gamma) noexcept nogil:
    # Precompute the softly clipped repulsion scale on a log-spaced grid of
    # IEEE-754 float32 squared distances spanning `[2^-40, 2^20]`, with 64
    # steps per power of 2 (3,841 entries, ~15 KB, matching umap-learn's radial
    # lookup table).
    cdef unsigned index, bits
    cdef float dist_squared, distance, scale
    for index in range(3841):
        bits = (87u << 23) + (index << 17)
        memcpy(&dist_squared, &bits, sizeof(float))
        distance = sqrt(dist_squared)
        scale = repulsion_constant / (
            (<float> 0.001 + dist_squared) *
            (<float> 1 + a * pow(dist_squared, b)))
        table[index] = (clip_constant / distance) * tanh(
            scale * distance * inverse_gamma)
    table[3841] = table[3840]


cdef inline void umap_make_attraction_table(
        float* table,
        const float a,
        const float b,
        const float attraction_constant) noexcept nogil:
    # Precompute the attraction scale on the same 3,841-entry log-spaced grid
    # of squared distances spanning `[2^-40, 2^20]`
    cdef unsigned index, bits
    cdef float dist_squared, dist_b_minus_1, b_minus_1 = b - <float> 1
    for index in range(3841):
        bits = (87u << 23) + (index << 17)
        memcpy(&dist_squared, &bits, sizeof(float))
        dist_b_minus_1 = pow(dist_squared, b_minus_1)
        table[index] = attraction_constant * dist_b_minus_1 / (
            <float> 1 + a * dist_b_minus_1 * dist_squared)
    table[3841] = table[3840]


cdef inline float umap_table_lookup(const float* table,
                                    const float dist_squared) noexcept nogil:
    # Linearly interpolate `table` at `dist_squared` using its IEEE-754
    # float32 bit representation (exponent + top 6 mantissa bits as the index,
    # remaining 17 mantissa bits as the interpolation weight).
    cdef unsigned bits = 0, offset, index
    cdef float fraction
    memcpy(&bits, &dist_squared, sizeof(unsigned))
    if bits < (87u << 23):
        bits = 87u << 23
    if bits > (147u << 23):
        bits = 147u << 23
    offset = bits - (87u << 23)
    index = offset >> 17
    fraction = <float> (offset & 0x1ffffu) * (<float> 1 / <float> 131072)
    return table[index] + fraction * (table[index + 1] - table[index])


cdef inline unsigned umap_spread6(unsigned x) noexcept nogil:
    # Interleave a 6-bit coordinate's bits with zeros for 12-bit 2D Morton
    # codes
    x = (x | (x << 4)) & 0x0f0fu
    x = (x | (x << 2)) & 0x3333u
    x = (x | (x << 1)) & 0x5555u
    return x


cdef inline void umap_cumsum_histograms(
        unsigned long long[::1] histograms,
        unsigned long long[::1] bin_starts,
        const unsigned num_bins,
        const unsigned num_threads) noexcept nogil:
    # Convert per-thread bin counts in `histograms` (`num_threads x num_bins`)
    # into each thread's starting scatter offset in each bin
    cdef unsigned bin, other_thread
    cdef unsigned long long count, total
    for bin in prange(num_bins, num_threads=num_threads):
        total = 0
        for other_thread in range(num_threads):
            count = histograms[
                <unsigned long long> other_thread * num_bins + bin]
            histograms[
                <unsigned long long> other_thread * num_bins + bin] = total
            total = total + count
        bin_starts[bin] = total
    total = 0
    for bin in range(num_bins):
        count = bin_starts[bin]
        bin_starts[bin] = total
        total += count
    for bin in prange(num_bins, num_threads=num_threads):
        for other_thread in range(num_threads):
            histograms[
                <unsigned long long> other_thread * num_bins + bin] += \
                bin_starts[bin]


cdef inline void umap_morton_reorder(
        float[::1] embedding,
        float[::1] embedding_buffer,
        numa_vector[long long]& indptr_buffer,
        numa_vector[unsigned]& indices_buffer,
        numa_vector[float]& weights_buffer,
        numa_vector[unsigned]& inv_perm_buffer,
        const unsigned num_threads):
    # Reorder cells and the CSR graph in place by 12-bit (64x64) 2D Morton
    # code of `embedding` so spatially adjacent cells sit consecutively in
    # memory, storing the inverse map (`inv_perm[new_cell] = old_cell`) in
    # `inv_perm_buffer`
    cdef unsigned cell, old_cell, qx, qy, bin, thread_index, start, end, \
        num_cells = embedding.shape[0] / 2
    cdef long long edge, dst_edge
    cdef unsigned long long position
    cdef float min_x, max_x, min_y, max_y, scale_x, scale_y
    cdef unsigned long long* histogram
    cdef long long[::1] indptr = \
        <long long[:num_cells + 1]> indptr_buffer.data()
    cdef unsigned[::1] indices = \
        <unsigned[:indices_buffer.size()]> indices_buffer.data()
    cdef float[::1] weights = \
        <float[:weights_buffer.size()]> weights_buffer.data()
    cdef unsigned[::1] perm, inv_perm
    cdef unsigned long long[::1] histograms, bin_starts
    cdef uninitialized_vector[unsigned] morton_bins
    cdef uninitialized_vector[unsigned long long] histograms_buffer, \
        bin_starts_buffer
    cdef numa_vector[unsigned] perm_buffer, new_indices_buffer
    cdef numa_vector[long long] new_indptr_buffer
    cdef numa_vector[float] new_weights_buffer

    histograms_buffer.resize(<unsigned long long> num_threads * 4096)
    histograms = \
        <unsigned long long[:num_threads * 4096]> histograms_buffer.data()
    bin_starts_buffer.resize(4096)
    bin_starts = <unsigned long long[:4096]> bin_starts_buffer.data()
    perm_buffer = numa_vector[unsigned_](num_threads)
    perm_buffer.resize(num_cells)
    perm = <unsigned[:num_cells]> perm_buffer.data()
    inv_perm_buffer = numa_vector[unsigned_](num_threads)
    inv_perm_buffer.resize(num_cells)
    inv_perm = <unsigned[:num_cells]> inv_perm_buffer.data()
    with nogil:
        morton_bins.resize(num_cells)
        min_x, max_x = umap_projection_range(embedding, 1, 0, num_threads)
        min_y, max_y = umap_projection_range(embedding, 0, 1, num_threads)
        scale_x = <float> 64 / (max_x - min_x) if max_x > min_x else <float> 0
        scale_y = <float> 64 / (max_y - min_y) if max_y > min_y else <float> 0
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            histogram = &histograms[<unsigned long long> thread_index * 4096]
            for bin in range(4096):
                histogram[bin] = 0
            start = <unsigned> (<unsigned long long> thread_index *
                                num_cells / num_threads)
            end = <unsigned> (<unsigned long long> (thread_index + 1) *
                              num_cells / num_threads)
            for cell in range(start, end):
                qx = min(<unsigned> max(
                    (embedding[2 * cell] - min_x) * scale_x, <float> 0), 63u)
                qy = min(<unsigned> max(
                    (embedding[2 * cell + 1] - min_y) * scale_y, <float> 0),
                    63u)
                bin = umap_spread6(qx) | (umap_spread6(qy) << 1)
                morton_bins[cell] = bin
                histogram[bin] += 1
        umap_cumsum_histograms(histograms, bin_starts, 4096, num_threads)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            histogram = &histograms[<unsigned long long> thread_index * 4096]
            start = <unsigned> (<unsigned long long> thread_index *
                                num_cells / num_threads)
            end = <unsigned> (<unsigned long long> (thread_index + 1) *
                              num_cells / num_threads)
            for cell in range(start, end):
                position = histogram[morton_bins[cell]]
                histogram[morton_bins[cell]] = position + 1
                perm[cell] = <unsigned> position
                inv_perm[position] = cell
                embedding_buffer[2 * position] = embedding[2 * cell]
                embedding_buffer[2 * position + 1] = embedding[2 * cell + 1]
        for cell in prange(num_cells, num_threads=num_threads):
            embedding[2 * cell] = embedding_buffer[2 * cell]
            embedding[2 * cell + 1] = embedding_buffer[2 * cell + 1]
        morton_bins.clear()
        morton_bins.shrink_to_fit()
        new_indptr_buffer = numa_vector[long_long_](num_threads)
        new_indptr_buffer.resize(num_cells + 1)
        new_indptr_buffer[0] = 0
        for cell in prange(num_cells, num_threads=num_threads):
            old_cell = inv_perm[cell]
            new_indptr_buffer[cell + 1] = \
                indptr[old_cell + 1] - indptr[old_cell]
        for cell in range(num_cells):
            new_indptr_buffer[cell + 1] += new_indptr_buffer[cell]
        new_indices_buffer = numa_vector[unsigned_](num_threads)
        new_indices_buffer.resize(
            <unsigned long long> new_indptr_buffer[num_cells])
        new_weights_buffer = numa_vector[float](num_threads)
        new_weights_buffer.resize(
            <unsigned long long> new_indptr_buffer[num_cells])
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            start = <unsigned> (<unsigned long long> thread_index *
                                num_cells / num_threads)
            end = <unsigned> (<unsigned long long> (thread_index + 1) *
                              num_cells / num_threads)
            for cell in range(start, end):
                old_cell = inv_perm[cell]
                dst_edge = new_indptr_buffer[cell]
                for edge in range(indptr[old_cell], indptr[old_cell + 1]):
                    new_indices_buffer[dst_edge] = perm[indices[edge]]
                    new_weights_buffer[dst_edge] = weights[edge]
                    dst_edge = dst_edge + 1
        indptr_buffer.swap(new_indptr_buffer)
        indices_buffer.swap(new_indices_buffer)
        weights_buffer.swap(new_weights_buffer)


cdef inline void umap_layout(float[::1] embedding,
                             float[::1] embedding_buffer,
                             numa_vector[long long]& indptr_buffer,
                             numa_vector[unsigned]& indices_buffer,
                             numa_vector[float]& weights_buffer,
                             const unsigned num_epochs,
                             const float a,
                             const float b,
                             const float gamma,
                             const float initial_alpha,
                             const float negative_sample_rate,
                             unsigned window,
                             const bint good_initialization,
                             const unsigned long long seed,
                             unsigned num_threads):
    # Optimize `embedding` with umap-learn 0.6's Adam optimizer. Each epoch,
    # every cell calculates the gradient on its position from the current
    # positions and immediately takes an Adam step, writing its new position to
    # a second buffer, since other cells' gradients need its old position.
    # `embedding` and `embedding_buffer` swap roles every epoch, so after an
    # odd number of epochs, the final positions are in `embedding_buffer`.
    #
    # Positions (and Adam's momentum and velocity) are flattened: cell `i`'s
    # position is `embedding[2 * i:2 * i + 2]`. With 2D memoryviews, each
    # access to another cell's position would multiply by the row stride in
    # bytes, which prevents the compiler from vectorizing the gradient loops
    # with gather instructions.
    #
    # When `window` is less than the number of cells (and there are more than
    # 1024 cells), negative samples are "hard negatives" drawn from each cell's
    # window of `window` nearby cells in a random 1D projection of the
    # embedding, recomputed each epoch. Their repulsion is scaled down by a
    # factor that starts at `(window / num_cells) ** 0.75` and adapts every 10
    # epochs during the first half of optimization, based on an estimate of how
    # much weaker the repulsion from window negatives is than from uniformly
    # sampled negatives.
    #
    # For graphs with more than 8192 cells, reorder cells and the CSR graph
    # once by 12-bit (64x64) 2D Morton code of the initial embedding so that
    # spatially adjacent cells sit consecutively in memory and share L3 cache
    # lines when gathering neighbors and random window negatives, then
    # un-permute the final positions back to the original cell order.

    cdef unsigned epoch, cell, previous_cell, neighbor, negative, sample, \
        bin, thread_index, start, end, window_start, slot, buffer_size, \
        num_bins, num_warmup_epochs, num_accepted, num_negatives, old_cell, \
        firing_rate, num_cells = embedding.shape[0] / 2, max_degree = 0
    cdef long long edge
    cdef unsigned long long state, position, epoch_1, \
        firing_rate_multiplier = 1ULL << 31, \
        firing_rate_mask = firing_rate_multiplier - 1
    cdef bint use_window, track_range, use_morton
    cdef float alpha, learning_rate, epsilon, max_weight, inverse_max_weight, \
        cell_weight, fraction, angle, cos_angle, sin_angle, next_cos_angle, \
        next_sin_angle, minimum, maximum, thread_minimum, thread_maximum, \
        projection, bin_scale, attraction_constant, repulsion_constant, \
        last_repulsion_constant = -1, clip_constant, inverse_gamma, \
        negatives_per_edge, negative_scale, scale_prior, scale_anchor = -1, \
        force_ratio, raw_scale, log_change, position_x, position_y, dx, dy, \
        dist_squared, scale, gradient_x, gradient_y, beta1 = <float> 0.9, \
        beta2 = <float> 0.99
    cdef unsigned long long* histogram
    cdef unsigned* neighbor_buffer
    cdef unsigned* negative_buffer
    cdef float* repulsion_table
    cdef float* attraction_table
    cdef long long[::1] indptr, weight_prefix
    cdef unsigned[::1] indices
    cdef float[::1] weights, old_positions = embedding, \
        new_positions = embedding_buffer, momentum, velocity, \
        window_positions, negative_positions = embedding
    cdef unsigned[::1] bins, rank, inv_perm, firing_rates
    cdef unsigned long long[::1] histograms, bin_starts
    cdef uninitialized_vector[float] thread_max_weights, thread_minima, \
        thread_maxima, repulsion_table_buffer, attraction_table_buffer
    cdef uninitialized_vector[unsigned] thread_offsets, thread_max_degrees, \
        sample_buffers, sample_counts
    cdef uninitialized_vector[unsigned long long] histograms_buffer, \
        bin_starts_buffer
    cdef numa_vector[float] momentum_buffer, velocity_buffer, \
        window_positions_buffer
    cdef numa_vector[unsigned] bins_buffer, rank_buffer, inv_perm_buffer, \
        firing_rates_buffer
    cdef numa_vector[long long] weight_prefix_buffer

    # Cap thread count on small graphs to avoid synchronization overhead
    num_threads = min(
        num_threads,
        max(<unsigned> 1, <unsigned> (indices_buffer.size() / 65536)))

    # Reorder cells and the CSR graph by 12-bit (64x64) 2D Morton code of the
    # initial embedding for spatial cache locality across threads
    use_morton = num_cells > 8192
    if use_morton:
        umap_morton_reorder(embedding, embedding_buffer, indptr_buffer,
                            indices_buffer, weights_buffer, inv_perm_buffer,
                            num_threads)
        inv_perm = <unsigned[:num_cells]> inv_perm_buffer.data()
    indptr = <long long[:num_cells + 1]> indptr_buffer.data()
    indices = <unsigned[:indices_buffer.size()]> indices_buffer.data()
    weights = <float[:weights_buffer.size()]> weights_buffer.data()

    # Split cells into contiguous ranges with about the same number of edges
    # per thread, get the maximum edge weight and degree, and rebalance
    # `thread_offsets` by total edge weight (which governs expected sampled
    # edges and negative samples per cell)
    thread_offsets.resize(num_threads + 1)
    get_thread_offsets(indptr, thread_offsets.data(), num_threads)
    weight_prefix_buffer = numa_vector[long_long_](num_threads)
    weight_prefix_buffer.resize(num_cells + 1)
    weight_prefix_buffer[0] = 0
    thread_max_weights.resize(num_threads * 16)
    thread_max_degrees.resize(num_threads * 16)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        max_weight = 0
        max_degree = 0
        for cell in range(thread_offsets[thread_index],
                          thread_offsets[thread_index + 1]):
            max_degree = max(max_degree,
                             <unsigned> (indptr[cell + 1] - indptr[cell]))
            cell_weight = 0
            for edge in range(indptr[cell], indptr[cell + 1]):
                max_weight = max(max_weight, weights[edge])
                cell_weight = cell_weight + weights[edge]
            weight_prefix_buffer[cell + 1] = \
                <long long> (cell_weight * <float> 1024) + 1
        thread_max_weights[thread_index * 16] = max_weight
        thread_max_degrees[thread_index * 16] = max_degree
    max_weight = 0
    max_degree = 0
    for thread_index in range(num_threads):
        max_weight = max(max_weight, thread_max_weights[thread_index * 16])
        max_degree = max(max_degree, thread_max_degrees[thread_index * 16])
    for cell in range(num_cells):
        weight_prefix_buffer[cell + 1] += weight_prefix_buffer[cell]
    weight_prefix = <long long[:num_cells + 1]> weight_prefix_buffer.data()
    get_thread_offsets(weight_prefix, thread_offsets.data(), num_threads)
    weight_prefix_buffer.clear()

    # Convert each edge's weight into a 31-bit fixed-point firing rate
    # `ceil(min(1, weight / max_weight) * 2^31)`, as in umap-learn: an edge
    # with rate `r` fires in epoch `e` (1-indexed) iff `(e * r mod 2^31) < r`,
    # matching umap-learn's periodic edge schedule without per-edge random
    # number generator draws. Free `weights_buffer` once converted so peak
    # memory does not increase.
    inverse_max_weight = \
        <float> 1 / max_weight if max_weight > <float> 0 else <float> 0
    firing_rates_buffer = numa_vector[unsigned_](num_threads)
    firing_rates_buffer.resize(indices_buffer.size())
    firing_rates = <unsigned[:indices_buffer.size()]> \
        firing_rates_buffer.data()
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        for cell in range(thread_offsets[thread_index],
                          thread_offsets[thread_index + 1]):
            for edge in range(indptr[cell], indptr[cell + 1]):
                firing_rates[edge] = <unsigned> ceil(
                    min(<float> 1, weights[edge] * inverse_max_weight) *
                    <float> firing_rate_multiplier)
    weights_buffer.clear()
    weights_buffer.shrink_to_fit()

    # Allocate Adam's momentum and velocity
    momentum_buffer = numa_vector[float](num_threads)
    momentum_buffer.resize(2 * <unsigned long long> num_cells)
    momentum = <float[:2 * num_cells]> momentum_buffer.data()
    velocity_buffer = numa_vector[float](num_threads)
    velocity_buffer.resize(2 * <unsigned long long> num_cells)
    velocity = <float[:2 * num_cells]> velocity_buffer.data()

    # Set up hard-negative windows, if used. Quantize projections into enough
    # bins that each window spans at least 32 of them: a power of 2 between 16
    # and 2048.
    window = min(num_cells, max(200, window))
    use_window = num_cells > 1024 and window < num_cells
    if not use_window:
        window = num_cells
    negative_scale = pow(window / <float> num_cells, <float> 0.75) \
        if use_window else <float> 1
    scale_prior = negative_scale
    if use_window:
        num_bins = 16
        while num_bins < 2048 and \
                num_bins < 32 * <unsigned long long> num_cells / window:
            num_bins *= 2
        bins_buffer = numa_vector[unsigned_](num_threads)
        bins_buffer.resize(num_cells)
        bins = <unsigned[:num_cells]> bins_buffer.data()
        rank_buffer = numa_vector[unsigned_](num_threads)
        rank_buffer.resize(num_cells)
        rank = <unsigned[:num_cells]> rank_buffer.data()
        window_positions_buffer = numa_vector[float](num_threads)
        window_positions_buffer.resize(2 * <unsigned long long> num_cells)
        window_positions = \
            <float[:2 * num_cells]> window_positions_buffer.data()
        negative_positions = window_positions
        histograms_buffer.resize(<unsigned long long> num_threads * num_bins)
        histograms = <unsigned long long[:num_threads * num_bins]> \
            histograms_buffer.data()
        bin_starts_buffer.resize(num_bins)
        bin_starts = <unsigned long long[:num_bins]> bin_starts_buffer.data()

    # Like umap-learn, use half-strength attraction for graphs with at most
    # 1024 cells, and draw `negative_sample_rate / 1.5` negative samples per
    # sampled edge
    attraction_constant = <float> 2 * a * b * \
        (<float> 0.5 if num_cells <= 1024 else <float> 1)
    clip_constant = min(gamma, <float> 16)
    inverse_gamma = <float> 1 / gamma
    negatives_per_edge = negative_sample_rate / <float> 1.5

    # Each thread alternates between two buffers for the sampled neighbors and
    # negative samples of consecutive cells, and stores the number of each in
    # `sample_counts`
    buffer_size = max_degree + 16 + \
        <unsigned> (max_degree * negatives_per_edge) + 16
    sample_buffers.resize(<unsigned long long> num_threads * 2 * buffer_size)
    sample_counts.resize(num_threads * 16)

    # umap-learn's Adam learning-rate schedule: a quadratic decay to 0.1 over a
    # warm-up period of up to 100 epochs, starting from `initial_alpha / 2`
    # (after a good initialization) or `2 * initial_alpha`, then a linear decay
    # from 0.2 to 0.05
    num_warmup_epochs = <unsigned> min(<float> 100, num_epochs / <float> 8) \
        if good_initialization else \
        <unsigned> min(num_epochs / <float> 2, <float> 100)

    repulsion_table_buffer.resize(3842)
    repulsion_table = repulsion_table_buffer.data()
    attraction_table_buffer.resize(3842)
    attraction_table = attraction_table_buffer.data()

    # Draw the first epoch's random direction for hard-negative windows, and
    # get the range of cells' projections onto it. Later epochs' directions are
    # drawn during the previous epoch, whose update pass calculates the range
    # of the updated positions' projections onto them, saving a pass over cells
    # per epoch.
    thread_minima.resize(num_threads * 16)
    thread_maxima.resize(num_threads * 16)
    with nogil:
        umap_make_attraction_table(attraction_table, a, b, attraction_constant)
        state = srand(seed - 1)
        if use_window:
            # First-touch `window_positions` in parallel in contiguous
            # per-thread slices before epoch 0's scattered write so its pages
            # are balanced across NUMA nodes
            for cell in prange(num_cells, num_threads=num_threads):
                window_positions[2 * cell] = 0
                window_positions[2 * cell + 1] = 0
            angle = <float> 2 * <float> M_PI * random_uniform(&state)
            cos_angle = cos(angle)
            sin_angle = sin(angle)
            minimum, maximum = umap_projection_range(embedding, cos_angle,
                                                     sin_angle, num_threads)
        for epoch in range(num_epochs):
            # Get the learning rate, folding in Adam's bias correction, and
            # scale Adam's epsilon to match umap-learn's placement of it after
            # bias correction
            if epoch < num_warmup_epochs:
                fraction = <float> 1 - epoch / <float> num_warmup_epochs
                alpha = ((<float> 0.5 if good_initialization else <float> 2) *
                         initial_alpha - <float> 0.1) * fraction * fraction + \
                    <float> 0.1
            else:
                alpha = <float> 0.15 * (
                    <float> 1 - (epoch - num_warmup_epochs) /
                    <float> (num_epochs - num_warmup_epochs)) + <float> 0.05
            learning_rate = alpha * \
                sqrt(<float> 1 - pow(beta2, <float> (epoch + 1))) / \
                (<float> 1 - pow(beta1, <float> (epoch + 1)))
            epsilon = <float> 1e-4 * \
                sqrt(<float> 1 - pow(beta2, <float> (epoch + 1)))

            if use_window:
                # Sort cells by their projection onto this epoch's random
                # direction, storing each cell's position in the sorted order
                # in `rank` and gathering cells' positions into
                # `window_positions` in this order, so each cell's window is
                # contiguous. Unlike umap-learn, which sorts the projections
                # exactly, quantize them into `num_bins` equal-width bins and
                # counting-sort the bins. Ties are broken by index; since bins
                # are much narrower than windows, this barely changes the
                # windows. First, bin each cell's projection, and count each
                # thread's cells in each bin.
                bin_scale = num_bins / (maximum - minimum) \
                    if maximum > minimum else <float> 0
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    histogram = &histograms[
                        <unsigned long long> thread_index * num_bins]
                    for bin in range(num_bins):
                        histogram[bin] = 0
                    start = <unsigned> (<unsigned long long> thread_index *
                                        num_cells / num_threads)
                    end = <unsigned> (<unsigned long long> (thread_index + 1) *
                                      num_cells / num_threads)
                    for cell in range(start, end):
                        projection = old_positions[2 * cell] * cos_angle + \
                            old_positions[2 * cell + 1] * sin_angle
                        # (Clamp the bin, since these projections can differ by
                        # rounding from the ones the range was calculated from)
                        bin = min(<unsigned> max(
                            (projection - minimum) * bin_scale, <float> 0),
                            num_bins - 1)
                        bins[cell] = bin
                        histogram[bin] += 1

                # Convert the counts to each thread's first position in each
                # bin: cumsum each bin's counts over threads, then add the
                # bin's start
                umap_cumsum_histograms(histograms, bin_starts, num_bins,
                                       num_threads)

                # Scatter each cell's position to its sorted position. Each
                # thread handles the same contiguous range of cells it counted,
                # so the result does not depend on the number of threads.
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    histogram = &histograms[
                        <unsigned long long> thread_index * num_bins]
                    start = <unsigned> (<unsigned long long> thread_index *
                                        num_cells / num_threads)
                    end = <unsigned> (<unsigned long long> (thread_index + 1) *
                                      num_cells / num_threads)
                    for cell in range(start, end):
                        position = histogram[bins[cell]]
                        histogram[bins[cell]] = position + 1
                        rank[cell] = <unsigned> position
                        window_positions[2 * position] = \
                            old_positions[2 * cell]
                        window_positions[2 * position + 1] = \
                            old_positions[2 * cell + 1]

                # Adapt the scale of the repulsion from window negatives
                if 10 <= epoch <= num_epochs / 2 and epoch % 10 == 0:
                    force_ratio = umap_negative_force_ratio(
                        window_positions, window, a, b, gamma, &state)
                    if scale_anchor < <float> 0:
                        scale_anchor = negative_scale / force_ratio
                    else:
                        raw_scale = min(max(scale_anchor * force_ratio,
                                            <float> 0.5 * scale_prior),
                                        <float> 2 * scale_prior)
                        log_change = min(max(log(raw_scale / negative_scale),
                                             log(<float> 0.9)),
                                         log(<float> 1.1))
                        negative_scale *= exp(<float> 0.1 * log_change)
            else:
                negative_positions = old_positions
            repulsion_constant = <float> 2 * gamma * b * negative_scale
            if repulsion_constant != last_repulsion_constant:
                umap_make_repulsion_table(repulsion_table, a, b,
                                          repulsion_constant, clip_constant,
                                          inverse_gamma)
                last_repulsion_constant = repulsion_constant

            # Draw the next epoch's random direction
            track_range = use_window and epoch + 1 < num_epochs
            if track_range:
                angle = <float> 2 * <float> M_PI * random_uniform(&state)
                next_cos_angle = cos(angle)
                next_sin_angle = sin(angle)

            # Update each cell's position. Each iteration draws one cell's
            # samples, then calculates the previous cell's gradient from the
            # samples drawn in the previous iteration and takes its Adam step.
            # Also get the range of the new positions' projections onto the
            # next epoch's direction.
            epoch_1 = epoch + 1
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                start = thread_offsets[thread_index]
                end = thread_offsets[thread_index + 1]
                thread_minimum = FLT_MAX
                thread_maximum = -FLT_MAX
                for cell in range(start, end + 1):
                    if cell < end:
                        # Accept each of the cell's edges on its fixed-point
                        # schedule, then draw `negatives_per_edge` negative
                        # samples per accepted edge (rounded randomly)
                        # uniformly from the cell's window. The cell's random
                        # numbers come from the stream
                        # `srand(seed + epoch * num_cells + cell)`.
                        slot = (cell - start) & 1
                        neighbor_buffer = &sample_buffers[
                            (2 * <unsigned long long> thread_index + slot) *
                            buffer_size]
                        negative_buffer = neighbor_buffer + max_degree + 16
                        state = srand(
                            seed + <unsigned long long> epoch * num_cells +
                            (inv_perm[cell] if use_morton else cell))
                        num_accepted = 0
                        for edge in range(indptr[cell], indptr[cell + 1]):
                            # Accept each edge on its fixed-point schedule,
                            # branchlessly to avoid mispredictions
                            neighbor_buffer[num_accepted] = indices[edge]
                            firing_rate = firing_rates[edge]
                            num_accepted = num_accepted + (
                                ((epoch_1 * firing_rate) & firing_rate_mask) <
                                firing_rate)
                        for sample in range(num_accepted):
                            # Prefetch each sampled neighbor's position so its
                            # cache miss overlaps with the previous cell's
                            # gradient calculation
                            PREFETCH(&old_positions[
                                2 * neighbor_buffer[sample]])
                        num_negatives = <unsigned> (
                            num_accepted * negatives_per_edge +
                            random_uniform(&state))
                        window_start = 0 if not use_window else min(
                            rank[cell] - min(rank[cell], window / 2),
                            num_cells - window)
                        for sample in range(num_negatives):
                            negative = window_start + randint(window, &state)
                            # Same for the negative sample's position
                            PREFETCH(&negative_positions[2 * negative])
                            negative_buffer[sample] = negative
                        sample_counts[thread_index * 16 + 2 * slot] = \
                            num_accepted
                        sample_counts[thread_index * 16 + 2 * slot + 1] = \
                            num_negatives
                    if cell == start:
                        continue

                    # Calculate the previous cell's gradient: attract it
                    # towards each sampled neighbor and repel it from each
                    # negative sample. Like umap-learn, softly clip each
                    # repulsive gradient's norm to at most `clip_constant` via
                    # `tanh()`, and only update the cell's own position, not
                    # its neighbors' or negative samples'.
                    previous_cell = cell - 1
                    slot = (previous_cell - start) & 1
                    neighbor_buffer = &sample_buffers[
                        (2 * <unsigned long long> thread_index + slot) *
                        buffer_size]
                    negative_buffer = neighbor_buffer + max_degree + 16
                    num_accepted = sample_counts[thread_index * 16 + 2 * slot]
                    num_negatives = \
                        sample_counts[thread_index * 16 + 2 * slot + 1]
                    position_x = old_positions[2 * previous_cell]
                    position_y = old_positions[2 * previous_cell + 1]
                    gradient_x = 0
                    gradient_y = 0
                    for sample in range(num_accepted):
                        neighbor = neighbor_buffer[sample]
                        dx = position_x - old_positions[2 * neighbor]
                        dy = position_y - old_positions[2 * neighbor + 1]
                        dist_squared = dx * dx + dy * dy
                        scale = umap_table_lookup(attraction_table,
                                                  dist_squared)
                        gradient_x = gradient_x + scale * dx
                        gradient_y = gradient_y + scale * dy
                    for sample in range(num_negatives):
                        negative = negative_buffer[sample]
                        dx = position_x - negative_positions[2 * negative]
                        dy = position_y - \
                            negative_positions[2 * negative + 1]
                        dist_squared = dx * dx + dy * dy
                        scale = umap_table_lookup(repulsion_table,
                                                  dist_squared)
                        gradient_x = gradient_x - scale * dx
                        gradient_y = gradient_y - scale * dy

                    # Take the Adam step
                    new_positions[2 * previous_cell] = position_x
                    new_positions[2 * previous_cell + 1] = position_y
                    update_cell_embedding_adam(
                        new_positions[2 * previous_cell], gradient_x,
                        momentum[2 * previous_cell],
                        velocity[2 * previous_cell], beta1, beta2,
                        learning_rate, epsilon)
                    update_cell_embedding_adam(
                        new_positions[2 * previous_cell + 1], gradient_y,
                        momentum[2 * previous_cell + 1],
                        velocity[2 * previous_cell + 1], beta1, beta2,
                        learning_rate, epsilon)
                    if track_range:
                        projection = \
                            new_positions[2 * previous_cell] * \
                            next_cos_angle + \
                            new_positions[2 * previous_cell + 1] * \
                            next_sin_angle
                        thread_minimum = min(thread_minimum, projection)
                        thread_maximum = max(thread_maximum, projection)
                thread_minima[thread_index * 16] = thread_minimum
                thread_maxima[thread_index * 16] = thread_maximum
            old_positions, new_positions = new_positions, old_positions
            if track_range:
                cos_angle = next_cos_angle
                sin_angle = next_sin_angle
                minimum = FLT_MAX
                maximum = -FLT_MAX
                for thread_index in range(num_threads):
                    minimum = min(minimum, thread_minima[thread_index * 16])
                    maximum = max(maximum, thread_maxima[thread_index * 16])

            # Check for KeyboardInterrupts
            if epoch % 8 == 7:
                with gil:
                    PyErr_CheckSignals()
        if use_morton:
            for cell in prange(num_cells, num_threads=num_threads):
                old_cell = inv_perm[cell]
                new_positions[2 * old_cell] = old_positions[2 * cell]
                new_positions[2 * old_cell + 1] = old_positions[2 * cell + 1]
            for cell in prange(num_cells, num_threads=num_threads):
                old_positions[2 * cell] = new_positions[2 * cell]
                old_positions[2 * cell + 1] = new_positions[2 * cell + 1]


cdef inline (float, unsigned long long) umap_select(
        const float* values,
        const unsigned long long stride,
        const unsigned num_values,
        unsigned long long k,
        unsigned long long[::1] histograms,
        const unsigned num_threads) noexcept nogil:
    # Return the `k`th smallest value in `values[::stride]` (and its 0-indexed
    # rank among ties), via an exact parallel radix select on the values' bits,
    # mapped to unsigned integers with the same order (by flipping the sign bit
    # of non-negative values and all bits of negative values). Each pass
    # histograms the next (at most) 11 bits of the values whose earlier bits
    # match those of the `k`th smallest value so far: bits 22-31, then 11-21,
    # then 0-10.

    cdef unsigned row, key, digit, other_thread, thread_index, start, end, \
        radix_pass, shift, prefix = 0
    cdef unsigned long long count
    cdef unsigned long long* histogram
    cdef float value

    for radix_pass in range(3):
        shift = 22 - 11 * radix_pass
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            histogram = &histograms[<unsigned long long> thread_index * 2048]
            for digit in range(2048):
                histogram[digit] = 0
            start = <unsigned> (<unsigned long long> thread_index *
                                num_values / num_threads)
            end = <unsigned> (<unsigned long long> (thread_index + 1) *
                              num_values / num_threads)
            for row in range(start, end):
                # (Assigned first so Cython makes it thread-private)
                key = 0
                memcpy(&key, &values[row * stride], sizeof(unsigned))
                key = key ^ ((<unsigned> 0 - (key >> 31)) | 0x80000000u)
                if radix_pass == 0 or \
                        key >> (shift + 11) == prefix >> (shift + 11):
                    histogram[(key >> shift) & 2047] += 1
        for digit in range(2048):
            count = 0
            for other_thread in range(num_threads):
                count += histograms[
                    <unsigned long long> other_thread * 2048 + digit]
            if k < count:
                break
            k -= count
        prefix |= digit << shift
    prefix ^= ((prefix >> 31) - 1) | 0x80000000u
    memcpy(&value, &prefix, sizeof(float))
    return value, k


cdef inline (float, float) umap_robust_spreads(
        const float[:, ::1] positions,
        unsigned long long[::1] histograms,
        const unsigned num_threads) noexcept nogil:
    # Return the difference between the 95th and 5th percentiles of each column
    # of `positions`, or 1 if the difference is 0. Percentiles are linearly
    # interpolated, as in `np.quantile()`.

    cdef unsigned dimension, percentile
    cdef unsigned long long numerator, low, num_rows = positions.shape[0]
    cdef float fraction, quantile
    cdef float spreads[2]
    cdef float quantiles[2]
    for dimension in range(2):
        for percentile in range(2):
            numerator = (num_rows - 1) * <unsigned long long> (
                5 if percentile == 0 else 95)
            low = numerator / 100
            fraction = (numerator % 100) / <float> 100
            quantile = umap_select(
                &positions[0, dimension], 2, num_rows, low, histograms,
                num_threads)[0]
            if fraction > <float> 0:
                quantile += fraction * (umap_select(
                    &positions[0, dimension], 2, num_rows, low + 1, histograms,
                    num_threads)[0] - quantile)
            quantiles[percentile] = quantile
        spreads[dimension] = quantiles[1] - quantiles[0]
        if spreads[dimension] == <float> 0:
            spreads[dimension] = 1
    return spreads[0], spreads[1]


cdef inline void umap_tally(unsigned* lookup_table,
                            const unsigned lookup_table_mask,
                            unsigned* tally_keys,
                            float* tally_weights,
                            unsigned* tally_slots,
                            unsigned& num_tallied,
                            const unsigned key,
                            const float weight) noexcept nogil:
    # Add `weight` to the tally for `key`. Tallies are kept in order of first
    # appearance in `tally_keys` and `tally_weights`, and `lookup_table` maps
    # keys to their positions in `tally_keys`. It is an open-addressing table
    # with linear probing whose size is a power of 2 (`lookup_table_mask` + 1)
    # at least twice the number of distinct keys tallied at once; empty slots
    # hold `UINT_MAX`, and `tally_slots` records which slots are used so they
    # can be reset afterwards. (A dense array indexed by key, as in Leiden,
    # would need one array per thread with an entry for every possible key,
    # which is too much memory with many threads and many keys.)

    # Multiplying by 2654435761 (about 2^32 divided by the golden ratio)
    # scatters nearby keys across the table (Knuth's multiplicative hashing)
    cdef unsigned slot = (key * 2654435761u) & lookup_table_mask
    while lookup_table[slot] != UINT_MAX and \
            tally_keys[lookup_table[slot]] != key:
        slot = (slot + 1) & lookup_table_mask
    if lookup_table[slot] == UINT_MAX:
        lookup_table[slot] = num_tallied
        tally_slots[num_tallied] = slot
        tally_keys[num_tallied] = key
        tally_weights[num_tallied] = weight
        num_tallied += 1
    else:
        tally_weights[lookup_table[slot]] += weight


cdef void umap_init_level(const long long[::1] indptr,
                          const unsigned[::1] indices,
                          const float[::1] label_weights,
                          numa_vector[float]& summed_weights_buffer,
                          const bint free_summed_weights,
                          const float[:, ::1] anchor,
                          float[:, ::1] result,
                          const float a,
                          const float b,
                          const unsigned depth,
                          unsigned num_parts,
                          const unsigned num_epochs,
                          const unsigned long long seed,
                          const unsigned chunk_size,
                          const unsigned num_threads):
    # One level of umap-learn 0.6's recursive initialization
    # (`label_propagation_init()`), writing the initial positions of this
    # level's graph's nodes to `result`. Graphs with at most 1024 nodes are
    # placed directly from `anchor`. Otherwise:
    # 1. Partition the graph into `num_parts` parts by label propagation from
    #    its `num_parts` highest-degree nodes, using `label_weights` as edge
    #    weights.
    # 2. Build the coarse graph between parts. Its summed weights are the total
    #    summed weights (`summed_weights_buffer`) between parts' members
    #    (which, below the top level, are themselves summed from the level
    #    above, so they always total the original graph's weights). Its label
    #    weights are the fuzzy union of the two directed "transition" weights
    #    between each pair of parts, i.e. the fraction of each part's summed
    #    weight that goes to the other part.
    # 3. Recursively initialize the coarse graph with about a quarter as many
    #    parts, then optimize it with a short UMAP run.
    # 4. Place each node halfway between its part's position and the weighted
    #    average of its neighbors' parts' positions, then center and rotate to
    #    best match `anchor`.
    # If `free_summed_weights` is true, `summed_weights_buffer` is freed as
    # soon as the coarse graph is built, instead of being kept while the levels
    # below run.

    cdef unsigned node, other_node, neighbor, part, other_part, tally_index, \
        label, best_label, num_tallied, chunk, num_unlabeled, \
        previous_unlabeled, iteration, num_coarse_edges, thread_index, start, \
        end, num_hubs, num_ties, skip, num_visited, visited_index, \
        visited_slot, min_visited, stack_size, window, level_threads, \
        lookup_table_size, num_chunks, num_nodes = anchor.shape[0], \
        max_degree = 0
    cdef long long edge, member, total, max_part_degree, \
        num_thread_coarse_edges
    cdef unsigned long long position, state, tie_rank, \
        level_seed = seed + (<unsigned long long> depth << 40)
    cdef bint found, use_share = depth > 1
    cdef float weight, total_weight, threshold_weight, max_vote, sum_x, \
        sum_y, mean_x, mean_y, anchor_sum_x, anchor_sum_y, anchor_mean_x, \
        anchor_mean_y, spread_x, spread_y, scale, transition_forward, \
        transition_backward, c00, c01, c10, c11, angle, cos_angle, sin_angle, \
        x, y
    cdef unsigned* lookup_table
    cdef unsigned* tally_keys
    cdef unsigned* tally_slots
    cdef unsigned* stack
    cdef unsigned* coarse_indices_pointer
    cdef float* coarse_weights_pointer
    cdef float* tally_weights
    cdef uninitialized_vector[float] chunk_sums
    cdef uninitialized_vector[long long] thread_num_coarse_edges
    cdef uninitialized_vector[unsigned long long] histograms_buffer
    cdef uninitialized_vector[unsigned] thread_offsets, thread_max_degrees, \
        thread_num_unlabeled, thread_num_hubs
    cdef numa_vector[long long] part_indptr_buffer, part_degrees_buffer, \
        coarse_indptr
    cdef numa_vector[unsigned long long] members_buffer
    cdef numa_vector[unsigned] labels_buffer, new_labels_buffer, \
        coarse_indices
    cdef numa_vector[float] weighted_degrees_buffer, coarse_summed, \
        coarse_label_weights, out_weights, coarse_anchor, coarse_layout
    cdef vector[uninitialized_vector[unsigned]] thread_lookup_tables, \
        thread_tally_keys, thread_tally_slots, thread_coarse_indices
    cdef vector[uninitialized_vector[float]] thread_tally_weights, \
        thread_coarse_weights
    cdef unsigned[::1] labels, new_labels
    cdef unsigned long long[::1] members
    cdef long long[::1] part_indptr, part_degrees
    cdef unsigned long long[::1] histograms
    cdef float[::1] summed_weights, weighted_degrees
    cdef float[:, ::1] coarse_positions

    # Base case: place nodes at their centered anchor positions, scaled to a
    # robust spread that grows with the number of nodes and the depth. Cap
    # thread count on small coarse levels to avoid synchronization overhead.
    level_threads = min(
        num_threads, max(<unsigned> 1, <unsigned> (indices.shape[0] / 65536)))
    histograms_buffer.resize(<unsigned long long> level_threads * 2048)
    histograms = <unsigned long long[:level_threads * 2048]> \
        histograms_buffer.data()
    if num_nodes <= 1024:
        with nogil:
            mean_x, mean_y = umap_mean(anchor, chunk_size, level_threads)
            spread_x, spread_y = umap_robust_spreads(anchor, histograms,
                                                     level_threads)
        scale = log10(<float> num_nodes) * <float> 3 * \
            log2(<float> (depth + 1))
        for node in range(num_nodes):
            result[node, 0] = (anchor[node, 0] - mean_x) * (scale / spread_x)
            result[node, 1] = (anchor[node, 1] - mean_y) * (scale / spread_y)
        return

    num_parts = max(2, min(num_parts, num_nodes / 2))
    thread_offsets.resize(level_threads + 1)
    get_thread_offsets(indptr, thread_offsets.data(), level_threads)

    # Select the `num_parts` nodes with the highest weighted degree as hubs,
    # breaking ties by index: find the `num_parts`th largest weighted degree
    # via parallel radix select, then mark nodes above the threshold (`0`) and
    # tied at it (`1`), skipping the first `tie_rank` ties when numbering hubs
    # in ascending order of index
    weighted_degrees_buffer = numa_vector[float](level_threads)
    weighted_degrees_buffer.resize(num_nodes)
    weighted_degrees = <float[:num_nodes]> weighted_degrees_buffer.data()
    labels_buffer = numa_vector[unsigned_](level_threads)
    labels_buffer.resize(num_nodes)
    labels = <unsigned[:num_nodes]> labels_buffer.data()
    thread_max_degrees.resize(level_threads * 16)
    thread_num_hubs.resize(level_threads * 16)
    with nogil:
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            max_degree = 0
            for node in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                total_weight = 0
                for edge in range(indptr[node], indptr[node + 1]):
                    total_weight = total_weight + label_weights[edge]
                weighted_degrees[node] = total_weight
                max_degree = max(
                    max_degree, <unsigned> (indptr[node + 1] - indptr[node]))
            thread_max_degrees[thread_index * 16] = max_degree
        max_degree = 0
        for thread_index in range(level_threads):
            max_degree = max(max_degree, thread_max_degrees[thread_index * 16])
        threshold_weight, tie_rank = umap_select(
            &weighted_degrees[0], 1, num_nodes, num_nodes - num_parts,
            histograms, level_threads)
        histograms_buffer.clear()
        histograms_buffer.shrink_to_fit()
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            start = <unsigned> (<unsigned long long> thread_index * num_nodes /
                                level_threads)
            end = <unsigned> (<unsigned long long> (thread_index + 1) *
                              num_nodes / level_threads)
            num_hubs = 0
            num_ties = 0
            for node in range(start, end):
                if weighted_degrees[node] > threshold_weight:
                    labels[node] = 0
                    num_hubs = num_hubs + 1
                elif weighted_degrees[node] == threshold_weight:
                    labels[node] = 1
                    num_ties = num_ties + 1
                else:
                    labels[node] = UINT_MAX
            thread_num_hubs[thread_index * 16] = num_hubs
            thread_num_hubs[thread_index * 16 + 1] = num_ties
        num_hubs = 0
        for thread_index in range(level_threads):
            label = thread_num_hubs[thread_index * 16]
            num_ties = thread_num_hubs[thread_index * 16 + 1]
            skip = <unsigned> min(tie_rank, <unsigned long long> num_ties)
            tie_rank -= skip
            thread_num_hubs[thread_index * 16] = num_hubs
            thread_num_hubs[thread_index * 16 + 1] = skip
            num_hubs += label + (num_ties - skip)
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            start = <unsigned> (<unsigned long long> thread_index * num_nodes /
                                level_threads)
            end = <unsigned> (<unsigned long long> (thread_index + 1) *
                              num_nodes / level_threads)
            label = thread_num_hubs[thread_index * 16]
            skip = thread_num_hubs[thread_index * 16 + 1]
            for node in range(start, end):
                if labels[node] == 0 or (labels[node] == 1 and skip == 0):
                    labels[node] = label
                    label = label + 1
                elif labels[node] == 1:
                    labels[node] = UINT_MAX
                    skip = skip - 1
        weighted_degrees_buffer.clear()

    # Propagate labels for up to 100 iterations. Each unlabeled node adopts the
    # label with the largest total edge weight among its neighbors (the last
    # one among ties, in order of first appearance), if that total is at least
    # 1 (at the top level) or 10% of the node's total edge weight (below the
    # top level, where weights are normalized). Stop early if no nodes became
    # labeled over the last 5 iterations.
    new_labels_buffer = numa_vector[unsigned_](level_threads)
    new_labels_buffer.resize(num_nodes)
    new_labels = <unsigned[:num_nodes]> new_labels_buffer.data()
    lookup_table_size = 16
    while lookup_table_size < 2 * max_degree:
        lookup_table_size *= 2
    thread_lookup_tables.resize(level_threads)
    thread_tally_keys.resize(level_threads)
    thread_tally_weights.resize(level_threads)
    thread_tally_slots.resize(level_threads)
    thread_num_unlabeled.resize(level_threads * 16)
    # Allocate outside the parallel region, since allocating inside would make
    # each thread acquire the GIL
    for thread_index in range(level_threads):
        thread_lookup_tables[thread_index].resize(lookup_table_size)
        thread_tally_keys[thread_index].resize(max_degree)
        thread_tally_weights[thread_index].resize(max_degree)
        thread_tally_slots[thread_index].resize(max_degree)
    with nogil:
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            lookup_table = thread_lookup_tables[thread_index].data()
            fill(lookup_table, lookup_table + lookup_table_size, UINT_MAX)
        previous_unlabeled = num_nodes - num_parts
        for iteration in range(100):
            with parallel(num_threads=level_threads):
                thread_index = threadid()
                lookup_table = thread_lookup_tables[thread_index].data()
                tally_keys = thread_tally_keys[thread_index].data()
                tally_weights = thread_tally_weights[thread_index].data()
                tally_slots = thread_tally_slots[thread_index].data()
                num_unlabeled = 0
                for node in range(thread_offsets[thread_index],
                                  thread_offsets[thread_index + 1]):
                    if labels[node] != UINT_MAX:
                        new_labels[node] = labels[node]
                        continue
                    total_weight = 0
                    num_tallied = 0
                    for edge in range(indptr[node], indptr[node + 1]):
                        # Prefetch the label of the neighbor 8 edges ahead
                        if edge + 8 < indptr[num_nodes]:
                            PREFETCH(&labels[indices[edge + 8]])
                        weight = label_weights[edge]
                        total_weight = total_weight + weight
                        label = labels[indices[edge]]
                        if label != UINT_MAX:
                            umap_tally(lookup_table, lookup_table_size - 1,
                                       tally_keys, tally_weights, tally_slots,
                                       num_tallied, label, weight)
                    max_vote = \
                        <float> 0.1 * total_weight if use_share else <float> 1
                    best_label = UINT_MAX
                    for tally_index in range(num_tallied):
                        lookup_table[tally_slots[tally_index]] = UINT_MAX
                        if tally_weights[tally_index] >= max_vote:
                            max_vote = tally_weights[tally_index]
                            best_label = tally_keys[tally_index]
                    new_labels[node] = best_label
                    if best_label == UINT_MAX:
                        num_unlabeled = num_unlabeled + 1
                thread_num_unlabeled[thread_index * 16] = num_unlabeled
            labels, new_labels = new_labels, labels

            # Check for KeyboardInterrupts
            if iteration % 8 == 7:
                with gil:
                    PyErr_CheckSignals()

            if iteration % 5 == 0:
                num_unlabeled = 0
                for thread_index in range(level_threads):
                    num_unlabeled += thread_num_unlabeled[thread_index * 16]
                if num_unlabeled == 0 or num_unlabeled == previous_unlabeled:
                    break
                previous_unlabeled = num_unlabeled

        # Give each remaining unlabeled node the label of the first labeled
        # node found by a depth-first search of up to 128 distinct visited
        # nodes, or a random label if none is found. Unlike umap-learn, which
        # searches nodes in order and lets later searches find labels assigned
        # by earlier ones, every search only finds labels assigned by label
        # propagation, so nodes can be searched in parallel. For hub-less
        # isolated components, seeding from the smallest visited node index
        # `min_visited` (`srand(level_seed - 2 - min_visited)`) gives all nodes
        # in a small component the same fallback label instead of scattering
        # them. Reuse `thread_lookup_tables` and `thread_tally_slots` for each
        # thread's visited table, and `thread_tally_keys` for its stack: each
        # visited node is pushed at most once, so the stack never holds more
        # than 128 nodes.
        for thread_index in range(level_threads):
            thread_lookup_tables[thread_index].resize(256)
            thread_tally_slots[thread_index].resize(128)
            thread_tally_keys[thread_index].resize(128)
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            lookup_table = thread_lookup_tables[thread_index].data()
            fill(lookup_table, lookup_table + 256, UINT_MAX)
            tally_slots = thread_tally_slots[thread_index].data()
            stack = thread_tally_keys[thread_index].data()
            for node in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                new_labels[node] = labels[node]
                if labels[node] != UINT_MAX:
                    continue
                stack[0] = node
                stack_size = 1
                visited_slot = (node * 2654435761u) & 255u
                lookup_table[visited_slot] = node
                tally_slots[0] = visited_slot
                num_visited = 1
                min_visited = node
                found = False
                while not found and stack_size > 0:
                    stack_size = stack_size - 1
                    other_node = stack[stack_size]
                    for edge in range(indptr[other_node],
                                      indptr[other_node + 1]):
                        neighbor = indices[edge]
                        if labels[neighbor] != UINT_MAX:
                            new_labels[node] = labels[neighbor]
                            found = True
                            break
                        if num_visited < 128:
                            visited_slot = (neighbor * 2654435761u) & 255u
                            while lookup_table[visited_slot] != UINT_MAX and \
                                    lookup_table[visited_slot] != neighbor:
                                visited_slot = (visited_slot + 1) & 255u
                            if lookup_table[visited_slot] == UINT_MAX:
                                lookup_table[visited_slot] = neighbor
                                tally_slots[num_visited] = visited_slot
                                num_visited = num_visited + 1
                                min_visited = min(min_visited, neighbor)
                                stack[stack_size] = neighbor
                                stack_size = stack_size + 1
                for visited_index in range(num_visited):
                    lookup_table[tally_slots[visited_index]] = UINT_MAX
                if not found:
                    state = srand(level_seed - 2 - min_visited)
                    new_labels[node] = randint(num_parts, &state)
        labels, new_labels = new_labels, labels

    # Group nodes by part (in ascending order of index within each part), and
    # cumsum each part's total degree, to balance work across threads
    umap_group_by_key(labels, num_parts, part_indptr_buffer, members_buffer,
                      level_threads)
    part_indptr = <long long[:num_parts + 1]> part_indptr_buffer.data()
    members = <unsigned long long[:num_nodes]> members_buffer.data()
    part_degrees_buffer = numa_vector[long_long_](level_threads)
    part_degrees_buffer.resize(num_parts + 1)
    part_degrees = <long long[:num_parts + 1]> part_degrees_buffer.data()
    with nogil:
        for part in prange(num_parts, num_threads=level_threads):
            total = 0
            for member in range(part_indptr[part], part_indptr[part + 1]):
                total = total + indptr[members[member] + 1] - \
                    indptr[members[member]]
            part_degrees[part + 1] = total
    for part in range(num_parts):
        part_degrees[part + 1] += part_degrees[part]
    PyErr_CheckSignals()

    # Build the coarse graph, omitting edges within parts: for each part, tally
    # the summed weights of the edges from its members to each other part, in
    # order of first appearance, and the part's total summed weight to other
    # parts (`out_weights`). Each thread sizes its tallies for the largest part
    # in its range (some parts are much larger than the rest) and writes its
    # parts' rows to its own buffers, which are concatenated below. A part has
    # at most as many rows as its total degree, so size each thread's buffers
    # for the total degree of its parts.
    summed_weights = <float[:indices.shape[0]]> summed_weights_buffer.data()
    thread_offsets.resize(level_threads + 1)
    get_thread_offsets(part_degrees, thread_offsets.data(), level_threads)
    coarse_indptr = numa_vector[long_long_](level_threads)
    coarse_indptr.resize(num_parts + 1)
    out_weights = numa_vector[float](level_threads)
    out_weights.resize(num_parts)
    with nogil, parallel(num_threads=level_threads):
        thread_index = threadid()
        max_part_degree = 0
        for part in range(thread_offsets[thread_index],
                          thread_offsets[thread_index + 1]):
            max_part_degree = max(
                max_part_degree,
                part_degrees[part + 1] - part_degrees[part])
        thread_max_degrees[thread_index * 16] = \
            min(max_part_degree, <long long> num_parts)
    # Allocate outside the parallel region, since allocating inside would make
    # each thread acquire the GIL
    thread_coarse_indices.resize(level_threads)
    thread_coarse_weights.resize(level_threads)
    thread_num_coarse_edges.resize(level_threads + 1)
    for thread_index in range(level_threads):
        max_part_degree = thread_max_degrees[thread_index * 16]
        lookup_table_size = 16
        while lookup_table_size < 2 * max_part_degree:
            lookup_table_size *= 2
        thread_lookup_tables[thread_index].resize(lookup_table_size)
        thread_tally_keys[thread_index].resize(max_part_degree)
        thread_tally_weights[thread_index].resize(max_part_degree)
        thread_tally_slots[thread_index].resize(max_part_degree)
        total = part_degrees[thread_offsets[thread_index + 1]] - \
            part_degrees[thread_offsets[thread_index]]
        thread_coarse_indices[thread_index].resize(total)
        thread_coarse_weights[thread_index].resize(total)
    with nogil:
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            lookup_table_size = thread_lookup_tables[thread_index].size()
            lookup_table = thread_lookup_tables[thread_index].data()
            fill(lookup_table, lookup_table + lookup_table_size, UINT_MAX)
            tally_keys = thread_tally_keys[thread_index].data()
            tally_weights = thread_tally_weights[thread_index].data()
            tally_slots = thread_tally_slots[thread_index].data()
            coarse_indices_pointer = \
                thread_coarse_indices[thread_index].data()
            coarse_weights_pointer = \
                thread_coarse_weights[thread_index].data()
            num_thread_coarse_edges = 0
            for part in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                num_tallied = 0
                total_weight = 0
                for member in range(part_indptr[part], part_indptr[part + 1]):
                    node = members[member]
                    for edge in range(indptr[node], indptr[node + 1]):
                        other_part = labels[indices[edge]]
                        if other_part == part:
                            continue
                        weight = summed_weights[edge]
                        total_weight = total_weight + weight
                        umap_tally(lookup_table, lookup_table_size - 1,
                                   tally_keys, tally_weights, tally_slots,
                                   num_tallied, other_part, weight)
                for tally_index in range(num_tallied):
                    lookup_table[tally_slots[tally_index]] = UINT_MAX
                    coarse_indices_pointer[num_thread_coarse_edges] = \
                        tally_keys[tally_index]
                    coarse_weights_pointer[num_thread_coarse_edges] = \
                        tally_weights[tally_index]
                    num_thread_coarse_edges = num_thread_coarse_edges + 1
                coarse_indptr[part + 1] = num_tallied
                out_weights[part] = total_weight
            thread_num_coarse_edges[thread_index] = num_thread_coarse_edges
        thread_lookup_tables.clear()
        thread_tally_keys.clear()
        thread_tally_weights.clear()
        thread_tally_slots.clear()
        if free_summed_weights:
            summed_weights_buffer.clear()

        # Concatenate the threads' buffers into the coarse graph, cumsumming
        # its row lengths
        total = 0
        for thread_index in range(level_threads):
            num_thread_coarse_edges = thread_num_coarse_edges[thread_index]
            thread_num_coarse_edges[thread_index] = total
            total += num_thread_coarse_edges
        thread_num_coarse_edges[level_threads] = total
        num_coarse_edges = max(1, <unsigned> total)
        coarse_indices = numa_vector[unsigned_](level_threads)
        coarse_indices.resize(num_coarse_edges)
        coarse_summed = numa_vector[float](level_threads)
        coarse_summed.resize(num_coarse_edges)
        coarse_indptr[0] = 0
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            total = thread_num_coarse_edges[thread_index]
            for part in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                total = total + coarse_indptr[part + 1]
                coarse_indptr[part + 1] = total
            for position in range(<unsigned long long> (
                    thread_num_coarse_edges[thread_index + 1] -
                    thread_num_coarse_edges[thread_index])):
                edge = thread_num_coarse_edges[thread_index] + \
                    <long long> position
                coarse_indices[edge] = \
                    thread_coarse_indices[thread_index][position]
                coarse_summed[edge] = \
                    thread_coarse_weights[thread_index][position]
        thread_coarse_indices.clear()
        thread_coarse_weights.clear()

        # Calculate the coarse graph's label weights: the fuzzy union of the
        # transition weights `W_pq / out_p` and `W_pq / out_q` for each edge
        # between parts `p` and `q` with summed weight `W_pq`. Also calculate
        # the coarse anchor: the mean of each part's members' anchors. (This is
        # a separate pass from the one above so that the threads' buffers are
        # freed before the label weights are allocated, lowering peak memory.)
        coarse_label_weights = numa_vector[float](level_threads)
        coarse_label_weights.resize(num_coarse_edges)
        coarse_anchor = numa_vector[float](level_threads)
        coarse_anchor.resize(2 * num_parts)
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            for part in range(thread_offsets[thread_index],
                              thread_offsets[thread_index + 1]):
                for edge in range(coarse_indptr[part],
                                  coarse_indptr[part + 1]):
                    transition_forward = \
                        coarse_summed[edge] / out_weights[part]
                    transition_backward = \
                        coarse_summed[edge] / out_weights[coarse_indices[edge]]
                    coarse_label_weights[edge] = min(max(
                        transition_forward + transition_backward -
                        transition_forward * transition_backward, <float> 0),
                        <float> 1)
                sum_x = 0
                sum_y = 0
                for member in range(part_indptr[part], part_indptr[part + 1]):
                    sum_x = sum_x + anchor[members[member], 0]
                    sum_y = sum_y + anchor[members[member], 1]
                coarse_anchor[2 * part] = sum_x / <float> (
                    part_indptr[part + 1] - part_indptr[part])
                coarse_anchor[2 * part + 1] = sum_y / <float> (
                    part_indptr[part + 1] - part_indptr[part])
    PyErr_CheckSignals()

    # Recursively initialize the coarse graph, with exponents of the curve
    # parameters closer to 1, a quarter as many parts, and √2 times as many
    # epochs
    coarse_layout = numa_vector[float](level_threads)
    coarse_layout.resize(2 * num_parts)
    coarse_positions = <float[:num_parts, :2]> coarse_layout.data()
    umap_init_level(
        <long long[:num_parts + 1]> coarse_indptr.data(),
        <unsigned[:num_coarse_edges]> coarse_indices.data(),
        <float[:num_coarse_edges]> coarse_label_weights.data(),
        coarse_summed, True, <float[:num_parts, :2]> coarse_anchor.data(),
        coarse_positions, pow(a, <float> 0.25), pow(b, <float> 0.25),
        depth + 1, num_parts / 4, <unsigned> (num_epochs * sqrt(<float> 2)),
        seed, chunk_size, num_threads)

    # Optimize the coarse graph's layout with a repulsion strength of 4, one
    # negative sample per sampled edge, and windows of half the coarse graph
    # (rounded like `np.round()`). The coarse anchor is no longer needed, so
    # use it as `umap_layout()`'s second buffer.
    window = num_parts / 2
    if num_parts % 2 == 1 and window % 2 == 1:
        window += 1
    umap_layout(<float[:2 * num_parts]> coarse_layout.data(),
                <float[:2 * num_parts]> coarse_anchor.data(),
                coarse_indptr, coarse_indices, coarse_label_weights,
                num_epochs, a, b, 4, <float> 0.5, 1, max(1, window),
                num_parts / 4 > 1024, level_seed, num_threads)
    if num_epochs & 1:
        coarse_positions = <float[:num_parts, :2]> coarse_anchor.data()

    # Place each node halfway between its part's position and the weighted
    # average of its neighbors' parts' positions, and sum each chunk of
    # `chunk_size` nodes' positions and anchors. Give each thread a contiguous
    # range of whole chunks with about the same number of edges, by rounding
    # the boundaries of edge-balanced ranges of nodes to the nearest chunk
    # boundary.
    num_chunks = (num_nodes + chunk_size - 1) / chunk_size
    chunk_sums.resize(4 * num_chunks)
    get_thread_offsets(indptr, thread_offsets.data(), level_threads)
    for thread_index in range(1, level_threads):
        thread_offsets[thread_index] = <unsigned> min(
            (thread_offsets[thread_index] +
             <unsigned long long> chunk_size / 2) / chunk_size,
            <unsigned long long> num_chunks)
    thread_offsets[level_threads] = num_chunks
    with nogil:
        with parallel(num_threads=level_threads):
            thread_index = threadid()
            for chunk in range(thread_offsets[thread_index],
                               thread_offsets[thread_index + 1]):
                sum_x = 0
                sum_y = 0
                anchor_sum_x = 0
                anchor_sum_y = 0
                for node in range(chunk * chunk_size,
                                  min((chunk + 1) * chunk_size, num_nodes)):
                    x = 0
                    y = 0
                    total_weight = 0
                    for edge in range(indptr[node], indptr[node + 1]):
                        # Prefetch the label of the neighbor 8 edges ahead
                        if edge + 8 < indptr[num_nodes]:
                            PREFETCH(&labels[indices[edge + 8]])
                        weight = label_weights[edge]
                        total_weight = total_weight + weight
                        part = labels[indices[edge]]
                        x = x + weight * coarse_positions[part, 0]
                        y = y + weight * coarse_positions[part, 1]
                    if total_weight > <float> 0:
                        x = x / total_weight
                        y = y / total_weight
                    part = labels[node]
                    x = <float> 0.5 * (x + coarse_positions[part, 0])
                    y = <float> 0.5 * (y + coarse_positions[part, 1])
                    result[node, 0] = x
                    result[node, 1] = y
                    sum_x = sum_x + x
                    sum_y = sum_y + y
                    anchor_sum_x = anchor_sum_x + anchor[node, 0]
                    anchor_sum_y = anchor_sum_y + anchor[node, 1]
                chunk_sums[4 * chunk] = sum_x
                chunk_sums[4 * chunk + 1] = sum_y
                chunk_sums[4 * chunk + 2] = anchor_sum_x
                chunk_sums[4 * chunk + 3] = anchor_sum_y
        mean_x = 0
        mean_y = 0
        anchor_mean_x = 0
        anchor_mean_y = 0
        for chunk in range(num_chunks):
            mean_x += chunk_sums[4 * chunk]
            mean_y += chunk_sums[4 * chunk + 1]
            anchor_mean_x += chunk_sums[4 * chunk + 2]
            anchor_mean_y += chunk_sums[4 * chunk + 3]
        mean_x /= num_nodes
        mean_y /= num_nodes
        anchor_mean_x /= num_nodes
        anchor_mean_y /= num_nodes

        # Center the positions and rotate them to best match `anchor`, via the
        # orthogonal Procrustes rotation, which in 2D has the closed form
        # `atan2(c10 - c01, c00 + c11)` in terms of the cross-covariance matrix
        # `c` between the centered positions and the centered anchor.
        # (Centering and rotating takes a separate pass from calculating `c`,
        # since the rotation depends on `c` summed over all nodes.)
        for chunk in prange(num_chunks, num_threads=level_threads):
            c00 = 0
            c01 = 0
            c10 = 0
            c11 = 0
            for node in range(chunk * chunk_size,
                              min((chunk + 1) * chunk_size, num_nodes)):
                x = result[node, 0] - mean_x
                y = result[node, 1] - mean_y
                c00 = c00 + x * (anchor[node, 0] - anchor_mean_x)
                c01 = c01 + x * (anchor[node, 1] - anchor_mean_y)
                c10 = c10 + y * (anchor[node, 0] - anchor_mean_x)
                c11 = c11 + y * (anchor[node, 1] - anchor_mean_y)
            chunk_sums[4 * chunk] = c00
            chunk_sums[4 * chunk + 1] = c01
            chunk_sums[4 * chunk + 2] = c10
            chunk_sums[4 * chunk + 3] = c11
        c00 = 0
        c01 = 0
        c10 = 0
        c11 = 0
        for chunk in range(num_chunks):
            c00 += chunk_sums[4 * chunk]
            c01 += chunk_sums[4 * chunk + 1]
            c10 += chunk_sums[4 * chunk + 2]
            c11 += chunk_sums[4 * chunk + 3]
        angle = atan2(c10 - c01, c00 + c11)
        cos_angle = cos(angle)
        sin_angle = sin(angle)
        for node in prange(num_nodes, num_threads=level_threads):
            x = result[node, 0] - mean_x
            y = result[node, 1] - mean_y
            result[node, 0] = x * cos_angle + y * sin_angle
            result[node, 1] = y * cos_angle - x * sin_angle


cdef float umap_balance_scale(const float[:, ::1] embedding,
                              const long long[::1] indptr,
                              const unsigned[::1] indices,
                              const float[::1] weights,
                              const float a,
                              const float b,
                              const float gamma,
                              const unsigned negative_sample_rate,
                              const unsigned negative_window,
                              const unsigned num_threads) noexcept nogil:
    # Solve for the global scale multiplier at which repulsive crowd pressure
    # balances attractive edge tension on `embedding`, as in umap-learn's
    # `balance_scale()`. Edge and windowed-negative sampling are split across
    # 16 fixed chunks/projections so the result is deterministic regardless of
    # thread count. Returns `-1` if no balance scale exists, so the caller can
    # fall back to the heuristic span.

    cdef unsigned window, span_samples, i, row, dimension, percentile, \
        quantile_low, quantile_high, num_edge_samples, balance_threads, \
        chunk, chunk_start, chunk_end, column, num_source_samples, pool_size, \
        window_pool, sources_per_direction, negatives_per_source, \
        projection_index, target_cell, bucket_index, fullest, gap, j, \
        temp_index, rank, source_cell, window_start, negative_index, \
        candidate_rank, num_grid, num_shifts, shift_index, \
        num_cells = embedding.shape[0], num_chunks = 16, \
        num_projections = 16, num_bins = 512
    cdef int min_shift, max_shift
    cdef long long edge, num_edges = indices.shape[0]
    cdef unsigned long long state, projection_state, span_state = srand(1)
    cdef bint use_window, under_pressure, has_positive = False, \
        previous_under_pressure = False
    cdef float negative_scale, not_self, quantile_position, quantile_value, \
        span, grow, chunk_edge_weight, chunk_max_distance, \
        chunk_min_distance, dx, dy, distance, weight, angle_offset, angle, \
        cos_angle, sin_angle, offset_pool, offset_rank, offset_negative, low, \
        high, projection_value, per_unit, chunk_negative_weight, row_weight, \
        shift, top, bottom, bin_width, inverse_scale, radius, radius_2b, \
        repulsion_argument, tension, pressure, previous_log_ratio, log_ratio, \
        fraction, total_edge_weight = 0, total_negative_weight = 0, \
        max_distance = 0, min_distance = FLT_MAX, previous_tension = 0, \
        previous_pressure = 0, \
        rate = (negative_sample_rate / <float> 1.5) * min(gamma, <float> 16), \
        attraction_scale = <float> 0.5 if num_cells <= 1024 else <float> 1
    cdef float* axis_values
    cdef float* projections
    cdef unsigned* pool
    cdef unsigned* buckets
    cdef unsigned* bucket_starts
    cdef unsigned* cursors
    cdef unsigned* order
    cdef uninitialized_vector[float] span_x, span_y, edge_distances, \
        edge_weights, negative_distances, negative_weights, projections_all, \
        pull_table, push_table
    cdef uninitialized_vector[unsigned] pool_all, buckets_all, starts_all, \
        cursors_all, order_all
    cdef float quantiles[2]
    cdef float spreads[2]
    cdef float chunk_edge_weights[16]
    cdef float chunk_negative_weights[16]
    cdef float chunk_max_distances[16]
    cdef float chunk_min_distances[16]
    cdef float projection_max_distances[16]
    cdef float projection_min_distances[16]
    cdef float edge_histogram[512]
    cdef float negative_histogram[512]

    if num_edges == 0:
        return -<float> 1
    window = min(num_cells, max(200, negative_window))
    use_window = num_cells > 1024 and window < num_cells
    if not use_window:
        window = num_cells
    negative_scale = \
        pow(window / <float> num_cells, <float> 0.75) if use_window else \
        <float> 1
    not_self = <float> 1 - <float> 1 / window

    # Measure the current 5th-95th percentile geometric-mean span on up to
    # 200,000 sampled rows to bound the searched scale range
    span_samples = min(num_cells, 200000)
    span_x.resize(span_samples)
    span_y.resize(span_samples)
    if num_cells <= 200000:
        for i in range(span_samples):
            span_x[i] = embedding[i, 0]
            span_y[i] = embedding[i, 1]
    else:
        for i in range(span_samples):
            row = randint(num_cells, &span_state)
            span_x[i] = embedding[row, 0]
            span_y[i] = embedding[row, 1]
    for dimension in range(2):
        axis_values = span_x.data() if dimension == 0 else span_y.data()
        for percentile in range(2):
            quantile_position = (span_samples - 1) * \
                (<float> 0.05 if percentile == 0 else <float> 0.95)
            quantile_low = <unsigned> quantile_position
            quantile_high = min(quantile_low + 1, span_samples - 1)
            nth_element(axis_values, axis_values + quantile_low,
                        axis_values + span_samples)
            quantile_value = axis_values[quantile_low]
            if quantile_high > quantile_low:
                nth_element(axis_values + quantile_low + 1,
                            axis_values + quantile_high,
                            axis_values + span_samples)
                quantile_value += (quantile_position - quantile_low) * \
                    (axis_values[quantile_high] - quantile_value)
            quantiles[percentile] = quantile_value
        spreads[dimension] = max(quantiles[1] - quantiles[0], <float> 0)
    span = sqrt(spreads[0] * spreads[1])
    if span <= <float> 0:
        return -<float> 1
    span_x.clear()
    span_y.clear()

    # Sample directed graph edges evenly across the CSR arrays in 16 fixed
    # chunks
    grow = min(max(num_cells / <float> 100000, <float> 1), <float> 4)
    num_edge_samples = <unsigned> (grow * <float> 64000)
    if <long long> num_edge_samples >= num_edges:
        num_edge_samples = <unsigned> num_edges
    edge_distances.resize(num_edge_samples)
    edge_weights.resize(num_edge_samples)
    balance_threads = min(num_threads, 16)
    for chunk in prange(num_chunks, num_threads=balance_threads):
        chunk_start = <unsigned> (<unsigned long long> chunk *
                                  num_edge_samples / num_chunks)
        chunk_end = <unsigned> (<unsigned long long> (chunk + 1) *
                                num_edge_samples / num_chunks)
        state = srand(1000 + chunk)
        chunk_edge_weight = 0
        chunk_max_distance = 0
        chunk_min_distance = FLT_MAX
        row = 0
        for i in range(chunk_start, chunk_end):
            if <long long> num_edge_samples >= num_edges:
                edge = <long long> i
            else:
                edge = (i * num_edges +
                        <long long> (random_uniform(&state) *
                                     <float> num_edges)) / num_edge_samples
                if edge >= num_edges:
                    edge = num_edges - 1
            if i == chunk_start:
                row = <unsigned> (
                    upper_bound(&indptr[0], &indptr[0] + num_cells + 1, edge) -
                    &indptr[0]) - 1
            else:
                while indptr[row + 1] <= edge:
                    row = row + 1
            column = indices[edge]
            dx = embedding[row, 0] - embedding[column, 0]
            dy = embedding[row, 1] - embedding[column, 1]
            distance = sqrt(dx * dx + dy * dy)
            weight = weights[edge]
            edge_distances[i] = distance
            edge_weights[i] = weight
            chunk_edge_weight = chunk_edge_weight + weight
            if distance > <float> 0:
                if distance > chunk_max_distance:
                    chunk_max_distance = distance
                if distance < chunk_min_distance:
                    chunk_min_distance = distance
        chunk_edge_weights[chunk] = chunk_edge_weight
        chunk_max_distances[chunk] = chunk_max_distance
        chunk_min_distances[chunk] = chunk_min_distance
    for chunk in range(num_chunks):
        total_edge_weight += chunk_edge_weights[chunk]
        if chunk_max_distances[chunk] > max_distance:
            max_distance = chunk_max_distances[chunk]
            has_positive = True
        if chunk_min_distances[chunk] < min_distance:
            min_distance = chunk_min_distances[chunk]
    if not has_positive or total_edge_weight <= <float> 0:
        return -<float> 1

    # Sample windowed negative distances across 16 evenly spaced projection
    # directions in parallel
    num_source_samples = <unsigned> (grow * <float> 8000)
    pool_size = min(num_cells, 8000)
    window_pool = min(
        pool_size,
        max(2, <unsigned> nearbyint(<float> window * pool_size / num_cells)))
    sources_per_direction = max(
        1, min(num_source_samples / num_projections, pool_size))
    negatives_per_source = max(1, min(4, window_pool - 1))
    negative_distances.resize(<unsigned long long> num_projections *
                              sources_per_direction * negatives_per_source)
    negative_weights.resize(<unsigned long long> num_projections *
                            sources_per_direction)
    pool_all.resize(<unsigned long long> num_projections * pool_size)
    projections_all.resize(<unsigned long long> num_projections * pool_size)
    buckets_all.resize(<unsigned long long> num_projections * pool_size)
    starts_all.resize(<unsigned long long> num_projections * (pool_size + 1))
    cursors_all.resize(<unsigned long long> num_projections * pool_size)
    order_all.resize(<unsigned long long> num_projections * pool_size)

    state = srand(2000)
    angle_offset = random_uniform(&state)
    for projection_index in prange(num_projections,
                                   num_threads=balance_threads):
        pool = pool_all.data() + \
            <unsigned long long> projection_index * pool_size
        projections = projections_all.data() + \
            <unsigned long long> projection_index * pool_size
        buckets = buckets_all.data() + \
            <unsigned long long> projection_index * pool_size
        bucket_starts = starts_all.data() + \
            <unsigned long long> projection_index * (pool_size + 1)
        cursors = cursors_all.data() + \
            <unsigned long long> projection_index * pool_size
        order = order_all.data() + \
            <unsigned long long> projection_index * pool_size
        projection_state = srand(3000 + projection_index)
        angle = (projection_index + angle_offset) * \
            (<float> M_PI / num_projections)
        cos_angle = cos(angle)
        sin_angle = sin(angle)
        offset_pool = random_uniform(&projection_state)
        offset_rank = random_uniform(&projection_state)
        offset_negative = random_uniform(&projection_state)
        low = FLT_MAX
        high = -FLT_MAX
        for i in range(pool_size):
            target_cell = min(
                <unsigned> ((<unsigned long long> i * num_cells +
                             <unsigned long long> (offset_pool * num_cells)) /
                            pool_size),
                num_cells - 1)
            pool[i] = target_cell
            projection_value = embedding[target_cell, 0] * cos_angle + \
                embedding[target_cell, 1] * sin_angle
            projections[i] = projection_value
            if projection_value < low:
                low = projection_value
            if projection_value > high:
                high = projection_value
        per_unit = pool_size / (high - low) if high > low else <float> 0
        fill(bucket_starts, bucket_starts + pool_size + 1, 0)
        for i in range(pool_size):
            bucket_index = min(
                <unsigned> max((projections[i] - low) * per_unit, <float> 0),
                pool_size - 1)
            buckets[i] = bucket_index
            bucket_starts[bucket_index + 1] += 1
        fullest = 0
        for i in range(pool_size):
            if bucket_starts[i + 1] > fullest:
                fullest = bucket_starts[i + 1]
            cursors[i] = bucket_starts[i]
            bucket_starts[i + 1] += bucket_starts[i]
        if fullest > max(8, window_pool / 16):
            for i in range(pool_size):
                order[i] = i
            gap = pool_size / 2
            while gap > 0:
                for i in range(gap, pool_size):
                    temp_index = order[i]
                    j = i
                    while j >= gap and \
                            projections[order[j - gap]] > \
                            projections[temp_index]:
                        order[j] = order[j - gap]
                        j = j - gap
                    order[j] = temp_index
                gap = gap / 2
        else:
            for i in range(pool_size):
                bucket_index = buckets[i]
                order[cursors[bucket_index]] = i
                cursors[bucket_index] += 1
        chunk_negative_weight = 0
        chunk_max_distance = 0
        chunk_min_distance = FLT_MAX
        for i in range(sources_per_direction):
            rank = min(
                <unsigned> ((i + offset_rank) * pool_size /
                            sources_per_direction),
                pool_size - 1)
            source_cell = pool[order[rank]]
            row_weight = 0
            for edge in range(indptr[source_cell], indptr[source_cell + 1]):
                row_weight = row_weight + weights[edge]
            negative_weights[projection_index * sources_per_direction + i] = \
                row_weight
            chunk_negative_weight = chunk_negative_weight + row_weight
            window_start = min(rank - min(rank, window_pool / 2),
                               pool_size - window_pool)
            shift = offset_negative + i * <float> 0.6180339887498949
            shift = shift - floor(shift)
            for negative_index in range(negatives_per_source):
                candidate_rank = window_start + min(
                    <unsigned> ((negative_index + shift) * window_pool /
                                negatives_per_source),
                    window_pool - 1)
                if candidate_rank == rank:
                    candidate_rank = rank + 1 \
                        if rank + 1 < window_start + window_pool else \
                        rank - 1
                target_cell = pool[order[candidate_rank]]
                dx = embedding[source_cell, 0] - embedding[target_cell, 0]
                dy = embedding[source_cell, 1] - embedding[target_cell, 1]
                distance = sqrt(dx * dx + dy * dy)
                negative_distances[
                    (projection_index * sources_per_direction + i) *
                    negatives_per_source + negative_index] = distance
                if distance > <float> 0:
                    if distance > chunk_max_distance:
                        chunk_max_distance = distance
                    if distance < chunk_min_distance:
                        chunk_min_distance = distance
        chunk_negative_weights[projection_index] = chunk_negative_weight
        projection_max_distances[projection_index] = chunk_max_distance
        projection_min_distances[projection_index] = chunk_min_distance
    for projection_index in range(num_projections):
        total_negative_weight += chunk_negative_weights[projection_index]
        if projection_max_distances[projection_index] > max_distance:
            max_distance = projection_max_distances[projection_index]
        if projection_min_distances[projection_index] < min_distance:
            min_distance = projection_min_distances[projection_index]
    if total_negative_weight <= <float> 0:
        return -<float> 1

    # Bin the sampled edge and negative distances in log space, then scan
    # scale shifts for the first crossing where edge tension overtakes crowd
    # pressure
    top = log(max_distance)
    bottom = max(log(min_distance), top - <float> 23)
    bin_width = max(top - bottom, <float> 1) / num_bins
    for i in range(num_bins):
        edge_histogram[i] = 0
        negative_histogram[i] = 0
    inverse_scale = <float> 1 / total_edge_weight
    for i in range(num_edge_samples):
        if edge_distances[i] > <float> 0:
            bucket_index = <unsigned> min(
                max(<int> ((log(edge_distances[i]) - bottom) / bin_width), 0),
                <int> num_bins - 1)
            edge_histogram[bucket_index] += edge_weights[i] * inverse_scale
    inverse_scale = not_self / (negatives_per_source * total_negative_weight)
    for i in range(num_projections * sources_per_direction):
        weight = negative_weights[i] * inverse_scale
        for negative_index in range(negatives_per_source):
            distance = negative_distances[
                i * negatives_per_source + negative_index]
            if distance > <float> 0:
                bucket_index = <unsigned> min(
                    max(<int> ((log(distance) - bottom) / bin_width), 0),
                    <int> num_bins - 1)
                negative_histogram[bucket_index] += weight

    min_shift = <int> floor(log(<float> 0.02 / span) / bin_width)
    max_shift = <int> ceil(log(<float> 5000 / span) / bin_width)
    if max_shift <= min_shift:
        return -<float> 1
    num_grid = num_bins + <unsigned> (max_shift - min_shift)
    pull_table.resize(num_grid)
    push_table.resize(num_grid)
    for i in range(num_grid):
        radius = exp(bottom + (i + <float> 0.5 + min_shift) * bin_width)
        radius_2b = pow(radius, <float> 2 * b)
        pull_table[i] = attraction_scale * (a * radius_2b) / \
            (<float> 1 + a * radius_2b)
        repulsion_argument = negative_scale * <float> 2 * b * radius / \
            ((<float> 0.001 + radius * radius) * (<float> 1 + a * radius_2b))
        push_table[i] = \
            rate * tanh(repulsion_argument) * radius / (<float> 2 * b)

    num_shifts = <unsigned> (max_shift - min_shift + 1)
    for shift_index in range(num_shifts):
        tension = 0
        pressure = 0
        for i in range(num_bins):
            tension += pull_table[shift_index + i] * edge_histogram[i]
            pressure += push_table[shift_index + i] * negative_histogram[i]
        under_pressure = tension < pressure
        if shift_index > 0 and previous_under_pressure and \
                tension >= pressure and tension > <float> 0:
            if previous_tension > <float> 0 and \
                    previous_pressure > <float> 0 and pressure > <float> 0:
                previous_log_ratio = \
                    log(previous_tension) - log(previous_pressure)
                log_ratio = log(tension) - log(pressure)
                fraction = previous_log_ratio / \
                    (previous_log_ratio - log_ratio)
            else:
                fraction = <float> 0.5
            return exp(
                (min_shift + <int> shift_index - 1 + fraction) * bin_width)
        previous_under_pressure = under_pressure
        previous_tension = tension
        previous_pressure = pressure
    return -<float> 1


def umap_curve_fit(const double spread, const double min_dist):
    # Fit UMAP's `a` and `b` like umap-learn, using Gauss-Newton in
    # `(log(a), 2 * b)` coordinates at `spread = 1` (skipping `x = 0`, where
    # curve and target are both 1) and rescaling `a` at the end
    cdef unsigned i, iteration
    cdef double x, alpha = 0, beta = 2, \
        relative_min_dist = min_dist / spread, curve, d_alpha, weight, \
        gradient, h_aa, h_ab, h_bb, g_a, g_b, determinant, step_alpha, \
        step_beta
    cdef double log_x[300]
    cdef double y[300]

    for i in range(1, 300):
        x = i * (<double> 3 / 299)
        log_x[i] = log(x)
        y[i] = 1 if x < relative_min_dist else exp(relative_min_dist - x)
    for iteration in range(100):
        h_aa = h_ab = h_bb = g_a = g_b = 0
        for i in range(1, 300):
            curve = 1 / (1 + exp(alpha + beta * log_x[i]))
            d_alpha = curve * (curve - 1)
            weight = d_alpha * d_alpha
            gradient = d_alpha * (curve - y[i])
            h_aa += weight
            h_ab += weight * log_x[i]
            h_bb += weight * log_x[i] * log_x[i]
            g_a += gradient
            g_b += gradient * log_x[i]
        determinant = h_aa * h_bb - h_ab * h_ab
        step_alpha = (h_ab * g_b - h_bb * g_a) / determinant
        step_beta = (h_ab * g_a - h_aa * g_b) / determinant
        alpha += step_alpha
        beta += step_beta
        if abs(step_alpha) <= 1e-15 * (1 + abs(alpha)) and \
                abs(step_beta) <= 1e-15 * (1 + abs(beta)):
            break
    return exp(alpha) * pow(spread, -beta), beta / 2


def umap(float[:, ::1] embedding,
         float[:, ::1] embedding_buffer,
         const float[:, ::1] PCs,
         const unsigned[:, ::1] neighbors,
         const float[:, ::1] distances,
         const unsigned num_iterations,
         const unsigned num_pruning_iterations,
         const float a,
         const float b,
         const float alpha,
         const float gamma,
         const unsigned negative_sample_rate,
         const unsigned negative_window,
         const long long seed,
         const unsigned chunk_size,
         str neighbors_key,
         unsigned num_threads):
    # `embedding` and `embedding_buffer` swap roles every iteration, so after
    # an odd number of iterations, the final embedding is in `embedding_buffer`
    cdef unsigned cell, num_cells = embedding.shape[0]
    cdef unsigned long long num_edges
    cdef bint too_large = False, self_neighbors = False
    cdef float min_x, max_x, min_y, max_y, scale_x, scale_y, mean_x, \
        mean_y, spread_x, spread_y, scale
    cdef str error_message
    cdef numa_vector[long long] indptr_buffer
    cdef numa_vector[unsigned] indices_buffer
    cdef numa_vector[float] weights_buffer
    cdef uninitialized_vector[unsigned long long] histograms_buffer
    cdef long long[::1] indptr
    cdef unsigned[::1] indices
    cdef float[::1] weights, anchor_flat
    cdef float[:, ::1] anchor
    cdef unsigned long long[::1] histograms

    num_threads = min(num_threads, num_cells)

    # Build the fuzzy simplicial set
    umap_fuzzy_graph(neighbors, distances, num_pruning_iterations,
                     indptr_buffer, indices_buffer, weights_buffer, too_large,
                     self_neighbors, num_threads)

    # If any nearest-neighbor indices were out of bounds or equal to the cell's
    # own index, raise an error
    if too_large:
        error_message = (
            f'some nearest-neighbor indices in obsm[{neighbors_key!r}] are '
            f'>= the total number of cells, {neighbors.shape[0]:,}. This may '
            f'happen if you subset this SingleCell dataset between '
            f'neighbors() and umap(); if so, make sure to run neighbors() '
            f'after, not before, subsetting.')
        raise ValueError(error_message)
    elif self_neighbors:
        error_message = (
            f'some nearest-neighbor indices in obsm[{neighbors_key!r}] '
            f'indicate that a cell is its own neighbor, i.e. '
            f'obsm[{neighbors_key!r}][i, j] == i for some i and j. This may '
            f'happen if you created obsm[{neighbors_key!r}] manually rather '
            f'than following the recommended approach of running '
            f'neighbors().')
        raise ValueError(error_message)
    num_edges = indices_buffer.size()
    indptr = <long long[:num_cells + 1]> indptr_buffer.data()
    indices = <unsigned[:num_edges]> indices_buffer.data()
    weights = <float[:num_edges]> weights_buffer.data()

    # Use the first two PCs, min-max scaled to [0, 10], as the anchor that
    # orients each level of the recursive initialization. `embedding_buffer` is
    # not needed until the final layout, so store the anchor in it.
    anchor = embedding_buffer
    anchor_flat = <float[:2 * num_cells]> &embedding_buffer[0, 0]
    with nogil:
        for cell in prange(num_cells, num_threads=num_threads):
            anchor[cell, 0] = PCs[cell, 0]
            anchor[cell, 1] = PCs[cell, 1]
        min_x, max_x = umap_projection_range(anchor_flat, 1, 0, num_threads)
        min_y, max_y = umap_projection_range(anchor_flat, 0, 1, num_threads)
        scale_x = <float> 10 / (max_x - min_x) if max_x > min_x else \
            <float> 10
        scale_y = <float> 10 / (max_y - min_y) if max_y > min_y else \
            <float> 10
        for cell in prange(num_cells, num_threads=num_threads):
            anchor[cell, 0] = (anchor[cell, 0] - min_x) * scale_x
            anchor[cell, 1] = (anchor[cell, 1] - min_y) * scale_y

    # Initialize recursively, starting with a quarter as many parts as cells
    # (but at least 1024), 50 epochs, and the curve parameters' fourth roots.
    # The graph's weights are still needed for the final layout, so do not free
    # them.
    umap_init_level(indptr, indices, weights, weights_buffer, False, anchor,
                    embedding, pow(a, <float> 0.25), pow(b, <float> 0.25), 1,
                    max(1024, num_cells / 4), 50, seed, chunk_size,
                    num_threads)

    # Center the initialization and rescale it to its force-balance scale, as
    # in umap-learn's `balance_scale()`, falling back to the heuristic target
    # spread `3 * log10(num_cells) * log2(gamma + 1)` if no balance scale
    # exists
    with nogil:
        mean_x, mean_y = umap_mean(embedding, chunk_size, num_threads)
        scale = umap_balance_scale(embedding, indptr, indices, weights, a, b,
                                   gamma, negative_sample_rate,
                                   negative_window, num_threads)
    if scale <= <float> 0:
        histograms_buffer.resize(<unsigned long long> num_threads * 2048)
        histograms = <unsigned long long[:num_threads * 2048]> \
            histograms_buffer.data()
        with nogil:
            spread_x, spread_y = umap_robust_spreads(embedding, histograms,
                                                     num_threads)
            scale = <float> 3 * log10(<float> num_cells) * \
                log2(gamma + <float> 1) / sqrt(spread_x * spread_y)
    for cell in prange(num_cells, num_threads=num_threads, nogil=True):
        embedding[cell, 0] = (embedding[cell, 0] - mean_x) * scale
        embedding[cell, 1] = (embedding[cell, 1] - mean_y) * scale

    # Optimize
    umap_layout(<float[:2 * num_cells]> &embedding[0, 0],
                <float[:2 * num_cells]> &embedding_buffer[0, 0],
                indptr_buffer, indices_buffer, weights_buffer,
                num_iterations, a, b, gamma, alpha, negative_sample_rate,
                negative_window, True, seed, num_threads)
