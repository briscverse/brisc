# Functions for embedding with PaCMAP, LocalMAP and UMAP

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.float cimport FLT_MAX
from libc.limits cimport UINT_MAX
from libc.math cimport M_PI
from libc.string cimport memcpy
from libcpp.algorithm cimport sort
from libcpp.cmath cimport cos, exp, log, log2, pow, sqrt
from libcpp.vector cimport vector
from .cyutils cimport PREFETCH, atomic_or, max_heap_replace_top, \
    max_heap_sort, numa_vector, randint, random_normal, random_uniform, \
    signed_integer, srand, uninitialized_vector, unsigned_, unsigned_long_long_


cdef inline void get_neighbor_pairs(const float[:, ::1] X,
                                    const unsigned[:, ::1] neighbors,
                                    const float[:, ::1] distances,
                                    unsigned[:, ::1] neighbor_pairs,
                                    float[::1] total_distances,
                                    const unsigned num_total_neighbors,
                                    unsigned num_threads,
                                    bint& too_large,
                                    bint& self_neighbors,
                                    const bint match_parallel):
    cdef unsigned i, j, k, neighbor, thread_index, \
        num_neighbors = neighbor_pairs.shape[1], num_PCs = X.shape[1]
    cdef unsigned long long num_cells = X.shape[0]
    cdef float worst_distance, scaled_distance
    cdef uninitialized_vector[float] scaled_distances_i_buffer
    cdef vector[uninitialized_vector[float]] thread_scaled_distances_i
    cdef float[::1] scaled_distances_i

    num_threads = min(num_threads, num_cells)
    if num_threads <= 1 and not match_parallel:
        # Calculate the total Euclidean distance from each cell to its 4th-,
        # 5th-, and 6th-nearest neighbors. (The original implementation uses
        # the average, but since we are just using this for ranking, avoiding
        # the division by 3 is fine.)
        for i in range(num_cells):
            total_distances[i] = (
                sqrt(distances[i, 3]) + sqrt(distances[i, 4]) +
                sqrt(distances[i, 5]))
            if total_distances[i] < <float> 3e-10:
                total_distances[i] = <float> 3e-10

        # Select the `num_neighbors` of each cell's `num_total_neighbors`
        # nearest neighbors with the lowest scaled distances. We define the
        # scaled distance between cells `i` and `j` as the squared Euclidean
        # distance from `i` to `j`, divided by
        # `average_distance[i] * average_distance[j]`. However, when ranking
        # cells by their scaled distance to cell `i`, we can ignore the
        # normalization by `average_distance[i]` since it is constant for all
        # neighbors `j`.
        scaled_distances_i_buffer.resize(num_neighbors)
        scaled_distances_i = \
            <float[:num_neighbors]> scaled_distances_i_buffer.data()
        for i in range(num_cells):
            for j in range(num_neighbors):
                scaled_distances_i[j] = FLT_MAX
            worst_distance = FLT_MAX
            for j in range(num_total_neighbors):
                neighbor = neighbors[i, j]
                if neighbor >= num_cells:
                    too_large = True
                    return
                elif neighbor == i:
                    self_neighbors = True
                    return
                scaled_distance = distances[i, j] / total_distances[neighbor]
                if scaled_distance < worst_distance:
                    max_heap_replace_top(&neighbor_pairs[i, 0],
                                         &scaled_distances_i[0],
                                         neighbor, scaled_distance,
                                         num_neighbors)
                    worst_distance = scaled_distances_i[0]

            # Sort the heap to get nearest neighbors in ascending order of
            # scaled distance
            max_heap_sort(&neighbor_pairs[i, 0], &scaled_distances_i[0],
                          num_neighbors)
    else:
        # Same as the single-threaded version, but use
        # `thread_scaled_distances_i` instead of `scaled_distances_i`. Also,
        # use hardware-level atomics to thread-safely flag out-of-bounds
        # neighbors.

        with nogil:
            for i in prange(num_cells, num_threads=num_threads):
                total_distances[i] = (
                    sqrt(distances[i, 3]) + sqrt(distances[i, 4]) +
                    sqrt(distances[i, 5]))
                if total_distances[i] < <float> 3e-10:
                    total_distances[i] = <float> 3e-10

            thread_scaled_distances_i.resize(num_threads)
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                thread_scaled_distances_i[thread_index].resize(num_neighbors)
                for i in prange(num_cells):
                    for j in range(num_neighbors):
                        thread_scaled_distances_i[thread_index][j] = FLT_MAX
                    worst_distance = FLT_MAX
                    for j in range(num_total_neighbors):
                        neighbor = neighbors[i, j]
                        if neighbor >= num_cells:
                            atomic_or(too_large, True)
                            return
                        elif neighbor == i:
                            atomic_or(self_neighbors, True)
                            return
                        scaled_distance = \
                            distances[i, j] / total_distances[neighbor]
                        if scaled_distance < worst_distance:
                            max_heap_replace_top(
                                &neighbor_pairs[i, 0],
                                thread_scaled_distances_i[thread_index].data(),
                                neighbor, scaled_distance, num_neighbors)
                            worst_distance = \
                                thread_scaled_distances_i[thread_index][0]
                    max_heap_sort(
                        &neighbor_pairs[i, 0],
                        thread_scaled_distances_i[thread_index].data(),
                        num_neighbors)


cdef inline void sample_mid_near_pairs(const float[:, ::1] X,
                                       unsigned[:, ::1] mid_near_pairs,
                                       const unsigned long long seed,
                                       const unsigned num_threads,
                                       const bint match_parallel):
    cdef unsigned i, j, k, l, sampled_k, closest_cell, second_closest_cell, \
        thread_index, n = X.shape[0], \
        num_mid_near_pairs = mid_near_pairs.shape[1], num_PCs = X.shape[1]
    cdef float difference, distance, smallest, second_smallest
    cdef unsigned long long state
    cdef uninitialized_vector[unsigned] sampled_buffer
    cdef vector[uninitialized_vector[unsigned]] thread_sampled
    cdef unsigned[::1] sampled

    if num_threads == 1 and not match_parallel:
        sampled_buffer.resize(6)
        sampled = <unsigned[:6]> sampled_buffer.data()
        for i in range(n):
            state = srand(seed + i)
            for j in range(num_mid_near_pairs):
                # Randomly sample 6 cells (which are not the
                # current cell) and select the 2nd-closest
                smallest = FLT_MAX
                second_smallest = FLT_MAX
                for k in range(6):
                    while True:
                        # Sample a random cell...
                        sampled_k = randint(n, &state)

                        # ...that is not this cell...
                        if sampled_k == i:
                            continue

                        # ...nor a previously sampled cell in this batch
                        for l in range(k):
                            if sampled_k == sampled[l]:
                                break
                        else:
                            # ...nor a previously finalized mid-near pair
                            for l in range(j):
                                if sampled_k == mid_near_pairs[i, l]:
                                    break
                            else:
                                sampled[k] = sampled_k
                                break
                for k in range(6):
                    sampled_k = sampled[k]
                    difference = X[i, 0] - X[sampled_k, 0]
                    distance = difference * difference
                    for l in range(1, num_PCs):
                        difference = X[i, l] - X[sampled_k, l]
                        distance += difference * difference
                    if distance < smallest:
                        second_smallest = smallest
                        second_closest_cell = closest_cell
                        smallest = distance
                        closest_cell = sampled_k
                    elif distance < second_smallest:
                        second_smallest = distance
                        second_closest_cell = sampled_k
                mid_near_pairs[i, j] = second_closest_cell
    else:
        thread_sampled.resize(num_threads)
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            thread_sampled[thread_index].resize(6)
            for i in prange(n):
                state = srand(seed + i)
                for j in range(num_mid_near_pairs):
                    smallest = FLT_MAX
                    second_smallest = FLT_MAX
                    for k in range(6):
                        while True:
                            sampled_k = randint(n, &state)
                            if sampled_k == i:
                                continue
                            for l in range(k):
                                if sampled_k == \
                                        thread_sampled[thread_index][l]:
                                    break
                            else:
                                for l in range(j):
                                    if sampled_k == mid_near_pairs[i, l]:
                                        break
                                else:
                                    thread_sampled[thread_index][k] = sampled_k
                                    break
                    for k in range(6):
                        sampled_k = thread_sampled[thread_index][k]
                        difference = X[i, 0] - X[sampled_k, 0]
                        distance = difference * difference
                        for l in range(1, num_PCs):
                            difference = X[i, l] - X[sampled_k, l]
                            distance = distance + difference * difference
                        if distance < smallest:
                            second_smallest = smallest
                            second_closest_cell = closest_cell
                            smallest = distance
                            closest_cell = sampled_k
                        elif distance < second_smallest:
                            second_smallest = distance
                            second_closest_cell = sampled_k
                    mid_near_pairs[i, j] = second_closest_cell


cdef inline void sample_further_pairs(
        const float[:, ::1] X,
        const unsigned[:, ::1] neighbor_pairs,
        unsigned[:, ::1] further_pairs,
        const unsigned long long seed,
        const unsigned num_threads,
        const bint match_parallel) noexcept nogil:
    cdef unsigned i, j, k, further_pair_index, n = X.shape[0], \
        num_further_pairs = further_pairs.shape[1], \
        num_neighbors = neighbor_pairs.shape[1]
    cdef unsigned long long state

    if num_threads == 1 and not match_parallel:
        for i in range(n):
            state = srand(seed + i)
            for j in range(num_further_pairs):
                while True:
                    # Sample a random cell...
                    further_pair_index = randint(n, &state)

                    # ...that is not this cell...
                    if further_pair_index == i:
                        continue

                    # ...nor one of its nearest neighbors...
                    for k in range(num_neighbors):
                        if further_pair_index == neighbor_pairs[i, k]:
                            break
                    else:
                        # ...nor a previously sampled cell
                        for k in range(j):
                            if further_pair_index == further_pairs[i, k]:
                                break
                        else:
                            # Sampling successful - assign the further pair
                            further_pairs[i, j] = further_pair_index
                            break
    else:
        for i in prange(n, nogil=True, num_threads=num_threads):
            state = srand(seed + i)
            for j in range(num_further_pairs):
                while True:
                    further_pair_index = randint(n, &state)
                    if further_pair_index == i:
                        continue
                    for k in range(num_neighbors):
                        if further_pair_index == neighbor_pairs[i, k]:
                            break
                    else:
                        for k in range(j):
                            if further_pair_index == further_pairs[i, k]:
                                break
                        else:
                            further_pairs[i, j] = further_pair_index
                            break


cdef inline void sample_further_pairs_nearby(
        const float[:, ::1] embedding,
        const unsigned[:, ::1] neighbor_pairs,
        unsigned[:, ::1] further_pairs,
        const unsigned long long seed,
        const float max_distance_squared,
        const unsigned num_threads) noexcept nogil:
    cdef unsigned i, j, k, count, further_pair_index, n = embedding.shape[0], \
        num_further_pairs = further_pairs.shape[1], \
        num_neighbors = neighbor_pairs.shape[1]
    cdef unsigned long long state, lookahead_state
    cdef float dx, dy

    # Use a parallel loop even when single-threaded, to ensure identical
    # results regardless of the number of threads
    for i in prange(n, nogil=True, num_threads=num_threads):
        state = srand(seed + i)

        # Draw candidates 16 ahead of `state` to prefetch their positions
        lookahead_state = state
        for k in range(16):
            PREFETCH(&embedding[randint(n, &lookahead_state), 0])

        for j in range(num_further_pairs):
            # Give up after 100 trials, and keep the further pair as-is;
            # this corrects the original implementation's logic by counting
            # all types of failures towards the 100 trials, including ones
            # where the candidate further pair is too far away
            for count in range(100):
                # Sample a random cell...
                further_pair_index = randint(n, &state)
                PREFETCH(&embedding[randint(n, &lookahead_state), 0])

                # ...that is not this cell...
                if further_pair_index == i:
                    continue

                # ...nor farther than `max_distance` away (in embedding
                # space), the most common reason for rejection...
                dx = embedding[i, 0] - embedding[further_pair_index, 0]
                dy = embedding[i, 1] - embedding[further_pair_index, 1]
                if dx * dx + dy * dy > max_distance_squared:
                    continue

                # ...nor one of its nearest neighbors...
                for k in range(num_neighbors):
                    if further_pair_index == neighbor_pairs[i, k]:
                        break
                else:
                    # ...nor a previously sampled cell
                    for k in range(j):
                        if further_pair_index == further_pairs[i, k]:
                            break
                    else:
                        # Sampling successful - assign the further pair
                        further_pairs[i, j] = further_pair_index
                        break


cdef inline void reformat_for_parallel(
        const unsigned[:, ::1] pairs,
        unsigned[::1] pair_indices,
        unsigned long long[::1] pair_indptr,
        const unsigned num_threads) noexcept nogil:
    cdef unsigned i, j, k, t, r, own, num_pairs_per_cell = pairs.shape[1]
    cdef unsigned long long index, p, start, end, chunk_size, total, \
        num_cells = pairs.shape[0], stride = num_threads + 16
    cdef numa_vector[unsigned long long] dest_indices
    cdef numa_vector[unsigned] bucket_sources, bucket_targets
    cdef uninitialized_vector[unsigned long long] cursors, range_offsets
    dest_indices = numa_vector[unsigned_long_long_](num_threads)
    dest_indices.resize(num_cells)

    # Each pair (i, j) appears in two cells' lists: i's, as part of
    # `pairs[i]`, and j's, as a "reverse" pair. Each cell's list contains
    # its pairs in the order they would be appended by going through `pairs`
    # in order and appending j to i's list and i to j's list. This assumes no
    # self-neighbors (checked earlier in `get_neighbor_pairs()`).

    if num_threads == 1:
        # Count how many pairs each cell is in, cumsum the counts in
        # `pair_indptr`, then go through `pairs` in order
        pair_indptr[0] = 0
        pair_indptr[1:] = num_pairs_per_cell
        for i in range(num_cells):
            for k in range(num_pairs_per_cell):
                pair_indptr[pairs[i, k] + 1] += 1
        for i in range(2, pair_indptr.shape[0]):
            pair_indptr[i] += pair_indptr[i - 1]
        memcpy(dest_indices.data(), &pair_indptr[0],
               num_cells * sizeof(unsigned long long))
        for i in range(num_cells):
            for k in range(num_pairs_per_cell):
                j = pairs[i, k]
                pair_indices[dest_indices[i]] = j
                pair_indices[dest_indices[j]] = i
                dest_indices[i] += 1
                dest_indices[j] += 1
        return

    # Perform first-touch NUMA page allocation for the outputs
    for index in prange(pair_indices.shape[0], num_threads=num_threads):
        pair_indices[index] = 0
    for index in prange(pair_indptr.shape[0], num_threads=num_threads):
        pair_indptr[index] = 0

    # Split the cells into `num_threads` contiguous ranges of `chunk_size`
    # cells. Bucket the reverse pairs by the range containing j, keeping them
    # in order of i: count the pairs going from each range of i's to each
    # range of j's, then lay out the buckets for each range of j's
    # consecutively, ordered by range of i.
    bucket_sources = numa_vector[unsigned_](num_threads)
    bucket_sources.resize(num_cells * num_pairs_per_cell)
    bucket_targets = numa_vector[unsigned_](num_threads)
    bucket_targets.resize(num_cells * num_pairs_per_cell)
    cursors.resize(num_threads * stride)
    range_offsets.resize(num_threads + 1)
    chunk_size = (num_cells + num_threads - 1) / num_threads
    for t in prange(num_threads, num_threads=num_threads):
        for r in range(num_threads):
            cursors[t * stride + r] = 0
        start = min(t * chunk_size, num_cells)
        end = min(start + chunk_size, num_cells)
        for i in range(start, end):
            for k in range(num_pairs_per_cell):
                r = pairs[i, k] / chunk_size
                cursors[t * stride + r] += 1
    total = 0
    for r in range(num_threads):
        range_offsets[r] = total
        for t in range(num_threads):
            p = cursors[t * stride + r]
            cursors[t * stride + r] = total
            total += p
    range_offsets[num_threads] = total
    for t in prange(num_threads, num_threads=num_threads):
        start = min(t * chunk_size, num_cells)
        end = min(start + chunk_size, num_cells)
        for i in range(start, end):
            for k in range(num_pairs_per_cell):
                j = pairs[i, k]
                r = j / chunk_size
                p = cursors[t * stride + r]
                cursors[t * stride + r] = p + 1
                bucket_sources[p] = i
                bucket_targets[p] = j

    # Count how many pairs each cell is in (`pairs.shape[1]` as the i, plus
    # its reverse pairs), then cumsum the counts in `pair_indptr`
    pair_indptr[0] = 0
    for r in prange(num_threads, num_threads=num_threads):
        start = min(r * chunk_size, num_cells)
        end = min(start + chunk_size, num_cells)
        for i in range(start, end):
            pair_indptr[i + 1] = num_pairs_per_cell
        for p in range(range_offsets[r], range_offsets[r + 1]):
            pair_indptr[bucket_targets[p] + 1] += 1
    for i in range(2, pair_indptr.shape[0]):
        pair_indptr[i] += pair_indptr[i - 1]

    # Fill in each cell's list: each range goes through its reverse pairs in
    # order of i, and appends each of its cells' own pairs, `pairs[own]`,
    # just before the first reverse pair with i >= own
    for r in prange(num_threads, num_threads=num_threads):
        start = min(r * chunk_size, num_cells)
        end = min(start + chunk_size, num_cells)
        for i in range(start, end):
            dest_indices[i] = pair_indptr[i]
        own = start
        for p in range(range_offsets[r], range_offsets[r + 1]):
            i = bucket_sources[p]
            while own < end and own <= i:
                for k in range(num_pairs_per_cell):
                    pair_indices[dest_indices[own]] = pairs[own, k]
                    dest_indices[own] += 1
                own = own + 1
            j = bucket_targets[p]
            pair_indices[dest_indices[j]] = i
            dest_indices[j] += 1
        while own < end:
            for k in range(num_pairs_per_cell):
                pair_indices[dest_indices[own]] = pairs[own, k]
                dest_indices[own] += 1
            own = own + 1


cdef inline void get_gradients_fast(const float[:, ::1] embedding,
                                    const unsigned[:, ::1] neighbor_pairs,
                                    const unsigned[:, ::1] mid_near_pairs,
                                    const unsigned[:, ::1] further_pairs,
                                    const float w_neighbors,
                                    const float w_mid_near,
                                    float[:, ::1] gradients):
    cdef unsigned i, j, num_neighbors = neighbor_pairs.shape[1], \
        num_mid_near_pairs = mid_near_pairs.shape[1], \
        num_further_pairs = further_pairs.shape[1]
    cdef unsigned long long num_cells = neighbor_pairs.shape[0]
    cdef float embedding_i0, embedding_i1, gradients_i0, gradients_i1, \
        embedding_ij_0, embedding_ij_1, distance_ij, w
    cdef const unsigned[::1] neighbor_pairs_flat = \
        <unsigned[:num_cells * num_neighbors]> &neighbor_pairs[0, 0]
    cdef const unsigned[::1] mid_near_pairs_flat = \
        <unsigned[:num_cells * num_mid_near_pairs]> &mid_near_pairs[0, 0]
    cdef const unsigned[::1] further_pairs_flat = \
        <unsigned[:num_cells * num_further_pairs]> &further_pairs[0, 0]
    cdef unsigned long long index

    gradients[:] = 0
    for i in range(num_cells):
        embedding_i0 = embedding[i, 0]
        embedding_i1 = embedding[i, 1]
        gradients_i0 = 0
        gradients_i1 = 0

        # Nearest-neighbor pairs
        for index in range(<unsigned long long> i * num_neighbors,
                           <unsigned long long> (i + 1) * num_neighbors):
            if index + 8 < num_cells * num_neighbors:
                PREFETCH(&embedding[neighbor_pairs_flat[index + 8], 0])
                PREFETCH(&gradients[neighbor_pairs_flat[index + 8], 0])
            j = neighbor_pairs_flat[index]
            embedding_ij_0 = embedding_i0 - embedding[j, 0]
            embedding_ij_1 = embedding_i1 - embedding[j, 1]
            distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
                embedding_ij_1 * embedding_ij_1
            w = w_neighbors * (<float> 20 /
                ((<float> 10 + distance_ij) * (<float> 10 + distance_ij)))
            gradients_i0 += w * embedding_ij_0
            gradients[j, 0] -= w * embedding_ij_0
            gradients_i1 += w * embedding_ij_1
            gradients[j, 1] -= w * embedding_ij_1

        # Mid-near pairs (skipped in phase 3, where their weight is 0)
        if w_mid_near:
            for index in range(
                    <unsigned long long> i * num_mid_near_pairs,
                    <unsigned long long> (i + 1) * num_mid_near_pairs):
                if index + 8 < num_cells * num_mid_near_pairs:
                    PREFETCH(&embedding[mid_near_pairs_flat[index + 8], 0])
                    PREFETCH(&gradients[mid_near_pairs_flat[index + 8], 0])
                j = mid_near_pairs_flat[index]
                embedding_ij_0 = embedding_i0 - embedding[j, 0]
                embedding_ij_1 = embedding_i1 - embedding[j, 1]
                distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
                    embedding_ij_1 * embedding_ij_1
                w = w_mid_near * (<float> 20000 / (
                    (<float> 10000 + distance_ij) *
                    (<float> 10000 + distance_ij)))
                gradients_i0 += w * embedding_ij_0
                gradients[j, 0] -= w * embedding_ij_0
                gradients_i1 += w * embedding_ij_1
                gradients[j, 1] -= w * embedding_ij_1

        # Further pairs
        for index in range(<unsigned long long> i * num_further_pairs,
                           <unsigned long long> (i + 1) * num_further_pairs):
            if index + 8 < num_cells * num_further_pairs:
                PREFETCH(&embedding[further_pairs_flat[index + 8], 0])
                PREFETCH(&gradients[further_pairs_flat[index + 8], 0])
            j = further_pairs_flat[index]
            embedding_ij_0 = embedding_i0 - embedding[j, 0]
            embedding_ij_1 = embedding_i1 - embedding[j, 1]
            distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
                embedding_ij_1 * embedding_ij_1
            w = <float> 2 / \
                ((<float> 1 + distance_ij) * (<float> 1 + distance_ij))
            gradients_i0 -= w * embedding_ij_0
            gradients[j, 0] += w * embedding_ij_0
            gradients_i1 -= w * embedding_ij_1
            gradients[j, 1] += w * embedding_ij_1

        gradients[i, 0] += gradients_i0
        gradients[i, 1] += gradients_i1


cdef inline void get_scaled_gradients_fast(
        const float[:, ::1] embedding,
        const unsigned[:, ::1] neighbor_pairs,
        const unsigned[:, ::1] further_pairs,
        const float half_max_distance,
        float[:, ::1] gradients):
    # LocalMAP's phase-3 gradients, where `w_neighbors` is 1 and `w_mid_near`
    # is 0 (so mid-near pairs are skipped), and nearest-neighbor forces are
    # scaled by `half_max_distance / sqrt(distance_ij)`
    cdef unsigned i, j, num_neighbors = neighbor_pairs.shape[1], \
        num_further_pairs = further_pairs.shape[1]
    cdef unsigned long long num_cells = neighbor_pairs.shape[0]
    cdef float embedding_i0, embedding_i1, gradients_i0, gradients_i1, \
        embedding_ij_0, embedding_ij_1, distance_ij, w
    cdef const unsigned[::1] neighbor_pairs_flat = \
        <unsigned[:num_cells * num_neighbors]> &neighbor_pairs[0, 0]
    cdef const unsigned[::1] further_pairs_flat = \
        <unsigned[:num_cells * num_further_pairs]> &further_pairs[0, 0]
    cdef unsigned long long index

    gradients[:] = 0
    for i in range(num_cells):
        embedding_i0 = embedding[i, 0]
        embedding_i1 = embedding[i, 1]
        gradients_i0 = 0
        gradients_i1 = 0

        # Nearest-neighbor pairs
        for index in range(<unsigned long long> i * num_neighbors,
                           <unsigned long long> (i + 1) * num_neighbors):
            if index + 8 < num_cells * num_neighbors:
                PREFETCH(&embedding[neighbor_pairs_flat[index + 8], 0])
                PREFETCH(&gradients[neighbor_pairs_flat[index + 8], 0])
            j = neighbor_pairs_flat[index]
            embedding_ij_0 = embedding_i0 - embedding[j, 0]
            embedding_ij_1 = embedding_i1 - embedding[j, 1]
            distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
                embedding_ij_1 * embedding_ij_1
            w = <float> 20 / ((<float> 10 + distance_ij) *
                              (<float> 10 + distance_ij))
            w *= half_max_distance / sqrt(distance_ij)
            gradients_i0 += w * embedding_ij_0
            gradients[j, 0] -= w * embedding_ij_0
            gradients_i1 += w * embedding_ij_1
            gradients[j, 1] -= w * embedding_ij_1

        # Further pairs
        for index in range(<unsigned long long> i * num_further_pairs,
                           <unsigned long long> (i + 1) * num_further_pairs):
            if index + 8 < num_cells * num_further_pairs:
                PREFETCH(&embedding[further_pairs_flat[index + 8], 0])
                PREFETCH(&gradients[further_pairs_flat[index + 8], 0])
            j = further_pairs_flat[index]
            embedding_ij_0 = embedding_i0 - embedding[j, 0]
            embedding_ij_1 = embedding_i1 - embedding[j, 1]
            distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
                embedding_ij_1 * embedding_ij_1
            w = <float> 2 / \
                ((<float> 1 + distance_ij) * (<float> 1 + distance_ij))
            gradients_i0 -= w * embedding_ij_0
            gradients[j, 0] += w * embedding_ij_0
            gradients_i1 -= w * embedding_ij_1
            gradients[j, 1] += w * embedding_ij_1

        gradients[i, 0] += gradients_i0
        gradients[i, 1] += gradients_i1


cdef inline (float, float) get_gradient(
        const float[:, ::1] embedding,
        const unsigned[::1] neighbor_pair_indices,
        const unsigned long long[::1] neighbor_pair_indptr,
        const unsigned[::1] mid_near_pair_indices,
        const unsigned long long[::1] mid_near_pair_indptr,
        const unsigned[::1] further_pair_indices,
        const unsigned long long[::1] further_pair_indptr,
        const float w_neighbors,
        const float w_mid_near,
        const unsigned i) noexcept nogil:
    cdef unsigned j
    cdef unsigned long long k
    cdef float embedding_ij_0, embedding_ij_1, distance_ij, w, \
        embedding_i0 = embedding[i, 0], embedding_i1 = embedding[i, 1], \
        gradient_i0 = 0, gradient_i1 = 0

    # Nearest-neighbor pairs
    for k in range(neighbor_pair_indptr[i],
                   neighbor_pair_indptr[i + 1]):
        if k + 8 < <unsigned long long> neighbor_pair_indices.shape[0]:
            PREFETCH(&embedding[neighbor_pair_indices[k + 8], 0])
        j = neighbor_pair_indices[k]
        embedding_ij_0 = embedding_i0 - embedding[j, 0]
        embedding_ij_1 = embedding_i1 - embedding[j, 1]
        distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
            embedding_ij_1 * embedding_ij_1
        w = w_neighbors * (<float> 20 /
            ((<float> 10 + distance_ij) * (<float> 10 + distance_ij)))
        gradient_i0 = gradient_i0 + w * embedding_ij_0
        gradient_i1 = gradient_i1 + w * embedding_ij_1

    # Mid-near pairs (skipped in phase 3, where their weight is 0)
    if w_mid_near:
        for k in range(mid_near_pair_indptr[i],
                       mid_near_pair_indptr[i + 1]):
            if k + 8 < <unsigned long long> mid_near_pair_indices.shape[0]:
                PREFETCH(&embedding[mid_near_pair_indices[k + 8], 0])
            j = mid_near_pair_indices[k]
            embedding_ij_0 = embedding_i0 - embedding[j, 0]
            embedding_ij_1 = embedding_i1 - embedding[j, 1]
            distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
                embedding_ij_1 * embedding_ij_1
            w = w_mid_near * (<float> 20000 / ((<float> 10000 + distance_ij) *
                                               (<float> 10000 + distance_ij)))
            gradient_i0 = gradient_i0 + w * embedding_ij_0
            gradient_i1 = gradient_i1 + w * embedding_ij_1

    # Further pairs
    for k in range(further_pair_indptr[i],
                   further_pair_indptr[i + 1]):
        if k + 8 < <unsigned long long> further_pair_indices.shape[0]:
            PREFETCH(&embedding[further_pair_indices[k + 8], 0])
        j = further_pair_indices[k]
        embedding_ij_0 = embedding_i0 - embedding[j, 0]
        embedding_ij_1 = embedding_i1 - embedding[j, 1]
        distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
            embedding_ij_1 * embedding_ij_1
        w = <float> 2 / ((<float> 1 + distance_ij) * (<float> 1 + distance_ij))
        gradient_i0 = gradient_i0 - w * embedding_ij_0
        gradient_i1 = gradient_i1 - w * embedding_ij_1

    return gradient_i0, gradient_i1


cdef inline void update_embedding_parallel(
        const float[:, ::1] embedding,
        const unsigned[::1] neighbor_pair_indices,
        const unsigned long long[::1] neighbor_pair_indptr,
        const unsigned[::1] mid_near_pair_indices,
        const unsigned long long[::1] mid_near_pair_indptr,
        const unsigned[::1] further_pair_indices,
        const unsigned long long[::1] further_pair_indptr,
        const float w_neighbors,
        const float w_mid_near,
        float[:, ::1] new_embedding,
        float[:, ::1] momentum,
        float[:, ::1] velocity,
        const float beta1,
        const float beta2,
        float learning_rate,
        const unsigned iteration,
        const unsigned num_threads) noexcept nogil:
    # Calculate each cell's gradient from `embedding` and immediately apply
    # it via the Adam optimizer, writing the cell's new position to
    # `new_embedding`, since other cells' gradients need its old position
    cdef unsigned i
    cdef unsigned long long num_cells = embedding.shape[0]
    cdef float gradient_0, gradient_1
    learning_rate *= sqrt(<float> 1 - pow(beta2, <float> (iteration + 1))) / \
        (<float> 1 - pow(beta1, <float> (iteration + 1)))
    for i in prange(num_cells, num_threads=num_threads):
        gradient_0, gradient_1 = get_gradient(
            embedding, neighbor_pair_indices, neighbor_pair_indptr,
            mid_near_pair_indices, mid_near_pair_indptr, further_pair_indices,
            further_pair_indptr, w_neighbors, w_mid_near, i)
        new_embedding[i, 0] = embedding[i, 0]
        new_embedding[i, 1] = embedding[i, 1]
        update_cell_embedding_adam(new_embedding[i, 0], gradient_0,
                                   momentum[i, 0], velocity[i, 0], num_cells,
                                   beta1, beta2, learning_rate)
        update_cell_embedding_adam(new_embedding[i, 1], gradient_1,
                                   momentum[i, 1], velocity[i, 1], num_cells,
                                   beta1, beta2, learning_rate)


cdef inline (float, float) get_scaled_gradient(
        const float[:, ::1] embedding,
        const unsigned[::1] neighbor_pair_indices,
        const unsigned long long[::1] neighbor_pair_indptr,
        const unsigned[::1] further_pair_indices,
        const unsigned long long[::1] further_pair_indptr,
        const float half_max_distance,
        const unsigned i) noexcept nogil:
    # LocalMAP's phase-3 gradients, where `w_neighbors` is 1 and `w_mid_near`
    # is 0 (so mid-near pairs are skipped), and nearest-neighbor forces are
    # scaled by `half_max_distance / sqrt(distance_ij)`
    cdef unsigned j
    cdef unsigned long long k
    cdef float embedding_ij_0, embedding_ij_1, distance_ij, w, \
        embedding_i0 = embedding[i, 0], embedding_i1 = embedding[i, 1], \
        gradient_i0 = 0, gradient_i1 = 0

    # Nearest-neighbor pairs
    for k in range(neighbor_pair_indptr[i],
                   neighbor_pair_indptr[i + 1]):
        if k + 8 < <unsigned long long> neighbor_pair_indices.shape[0]:
            PREFETCH(&embedding[neighbor_pair_indices[k + 8], 0])
        j = neighbor_pair_indices[k]
        embedding_ij_0 = embedding_i0 - embedding[j, 0]
        embedding_ij_1 = embedding_i1 - embedding[j, 1]
        distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
            embedding_ij_1 * embedding_ij_1
        w = <float> 20 / ((<float> 10 + distance_ij) *
                          (<float> 10 + distance_ij))
        w *= half_max_distance / sqrt(distance_ij)
        gradient_i0 = gradient_i0 + w * embedding_ij_0
        gradient_i1 = gradient_i1 + w * embedding_ij_1

    # Further pairs
    for k in range(further_pair_indptr[i],
                   further_pair_indptr[i + 1]):
        if k + 8 < <unsigned long long> further_pair_indices.shape[0]:
            PREFETCH(&embedding[further_pair_indices[k + 8], 0])
        j = further_pair_indices[k]
        embedding_ij_0 = embedding_i0 - embedding[j, 0]
        embedding_ij_1 = embedding_i1 - embedding[j, 1]
        distance_ij = <float> 1 + embedding_ij_0 * embedding_ij_0 + \
            embedding_ij_1 * embedding_ij_1
        w = <float> 2 / ((<float> 1 + distance_ij) * (<float> 1 + distance_ij))
        gradient_i0 = gradient_i0 - w * embedding_ij_0
        gradient_i1 = gradient_i1 - w * embedding_ij_1

    return gradient_i0, gradient_i1


cdef inline void update_embedding_scaled_parallel(
        const float[:, ::1] embedding,
        const unsigned[::1] neighbor_pair_indices,
        const unsigned long long[::1] neighbor_pair_indptr,
        const unsigned[::1] further_pair_indices,
        const unsigned long long[::1] further_pair_indptr,
        const float half_max_distance,
        float[:, ::1] new_embedding,
        float[:, ::1] momentum,
        float[:, ::1] velocity,
        const float beta1,
        const float beta2,
        float learning_rate,
        const unsigned iteration,
        const unsigned num_threads) noexcept nogil:
    # Like `update_embedding_parallel()`, but with LocalMAP's phase-3
    # gradients
    cdef unsigned i
    cdef unsigned long long num_cells = embedding.shape[0]
    cdef float gradient_0, gradient_1
    learning_rate *= sqrt(<float> 1 - pow(beta2, <float> (iteration + 1))) / \
        (<float> 1 - pow(beta1, <float> (iteration + 1)))
    for i in prange(num_cells, num_threads=num_threads):
        gradient_0, gradient_1 = get_scaled_gradient(
            embedding, neighbor_pair_indices, neighbor_pair_indptr,
            further_pair_indices, further_pair_indptr, half_max_distance, i)
        new_embedding[i, 0] = embedding[i, 0]
        new_embedding[i, 1] = embedding[i, 1]
        update_cell_embedding_adam(new_embedding[i, 0], gradient_0,
                                   momentum[i, 0], velocity[i, 0], num_cells,
                                   beta1, beta2, learning_rate)
        update_cell_embedding_adam(new_embedding[i, 1], gradient_1,
                                   momentum[i, 1], velocity[i, 1], num_cells,
                                   beta1, beta2, learning_rate)


cdef inline void update_cell_embedding_adam(
        float& embedding,
        const float gradient,
        float& momentum,
        float& velocity,
        const unsigned long long num_cells,
        const float beta1,
        const float beta2,
        const float learning_rate) noexcept nogil:
    momentum += (<float> 1 - beta1) * (gradient - momentum)
    velocity += (<float> 1 - beta2) * (gradient * gradient - velocity)
    embedding -= learning_rate * momentum / (sqrt(velocity) + <float> 1e-7)


cdef inline void update_embedding_adam(
        float[:, ::1] embedding,
        const float[:, ::1] gradients,
        float[:, ::1] momentum,
        float[:, ::1] velocity,
        const unsigned long long num_cells,
        const float beta1,
        const float beta2,
        float learning_rate,
        const unsigned iteration):
    cdef unsigned i
    learning_rate *= sqrt(<float> 1 - pow(beta2, <float> (iteration + 1))) / \
        (<float> 1 - pow(beta1, <float> (iteration + 1)))
    for i in range(num_cells):
        update_cell_embedding_adam(embedding[i, 0], gradients[i, 0],
                                   momentum[i, 0], velocity[i, 0], num_cells,
                                   beta1, beta2, learning_rate)
        update_cell_embedding_adam(embedding[i, 1], gradients[i, 1],
                                   momentum[i, 1], velocity[i, 1], num_cells,
                                   beta1, beta2, learning_rate)


cdef inline void pacmap_serial_fast(const float[:, ::1] PCs,
                                    float[:, ::1] embedding,
                                    float[:, ::1] momentum,
                                    float[:, ::1] velocity,
                                    float[:, ::1] gradients,
                                    const unsigned[:, ::1] neighbor_pairs,
                                    const unsigned[:, ::1] mid_near_pairs,
                                    unsigned[:, ::1] further_pairs,
                                    const unsigned num_phase_1_iterations,
                                    const unsigned num_phase_2_iterations,
                                    const unsigned num_phase_3_iterations,
                                    const float learning_rate):
    cdef unsigned i, iteration, num_iterations = num_phase_1_iterations + \
        num_phase_2_iterations + num_phase_3_iterations, \
        w_mid_near_init = 1000
    cdef unsigned long long num_cells = PCs.shape[0]
    cdef float iteration_fraction, w_mid_near, w_neighbors, \
        beta1 = <float> 0.9, beta2 = <float> 0.999

    # Initialize the embedding, momentum and velocity
    for i in range(num_cells):
        embedding[i, 0] = <float> 0.01 * PCs[i, 0]
        embedding[i, 1] = <float> 0.01 * PCs[i, 1]
    momentum[:] = 0
    velocity[:] = 0

    # Optimize the embedding
    for iteration in range(num_iterations):
        if iteration < num_phase_1_iterations:
            iteration_fraction = <float> iteration / num_phase_1_iterations
            w_mid_near = (<float> 1 - iteration_fraction) * w_mid_near_init + \
                iteration_fraction * <float> 3
            w_neighbors = 2
        elif iteration < num_phase_1_iterations + num_phase_2_iterations:
            w_mid_near = 3
            w_neighbors = 3
        else:
            w_mid_near = 0
            w_neighbors = 1

        # Calculate gradients
        get_gradients_fast(embedding, neighbor_pairs, mid_near_pairs,
                           further_pairs, w_neighbors, w_mid_near,
                           gradients)

        # Update the embedding based on the gradients, via the Adam
        # optimizer
        update_embedding_adam(embedding, gradients, momentum, velocity,
                              num_cells, beta1, beta2, learning_rate,
                              iteration)

        # Check for KeyboardInterrupts
        if iteration % 8 == 7:
            PyErr_CheckSignals()


cdef inline void pacmap_parallel(const float[:, ::1] PCs,
                                 float[:, ::1] embedding,
                                 float[:, ::1] momentum,
                                 float[:, ::1] velocity,
                                 float[:, ::1] embedding_buffer,
                                 const unsigned[::1] neighbor_pair_indices,
                                 const unsigned long long[::1]
                                     neighbor_pair_indptr,
                                 const unsigned[::1] mid_near_pair_indices,
                                 const unsigned long long[::1]
                                     mid_near_pair_indptr,
                                 unsigned[::1] further_pair_indices,
                                 unsigned long long[::1] further_pair_indptr,
                                 const unsigned num_phase_1_iterations,
                                 const unsigned num_phase_2_iterations,
                                 const unsigned num_phase_3_iterations,
                                 const float learning_rate,
                                 const unsigned num_threads):
    cdef unsigned i, iteration, num_iterations = num_phase_1_iterations + \
        num_phase_2_iterations + num_phase_3_iterations, \
        w_mid_near_init = 1000
    cdef unsigned long long num_cells = PCs.shape[0]
    cdef float iteration_fraction, w_mid_near, w_neighbors, \
        beta1 = <float> 0.9, beta2 = <float> 0.999
    cdef float[:, ::1] old_embedding = embedding, \
        new_embedding = embedding_buffer

    with nogil:
        # Initialize the embedding, momentum and velocity. Momentum and
        # velocity are initialized in parallel for NUMA first-touch reasons.
        for i in prange(num_cells, num_threads=num_threads):
            embedding[i, 0] = <float> 0.01 * PCs[i, 0]
            embedding[i, 1] = <float> 0.01 * PCs[i, 1]
            momentum[i, 0] = 0
            momentum[i, 1] = 0
            velocity[i, 0] = 0
            velocity[i, 1] = 0

        # Optimize the embedding
        for iteration in range(num_iterations):
            if iteration < num_phase_1_iterations:
                iteration_fraction = <float> iteration / num_phase_1_iterations
                w_mid_near = (<float> 1 - iteration_fraction) * \
                    w_mid_near_init + iteration_fraction * <float> 3
                w_neighbors = 2
            elif iteration < num_phase_1_iterations + num_phase_2_iterations:
                w_mid_near = 3
                w_neighbors = 3
            else:
                w_mid_near = 0
                w_neighbors = 1

            # Calculate gradients and update the embedding via the Adam
            # optimizer, then swap the old and new embeddings
            update_embedding_parallel(
                old_embedding, neighbor_pair_indices, neighbor_pair_indptr,
                mid_near_pair_indices, mid_near_pair_indptr,
                further_pair_indices, further_pair_indptr, w_neighbors,
                w_mid_near, new_embedding, momentum, velocity, beta1, beta2,
                learning_rate, iteration, num_threads)
            old_embedding, new_embedding = new_embedding, old_embedding

            # Check for KeyboardInterrupts
            if iteration % 8 == 7:
                with gil:
                    PyErr_CheckSignals()


def pacmap(const float[:, ::1] PCs,
           float[:, ::1] embedding,
           float[:, ::1] gradients,
           const unsigned[:, ::1] neighbors,
           const float[:, ::1] distances,
           const unsigned num_neighbors,
           const unsigned num_extra_neighbors,
           const unsigned num_mid_near_pairs,
           const unsigned num_further_pairs,
           const unsigned num_phase_1_iterations,
           const unsigned num_phase_2_iterations,
           const unsigned num_phase_3_iterations,
           const float learning_rate,
           const long long seed,
           const bint match_parallel,
           str neighbors_key,
           unsigned num_threads):
    cdef unsigned num_cells = PCs.shape[0]
    cdef bint too_large = False, self_neighbors = False
    cdef str error_message
    cdef numa_vector[float] momentum_buffer, velocity_buffer, \
        total_distances_buffer
    cdef numa_vector[unsigned] neighbor_pairs_buffer, mid_near_pairs_buffer, \
        further_pairs_buffer, neighbor_pair_indices_buffer, \
        mid_near_pair_indices_buffer, further_pair_indices_buffer
    cdef numa_vector[unsigned long long] neighbor_pair_indptr_buffer, \
        mid_near_pair_indptr_buffer, further_pair_indptr_buffer
    cdef float[:, ::1] momentum, velocity
    cdef float[::1] total_distances
    cdef unsigned[:, ::1] neighbor_pairs, mid_near_pairs, further_pairs
    cdef unsigned[::1] neighbor_pair_indices, mid_near_pair_indices, \
        further_pair_indices
    cdef unsigned long long[::1] neighbor_pair_indptr, mid_near_pair_indptr, \
        further_pair_indptr


    momentum_buffer = numa_vector[float](num_threads)
    momentum_buffer.resize(2 * num_cells)
    momentum = <float[:num_cells, :2]> momentum_buffer.data()
    velocity_buffer = numa_vector[float](num_threads)
    velocity_buffer.resize(2 * num_cells)
    velocity = <float[:num_cells, :2]> velocity_buffer.data()
    total_distances_buffer = numa_vector[float](num_threads)
    total_distances_buffer.resize(num_cells)
    total_distances = <float[:num_cells]> total_distances_buffer.data()
    neighbor_pairs_buffer = numa_vector[unsigned_](num_threads)
    neighbor_pairs_buffer.resize(
        <unsigned long long> num_cells * num_neighbors)
    neighbor_pairs = <unsigned[:num_cells, :num_neighbors]> \
        neighbor_pairs_buffer.data()
    mid_near_pairs_buffer = numa_vector[unsigned_](num_threads)
    mid_near_pairs_buffer.resize(
        <unsigned long long> num_cells * num_mid_near_pairs)
    mid_near_pairs = <unsigned[:num_cells, :num_mid_near_pairs]> \
        mid_near_pairs_buffer.data()
    further_pairs_buffer = numa_vector[unsigned_](num_threads)
    further_pairs_buffer.resize(
        <unsigned long long> num_cells * num_further_pairs)
    further_pairs = <unsigned[:num_cells, :num_further_pairs]> \
        further_pairs_buffer.data()

    # Select the `num_neighbors` of the `num_neighbors + num_extra_neighbors`
    # nearest-neighbor pairs with the lowest scaled distances
    get_neighbor_pairs(PCs, neighbors, distances, neighbor_pairs,
                       total_distances, num_neighbors + num_extra_neighbors,
                       num_threads, too_large, self_neighbors, match_parallel)

    # If any nearest-neighbor indices were out of bounds or equal to the
    # cell's own index, raise an error
    if too_large:
        error_message = (
            f'some nearest-neighbor indices in obsm[{neighbors_key!r}] '
            f'are >= the total number of cells, '
            f'{neighbors.shape[0]:,}. This may happen if '
            f'you subset this SingleCell dataset between neighbors() and '
            f'pacmap(); if so, make sure to run neighbors() after, not '
            f'before, subsetting.')
        raise ValueError(error_message)
    elif self_neighbors:
        error_message = (
            f'some nearest-neighbor indices in obsm[{neighbors_key!r}] '
            f'indicate that a cell is its own neighbor, i.e. '
            f'obsm[{neighbors_key!r}][i, j] == i for some i and j. This '
            f'may happen if you created obsm[{neighbors_key!r}] manually '
            f'rather than following the recommended approach of running '
            f'neighbors().')
        raise ValueError(error_message)

    # Sample mid-near pairs
    sample_mid_near_pairs(PCs, mid_near_pairs, seed, num_threads,
                          match_parallel)

    # Sample further pairs
    sample_further_pairs(PCs, neighbor_pairs, further_pairs,
                         seed + num_cells * num_mid_near_pairs, num_threads,
                         match_parallel)

    # If multithreaded, or single-threaded with `match_parallel=True`,
    # reformat the three lists of pairs to ensure deterministic
    # parallelism. Specifically, transform pairs of cell indices from the
    # original format of a 2D array `pairs` where `pairs[i]` contains all
    # js for which (i, j) is a pair, to a pair of 1D arrays `pair_indices`
    # and `pair_indptr` forming a sparse array, where
    # `pair_indices[pair_indptr[i]:pair_indptr[i + 1]]` contains all js for
    # which (i, j) is a pair or (j, i) is a pair. `pair_indices` must have
    # length `2 * pairs.size`, since each pair will appear twice, once for
    # (i, j) and once for (j, i). `pair_indptr` must have length equal to
    # the number of cells plus one, just like for scipy sparse matrices.
    if num_threads == 1 and not match_parallel:
        pacmap_serial_fast(PCs, embedding, momentum, velocity, gradients,
                           neighbor_pairs, mid_near_pairs, further_pairs,
                           num_phase_1_iterations, num_phase_2_iterations,
                           num_phase_3_iterations, learning_rate)
    else:
        num_threads = min(num_threads, num_cells)

        neighbor_pair_indices_buffer = numa_vector[unsigned_](num_threads)
        neighbor_pair_indices_buffer.resize(2ULL * num_cells * num_neighbors)
        neighbor_pair_indices = <unsigned[:2ULL * num_cells * num_neighbors]> \
            neighbor_pair_indices_buffer.data()
        neighbor_pair_indptr_buffer = \
            numa_vector[unsigned_long_long_](num_threads)
        neighbor_pair_indptr_buffer.resize(num_cells + 1)
        neighbor_pair_indptr = <unsigned long long[:num_cells + 1]> \
            neighbor_pair_indptr_buffer.data()
        mid_near_pair_indices_buffer = numa_vector[unsigned_](num_threads)
        mid_near_pair_indices_buffer.resize(
            2ULL * num_cells * num_mid_near_pairs)
        mid_near_pair_indices = \
            <unsigned[:2ULL * num_cells * num_mid_near_pairs]> \
            mid_near_pair_indices_buffer.data()
        mid_near_pair_indptr_buffer = \
            numa_vector[unsigned_long_long_](num_threads)
        mid_near_pair_indptr_buffer.resize(num_cells + 1)
        mid_near_pair_indptr = <unsigned long long[:num_cells + 1]> \
            mid_near_pair_indptr_buffer.data()
        further_pair_indices_buffer = numa_vector[unsigned_](num_threads)
        further_pair_indices_buffer.resize(
            2ULL * num_cells * num_further_pairs)
        further_pair_indices = \
            <unsigned[:2ULL * num_cells * num_further_pairs]> \
            further_pair_indices_buffer.data()
        further_pair_indptr_buffer = \
            numa_vector[unsigned_long_long_](num_threads)
        further_pair_indptr_buffer.resize(num_cells + 1)
        further_pair_indptr = <unsigned long long[:num_cells + 1]> \
            further_pair_indptr_buffer.data()

        reformat_for_parallel(neighbor_pairs, neighbor_pair_indices,
                              neighbor_pair_indptr, num_threads)
        reformat_for_parallel(mid_near_pairs, mid_near_pair_indices,
                              mid_near_pair_indptr, num_threads)
        reformat_for_parallel(further_pairs, further_pair_indices,
                              further_pair_indptr, num_threads)
        PyErr_CheckSignals()

        # Use the parallel implementation even when single-threaded, to
        # ensure identical results regardless of the number of threads. It
        # uses `gradients` as a second embedding buffer and swaps the two
        # every iteration, so after an odd number of iterations, the final
        # embedding is in `gradients`.
        pacmap_parallel(PCs, embedding, momentum, velocity, gradients,
                        neighbor_pair_indices, neighbor_pair_indptr,
                        mid_near_pair_indices, mid_near_pair_indptr,
                        further_pair_indices, further_pair_indptr,
                        num_phase_1_iterations, num_phase_2_iterations,
                        num_phase_3_iterations, learning_rate, num_threads)


cdef inline void localmap_serial_fast(const float[:, ::1] PCs,
                                      float[:, ::1] embedding,
                                      float[:, ::1] momentum,
                                      float[:, ::1] velocity,
                                      float[:, ::1] gradients,
                                      const unsigned[:, ::1] neighbor_pairs,
                                      const unsigned[:, ::1] mid_near_pairs,
                                      unsigned[:, ::1] further_pairs,
                                      const unsigned num_phase_1_iterations,
                                      const unsigned num_phase_2_iterations,
                                      const unsigned num_phase_3_iterations,
                                      const float learning_rate,
                                      const float max_distance,
                                      const unsigned long long seed):
    cdef unsigned i, iteration, num_iterations = num_phase_1_iterations + \
        num_phase_2_iterations + num_phase_3_iterations, \
        w_mid_near_init = 1000
    cdef unsigned long long num_cells = PCs.shape[0]
    cdef float iteration_fraction, w_mid_near, w_neighbors, \
        half_max_distance = <float> 0.5 * max_distance, \
        max_distance_squared = max_distance * max_distance, \
        beta1 = <float> 0.9, beta2 = <float> 0.999

    # Initialize the embedding, momentum and velocity
    for i in range(num_cells):
        embedding[i, 0] = <float> 0.01 * PCs[i, 0]
        embedding[i, 1] = <float> 0.01 * PCs[i, 1]
    momentum[:] = 0
    velocity[:] = 0

    # Optimize the embedding
    for iteration in range(num_iterations):
        if iteration < num_phase_1_iterations:
            iteration_fraction = <float> iteration / num_phase_1_iterations
            w_mid_near = (<float> 1 - iteration_fraction) * w_mid_near_init + \
                iteration_fraction * <float> 3
            w_neighbors = 2
        elif iteration < num_phase_1_iterations + num_phase_2_iterations:
            w_mid_near = 3
            w_neighbors = 3

        # Calculate gradients
        if iteration >= num_phase_1_iterations + num_phase_2_iterations:
            get_scaled_gradients_fast(embedding, neighbor_pairs,
                                      further_pairs, half_max_distance,
                                      gradients)
        else:
            get_gradients_fast(embedding, neighbor_pairs, mid_near_pairs,
                               further_pairs, w_neighbors, w_mid_near,
                               gradients)

        # Update the embedding based on the gradients, via the Adam
        # optimizer
        update_embedding_adam(embedding, gradients, momentum, velocity,
                              num_cells, beta1, beta2, learning_rate,
                              iteration)

        # Re-sample further pairs every 10 iterations in phase 3
        if iteration >= num_phase_1_iterations + num_phase_2_iterations \
                and iteration % 10 == 0:
            sample_further_pairs_nearby(embedding, neighbor_pairs,
                                        further_pairs,
                                        seed - (iteration + 1) * num_cells,
                                        max_distance_squared, num_threads=1)

        # Check for KeyboardInterrupts
        elif iteration % 8 == 7:
            PyErr_CheckSignals()


cdef inline void localmap_parallel(const float[:, ::1] PCs,
                                   float[:, ::1] embedding,
                                   float[:, ::1] momentum,
                                   float[:, ::1] velocity,
                                   float[:, ::1] embedding_buffer,
                                   const unsigned[:, ::1] neighbor_pairs,
                                   const unsigned[::1] neighbor_pair_indices,
                                   const unsigned long long[::1]
                                       neighbor_pair_indptr,
                                   const unsigned[::1] mid_near_pair_indices,
                                   const unsigned long long[::1]
                                       mid_near_pair_indptr,
                                   unsigned[:, ::1] further_pairs,
                                   unsigned[::1] further_pair_indices,
                                   unsigned long long[::1] further_pair_indptr,
                                   const unsigned num_phase_1_iterations,
                                   const unsigned num_phase_2_iterations,
                                   const unsigned num_phase_3_iterations,
                                   const float learning_rate,
                                   const float max_distance,
                                   const unsigned long long seed,
                                   const unsigned num_threads):
    cdef unsigned i, iteration, num_iterations = num_phase_1_iterations + \
        num_phase_2_iterations + num_phase_3_iterations, \
        w_mid_near_init = 1000
    cdef unsigned long long num_cells = PCs.shape[0]
    cdef float iteration_fraction, w_mid_near, w_neighbors, \
        half_max_distance = <float> 0.5 * max_distance, \
        max_distance_squared = max_distance * max_distance, \
        beta1 = <float> 0.9, beta2 = <float> 0.999
    cdef float[:, ::1] old_embedding = embedding, \
        new_embedding = embedding_buffer

    with nogil:
        # Initialize the embedding, momentum and velocity. Momentum and
        # velocity are initialized in parallel for NUMA first-touch reasons.
        for i in prange(num_cells, num_threads=num_threads):
            embedding[i, 0] = <float> 0.01 * PCs[i, 0]
            embedding[i, 1] = <float> 0.01 * PCs[i, 1]
            momentum[i, 0] = 0
            momentum[i, 1] = 0
            velocity[i, 0] = 0
            velocity[i, 1] = 0

        # Optimize the embedding
        for iteration in range(num_iterations):
            if iteration < num_phase_1_iterations:
                iteration_fraction = <float> iteration / num_phase_1_iterations
                w_mid_near = (<float> 1 - iteration_fraction) * \
                    w_mid_near_init + iteration_fraction * <float> 3
                w_neighbors = 2
            elif iteration < num_phase_1_iterations + num_phase_2_iterations:
                w_mid_near = 3
                w_neighbors = 3

            # Calculate gradients and update the embedding via the Adam
            # optimizer, then swap the old and new embeddings
            if iteration >= num_phase_1_iterations + num_phase_2_iterations:
                update_embedding_scaled_parallel(
                    old_embedding, neighbor_pair_indices, neighbor_pair_indptr,
                    further_pair_indices, further_pair_indptr,
                    half_max_distance, new_embedding, momentum, velocity,
                    beta1, beta2, learning_rate, iteration, num_threads)
            else:
                update_embedding_parallel(
                    old_embedding, neighbor_pair_indices, neighbor_pair_indptr,
                    mid_near_pair_indices, mid_near_pair_indptr,
                    further_pair_indices, further_pair_indptr, w_neighbors,
                    w_mid_near, new_embedding, momentum, velocity, beta1,
                    beta2, learning_rate, iteration, num_threads)
            old_embedding, new_embedding = new_embedding, old_embedding

            # Re-sample further pairs every 10 iterations in phase 3
            if iteration >= num_phase_1_iterations + num_phase_2_iterations \
                    and iteration % 10 == 0:
                sample_further_pairs_nearby(old_embedding, neighbor_pairs,
                                            further_pairs,
                                            seed - (iteration + 1) * num_cells,
                                            max_distance_squared, num_threads)
                reformat_for_parallel(further_pairs, further_pair_indices,
                                      further_pair_indptr, num_threads)

            # Check for KeyboardInterrupts
            elif iteration % 8 == 7:
                with gil:
                    PyErr_CheckSignals()


def localmap(const float[:, ::1] PCs,
             float[:, ::1] embedding,
             float[:, ::1] gradients,
             const unsigned[:, ::1] neighbors,
             const float[:, ::1] distances,
             const unsigned num_neighbors,
             const unsigned num_extra_neighbors,
             const unsigned num_mid_near_pairs,
             const unsigned num_further_pairs,
             const unsigned num_phase_1_iterations,
             const unsigned num_phase_2_iterations,
             const unsigned num_phase_3_iterations,
             const float learning_rate,
             const float max_distance,
             const long long seed,
             const bint match_parallel,
             str neighbors_key,
             unsigned num_threads):
    cdef unsigned num_cells = PCs.shape[0]
    cdef bint too_large = False, self_neighbors = False
    cdef str error_message
    cdef numa_vector[float] momentum_buffer, velocity_buffer, \
        total_distances_buffer
    cdef numa_vector[unsigned] neighbor_pairs_buffer, mid_near_pairs_buffer, \
        further_pairs_buffer, neighbor_pair_indices_buffer, \
        mid_near_pair_indices_buffer, further_pair_indices_buffer
    cdef numa_vector[unsigned long long] neighbor_pair_indptr_buffer, \
        mid_near_pair_indptr_buffer, further_pair_indptr_buffer
    cdef float[:, ::1] momentum, velocity
    cdef float[::1] total_distances
    cdef unsigned[:, ::1] neighbor_pairs, mid_near_pairs, further_pairs
    cdef unsigned[::1] neighbor_pair_indices, mid_near_pair_indices, \
        further_pair_indices
    cdef unsigned long long[::1] neighbor_pair_indptr, mid_near_pair_indptr, \
        further_pair_indptr


    momentum_buffer = numa_vector[float](num_threads)
    momentum_buffer.resize(2 * num_cells)
    momentum = <float[:num_cells, :2]> momentum_buffer.data()
    velocity_buffer = numa_vector[float](num_threads)
    velocity_buffer.resize(2 * num_cells)
    velocity = <float[:num_cells, :2]> velocity_buffer.data()
    total_distances_buffer = numa_vector[float](num_threads)
    total_distances_buffer.resize(num_cells)
    total_distances = <float[:num_cells]> total_distances_buffer.data()
    neighbor_pairs_buffer = numa_vector[unsigned_](num_threads)
    neighbor_pairs_buffer.resize(
        <unsigned long long> num_cells * num_neighbors)
    neighbor_pairs = <unsigned[:num_cells, :num_neighbors]> \
        neighbor_pairs_buffer.data()
    mid_near_pairs_buffer = numa_vector[unsigned_](num_threads)
    mid_near_pairs_buffer.resize(
        <unsigned long long> num_cells * num_mid_near_pairs)
    mid_near_pairs = <unsigned[:num_cells, :num_mid_near_pairs]> \
        mid_near_pairs_buffer.data()
    further_pairs_buffer = numa_vector[unsigned_](num_threads)
    further_pairs_buffer.resize(
        <unsigned long long> num_cells * num_further_pairs)
    further_pairs = <unsigned[:num_cells, :num_further_pairs]> \
        further_pairs_buffer.data()

    # Select the `num_neighbors` of the `num_neighbors + num_extra_neighbors`
    # nearest-neighbor pairs with the lowest scaled distances
    get_neighbor_pairs(PCs, neighbors, distances, neighbor_pairs,
                       total_distances, num_neighbors + num_extra_neighbors,
                       num_threads, too_large, self_neighbors, match_parallel)

    # If any nearest-neighbor indices were out of bounds or equal to the
    # cell's own index, raise an error
    if too_large:
        error_message = (
            f'some nearest-neighbor indices in obsm[{neighbors_key!r}] '
            f'are >= the total number of cells, '
            f'{neighbors.shape[0]:,}. This may happen if '
            f'you subset this SingleCell dataset between neighbors() and '
            f'localmap(); if so, make sure to run neighbors() after, not '
            f'before, subsetting.')
        raise ValueError(error_message)
    elif self_neighbors:
        error_message = (
            f'some nearest-neighbor indices in obsm[{neighbors_key!r}] '
            f'indicate that a cell is its own neighbor, i.e. '
            f'obsm[{neighbors_key!r}][i, j] == i for some i and j. This '
            f'may happen if you created obsm[{neighbors_key!r}] manually '
            f'rather than following the recommended approach of running '
            f'neighbors().')
        raise ValueError(error_message)

    # Sample mid-near pairs
    sample_mid_near_pairs(PCs, mid_near_pairs, seed, num_threads,
                          match_parallel)

    # Sample further pairs
    sample_further_pairs(PCs, neighbor_pairs, further_pairs,
                         seed + num_cells * num_mid_near_pairs, num_threads,
                         match_parallel)

    # If multithreaded, or single-threaded with `match_parallel=True`,
    # reformat the three lists of pairs to ensure deterministic
    # parallelism. Specifically, transform pairs of cell indices from the
    # original format of a 2D array `pairs` where `pairs[i]` contains all
    # js for which (i, j) is a pair, to a pair of 1D arrays `pair_indices`
    # and `pair_indptr` forming a sparse array, where
    # `pair_indices[pair_indptr[i]:pair_indptr[i + 1]]` contains all js for
    # which (i, j) is a pair or (j, i) is a pair. `pair_indices` must have
    # length `2 * pairs.size`, since each pair will appear twice, once for
    # (i, j) and once for (j, i). `pair_indptr` must have length equal to
    # the number of cells plus one, just like for scipy sparse matrices.
    if num_threads == 1 and not match_parallel:
        localmap_serial_fast(PCs, embedding, momentum, velocity, gradients,
                             neighbor_pairs, mid_near_pairs, further_pairs,
                             num_phase_1_iterations, num_phase_2_iterations,
                             num_phase_3_iterations, learning_rate,
                             max_distance, seed)
    else:
        num_threads = min(num_threads, num_cells)

        neighbor_pair_indices_buffer = numa_vector[unsigned_](num_threads)
        neighbor_pair_indices_buffer.resize(2ULL * num_cells * num_neighbors)
        neighbor_pair_indices = <unsigned[:2ULL * num_cells * num_neighbors]> \
            neighbor_pair_indices_buffer.data()
        neighbor_pair_indptr_buffer = \
            numa_vector[unsigned_long_long_](num_threads)
        neighbor_pair_indptr_buffer.resize(num_cells + 1)
        neighbor_pair_indptr = <unsigned long long[:num_cells + 1]> \
            neighbor_pair_indptr_buffer.data()
        mid_near_pair_indices_buffer = numa_vector[unsigned_](num_threads)
        mid_near_pair_indices_buffer.resize(
            2ULL * num_cells * num_mid_near_pairs)
        mid_near_pair_indices = \
            <unsigned[:2ULL * num_cells * num_mid_near_pairs]> \
            mid_near_pair_indices_buffer.data()
        mid_near_pair_indptr_buffer = \
            numa_vector[unsigned_long_long_](num_threads)
        mid_near_pair_indptr_buffer.resize(num_cells + 1)
        mid_near_pair_indptr = <unsigned long long[:num_cells + 1]> \
            mid_near_pair_indptr_buffer.data()
        further_pair_indices_buffer = numa_vector[unsigned_](num_threads)
        further_pair_indices_buffer.resize(
            2ULL * num_cells * num_further_pairs)
        further_pair_indices = \
            <unsigned[:2ULL * num_cells * num_further_pairs]> \
            further_pair_indices_buffer.data()
        further_pair_indptr_buffer = \
            numa_vector[unsigned_long_long_](num_threads)
        further_pair_indptr_buffer.resize(num_cells + 1)
        further_pair_indptr = <unsigned long long[:num_cells + 1]> \
            further_pair_indptr_buffer.data()

        reformat_for_parallel(neighbor_pairs, neighbor_pair_indices,
                              neighbor_pair_indptr, num_threads)
        reformat_for_parallel(mid_near_pairs, mid_near_pair_indices,
                              mid_near_pair_indptr, num_threads)
        reformat_for_parallel(further_pairs, further_pair_indices,
                              further_pair_indptr, num_threads)
        PyErr_CheckSignals()

        # Use the parallel implementation even when single-threaded, to
        # ensure identical results regardless of the number of threads. It
        # uses `gradients` as a second embedding buffer and swaps the two
        # every iteration, so after an odd number of iterations, the final
        # embedding is in `gradients`.
        localmap_parallel(PCs, embedding, momentum, velocity, gradients,
                          neighbor_pairs, neighbor_pair_indices,
                          neighbor_pair_indptr, mid_near_pair_indices,
                          mid_near_pair_indptr, further_pairs,
                          further_pair_indices, further_pair_indptr,
                          num_phase_1_iterations, num_phase_2_iterations,
                          num_phase_3_iterations, learning_rate,
                          max_distance, seed, num_threads)


def umap_fuzzy_weights(const float[:, ::1] distances,
                       float[::1] data,
                       const unsigned num_threads):

    cdef unsigned i, j, n, N = distances.shape[0], K = distances.shape[1]
    cdef unsigned long long offset
    cdef float lo, mid, hi, psum, d, rho, mean_ith, ith_sum, \
        target = log2(<float> (K + 1))

    if num_threads == 1:
        for i in range(N):
            offset = <unsigned long long> i * K
            ith_sum = 0
            for j in range(K):
                d = sqrt(max(distances[i, j], <float> 0))
                data[offset + j] = d
                ith_sum += d
            rho = 0
            for j in range(K):
                if data[offset + j] > <float> 0:
                    rho = data[offset + j]
                    break
            mean_ith = ith_sum / (K + 1)
            lo = 0
            mid = 1
            hi = FLT_MAX
            for n in range(64):
                psum = 0
                for j in range(K):
                    d = max(data[offset + j] - rho, <float> 0)
                    psum += exp(-(d / mid))
                if abs(psum - target) < <float> 1e-5:
                    break
                if psum > target:
                    hi = mid
                    mid = <float> 0.5 * (lo + hi)
                else:
                    lo = mid
                    if hi == FLT_MAX:
                        mid *= <float> 2
                    else:
                        mid = <float> 0.5 * (lo + hi)
            if mid < <float> 0.001 * mean_ith:
                mid = <float> 0.001 * mean_ith
            for j in range(K):
                d = max(data[offset + j] - rho, <float> 0)
                data[offset + j] = exp(-(d / mid))
    else:
        for i in prange(N, nogil=True, num_threads=num_threads):
            offset = <unsigned long long> i * K
            ith_sum = 0
            for j in range(K):
                d = sqrt(max(distances[i, j], <float> 0))
                data[offset + j] = d
                ith_sum = ith_sum + d
            rho = 0
            for j in range(K):
                if data[offset + j] > <float> 0:
                    rho = data[offset + j]
                    break
            mean_ith = ith_sum / (K + 1)
            lo = 0
            mid = 1
            hi = FLT_MAX
            for n in range(64):
                psum = 0
                for j in range(K):
                    d = max(data[offset + j] - rho, <float> 0)
                    psum = psum + exp(-(d / mid))
                if abs(psum - target) < <float> 1e-5:
                    break
                if psum > target:
                    hi = mid
                    mid = <float> 0.5 * (lo + hi)
                else:
                    lo = mid
                    if hi == FLT_MAX:
                        mid = mid * <float> 2
                    else:
                        mid = <float> 0.5 * (lo + hi)
            if mid < <float> 0.001 * mean_ith:
                mid = <float> 0.001 * mean_ith
            for j in range(K):
                d = max(data[offset + j] - rho, <float> 0)
                data[offset + j] = exp(-(d / mid))


cdef inline void umap_noisy_scale(float[:, ::1] embedding,
                                  unsigned long long[::1] rng_state) \
        noexcept nogil:
    cdef unsigned i, N = embedding.shape[0]
    cdef float val, scale, min0, max0, min1, max1, scale0, scale1, max_val = 0

    # Find global absolute maximum
    for i in range(N):
        val = abs(embedding[i, 0])
        if val > max_val:
            max_val = val
        val = abs(embedding[i, 1])
        if val > max_val:
            max_val = val
    scale = <float> 10 / max_val

    # Scale and add noise
    for i in range(N):
        embedding[i, 0] = (embedding[i, 0] * scale) + \
            <float> 0.0001 * random_normal(&rng_state[0])
        embedding[i, 1] = (embedding[i, 1] * scale) + \
            <float> 0.0001 * random_normal(&rng_state[0])

    # Compute min/max for each dimension
    min0 = max0 = embedding[0, 0]
    min1 = max1 = embedding[0, 1]
    for i in range(1, N):
        val = embedding[i, 0]
        if val < min0: min0 = val
        elif val > max0: max0 = val
        val = embedding[i, 1]
        if val < min1: min1 = val
        elif val > max1: max1 = val

    # Min-max scale to [0, 10]
    scale0 = <float> 10 / (max0 - min0) if max0 > min0 else 0
    scale1 = <float> 10 / (max1 - min1) if max1 > min1 else 0
    for i in range(N):
        embedding[i, 0] = (embedding[i, 0] - min0) * scale0
        embedding[i, 1] = (embedding[i, 1] - min1) * scale1


def umap_optimize(float[:, ::1] embedding,
                  const signed_integer[::1] indptr,
                  const signed_integer[::1] indices,
                  const float[::1] weights,
                  const unsigned num_iterations,
                  const float a,
                  const float b,
                  const float gamma,
                  const float initial_alpha,
                  const unsigned negative_sample_rate,
                  const long long seed,
                  unsigned num_threads):
    # The main SGD optimizer for UMAP

    cdef unsigned epoch, t, k, u, num_vertices = embedding.shape[0]
    cdef float alpha
    cdef uninitialized_vector[unsigned long long] rng_state_buffer
    cdef uninitialized_vector[unsigned] negative_samples_buffer
    cdef unsigned long long[::1] rng_state
    cdef unsigned[:, ::1] negative_samples

    # Initialize a random number generator for each thread, and a queue of the
    # next `negative_sample_rate` negative samples it will use, which are
    # drawn one edge ahead so they can be prefetched. Pad both to avoid false
    # sharing between threads.
    num_threads = min(num_threads, num_vertices)
    rng_state_buffer.resize(8 * num_threads)
    rng_state = <unsigned long long[:8 * num_threads]> \
        rng_state_buffer.data()
    negative_samples_buffer.resize(num_threads * (negative_sample_rate + 16))
    negative_samples = <unsigned[:num_threads, :negative_sample_rate + 16]> \
        negative_samples_buffer.data()
    for t in range(num_threads):
        rng_state[8 * t] = srand(<unsigned long long> seed + t)
        for k in range(negative_sample_rate):
            negative_samples[t, k] = randint(num_vertices, &rng_state[8 * t])

    # Add noise and scale the initial embedding
    umap_noisy_scale(embedding, rng_state)

    if num_threads == 1:
        # Perform SGD
        for epoch in range(num_iterations):
            alpha = initial_alpha * \
                (<float> 1 - epoch / <float> num_iterations)
            for u in range(num_vertices):
                umap_cell_update(embedding, u, indptr[u], indptr[u + 1],
                                 indices, weights, a, b, gamma, alpha,
                                 negative_sample_rate, rng_state,
                                 negative_samples, 0)
            PyErr_CheckSignals()
    else:
        # Perform SGD in parallel, without locks
        for epoch in range(num_iterations):
            alpha = initial_alpha * \
                (<float> 1 - epoch / <float> num_iterations)
            for u in prange(num_vertices, num_threads=num_threads, nogil=True):
                umap_cell_update(embedding, u, indptr[u], indptr[u + 1],
                                 indices, weights, a, b, gamma, alpha,
                                 negative_sample_rate, rng_state,
                                 negative_samples, threadid())
            PyErr_CheckSignals()


cdef inline void umap_cell_update(
        float[:, ::1] embedding,
        const unsigned u,
        const unsigned long long start,
        const unsigned long long end,
        const signed_integer[::1] indices,
        const float[::1] weights,
        const float a,
        const float b,
        const float gamma,
        const float alpha,
        const unsigned negative_sample_rate,
        unsigned long long[::1] rng_state,
        unsigned[:, ::1] negative_samples,
        const unsigned thread_index) noexcept nogil:
    # Update the position of cell `u` by attracting it to each of its
    # neighbors and, for each neighbor, repelling it from
    # `negative_sample_rate` randomly selected (and thus usually far-away)
    # cells; also attract each of `u`'s neighbors to `u`. Instead of
    # deterministically scheduling edge updates as in umap-learn, we randomly
    # drop edge updates (both attractive and repulsive) with probability
    # `1 - weight`; in expectation, both approaches give the same number of
    # updates to every edge.

    cdef unsigned long long i
    cdef unsigned k, v, num_vertices = embedding.shape[0]
    cdef unsigned long long state = rng_state[8 * thread_index]
    cdef float ux = embedding[u, 0], uy = embedding[u, 1], vx, vy, dx, dy, \
        dist_squared, dist_b_minus_1, scale, gradx, grady, \
        attraction_constant = <float> -2 * a * b, \
        repulsion_constant = <float> 2 * gamma * b, b_minus_1 = b - <float> 1

    for i in range(start, end):
        if i + 8 < <unsigned long long> indices.shape[0]:
            PREFETCH(&embedding[indices[i + 8], 0])

        # Drop the edge update with probability `1 - weight`
        if weights[i] < random_uniform(&state): continue

        # Attractive gradients
        v = indices[i]
        vx = embedding[v, 0]; vy = embedding[v, 1]
        dx = ux - vx; dy = uy - vy
        dist_squared = dx * dx + dy * dy
        if dist_squared:
            dist_b_minus_1 = pow(dist_squared, b_minus_1)
            scale = attraction_constant * dist_b_minus_1 / \
                (<float> 1 + a * dist_b_minus_1 * dist_squared)
            gradx = alpha * min(<float> 4, max(<float> -4, scale * dx))
            grady = alpha * min(<float> 4, max(<float> -4, scale * dy))
            ux += gradx; uy += grady
            embedding[v, 0] = vx - gradx; embedding[v, 1] = vy - grady

        # Repulsive gradients, using negative sampling. Take each negative
        # sample from the queue and replace it with a new one, prefetching it.
        for k in range(negative_sample_rate):
            v = negative_samples[thread_index, k]
            negative_samples[thread_index, k] = randint(num_vertices, &state)
            PREFETCH(&embedding[negative_samples[thread_index, k], 0])
            if v == u: continue
            dx = ux - embedding[v, 0]; dy = uy - embedding[v, 1]
            dist_squared = dx * dx + dy * dy
            if dist_squared:
                scale = repulsion_constant / ((<float> 0.001 + dist_squared) *
                    (<float> 1 + a * pow(dist_squared, b)))
                gradx = alpha * min(<float> 4, max(<float> -4, scale * dx))
                grady = alpha * min(<float> 4, max(<float> -4, scale * dy))
                ux += gradx; uy += grady
    embedding[u, 0] = ux; embedding[u, 1] = uy
    rng_state[8 * thread_index] = state