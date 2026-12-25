# Functionality for k-means clustering

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.float cimport FLT_MAX
from libc.string cimport memset
from libcpp.vector cimport vector
from .cyutils cimport min_heap_replace_top, min_heap_sort, \
    partial_distances, randint, srand
from .numa cimport numa_vector, uninitialized_vector
from .simd cimport counting_sort_labels, has_int8_simd, pack_block_16, \
    quantize_query, scan_panels_topk, simd_num_quads
from .types cimport signed_char_, unsigned_, unsigned_char_


cdef inline int relocate_empty_clusters(
        const float[:, ::1] X,
        unsigned[::1] cluster_labels,
        const float[:, ::1] centroids,
        const unsigned[::1] num_cells_per_cluster) except -1 nogil:
    # Relocate any empty clusters to the cells farthest from their current
    # centroids by updating `cluster_labels` in place (before recomputing
    # centroids). Returns 0 on success, or `num_empty` if there are fewer
    # distinct cells than clusters.
    cdef unsigned i, j, k, num_empty, new_cluster_label, \
        num_dimensions = X.shape[1], num_clusters = centroids.shape[0]
    cdef unsigned long long cell_index, num_cells = X.shape[0]
    cdef float distance, difference
    cdef vector[unsigned] empty_cluster_indices
    cdef uninitialized_vector[unsigned] farthest_cells
    cdef uninitialized_vector[float] farthest_distances

    for i in range(num_clusters):
        if num_cells_per_cluster[i] == 0:
            empty_cluster_indices.push_back(i)

    num_empty = empty_cluster_indices.size()
    if num_empty == 0:
        return 0

    farthest_cells.resize(num_empty)
    farthest_distances.resize(num_empty)
    for i in range(num_empty):
        farthest_distances[i] = -FLT_MAX
    for cell_index in range(num_cells):
        j = cluster_labels[cell_index]
        difference = X[cell_index, 0] - centroids[j, 0]
        distance = difference * difference
        for k in range(1, num_dimensions):
            difference = X[cell_index, k] - centroids[j, k]
            distance = distance + difference * difference
        if distance > farthest_distances[0]:
            min_heap_replace_top(farthest_cells.data(),
                                 farthest_distances.data(),
                                 cell_index, distance, num_empty)

    min_heap_sort(farthest_cells.data(), farthest_distances.data(), num_empty)
    if not farthest_distances[0]:
        return num_empty

    for i in range(num_empty):
        new_cluster_label = empty_cluster_indices[i]
        j = farthest_cells[i]
        cluster_labels[j] = new_cluster_label
    return 0


cdef inline void e_step_8bit(const signed char[:, ::1] quantized_X,
                             const float[::1] query_scales,
                             const int[::1] query_sums,
                             const float[:, ::1] centroids,
                             unsigned char[::1] centroid_panels,
                             float[::1] centroid_scales,
                             float[::1] centroid_norms,
                             unsigned[::1] cluster_labels,
                             float[::1] min_distances,
                             const unsigned num_dimensions,
                             const unsigned num_quads,
                             const unsigned padded_dimensions,
                             const unsigned block_size,
                             const unsigned num_threads) noexcept nogil:
    # Pack centroids into 16-wide 8-bit panels and assign every cell to its
    # nearest centroid using `scan_panels_topk(..., heap_size=1, ...)`.
    cdef unsigned long long num_cells = quantized_X.shape[0], query_start, \
        panel_bytes = <unsigned long long> num_quads * 64
    cdef unsigned num_clusters = centroids.shape[0]
    cdef unsigned num_centroid_panels = (num_clusters + 15) >> 4
    cdef unsigned num_blocks = (num_cells + block_size - 1) / block_size
    cdef unsigned panel_index, num_valid, block_index, query_count, i

    for panel_index in prange(num_centroid_panels, num_threads=num_threads):
        num_valid = 16 if (panel_index + 1) * 16 <= num_clusters \
            else num_clusters - panel_index * 16
        pack_block_16(
            &centroids[0, 0], NULL, <unsigned long long> panel_index * 16,
            num_valid, num_dimensions, num_quads,
            &centroid_panels[<unsigned long long> panel_index * panel_bytes],
            &centroid_scales[<unsigned long long> panel_index * 16],
            &centroid_norms[<unsigned long long> panel_index * 16])

    for block_index in prange(num_blocks, num_threads=num_threads):
        query_start = <unsigned long long> block_index * block_size
        query_count = num_cells - query_start \
            if query_start + block_size > num_cells else block_size
        for i in range(query_count):
            cluster_labels[query_start + i] = 0
            min_distances[query_start + i] = FLT_MAX
        scan_panels_topk(
            query_count, &quantized_X[query_start, 0], padded_dimensions,
            &query_scales[query_start], NULL, &query_sums[query_start], NULL,
            NULL, &cluster_labels[query_start], &min_distances[query_start],
            1, &centroid_panels[0], &centroid_scales[0], &centroid_norms[0],
            0, num_clusters, num_quads)


cdef inline int e_step_fp32(const float[:, ::1] X,
                            const float[:, ::1] centroids,
                            float[::1] centroid_norms,
                            unsigned[::1] cluster_labels,
                            float[::1] min_distances,
                            const unsigned chunk_size,
                            const unsigned cluster_tile_size,
                            const unsigned num_threads) except -1 nogil:
    # Exact FP32 E-step fallback used when 8-bit SIMD is unavailable or when
    # `num_dimensions < 16` or `num_clusters < 16`.
    cdef unsigned long long num_cells = X.shape[0], start
    cdef unsigned num_clusters = centroids.shape[0], \
        num_dimensions = centroids.shape[1]
    cdef unsigned num_chunks = (num_cells + chunk_size - 1) / chunk_size
    cdef unsigned i, j, chunk_index, chunk_num_cells, tile_start, \
        current_tile_size, best_cluster, thread_index
    cdef float norm, min_distance, distance
    cdef vector[uninitialized_vector[float]] thread_distances

    for i in prange(num_clusters, num_threads=num_threads):
        norm = centroids[i, 0] * centroids[i, 0]
        for j in range(1, num_dimensions):
            norm = norm + centroids[i, j] * centroids[i, j]
        centroid_norms[i] = norm

    # Allocate outside the parallel region, since allocating inside would make
    # each thread acquire the GIL
    thread_distances.resize(num_threads)
    for thread_index in range(num_threads):
        thread_distances[thread_index].resize(
            <unsigned long long> chunk_size * cluster_tile_size)
    with parallel(num_threads=num_threads):
        thread_index = threadid()
        for chunk_index in prange(num_chunks):
            start = <unsigned long long> chunk_index * chunk_size
            chunk_num_cells = num_cells - start \
                if chunk_index == num_chunks - 1 else chunk_size
            for i in range(chunk_num_cells):
                cluster_labels[start + i] = 0
                min_distances[start + i] = FLT_MAX
            tile_start = 0
            while tile_start < num_clusters:
                current_tile_size = cluster_tile_size \
                    if tile_start + cluster_tile_size <= num_clusters \
                    else num_clusters - tile_start
                partial_distances(&X[start, 0], &centroids[tile_start, 0],
                                  &centroid_norms[tile_start],
                                  thread_distances[thread_index].data(),
                                  chunk_num_cells, current_tile_size,
                                  cluster_tile_size, num_dimensions)
                for i in range(chunk_num_cells):
                    min_distance = min_distances[start + i]
                    best_cluster = cluster_labels[start + i]
                    for j in range(current_tile_size):
                        distance = thread_distances[thread_index][
                            <unsigned long long> i * cluster_tile_size + j]
                        if distance < min_distance:
                            min_distance = distance
                            best_cluster = tile_start + j
                    min_distances[start + i] = min_distance
                    cluster_labels[start + i] = best_cluster
                tile_start = tile_start + cluster_tile_size
    return 0


def kmeans(const float[:, ::1] X,
           unsigned[::1] cluster_labels,
           float[:, ::1] centroids,
           unsigned[::1] num_cells_per_cluster,
           const unsigned num_kmeans_iterations,
           const float tolerance,
           const long long seed,
           unsigned num_threads):
    cdef unsigned long long num_cells = X.shape[0], cell_index, block_start, \
        block_end, word_index, bit_index, state = srand(seed)
    cdef unsigned num_clusters = centroids.shape[0], \
        num_dimensions = centroids.shape[1]
    cdef unsigned fp32_chunk_size = min(4096ULL, num_cells)
    cdef unsigned block_size = 1024
    cdef unsigned num_blocks = (num_cells + block_size - 1) / block_size
    cdef unsigned num_quads = simd_num_quads(num_dimensions), \
        padded_dimensions = num_quads * 4
    cdef unsigned num_centroid_panels = (num_clusters + 15) >> 4
    cdef unsigned cluster_tile_size = 1, iteration, num_empty, block_index, \
        i, j, d, cluster, start, end, index, cell, attempt, \
        num_m_step_blocks = 384
    cdef bint need_final_e = cluster_labels is not None, \
        need_norms = num_kmeans_iterations > 2, any_empty, \
        use_block_m_step = \
            <unsigned long long> num_clusters * num_dimensions <= 16384 and \
            num_cells >= 4096
    cdef bint use_8bit = \
        has_int8_simd() and num_dimensions >= 16 and num_clusters >= 16
    cdef float squared_norm, inv_count
    cdef double block_sum, sum_of_squared_norms = 0, total_min_distance, \
        old_total_min_distance = 0
    cdef vector[unsigned long long] bitset_buffer
    cdef numa_vector[float] min_distances_buffer, query_scales_buffer
    cdef numa_vector[unsigned_] internal_labels_buffer, sorted_cells_buffer
    cdef numa_vector[signed_char_] quantized_X_buffer
    cdef numa_vector[int] query_sums_buffer
    cdef uninitialized_vector[unsigned_] internal_counts_buffer, \
        offsets_buffer, block_counts_buffer
    cdef uninitialized_vector[double] block_norm_sums_buffer
    cdef uninitialized_vector[float] centroid_norms_fp32_buffer, \
        centroid_scales_buffer, centroid_norms_buffer, block_centroids_buffer
    cdef uninitialized_vector[unsigned_char_] centroid_panels_buffer
    cdef unsigned long long[::1] bitset
    cdef float[::1] min_distances, query_scales, centroid_norms_fp32, \
        centroid_scales, centroid_norms
    cdef float[:, :, ::1] block_centroids
    cdef double[::1] block_norm_sums
    cdef unsigned[::1] offsets, sorted_cells
    cdef unsigned[:, ::1] block_counts
    cdef signed char[:, ::1] quantized_X
    cdef int[::1] query_sums
    cdef unsigned char[::1] centroid_panels
    cdef str error_message

    num_threads = min(num_threads, num_cells)

    # Initialize centroids with random cells. Use a bitset to efficiently keep
    # track of which cells have been sampled already, to avoid sampling the
    # same cell twice.
    bitset_buffer.resize((num_cells + 63) / 64)
    bitset = <unsigned long long[:(num_cells + 63) / 64]> bitset_buffer.data()
    for i in range(num_clusters):
        while True:
            j = randint(num_cells, &state)
            word_index = j >> 6
            bit_index = j & 63
            if not bitset[word_index] & (1ULL << bit_index):
                bitset[word_index] |= 1ULL << bit_index
                centroids[i] = X[j]
                break

    # Allocate per-cell minimum distances
    min_distances_buffer = numa_vector[float](num_threads)
    min_distances_buffer.resize(num_cells)
    min_distances = <float[:num_cells]> min_distances_buffer.data()

    # Bind internal buffers for any omitted outputs; callers that only need
    # the final centroids (such as `harmonize()`) pass `None` for
    # `cluster_labels` and `num_cells_per_cluster` to skip the final E-step.
    if not need_final_e:
        internal_labels_buffer = numa_vector[unsigned_](num_threads)
        internal_labels_buffer.resize(num_cells)
        cluster_labels = <unsigned[:num_cells]> internal_labels_buffer.data()

    if num_cells_per_cluster is None:
        internal_counts_buffer.resize(num_clusters)
        num_cells_per_cluster = \
            <unsigned[:num_clusters]> internal_counts_buffer.data()

    if use_block_m_step:
        block_centroids_buffer.resize(
            <unsigned long long> num_m_step_blocks * num_clusters *
            num_dimensions)
        block_centroids = \
            <float[:num_m_step_blocks, :num_clusters, :num_dimensions]> \
            block_centroids_buffer.data()
        block_counts_buffer.resize(
            <unsigned long long> num_m_step_blocks * num_clusters)
        block_counts = <unsigned[:num_m_step_blocks, :num_clusters]> \
            block_counts_buffer.data()
    if need_final_e or not use_block_m_step:
        offsets_buffer.resize(num_clusters + 1)
        offsets = <unsigned[:num_clusters + 1]> offsets_buffer.data()
        sorted_cells_buffer = numa_vector[unsigned_](num_threads)
        sorted_cells_buffer.resize(num_cells)
        sorted_cells = <unsigned[:num_cells]> sorted_cells_buffer.data()

    if need_norms:
        block_norm_sums_buffer.resize(num_blocks)
        block_norm_sums = <double[:num_blocks]> block_norm_sums_buffer.data()

    # Quantize `X` once (for the 8-bit E-step) and, when early-stopping
    # convergence checks can fire (`num_kmeans_iterations > 2`), accumulate
    # `sum_of_squared_norms` deterministically in fixed-size blocks.
    if use_8bit:
        quantized_X_buffer = numa_vector[signed_char_](num_threads)
        quantized_X_buffer.resize(num_cells * padded_dimensions)
        quantized_X = <signed char[:num_cells, :padded_dimensions]> \
            quantized_X_buffer.data()
        query_scales_buffer = numa_vector[float](num_threads)
        query_scales_buffer.resize(num_cells)
        query_scales = <float[:num_cells]> query_scales_buffer.data()
        query_sums_buffer = numa_vector[int](num_threads)
        query_sums_buffer.resize(num_cells)
        query_sums = <int[:num_cells]> query_sums_buffer.data()
        centroid_panels_buffer.resize(
            <unsigned long long> num_centroid_panels * num_quads * 64)
        centroid_panels = <unsigned char[
            :<unsigned long long> num_centroid_panels * num_quads * 64]> \
            centroid_panels_buffer.data()
        centroid_scales_buffer.resize(
            <unsigned long long> num_centroid_panels * 16)
        centroid_scales = <float[
            :<unsigned long long> num_centroid_panels * 16]> \
            centroid_scales_buffer.data()
        centroid_norms_buffer.resize(
            <unsigned long long> num_centroid_panels * 16)
        centroid_norms = <float[
            :<unsigned long long> num_centroid_panels * 16]> \
            centroid_norms_buffer.data()
        for block_index in prange(num_blocks, nogil=True,
                                  num_threads=num_threads):
            block_start = <unsigned long long> block_index * block_size
            block_end = min(block_start + block_size, num_cells)
            block_sum = 0
            for cell_index in range(block_start, block_end):
                squared_norm = quantize_query(
                    &X[cell_index, 0], NULL, num_dimensions, padded_dimensions,
                    &quantized_X[cell_index, 0], query_scales[cell_index],
                    query_sums[cell_index])
                if need_norms:
                    block_sum = block_sum + <double> squared_norm
            if need_norms:
                block_norm_sums[block_index] = block_sum
    else:
        cluster_tile_size = 1024 * 1024 / (fp32_chunk_size * sizeof(float))
        if cluster_tile_size == 0:
            cluster_tile_size = 1
        if cluster_tile_size > num_clusters:
            cluster_tile_size = num_clusters
        centroid_norms_fp32_buffer.resize(num_clusters)
        centroid_norms_fp32 = \
            <float[:num_clusters]> centroid_norms_fp32_buffer.data()
        if need_norms:
            for block_index in prange(num_blocks, nogil=True,
                                      num_threads=num_threads):
                block_start = <unsigned long long> block_index * block_size
                block_end = min(block_start + block_size, num_cells)
                block_sum = 0
                for cell_index in range(block_start, block_end):
                    squared_norm = X[cell_index, 0] * X[cell_index, 0]
                    for j in range(1, num_dimensions):
                        squared_norm = squared_norm + \
                            X[cell_index, j] * X[cell_index, j]
                    block_sum = block_sum + <double> squared_norm
                block_norm_sums[block_index] = block_sum

    if need_norms:
        for block_index in range(num_blocks):
            sum_of_squared_norms += block_norm_sums[block_index]

    # 1. Run the E and M steps of Lloyd's algorithm for up to
    # `num_kmeans_iterations` iterations, updating `centroids` in place.
    iteration = 0
    while True:
        num_empty = 0
        with nogil:
            if use_8bit:
                e_step_8bit(quantized_X, query_scales, query_sums, centroids,
                            centroid_panels, centroid_scales, centroid_norms,
                            cluster_labels, min_distances, num_dimensions,
                            num_quads, padded_dimensions, block_size,
                            num_threads)
            else:
                e_step_fp32(X, centroids, centroid_norms_fp32, cluster_labels,
                            min_distances, fp32_chunk_size, cluster_tile_size,
                            num_threads)

            if use_block_m_step:
                # For small K (e.g. Harmony's K <= 100), accumulate per-block
                # sums in a fixed number of contiguous cell blocks so `X` is
                # read sequentially and NUMA-locally across all threads, then
                # reduce in ascending block order for bit-exact determinism.
                for attempt in range(2):
                    for block_index in prange(num_m_step_blocks,
                                              num_threads=num_threads):
                        block_start = <unsigned long long> block_index * \
                            num_cells / num_m_step_blocks
                        block_end = <unsigned long long> (block_index + 1) * \
                            num_cells / num_m_step_blocks
                        memset(&block_counts[block_index, 0], 0,
                               num_clusters * sizeof(unsigned))
                        memset(&block_centroids[block_index, 0, 0], 0,
                               <unsigned long long> num_clusters *
                               num_dimensions * sizeof(float))
                        for cell_index in range(block_start, block_end):
                            cluster = cluster_labels[cell_index]
                            block_counts[block_index, cluster] += 1
                            for d in range(num_dimensions):
                                block_centroids[block_index, cluster, d] = \
                                    block_centroids[block_index, cluster, d] \
                                    + X[cell_index, d]
                    any_empty = False
                    for cluster in range(num_clusters):
                        num_cells_per_cluster[cluster] = 0
                        for block_index in range(num_m_step_blocks):
                            num_cells_per_cluster[cluster] += \
                                block_counts[block_index, cluster]
                        if num_cells_per_cluster[cluster] == 0:
                            any_empty = True
                    if not any_empty or attempt == 1:
                        break
                    num_empty = relocate_empty_clusters(
                        X, cluster_labels, centroids, num_cells_per_cluster)
                    if num_empty:
                        break
                if not num_empty:
                    for cluster in prange(num_clusters,
                                          num_threads=num_threads):
                        for d in range(num_dimensions):
                            centroids[cluster, d] = 0
                        for block_index in range(num_m_step_blocks):
                            if block_counts[block_index, cluster]:
                                for d in range(num_dimensions):
                                    centroids[cluster, d] = \
                                        centroids[cluster, d] + \
                                        block_centroids[
                                            block_index, cluster, d]
                        inv_count = <float> 1 / num_cells_per_cluster[cluster]
                        for d in range(num_dimensions):
                            centroids[cluster, d] = \
                                centroids[cluster, d] * inv_count
            else:
                # Deterministic parallel counting-sort M-step: updates
                # `centroids` in place using exact FP32 summation in ascending
                # cell-index order (eliminating the per-chunk and
                # `centroids_new` buffers).
                counting_sort_labels(cluster_labels, num_cells_per_cluster,
                                     offsets, sorted_cells, True, num_threads)

                any_empty = False
                for i in range(num_clusters):
                    if num_cells_per_cluster[i] == 0:
                        any_empty = True
                        break

                if any_empty:
                    num_empty = relocate_empty_clusters(
                        X, cluster_labels, centroids, num_cells_per_cluster)
                    if not num_empty:
                        counting_sort_labels(
                            cluster_labels, num_cells_per_cluster, offsets,
                            sorted_cells, True, num_threads)

                if not num_empty:
                    for cluster in prange(num_clusters,
                                          num_threads=num_threads):
                        start = offsets[cluster]
                        end = offsets[cluster + 1]
                        for d in range(num_dimensions):
                            centroids[cluster, d] = 0
                        for index in range(start, end):
                            cell = sorted_cells[index]
                            for d in range(num_dimensions):
                                centroids[cluster, d] = \
                                    centroids[cluster, d] + X[cell, d]
                        inv_count = <float> 1 / (end - start)
                        for d in range(num_dimensions):
                            centroids[cluster, d] = \
                                centroids[cluster, d] * inv_count

            if not num_empty and need_norms and \
                    iteration + 1 < num_kmeans_iterations:
                for block_index in prange(num_blocks, num_threads=num_threads):
                    block_start = <unsigned long long> block_index * block_size
                    block_end = min(block_start + block_size, num_cells)
                    block_sum = 0
                    for cell_index in range(block_start, block_end):
                        block_sum = block_sum + \
                            <double> min_distances[cell_index]
                    block_norm_sums[block_index] = block_sum
                total_min_distance = sum_of_squared_norms
                for block_index in range(num_blocks):
                    total_min_distance += block_norm_sums[block_index]

        if num_empty:
            error_message = (
                f'num_clusters ({num_clusters:,}) is greater than the number '
                f'of cells with distinct principal component loadings '
                f'({num_cells - num_empty:,}); decrease num_clusters')
            raise ValueError(error_message)

        PyErr_CheckSignals()

        iteration += 1
        if iteration >= num_kmeans_iterations:
            break

        if need_norms:
            if iteration > 1 and \
                    old_total_min_distance - total_min_distance < \
                    <double> tolerance * old_total_min_distance:
                break
            old_total_min_distance = total_min_distance

    # 2. Run one last E-step against the final centroids if the caller needs
    # cluster assignments and cluster sizes.
    if need_final_e:
        with nogil:
            if use_8bit:
                e_step_8bit(quantized_X, query_scales, query_sums, centroids,
                            centroid_panels, centroid_scales, centroid_norms,
                            cluster_labels, min_distances, num_dimensions,
                            num_quads, padded_dimensions, block_size,
                            num_threads)
            else:
                e_step_fp32(X, centroids, centroid_norms_fp32, cluster_labels,
                            min_distances, fp32_chunk_size, cluster_tile_size,
                            num_threads)
            counting_sort_labels(cluster_labels, num_cells_per_cluster,
                                 offsets, sorted_cells, False, num_threads)

    return iteration
