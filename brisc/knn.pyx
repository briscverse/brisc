# Functionality for k-nearest neighbor search

import numpy as np
from cython.parallel cimport parallel, prange, threadid
from libc.float cimport FLT_MAX
from libc.limits cimport UINT_MAX
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport SigintChecker, max_heap_replace_top, max_heap_sort, \
    partial_distances, sort, upper_bound
from .numa cimport numa_vector, uninitialized_vector
from .simd cimport counting_sort_labels, has_int8_simd, pack_block_16, \
    quantize_query, scan_panels_topk, simd_num_quads
from .types cimport signed_char_, unsigned_, unsigned_char_


cdef inline unsigned morton_spread_10(unsigned value) noexcept nogil:
    # Spread 10 bits of `value` across 30 bits with 2 zero bits between each
    # bit for 3D Z-order (Morton) indexing.
    value = value & 0x3FF
    value = (value | (value << 16)) & 0x030000FF
    value = (value | (value << 8)) & 0x0300F00F
    value = (value | (value << 4)) & 0x030C30C3
    value = (value | (value << 2)) & 0x09249249
    return value


def sort_clusters(unsigned[::1] cluster_labels,
                  const float[:, ::1] centroids,
                  const unsigned[::1] num_cells_per_cluster,
                  unsigned num_threads):
    # Remove any empty clusters, order the remaining clusters along a 3D Morton
    # (Z-order) curve on `(PC1, PC2, PC3)` for spatial cache/NUMA locality, and
    # return `(sorted_order, centroids_sorted, counts_sorted)` via a
    # deterministic parallel counting sort.
    cdef unsigned long long i, num_cells = cluster_labels.shape[0]
    cdef unsigned num_clusters = centroids.shape[0], \
        num_dimensions = centroids.shape[1]
    cdef unsigned cluster, dimension, num_morton_dims, num_non_empty, position
    cdef float low[3]
    cdef float high[3]
    cdef float inv_span[3]
    cdef float value
    cdef unsigned quantized[3]
    cdef unsigned morton_code
    cdef uninitialized_vector[unsigned_] non_empty_ids, remap, offsets_buffer
    cdef uninitialized_vector[unsigned long long] keys

    non_empty_ids.reserve(num_clusters)
    for cluster in range(num_clusters):
        if num_cells_per_cluster[cluster] > 0:
            non_empty_ids.push_back(cluster)
    num_non_empty = non_empty_ids.size()

    keys.resize(num_non_empty)
    if num_non_empty > 1:
        num_morton_dims = min(3, num_dimensions)
        for dimension in range(num_morton_dims):
            low[dimension] = FLT_MAX
            high[dimension] = -FLT_MAX
            for position in range(num_non_empty):
                value = centroids[non_empty_ids[position], dimension]
                if value < low[dimension]:
                    low[dimension] = value
                if value > high[dimension]:
                    high[dimension] = value
            inv_span[dimension] = \
                <float> 1023 / (high[dimension] - low[dimension]) \
                if high[dimension] > low[dimension] else <float> 0
        for position in range(num_non_empty):
            cluster = non_empty_ids[position]
            for dimension in range(num_morton_dims):
                value = (centroids[cluster, dimension] - low[dimension]) * \
                    inv_span[dimension]
                quantized[dimension] = \
                    <unsigned> min(max(value, <float> 0), <float> 1023)
            if num_morton_dims == 1:
                morton_code = quantized[0]
            elif num_morton_dims == 2:
                morton_code = morton_spread_10(quantized[0]) | \
                    (morton_spread_10(quantized[1]) << 1)
            else:
                morton_code = morton_spread_10(quantized[0]) | \
                    (morton_spread_10(quantized[1]) << 1) | \
                    (morton_spread_10(quantized[2]) << 2)
            keys[position] = (<unsigned long long> morton_code << 32) | cluster
        sort(keys.data(), keys.data() + num_non_empty)
    else:
        keys[0] = non_empty_ids[0]

    centroids_out = np.empty((num_non_empty, num_dimensions), dtype=np.float32)
    counts_out = np.empty(num_non_empty, dtype=np.uint32)
    sorted_order = np.empty(num_cells, dtype=np.uint32)
    cdef float[:, ::1] centroids_view = centroids_out
    cdef unsigned[::1] counts_view = counts_out
    cdef unsigned[::1] sorted_order_view = sorted_order
    cdef unsigned[::1] offsets

    remap.resize(num_clusters)
    for position in range(num_non_empty):
        cluster = keys[position]
        remap[cluster] = position
        memcpy(&centroids_view[position, 0], &centroids[cluster, 0],
               num_dimensions * sizeof(float))
        counts_view[position] = num_cells_per_cluster[cluster]

    offsets_buffer.resize(num_non_empty + 1)
    offsets = <unsigned[:num_non_empty + 1]> offsets_buffer.data()
    with nogil:
        for i in prange(num_cells, num_threads=num_threads):
            cluster_labels[i] = remap[cluster_labels[i]]
        counting_sort_labels(
            cluster_labels, counts_view, offsets, sorted_order_view, True,
            num_threads)
    return sorted_order, centroids_out, counts_out


def invert_permutation(const unsigned[::1] permutation, unsigned num_threads):
    cdef unsigned long long i, num_items = permutation.shape[0]
    inverse = np.empty(num_items, dtype=np.uint32)
    cdef unsigned[::1] inverse_view = inverse
    for i in prange(num_items, nogil=True, num_threads=num_threads):
        inverse_view[permutation[i]] = i
    return inverse


cdef inline void vote_cell_type(
        const unsigned query_index,
        unsigned[:, ::1] neighbors,
        const unsigned row_index,
        const unsigned[::1] original_cell_type_column,
        const unsigned num_neighbors,
        unsigned[:, ::1] thread_counts,
        const unsigned thread_index,
        unsigned[::1] cell_types,
        float[::1] confidences,
        unsigned[::1] next_best_cell_types,
        float[::1] next_best_confidences,
        const bint next_best) noexcept nogil:
    # Vote over a query's `num_neighbors` nearest neighbors using sparse-reset
    # counting, breaking ties in favor of the smallest cell-type code (most
    # common in the reference). Reuses `neighbors[row_index]` in place to store
    # the distinct cell types seen (`num_seen <= j` at every step).
    cdef unsigned j, cell_type, count, num_seen = 0, \
        most_common_cell_type = 0, second_most_common_cell_type = 0, \
        max_count = 0, second_max_count = 0
    cdef float inv_num_neighbors = <float> 1 / num_neighbors
    for j in range(num_neighbors):
        cell_type = original_cell_type_column[neighbors[row_index, j]]
        if thread_counts[thread_index, cell_type] == 0:
            neighbors[row_index, num_seen] = cell_type
            num_seen += 1
        thread_counts[thread_index, cell_type] += 1
    for j in range(num_seen):
        cell_type = neighbors[row_index, j]
        count = thread_counts[thread_index, cell_type]
        thread_counts[thread_index, cell_type] = 0
        if count > max_count or (
                count == max_count and cell_type < most_common_cell_type):
            second_max_count = max_count
            second_most_common_cell_type = most_common_cell_type
            max_count = count
            most_common_cell_type = cell_type
        elif count > second_max_count or (
                count == second_max_count and
                cell_type < second_most_common_cell_type):
            second_max_count = count
            second_most_common_cell_type = cell_type
    cell_types[query_index] = most_common_cell_type
    confidences[query_index] = max_count * inv_num_neighbors
    if next_best:
        if second_max_count == 0:
            second_most_common_cell_type = \
                1 if most_common_cell_type == 0 else 0
        next_best_cell_types[query_index] = second_most_common_cell_type
        next_best_confidences[query_index] = \
            second_max_count * inv_num_neighbors


cdef void search_8bit(const float[:, ::1] Q,
                      const float[:, ::1] X,
                      const unsigned[::1] sorted_order,
                      const float[:, ::1] centroids,
                      const unsigned[::1] cluster_offsets,
                      unsigned[:, ::1] neighbors,
                      float[:, ::1] distances,
                      const unsigned[::1] original_cell_type_column,
                      unsigned[:, ::1] thread_counts,
                      unsigned[::1] cell_types,
                      float[::1] confidences,
                      unsigned[::1] next_best_cell_types,
                      float[::1] next_best_confidences,
                      const unsigned num_neighbors,
                      const unsigned num_clusters_searched,
                      const unsigned num_threads):
    # Shared fused 8-bit kNN engine for `knn()` (`neighbors is not None`) and
    # `label_transfer()` (`neighbors is None`). Each block of queries is
    # processed end-to-end in L2-resident thread-local scratch:
    # 1. Rank `num_clusters_searched` nearest centroids (eliminating the
    #    multi-GB `nearest_clusters` array).
    # 2. Group `(cluster, query)` pairs and scan candidate clusters in
    #    descending query-count order in 8-bit to shortlist `num_candidates`
    #    candidates per query.
    # 3. Exact FP32 rerank of each query's shortlist into `neighbors` and
    #    `distances` (for `knn()`), or into an L1-resident per-thread heap
    #    followed immediately by label voting (for `label_transfer()`).
    cdef unsigned long long num_Q = Q.shape[0], num_pairs, pair_index, \
        next_pair_index
    cdef unsigned num_dimensions = X.shape[1], \
        num_clusters = centroids.shape[0]
    cdef unsigned num_quads = simd_num_quads(num_dimensions), \
        padded_dimensions = num_quads * 4
    cdef unsigned query_tile_size = 64
    cdef unsigned block_size = min(1024ULL, num_Q)
    cdef unsigned num_blocks = (num_Q + block_size - 1) / block_size
    cdef unsigned num_centroid_panels = (num_clusters + 15) // 16
    cdef unsigned num_candidates = num_neighbors + max(6, num_neighbors >> 2)
    cdef unsigned neighbors_stride = ((num_neighbors + 15) >> 4) << 4
    cdef bint has_own, is_self = neighbors is not None, \
        next_best = next_best_cell_types is not None
    cdef unsigned cluster, cluster_index, panel_index, num_valid, \
        cluster_start, cluster_size, panel_start, num_cluster_panels, \
        thread_index, block_index, block_start, num_queries_in_block, \
        own_cluster, own_panel, split_cluster, sub_start, sub_size, i, j, k, \
        tile_index, num_runs, run_index, num_queries_in_cluster, \
        cluster_label, tile_start, tile_size, query_index_in_block, \
        query_index, row_index, candidate_id, total_panels
    cdef float squared_distance, difference
    cdef SigintChecker checker
    cdef uninitialized_vector[unsigned_char_] centroid_panels_buffer
    cdef uninitialized_vector[float] centroid_scales_buffer, \
        centroid_norms_buffer, thread_distances_buffer
    cdef uninitialized_vector[unsigned_] cluster_panel_offsets_buffer, \
        thread_neighbors_buffer
    cdef numa_vector[unsigned_char_] panel_data_buffer
    cdef numa_vector[float] panel_scales_buffer, panel_norms_buffer
    cdef unsigned char[::1] centroid_panels, panel_data
    cdef float[::1] centroid_scales, centroid_norms, panel_scales, panel_norms
    cdef unsigned[::1] cluster_panel_offsets
    cdef vector[uninitialized_vector[unsigned long long]] thread_pairs, \
        thread_runs
    cdef vector[uninitialized_vector[unsigned_]] thread_nearest_clusters, \
        thread_candidate_indices, thread_query_self_ids, thread_query_heap_rows
    cdef vector[uninitialized_vector[float]] thread_nearest_distances, \
        thread_candidate_distances, thread_query_scales, thread_query_norms
    cdef vector[uninitialized_vector[signed_char_]] thread_quantized_queries
    cdef vector[uninitialized_vector[int]] thread_query_sums

    centroid_panels_buffer.resize(
        <unsigned long long> num_centroid_panels * num_quads * 64)
    centroid_scales_buffer.resize(
        <unsigned long long> num_centroid_panels * 16)
    centroid_norms_buffer.resize(<unsigned long long> num_centroid_panels * 16)
    centroid_panels = <unsigned char[
        :<unsigned long long> num_centroid_panels * num_quads * 64]> \
        centroid_panels_buffer.data()
    centroid_scales = <float[:<unsigned long long> num_centroid_panels * 16]> \
        centroid_scales_buffer.data()
    centroid_norms = <float[:<unsigned long long> num_centroid_panels * 16]> \
        centroid_norms_buffer.data()

    cluster_panel_offsets_buffer.resize(num_clusters + 1)
    cluster_panel_offsets = \
        <unsigned[:num_clusters + 1]> cluster_panel_offsets_buffer.data()
    cluster_panel_offsets[0] = 0
    for cluster in range(num_clusters):
        cluster_panel_offsets[cluster + 1] = cluster_panel_offsets[cluster] + \
            ((cluster_offsets[cluster + 1] - cluster_offsets[cluster] + 15) >>
             4)
    total_panels = cluster_panel_offsets[num_clusters]

    panel_data_buffer = numa_vector[unsigned_char_](num_threads)
    panel_scales_buffer = numa_vector[float](num_threads)
    panel_norms_buffer = numa_vector[float](num_threads)
    panel_data_buffer.resize(
        <unsigned long long> total_panels * num_quads * 64)
    panel_scales_buffer.resize(<unsigned long long> total_panels * 16)
    panel_norms_buffer.resize(<unsigned long long> total_panels * 16)
    panel_data = <unsigned char[
        :<unsigned long long> total_panels * num_quads * 64]> \
        panel_data_buffer.data()
    panel_scales = <float[:<unsigned long long> total_panels * 16]> \
        panel_scales_buffer.data()
    panel_norms = <float[:<unsigned long long> total_panels * 16]> \
        panel_norms_buffer.data()

    # Allocate each thread's scratch buffers outside the parallel region, since
    # allocating inside it would make every thread acquire the GIL at the start
    # of the region. The buffers are uninitialized, so each thread is still the
    # first to touch its own.
    thread_pairs.resize(num_threads)
    thread_runs.resize(num_threads)
    thread_nearest_clusters.resize(num_threads)
    thread_nearest_distances.resize(num_threads)
    thread_candidate_indices.resize(num_threads)
    thread_candidate_distances.resize(num_threads)
    thread_quantized_queries.resize(num_threads)
    thread_query_scales.resize(num_threads)
    thread_query_norms.resize(num_threads)
    thread_query_sums.resize(num_threads)
    thread_query_self_ids.resize(num_threads)
    thread_query_heap_rows.resize(num_threads)
    for thread_index in range(num_threads):
        thread_pairs[thread_index].resize(
            <unsigned long long> block_size * num_clusters_searched)
        thread_runs[thread_index].resize(
            <unsigned long long> block_size * num_clusters_searched)
        thread_nearest_clusters[thread_index].resize(
            <unsigned long long> block_size * num_clusters_searched)
        thread_nearest_distances[thread_index].resize(
            <unsigned long long> block_size * num_clusters_searched)
        thread_candidate_indices[thread_index].resize(
            <unsigned long long> block_size * num_candidates)
        thread_candidate_distances[thread_index].resize(
            <unsigned long long> block_size * num_candidates)
        thread_quantized_queries[thread_index].resize(
            256ULL * padded_dimensions)
        thread_query_scales[thread_index].resize(256)
        thread_query_norms[thread_index].resize(256)
        thread_query_sums[thread_index].resize(256)
        thread_query_self_ids[thread_index].resize(256)
        thread_query_heap_rows[thread_index].resize(256)
    if not is_self:
        thread_neighbors_buffer.resize(
            <unsigned long long> num_threads * neighbors_stride)
        thread_distances_buffer.resize(
            <unsigned long long> num_threads * neighbors_stride)
        neighbors = <unsigned[:num_threads, :neighbors_stride]> \
            thread_neighbors_buffer.data()
        distances = <float[:num_threads, :neighbors_stride]> \
            thread_distances_buffer.data()

    with SigintChecker() as checker, nogil:
        if num_clusters_searched < num_clusters:
            for panel_index in prange(num_centroid_panels,
                                      num_threads=num_threads):
                num_valid = 16 if panel_index * 16 + 16 <= num_clusters \
                    else num_clusters - panel_index * 16
                pack_block_16(
                    &centroids[0, 0], NULL,
                    <unsigned long long> panel_index * 16, num_valid,
                    num_dimensions, num_quads,
                    &centroid_panels[
                        <unsigned long long> panel_index * num_quads * 64],
                    &centroid_scales[<unsigned long long> panel_index * 16],
                    &centroid_norms[<unsigned long long> panel_index * 16])

        for cluster_index in prange(num_clusters, num_threads=num_threads):
            cluster_start = cluster_offsets[cluster_index]
            cluster_size = cluster_offsets[cluster_index + 1] - cluster_start
            panel_start = cluster_panel_offsets[cluster_index]
            num_cluster_panels = \
                cluster_panel_offsets[cluster_index + 1] - panel_start
            for panel_index in range(num_cluster_panels):
                num_valid = 16 if panel_index * 16 + 16 <= cluster_size \
                    else cluster_size - panel_index * 16
                pack_block_16(
                    &X[0, 0], &centroids[cluster_index, 0],
                    <unsigned long long> cluster_start + panel_index * 16,
                    num_valid, num_dimensions, num_quads,
                    &panel_data[<unsigned long long>(
                        panel_start + panel_index) * num_quads * 64],
                    &panel_scales[
                        <unsigned long long>(panel_start + panel_index) * 16],
                    &panel_norms[
                        <unsigned long long>(panel_start + panel_index) * 16])

        with parallel(num_threads=num_threads):
            thread_index = threadid()
            for block_index in prange(num_blocks, schedule='guided'):
                block_start = block_index * block_size
                num_queries_in_block = num_Q - block_start \
                    if block_start + block_size > num_Q else block_size

                # 1. Rank `num_clusters_searched` nearest centroids into
                # thread-local scratch (256 KB for block_size=1024, p=64)
                if num_clusters_searched == num_clusters:
                    for i in range(num_queries_in_block):
                        for j in range(num_clusters):
                            thread_nearest_clusters[thread_index][
                                <unsigned long long> i *
                                num_clusters_searched + j] = j
                else:
                    if is_self:
                        own_cluster = upper_bound(
                            &cluster_offsets[1],
                            &cluster_offsets[0] + num_clusters + 1,
                            block_start) - &cluster_offsets[1]
                        own_panel = own_cluster >> 4
                        split_cluster = own_panel << 4
                    else:
                        own_cluster = 0
                        own_panel = 0
                        split_cluster = 0

                    sub_start = 0
                    while sub_start < num_queries_in_block:
                        sub_size = min(256, num_queries_in_block - sub_start)
                        for i in range(sub_size):
                            quantize_query(
                                &Q[block_start + sub_start + i, 0], NULL,
                                num_dimensions, padded_dimensions,
                                &thread_quantized_queries[thread_index][
                                    <unsigned long long> i *
                                    padded_dimensions],
                                thread_query_scales[thread_index][i],
                                thread_query_sums[thread_index][i])
                            for j in range(num_clusters_searched):
                                thread_nearest_clusters[thread_index][
                                    <unsigned long long>(sub_start + i) *
                                    num_clusters_searched + j] = UINT_MAX
                                thread_nearest_distances[thread_index][
                                    <unsigned long long>(sub_start + i) *
                                    num_clusters_searched + j] = FLT_MAX
                        scan_panels_topk(
                            sub_size,
                            thread_quantized_queries[thread_index].data(),
                            padded_dimensions,
                            thread_query_scales[thread_index].data(), NULL,
                            thread_query_sums[thread_index].data(), NULL, NULL,
                            &thread_nearest_clusters[thread_index][
                                <unsigned long long> sub_start *
                                num_clusters_searched],
                            &thread_nearest_distances[thread_index][
                                <unsigned long long> sub_start *
                                num_clusters_searched],
                            num_clusters_searched,
                            &centroid_panels[
                                <unsigned long long> own_panel *
                                num_quads * 64],
                            &centroid_scales[
                                <unsigned long long> own_panel * 16],
                            &centroid_norms[
                                <unsigned long long> own_panel * 16],
                            split_cluster, num_clusters - split_cluster,
                            num_quads)
                        if split_cluster > 0:
                            scan_panels_topk(
                                sub_size,
                                thread_quantized_queries[thread_index].data(),
                                padded_dimensions,
                                thread_query_scales[thread_index].data(), NULL,
                                thread_query_sums[thread_index].data(), NULL,
                                NULL,
                                &thread_nearest_clusters[thread_index][
                                    <unsigned long long> sub_start *
                                    num_clusters_searched],
                                &thread_nearest_distances[thread_index][
                                    <unsigned long long> sub_start *
                                    num_clusters_searched],
                                num_clusters_searched,
                                &centroid_panels[0], &centroid_scales[0],
                                &centroid_norms[0], 0, split_cluster,
                                num_quads)
                        sub_start = sub_start + sub_size

                    if is_self:
                        for i in range(num_queries_in_block):
                            while own_cluster + 1 < num_clusters and \
                                    block_start + i >= \
                                    cluster_offsets[own_cluster + 1]:
                                own_cluster = own_cluster + 1
                            has_own = False
                            for j in range(num_clusters_searched):
                                if thread_nearest_clusters[thread_index][
                                        <unsigned long long> i *
                                        num_clusters_searched + j] == \
                                        own_cluster:
                                    has_own = True
                                    break
                            if not has_own:
                                # Overwrite slot 0 (max-heap root = farthest)
                                thread_nearest_clusters[thread_index][
                                    <unsigned long long> i *
                                    num_clusters_searched] = own_cluster

                # 2. Group `(cluster, query)` pairs and scan clusters in
                # descending query-count order so heavily shared clusters
                # tighten heaps early
                for i in range(num_queries_in_block):
                    for j in range(num_candidates):
                        thread_candidate_indices[thread_index][
                            <unsigned long long> i * num_candidates + j] = \
                            UINT_MAX
                        thread_candidate_distances[thread_index][
                            <unsigned long long> i * num_candidates + j] = \
                            FLT_MAX

                num_pairs = <unsigned long long> num_queries_in_block * \
                    num_clusters_searched
                for i in range(num_queries_in_block):
                    for j in range(num_clusters_searched):
                        thread_pairs[thread_index][
                            <unsigned long long> i *
                            num_clusters_searched + j] = \
                            (<unsigned long long> thread_nearest_clusters[
                                thread_index][
                                    <unsigned long long> i *
                                    num_clusters_searched + j] << 32) | i
                sort(thread_pairs[thread_index].data(),
                     thread_pairs[thread_index].data() + num_pairs)

                num_runs = 0
                pair_index = 0
                while pair_index < num_pairs:
                    cluster_label = \
                        thread_pairs[thread_index][pair_index] >> 32
                    next_pair_index = pair_index + 1
                    while next_pair_index < num_pairs and (
                            thread_pairs[thread_index][
                                next_pair_index] >> 32) == cluster_label:
                        next_pair_index = next_pair_index + 1
                    num_queries_in_cluster = next_pair_index - pair_index
                    thread_runs[thread_index][num_runs] = \
                        (<unsigned long long>(
                            UINT_MAX - num_queries_in_cluster) << 32) | \
                        pair_index
                    num_runs = num_runs + 1
                    pair_index = next_pair_index
                sort(thread_runs[thread_index].data(),
                     thread_runs[thread_index].data() + num_runs)

                for run_index in range(num_runs):
                    pair_index = \
                        thread_runs[thread_index][run_index] & UINT_MAX
                    num_queries_in_cluster = UINT_MAX - (
                        thread_runs[thread_index][run_index] >> 32)
                    cluster_label = \
                        thread_pairs[thread_index][pair_index] >> 32
                    cluster_start = cluster_offsets[cluster_label]
                    cluster_size = \
                        cluster_offsets[cluster_label + 1] - cluster_start
                    panel_start = cluster_panel_offsets[cluster_label]
                    tile_start = 0
                    while tile_start < num_queries_in_cluster:
                        tile_size = min(query_tile_size,
                                        num_queries_in_cluster - tile_start)
                        for tile_index in range(tile_size):
                            query_index_in_block = thread_pairs[thread_index][
                                pair_index + tile_start + tile_index]
                            query_index = block_start + query_index_in_block
                            thread_query_norms[thread_index][tile_index] = \
                                quantize_query(
                                    &Q[query_index, 0],
                                    &centroids[cluster_label, 0],
                                    num_dimensions, padded_dimensions,
                                    &thread_quantized_queries[thread_index][
                                        <unsigned long long> tile_index *
                                        padded_dimensions],
                                    thread_query_scales[thread_index][
                                        tile_index],
                                    thread_query_sums[thread_index][
                                        tile_index])
                            if is_self:
                                thread_query_self_ids[thread_index][
                                    tile_index] = query_index
                            thread_query_heap_rows[thread_index][
                                tile_index] = query_index_in_block
                        scan_panels_topk(
                            tile_size,
                            thread_quantized_queries[thread_index].data(),
                            padded_dimensions,
                            thread_query_scales[thread_index].data(),
                            thread_query_norms[thread_index].data(),
                            thread_query_sums[thread_index].data(),
                            thread_query_self_ids[thread_index].data()
                            if is_self else NULL,
                            thread_query_heap_rows[thread_index].data(),
                            thread_candidate_indices[thread_index].data(),
                            thread_candidate_distances[thread_index].data(),
                            num_candidates,
                            &panel_data[
                                <unsigned long long> panel_start *
                                num_quads * 64],
                            &panel_scales[
                                <unsigned long long> panel_start * 16],
                            &panel_norms[
                                <unsigned long long> panel_start * 16],
                            cluster_start, cluster_size, num_quads)
                        tile_start = tile_start + tile_size

                # 3. Exact FP32 rerank of each query's shortlisted candidates
                for i in range(num_queries_in_block):
                    query_index = block_start + i
                    row_index = query_index if is_self else thread_index
                    for j in range(num_neighbors):
                        distances[row_index, j] = FLT_MAX
                    for j in range(num_candidates):
                        candidate_id = thread_candidate_indices[thread_index][
                            <unsigned long long> i * num_candidates + j]
                        if candidate_id == UINT_MAX:
                            continue
                        squared_distance = <float> 0
                        for k in range(num_dimensions):
                            difference = \
                                Q[query_index, k] - X[candidate_id, k]
                            squared_distance = \
                                squared_distance + difference * difference
                        if squared_distance < distances[row_index, 0]:
                            max_heap_replace_top(
                                &neighbors[row_index, 0],
                                &distances[row_index, 0],
                                sorted_order[candidate_id]
                                if is_self else candidate_id,
                                squared_distance, num_neighbors)
                    if is_self:
                        max_heap_sort(&neighbors[row_index, 0],
                                      &distances[row_index, 0], num_neighbors)
                    else:
                        vote_cell_type(
                            query_index, neighbors, row_index,
                            original_cell_type_column, num_neighbors,
                            thread_counts, thread_index, cell_types,
                            confidences, next_best_cell_types,
                            next_best_confidences, next_best)

                # Check for KeyboardInterrupts
                if block_index % 128 == 127 and checker.interrupted():
                    break


cdef void search_fp32(const float[:, ::1] Q,
                      const float[:, ::1] X,
                      const unsigned[::1] sorted_order,
                      const float[:, ::1] centroids,
                      const unsigned[::1] cluster_offsets,
                      const unsigned max_cluster_size,
                      unsigned[:, ::1] neighbors,
                      float[:, ::1] distances,
                      const unsigned[::1] original_cell_type_column,
                      unsigned[:, ::1] thread_counts,
                      unsigned[::1] cell_types,
                      float[::1] confidences,
                      unsigned[::1] next_best_cell_types,
                      float[::1] next_best_confidences,
                      const unsigned num_neighbors,
                      const unsigned num_clusters_searched,
                      const unsigned num_threads):
    # Exact FP32 fallback using BLAS `sgemm` via `partial_distances()`, shared
    # by `knn()` (`neighbors is not None`) and `label_transfer()`
    # (`neighbors is None`) on architectures without 8-bit SIMD or on
    # tiny/low-dimensional inputs.
    cdef unsigned long long num_Q = Q.shape[0], num_X = X.shape[0], \
        num_pairs, pair_index, next_pair_index
    cdef unsigned chunk_size_kmeans = min(4096ULL, num_Q)
    cdef unsigned block_size = min(256ULL, num_Q)
    cdef unsigned i, j, cluster_tile_size, thread_index, chunk_index, start, \
        chunk_num_Q, cluster_index, cluster_label, neighbor, tile_start, \
        current_tile_size, block_index, block_start, num_cells_in_block, \
        query_index_in_block, query_sorted, row_offset, row_index, \
        query_in_cluster_index, num_queries_in_cluster, cluster_start, \
        cluster_size, neighbor_offset, block_offset, block_end, \
        num_dimensions = X.shape[1], num_clusters = centroids.shape[0], \
        num_chunks = (num_Q + chunk_size_kmeans - 1) / chunk_size_kmeans, \
        num_blocks = (num_Q + block_size - 1) / block_size
    cdef bint is_self = neighbors is not None, \
        next_best = next_best_cell_types is not None
    cdef float norm, worst_distance, distance, query_norm, true_distance, \
        block_min_distance
    cdef const float* row
    cdef float* block_distances_pointer
    cdef SigintChecker checker
    cdef uninitialized_vector[float] centroid_norms_buffer, \
        thread_distances_buffer
    cdef uninitialized_vector[unsigned_] thread_neighbors_buffer
    cdef numa_vector[float] centroid_distances_buffer, cell_norms_buffer, \
        query_norms_buffer, thread_block_distances
    cdef numa_vector[unsigned_] nearest_clusters_buffer
    cdef vector[uninitialized_vector[float]] thread_distances, thread_query_Q
    cdef vector[uninitialized_vector[unsigned long long]] thread_pairs
    cdef float[::1] centroid_norms, cell_norms
    cdef const float[::1] query_norms
    cdef float[:, ::1] centroid_distances
    cdef unsigned[:, ::1] nearest_clusters

    centroid_norms_buffer.resize(num_clusters)
    centroid_norms = <float[:num_clusters]> centroid_norms_buffer.data()

    # Pick a size to tile over clusters that keeps the `partial_distances()`
    # output in cache for the subsequent scan, rather than evicting to main
    # memory. Used only in the centroid-ranking phase.
    cluster_tile_size = 1024 * 1024 / (chunk_size_kmeans * sizeof(float))
    if cluster_tile_size == 0:
        cluster_tile_size = 1
    if cluster_tile_size > num_clusters:
        cluster_tile_size = num_clusters

    # Allocate scratch space for each query's nearest clusters and ||X||²
    centroid_distances_buffer = numa_vector[float](num_threads)
    centroid_distances_buffer.resize(num_Q * num_clusters_searched)
    centroid_distances = <float[:num_Q, :num_clusters_searched]> \
        centroid_distances_buffer.data()
    nearest_clusters_buffer = numa_vector[unsigned_](num_threads)
    nearest_clusters_buffer.resize(num_Q * num_clusters_searched)
    nearest_clusters = <unsigned[:num_Q, :num_clusters_searched]> \
        nearest_clusters_buffer.data()
    cell_norms_buffer = numa_vector[float](num_threads)
    cell_norms_buffer.resize(num_X)
    cell_norms = <float[:num_X]> cell_norms_buffer.data()

    if is_self:
        query_norms = cell_norms
    else:
        query_norms_buffer = numa_vector[float](num_threads)
        query_norms_buffer.resize(num_Q)
        query_norms = <const float[:num_Q]> query_norms_buffer.data()
        thread_neighbors_buffer.resize(
            <unsigned long long> num_threads * block_size * num_neighbors)
        thread_distances_buffer.resize(
            <unsigned long long> num_threads * block_size * num_neighbors)
        neighbors = <unsigned[:<unsigned long long> num_threads * block_size,
                              :num_neighbors]> \
            thread_neighbors_buffer.data()
        distances = <float[:<unsigned long long> num_threads * block_size,
                           :num_neighbors]> \
            thread_distances_buffer.data()

    with SigintChecker() as checker, nogil:
        # Calculate the squared L2 norms of centroids (||C||²) and cells
        # (||X||², and ||Q||² when `not is_self`)
        for i in prange(num_clusters, num_threads=num_threads):
            norm = centroids[i, 0] * centroids[i, 0]
            for j in range(1, num_dimensions):
                norm = norm + centroids[i, j] * centroids[i, j]
            centroid_norms[i] = norm

        for i in prange(num_X, num_threads=num_threads):
            norm = X[i, 0] * X[i, 0]
            for j in range(1, num_dimensions):
                norm = norm + X[i, j] * X[i, j]
            cell_norms[i] = norm

        if not is_self:
            for i in prange(num_Q, num_threads=num_threads):
                norm = Q[i, 0] * Q[i, 0]
                for j in range(1, num_dimensions):
                    norm = norm + Q[i, j] * Q[i, j]
                query_norms_buffer[i] = norm

        # Find the `num_clusters_searched` nearest centroids of each query,
        # storing their indices in `nearest_clusters`. Allocate outside the
        # parallel region, since allocating inside would make each thread
        # acquire the GIL.
        thread_distances.resize(num_threads)
        for thread_index in range(num_threads):
            thread_distances[thread_index].resize(
                <unsigned long long> chunk_size_kmeans * cluster_tile_size)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            for chunk_index in prange(num_chunks):
                start = chunk_index * chunk_size_kmeans
                chunk_num_Q = num_Q - start \
                    if chunk_index == num_chunks - 1 else chunk_size_kmeans

                for i in range(chunk_num_Q):
                    for j in range(num_clusters_searched):
                        centroid_distances[start + i, j] = FLT_MAX

                tile_start = 0
                while tile_start < num_clusters:
                    current_tile_size = cluster_tile_size \
                        if tile_start + cluster_tile_size <= num_clusters \
                        else num_clusters - tile_start

                    partial_distances(
                        &Q[start, 0], &centroids[tile_start, 0],
                        &centroid_norms[tile_start],
                        thread_distances[thread_index].data(), chunk_num_Q,
                        current_tile_size, cluster_tile_size, num_dimensions)
                    for i in range(chunk_num_Q):
                        worst_distance = centroid_distances[start + i, 0]
                        for cluster_index in range(current_tile_size):
                            distance = thread_distances[thread_index][
                                <unsigned long long> i * cluster_tile_size +
                                cluster_index]
                            if distance < worst_distance:
                                max_heap_replace_top(
                                    &nearest_clusters[start + i, 0],
                                    &centroid_distances[start + i, 0],
                                    tile_start + cluster_index, distance,
                                    num_clusters_searched)
                                worst_distance = \
                                    centroid_distances[start + i, 0]
                    tile_start = tile_start + cluster_tile_size

                for i in range(chunk_num_Q):
                    max_heap_sort(&nearest_clusters[start + i, 0],
                                  &centroid_distances[start + i, 0],
                                  num_clusters_searched)

                if chunk_index % 8 == 7 and checker.interrupted():
                    break
        if checker.interrupted():
            return

        # Process queries block by block, sharing cluster loads across the
        # block via a cluster-sorted pair list
        thread_pairs.resize(num_threads)
        thread_query_Q.resize(num_threads)
        for thread_index in range(num_threads):
            thread_pairs[thread_index].resize(
                <unsigned long long> block_size * num_clusters_searched)
            thread_query_Q[thread_index].resize(
                <unsigned long long> block_size * num_dimensions)
        thread_block_distances = numa_vector[float](num_threads)
        thread_block_distances.resize(
            <unsigned long long> num_threads * block_size * max_cluster_size)
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            block_distances_pointer = thread_block_distances.data() + \
                <unsigned long long> thread_index * block_size * \
                max_cluster_size
            for block_index in prange(num_blocks):
                block_start = block_index * block_size
                row_offset = block_start if is_self else \
                    thread_index * block_size
                num_cells_in_block = num_Q - block_start \
                    if block_start + block_size > num_Q else block_size

                for query_index_in_block in range(num_cells_in_block):
                    row_index = row_offset + query_index_in_block
                    for j in range(num_neighbors):
                        distances[row_index, j] = FLT_MAX

                num_pairs = 0
                for query_index_in_block in range(num_cells_in_block):
                    query_sorted = block_start + query_index_in_block
                    for cluster_index in range(num_clusters_searched):
                        cluster_label = \
                            nearest_clusters[query_sorted, cluster_index]
                        thread_pairs[thread_index][num_pairs] = \
                            (<unsigned long long> cluster_label << 32) | \
                            query_index_in_block
                        num_pairs = num_pairs + 1

                sort(thread_pairs[thread_index].data(),
                     thread_pairs[thread_index].data() + num_pairs)

                pair_index = 0
                while pair_index < num_pairs:
                    cluster_label = \
                        thread_pairs[thread_index][pair_index] >> 32
                    cluster_start = cluster_offsets[cluster_label]
                    cluster_size = \
                        cluster_offsets[cluster_label + 1] - cluster_start
                    next_pair_index = pair_index + 1
                    while next_pair_index < num_pairs and (
                            thread_pairs[
                                thread_index][next_pair_index] >> 32) == \
                            cluster_label:
                        next_pair_index = next_pair_index + 1
                    num_queries_in_cluster = next_pair_index - pair_index

                    for query_in_cluster_index in \
                            range(num_queries_in_cluster):
                        query_index_in_block = thread_pairs[thread_index][
                            pair_index + query_in_cluster_index]
                        query_sorted = block_start + query_index_in_block
                        memcpy(thread_query_Q[thread_index].data() +
                               <unsigned long long> query_in_cluster_index *
                               num_dimensions,
                               &Q[query_sorted, 0],
                               num_dimensions * sizeof(float))

                    partial_distances(
                        thread_query_Q[thread_index].data(),
                        &X[cluster_start, 0], &cell_norms[cluster_start],
                        block_distances_pointer, num_queries_in_cluster,
                        cluster_size, cluster_size, num_dimensions)

                    for query_in_cluster_index in \
                            range(num_queries_in_cluster):
                        query_index_in_block = thread_pairs[thread_index][
                            pair_index + query_in_cluster_index]
                        query_sorted = block_start + query_index_in_block
                        row_index = row_offset + query_index_in_block
                        query_norm = query_norms[query_sorted]
                        worst_distance = distances[row_index, 0]
                        row = block_distances_pointer + \
                            <unsigned long long> query_in_cluster_index * \
                            cluster_size
                        # Skip blocks of 64 cells where even the nearest one
                        # does not beat the current worst neighbor
                        for block_offset in range(0, cluster_size, 64):
                            block_end = min(block_offset + 64, cluster_size)
                            block_min_distance = row[block_offset]
                            for neighbor_offset in range(
                                    block_offset + 1, block_end):
                                block_min_distance = min(
                                    block_min_distance, row[neighbor_offset])
                            if query_norm + block_min_distance >= \
                                    worst_distance:
                                continue
                            for neighbor_offset in range(block_offset,
                                                         block_end):
                                neighbor = cluster_start + neighbor_offset
                                if is_self and query_sorted == neighbor:
                                    continue
                                true_distance = \
                                    query_norm + row[neighbor_offset]
                                if true_distance < worst_distance:
                                    max_heap_replace_top(
                                        &neighbors[row_index, 0],
                                        &distances[row_index, 0],
                                        sorted_order[neighbor]
                                        if is_self else neighbor,
                                        true_distance, num_neighbors)
                                    worst_distance = distances[row_index, 0]

                    pair_index = next_pair_index

                # Sort each query's heap to get neighbors in ascending order of
                # distance (clamping tiny negative rounding noise to 0) for
                # `knn()`, or vote on transferred labels immediately for
                # `label_transfer()`.
                for query_index_in_block in range(num_cells_in_block):
                    query_sorted = block_start + query_index_in_block
                    if is_self:
                        max_heap_sort(&neighbors[query_sorted, 0],
                                      &distances[query_sorted, 0],
                                      num_neighbors)
                        for j in range(num_neighbors):
                            if distances[query_sorted, j] < <float> 0:
                                distances[query_sorted, j] = <float> 0
                            else:
                                break
                    else:
                        vote_cell_type(
                            query_sorted, neighbors,
                            row_offset + query_index_in_block,
                            original_cell_type_column, num_neighbors,
                            thread_counts, thread_index, cell_types,
                            confidences, next_best_cell_types,
                            next_best_confidences, next_best)

                if block_index % 128 == 127 and checker.interrupted():
                    break


cdef void knn_search(const float[:, ::1] Q,
                     const float[:, ::1] X,
                     const unsigned[::1] sorted_order,
                     const float[:, ::1] centroids,
                     const unsigned[::1] num_cells_per_cluster,
                     unsigned[:, ::1] neighbors,
                     float[:, ::1] distances,
                     const unsigned[::1] original_cell_type_column,
                     const unsigned num_cell_types,
                     unsigned[::1] cell_types,
                     float[::1] confidences,
                     unsigned[::1] next_best_cell_types,
                     float[::1] next_best_confidences,
                     const unsigned num_neighbors,
                     const unsigned num_clusters_searched,
                     unsigned num_threads):
    cdef unsigned long long num_Q = Q.shape[0], num_X = X.shape[0]
    cdef unsigned i, num_dimensions = X.shape[1], \
        num_clusters = centroids.shape[0], max_cluster_size = 0, \
        counts_stride = ((num_cell_types + 15) >> 4) << 4
    cdef bint is_self = neighbors is not None
    cdef uninitialized_vector[unsigned_] cluster_offsets_buffer
    cdef vector[unsigned_] thread_counts_buffer
    cdef unsigned[::1] cluster_offsets
    cdef unsigned[:, ::1] thread_counts = None

    cluster_offsets_buffer.resize(num_clusters + 1)
    cluster_offsets = \
        <unsigned[:num_clusters + 1]> cluster_offsets_buffer.data()
    cluster_offsets[0] = 0
    for i in range(num_clusters):
        cluster_offsets[i + 1] = cluster_offsets[i] + num_cells_per_cluster[i]
        if num_cells_per_cluster[i] > max_cluster_size:
            max_cluster_size = num_cells_per_cluster[i]

    num_threads = min(num_threads, num_Q)
    if not is_self:
        thread_counts_buffer.assign(
            <unsigned long long> num_threads * counts_stride, 0)
        thread_counts = <unsigned[:num_threads, :counts_stride]> \
            thread_counts_buffer.data()

    if (not has_int8_simd() or num_dimensions < 16 or
            num_clusters == 1 or num_X < num_neighbors + is_self):
        search_fp32(Q, X, sorted_order, centroids, cluster_offsets,
                    max_cluster_size, neighbors, distances,
                    original_cell_type_column, thread_counts, cell_types,
                    confidences, next_best_cell_types, next_best_confidences,
                    num_neighbors, num_clusters_searched, num_threads)
    else:
        search_8bit(Q, X, sorted_order, centroids, cluster_offsets, neighbors,
                    distances, original_cell_type_column, thread_counts,
                    cell_types, confidences, next_best_cell_types,
                    next_best_confidences, num_neighbors,
                    num_clusters_searched, num_threads)


def knn(const float[:, ::1] X,
        const unsigned[::1] sorted_order,
        const float[:, ::1] centroids,
        const unsigned[::1] num_cells_per_cluster,
        unsigned[:, ::1] neighbors,
        float[:, ::1] distances,
        const unsigned num_neighbors,
        const unsigned num_clusters_searched,
        unsigned num_threads):
    # Find the `num_neighbors` nearest neighbors of each cell in `X` among the
    # cells in `X`. Store the nearest-neighbor indices in `neighbors` and
    # distances in `distances`. The caller must have grouped `X` by cluster;
    # this avoids the need for an explicit inverted-file index.
    knn_search(X, X, sorted_order, centroids, num_cells_per_cluster, neighbors,
               distances, None, 0, None, None, None, None, num_neighbors,
               num_clusters_searched, num_threads)


def label_transfer(const float[:, ::1] Y,
                   const float[:, ::1] X,
                   const float[:, ::1] centroids,
                   const unsigned[::1] num_cells_per_cluster,
                   const unsigned[::1] original_cell_type_column,
                   const unsigned num_cell_types,
                   unsigned[::1] cell_types,
                   float[::1] confidences,
                   unsigned[::1] next_best_cell_types,
                   float[::1] next_best_confidences,
                   const unsigned num_neighbors,
                   const unsigned num_clusters_searched,
                   unsigned num_threads):
    # Find the `num_neighbors` nearest neighbors of each cell in `Y` among the
    # cells in `X` and transfer the (two) most common cell-type label(s) and
    # their confidence(s) directly from each thread's L1-resident heap,
    # avoiding materializing the full `neighbors` and `distances` matrices.
    # The caller must have grouped `X` and `original_cell_type_column` by
    # cluster; this avoids the need for an explicit inverted-file index.
    knn_search(Y, X, None, centroids, num_cells_per_cluster, None, None,
               original_cell_type_column, num_cell_types, cell_types,
               confidences, next_best_cell_types, next_best_confidences,
               num_neighbors, num_clusters_searched, num_threads)
