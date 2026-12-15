# Functions for harmonization and label transfer

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.string cimport memcpy, memset
from libcpp.vector cimport vector
from .cyutils cimport THREAD_STRIDE, abs, barrier, ceil, exp, log, \
    nearbyint, sgemm, sqrt, srand
from .numa cimport numa_vector, uninitialized_vector
from .simd cimport counting_sort_labels
from .types cimport unsigned_, unsigned_long_long_


cdef inline float fast_expf_le0(float x) noexcept nogil:
    # Fast, autovectorizable expf() for x <= 0
    cdef float rounded, remainder, polynomial, scale
    cdef int bits
    if x <= <float> -87.33654:
        return 0
    rounded = nearbyint(x * <float> 1.4426950408889634)
    remainder = x - rounded * <float> 0.693145751953125 - \
        rounded * <float> 1.428606765330187e-6
    polynomial = <float> 1 + remainder * (<float> 1 + remainder * (
        <float> 0.5 + remainder * (<float> 0.16666667 + remainder * (
        <float> 0.041666668 + remainder * <float> 0.008333334))))
    bits = (<int> rounded + 127) << 23
    memcpy(&scale, &bits, sizeof(float))
    return polynomial * scale


cdef inline unsigned feistel_permute(unsigned index,
                                     unsigned num_elements,
                                     unsigned half_bits,
                                     unsigned half_mask,
                                     unsigned long long seed) noexcept nogil:
    # 4-round cycle-walking Feistel bijection on [0, num_elements) using
    # splitmix64 as the round function, giving an O(1) parallel deterministic
    # permutation
    cdef unsigned left, right, round
    cdef unsigned long long mixed
    if num_elements <= 1:
        return 0
    while True:
        left = index >> half_bits
        right = index & half_mask
        for round in range(4):
            mixed = (seed ^ (<unsigned long long> round << 48) ^
                     right) + 0x9e3779b97f4a7c15ULL
            mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL
            mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL
            left, right = right, left ^ ((mixed ^ (mixed >> 31)) & half_mask)
        index = (left << half_bits) | right
        if index < num_elements:
            return index


cdef inline float compute_objective_terms(
        const float[:, ::1] O,
        float[::1] column_sum,
        const float[::1] Pr_b,
        const float[::1] theta_batch,
        const float[::1] kmeans_errors,
        const float[::1] entropy_terms,
        float sigma,
        float& kmeans_error,
        float& entropy_term,
        float& diversity_penalty) noexcept nogil:
    cdef unsigned i, j, num_batches = O.shape[0], num_clusters = O.shape[1], \
        num_block_groups = kmeans_errors.shape[0]
    cdef float Pr_bi, Eij, batch_sum
    memset(&column_sum[0], 0, num_clusters * sizeof(float))
    for i in range(num_batches):
        for j in range(num_clusters):
            column_sum[j] += O[i, j]
    kmeans_error = 0
    entropy_term = 0
    for i in range(num_block_groups):
        kmeans_error += kmeans_errors[i]
        entropy_term += entropy_terms[i]
    kmeans_error *= <float> 2
    entropy_term *= sigma
    diversity_penalty = 0
    for i in range(num_batches):
        Pr_bi = Pr_b[i]
        batch_sum = 0
        for j in range(num_clusters):
            Eij = Pr_bi * column_sum[j]
            batch_sum += O[i, j] * log(
                (O[i, j] + Eij + <float> 1) / (Eij + <float> 1))
        diversity_penalty += theta_batch[i] * batch_sum
    diversity_penalty *= sigma
    return kmeans_error + entropy_term + diversity_penalty


cdef inline void accumulate_W_chunk(
        const float[:, ::1] PCs,
        const unsigned[::1] ordered_cells,
        const float[:, :, ::1] R_chunk,
        float[:, :, ::1] PCs_chunk,
        float[:, :, ::1] W,
        float[:, :, ::1] shared_T,
        unsigned thread_index,
        unsigned row_start,
        unsigned chunk_num_cells,
        unsigned batch_label,
        unsigned shared_slot,
        bint accumulate_shared) noexcept nogil:
    cdef unsigned i, num_clusters = R_chunk.shape[2], num_PCs = PCs.shape[1]
    cdef float beta
    cdef float* output_matrix
    for i in range(chunk_num_cells):
        memcpy(&PCs_chunk[thread_index, i, 0],
               &PCs[ordered_cells[row_start + i], 0],
               num_PCs * sizeof(float))
    if shared_slot == <unsigned> -1:
        output_matrix = &W[batch_label, 0, 0]
        beta = 1
    else:
        output_matrix = &shared_T[shared_slot, 0, 0]
        beta = accumulate_shared
    sgemm(b'N', b'T', num_PCs, num_clusters, chunk_num_cells, 1,
          &PCs_chunk[thread_index, 0, 0], num_PCs,
          &R_chunk[thread_index, 0, 0], num_clusters, beta, output_matrix,
          num_PCs)


cdef inline void reduce_shared_T(
        const float[:, :, ::1] shared_T,
        const unsigned[:, ::1] block_batch_segment_offsets,
        const unsigned[::1] segment_shared_slot,
        float[:, :, ::1] W,
        unsigned block_index,
        unsigned thread_index,
        unsigned num_work_threads) noexcept nogil:
    cdef unsigned pair_index, batch_label, j, k, segment_index, \
        segment_start, segment_end, shared_slot, \
        num_batches = W.shape[0], num_clusters = W.shape[1], \
        num_PCs = W.shape[2], \
        num_batch_clusters = num_batches * num_clusters, \
        first_item = <unsigned long long> num_batch_clusters * \
            thread_index / num_work_threads, \
        last_item = <unsigned long long> num_batch_clusters * \
            (thread_index + 1) / num_work_threads
    for pair_index in range(first_item, last_item):
        batch_label = pair_index / num_clusters
        j = pair_index % num_clusters
        segment_start = block_batch_segment_offsets[block_index, batch_label]
        segment_end = block_batch_segment_offsets[block_index, batch_label + 1]
        if segment_end - segment_start > 1:
            for segment_index in range(segment_start, segment_end):
                shared_slot = segment_shared_slot[segment_index]
                for k in range(num_PCs):
                    W[batch_label, j, k] += shared_T[shared_slot, j, k]


cdef inline void reduce_block_observed(
        const float[:, ::1] segment_observed,
        const unsigned[:, ::1] block_batch_segment_offsets,
        float[:, :, ::1] block_observed,
        float[:, ::1] O,
        unsigned block_index,
        unsigned first_batch,
        unsigned last_batch) noexcept nogil:
    cdef unsigned i, j, segment_index, num_clusters = O.shape[1]
    for i in range(first_batch, last_batch):
        memset(&block_observed[block_index, i, 0], 0,
               num_clusters * sizeof(float))
        for segment_index in range(
                block_batch_segment_offsets[block_index, i],
                block_batch_segment_offsets[block_index, i + 1]):
            for j in range(num_clusters):
                block_observed[block_index, i, j] += \
                    segment_observed[segment_index, j]
        for j in range(num_clusters):
            O[i, j] += block_observed[block_index, i, j]


def label_transfer(const unsigned[:, ::1] neighbors,
                   const unsigned[::1] original_cell_type_column,
                   const unsigned num_cell_types,
                   unsigned[::1] cell_types,
                   float[::1] confidences,
                   unsigned[::1] next_best_cell_types,
                   float[::1] next_best_confidences,
                   unsigned num_threads):
    cdef unsigned long long num_cells = neighbors.shape[0]
    cdef unsigned i, j, thread_index, cell_type, count, num_seen, \
        most_common_cell_type, second_most_common_cell_type, \
        max_count, second_max_count, num_neighbors = neighbors.shape[1], \
        counts_stride = ((num_cell_types + 15) >> 4) << 4, \
        seen_stride = ((num_neighbors + 15) >> 4) << 4
    cdef float inv_num_neighbors = <float> 1 / num_neighbors
    cdef bint next_best = next_best_cell_types is not None
    cdef uninitialized_vector[unsigned_] counts_buffer, seen_buffer
    cdef unsigned[:, ::1] thread_counts, thread_seen

    num_threads = min(num_threads, num_cells)
    counts_buffer.resize(<unsigned long long> num_threads * counts_stride)
    seen_buffer.resize(<unsigned long long> num_threads * seen_stride)
    thread_counts = <unsigned[:num_threads, :counts_stride]> \
        counts_buffer.data()
    thread_seen = <unsigned[:num_threads, :seen_stride]> seen_buffer.data()

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        memset(&thread_counts[thread_index, 0], 0,
               num_cell_types * sizeof(unsigned))
        for i in prange(num_cells):
            num_seen = 0
            for j in range(num_neighbors):
                # Get the cell-type label of this nearest neighbor (using our
                # integer encoding where the most common cell type is 0, the
                # next-most common 1, etc.)
                cell_type = original_cell_type_column[neighbors[i, j]]
                if thread_counts[thread_index, cell_type] == 0:
                    thread_seen[thread_index, num_seen] = cell_type
                    num_seen = num_seen + 1
                thread_counts[thread_index, cell_type] += 1
            max_count = 0
            second_max_count = 0
            most_common_cell_type = 0
            second_most_common_cell_type = 0
            for j in range(num_seen):
                cell_type = thread_seen[thread_index, j]
                count = thread_counts[thread_index, cell_type]
                thread_counts[thread_index, cell_type] = 0
                if count > max_count or (
                        count == max_count and
                        cell_type < most_common_cell_type):
                    second_max_count = max_count
                    second_most_common_cell_type = most_common_cell_type
                    max_count = count
                    most_common_cell_type = cell_type
                elif count > second_max_count or (
                        count == second_max_count and
                        cell_type < second_most_common_cell_type):
                    second_max_count = count
                    second_most_common_cell_type = cell_type
            cell_types[i] = most_common_cell_type
            confidences[i] = max_count * inv_num_neighbors
            if next_best:
                if second_max_count == 0:
                    second_most_common_cell_type = \
                        1 if most_common_cell_type == 0 else 0
                next_best_cell_types[i] = second_most_common_cell_type
                next_best_confidences[i] = \
                    second_max_count * inv_num_neighbors


def normalize_rows(const float[:, ::1] arr,
                   float[:, ::1] out,
                   unsigned num_threads,
                   const bint is_mac):
    cdef unsigned i, j, num_rows = arr.shape[0], num_columns = arr.shape[1]
    cdef float norm

    # Force the parallel path for Mac for floating-point consistency between 1
    # and multiple threads

    num_threads = min(num_threads, num_rows)
    if num_threads <= 1 and not is_mac:
        for i in range(num_rows):
            norm = 0
            for j in range(num_columns):
                norm += arr[i, j] * arr[i, j]
            norm = <float> 1 / sqrt(norm)
            for j in range(num_columns):
                out[i, j] = arr[i, j] * norm
    else:
        for i in prange(num_rows, nogil=True, num_threads=num_threads):
            norm = 0
            for j in range(num_columns):
                norm = norm + arr[i, j] * arr[i, j]
            norm = <float> 1 / sqrt(norm)
            for j in range(num_columns):
                out[i, j] = arr[i, j] * norm


def harmony(const float[:, ::1] PCs,
            float[:, ::1] Z,
            float[:, ::1] Y,
            const unsigned[::1] batch_labels,
            const unsigned num_batches,
            const unsigned max_iterations,
            const unsigned max_clustering_iterations,
            const float block_proportion,
            const float tolerance,
            const bint early_stopping,
            const float clustering_tolerance,
            const float theta,
            const float tau,
            const float alpha,
            const float sigma,
            const long long seed,
            const bint verbose,
            unsigned num_threads):

    # The major data structures in the Harmony algorithm are:
    # - `Z` (cells × PCs): the row-normalized principal components
    # - `Y` (clusters × PCs): the centroid of each cluster
    # - `R` (cells × clusters): the soft assignment of each cell to each
    #   cluster, which has values between 0 and 1 and sums to 1 for each cell.
    #   Rather than storing the full `num_cells × num_clusters` matrix in RAM,
    #   we keep per-block co-occurrence counts `block_observed` and diversity
    #   ratios `block_ratios`, recomputing each 256-cell chunk of `R` in L2
    #   cache when needed (eliminating ~4–5 GB of peak memory on 16M cells).
    # - `O` (batches × clusters): the cluster-batch co-occurrence matrix, i.e.
    #   the sum of the `R`s across all cells from each batch in each cluster.
    #   The expected co-occurrence `E[i, j] = Pr_b[i] * column_sum[j]` is
    #   computed on the fly from `Pr_b` and `O`'s column sums `column_sum`.
    #
    # Cells are randomly assigned to blocks via a deterministic parallel
    # Feistel bijection and counting-sorted into `(block, batch)` order so each
    # 256-cell chunk belongs to a single batch and streams sequentially through
    # a block-striped, NUMA-local copy `ordered_Z`. Each block is partitioned
    # into a fixed number of groups (`<= 384`), independent of `num_threads`,
    # for bit-exact determinism across thread counts.

    cdef unsigned long long num_cells = Z.shape[0], state = srand(seed), \
        epoch, base_epoch = 0, cell_index, num_keys, block_key_offset
    cdef unsigned i, j, k, block_index, group_index, segment_index, \
        chunk_num_cells, thread_index, iteration, clustering_iteration, \
        batch_label, row_start, segment_row_end, \
        num_PCs = Z.shape[1], num_clusters = Y.shape[0], \
        chunk_size = 256, max_groups = 384, \
        block_size = <unsigned> ceil(num_cells * block_proportion), \
        num_blocks = (num_cells + block_size - 1) / block_size, \
        num_block_groups = min(
            (block_size + chunk_size - 1U) / chunk_size, max_groups), \
        num_groups = num_blocks * num_block_groups, \
        half_bits = 1, half_mask, block_id, total_segments, \
        first_item, last_item, first_batch, last_batch, first_group, \
        last_group, num_barrier_rounds, group_start, block_cell_start, \
        block_num_cells, group_cell_end, block_segment_start, \
        num_shared_slots, shared_slot, num_work_threads
    cdef float base, kmeans_error = 0, entropy_term = 0, group_kmeans_error, \
        group_entropy_term, max_distance, norm, inv_norm, log_norm, value, \
        Rij, diversity_penalty = 0, prev_objective, total, Pr_bi, Eij, \
        log_ratio, objective, last_two, old, new, ridge_lambda, factor, \
        two_over_sigma = <float> 2 / sigma, half_sigma = sigma / <float> 2
    cdef float past_clustering_objectives[3]
    cdef const float* distance_row
    cdef const float* ratio_row
    cdef const float* log_ratio_row
    cdef const float* PC_row
    cdef float* R_row
    cdef float* observed_row
    cdef bint compute_objective, compute_Y, compute_T, converged, cold_start
    cdef str metrics

    num_threads = min(num_threads, num_cells)
    num_work_threads = min(num_threads, max_groups)
    num_keys = <unsigned long long> num_blocks * num_batches
    while (1ULL << (2 * half_bits)) < num_cells:
        half_bits += 1
    half_mask = (1U << half_bits) - 1

    cdef uninitialized_vector[unsigned_] N_b_buffer, \
        group_segment_offsets_buffer, segment_batch_buffer, \
        segment_row_offsets_buffer, segment_shared_slot_buffer, \
        key_counts_buffer, key_offsets_buffer, \
        block_batch_segment_offsets_buffer, block_counts_buffer, \
        block_offsets_buffer, block_sorted_order_buffer
    cdef numa_vector[unsigned_] key_labels_buffer, ordered_cells_buffer, \
        block_order_buffer
    cdef numa_vector[float] ordered_Z_buffer
    cdef uninitialized_vector[float] Pr_b_buffer, theta_batch_buffer, \
        column_sum_buffer, O_buffer, block_observed_buffer, \
        block_ratios_buffer, log_ratios_buffer, segment_observed_buffer, \
        group_Y_buffer, shared_T_buffer, intercepts_buffer, W_buffer, \
        distances_buffer, R_chunk_buffer, PCs_chunk_buffer, \
        kmeans_errors_buffer, entropy_terms_buffer
    cdef vector[unsigned_long_long_] barrier_flags

    N_b_buffer.resize(num_batches)
    Pr_b_buffer.resize(num_batches)
    theta_batch_buffer.resize(num_batches)
    column_sum_buffer.resize(num_clusters)
    O_buffer.resize(<unsigned long long> num_batches * num_clusters)
    block_observed_buffer.resize(
        <unsigned long long> num_blocks * num_batches * num_clusters)
    block_ratios_buffer.resize(
        <unsigned long long> num_blocks * num_batches * num_clusters)
    log_ratios_buffer.resize(<unsigned long long> num_batches * num_clusters)
    intercepts_buffer.resize(<unsigned long long> num_clusters * num_PCs)
    W_buffer.resize(<unsigned long long> num_batches * num_clusters * num_PCs)
    block_batch_segment_offsets_buffer.resize(
        <unsigned long long> num_blocks * (num_batches + 1))
    group_segment_offsets_buffer.resize(num_groups + 1)
    key_counts_buffer.resize(num_keys)
    key_offsets_buffer.resize(num_keys + 1)
    group_Y_buffer.resize(
        <unsigned long long> num_block_groups * num_clusters * num_PCs)
    distances_buffer.resize(
        <unsigned long long> num_work_threads * chunk_size * num_clusters)
    R_chunk_buffer.resize(
        <unsigned long long> num_work_threads * chunk_size * num_clusters)
    PCs_chunk_buffer.resize(
        <unsigned long long> num_work_threads * chunk_size * num_PCs)
    kmeans_errors_buffer.resize(num_block_groups)
    entropy_terms_buffer.resize(num_block_groups)

    key_labels_buffer = numa_vector[unsigned_](num_threads)
    key_labels_buffer.resize(num_cells)
    ordered_cells_buffer = numa_vector[unsigned_](num_threads)
    ordered_cells_buffer.resize(num_cells)
    ordered_Z_buffer = numa_vector[float](num_threads)
    ordered_Z_buffer.resize(num_cells * num_PCs)

    cdef unsigned[::1] \
        N_b = <unsigned[:num_batches]> N_b_buffer.data(), \
        key_labels = <unsigned[:num_cells]> key_labels_buffer.data(), \
        ordered_cells = <unsigned[:num_cells]> ordered_cells_buffer.data(), \
        key_counts = <unsigned[:num_keys]> key_counts_buffer.data(), \
        key_offsets = <unsigned[:num_keys + 1]> key_offsets_buffer.data(), \
        group_segment_offsets = \
            <unsigned[:num_groups + 1]> group_segment_offsets_buffer.data(), \
        block_counts, block_offsets, block_order, block_sorted_order
    cdef unsigned[:, ::1] block_batch_segment_offsets = \
        <unsigned[:num_blocks, :num_batches + 1]> \
        block_batch_segment_offsets_buffer.data()
    cdef float[::1] \
        Pr_b = <float[:num_batches]> Pr_b_buffer.data(), \
        theta_batch = <float[:num_batches]> theta_batch_buffer.data(), \
        column_sum = <float[:num_clusters]> column_sum_buffer.data(), \
        kmeans_errors = <float[:num_block_groups]> \
            kmeans_errors_buffer.data(), \
        entropy_terms = <float[:num_block_groups]> entropy_terms_buffer.data()
    cdef float[:, ::1] \
        ordered_Z = <float[:num_cells, :num_PCs]> ordered_Z_buffer.data(), \
        O = <float[:num_batches, :num_clusters]> O_buffer.data(), \
        log_ratios = <float[:num_batches, :num_clusters]> \
            log_ratios_buffer.data(), \
        intercepts = <float[:num_clusters, :num_PCs]> intercepts_buffer.data()
    cdef float[:, :, ::1] \
        block_observed = <float[:num_blocks, :num_batches, :num_clusters]> \
            block_observed_buffer.data(), \
        block_ratios = <float[:num_blocks, :num_batches, :num_clusters]> \
            block_ratios_buffer.data(), \
        W = <float[:num_batches, :num_clusters, :num_PCs]> W_buffer.data(), \
        group_Y = <float[:num_block_groups, :num_clusters, :num_PCs]> \
            group_Y_buffer.data(), \
        distances = <float[:num_work_threads, :chunk_size, :num_clusters]> \
            distances_buffer.data(), \
        R_chunk = <float[:num_work_threads, :chunk_size, :num_clusters]> \
            R_chunk_buffer.data(), \
        PCs_chunk = <float[:num_work_threads, :chunk_size, :num_PCs]> \
            PCs_chunk_buffer.data()

    # 1. Normalize Y, assign random blocks via Feistel bijection, counting-sort
    # cells into `(block, batch)` order, and derive batch counts/priors.
    if num_keys > 65536:
        block_counts_buffer.resize(num_blocks)
        block_offsets_buffer.resize(num_blocks + 1)
        block_counts = <unsigned[:num_blocks]> block_counts_buffer.data()
        block_offsets = <unsigned[:num_blocks + 1]> block_offsets_buffer.data()
        block_order_buffer = numa_vector[unsigned_](num_threads)
        block_order_buffer.resize(num_cells)
        block_order = <unsigned[:num_cells]> block_order_buffer.data()
        block_sorted_order_buffer.resize(block_size)
        block_sorted_order = \
            <unsigned[:block_size]> block_sorted_order_buffer.data()

    with nogil:
        for i in range(num_clusters):
            norm = 0
            for j in range(num_PCs):
                norm += Y[i, j] * Y[i, j]
            norm = <float> 1 / sqrt(norm)
            for j in range(num_PCs):
                Y[i, j] *= norm
        if num_keys <= 65536:
            for cell_index in prange(num_cells, num_threads=num_threads):
                block_id = feistel_permute(
                    cell_index, num_cells, half_bits, half_mask, state) / \
                    block_size
                key_labels[cell_index] = \
                    block_id * num_batches + batch_labels[cell_index]
            counting_sort_labels(key_labels, key_counts, key_offsets,
                                 ordered_cells, True, num_threads)
        else:
            # 2-pass sort when `num_blocks * num_batches > 65536` to avoid a
            # huge histogram table inside `counting_sort_labels`
            for cell_index in prange(num_cells, num_threads=num_threads):
                key_labels[cell_index] = feistel_permute(
                    cell_index, num_cells, half_bits, half_mask, state) / \
                    block_size
            counting_sort_labels(key_labels, block_counts, block_offsets,
                                 block_order, True, num_threads)
            for block_index in range(num_blocks):
                block_key_offset = <unsigned long long> block_index * \
                    num_batches
                row_start = block_offsets[block_index]
                chunk_num_cells = block_offsets[block_index + 1] - row_start
                for i in prange(chunk_num_cells, num_threads=num_threads):
                    key_labels[i] = batch_labels[block_order[row_start + i]]
                counting_sort_labels(
                    key_labels[:chunk_num_cells],
                    key_counts[block_key_offset:
                               block_key_offset + num_batches],
                    key_offsets[block_key_offset:
                                block_key_offset + num_batches + 1],
                    block_sorted_order[:chunk_num_cells], True, num_threads)
                for i in prange(chunk_num_cells, num_threads=num_threads):
                    ordered_cells[row_start + i] = \
                        block_order[row_start + block_sorted_order[i]]
                for i in range(num_batches):
                    key_offsets[block_key_offset + i] += row_start
            key_offsets[num_keys] = num_cells

        memset(&N_b[0], 0, num_batches * sizeof(unsigned))
        for block_index in range(num_blocks):
            block_key_offset = <unsigned long long> block_index * num_batches
            for i in range(num_batches):
                N_b[i] += key_counts[block_key_offset + i]
        for i in range(num_batches):
            Pr_b[i] = <float> N_b[i] / num_cells
            if tau:
                base = <float> N_b[i] / (num_clusters * tau)
                theta_batch[i] = theta * (<float> 1 - exp(-base * base))
            else:
                theta_batch[i] = theta

    # Partition each block's cells into `num_block_groups` balanced groups (so
    # the same thread owns each group index across all blocks for barrier-free
    # `init`/`cold_start` and NUMA-local `ordered_Z` streaming) and split each
    # group into same-batch contiguous cell segments.
    segment_batch_buffer.reserve(num_groups)
    segment_row_offsets_buffer.reserve(num_groups + 1)
    segment_shared_slot_buffer.reserve(num_groups)

    num_shared_slots = 0
    segment_index = 0
    for block_index in range(num_blocks):
        block_key_offset = <unsigned long long> block_index * num_batches
        group_start = block_index * num_block_groups
        block_cell_start = key_offsets[block_key_offset]
        block_num_cells = \
            key_offsets[block_key_offset + num_batches] - block_cell_start
        block_segment_start = segment_index
        memset(&block_batch_segment_offsets[block_index, 0], 0,
               (num_batches + 1) * sizeof(unsigned))
        batch_label = 0
        for group_index in range(num_block_groups):
            group_segment_offsets[group_start + group_index] = segment_index
            row_start = block_cell_start + \
                <unsigned long long> block_num_cells * group_index / \
                num_block_groups
            group_cell_end = block_cell_start + \
                <unsigned long long> block_num_cells * (group_index + 1) / \
                num_block_groups
            while row_start < group_cell_end:
                while key_offsets[block_key_offset + batch_label + 1] <= \
                        row_start:
                    batch_label += 1
                segment_batch_buffer.push_back(batch_label)
                segment_row_offsets_buffer.push_back(row_start)
                block_batch_segment_offsets[block_index, batch_label + 1] += 1
                segment_index += 1
                row_start = min(
                    group_cell_end,
                    key_offsets[block_key_offset + batch_label + 1])
        block_batch_segment_offsets[block_index, 0] = block_segment_start
        for i in range(num_batches):
            block_batch_segment_offsets[block_index, i + 1] += \
                block_batch_segment_offsets[block_index, i]
        shared_slot = 0
        for i in range(block_segment_start, segment_index):
            batch_label = segment_batch_buffer[i]
            if block_batch_segment_offsets[block_index, batch_label + 1] - \
                    block_batch_segment_offsets[block_index, batch_label] > 1:
                segment_shared_slot_buffer.push_back(shared_slot)
                shared_slot += 1
            else:
                segment_shared_slot_buffer.push_back(<unsigned> -1)
        num_shared_slots = max(num_shared_slots, shared_slot)
    group_segment_offsets[num_groups] = segment_index
    segment_row_offsets_buffer.push_back(num_cells)
    total_segments = segment_index

    num_barrier_rounds = 0
    while (1U << num_barrier_rounds) < num_work_threads:
        num_barrier_rounds += 1
    barrier_flags.assign(
        num_barrier_rounds * num_work_threads * THREAD_STRIDE, 0)

    segment_observed_buffer.resize(
        <unsigned long long> total_segments * num_clusters)
    shared_T_buffer.resize(
        <unsigned long long> max(1U, num_shared_slots) * num_clusters *
        num_PCs)

    cdef unsigned[::1] \
        segment_batch = \
            <unsigned[:total_segments]> segment_batch_buffer.data(), \
        segment_row_offsets = \
            <unsigned[:total_segments + 1]> \
            segment_row_offsets_buffer.data(), \
        segment_shared_slot = \
            <unsigned[:total_segments]> segment_shared_slot_buffer.data()
    cdef float[:, ::1] segment_observed = \
        <float[:total_segments, :num_clusters]> segment_observed_buffer.data()
    cdef float[:, :, ::1] shared_T = \
        <float[:max(1U, num_shared_slots), :num_clusters, :num_PCs]> \
        shared_T_buffer.data()

    # 2. Barrier-free initial pass: first-touch `ordered_Z` block-striped
    # NUMA-locally, accumulate `segment_observed` and `group_Y`, and compute
    # the initial `block_observed`, `O`, `E`, and objective; then run up to
    # `max_iterations` Harmony iterations inside the same `nogil` block.
    with nogil:
        with parallel(num_threads=num_work_threads):
            thread_index = threadid()
            epoch = base_epoch
            first_group = <unsigned long long> num_block_groups * \
                thread_index / num_work_threads
            last_group = <unsigned long long> num_block_groups * \
                (thread_index + 1) / num_work_threads
            for group_index in range(first_group, last_group):
                memset(&group_Y[group_index, 0, 0], 0,
                       <unsigned long long> num_clusters * num_PCs *
                       sizeof(float))
                kmeans_errors[group_index] = 0
                entropy_terms[group_index] = 0
            for block_index in range(num_blocks):
                group_start = block_index * num_block_groups
                for group_index in range(first_group, last_group):
                    group_kmeans_error = 0
                    group_entropy_term = 0
                    for segment_index in range(
                            group_segment_offsets[group_start + group_index],
                            group_segment_offsets[
                                group_start + group_index + 1]):
                        observed_row = &segment_observed[segment_index, 0]
                        memset(observed_row, 0, num_clusters * sizeof(float))
                        row_start = segment_row_offsets[segment_index]
                        segment_row_end = \
                            segment_row_offsets[segment_index + 1]
                        while row_start < segment_row_end:
                            chunk_num_cells = \
                                min(chunk_size, segment_row_end - row_start)
                            for i in range(chunk_num_cells):
                                memcpy(&ordered_Z[row_start + i, 0],
                                       &Z[ordered_cells[row_start + i], 0],
                                       num_PCs * sizeof(float))
                            sgemm(b'T', b'N', num_clusters, chunk_num_cells,
                                  num_PCs, two_over_sigma, &Y[0, 0], num_PCs,
                                  &ordered_Z[row_start, 0], num_PCs, 0,
                                  &distances[thread_index, 0, 0], num_clusters)
                            for i in range(chunk_num_cells):
                                distance_row = &distances[thread_index, i, 0]
                                R_row = &R_chunk[thread_index, i, 0]
                                max_distance = distance_row[0]
                                for j in range(1, num_clusters):
                                    if distance_row[j] > max_distance:
                                        max_distance = distance_row[j]
                                norm = 0
                                for j in range(num_clusters):
                                    value = fast_expf_le0(
                                        distance_row[j] - max_distance)
                                    R_row[j] = value
                                    norm = norm + value
                                inv_norm = <float> 1 / norm
                                log_norm = log(norm)
                                for j in range(num_clusters):
                                    Rij = R_row[j] * inv_norm
                                    R_row[j] = Rij
                                    observed_row[j] += Rij
                                    group_kmeans_error = group_kmeans_error + \
                                        Rij * (<float> 1 -
                                               half_sigma * distance_row[j])
                                    if Rij > <float> 0:
                                        group_entropy_term = \
                                            group_entropy_term + Rij * (
                                                (distance_row[j] -
                                                 max_distance) - log_norm)
                            sgemm(b'N', b'T', num_PCs, num_clusters,
                                  chunk_num_cells, 1, &ordered_Z[row_start, 0],
                                  num_PCs, &R_chunk[thread_index, 0, 0],
                                  num_clusters, 1, &group_Y[group_index, 0, 0],
                                  num_PCs)
                            row_start = row_start + chunk_num_cells
                    kmeans_errors[group_index] += group_kmeans_error
                    entropy_terms[group_index] += group_entropy_term
            barrier(barrier_flags, num_work_threads, thread_index, epoch)

            first_batch = <unsigned long long> num_batches * thread_index / \
                num_work_threads
            last_batch = <unsigned long long> num_batches * \
                (thread_index + 1) / num_work_threads
            for i in range(first_batch, last_batch):
                memset(&O[i, 0], 0, num_clusters * sizeof(float))
            for block_index in range(num_blocks):
                reduce_block_observed(
                    segment_observed, block_batch_segment_offsets,
                    block_observed, O, block_index, first_batch, last_batch)
        base_epoch += 1

        prev_objective = compute_objective_terms(
            O, column_sum, Pr_b, theta_batch, kmeans_errors, entropy_terms,
            sigma, kmeans_error, entropy_term, diversity_penalty)

        with gil:
            if verbose:
                print(f'Initialization is complete: objective = '
                      f'{prev_objective:.2f}')
            PyErr_CheckSignals()

        # 3. Run up to `max_iterations` iterations of the Harmony algorithm,
        # alternating between diverse clustering and mixture-of-experts
        # correction.
        for iteration in range(1, max_iterations + 1):
            for clustering_iteration in range(
                    1, max_clustering_iterations + 1):
                compute_objective = early_stopping or \
                    clustering_iteration == max_clustering_iterations
                compute_Y = clustering_iteration < max_clustering_iterations
                compute_T = (not early_stopping) and \
                    clustering_iteration == max_clustering_iterations
                if compute_T:
                    memset(&W[0, 0, 0], 0,
                           <unsigned long long> num_batches * num_clusters *
                           num_PCs * sizeof(float))

                with parallel(num_threads=num_work_threads):
                    thread_index = threadid()
                    epoch = base_epoch

                    # Reduce `group_Y` into row-normalized `Y`
                    first_item = <unsigned long long> num_clusters * \
                        thread_index / num_work_threads
                    last_item = <unsigned long long> num_clusters * \
                        (thread_index + 1) / num_work_threads
                    for j in range(first_item, last_item):
                        norm = 0
                        for k in range(num_PCs):
                            total = 0
                            for group_index in range(num_block_groups):
                                total = total + group_Y[group_index, j, k]
                            Y[j, k] = total
                            norm = norm + total * total
                        norm = <float> 1 / sqrt(norm)
                        for k in range(num_PCs):
                            Y[j, k] *= norm

                    first_batch = <unsigned long long> num_batches * \
                        thread_index / num_work_threads
                    last_batch = <unsigned long long> num_batches * \
                        (thread_index + 1) / num_work_threads
                    first_group = <unsigned long long> num_block_groups * \
                        thread_index / num_work_threads
                    last_group = <unsigned long long> num_block_groups * \
                        (thread_index + 1) / num_work_threads

                    for block_index in range(num_blocks):
                        # Remove this block's previous counts from `O`, then
                        # compute its diversity ratios (and log ratios if
                        # needed).
                        for i in range(first_batch, last_batch):
                            for j in range(num_clusters):
                                O[i, j] -= block_observed[block_index, i, j]
                        barrier(barrier_flags, num_work_threads, thread_index,
                                epoch)

                        if block_index == 0:
                            if compute_Y:
                                for group_index in range(
                                        first_group, last_group):
                                    memset(&group_Y[group_index, 0, 0], 0,
                                           <unsigned long long> num_clusters *
                                           num_PCs * sizeof(float))
                            if compute_objective:
                                for group_index in range(
                                        first_group, last_group):
                                    kmeans_errors[group_index] = 0
                                    entropy_terms[group_index] = 0
                        if thread_index == 0:
                            memset(&column_sum[0], 0,
                                   num_clusters * sizeof(float))
                            for i in range(num_batches):
                                for j in range(num_clusters):
                                    column_sum[j] += O[i, j]
                        barrier(barrier_flags, num_work_threads, thread_index,
                                epoch)

                        for i in range(first_batch, last_batch):
                            Pr_bi = Pr_b[i]
                            for j in range(num_clusters):
                                Eij = Pr_bi * column_sum[j]
                                log_ratio = theta_batch[i] * log(
                                    (Eij + <float> 1) /
                                    (O[i, j] + Eij + <float> 1))
                                block_ratios[block_index, i, j] = \
                                    exp(log_ratio)
                                if compute_objective:
                                    log_ratios[i, j] = log_ratio
                        barrier(barrier_flags, num_work_threads, thread_index,
                                epoch)

                        group_start = block_index * num_block_groups
                        for group_index in range(first_group, last_group):
                            group_kmeans_error = 0
                            group_entropy_term = 0
                            for segment_index in range(
                                    group_segment_offsets[
                                        group_start + group_index],
                                    group_segment_offsets[
                                        group_start + group_index + 1]):
                                batch_label = segment_batch[segment_index]
                                shared_slot = \
                                    segment_shared_slot[segment_index]
                                ratio_row = \
                                    &block_ratios[block_index, batch_label, 0]
                                log_ratio_row = &log_ratios[batch_label, 0]
                                observed_row = \
                                    &segment_observed[segment_index, 0]
                                memset(observed_row, 0,
                                       num_clusters * sizeof(float))
                                row_start = segment_row_offsets[segment_index]
                                segment_row_end = \
                                    segment_row_offsets[segment_index + 1]
                                while row_start < segment_row_end:
                                    chunk_num_cells = min(
                                        chunk_size,
                                        segment_row_end - row_start)
                                    sgemm(b'T', b'N', num_clusters,
                                          chunk_num_cells, num_PCs,
                                          two_over_sigma, &Y[0, 0], num_PCs,
                                          &ordered_Z[row_start, 0], num_PCs, 0,
                                          &distances[thread_index, 0, 0],
                                          num_clusters)
                                    for i in range(chunk_num_cells):
                                        distance_row = \
                                            &distances[thread_index, i, 0]
                                        R_row = &R_chunk[thread_index, i, 0]
                                        max_distance = distance_row[0]
                                        for j in range(1, num_clusters):
                                            if distance_row[j] > max_distance:
                                                max_distance = distance_row[j]
                                        norm = 0
                                        for j in range(num_clusters):
                                            value = fast_expf_le0(
                                                distance_row[j] -
                                                max_distance) * ratio_row[j]
                                            R_row[j] = value
                                            norm = norm + value
                                        inv_norm = <float> 1 / norm
                                        if compute_objective:
                                            log_norm = log(norm)
                                            for j in range(num_clusters):
                                                Rij = R_row[j] * inv_norm
                                                R_row[j] = Rij
                                                observed_row[j] += Rij
                                                group_kmeans_error = \
                                                    group_kmeans_error + \
                                                    Rij * (
                                                        <float> 1 -
                                                        half_sigma *
                                                        distance_row[j])
                                                if Rij > <float> 0:
                                                    group_entropy_term = \
                                                        group_entropy_term + \
                                                        Rij * (
                                                            (distance_row[j] -
                                                             max_distance) +
                                                            log_ratio_row[j] -
                                                            log_norm)
                                        else:
                                            for j in range(num_clusters):
                                                Rij = R_row[j] * inv_norm
                                                R_row[j] = Rij
                                                observed_row[j] += Rij
                                    if compute_Y:
                                        sgemm(b'N', b'T', num_PCs,
                                              num_clusters, chunk_num_cells, 1,
                                              &ordered_Z[row_start, 0],
                                              num_PCs,
                                              &R_chunk[thread_index, 0, 0],
                                              num_clusters, 1,
                                              &group_Y[group_index, 0, 0],
                                              num_PCs)
                                    if compute_T:
                                        accumulate_W_chunk(
                                            PCs, ordered_cells, R_chunk,
                                            PCs_chunk, W, shared_T,
                                            thread_index, row_start,
                                            chunk_num_cells, batch_label,
                                            shared_slot,
                                            row_start >
                                            segment_row_offsets[segment_index])
                                    row_start = row_start + chunk_num_cells
                            if compute_objective:
                                kmeans_errors[group_index] += \
                                    group_kmeans_error
                                entropy_terms[group_index] += \
                                    group_entropy_term
                        barrier(barrier_flags, num_work_threads, thread_index,
                                epoch)

                        reduce_block_observed(
                            segment_observed, block_batch_segment_offsets,
                            block_observed, O, block_index, first_batch,
                            last_batch)
                        if compute_T:
                            reduce_shared_T(
                                shared_T, block_batch_segment_offsets,
                                segment_shared_slot, W, block_index,
                                thread_index, num_work_threads)
                base_epoch += 4 * num_blocks

                if compute_objective:
                    objective = compute_objective_terms(
                        O, column_sum, Pr_b, theta_batch, kmeans_errors,
                        entropy_terms, sigma, kmeans_error, entropy_term,
                        diversity_penalty)

                with gil:
                    PyErr_CheckSignals()
                    if early_stopping and verbose:
                        print(f'Clustering iteration {clustering_iteration:,}:'
                              f' objective = {objective:.2f} (k-means error = '
                              f'{kmeans_error:.2f}, entropy term = '
                              f'{entropy_term:.2f}, diversity penalty = '
                              f'{diversity_penalty:.2f})')

                if early_stopping:
                    if clustering_iteration <= 3:
                        past_clustering_objectives[
                            clustering_iteration - 1] = objective
                    else:
                        last_two = past_clustering_objectives[1] + \
                            past_clustering_objectives[2]
                        old = past_clustering_objectives[0] + last_two
                        new = last_two + objective
                        if old - new < clustering_tolerance * abs(old):
                            break
                        past_clustering_objectives[0] = \
                            past_clustering_objectives[1]
                        past_clustering_objectives[1] = \
                            past_clustering_objectives[2]
                        past_clustering_objectives[2] = objective

            converged = prev_objective - objective < \
                tolerance * abs(prev_objective)
            cold_start = not converged and iteration < max_iterations

            # When `early_stopping=True`, we could not know which clustering
            # iteration would be final in advance, so compute `W = R^T @ PCs`
            # here by streaming chunks using the saved `block_ratios`.
            if early_stopping:
                memset(&W[0, 0, 0], 0,
                       <unsigned long long> num_batches * num_clusters *
                       num_PCs * sizeof(float))
                with parallel(num_threads=num_work_threads):
                    thread_index = threadid()
                    epoch = base_epoch
                    first_group = <unsigned long long> num_block_groups * \
                        thread_index / num_work_threads
                    last_group = <unsigned long long> num_block_groups * \
                        (thread_index + 1) / num_work_threads
                    for block_index in range(num_blocks):
                        group_start = block_index * num_block_groups
                        for group_index in range(first_group, last_group):
                            for segment_index in range(
                                    group_segment_offsets[
                                        group_start + group_index],
                                    group_segment_offsets[
                                        group_start + group_index + 1]):
                                batch_label = segment_batch[segment_index]
                                shared_slot = \
                                    segment_shared_slot[segment_index]
                                ratio_row = \
                                    &block_ratios[block_index, batch_label, 0]
                                row_start = segment_row_offsets[segment_index]
                                segment_row_end = \
                                    segment_row_offsets[segment_index + 1]
                                while row_start < segment_row_end:
                                    chunk_num_cells = min(
                                        chunk_size,
                                        segment_row_end - row_start)
                                    sgemm(b'T', b'N', num_clusters,
                                          chunk_num_cells, num_PCs,
                                          two_over_sigma, &Y[0, 0], num_PCs,
                                          &ordered_Z[row_start, 0], num_PCs, 0,
                                          &distances[thread_index, 0, 0],
                                          num_clusters)
                                    for i in range(chunk_num_cells):
                                        distance_row = \
                                            &distances[thread_index, i, 0]
                                        R_row = &R_chunk[thread_index, i, 0]
                                        max_distance = distance_row[0]
                                        for j in range(1, num_clusters):
                                            if distance_row[j] > max_distance:
                                                max_distance = distance_row[j]
                                        norm = 0
                                        for j in range(num_clusters):
                                            value = fast_expf_le0(
                                                distance_row[j] -
                                                max_distance) * ratio_row[j]
                                            R_row[j] = value
                                            norm = norm + value
                                        inv_norm = <float> 1 / norm
                                        for j in range(num_clusters):
                                            R_row[j] *= inv_norm
                                    accumulate_W_chunk(
                                        PCs, ordered_cells, R_chunk, PCs_chunk,
                                        W, shared_T, thread_index, row_start,
                                        chunk_num_cells, batch_label,
                                        shared_slot,
                                        row_start >
                                        segment_row_offsets[segment_index])
                                    row_start = row_start + chunk_num_cells
                        barrier(barrier_flags, num_work_threads, thread_index,
                                epoch)
                        reduce_shared_T(
                            shared_T, block_batch_segment_offsets,
                            segment_shared_slot, W, block_index, thread_index,
                            num_work_threads)
                        if block_index + 1 < num_blocks:
                            barrier(barrier_flags, num_work_threads,
                                    thread_index, epoch)
                base_epoch += 2 * num_blocks - 1

            # Solve the ridge regression for each cluster's intercept and
            # batch-specific correction weights `W`
            for k in prange(num_clusters,
                            num_threads=min(num_work_threads, num_clusters)):
                for j in range(num_PCs):
                    intercepts[k, j] = 0
                norm = 0
                for i in range(num_batches):
                    if O[i, k] >= <float> 1e-5 * N_b[i]:
                        ridge_lambda = Pr_b[i] * column_sum[k] * alpha
                        factor = ridge_lambda / (O[i, k] + ridge_lambda)
                        norm = norm + factor * O[i, k]
                        for j in range(num_PCs):
                            intercepts[k, j] += factor * W[i, k, j]
                if norm > <float> 0:
                    norm = <float> 1 / norm
                    for j in range(num_PCs):
                        intercepts[k, j] *= norm
                for i in range(num_batches):
                    if O[i, k] < <float> 1e-5 * N_b[i]:
                        for j in range(num_PCs):
                            W[i, k, j] = 0
                    else:
                        factor = <float> 1 / (
                            O[i, k] + Pr_b[i] * column_sum[k] * alpha)
                        for j in range(num_PCs):
                            W[i, k, j] = factor * (
                                W[i, k, j] - O[i, k] * intercepts[k, j])

            # Correct `Z` in L2-resident chunks; if another Harmony iteration
            # follows (`cold_start`), immediately normalize into `ordered_Z`
            # and recompute `segment_observed` and `group_Y` barrier-free.
            with parallel(num_threads=num_work_threads):
                thread_index = threadid()
                epoch = base_epoch
                first_group = <unsigned long long> num_block_groups * \
                    thread_index / num_work_threads
                last_group = <unsigned long long> num_block_groups * \
                    (thread_index + 1) / num_work_threads
                if cold_start:
                    for group_index in range(first_group, last_group):
                        memset(&group_Y[group_index, 0, 0], 0,
                               <unsigned long long> num_clusters * num_PCs *
                               sizeof(float))
                for block_index in range(num_blocks):
                    group_start = block_index * num_block_groups
                    for group_index in range(first_group, last_group):
                        for segment_index in range(
                                group_segment_offsets[
                                    group_start + group_index],
                                group_segment_offsets[
                                    group_start + group_index + 1]):
                            batch_label = segment_batch[segment_index]
                            ratio_row = \
                                &block_ratios[block_index, batch_label, 0]
                            observed_row = &segment_observed[segment_index, 0]
                            if cold_start:
                                memset(observed_row, 0,
                                       num_clusters * sizeof(float))
                            row_start = segment_row_offsets[segment_index]
                            segment_row_end = \
                                segment_row_offsets[segment_index + 1]
                            while row_start < segment_row_end:
                                chunk_num_cells = min(
                                    chunk_size, segment_row_end - row_start)
                                sgemm(b'T', b'N', num_clusters,
                                      chunk_num_cells, num_PCs, two_over_sigma,
                                      &Y[0, 0], num_PCs,
                                      &ordered_Z[row_start, 0], num_PCs, 0,
                                      &distances[thread_index, 0, 0],
                                      num_clusters)
                                for i in range(chunk_num_cells):
                                    distance_row = \
                                        &distances[thread_index, i, 0]
                                    R_row = &R_chunk[thread_index, i, 0]
                                    max_distance = distance_row[0]
                                    for j in range(1, num_clusters):
                                        if distance_row[j] > max_distance:
                                            max_distance = distance_row[j]
                                    norm = 0
                                    for j in range(num_clusters):
                                        value = fast_expf_le0(
                                            distance_row[j] -
                                            max_distance) * ratio_row[j]
                                        R_row[j] = value
                                        norm = norm + value
                                    inv_norm = <float> 1 / norm
                                    for j in range(num_clusters):
                                        R_row[j] *= inv_norm
                                for i in range(chunk_num_cells):
                                    memcpy(
                                        &PCs_chunk[thread_index, i, 0],
                                        &PCs[ordered_cells[row_start + i], 0],
                                        num_PCs * sizeof(float))
                                sgemm(b'N', b'N', num_PCs, chunk_num_cells,
                                      num_clusters, -1, &W[batch_label, 0, 0],
                                      num_PCs, &R_chunk[thread_index, 0, 0],
                                      num_clusters, 1,
                                      &PCs_chunk[thread_index, 0, 0], num_PCs)
                                if cold_start:
                                    for i in range(chunk_num_cells):
                                        PC_row = &PCs_chunk[thread_index, i, 0]
                                        norm = 0
                                        for j in range(num_PCs):
                                            norm = norm + PC_row[j] * PC_row[j]
                                        norm = <float> 1 / sqrt(norm)
                                        for j in range(num_PCs):
                                            ordered_Z[row_start + i, j] = \
                                                PC_row[j] * norm
                                    sgemm(b'T', b'N', num_clusters,
                                          chunk_num_cells, num_PCs,
                                          two_over_sigma, &Y[0, 0], num_PCs,
                                          &ordered_Z[row_start, 0], num_PCs, 0,
                                          &distances[thread_index, 0, 0],
                                          num_clusters)
                                    for i in range(chunk_num_cells):
                                        distance_row = \
                                            &distances[thread_index, i, 0]
                                        R_row = &R_chunk[thread_index, i, 0]
                                        max_distance = distance_row[0]
                                        for j in range(1, num_clusters):
                                            if distance_row[j] > max_distance:
                                                max_distance = distance_row[j]
                                        norm = 0
                                        for j in range(num_clusters):
                                            value = fast_expf_le0(
                                                distance_row[j] - max_distance)
                                            R_row[j] = value
                                            norm = norm + value
                                        inv_norm = <float> 1 / norm
                                        for j in range(num_clusters):
                                            Rij = R_row[j] * inv_norm
                                            R_row[j] = Rij
                                            observed_row[j] += Rij
                                    sgemm(b'N', b'T', num_PCs, num_clusters,
                                          chunk_num_cells, 1,
                                          &ordered_Z[row_start, 0], num_PCs,
                                          &R_chunk[thread_index, 0, 0],
                                          num_clusters, 1,
                                          &group_Y[group_index, 0, 0], num_PCs)
                                else:
                                    for i in range(chunk_num_cells):
                                        memcpy(
                                            &Z[ordered_cells[row_start + i],
                                               0],
                                            &PCs_chunk[thread_index, i, 0],
                                            num_PCs * sizeof(float))
                                row_start = row_start + chunk_num_cells
                if cold_start:
                    barrier(barrier_flags, num_work_threads, thread_index,
                            epoch)
                    first_batch = <unsigned long long> num_batches * \
                        thread_index / num_work_threads
                    last_batch = <unsigned long long> num_batches * \
                        (thread_index + 1) / num_work_threads
                    for i in range(first_batch, last_batch):
                        memset(&O[i, 0], 0, num_clusters * sizeof(float))
                    for block_index in range(num_blocks):
                        reduce_block_observed(
                            segment_observed, block_batch_segment_offsets,
                            block_observed, O, block_index, first_batch,
                            last_batch)
            if cold_start:
                base_epoch += 1

            with gil:
                if verbose:
                    metrics = (
                        f'objective = {objective:.2f} (k-means error = '
                        f'{kmeans_error:.2f}, entropy term = '
                        f'{entropy_term:.2f}, diversity penalty = '
                        f'{diversity_penalty:.2f})')
                    if max_iterations == 2_147_483_647:
                        print(f'Completed {iteration:,} '
                              f'iteration{"" if iteration == 1 else "s"}: '
                              f'{metrics}')
                    else:
                        print(f'Completed {iteration:,} of {max_iterations:,} '
                              f'iteration'
                              f'{"" if max_iterations == 1 else "s"}: '
                              f'{metrics}')
                if converged:
                    if verbose:
                        print(f'Reached convergence after {iteration:,} '
                              f'iteration{"" if iteration == 1 else "s"}')
                    return
                prev_objective = objective
                PyErr_CheckSignals()

    if verbose:
        print(f'Failed to converge after {max_iterations:,} '
              f'iteration{"" if max_iterations == 1 else "s"}')
