# Functionality for pseudobulking, sample-covariate detection, marker-gene
# finding, and marker dot-plot aggregation.
#
# Key optimizations:
# - Cell group labels (cell types, sample IDs) are encoded as compact integers
#   in Python so counting, group mapping, and constancy checks run in parallel
#   without Polars group-by overhead.
# - For CSR group-by aggregation over all genes (`groupby_getnnz_csr` and
#   `groupby_sum_csr`), cells are bucketed by `(socket, group)` so each thread
#   reads rows from its local CPU socket's memory on multi-socket machines, and
#   each thread accumulates into its own non-overlapping output rows (using a
#   small scratch buffer only for buckets that straddle a thread boundary or
#   belong to additional sockets).
# - For `groupby_getnnz_csr` with few groups (at most 32) and a small per-
#   thread scratch footprint, rows are instead scanned sequentially in memory
#   order into per-thread count tables and reduced 64 genes at a time, avoiding
#   cell bucketing and random row jumps.
# - For `groupby_gene_subset_{csr,csc}` (used by `plot_markers()`), both CSR
#   and CSC sum values within the same fixed row blocks so floating-point
#   totals are bit-identical across thread counts and matrix formats.

import numpy as np
from cython.parallel cimport parallel, prange, threadid
from libc.limits cimport UINT_MAX
from libc.string cimport memcpy, memset
from libcpp.utility cimport pair
from .cyutils cimport atomic_or, get_thread_offset, lower_bound, sort
from .numa cimport numa_num_sockets, numa_vector, uninitialized_vector
from .types cimport indices_type, indptr_type, unsigned_, unsigned_code, \
    unsigned_integer, unsigned_long_long_, unsigned_numeric, unsigned_total


ctypedef pair[unsigned_, unsigned_] index_pair
ctypedef pair[unsigned_long_long_, unsigned_] marker_pair


cdef inline unsigned _num_row_blocks(const unsigned num_cells,
                                     const unsigned num_groups,
                                     const unsigned num_genes) noexcept nogil:
    # Deterministic number of row blocks shared by CSR and CSC gene-subset
    # aggregation so floating-point expression sums are bit-identical across
    # thread counts and sparse formats. Caps total block-sum buffer size at
    # 4M doubles (~32 MB) and ensures at least ~512 cells per block.
    cdef unsigned long long max_row_blocks = 1024, \
        max_buffer_elements = 4_194_304, \
        pair_size = <unsigned long long> num_groups * num_genes
    cdef unsigned max_blocks = min(
        max_row_blocks, max(1ULL, max_buffer_elements / pair_size))
    return min(max_blocks, max(1, num_cells / 512))


cdef unsigned _bucket_cells_by_group(
        const int[::1] group_map,
        const indptr_type[::1] indptr,
        const unsigned num_groups,
        const unsigned max_extra_buckets,
        uninitialized_vector[unsigned]& cell_map,
        uninitialized_vector[unsigned]& bucket_offsets,
        uninitialized_vector[unsigned]& bucket_group,
        unsigned num_threads) except *:
    # Group included cell indices (where `group_map[cell] >= 0`) into
    # contiguous buckets in `cell_map`, returning the number of non-empty
    # buckets. On multi-socket machines, we split the rows of `X` into one
    # contiguous chunk per CPU socket and bucket cells by group within each
    # socket's chunk, so threads read rows from their local socket's memory. If
    # the extra per-socket buckets would exceed `max_extra_buckets`, we fall
    # back to a single bucket per group across the whole matrix.
    cdef unsigned scatter_threads, num_sockets, thread_index, start, end, \
        cell, non_empty_buckets, socket, group, socket_total, count, \
        num_cells = group_map.shape[0], max_count_entries = 16_777_216, \
        offset = 0, num_buckets = 0
    cdef int mapped_group
    cdef uninitialized_vector[unsigned] counts_buffer
    cdef unsigned[:, ::1] counts

    # Bound the per-thread count table to 64 MB when `num_groups` is very large
    scatter_threads = min(
        num_threads, min(num_cells, max(1, max_count_entries / num_groups)))
    num_sockets = min(numa_num_sockets(), scatter_threads)
    if max_extra_buckets == 0:
        num_sockets = 1
    counts_buffer.resize(<unsigned long long> scatter_threads * num_groups)
    counts = <unsigned[:scatter_threads, :num_groups]> counts_buffer.data()

    with nogil:
        # Pass 1: count cells per group in each thread's non-zero-balanced row
        # slice of `X`
        with parallel(num_threads=scatter_threads):
            thread_index = threadid()
            start, end = get_thread_offset(
                indptr, thread_index, scatter_threads)
            memset(&counts[thread_index, 0], 0, num_groups * sizeof(unsigned))
            for cell in range(start, end):
                mapped_group = group_map[cell]
                if mapped_group >= 0:
                    counts[thread_index, mapped_group] += 1

        # Fall back to one bucket per group if the extra per-socket buckets
        # would exceed our scratch memory budget
        if num_sockets > 1:
            non_empty_buckets = 0
            for socket in range(num_sockets):
                start = socket * scatter_threads / num_sockets
                end = (socket + 1) * scatter_threads / num_sockets
                for group in range(num_groups):
                    socket_total = 0
                    for thread_index in range(start, end):
                        socket_total += counts[thread_index, group]
                    if socket_total > 0:
                        non_empty_buckets += 1
            if non_empty_buckets > num_groups and \
                    non_empty_buckets - num_groups > max_extra_buckets:
                num_sockets = 1

    bucket_offsets.resize(<unsigned long long> num_groups * num_sockets + 1)
    bucket_group.resize(<unsigned long long> num_groups * num_sockets)

    with nogil:
        # Compute prefix offsets for each `(socket, group)` bucket and each
        # thread's slice within that bucket
        bucket_offsets[0] = 0
        for socket in range(num_sockets):
            start = socket * scatter_threads / num_sockets
            end = (socket + 1) * scatter_threads / num_sockets
            for group in range(num_groups):
                for thread_index in range(start, end):
                    count = counts[thread_index, group]
                    counts[thread_index, group] = offset
                    offset += count
                if offset > bucket_offsets[num_buckets]:
                    bucket_group[num_buckets] = group
                    num_buckets += 1
                    bucket_offsets[num_buckets] = offset

    cell_map.resize(offset)

    with nogil, parallel(num_threads=scatter_threads):
        # Pass 2: scatter cell indices into their bucket positions
        thread_index = threadid()
        start, end = get_thread_offset(indptr, thread_index, scatter_threads)
        for cell in range(start, end):
            mapped_group = group_map[cell]
            if mapped_group >= 0:
                cell_map[counts[thread_index, mapped_group]] = cell
                counts[thread_index, mapped_group] += 1

    return num_buckets


cdef unsigned _plan_csr_buckets(
        const indptr_type[::1] indptr,
        const unsigned[::1] cell_map,
        const unsigned[::1] bucket_offsets,
        const unsigned[::1] bucket_group,
        const unsigned num_groups,
        const unsigned num_threads,
        uninitialized_vector[unsigned]& bucket_extra_slot,
        uninitialized_vector[unsigned]& extra_bucket_group,
        uninitialized_vector[unsigned]& thread_cells,
        uninitialized_vector[index_pair]& thread_buckets,
        uninitialized_vector[index_pair]& splits,
        unsigned& num_splits,
        unsigned& num_extra) except *:
    # Divide the bucketed cells in `cell_map` across threads so every thread
    # processes roughly the same number of non-zeros (estimated in 256-cell
    # blocks). Also identify:
    # - `bucket_extra_slot`: for groups split across multiple sockets, the
    #   first bucket writes directly into the final output row (`UINT_MAX`),
    #   while any additional sockets' buckets write into a scratch row.
    # - `splits`: buckets that straddle a boundary between two or more threads
    #   and therefore accumulate into per-thread scratch rows before merging.
    cdef unsigned group, bucket, chunk_threads, block, j, cell, thread_index, \
        start, end, num_buckets = bucket_group.shape[0], \
        num_cells = bucket_offsets[num_buckets], \
        num_blocks = (num_cells + 255) / 256, active_threads = 0
    cdef long long block_nnz
    cdef uninitialized_vector[unsigned] group_first_bucket
    cdef uninitialized_vector[long long] prefix_buffer
    cdef long long[::1] prefix

    num_splits = num_extra = 0
    group_first_bucket.resize(num_groups)
    bucket_extra_slot.resize(num_buckets)
    prefix_buffer.resize(num_blocks + 1)
    prefix = <long long[:num_blocks + 1]> prefix_buffer.data()
    thread_cells.resize(num_threads + 1)
    thread_buckets.resize(num_threads)
    splits.resize(num_threads)

    with nogil:
        for group in range(num_groups):
            group_first_bucket[group] = UINT_MAX
        for bucket in range(num_buckets):
            group = bucket_group[bucket]
            if group_first_bucket[group] == UINT_MAX:
                group_first_bucket[group] = bucket
                bucket_extra_slot[bucket] = UINT_MAX
            else:
                bucket_extra_slot[bucket] = num_extra
                num_extra += 1
    if num_extra > 0:
        extra_bucket_group.resize(num_extra)

    with nogil:
        if num_extra > 0:
            for bucket in range(num_buckets):
                if bucket_extra_slot[bucket] != UINT_MAX:
                    extra_bucket_group[bucket_extra_slot[bucket]] = \
                        bucket_group[bucket]

        prefix[0] = 0
        chunk_threads = min(num_threads, num_blocks)
        for block in prange(num_blocks, num_threads=chunk_threads):
            block_nnz = 0
            for j in range(block * 256, min((block + 1) * 256, num_cells)):
                cell = cell_map[j]
                block_nnz = block_nnz + indptr[cell + 1] - indptr[cell]
            prefix[block + 1] = block_nnz
        for block in range(num_blocks):
            prefix[block + 1] += prefix[block]
        if prefix[num_blocks] == 0:
            return 0

        thread_cells[0] = 0
        for thread_index in range(chunk_threads):
            start, end = get_thread_offset(prefix, thread_index, chunk_threads)
            if end > start:
                active_threads += 1
                thread_cells[active_threads] = min(end * 256, num_cells)

        thread_buckets[0].first = bucket = 0
        for thread_index in range(1, active_threads):
            cell = thread_cells[thread_index]
            while bucket_offsets[bucket + 1] <= cell:
                bucket += 1
            thread_buckets[thread_index].first = bucket
            thread_buckets[thread_index - 1].second = \
                bucket - (cell == bucket_offsets[bucket])
            if cell > bucket_offsets[bucket]:
                if num_splits > 0 and bucket == thread_buckets[
                        splits[num_splits - 1].first].second:
                    splits[num_splits - 1].second = thread_index
                else:
                    splits[num_splits] = \
                        index_pair(thread_index - 1, thread_index)
                    num_splits += 1
        thread_buckets[active_threads - 1].second = num_buckets - 1
    return active_threads


cdef inline void _accumulate_bucket_csr(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const indptr_type[::1] indptr,
        const unsigned[::1] cell_map,
        const unsigned start,
        const unsigned end,
        unsigned_total[:, ::1] target,
        const unsigned target_row) noexcept nogil:
    cdef unsigned cell, row
    cdef unsigned long long index

    for cell in range(start, end):
        row = cell_map[cell]
        for index in range(<unsigned long long> indptr[row],
                           <unsigned long long> indptr[row + 1]):
            if unsigned_total is unsigned_:
                target[target_row, indices[index]] += 1
            elif unsigned_numeric is float or unsigned_numeric is double:
                target[target_row, indices[index]] += <long long> data[index]
            else:
                target[target_row, indices[index]] += data[index]


cdef void _groupby_bucketed_csr(const unsigned_numeric[::1] data,
                                const indices_type[::1] indices,
                                const indptr_type[::1] indptr,
                                const int[::1] group_map,
                                unsigned_total[:, ::1] output,
                                unsigned num_threads) except *:
    # Shared three-phase CSR group-by aggregation used by both
    # `groupby_getnnz_csr` (when `output` is `uint32`, adding 1 per non-zero)
    # and `groupby_sum_csr` (when `output` is `uint64`, adding `data[index]`).
    # Expects `output` to be zero-initialized.
    cdef unsigned max_extra_buckets, num_buckets, active_threads, \
        thread_index, first_bucket, bucket, group, start, end, slot, \
        blocks_per_split, num_blocks, block, split_index, sub_block, \
        first_thread, extra_slot, gene, num_chunks, gene_threads, \
        num_genes = output.shape[1], scratch_budget_divisor = 64, \
        num_groups = output.shape[0], num_splits = 0, num_extra = 0
    cdef unsigned long long matrix_bytes, row_bytes
    cdef bint is_split
    cdef uninitialized_vector[unsigned] cell_map_buffer, \
        bucket_offsets_buffer, bucket_group_buffer, bucket_extra_slot, \
        extra_bucket_group, thread_cells
    cdef uninitialized_vector[index_pair] thread_buckets, splits
    cdef unsigned[::1] cell_map, bucket_offsets, bucket_group
    cdef numa_vector[unsigned] split_buffer_32, extra_buffer_32
    cdef numa_vector[unsigned long long] split_buffer_64, extra_buffer_64
    cdef unsigned_total[:, ::1] split_output, extra_output

    # Allow extra per-socket buckets only while their scratch output rows stay
    # within 1/64 of the input matrix's memory footprint (counting `indices` as
    # if they were as wide as `indptr`)
    matrix_bytes = \
        <unsigned long long> indices.shape[0] * sizeof(indptr_type)
    if unsigned_total is unsigned_long_long_:
        matrix_bytes += \
            <unsigned long long> data.shape[0] * sizeof(unsigned_numeric)
    row_bytes = <unsigned long long> num_genes * sizeof(unsigned_total)
    max_extra_buckets = min(
        <unsigned long long> UINT_MAX,
        matrix_bytes / (scratch_budget_divisor * row_bytes))

    num_buckets = _bucket_cells_by_group(
        group_map, indptr, num_groups, max_extra_buckets, cell_map_buffer,
        bucket_offsets_buffer, bucket_group_buffer, num_threads)
    cell_map = <unsigned[:cell_map_buffer.size()]> cell_map_buffer.data()
    bucket_offsets = <unsigned[:num_buckets + 1]> bucket_offsets_buffer.data()
    bucket_group = <unsigned[:num_buckets]> bucket_group_buffer.data()

    active_threads = _plan_csr_buckets(
        indptr, cell_map, bucket_offsets, bucket_group, num_groups,
        num_threads, bucket_extra_slot, extra_bucket_group, thread_cells,
        thread_buckets, splits, num_splits, num_extra)
    if active_threads == 0:
        return

    if num_splits > 0:
        if unsigned_total is unsigned_:
            split_buffer_32 = numa_vector[unsigned_](active_threads)
            split_buffer_32.resize(
                <unsigned long long> 2 * active_threads * num_genes)
            split_output = <unsigned[:2 * active_threads, :num_genes]> \
                split_buffer_32.data()
        else:
            split_buffer_64 = numa_vector[unsigned_long_long_](active_threads)
            split_buffer_64.resize(
                <unsigned long long> 2 * active_threads * num_genes)
            split_output = \
                <unsigned long long[:2 * active_threads, :num_genes]> \
                split_buffer_64.data()
    if num_extra > 0:
        if unsigned_total is unsigned_:
            extra_buffer_32 = numa_vector[unsigned_](active_threads)
            extra_buffer_32.resize(<unsigned long long> num_extra * num_genes)
            extra_output = \
                <unsigned[:num_extra, :num_genes]> extra_buffer_32.data()
        else:
            extra_buffer_64 = numa_vector[unsigned_long_long_](active_threads)
            extra_buffer_64.resize(<unsigned long long> num_extra * num_genes)
            extra_output = \
                <unsigned long long[:num_extra, :num_genes]> \
                extra_buffer_64.data()

    with nogil:
        # Phase 1: each thread accumulates its assigned buckets
        with parallel(num_threads=active_threads):
            thread_index = threadid()
            first_bucket = thread_buckets[thread_index].first
            for bucket in range(
                    first_bucket, thread_buckets[thread_index].second + 1):
                group = bucket_group[bucket]
                start = max(thread_cells[thread_index], bucket_offsets[bucket])
                end = min(thread_cells[thread_index + 1],
                          bucket_offsets[bucket + 1])
                is_split = (start > bucket_offsets[bucket] or
                            end < bucket_offsets[bucket + 1])
                if is_split:
                    slot = 2 * thread_index + (bucket != first_bucket)
                    _accumulate_bucket_csr(
                        data, indices, indptr, cell_map, start, end,
                        split_output, slot)
                elif bucket_extra_slot[bucket] == UINT_MAX:
                    _accumulate_bucket_csr(
                        data, indices, indptr, cell_map, start, end,
                        output, group)
                else:
                    _accumulate_bucket_csr(
                        data, indices, indptr, cell_map, start, end,
                        extra_output, bucket_extra_slot[bucket])

        # Phase 2: reduce boundary buckets that were split across threads
        if num_splits > 0:
            blocks_per_split = min(
                num_genes, (active_threads + num_splits - 1) / num_splits)
            num_blocks = num_splits * blocks_per_split
            for block in prange(num_blocks,
                                num_threads=min(active_threads, num_blocks)):
                split_index = block / blocks_per_split
                sub_block = block % blocks_per_split
                first_thread = splits[split_index].first
                bucket = thread_buckets[first_thread].second
                group = bucket_group[bucket]
                start = <unsigned long long> sub_block * num_genes / \
                    blocks_per_split
                end = <unsigned long long> (sub_block + 1) * num_genes / \
                    blocks_per_split
                extra_slot = bucket_extra_slot[bucket]
                for thread_index in range(first_thread,
                                          splits[split_index].second + 1):
                    slot = 2 * thread_index + (
                        thread_index == first_thread and
                        bucket != thread_buckets[first_thread].first)
                    if extra_slot == UINT_MAX:
                        for gene in range(start, end):
                            output[group, gene] += split_output[slot, gene]
                    else:
                        for gene in range(start, end):
                            extra_output[extra_slot, gene] += \
                                split_output[slot, gene]

        # Phase 3: fold additional sockets' partial rows into `output`
        if num_extra > 0:
            num_chunks = (num_genes + 63) / 64
            gene_threads = min(active_threads, num_chunks)
            with parallel(num_threads=gene_threads):
                thread_index = threadid()
                start = (<unsigned long long> thread_index * num_chunks /
                         gene_threads) * 64
                end = min(
                    (<unsigned long long> (thread_index + 1) * num_chunks /
                     gene_threads) * 64,
                    <unsigned long long> num_genes)
                for slot in range(num_extra):
                    group = extra_bucket_group[slot]
                    for gene in range(start, end):
                        output[group, gene] += extra_output[slot, gene]


cdef inline void _reduce_nnz_chunk(const unsigned[:, ::1] thread_nnz,
                                   unsigned[:, ::1] nnz,
                                   const unsigned active_threads,
                                   const unsigned num_groups,
                                   const unsigned group,
                                   const unsigned start,
                                   const unsigned count) noexcept nogil:
    # Helper so `accumulated` lives on each OpenMP thread's private stack
    # rather than being shared across threads in `with parallel(...)`
    cdef unsigned accumulated[64]
    cdef unsigned gene, block, slot

    for gene in range(count):
        accumulated[gene] = 0
    for block in range(active_threads):
        slot = block * num_groups + group
        for gene in range(count):
            accumulated[gene] += thread_nnz[slot, start + gene]
    for gene in range(count):
        nnz[group, start + gene] = accumulated[gene]


def build_group_map(const unsigned_code[::1] codes,
                    const unsigned_code[::1] secondary_codes,
                    const unsigned char[::1] QC_mask,
                    const int[::1] code_to_group,
                    const unsigned num_secondary_codes,
                    int[::1] group_map,
                    unsigned num_threads):
    # Map each cell to its final group index (`0..num_groups - 1`), or `-1` if
    # excluded by `QC_mask` or `code_to_group`. When `secondary_codes` is
    # provided (for 2D `(cell_type, ID)` grouping in `pseudobulk()`), look up
    # the flattened pair `codes[cell] * num_secondary_codes +
    # secondary_codes[cell]`.
    cdef unsigned cell, code, num_cells = codes.shape[0]
    cdef bint has_QC = QC_mask is not None, \
        has_secondary = secondary_codes is not None

    for cell in prange(num_cells, nogil=True,
                       num_threads=min(num_threads, num_cells)):
        if has_QC and not QC_mask[cell]:
            group_map[cell] = -1
        else:
            code = codes[cell] * num_secondary_codes + secondary_codes[cell] \
                if has_secondary else codes[cell]
            group_map[cell] = code_to_group[code]


cdef void check_constant_range(const unsigned_code[::1] codes,
                               const unsigned char[::1] QC_mask,
                               const int[::1] first_cell,
                               const unsigned_integer* values,
                               const unsigned char* valid_mask,
                               const bint is_float,
                               const unsigned start,
                               const unsigned end,
                               bint& not_constant) noexcept nogil:
    # Set `not_constant` to True if any QC-passing cell from `start` to `end`
    # has a different value than the first cell with the same code. Treats
    # null == null, NaN == NaN, and -0.0 == +0.0.
    cdef unsigned cell, reference_cell
    cdef bint is_float64 = unsigned_integer is unsigned_long_long_, \
        has_valid = valid_mask != NULL, has_QC = QC_mask is not None
    cdef unsigned long long value, reference_value, \
        float_magnitude_mask = \
            0x7fffffffffffffff if is_float64 else 0x7fffffff, \
        float_infinity_bits = \
            0x7ff0000000000000 if is_float64 else 0x7f800000, \
        float_sign_bit = 0x8000000000000000 if is_float64 else 0x80000000

    for cell in range(start, end):
        if cell % 4096 == 0 and not_constant:
            break
        if has_QC and not QC_mask[cell]:
            continue
        reference_cell = first_cell[codes[cell]]
        if has_valid:
            if valid_mask[cell] != valid_mask[reference_cell]:
                atomic_or(not_constant, True)
                break
            if not valid_mask[cell]:
                continue
        value = values[cell]
        reference_value = values[reference_cell]
        if value != reference_value:
            if is_float and (
                    ((value & float_magnitude_mask) > float_infinity_bits and
                     (reference_value & float_magnitude_mask) >
                     float_infinity_bits) or
                    (value | reference_value) == float_sign_bit):
                continue
            atomic_or(not_constant, True)
            break


def check_constant_by_group(const unsigned_code[::1] codes,
                            const unsigned char[::1] QC_mask,
                            const int[::1] first_cell,
                            list columns,
                            list valid_masks,
                            const unsigned[::1] itemsizes,
                            const unsigned char[::1] is_float,
                            bint[::1] not_constant,
                            unsigned num_threads):
    # Set `not_constant[column]` to True for each of `columns` (with optional
    # `valid_masks` for nulls) where any two QC-passing cells sharing a code in
    # `codes` have different values. Checks all columns in a single parallel
    # region, without synchronizing between columns, since threads that wait
    # for each other too often may fall asleep and be slow to wake up.
    cdef unsigned column, thread_index, start, end, \
        num_columns = itemsizes.shape[0], num_cells = codes.shape[0]
    cdef const unsigned char* values
    cdef const unsigned char* valid_mask
    cdef const unsigned char[::1] view
    cdef uninitialized_vector[const unsigned char*] value_pointers, \
        valid_mask_pointers

    value_pointers.resize(num_columns)
    valid_mask_pointers.resize(num_columns)
    for column in range(num_columns):
        view = columns[column]
        value_pointers[column] = &view[0]
        view = valid_masks[column]
        if view is None:
            valid_mask_pointers[column] = NULL
        else:
            valid_mask_pointers[column] = &view[0]

    num_threads = min(num_threads, num_cells)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start = <unsigned long long> thread_index * num_cells / num_threads
        end = <unsigned long long> (thread_index + 1) * num_cells / num_threads
        for column in range(num_columns):
            values = value_pointers[column]
            valid_mask = valid_mask_pointers[column]
            if itemsizes[column] == 1:
                check_constant_range(
                    codes, QC_mask, first_cell, values, valid_mask,
                    is_float[column], start, end, not_constant[column])
            elif itemsizes[column] == 2:
                check_constant_range(
                    codes, QC_mask, first_cell, <const unsigned short*> values,
                    valid_mask, is_float[column], start, end,
                    not_constant[column])
            elif itemsizes[column] == 4:
                check_constant_range(
                    codes, QC_mask, first_cell, <const unsigned*> values,
                    valid_mask, is_float[column], start, end,
                    not_constant[column])
            else:
                check_constant_range(
                    codes, QC_mask, first_cell,
                    <const unsigned long long*> values, valid_mask,
                    is_float[column], start, end, not_constant[column])


def compute_markers(const unsigned[:, ::1] detection_count,
                    const unsigned[::1] num_cells_per_cell_type,
                    const unsigned total_num_cells,
                    const float min_detection_rate,
                    const float min_fold_change,
                    const bint pareto,
                    const bint drop_last,
                    float[:, ::1] detection_rate,
                    float[:, ::1] fold_change,
                    char[:, ::1] is_pareto,
                    unsigned num_threads):
    # Compute detection rates, fold changes, and (optionally) Pareto-front
    # markers in O(K log K) per cell type. When `detection_rate is None`, runs
    # in sparse marker-only mode (skipping dense matrix allocations and most
    # fold-change divisions) and returns `(cell_type_indices, gene_indices,
    # marker_detection_rate, marker_fold_change)`.
    cdef unsigned gene, cell_type, background_num_cells, num_candidates, \
        count, detection_rate_bits, background_count, fold_change_bits, \
        max_fold_change_bits, num_kept, k, total_markers, \
        min_detection_rate_bits = 0, min_fold_change_bits = 0, \
        num_genes = detection_count.shape[1], \
        num_cell_types = detection_count.shape[0], \
        output_cell_types = num_cell_types - drop_last, \
        float32_infinity_bits = 0x7f800000, float32_NaN_bits = 0x7fc00000
    cdef unsigned long long total_count, num_cells, offset, key
    cdef float pair_detection_rate, pair_fold_change
    cdef bint sparse_mode = detection_rate is None, \
        compute_pareto_candidates = is_pareto is not None or sparse_mode
    cdef uninitialized_vector[unsigned] total_detection_count_buffer, \
        marker_counts, marker_offsets
    cdef uninitialized_vector[marker_pair] candidates
    cdef unsigned[::1] total_detection_count, cell_type_indices_view, \
        gene_indices_view
    cdef float[::1] marker_detection_rate_view, marker_fold_change_view

    memcpy(&min_detection_rate_bits, &min_detection_rate, sizeof(unsigned))
    memcpy(&min_fold_change_bits, &min_fold_change, sizeof(unsigned))

    total_detection_count_buffer.resize(num_genes)
    total_detection_count = \
        <unsigned[:num_genes]> total_detection_count_buffer.data()
    if compute_pareto_candidates:
        candidates.resize(<unsigned long long> output_cell_types * num_genes)
    if sparse_mode:
        marker_counts.resize(output_cell_types)
        marker_offsets.resize(output_cell_types + 1)

    with nogil:
        for gene in prange(num_genes,
                           num_threads=min(num_threads, num_genes)):
            total_count = 0
            for cell_type in range(num_cell_types):
                total_count = total_count + detection_count[cell_type, gene]
            total_detection_count[gene] = total_count

        # Always run via `prange` (no separate serial branch) so `-ffast-math`
        # produces identical rounding across thread counts
        for cell_type in prange(
                output_cell_types,
                num_threads=min(num_threads, output_cell_types)):
            num_cells = num_cells_per_cell_type[cell_type]
            background_num_cells = total_num_cells - num_cells
            num_candidates = 0
            offset = <unsigned long long> cell_type * num_genes

            for gene in range(num_genes):
                count = detection_count[cell_type, gene]
                pair_detection_rate = <float> (<double> count / num_cells)
                if sparse_mode:
                    detection_rate_bits = 0
                    memcpy(&detection_rate_bits, &pair_detection_rate,
                           sizeof(unsigned))
                    if detection_rate_bits < min_detection_rate_bits:
                        continue
                    background_count = total_detection_count[gene] - count
                    if background_count == 0:
                        fold_change_bits = float32_infinity_bits
                    else:
                        pair_fold_change = <float> (
                            (<double> count * background_num_cells) /
                            (num_cells * background_count))
                        fold_change_bits = 0
                        memcpy(&fold_change_bits, &pair_fold_change,
                               sizeof(unsigned))
                    if fold_change_bits >= min_fold_change_bits:
                        candidates[offset + num_candidates] = marker_pair(
                            (<unsigned long long> ~detection_rate_bits << 32) |
                            ~fold_change_bits, ~gene)
                        num_candidates = num_candidates + 1
                else:
                    background_count = total_detection_count[gene] - count
                    if background_count == 0:
                        pair_fold_change = 0
                        fold_change_bits = float32_infinity_bits if count > 0 \
                            else float32_NaN_bits
                        memcpy(&pair_fold_change, &fold_change_bits,
                               sizeof(float))
                    else:
                        pair_fold_change = <float> (
                            (<double> count * background_num_cells) /
                            (num_cells * background_count))
                        fold_change_bits = 0
                        memcpy(&fold_change_bits, &pair_fold_change,
                               sizeof(unsigned))
                    detection_rate[cell_type, gene] = pair_detection_rate
                    fold_change[cell_type, gene] = pair_fold_change
                    if is_pareto is not None:
                        detection_rate_bits = 0
                        memcpy(&detection_rate_bits, &pair_detection_rate,
                               sizeof(unsigned))
                        if count > 0 and \
                                detection_rate_bits >= \
                                min_detection_rate_bits and \
                                fold_change_bits >= min_fold_change_bits:
                            if pareto:
                                is_pareto[cell_type, gene] = 0
                                candidates[offset + num_candidates] = \
                                    marker_pair(
                                        (<unsigned long long>
                                         ~detection_rate_bits << 32) |
                                        ~fold_change_bits, ~gene)
                                num_candidates = num_candidates + 1
                            else:
                                is_pareto[cell_type, gene] = 1
                        else:
                            is_pareto[cell_type, gene] = 0

            if compute_pareto_candidates and pareto and num_candidates > 0:
                # Pack bitwise-complemented IEEE-754 bits so an ascending sort
                # orders candidates by descending detection rate, descending
                # fold change, and descending gene index (even under `-Ofast`
                # where floating-point infinity comparisons are unsafe), then
                # sweep once to keep genes that set a new maximum fold change
                sort(candidates.data() + offset,
                     candidates.data() + offset + num_candidates)
                max_fold_change_bits = 0
                num_kept = 0
                for k in range(num_candidates):
                    key = candidates[offset + k].first
                    fold_change_bits = ~key
                    if fold_change_bits > max_fold_change_bits:
                        max_fold_change_bits = fold_change_bits
                        if sparse_mode:
                            candidates[offset + num_kept] = \
                                candidates[offset + k]
                            num_kept = num_kept + 1
                        else:
                            is_pareto[cell_type,
                                      ~candidates[offset + k].second] = 1
                num_candidates = num_kept

            if sparse_mode:
                marker_counts[cell_type] = num_candidates

        if sparse_mode:
            marker_offsets[0] = 0
            for cell_type in range(output_cell_types):
                marker_offsets[cell_type + 1] = \
                    marker_offsets[cell_type] + marker_counts[cell_type]

    if not sparse_mode:
        return None

    total_markers = marker_offsets[output_cell_types]
    cell_type_indices = np.empty(total_markers, dtype=np.uint32)
    gene_indices = np.empty(total_markers, dtype=np.uint32)
    marker_detection_rate = np.empty(total_markers, dtype=np.float32)
    marker_fold_change = np.empty(total_markers, dtype=np.float32)
    cell_type_indices_view = cell_type_indices
    gene_indices_view = gene_indices
    marker_detection_rate_view = marker_detection_rate
    marker_fold_change_view = marker_fold_change

    with nogil:
        for cell_type in range(output_cell_types):
            offset = <unsigned long long> cell_type * num_genes
            num_kept = marker_counts[cell_type]
            k = marker_offsets[cell_type]
            for gene in range(num_kept):
                # Surviving Pareto candidates are in ascending fold-change
                # order, so reversing them outputs descending fold-change order
                key = candidates[offset + (
                    num_kept - 1 - gene if pareto else gene)].first
                detection_rate_bits = ~(key >> 32)
                fold_change_bits = ~key
                cell_type_indices_view[k + gene] = cell_type
                gene_indices_view[k + gene] = ~candidates[offset + (
                    num_kept - 1 - gene if pareto else gene)].second
                memcpy(&marker_detection_rate_view[k + gene],
                       &detection_rate_bits, sizeof(float))
                memcpy(&marker_fold_change_view[k + gene],
                       &fold_change_bits, sizeof(float))
    return cell_type_indices, gene_indices, marker_detection_rate, \
        marker_fold_change


def count_groups(const unsigned_code[::1] codes,
                 const unsigned_code[::1] secondary_codes,
                 const unsigned char[::1] QC_mask,
                 unsigned[::1] counts,
                 int[::1] first_cell,
                 int[::1] secondary_first_cell,
                 unsigned num_threads):
    # Count QC-passing cells per integer code in `codes` (or per flattened
    # `(codes[cell], secondary_codes[cell])` pair when `secondary_codes` is
    # given, as in `pseudobulk()`). Also record the index of the first
    # QC-passing cell with each code in `first_cell` (and
    # `secondary_first_cell`), or `-1` if no QC-passing cell has that code, so
    # callers can recover the original Polars labels and sample covariates
    # without scanning the full table.
    cdef unsigned count_threads, thread_index, start, end, primary_code, \
        secondary_code, cell, code, total, num_cells = codes.shape[0], \
        max_count_entries = 16_777_216, num_codes = counts.shape[0], \
        num_primary_codes = first_cell.shape[0], \
        num_secondary_codes = \
            secondary_first_cell.shape[0] if secondary_first_cell is not None \
            else 1
    cdef bint has_secondary = secondary_codes is not None, \
        has_QC = QC_mask is not None
    cdef uninitialized_vector[unsigned] thread_counts_buffer
    cdef uninitialized_vector[int] thread_first_cell_buffer, \
        thread_secondary_first_cell_buffer
    cdef unsigned[:, ::1] thread_counts
    cdef int[:, ::1] thread_first_cell, thread_secondary_first_cell

    # Bound the per-thread count table to 64 MB when `num_codes` is large
    count_threads = min(
        num_threads, min(num_cells, max(1, max_count_entries / num_codes)))
    thread_counts_buffer.resize(<unsigned long long> count_threads * num_codes)
    thread_counts = \
        <unsigned[:count_threads, :num_codes]> thread_counts_buffer.data()
    thread_first_cell_buffer.resize(
        <unsigned long long> count_threads * num_primary_codes)
    thread_first_cell = <int[:count_threads, :num_primary_codes]> \
        thread_first_cell_buffer.data()
    if has_secondary:
        thread_secondary_first_cell_buffer.resize(
            <unsigned long long> count_threads * num_secondary_codes)
        thread_secondary_first_cell = \
            <int[:count_threads, :num_secondary_codes]> \
            thread_secondary_first_cell_buffer.data()

    with nogil:
        with parallel(num_threads=count_threads):
            thread_index = threadid()
            start = \
                <unsigned long long> thread_index * num_cells / count_threads
            end = <unsigned long long> (thread_index + 1) * num_cells / \
                count_threads
            memset(&thread_counts[thread_index, 0], 0,
                   num_codes * sizeof(unsigned))
            for primary_code in range(num_primary_codes):
                thread_first_cell[thread_index, primary_code] = -1
            if has_secondary:
                for secondary_code in range(num_secondary_codes):
                    thread_secondary_first_cell[thread_index,
                                                secondary_code] = -1
            for cell in range(start, end):
                if has_QC and not QC_mask[cell]:
                    continue
                primary_code = codes[cell]
                if thread_first_cell[thread_index, primary_code] < 0:
                    thread_first_cell[thread_index, primary_code] = cell
                if has_secondary:
                    secondary_code = secondary_codes[cell]
                    if thread_secondary_first_cell[thread_index,
                                                   secondary_code] < 0:
                        thread_secondary_first_cell[
                            thread_index, secondary_code] = cell
                    thread_counts[
                        thread_index,
                        primary_code * num_secondary_codes +
                        secondary_code] += 1
                else:
                    thread_counts[thread_index, primary_code] += 1

        for code in prange(num_codes,
                           num_threads=min(count_threads, num_codes)):
            total = 0
            for thread_index in range(count_threads):
                total = total + thread_counts[thread_index, code]
            counts[code] = total

        for primary_code in range(num_primary_codes):
            first_cell[primary_code] = -1
            for thread_index in range(count_threads):
                if thread_first_cell[thread_index, primary_code] >= 0:
                    first_cell[primary_code] = \
                        thread_first_cell[thread_index, primary_code]
                    break
        if has_secondary:
            for secondary_code in range(num_secondary_codes):
                secondary_first_cell[secondary_code] = -1
                for thread_index in range(count_threads):
                    if thread_secondary_first_cell[thread_index,
                                                   secondary_code] >= 0:
                        secondary_first_cell[secondary_code] = \
                            thread_secondary_first_cell[thread_index,
                                                        secondary_code]
                        break


cdef void _groupby_gene_subset_csc(const unsigned_numeric[::1] data,
                                   const indices_type[::1] indices,
                                   const indptr_type[::1] indptr,
                                   const int[::1] group_map,
                                   const unsigned[::1] gene_map,
                                   const bint is_sorted,
                                   unsigned[:, ::1] nnz,
                                   double[:, ::1] total,
                                   unsigned num_threads) noexcept:
    # Aggregate detection counts and (when `total` is provided) expression sums
    # for a subset of genes in a CSC matrix. Expression sums accumulate within
    # the same fixed row blocks as `groupby_gene_subset_csr` so floating-point
    # totals are bit-identical across thread counts and matrix formats.
    cdef unsigned k, gene, thread_index, start, end, num_blocks, num_tasks, \
        task, column_index, block, group, block_start, block_end, \
        num_genes = gene_map.shape[0], num_cells = group_map.shape[0], \
        num_groups = nnz.shape[0]
    cdef unsigned long long position, column_start, column_end, \
        block_position, block_position_end
    cdef int mapped_group
    cdef double sum_value
    cdef bint has_total = total is not None
    cdef const indices_type* base
    cdef uninitialized_vector[long long] prefix_buffer
    cdef uninitialized_vector[unsigned] block_nnz_buffer
    cdef uninitialized_vector[double] block_total_buffer
    cdef long long[::1] prefix
    cdef unsigned[:, :, ::1] block_nnz
    cdef double[:, :, ::1] block_total

    if not has_total:
        nnz[:] = 0
        prefix_buffer.resize(num_genes + 1)
        prefix = <long long[:num_genes + 1]> prefix_buffer.data()
        num_threads = min(num_threads, num_genes)
        with nogil:
            prefix[0] = 0
            for k in range(num_genes):
                gene = gene_map[k]
                prefix[k + 1] = prefix[k] + indptr[gene + 1] - indptr[gene]
            if prefix[num_genes] > 0:
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    start, end = get_thread_offset(
                        prefix, thread_index, num_threads)
                    for k in range(start, end):
                        gene = gene_map[k]
                        for position in range(
                                <unsigned long long> indptr[gene],
                                <unsigned long long> indptr[gene + 1]):
                            mapped_group = group_map[indices[position]]
                            if mapped_group >= 0:
                                nnz[mapped_group, k] += 1
        return

    num_blocks = _num_row_blocks(num_cells, num_groups, num_genes)
    block_nnz_buffer.resize(
        <unsigned long long> num_blocks * num_groups * num_genes)
    block_nnz = <unsigned[:num_blocks, :num_groups, :num_genes]> \
        block_nnz_buffer.data()
    block_total_buffer.resize(
        <unsigned long long> num_blocks * num_groups * num_genes)
    block_total = <double[:num_blocks, :num_groups, :num_genes]> \
        block_total_buffer.data()

    with nogil:
        if is_sorted:
            num_tasks = num_genes * num_blocks
            for task in prange(num_tasks,
                               num_threads=min(num_threads, num_tasks)):
                column_index = task / num_blocks
                block = task % num_blocks
                gene = gene_map[column_index]
                column_start = <unsigned long long> indptr[gene]
                column_end = <unsigned long long> indptr[gene + 1]
                for group in range(num_groups):
                    block_nnz[block, group, column_index] = 0
                    block_total[block, group, column_index] = 0
                if column_start >= column_end:
                    continue
                block_start = \
                    <unsigned long long> block * num_cells / num_blocks
                block_end = \
                    <unsigned long long> (block + 1) * num_cells / num_blocks
                base = &indices[0]
                block_position = lower_bound(
                    base + column_start, base + column_end,
                    <int> block_start) - base
                block_position_end = lower_bound(
                    base + block_position, base + column_end,
                    <int> block_end) - base
                for position in range(block_position, block_position_end):
                    mapped_group = group_map[indices[position]]
                    if mapped_group >= 0:
                        block_nnz[block, mapped_group, column_index] += 1
                        block_total[block, mapped_group, column_index] += \
                            <double> data[position]
        else:
            for column_index in prange(
                    num_genes, num_threads=min(num_threads, num_genes)):
                gene = gene_map[column_index]
                for block in range(num_blocks):
                    for group in range(num_groups):
                        block_nnz[block, group, column_index] = 0
                        block_total[block, group, column_index] = 0
                for position in range(<unsigned long long> indptr[gene],
                                      <unsigned long long> indptr[gene + 1]):
                    mapped_group = group_map[indices[position]]
                    if mapped_group >= 0:
                        block = <unsigned long long> indices[position] * \
                            num_blocks / num_cells
                        block_nnz[block, mapped_group, column_index] += 1
                        block_total[block, mapped_group, column_index] += \
                            <double> data[position]

        for column_index in prange(num_genes,
                                   num_threads=min(num_threads, num_genes)):
            for group in range(num_groups):
                position = 0
                sum_value = 0
                for block in range(num_blocks):
                    position = position + block_nnz[block, group, column_index]
                    sum_value = \
                        sum_value + block_total[block, group, column_index]
                nnz[group, column_index] = position
                total[group, column_index] = sum_value


def groupby_gene_subset_csc(const unsigned_numeric[::1] data,
                            const indices_type[::1] indices,
                            const int[::1] indptr32,
                            const long long[::1] indptr64,
                            const int[::1] group_map,
                            const unsigned[::1] gene_map,
                            const bint is_sorted,
                            unsigned[:, ::1] nnz,
                            double[:, ::1] total,
                            unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _groupby_gene_subset_csc(data, indices, indptr64, group_map, gene_map,
                                 is_sorted, nnz, total, num_threads)
    else:
        _groupby_gene_subset_csc(data, indices, indptr32, group_map, gene_map,
                                 is_sorted, nnz, total, num_threads)


cdef void _groupby_gene_subset_csr(const unsigned_numeric[::1] data,
                                   const indices_type[::1] indices,
                                   const indptr_type[::1] indptr,
                                   const int[::1] group_map,
                                   const unsigned[::1] gene_map,
                                   const unsigned num_total_genes,
                                   const bint is_sorted,
                                   unsigned[:, ::1] nnz,
                                   double[:, ::1] total,
                                   unsigned num_threads) noexcept:
    # Aggregate detection counts and (when `total` is provided) expression sums
    # for a subset of genes in a CSR matrix. For sorted rows with many more
    # non-zeros than requested genes (`> 64 * len(gene_map)`), binary-search
    # each target gene directly; otherwise scan the row with an L1-resident
    # gene bitset.
    cdef unsigned num_blocks, active_threads, k, block, block_end, \
        thread_index, start_block, end_block, block_start, row, \
        output_column, group, num_cells = group_map.shape[0], \
        num_genes = gene_map.shape[0], \
        num_words = (num_total_genes + 63) / 64, num_groups = nnz.shape[0], \
        pair_size = num_groups * num_genes
    cdef int min_column, max_column, target
    # `column` is 64-bit because GCC adds an extra shift to `column / 64` when
    # `column` is 32-bit and `indices` is `uint16`
    cdef unsigned long long column, row_start, row_end, position, range_end, \
        j, count_sum
    cdef int mapped_group, mapped_column
    cdef double sum_value
    cdef bint clamp_range, has_total = total is not None
    cdef const indices_type* base
    cdef uninitialized_vector[index_pair] sorted_genes
    cdef uninitialized_vector[int] target_columns_buffer
    cdef uninitialized_vector[unsigned] target_positions_buffer, \
        thread_nnz_buffer
    cdef uninitialized_vector[int] column_to_position_buffer
    cdef uninitialized_vector[unsigned long long] bitset_buffer
    cdef uninitialized_vector[long long] block_prefix_buffer
    cdef uninitialized_vector[double] block_total_buffer
    cdef int[::1] target_columns
    cdef unsigned[::1] target_positions
    cdef int[::1] column_to_position
    cdef unsigned long long[::1] gene_bitset
    cdef long long[::1] block_prefix
    cdef unsigned[:, :, ::1] thread_nnz
    cdef double[:, :, ::1] block_total

    if indptr[num_cells] == 0:
        nnz[:] = 0
        if has_total:
            total[:] = 0
        return

    sorted_genes.resize(num_genes)
    target_columns_buffer.resize(num_genes)
    target_columns = <int[:num_genes]> target_columns_buffer.data()
    target_positions_buffer.resize(num_genes)
    target_positions = <unsigned[:num_genes]> target_positions_buffer.data()
    column_to_position_buffer.resize(num_total_genes)
    column_to_position = \
        <int[:num_total_genes]> column_to_position_buffer.data()
    bitset_buffer.resize(num_words)
    gene_bitset = <unsigned long long[:num_words]> bitset_buffer.data()

    if has_total:
        num_blocks = _num_row_blocks(num_cells, num_groups, num_genes)
        block_prefix_buffer.resize(num_blocks + 1)
        block_prefix = <long long[:num_blocks + 1]> block_prefix_buffer.data()
        active_threads = min(num_threads, num_blocks)
        block_total_buffer.resize(
            <unsigned long long> num_blocks * num_groups * num_genes)
        block_total = <double[:num_blocks, :num_groups, :num_genes]> \
            block_total_buffer.data()
    else:
        num_blocks = 1
        active_threads = min(num_threads, num_cells)

    thread_nnz_buffer.resize(<unsigned long long> active_threads * pair_size)
    thread_nnz = <unsigned[:active_threads, :num_groups, :num_genes]> \
        thread_nnz_buffer.data()

    with nogil:
        for k in range(num_genes):
            sorted_genes[k] = index_pair(gene_map[k], k)
        sort(sorted_genes.begin(), sorted_genes.end())
        for k in range(num_genes):
            target_columns[k] = sorted_genes[k].first
            target_positions[k] = sorted_genes[k].second
        min_column = target_columns[0]
        max_column = target_columns[num_genes - 1]
        clamp_range = \
            <unsigned long long> (max_column - min_column) * 2 < \
            num_total_genes

        for column in range(num_total_genes):
            column_to_position[column] = -1
        memset(&gene_bitset[0], 0, num_words * sizeof(unsigned long long))
        for k in range(num_genes):
            column = gene_map[k]
            column_to_position[column] = k
            gene_bitset[column / 64] |= 1ULL << (column % 64)

        if has_total:
            block_prefix[0] = 0
            for block in range(num_blocks):
                block_end = \
                    <unsigned long long> (block + 1) * num_cells / num_blocks
                block_prefix[block + 1] = indptr[block_end]

        base = &indices[0]
        with parallel(num_threads=active_threads):
            thread_index = threadid()
            memset(&thread_nnz[thread_index, 0, 0], 0,
                   pair_size * sizeof(unsigned))
            if has_total:
                start_block, end_block = get_thread_offset(
                    block_prefix, thread_index, active_threads)
            else:
                start_block = thread_index
                end_block = thread_index + 1

            for block in range(start_block, end_block):
                if has_total:
                    memset(&block_total[block, 0, 0], 0,
                           pair_size * sizeof(double))
                    block_start = \
                        <unsigned long long> block * num_cells / num_blocks
                    block_end = \
                        <unsigned long long> (block + 1) * num_cells / \
                        num_blocks
                else:
                    block_start, block_end = get_thread_offset(
                        indptr, thread_index, active_threads)

                for row in range(block_start, block_end):
                    mapped_group = group_map[row]
                    if mapped_group < 0:
                        continue
                    row_start = <unsigned long long> indptr[row]
                    row_end = <unsigned long long> indptr[row + 1]
                    if row_start >= row_end:
                        continue
                    position = row_start
                    range_end = row_end
                    if is_sorted:
                        if indices[row_end - 1] < min_column or \
                                indices[row_start] > max_column:
                            continue
                        if <unsigned long long> num_genes * 64 < \
                                row_end - row_start:
                            for k in range(num_genes):
                                target = target_columns[k]
                                if position >= row_end or \
                                        indices[row_end - 1] < target:
                                    break
                                if indices[position] < target:
                                    position = lower_bound(
                                        base + position, base + row_end,
                                        target) - base
                                if position < row_end and \
                                        indices[position] == target:
                                    output_column = target_positions[k]
                                    thread_nnz[thread_index, mapped_group,
                                               output_column] += 1
                                    if has_total:
                                        block_total[block, mapped_group,
                                                    output_column] += \
                                            <double> data[position]
                                    position += 1
                            continue
                        if clamp_range:
                            if indices[position] < min_column:
                                position = lower_bound(
                                    base + position, base + row_end,
                                    min_column) - base
                            if indices[row_end - 1] > max_column:
                                range_end = lower_bound(
                                    base + position, base + row_end,
                                    max_column + 1) - base
                    for j in range(position, range_end):
                        column = indices[j]
                        if (gene_bitset[column / 64] >> (column % 64)) & 1:
                            mapped_column = column_to_position[column]
                            thread_nnz[thread_index, mapped_group,
                                       mapped_column] += 1
                            if has_total:
                                block_total[block, mapped_group,
                                            mapped_column] += <double> data[j]

        for group in range(num_groups):
            for k in range(num_genes):
                count_sum = 0
                for thread_index in range(active_threads):
                    count_sum += thread_nnz[thread_index, group, k]
                nnz[group, k] = count_sum
                if has_total:
                    sum_value = 0
                    for block in range(num_blocks):
                        sum_value += block_total[block, group, k]
                    total[group, k] = sum_value


def groupby_gene_subset_csr(const unsigned_numeric[::1] data,
                            const indices_type[::1] indices,
                            const int[::1] indptr32,
                            const long long[::1] indptr64,
                            const int[::1] group_map,
                            const unsigned[::1] gene_map,
                            const unsigned num_total_genes,
                            const bint is_sorted,
                            unsigned[:, ::1] nnz,
                            double[:, ::1] total,
                            unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _groupby_gene_subset_csr(data, indices, indptr64, group_map, gene_map,
                                 num_total_genes, is_sorted, nnz, total,
                                 num_threads)
    else:
        _groupby_gene_subset_csr(data, indices, indptr32, group_map, gene_map,
                                 num_total_genes, is_sorted, nnz, total,
                                 num_threads)


cdef void _groupby_getnnz_csc(const indices_type[::1] indices,
                              const indptr_type[::1] indptr,
                              const int[::1] group_map,
                              unsigned[:, ::1] nnz,
                              unsigned num_threads) noexcept:
    cdef unsigned thread_index, start_column, end_column, column, \
        num_columns = nnz.shape[1]
    cdef int group
    cdef unsigned long long row

    num_threads = min(num_threads, num_columns)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_column, end_column = get_thread_offset(
            indptr, thread_index, num_threads)
        for column in range(start_column, end_column):
            for row in range(<unsigned long long> indptr[column],
                             <unsigned long long> indptr[column + 1]):
                group = group_map[indices[row]]
                if group >= 0:
                    nnz[group, column] += 1


def groupby_getnnz_csc(const indices_type[::1] indices,
                       const int[::1] indptr32,
                       const long long[::1] indptr64,
                       const int[::1] group_map,
                       unsigned[:, ::1] nnz,
                       unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _groupby_getnnz_csc(indices, indptr64, group_map, nnz, num_threads)
    else:
        _groupby_getnnz_csc(indices, indptr32, group_map, nnz, num_threads)


cdef void _groupby_getnnz_csr(const indices_type[::1] indices,
                              const indptr_type[::1] indptr,
                              const int[::1] group_map,
                              unsigned[:, ::1] nnz,
                              unsigned num_threads) except *:
    # Accumulate per-group gene detection counts (expects `nnz` to be
    # zero-initialized). When there are at most 32 groups and per-thread count
    # tables stay within 1/64 of `indices` (if they were as wide as `indptr`),
    # scan rows sequentially in memory order into private per-thread tables
    # (avoiding cell bucketing and random row jumps). Otherwise fall back to
    # the shared bucketed CSR path.
    cdef unsigned active_threads, row, thread_index, start, end, slot, \
        num_chunks, total_tasks, reduce_threads, task_start, task_end, task, \
        group, num_rows = indptr.shape[0] - 1, num_groups = nnz.shape[0], \
        num_genes = nnz.shape[1], max_direct_groups = 32, \
        scratch_budget_divisor = 64
    cdef int mapped_group
    cdef unsigned long long index, direct_scratch_bytes, indices_bytes
    cdef const unsigned short[::1] no_data = None
    cdef numa_vector[unsigned] thread_nnz_buffer
    cdef unsigned[:, ::1] thread_nnz

    if indptr[num_rows] == 0:
        return

    active_threads = min(num_threads, num_rows)
    if active_threads == 1:
        with nogil:
            for row in range(num_rows):
                mapped_group = group_map[row]
                if mapped_group < 0:
                    continue
                for index in range(<unsigned long long> indptr[row],
                                   <unsigned long long> indptr[row + 1]):
                    nnz[mapped_group, indices[index]] += 1
        return

    direct_scratch_bytes = <unsigned long long> active_threads * num_groups * \
        num_genes * sizeof(unsigned)
    indices_bytes = \
        <unsigned long long> indices.shape[0] * sizeof(indptr_type)
    if num_groups <= max_direct_groups and \
            direct_scratch_bytes <= indices_bytes / scratch_budget_divisor:
        thread_nnz_buffer = numa_vector[unsigned_](active_threads)
        thread_nnz_buffer.resize(
            <unsigned long long> active_threads * num_groups * num_genes)
        thread_nnz = <unsigned[:active_threads * num_groups, :num_genes]> \
            thread_nnz_buffer.data()
        with nogil:
            with parallel(num_threads=active_threads):
                thread_index = threadid()
                start, end = get_thread_offset(
                    indptr, thread_index, active_threads)
                for row in range(start, end):
                    mapped_group = group_map[row]
                    if mapped_group < 0:
                        continue
                    slot = thread_index * num_groups + mapped_group
                    for index in range(<unsigned long long> indptr[row],
                                       <unsigned long long> indptr[row + 1]):
                        thread_nnz[slot, indices[index]] += 1

            num_chunks = (num_genes + 63) / 64
            total_tasks = num_groups * num_chunks
            reduce_threads = min(active_threads, total_tasks)
            with parallel(num_threads=reduce_threads):
                thread_index = threadid()
                task_start = <unsigned long long> thread_index * \
                    total_tasks / reduce_threads
                task_end = <unsigned long long> (thread_index + 1) * \
                    total_tasks / reduce_threads
                for task in range(task_start, task_end):
                    group = task / num_chunks
                    start = (task % num_chunks) * 64
                    _reduce_nnz_chunk(
                        thread_nnz, nnz, active_threads, num_groups, group,
                        start, min(64, num_genes - start))
        return

    _groupby_bucketed_csr(
        no_data, indices, indptr, group_map, nnz, num_threads)


def groupby_getnnz_csr(const indices_type[::1] indices,
                       const int[::1] indptr32,
                       const long long[::1] indptr64,
                       const int[::1] group_map,
                       unsigned[:, ::1] nnz,
                       unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _groupby_getnnz_csr(indices, indptr64, group_map, nnz, num_threads)
    else:
        _groupby_getnnz_csr(indices, indptr32, group_map, nnz, num_threads)


cdef void _groupby_sum_csc(const unsigned_numeric[::1] data,
                           const indices_type[::1] indices,
                           const indptr_type[::1] indptr,
                           const int[::1] group_map,
                           unsigned long long[:, ::1] result,
                           unsigned num_threads) noexcept:
    cdef unsigned thread_index, start_column, end_column, gene, \
        num_genes = result.shape[1]
    cdef int group
    cdef unsigned long long cell, value

    num_threads = min(num_threads, num_genes)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_column, end_column = get_thread_offset(
            indptr, thread_index, num_threads)
        for gene in range(start_column, end_column):
            for cell in range(<unsigned long long> indptr[gene],
                              <unsigned long long> indptr[gene + 1]):
                group = group_map[indices[cell]]
                if group >= 0:
                    if unsigned_numeric is float or \
                            unsigned_numeric is double:
                        value = <long long> data[cell]
                    else:
                        value = data[cell]
                    result[group, gene] += value


def groupby_sum_csc(const unsigned_numeric[::1] data,
                    const indices_type[::1] indices,
                    const int[::1] indptr32,
                    const long long[::1] indptr64,
                    const int[::1] group_map,
                    unsigned long long[:, ::1] result,
                    unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _groupby_sum_csc(data, indices, indptr64, group_map, result,
                         num_threads)
    else:
        _groupby_sum_csc(data, indices, indptr32, group_map, result,
                         num_threads)


def groupby_sum_csr(const unsigned_numeric[::1] data,
                    const indices_type[::1] indices,
                    const int[::1] indptr32,
                    const long long[::1] indptr64,
                    const int[::1] group_map,
                    unsigned long long[:, ::1] result,
                    unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        _groupby_bucketed_csr(
            data, indices, indptr64, group_map, result, num_threads)
    else:
        _groupby_bucketed_csr(
            data, indices, indptr32, group_map, result, num_threads)