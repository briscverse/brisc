# Functionality for quality control

from cython.parallel cimport parallel, prange, threadid
from libcpp.vector cimport vector
from .cyutils cimport get_thread_offset, lower_bound
from .numa cimport numa_vector
from .types cimport indices_type, indptr_type, unsigned_, unsigned_gene, \
    unsigned_numeric, unsigned_short_


cdef inline void _check_order(
        const indices_type[::1] indices,
        const unsigned long long start_index,
        const unsigned long long end_index,
        bint& is_canonical,
        bint& is_sorted) noexcept nogil:

    cdef unsigned long long i
    cdef bint not_canonical = False

    if start_index + 1 >= end_index:
        is_canonical = True
        is_sorted = True
        return
    for i in range(start_index, end_index - 1):
        not_canonical |= indices[i] >= indices[i + 1]
    if not_canonical:
        is_canonical = False
        is_sorted = True
        for i in range(start_index, end_index - 1):
            if indices[i] > indices[i + 1]:
                is_sorted = False
                break
    else:
        is_canonical = True
        is_sorted = True


cdef inline unsigned _extract_mt_runs(
        const unsigned char[::1] mt_genes,
        int[::1] mt_starts,
        int[::1] mt_ends) noexcept nogil:

    cdef int gene, num_genes = mt_genes.shape[0]
    cdef unsigned num_runs = 0, max_runs = mt_starts.shape[0]
    cdef bint in_run = False

    for gene in range(num_genes):
        if mt_genes[gene]:
            if not in_run:
                if num_runs == max_runs:
                    return max_runs + 1
                mt_starts[num_runs] = gene
                in_run = True
        elif in_run:
            mt_ends[num_runs] = gene
            num_runs += 1
            in_run = False
    if in_run:
        mt_ends[num_runs] = num_genes
        num_runs += 1
    return num_runs


cdef inline bint _find_MALAT1(
        const indices_type[::1] indices,
        const unsigned long long row_start,
        const unsigned long long row_end,
        const int MALAT1_index,
        const bint row_sorted) noexcept nogil:

    cdef unsigned long long col
    cdef indices_type* start
    cdef indices_type* end
    cdef indices_type* found

    if row_start >= row_end:
        return False
    if row_sorted:
        if MALAT1_index < indices[row_start] or \
                MALAT1_index > indices[row_end - 1]:
            return False
        start = <indices_type*> &indices[row_start]
        end = start + (row_end - row_start)
        found = lower_bound(start, end, MALAT1_index)
        return found != end and found[0] == MALAT1_index
    for col in range(row_start, row_end):
        if indices[col] == MALAT1_index:
            return True
    return False


cdef inline void _sum_mt(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const unsigned char[::1] mt_genes,
        const int[::1] mt_starts,
        const int[::1] mt_ends,
        const unsigned num_mt_runs,
        const unsigned long long row_start,
        const unsigned long long row_end,
        const bint row_sorted,
        unsigned& mt_sum,
        unsigned& mt_nnz) noexcept nogil:

    cdef unsigned run, max_runs = mt_starts.shape[0]
    cdef unsigned long long col, pos, range_end
    cdef int last_gene, mt_start, mt_end, gene_index
    cdef indices_type* start
    cdef indices_type* end
    cdef indices_type* found

    mt_sum = 0
    mt_nnz = 0
    if row_start >= row_end or num_mt_runs == 0:
        return
    if row_sorted and num_mt_runs <= max_runs:
        last_gene = indices[row_end - 1]
        if last_gene < mt_starts[0] or \
                indices[row_start] >= mt_ends[num_mt_runs - 1]:
            return
        if num_mt_runs == 1:
            mt_start = mt_starts[0]
            mt_end = mt_ends[0]
            if last_gene < mt_end:
                col = row_end
                while col > row_start and indices[col - 1] >= mt_start:
                    col -= 1
                    mt_sum += <unsigned> data[col]
                    mt_nnz += 1
                return
            start = <indices_type*> &indices[row_start]
            end = start + (row_end - row_start)
            found = lower_bound(start, end, mt_start)
            col = row_start + <unsigned long long> (found - start)
            while col < row_end and indices[col] < mt_end:
                mt_sum += <unsigned> data[col]
                mt_nnz += 1
                col += 1
            return
        pos = row_start
        if indices[pos] < mt_starts[0]:
            start = <indices_type*> &indices[pos]
            end = start + (row_end - pos)
            found = lower_bound(start, end, mt_starts[0])
            pos += <unsigned long long> (found - start)
        if pos >= row_end or indices[pos] >= mt_ends[num_mt_runs - 1]:
            return
        range_end = row_end
        if last_gene >= mt_ends[num_mt_runs - 1]:
            start = <indices_type*> &indices[pos]
            end = start + (row_end - pos)
            found = lower_bound(start, end, mt_ends[num_mt_runs - 1])
            range_end = pos + <unsigned long long> (found - start)
        if range_end - pos <= 16 * num_mt_runs:
            for col in range(pos, range_end):
                if mt_genes[indices[col]]:
                    mt_sum += <unsigned> data[col]
                    mt_nnz += 1
            return
        for run in range(num_mt_runs):
            mt_start = mt_starts[run]
            if pos >= range_end:
                break
            mt_end = mt_ends[run]
            if indices[pos] < mt_start:
                start = <indices_type*> &indices[pos]
                end = start + (range_end - pos)
                found = lower_bound(start, end, mt_start)
                pos += <unsigned long long> (found - start)
            while pos < range_end and indices[pos] < mt_end:
                mt_sum += <unsigned> data[pos]
                mt_nnz += 1
                pos += 1
        return
    if num_mt_runs == 1:
        mt_start = mt_starts[0]
        mt_end = mt_ends[0]
        for col in range(row_start, row_end):
            gene_index = indices[col]
            if gene_index >= mt_start and gene_index < mt_end:
                mt_sum += <unsigned> data[col]
                mt_nnz += 1
    else:
        for col in range(row_start, row_end):
            if mt_genes[indices[col]]:
                mt_sum += <unsigned> data[col]
                mt_nnz += 1


cdef inline unsigned _sum_row_data(
        const unsigned_numeric[::1] data,
        const unsigned long long row_start,
        const unsigned long long row_end) noexcept nogil:

    cdef unsigned long long col
    cdef unsigned row_sum = 0

    for col in range(row_start, row_end):
        row_sum += <unsigned> data[col]
    return row_sum


cdef void _qc_csr_range(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const indptr_type[::1] indptr,
        const unsigned char[::1] custom_filter,
        const unsigned char[::1] mt_genes,
        const int[::1] mt_starts,
        const int[::1] mt_ends,
        const unsigned num_mt_runs,
        const float max_mito_fraction,
        const unsigned long long min_genes,
        const unsigned long long min_counts,
        const int MALAT1_index,
        const bint has_custom_filter,
        const bint do_mito,
        const bint is_sorted,
        const bint check_sorted,
        const bint exact_counts,
        const unsigned start_row,
        const unsigned end_row,
        char[::1] mask,
        unsigned[::1] thread_stats,
        const unsigned thread_index) noexcept nogil:

    cdef unsigned row, row_sum, stats_offset, mt_sum = 0, mt_nnz = 0, \
        failed_custom = 0, failed_mito = 0, failed_genes = 0, \
        failed_counts = 0, failed_MALAT1 = 0, num_passed = 0
    cdef unsigned long long row_start, row_end, row_nnz, row_sum_lb
    cdef bint row_sum_computed, row_canonical = True, row_sorted = True, \
        local_canonical = True, local_sorted = True, \
        short_circuit_MALAT1 = not exact_counts and (
            do_mito or min_counts > 0) and MALAT1_index >= 0

    for row in range(start_row, end_row):
        row_start = <unsigned long long> indptr[row]
        row_end = <unsigned long long> indptr[row + 1]
        row_nnz = row_end - row_start
        if check_sorted:
            _check_order(indices, row_start, row_end, row_canonical,
                         row_sorted)
            local_canonical &= row_canonical
            local_sorted &= row_sorted
        else:
            row_sorted = is_sorted

        if has_custom_filter and not custom_filter[row]:
            failed_custom += 1
            mask[row] = False
            continue

        if not do_mito and row_nnz < min_genes:
            failed_genes += 1
            mask[row] = False
            continue

        if not exact_counts and do_mito and row_nnz < min_genes:
            mask[row] = False
            continue

        if short_circuit_MALAT1 and not _find_MALAT1(
                indices, row_start, row_end, MALAT1_index, row_sorted):
            mask[row] = False
            continue

        row_sum = 0
        row_sum_computed = False
        if do_mito:
            if row_nnz == 0:
                failed_mito += 1
                mask[row] = False
                continue
            _sum_mt(data, indices, mt_genes, mt_starts, mt_ends, num_mt_runs,
                    row_start, row_end, row_sorted, mt_sum, mt_nnz)
            if mt_sum > 0:
                if max_mito_fraction == <float> 0:
                    failed_mito += 1
                    mask[row] = False
                    continue
                # Key optimization: assuming integer counts >= 1 with no
                # explicit zeros, every non-mitochondrial non-zero gene
                # contributes at least 1 to `row_sum`. This means that by
                # reading only the counts for mitochondrial genes, we can infer
                # a lower bound `row_sum_lb` on the cell's total counts, and
                # thus an upper bound on the fraction of counts that are
                # mitochondrial. Most cells already pass the mitochondrial
                # filter under this bound, so we can skip a full scan of their
                # counts!
                row_sum_lb = row_nnz - mt_nnz + mt_sum
                if (<float> mt_sum / row_sum_lb) > max_mito_fraction:
                    row_sum = _sum_row_data(data, row_start, row_end)
                    row_sum_computed = True
                    if not (row_sum > 0 and
                            (<float> mt_sum / row_sum) <= max_mito_fraction):
                        failed_mito += 1
                        mask[row] = False
                        continue

        if exact_counts and do_mito and row_nnz < min_genes:
            failed_genes += 1
            mask[row] = False
            continue

        if min_counts > 0 and row_nnz < min_counts:
            if not row_sum_computed:
                row_sum = _sum_row_data(data, row_start, row_end)
            if row_sum < min_counts:
                failed_counts += 1
                mask[row] = False
                continue

        if not short_circuit_MALAT1 and MALAT1_index >= 0 and \
                not _find_MALAT1(indices, row_start, row_end, MALAT1_index,
                                 row_sorted):
            failed_MALAT1 += 1
            mask[row] = False
            continue

        num_passed += 1
        mask[row] = True

    stats_offset = 8 * thread_index
    thread_stats[stats_offset] = failed_custom
    thread_stats[stats_offset + 1] = failed_mito
    thread_stats[stats_offset + 2] = failed_genes
    thread_stats[stats_offset + 3] = failed_counts
    thread_stats[stats_offset + 4] = failed_MALAT1
    thread_stats[stats_offset + 5] = num_passed
    thread_stats[stats_offset + 6] = 0 if local_canonical else 1
    thread_stats[stats_offset + 7] = 0 if local_sorted else 1


cdef tuple _qc_csr(const unsigned_numeric[::1] data,
                   const indices_type[::1] indices,
                   const indptr_type[::1] indptr,
                   const unsigned char[::1] custom_filter,
                   const unsigned char[::1] mt_genes,
                   const float max_mito_fraction,
                   const unsigned long long min_genes,
                   const unsigned long long min_counts,
                   const int MALAT1_index,
                   const bint is_sorted,
                   const bint check_sorted,
                   const bint exact_counts,
                   char[::1] mask,
                   unsigned num_threads):

    cdef unsigned thread_index, start_row, end_row, stats_offset, \
        max_mt_runs = 64, num_mt_runs = 0, failed_custom = 0, \
        failed_mito = 0, failed_genes = 0, failed_counts = 0, \
        failed_MALAT1 = 0, num_passed = 0
    cdef unsigned long long num_cells = indptr.shape[0] - 1
    cdef bint has_custom_filter = custom_filter is not None, \
        do_mito = mt_genes is not None, has_canonical_format = True, \
        has_sorted_indices = True
    cdef vector[int] mt_starts_buffer, mt_ends_buffer
    cdef numa_vector[unsigned] thread_stats_buffer
    cdef int[::1] mt_starts = None, mt_ends = None
    cdef unsigned[::1] thread_stats

    if num_cells == 0:
        return 0, 0, 0, 0, 0, 0, True, True

    if do_mito:
        mt_starts_buffer.resize(max_mt_runs)
        mt_ends_buffer.resize(max_mt_runs)
        mt_starts = <int[:max_mt_runs]> mt_starts_buffer.data()
        mt_ends = <int[:max_mt_runs]> mt_ends_buffer.data()
        num_mt_runs = _extract_mt_runs(mt_genes, mt_starts, mt_ends)

    num_threads = min(num_threads, num_cells)
    if num_threads <= 1:
        thread_stats_buffer.resize(8)
        thread_stats = <unsigned[:8]> thread_stats_buffer.data()
        with nogil:
            _qc_csr_range(
                data, indices, indptr, custom_filter, mt_genes, mt_starts,
                mt_ends, num_mt_runs, max_mito_fraction, min_genes, min_counts,
                MALAT1_index, has_custom_filter, do_mito, is_sorted,
                check_sorted, exact_counts, 0, num_cells, mask, thread_stats,
                0)
        return (thread_stats[0], thread_stats[1], thread_stats[2],
                thread_stats[3], thread_stats[4], thread_stats[5],
                thread_stats[6] == 0, thread_stats[7] == 0)

    thread_stats_buffer.resize(8 * num_threads)
    thread_stats = <unsigned[:8 * num_threads]> thread_stats_buffer.data()
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = \
            get_thread_offset(indptr, thread_index, num_threads)
        _qc_csr_range(
            data, indices, indptr, custom_filter, mt_genes, mt_starts, mt_ends,
            num_mt_runs, max_mito_fraction, min_genes, min_counts,
            MALAT1_index, has_custom_filter, do_mito, is_sorted, check_sorted,
            exact_counts, start_row, end_row, mask, thread_stats, thread_index)

    for thread_index in range(num_threads):
        stats_offset = 8 * thread_index
        failed_custom += thread_stats[stats_offset]
        failed_mito += thread_stats[stats_offset + 1]
        failed_genes += thread_stats[stats_offset + 2]
        failed_counts += thread_stats[stats_offset + 3]
        failed_MALAT1 += thread_stats[stats_offset + 4]
        num_passed += thread_stats[stats_offset + 5]
        if thread_stats[stats_offset + 6]:
            has_canonical_format = False
        if thread_stats[stats_offset + 7]:
            has_sorted_indices = False
    return (failed_custom, failed_mito, failed_genes, failed_counts,
            failed_MALAT1, num_passed, has_canonical_format,
            has_sorted_indices)


def qc_csr(const unsigned_numeric[::1] data,
           const indices_type[::1] indices,
           const int[::1] indptr32,
           const long long[::1] indptr64,
           const unsigned char[::1] custom_filter,
           const unsigned char[::1] mt_genes,
           const float max_mito_fraction,
           const unsigned long long min_genes,
           const unsigned long long min_counts,
           const int MALAT1_index,
           const bint is_sorted,
           const bint check_sorted,
           const bint exact_counts,
           char[::1] mask,
           unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        return _qc_csr(data, indices, indptr64, custom_filter, mt_genes,
                       max_mito_fraction, min_genes, min_counts, MALAT1_index,
                       is_sorted, check_sorted, exact_counts, mask,
                       num_threads)
    else:
        return _qc_csr(data, indices, indptr32, custom_filter, mt_genes,
                       max_mito_fraction, min_genes, min_counts, MALAT1_index,
                       is_sorted, check_sorted, exact_counts, mask,
                       num_threads)


cdef void _qc_metrics_csr_range(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const indptr_type[::1] indptr,
        const unsigned char[::1] mt_genes,
        const int[::1] mt_starts,
        const int[::1] mt_ends,
        const unsigned num_mt_runs,
        const bint is_sorted,
        const bint check_sorted,
        const unsigned start_row,
        const unsigned end_row,
        unsigned[::1] num_counts,
        unsigned[::1] num_genes_per_cell,
        float[::1] mito_fraction,
        unsigned[::1] thread_flags,
        const unsigned thread_index) noexcept nogil:

    cdef unsigned row, row_sum, mt_sum = 0, mt_nnz = 0
    cdef unsigned long long row_start, row_end
    cdef bint row_canonical = True, row_sorted = True, \
        local_canonical = True, local_sorted = True

    for row in range(start_row, end_row):
        row_start = <unsigned long long> indptr[row]
        row_end = <unsigned long long> indptr[row + 1]
        if check_sorted:
            _check_order(indices, row_start, row_end, row_canonical,
                         row_sorted)
            local_canonical &= row_canonical
            local_sorted &= row_sorted
        else:
            row_sorted = is_sorted
        _sum_mt(data, indices, mt_genes, mt_starts, mt_ends, num_mt_runs,
                row_start, row_end, row_sorted, mt_sum, mt_nnz)
        row_sum = _sum_row_data(data, row_start, row_end)
        num_counts[row] = row_sum
        num_genes_per_cell[row] = row_end - row_start
        mito_fraction[row] = <float> mt_sum / row_sum

    thread_flags[2 * thread_index] = 0 if local_canonical else 1
    thread_flags[2 * thread_index + 1] = 0 if local_sorted else 1


cdef tuple _qc_metrics_csr(const unsigned_numeric[::1] data,
                           const indices_type[::1] indices,
                           const indptr_type[::1] indptr,
                           const unsigned char[::1] mt_genes,
                           const bint is_sorted,
                           const bint check_sorted,
                           unsigned[::1] num_counts,
                           unsigned[::1] num_genes_per_cell,
                           float[::1] mito_fraction,
                           unsigned num_threads):

    cdef unsigned thread_index, start_row, end_row, num_mt_runs, \
        max_mt_runs = 64
    cdef unsigned long long num_cells = indptr.shape[0] - 1
    cdef bint has_canonical_format = True, has_sorted_indices = True
    cdef vector[int] mt_starts_buffer, mt_ends_buffer
    cdef numa_vector[unsigned] thread_flags_buffer
    cdef int[::1] mt_starts, mt_ends
    cdef unsigned[::1] thread_flags

    if num_cells == 0:
        return True, True

    mt_starts_buffer.resize(max_mt_runs)
    mt_ends_buffer.resize(max_mt_runs)
    mt_starts = <int[:max_mt_runs]> mt_starts_buffer.data()
    mt_ends = <int[:max_mt_runs]> mt_ends_buffer.data()
    num_mt_runs = _extract_mt_runs(mt_genes, mt_starts, mt_ends)

    num_threads = min(num_threads, num_cells)
    if num_threads <= 1:
        thread_flags_buffer.resize(2)
        thread_flags = <unsigned[:2]> thread_flags_buffer.data()
        with nogil:
            _qc_metrics_csr_range(
                data, indices, indptr, mt_genes, mt_starts, mt_ends,
                num_mt_runs, is_sorted, check_sorted, 0, num_cells, num_counts,
                num_genes_per_cell, mito_fraction, thread_flags, 0)
        return thread_flags[0] == 0, thread_flags[1] == 0

    thread_flags_buffer.resize(2 * num_threads)
    thread_flags = <unsigned[:2 * num_threads]> thread_flags_buffer.data()
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = \
            get_thread_offset(indptr, thread_index, num_threads)
        _qc_metrics_csr_range(
            data, indices, indptr, mt_genes, mt_starts, mt_ends, num_mt_runs,
            is_sorted, check_sorted, start_row, end_row, num_counts,
            num_genes_per_cell, mito_fraction, thread_flags, thread_index)

    for thread_index in range(num_threads):
        if thread_flags[2 * thread_index]:
            has_canonical_format = False
        if thread_flags[2 * thread_index + 1]:
            has_sorted_indices = False
    return has_canonical_format, has_sorted_indices


def qc_metrics_csr(const unsigned_numeric[::1] data,
                   const indices_type[::1] indices,
                   const int[::1] indptr32,
                   const long long[::1] indptr64,
                   const unsigned char[::1] mt_genes,
                   const bint is_sorted,
                   const bint check_sorted,
                   unsigned[::1] num_counts,
                   unsigned[::1] num_genes_per_cell,
                   float[::1] mito_fraction,
                   unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        return _qc_metrics_csr(data, indices, indptr64, mt_genes, is_sorted,
                               check_sorted, num_counts, num_genes_per_cell,
                               mito_fraction, num_threads)
    else:
        return _qc_metrics_csr(data, indices, indptr32, mt_genes, is_sorted,
                               check_sorted, num_counts, num_genes_per_cell,
                               mito_fraction, num_threads)


cdef void _qc_csc_accumulate(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const indptr_type[::1] indptr,
        const unsigned char[::1] mt_genes,
        const unsigned MALAT1_index,
        const bint do_MALAT1,
        const bint need_row_sums,
        const bint do_mito,
        const bint do_genes,
        const bint check_sorted,
        const unsigned start_col,
        const unsigned end_col,
        const unsigned long long cell_offset,
        const unsigned long long mt_offset,
        unsigned[::1] thread_row_sums,
        unsigned[::1] thread_mt_sums,
        unsigned_gene[::1] thread_num_genes,
        char[::1] mask,
        unsigned[::1] thread_stats,
        const unsigned thread_index) noexcept nogil:

    cdef unsigned gene, value, stats_offset, tile_size = 4096
    cdef unsigned long long col_start, col_end, tile_start, tile_end, cell
    cdef indices_type cell_index
    cdef bint is_mt, tile_canonical = True, tile_sorted = True, \
        local_canonical = True, local_sorted = True

    for gene in range(start_col, end_col):
        col_start = <unsigned long long> indptr[gene]
        col_end = <unsigned long long> indptr[gene + 1]
        if do_MALAT1 and gene == MALAT1_index:
            for cell in range(col_start, col_end):
                mask[indices[cell]] = 1
        is_mt = do_mito and mt_genes[gene]
        tile_start = col_start
        while tile_start < col_end:
            tile_end = min(tile_start + tile_size, col_end)
            if check_sorted:
                if tile_start > col_start and \
                        indices[tile_start - 1] >= indices[tile_start]:
                    local_canonical = False
                    if indices[tile_start - 1] > indices[tile_start]:
                        local_sorted = False
                _check_order(indices, tile_start, tile_end, tile_canonical,
                             tile_sorted)
                local_canonical &= tile_canonical
                local_sorted &= tile_sorted
            if need_row_sums:
                if do_genes:
                    if is_mt:
                        for cell in range(tile_start, tile_end):
                            cell_index = indices[cell]
                            value = <unsigned> data[cell]
                            thread_row_sums[cell_offset + cell_index] += value
                            thread_mt_sums[mt_offset + cell_index] += value
                            thread_num_genes[cell_offset + cell_index] += 1
                    else:
                        for cell in range(tile_start, tile_end):
                            cell_index = indices[cell]
                            thread_row_sums[cell_offset + cell_index] += \
                                <unsigned> data[cell]
                            thread_num_genes[cell_offset + cell_index] += 1
                elif is_mt:
                    for cell in range(tile_start, tile_end):
                        cell_index = indices[cell]
                        value = <unsigned> data[cell]
                        thread_row_sums[cell_offset + cell_index] += value
                        thread_mt_sums[mt_offset + cell_index] += value
                else:
                    for cell in range(tile_start, tile_end):
                        thread_row_sums[cell_offset + indices[cell]] += \
                            <unsigned> data[cell]
            elif do_genes:
                for cell in range(tile_start, tile_end):
                    thread_num_genes[cell_offset + indices[cell]] += 1
            tile_start = tile_end

    stats_offset = 8 * thread_index
    thread_stats[stats_offset + 6] = 0 if local_canonical else 1
    thread_stats[stats_offset + 7] = 0 if local_sorted else 1


cdef void _qc_csc_reduce_range(
        const unsigned char[::1] custom_filter,
        const float max_mito_fraction,
        const unsigned long long min_genes,
        const unsigned long long min_counts,
        const bint has_custom_filter,
        const bint is_metrics,
        const bint need_row_sums,
        const bint do_mito,
        const bint do_genes,
        const bint do_counts,
        const bint do_MALAT1,
        const unsigned num_threads,
        const unsigned num_mt_threads,
        const unsigned long long num_cells,
        const unsigned long long cell_start,
        const unsigned long long cell_end,
        unsigned[::1] thread_row_sums,
        unsigned[::1] thread_mt_sums,
        unsigned_gene[::1] thread_num_genes,
        char[::1] mask,
        unsigned[::1] num_counts,
        unsigned[::1] num_genes_per_cell,
        float[::1] mito_fraction,
        unsigned[::1] thread_stats,
        const unsigned thread_index) noexcept nogil:

    # Separate helper so fixed-size tile buffers live on each thread's stack
    cdef unsigned tile_length, i, source_thread, row_sum, mt_sum, \
        stats_offset, tile_size = 1024, failed_custom = 0, failed_mito = 0, \
        failed_genes = 0, failed_counts = 0, failed_MALAT1 = 0, num_passed = 0
    cdef unsigned long long base_offset, cell, tile_start = cell_start
    cdef unsigned tile_row_sums[1024]
    cdef unsigned tile_mt_sums[1024]
    cdef unsigned tile_num_genes[1024]
    cdef volatile float mt_sum_volatile

    while tile_start < cell_end:
        tile_length = min(tile_size, cell_end - tile_start)
        if need_row_sums:
            for i in range(tile_length):
                tile_row_sums[i] = thread_row_sums[tile_start + i]
            for source_thread in range(1, num_threads):
                base_offset = source_thread * num_cells + tile_start
                for i in range(tile_length):
                    tile_row_sums[i] += thread_row_sums[base_offset + i]
        if do_mito:
            for i in range(tile_length):
                tile_mt_sums[i] = thread_mt_sums[tile_start + i]
            for source_thread in range(1, num_mt_threads):
                base_offset = source_thread * num_cells + tile_start
                for i in range(tile_length):
                    tile_mt_sums[i] += thread_mt_sums[base_offset + i]
        if do_genes:
            for i in range(tile_length):
                tile_num_genes[i] = thread_num_genes[tile_start + i]
            for source_thread in range(1, num_threads):
                base_offset = source_thread * num_cells + tile_start
                for i in range(tile_length):
                    tile_num_genes[i] += thread_num_genes[base_offset + i]
        if is_metrics:
            for i in range(tile_length):
                cell = tile_start + i
                row_sum = tile_row_sums[i]
                # Forcing the numerator to be volatile ensures the exact same
                # scalar floating-point division as `qc_metrics_csr()` under
                # `-ffast-math`
                mt_sum_volatile = tile_mt_sums[i] if do_mito else 0
                num_counts[cell] = row_sum
                num_genes_per_cell[cell] = tile_num_genes[i]
                mito_fraction[cell] = mt_sum_volatile / row_sum
        else:
            for i in range(tile_length):
                cell = tile_start + i
                if has_custom_filter and not custom_filter[cell]:
                    failed_custom += 1
                    mask[cell] = False
                    continue
                if do_mito:
                    row_sum = tile_row_sums[i]
                    mt_sum = tile_mt_sums[i]
                    if not (row_sum > 0 and
                            (<float> mt_sum / row_sum) <= max_mito_fraction):
                        failed_mito += 1
                        mask[cell] = False
                        continue
                if do_genes and tile_num_genes[i] < min_genes:
                    failed_genes += 1
                    mask[cell] = False
                    continue
                if do_counts and tile_row_sums[i] < min_counts:
                    failed_counts += 1
                    mask[cell] = False
                    continue
                if do_MALAT1 and not mask[cell]:
                    failed_MALAT1 += 1
                    continue
                num_passed += 1
                mask[cell] = True
        tile_start += tile_length

    if not is_metrics:
        stats_offset = 8 * thread_index
        thread_stats[stats_offset] = failed_custom
        thread_stats[stats_offset + 1] = failed_mito
        thread_stats[stats_offset + 2] = failed_genes
        thread_stats[stats_offset + 3] = failed_counts
        thread_stats[stats_offset + 4] = failed_MALAT1
        thread_stats[stats_offset + 5] = num_passed


cdef void _qc_csc_parallel(
        const unsigned_numeric[::1] data,
        const indices_type[::1] indices,
        const indptr_type[::1] indptr,
        const unsigned char[::1] custom_filter,
        const unsigned char[::1] mt_genes,
        const float max_mito_fraction,
        const unsigned long long min_genes,
        const unsigned long long min_counts,
        const unsigned MALAT1_index,
        const bint has_custom_filter,
        const bint is_metrics,
        const bint need_row_sums,
        const bint do_mito,
        const bint do_genes,
        const bint do_counts,
        const bint do_MALAT1,
        const bint check_sorted,
        const unsigned num_threads,
        const unsigned num_mt_threads,
        const unsigned long long num_cells,
        unsigned[::1] mt_thread_slots,
        unsigned[::1] thread_row_sums,
        unsigned[::1] thread_mt_sums,
        unsigned_gene[::1] thread_num_genes,
        char[::1] mask,
        unsigned[::1] num_counts,
        unsigned[::1] num_genes_per_cell,
        float[::1] mito_fraction,
        unsigned[::1] thread_stats) noexcept nogil:

    cdef unsigned thread_index, start_col, end_col
    cdef unsigned long long cell, cell_offset, mt_offset, cell_start, cell_end

    if do_MALAT1:
        for cell in prange(num_cells, num_threads=num_threads):
            mask[cell] = 0

    with parallel(num_threads=num_threads):
        thread_index = threadid()
        start_col, end_col = \
            get_thread_offset(indptr, thread_index, num_threads)
        cell_offset = thread_index * num_cells
        mt_offset = (mt_thread_slots[thread_index] - 1) * num_cells \
            if do_mito and mt_thread_slots[thread_index] > 0 else 0
        _qc_csc_accumulate(
            data, indices, indptr, mt_genes, MALAT1_index, do_MALAT1,
            need_row_sums, do_mito, do_genes, check_sorted, start_col, end_col,
            cell_offset, mt_offset, thread_row_sums, thread_mt_sums,
            thread_num_genes, mask, thread_stats, thread_index)

    with parallel(num_threads=num_threads):
        thread_index = threadid()
        cell_start = (num_cells * thread_index) // num_threads
        cell_end = (num_cells * (thread_index + 1)) // num_threads
        _qc_csc_reduce_range(
            custom_filter, max_mito_fraction, min_genes, min_counts,
            has_custom_filter, is_metrics, need_row_sums, do_mito, do_genes,
            do_counts, do_MALAT1, num_threads, num_mt_threads, num_cells,
            cell_start, cell_end, thread_row_sums, thread_mt_sums,
            thread_num_genes, mask, num_counts, num_genes_per_cell,
            mito_fraction, thread_stats, thread_index)


cdef tuple _qc_csc(const unsigned_numeric[::1] data,
                   const indices_type[::1] indices,
                   const indptr_type[::1] indptr,
                   const unsigned char[::1] custom_filter,
                   const unsigned char[::1] mt_genes,
                   const float max_mito_fraction,
                   const unsigned long long min_genes,
                   const unsigned long long min_counts,
                   const unsigned MALAT1_index,
                   const bint do_MALAT1,
                   const bint check_sorted,
                   char[::1] mask,
                   unsigned[::1] num_counts,
                   unsigned[::1] num_genes_per_cell,
                   float[::1] mito_fraction,
                   unsigned num_threads):

    cdef unsigned thread_index, local_failed_custom, local_failed_MALAT1, \
        local_num_passed, stats_offset, start_col, end_col, gene, \
        num_genes = indptr.shape[0] - 1, num_passed = 0, failed_custom = 0, \
        failed_MALAT1 = 0, max_short = 65535, failed_mito = 0, \
        failed_genes = 0, failed_counts = 0, max_thread_genes = 0, \
        num_mt_threads = 0
    cdef unsigned long long cell, cell_start, cell_end, col_start, col_end, \
        num_cells = num_counts.shape[0] if num_counts is not None \
        else mask.shape[0]
    cdef bint use_short_genes, is_metrics = num_counts is not None, \
        has_custom_filter = custom_filter is not None, \
        do_mito = mt_genes is not None, \
        do_genes = is_metrics or min_genes > 0, \
        do_counts = not is_metrics and min_counts > 0, \
        need_row_sums = is_metrics or do_mito or do_counts, \
        need_full_scan = is_metrics or do_mito or do_genes or do_counts or \
        check_sorted, has_canonical_format = True, has_sorted_indices = True
    cdef numa_vector[unsigned] thread_stats_buffer, thread_row_sums_buffer, \
        thread_mt_sums_buffer, mt_thread_slots_buffer, \
        thread_num_genes_int_buffer
    cdef numa_vector[unsigned_short_] thread_num_genes_short_buffer
    cdef unsigned[::1] thread_stats, thread_row_sums = None, \
        thread_mt_sums = None, mt_thread_slots = None, \
        thread_num_genes_int = None
    cdef unsigned short[::1] thread_num_genes_short = None

    if num_cells == 0:
        return 0, 0, 0, 0, 0, 0, True, True

    # Fast path when no full-matrix scan is needed (at most MALAT1 column)
    if not need_full_scan:
        num_threads = min(num_threads, num_cells)
        if not do_MALAT1 and not has_custom_filter:
            for cell in prange(num_cells, nogil=True, num_threads=num_threads):
                mask[cell] = True
            return 0, 0, 0, 0, 0, num_cells, True, True
        col_start = <unsigned long long> indptr[MALAT1_index] \
            if do_MALAT1 else 0
        col_end = <unsigned long long> indptr[MALAT1_index + 1] \
            if do_MALAT1 else 0
        if num_threads <= 1:
            with nogil:
                if do_MALAT1:
                    for cell in range(num_cells):
                        mask[cell] = False
                    for cell in range(col_start, col_end):
                        mask[indices[cell]] = True
                for cell in range(num_cells):
                    if has_custom_filter and not custom_filter[cell]:
                        failed_custom += 1
                        mask[cell] = False
                    elif do_MALAT1 and not mask[cell]:
                        failed_MALAT1 += 1
                    else:
                        num_passed += 1
                        mask[cell] = True
            return \
                failed_custom, 0, 0, 0, failed_MALAT1, num_passed, True, True

        thread_stats_buffer.resize(3 * num_threads)
        thread_stats = <unsigned[:3 * num_threads]> thread_stats_buffer.data()
        with nogil:
            if do_MALAT1:
                for cell in prange(num_cells, num_threads=num_threads):
                    mask[cell] = False
                for cell in prange(col_start, col_end,
                                   num_threads=num_threads):
                    mask[indices[cell]] = True
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                cell_start = (num_cells * thread_index) // num_threads
                cell_end = (num_cells * (thread_index + 1)) // num_threads
                local_failed_custom = 0
                local_failed_MALAT1 = 0
                local_num_passed = 0
                for cell in range(cell_start, cell_end):
                    if has_custom_filter and not custom_filter[cell]:
                        local_failed_custom = local_failed_custom + 1
                        mask[cell] = False
                    elif do_MALAT1 and not mask[cell]:
                        local_failed_MALAT1 = local_failed_MALAT1 + 1
                    else:
                        local_num_passed = local_num_passed + 1
                        mask[cell] = True
                stats_offset = 3 * thread_index
                thread_stats[stats_offset] = local_failed_custom
                thread_stats[stats_offset + 1] = local_failed_MALAT1
                thread_stats[stats_offset + 2] = local_num_passed
        for thread_index in range(num_threads):
            stats_offset = 3 * thread_index
            failed_custom += thread_stats[stats_offset]
            failed_MALAT1 += thread_stats[stats_offset + 1]
            num_passed += thread_stats[stats_offset + 2]
        return failed_custom, 0, 0, 0, failed_MALAT1, num_passed, True, True

    num_threads = min(num_threads, num_genes)
    if num_threads <= 1:
        use_short_genes = not do_genes or num_genes <= max_short
        if do_mito:
            for gene in range(num_genes):
                if mt_genes[gene]:
                    num_mt_threads = 1
                    break
            if num_mt_threads == 0:
                do_mito = False
        thread_stats_buffer.resize(8)
        thread_stats = <unsigned[:8]> thread_stats_buffer.data()
        if need_row_sums:
            thread_row_sums_buffer.resize(num_cells)
            thread_row_sums = \
                <unsigned[:num_cells]> thread_row_sums_buffer.data()
        if do_mito:
            thread_mt_sums_buffer.resize(num_cells)
            thread_mt_sums = \
                <unsigned[:num_cells]> thread_mt_sums_buffer.data()
        if do_genes:
            if use_short_genes:
                thread_num_genes_short_buffer.resize(num_cells)
                thread_num_genes_short = <unsigned short[:num_cells]> \
                    thread_num_genes_short_buffer.data()
            else:
                thread_num_genes_int_buffer.resize(num_cells)
                thread_num_genes_int = \
                    <unsigned[:num_cells]> thread_num_genes_int_buffer.data()
        with nogil:
            if do_MALAT1:
                for cell in range(num_cells):
                    mask[cell] = 0
            if use_short_genes:
                _qc_csc_accumulate(
                    data, indices, indptr, mt_genes, MALAT1_index, do_MALAT1,
                    need_row_sums, do_mito, do_genes, check_sorted, 0,
                    num_genes, 0, 0, thread_row_sums, thread_mt_sums,
                    thread_num_genes_short, mask, thread_stats, 0)
                _qc_csc_reduce_range(
                    custom_filter, max_mito_fraction, min_genes, min_counts,
                    has_custom_filter, is_metrics, need_row_sums, do_mito,
                    do_genes, do_counts, do_MALAT1, 1, num_mt_threads,
                    num_cells, 0, num_cells, thread_row_sums, thread_mt_sums,
                    thread_num_genes_short, mask, num_counts,
                    num_genes_per_cell, mito_fraction, thread_stats, 0)
            else:
                _qc_csc_accumulate(
                    data, indices, indptr, mt_genes, MALAT1_index, do_MALAT1,
                    need_row_sums, do_mito, do_genes, check_sorted, 0,
                    num_genes, 0, 0, thread_row_sums, thread_mt_sums,
                    thread_num_genes_int, mask, thread_stats, 0)
                _qc_csc_reduce_range(
                    custom_filter, max_mito_fraction, min_genes, min_counts,
                    has_custom_filter, is_metrics, need_row_sums, do_mito,
                    do_genes, do_counts, do_MALAT1, 1, num_mt_threads,
                    num_cells, 0, num_cells, thread_row_sums, thread_mt_sums,
                    thread_num_genes_int, mask, num_counts, num_genes_per_cell,
                    mito_fraction, thread_stats, 0)
        return (thread_stats[0], thread_stats[1], thread_stats[2],
                thread_stats[3], thread_stats[4], thread_stats[5],
                thread_stats[6] == 0, thread_stats[7] == 0)

    # Allocate only the needed per-thread buffers outside the parallel region
    thread_stats_buffer.resize(8 * num_threads)
    thread_stats = <unsigned[:8 * num_threads]> thread_stats_buffer.data()
    if need_row_sums:
        thread_row_sums_buffer = numa_vector[unsigned_](num_threads)
        thread_row_sums_buffer.resize(num_threads * num_cells)
        thread_row_sums = \
            <unsigned[:num_threads * num_cells]> thread_row_sums_buffer.data()
    if do_mito or (do_genes and num_genes > max_short):
        if do_mito:
            mt_thread_slots_buffer.resize(num_threads)
            mt_thread_slots = \
                <unsigned[:num_threads]> mt_thread_slots_buffer.data()
        for thread_index in range(num_threads):
            start_col, end_col = \
                get_thread_offset(indptr, thread_index, num_threads)
            if end_col - start_col > max_thread_genes:
                max_thread_genes = end_col - start_col
            if do_mito:
                for gene in range(start_col, end_col):
                    if mt_genes[gene]:
                        num_mt_threads += 1
                        mt_thread_slots[thread_index] = num_mt_threads
                        break
    if do_mito:
        if num_mt_threads == 0:
            do_mito = False
        else:
            thread_mt_sums_buffer = numa_vector[unsigned_](num_mt_threads)
            thread_mt_sums_buffer.resize(num_mt_threads * num_cells)
            thread_mt_sums = <unsigned[:num_mt_threads * num_cells]> \
                thread_mt_sums_buffer.data()
    use_short_genes = not do_genes or num_genes <= max_short or \
        max_thread_genes <= max_short
    if do_genes:
        if use_short_genes:
            thread_num_genes_short_buffer = \
                numa_vector[unsigned_short_](num_threads)
            thread_num_genes_short_buffer.resize(num_threads * num_cells)
            thread_num_genes_short = \
                <unsigned short[:num_threads * num_cells]> \
                thread_num_genes_short_buffer.data()
        else:
            thread_num_genes_int_buffer = numa_vector[unsigned_](num_threads)
            thread_num_genes_int_buffer.resize(num_threads * num_cells)
            thread_num_genes_int = <unsigned[:num_threads * num_cells]> \
                thread_num_genes_int_buffer.data()

    with nogil:
        if use_short_genes:
            _qc_csc_parallel(
                data, indices, indptr, custom_filter, mt_genes,
                max_mito_fraction, min_genes, min_counts, MALAT1_index,
                has_custom_filter, is_metrics, need_row_sums, do_mito,
                do_genes, do_counts, do_MALAT1, check_sorted, num_threads,
                num_mt_threads, num_cells, mt_thread_slots, thread_row_sums,
                thread_mt_sums, thread_num_genes_short, mask, num_counts,
                num_genes_per_cell, mito_fraction, thread_stats)
        else:
            _qc_csc_parallel(
                data, indices, indptr, custom_filter, mt_genes,
                max_mito_fraction, min_genes, min_counts, MALAT1_index,
                has_custom_filter, is_metrics, need_row_sums, do_mito,
                do_genes, do_counts, do_MALAT1, check_sorted, num_threads,
                num_mt_threads, num_cells, mt_thread_slots, thread_row_sums,
                thread_mt_sums, thread_num_genes_int, mask, num_counts,
                num_genes_per_cell, mito_fraction, thread_stats)

    for thread_index in range(num_threads):
        stats_offset = 8 * thread_index
        failed_custom += thread_stats[stats_offset]
        failed_mito += thread_stats[stats_offset + 1]
        failed_genes += thread_stats[stats_offset + 2]
        failed_counts += thread_stats[stats_offset + 3]
        failed_MALAT1 += thread_stats[stats_offset + 4]
        num_passed += thread_stats[stats_offset + 5]
        if thread_stats[stats_offset + 6]:
            has_canonical_format = False
        if thread_stats[stats_offset + 7]:
            has_sorted_indices = False
    return failed_custom, failed_mito, failed_genes, failed_counts, \
        failed_MALAT1, num_passed, has_canonical_format, has_sorted_indices



def qc_csc(const unsigned_numeric[::1] data,
           const indices_type[::1] indices,
           const int[::1] indptr32,
           const long long[::1] indptr64,
           const unsigned char[::1] custom_filter,
           const unsigned char[::1] mt_genes,
           const float max_mito_fraction,
           const unsigned long long min_genes,
           const unsigned long long min_counts,
           const unsigned MALAT1_index,
           const bint do_MALAT1,
           const bint check_sorted,
           char[::1] mask,
           unsigned[::1] num_counts,
           unsigned[::1] num_genes_per_cell,
           float[::1] mito_fraction,
           unsigned num_threads):
    if sizeof(indices_type) == 8 or indptr32 is None:
        return _qc_csc(data, indices, indptr64, custom_filter, mt_genes,
                       max_mito_fraction, min_genes, min_counts, MALAT1_index,
                       do_MALAT1, check_sorted, mask, num_counts,
                       num_genes_per_cell, mito_fraction, num_threads)
    else:
        return _qc_csc(data, indices, indptr32, custom_filter, mt_genes,
                       max_mito_fraction, min_genes, min_counts, MALAT1_index,
                       do_MALAT1, check_sorted, mask, num_counts,
                       num_genes_per_cell, mito_fraction, num_threads)