# Functionality for principal component analysis

from cython.parallel cimport parallel, prange, threadid
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport THREAD_STRIDE, SigintChecker, align, barrier, dsyevd, \
    get_thread_offset, get_thread_offsets, lower_bound, noinline_void, \
    random_normal, sqrt, srand
from .cyutils import parallel_cumsum
from .numa cimport numa_vector, uninitialized_vector
from .types cimport indices_type, indptr_type, long_long_, unsigned_, \
    unsigned_gene, unsigned_long_long_, unsigned_short_

from brisc.utils import split_by_width


cdef struct Status:
    # Values thread 0 computes for the other threads during `run_pca()`:
    # LAPACK's error code, the number of vectors `orthonormalize()` kept,
    # whether `orthonormalize()` needs another attempt, whether the PCs
    # converged, and whether there was a KeyboardInterrupt
    int lapack_info
    unsigned num_kept
    bint retry
    bint converged
    bint interrupted


cdef struct Bounds:
    # Per-gene clipping bounds (`mean ± max_value * stddev`) and the value 0
    # clips to (`max(0, lower)`), padded to 16 bytes for power-of-2 indexing
    # and to avoid cache-line splits during clip
    float lower
    float upper
    float zero_shift
    float padding


cdef inline void sum_blocks(double[:, ::1] block_sums,
                            const unsigned long long start,
                            const unsigned long long end) noexcept nogil:
    # Sum `block_sums[:, start:end]` across blocks (rows) into
    # `block_sums[0, start:end]`, always adding the blocks in the same order so
    # that the result doesn't depend on the number of threads. Tile across
    # columns in 16 KB chunks so `block_sums[0]` stays in L1 cache.

    cdef unsigned block, num_blocks = block_sums.shape[0]
    cdef unsigned long long chunk_start, chunk_end, i

    for chunk_start in range(start, end, 2048):
        chunk_end = min(chunk_start + 2048, end)
        for block in range(1, num_blocks):
            for i in range(chunk_start, chunk_end):
                block_sums[0, i] = block_sums[0, i] + block_sums[block, i]


cdef noinline_void multiply_block(const float[::1] data,
                                  const unsigned_gene[::1] indices,
                                  const long long[::1] indptr,
                                  const unsigned start_row,
                                  const unsigned end_row,
                                  const double[::1] scaled_vectors,
                                  const double[::1] offsets,
                                  double[:, ::1] block_products,
                                  double[:, ::1] block_y_sums,
                                  const unsigned block) noexcept nogil:
    # For the cells (rows of `X`) in `start_row:end_row`, compute
    # `Y = X @ Q + offsets`, where `Q` is `scaled_vectors` viewed as a
    # `(num_genes, 16)` array, then store `X.T @ Y` (flattened) in
    # `block_products[block]` and `Y.sum(axis=0)` in `block_y_sums[block]`.
    # Each row of `Y` is only needed while processing that cell, so it stays
    # in registers. Accumulate each row of `Y` in two halves, from alternating
    # non-zero elements, so that each fused multiply-add doesn't have to wait
    # for the previous one. Update both halves in the same loop, since with a
    # loop for each, GCC uses slow gather instructions on ARM CPUs with SVE.

    cdef unsigned row, col
    cdef unsigned long long i, start, end, offset, offset_2, \
        num_elements = block_products.shape[1]
    cdef double value, value_2
    cdef double y[16]
    cdef double y_2[16]
    cdef double y_sum[16]

    for i in range(num_elements):
        block_products[block, i] = 0
    for col in range(16):
        y_sum[col] = 0
    for row in range(start_row, end_row):
        start = <unsigned long long> indptr[row]
        end = <unsigned long long> indptr[row + 1]
        for col in range(16):
            y[col] = offsets[col]
            y_2[col] = 0
        i = start
        while i + 1 < end:
            value = <double> data[i]
            value_2 = <double> data[i + 1]
            offset = <unsigned long long> indices[i] * 16
            offset_2 = <unsigned long long> indices[i + 1] * 16
            for col in range(16):
                y[col] = y[col] + value * scaled_vectors[offset + col]
                y_2[col] = y_2[col] + value_2 * scaled_vectors[offset_2 + col]
            i = i + 2
        if i < end:
            value = <double> data[i]
            offset = <unsigned long long> indices[i] * 16
            for col in range(16):
                y[col] = y[col] + value * scaled_vectors[offset + col]
        for col in range(16):
            y[col] = y[col] + y_2[col]
            y_sum[col] = y_sum[col] + y[col]
        for i in range(start, end):
            value = <double> data[i]
            offset = <unsigned long long> indices[i] * 16
            for col in range(16):
                block_products[block, offset + col] = \
                    block_products[block, offset + col] + value * y[col]
    for col in range(16):
        block_y_sums[block, col] = y_sum[col]


cdef void multiply_by_covariance(
        const float[::1] data,
        const unsigned_gene[::1] indices,
        const long long[::1] indptr,
        const unsigned[::1] block_offsets,
        const double[::1] inv_stddev,
        const double[::1] means,
        const double[::1, :] vectors,
        const unsigned num_vectors,
        double[::1] scaled_vectors,
        double[::1] offsets,
        double[:, ::1] block_products,
        double[:, ::1] block_y_sums,
        double[::1, :] images,
        const unsigned start,
        vector[unsigned_long_long_]& barrier_flags,
        unsigned long long& epoch,
        const unsigned thread_index,
        const unsigned num_threads) noexcept nogil:
    # Compute `images[:, start:start + num_vectors] =
    # scale(X).T @ scale(X) @ vectors[:, :num_vectors]`, for up to 16 vectors,
    # in a single pass over `X`. As in `pca()`, `scale(X) = C @ X @ W`, so
    # this is `W @ X.T @ C @ X @ W @ vectors`. Let `Q = W @ vectors`; then
    # `C @ X @ Q = X @ Q - means @ Q` is just `X @ Q` with an offset added to
    # each column, so we can compute it one cell at a time while streaming
    # through the CSR matrix, then multiply by `X.T` right away. Applying `C`
    # again (to remove the rounding error in the offsets) gives
    # `X.T @ C @ Y = X.T @ Y - outer(means, Y.sum(axis=0))`. Each block of
    # cells has its own partial product, so the order in which they're summed
    # doesn't depend on the number of threads. Called by every thread, each of
    # which handles a contiguous range of blocks, then of genes. This is a
    # separate function, rather than part of `run_pca()`, so that `y_sum` is
    # private to each thread.

    cdef unsigned gene, col, block, num_genes = vectors.shape[0], \
        num_blocks = block_offsets.shape[0] - 1, \
        first_gene = <unsigned long long> thread_index * num_genes / \
            num_threads, \
        last_gene = <unsigned long long> (thread_index + 1) * num_genes / \
            num_threads
    cdef unsigned long long offset
    cdef double y_sum[16]

    if thread_index == 0:
        for col in range(16):
            offsets[col] = 0
        for gene in range(num_genes):
            offset = <unsigned long long> gene * 16
            for col in range(num_vectors):
                scaled_vectors[offset + col] = \
                    inv_stddev[gene] * vectors[gene, col]
                offsets[col] -= means[gene] * scaled_vectors[offset + col]
            for col in range(num_vectors, 16):
                scaled_vectors[offset + col] = 0
    barrier(barrier_flags, num_threads, thread_index, epoch)

    for block in range(thread_index * num_blocks / num_threads,
                       (thread_index + 1) * num_blocks / num_threads):
        multiply_block(data, indices, indptr, block_offsets[block],
                       block_offsets[block + 1], scaled_vectors, offsets,
                       block_products, block_y_sums, block)
    barrier(barrier_flags, num_threads, thread_index, epoch)

    sum_blocks(block_products, <unsigned long long> first_gene * 16,
               <unsigned long long> last_gene * 16)
    for col in range(16):
        y_sum[col] = block_y_sums[0, col]
    for block in range(1, num_blocks):
        for col in range(16):
            y_sum[col] += block_y_sums[block, col]
    for gene in range(first_gene, last_gene):
        offset = <unsigned long long> gene * 16
        for col in range(num_vectors):
            images[gene, start + col] = inv_stddev[gene] * (
                block_products[0, offset + col] - means[gene] * y_sum[col])
    barrier(barrier_flags, num_threads, thread_index, epoch)


cdef void multiply_transpose(const double[::1, :] A,
                             const unsigned num_rows,
                             const double[::1, :] B,
                             const unsigned start,
                             const unsigned num_cols,
                             double[::1, :] C,
                             const unsigned thread_index,
                             const unsigned num_threads) noexcept nogil:
    # `C[:num_rows, :num_cols] =
    # A[:, :num_rows].T @ B[:, start:start + num_cols]`. Called by every
    # thread, each of which computes a contiguous range of the elements of
    # `C`.

    cdef unsigned index, i, j, gene, num_genes = A.shape[0], \
        num_outputs = num_rows * num_cols
    cdef double dot_product

    for index in range(thread_index * num_outputs / num_threads,
                       (thread_index + 1) * num_outputs / num_threads):
        i = index % num_rows
        j = index / num_rows
        dot_product = 0
        for gene in range(num_genes):
            dot_product = dot_product + A[gene, i] * B[gene, start + j]
        C[i, j] = dot_product


cdef void multiply(const double[::1, :] A,
                   const unsigned num_inner,
                   const double[::1, :] B,
                   const unsigned num_cols,
                   double[::1, :] C,
                   const bint subtract,
                   const unsigned thread_index,
                   const unsigned num_threads) noexcept nogil:
    # `C[:, :num_cols] = A[:, :num_inner] @ B[:num_inner, :num_cols]`, or
    # `C[:, :num_cols] -= ...` if `subtract=True`. Called by every thread,
    # each of which handles a contiguous range of rows (genes).

    cdef unsigned gene, i, j, num_genes = A.shape[0], \
        first_gene = <unsigned long long> thread_index * num_genes / \
            num_threads, \
        last_gene = <unsigned long long> (thread_index + 1) * num_genes / \
            num_threads
    cdef double coefficient

    for j in range(num_cols):
        if not subtract:
            for gene in range(first_gene, last_gene):
                C[gene, j] = 0
        for i in range(num_inner):
            coefficient = -B[i, j] if subtract else B[i, j]
            for gene in range(first_gene, last_gene):
                C[gene, j] = C[gene, j] + A[gene, i] * coefficient


cdef unsigned orthonormalize(double[::1, :] block,
                             unsigned num_vectors,
                             double[::1] reference_norms,
                             const double[::1, :] basis,
                             const unsigned subspace_dim,
                             const bint projected,
                             double[::1, :] coefficients,
                             Status& status,
                             vector[unsigned_long_long_]& barrier_flags,
                             unsigned long long& epoch,
                             const unsigned thread_index,
                             const unsigned num_threads) noexcept nogil:
    # Orthogonalize `block[:, :num_vectors]` against `basis[:, :subspace_dim]`
    # with two passes of classical Gram-Schmidt (unless `projected=True`,
    # meaning the caller already did), then orthonormalize it with two passes
    # of modified Gram-Schmidt. Drop vectors that are numerically linearly
    # dependent on the others: those whose norm falls below `1e-12` times
    # their `reference_norms`. If modified Gram-Schmidt cancels most of a
    # vector, normalizing it amplifies the rounding error left along the
    # basis, so then do both steps once more. Return the number of vectors
    # kept, which are moved to the start of `block`. Called by every thread;
    # thread 0 does modified Gram-Schmidt, and shares the number of vectors
    # kept and whether to repeat via `status.num_kept` and `status.retry`.

    cdef unsigned gene, i, j, attempt, orthogonalization_pass, num_kept, \
        num_genes = block.shape[0]
    cdef double dot_product, squared_norm, initial_squared_norm, inverse_norm

    for attempt in range(2):
        if subspace_dim > 0 and (attempt == 1 or not projected):
            for orthogonalization_pass in range(2):
                multiply_transpose(basis, subspace_dim, block, 0, num_vectors,
                                   coefficients, thread_index, num_threads)
                barrier(barrier_flags, num_threads, thread_index, epoch)
                multiply(basis, subspace_dim, coefficients, num_vectors,
                         block, True, thread_index, num_threads)
                barrier(barrier_flags, num_threads, thread_index, epoch)
        if thread_index == 0:
            num_kept = 0
            status.retry = False
            for j in range(num_vectors):
                initial_squared_norm = 0
                for gene in range(num_genes):
                    initial_squared_norm += block[gene, j] * block[gene, j]
                for orthogonalization_pass in range(2):
                    for i in range(num_kept):
                        dot_product = 0
                        for gene in range(num_genes):
                            dot_product += block[gene, i] * block[gene, j]
                        for gene in range(num_genes):
                            block[gene, j] -= dot_product * block[gene, i]
                squared_norm = 0
                for gene in range(num_genes):
                    squared_norm += block[gene, j] * block[gene, j]
                if sqrt(squared_norm) > 1e-12 * reference_norms[j]:
                    if attempt == 0 and subspace_dim > 0 and \
                            squared_norm < 1e-6 * initial_squared_norm:
                        status.retry = True
                    # Rescale the reference norm along with the vector, so a
                    # second attempt compares the same quantities
                    inverse_norm = 1 / sqrt(squared_norm)
                    reference_norms[num_kept] = \
                        reference_norms[j] * inverse_norm
                    for gene in range(num_genes):
                        block[gene, num_kept] = block[gene, j] * inverse_norm
                    num_kept += 1
            status.num_kept = num_kept
        barrier(barrier_flags, num_threads, thread_index, epoch)
        num_vectors = status.num_kept
        if not status.retry:
            break
    return num_vectors


cdef unsigned random_block(double[::1, :] block,
                           const double[::1] inv_stddev,
                           double[::1] reference_norms,
                           const double[::1, :] basis,
                           const unsigned subspace_dim,
                           double[::1, :] coefficients,
                           unsigned long long& state,
                           Status& status,
                           vector[unsigned_long_long_]& barrier_flags,
                           unsigned long long& epoch,
                           const unsigned thread_index,
                           const unsigned num_threads) noexcept nogil:
    # Fill `block` with random normal vectors that are zero for genes with
    # zero variance (which can't contribute to the PCs), then orthonormalize
    # them against `basis[:, :subspace_dim]`. Return the number of vectors
    # kept. Called by every thread; thread 0 generates the vectors.

    cdef unsigned gene, j, num_genes = block.shape[0]
    cdef double value, squared_norm

    if thread_index == 0:
        for j in range(16):
            squared_norm = 0
            for gene in range(num_genes):
                value = <double> random_normal(&state) \
                    if inv_stddev[gene] != 0 else 0
                block[gene, j] = value
                squared_norm += value * value
            reference_norms[j] = sqrt(squared_norm)
    barrier(barrier_flags, num_threads, thread_index, epoch)
    return orthonormalize(block, 16, reference_norms, basis, subspace_dim,
                          False, coefficients, status, barrier_flags, epoch,
                          thread_index, num_threads)


cdef noinline_void project_block(const float[::1] data,
                                 const unsigned_gene[::1] indices,
                                 const long long[::1] indptr,
                                 const unsigned start_row,
                                 const unsigned end_row,
                                 const double[:, ::1] projection,
                                 const double[::1] offsets,
                                 const unsigned[::1] rows,
                                 float[:, ::1] PCs) noexcept nogil:
    # For the cells in `start_row:end_row`, compute
    # `PCs = X @ P + offsets`, where `P` is `projection` viewed as a
    # `(num_tiles, num_genes, 16)` array, 16 PCs at a time. Like
    # `multiply_block()`, accumulate in two halves. Go through the cells in
    # chunks of 32, so each tile of `P` stays in cache while it's used. If
    # `rows` is not `None`, store each cell's PCs in row `rows[row]` of `PCs`
    # instead of row `row`, and fill the rows between (and, for the last
    # non-empty block, the rows after the last cell's) with `NaN`. `NaN` is
    # built from its bits, since Clang rejects `NaN` constants under
    # `-ffast-math`.

    cdef unsigned row, col, tile, chunk_start, chunk_end, tile_width, \
        output_row, nan_bits = 0x7fc00000, num_PCs = PCs.shape[1], \
        num_tiles = projection.shape[0], num_cells = indptr.shape[0] - 1, \
        num_output_rows = PCs.shape[0]
    cdef unsigned long long i, start, end, offset, offset_2
    cdef bint has_rows = rows is not None
    cdef float nan
    cdef double value, value_2
    cdef float row_PCs[16]
    cdef double y[16]
    cdef double y_2[16]

    if has_rows:
        memcpy(&nan, &nan_bits, sizeof(float))
        for row in range(start_row, end_row):
            for output_row in range(rows[row - 1] + 1 if row > 0 else 0,
                                    rows[row]):
                for col in range(num_PCs):
                    PCs[output_row, col] = nan
        if start_row < end_row == num_cells:
            for output_row in range(rows[num_cells - 1] + 1, num_output_rows):
                for col in range(num_PCs):
                    PCs[output_row, col] = nan
    for chunk_start in range(start_row, end_row, 32):
        chunk_end = min(chunk_start + 32, end_row)
        for tile in range(num_tiles):
            tile_width = min(16, num_PCs - tile * 16)
            if has_rows:
                for row in range(chunk_start, chunk_end):
                    start = <unsigned long long> indptr[row]
                    end = <unsigned long long> indptr[row + 1]
                    for col in range(16):
                        y[col] = offsets[tile * 16 + col]
                        y_2[col] = 0
                    i = start
                    while i + 1 < end:
                        value = <double> data[i]
                        value_2 = <double> data[i + 1]
                        offset = <unsigned long long> indices[i] * 16
                        offset_2 = <unsigned long long> indices[i + 1] * 16
                        for col in range(16):
                            y[col] = y[col] + \
                                value * projection[tile, offset + col]
                            y_2[col] = y_2[col] + \
                                value_2 * projection[tile, offset_2 + col]
                        i = i + 2
                    if i < end:
                        value = <double> data[i]
                        offset = <unsigned long long> indices[i] * 16
                        for col in range(16):
                            y[col] = y[col] + \
                                value * projection[tile, offset + col]
                    for col in range(16):
                        y[col] = y[col] + y_2[col]
                    output_row = rows[row]
                    if tile_width == 16:
                        for col in range(16):
                            PCs[output_row, tile * 16 + col] = <float> y[col]
                    else:
                        for col in range(16):
                            row_PCs[col] = <float> y[col]
                        memcpy(&PCs[output_row, tile * 16], row_PCs,
                               tile_width * sizeof(float))
            else:
                for row in range(chunk_start, chunk_end):
                    start = <unsigned long long> indptr[row]
                    end = <unsigned long long> indptr[row + 1]
                    for col in range(16):
                        y[col] = offsets[tile * 16 + col]
                        y_2[col] = 0
                    i = start
                    while i + 1 < end:
                        value = <double> data[i]
                        value_2 = <double> data[i + 1]
                        offset = <unsigned long long> indices[i] * 16
                        offset_2 = <unsigned long long> indices[i + 1] * 16
                        for col in range(16):
                            y[col] = y[col] + \
                                value * projection[tile, offset + col]
                            y_2[col] = y_2[col] + \
                                value_2 * projection[tile, offset_2 + col]
                        i = i + 2
                    if i < end:
                        value = <double> data[i]
                        offset = <unsigned long long> indices[i] * 16
                        for col in range(16):
                            y[col] = y[col] + \
                                value * projection[tile, offset + col]
                    for col in range(16):
                        y[col] = y[col] + y_2[col]
                    if tile_width == 16:
                        for col in range(16):
                            PCs[row, tile * 16 + col] = <float> y[col]
                    else:
                        for col in range(16):
                            row_PCs[col] = <float> y[col]
                        memcpy(&PCs[row, tile * 16], row_PCs,
                               tile_width * sizeof(float))


cdef inline int eigh(double[::1, :] matrix,
                     const int dimension,
                     double[::1] eigenvalues,
                     double[::1] work,
                     const int lwork,
                     long long[::1] integer_work,
                     const int liwork) noexcept nogil:
    # Get the eigenvalues (in ascending order) and eigenvectors of the
    # symmetric matrix `matrix[:dimension, :dimension]`, from its upper
    # triangle; the eigenvectors overwrite it. If `lwork` and `liwork` are -1,
    # store the optimal workspace sizes in `work[0]` and `integer_work[0]`
    # instead. Return LAPACK's error code.

    cdef char jobz = b'V', uplo = b'U'
    cdef int lda = matrix.shape[0]

    return dsyevd(jobz, uplo, dimension, &matrix[0, 0], lda,
                  &eigenvalues[0], &work[0], lwork, &integer_work[0], liwork)


cdef void _count_subset(const indices_type[::1] indices,
                        const indptr_type[::1] indptr,
                        const int[::1] column_map,
                        const unsigned[::1] rows,
                        const unsigned row_offset,
                        long long[::1] subset_indptr,
                        unsigned num_threads,
                        SigintChecker checker):
    # Count the non-zero elements in a subset of a CSR matrix: its rows `rows`
    # (which must be sorted, or all rows if `None`) and its columns with
    # `column_map[column] != -1` (or all columns if `None`). Store the counts
    # in `subset_indptr[row_offset + 1:]`.
    cdef unsigned row, unfiltered_row, thread_index, start, end, \
        num_rows = indptr.shape[0] - 1 if rows is None else rows.shape[0]
    cdef unsigned long long offset
    cdef long long count

    if num_rows == 0 or indptr[indptr.shape[0] - 1] == 0:
        return
    num_threads = min(num_threads, num_rows)
    if column_map is None:
        if rows is None:
            for row in prange(num_rows, nogil=True, num_threads=num_threads):
                subset_indptr[row_offset + row + 1] = \
                    indptr[row + 1] - indptr[row]
        else:
            for row in prange(num_rows, nogil=True, num_threads=num_threads):
                unfiltered_row = rows[row]
                subset_indptr[row_offset + row + 1] = \
                    indptr[unfiltered_row + 1] - indptr[unfiltered_row]
        return
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start, end = get_thread_offset(indptr, thread_index, num_threads)
        if rows is None:
            for row in range(start, end):
                count = 0
                for offset in range(<unsigned long long> indptr[row],
                                    <unsigned long long> indptr[row + 1]):
                    if column_map[indices[offset]] != -1:
                        count = count + 1
                subset_indptr[row_offset + row + 1] = count
                if row % 8192 == 8191 and checker.interrupted():
                    break
        else:
            start = lower_bound(&rows[0], &rows[0] + num_rows, start) - \
                &rows[0]
            end = lower_bound(&rows[0], &rows[0] + num_rows, end) - &rows[0]
            for row in range(start, end):
                unfiltered_row = rows[row]
                count = 0
                for offset in range(
                        <unsigned long long> indptr[unfiltered_row],
                        <unsigned long long> indptr[unfiltered_row + 1]):
                    if column_map[indices[offset]] != -1:
                        count = count + 1
                subset_indptr[row_offset + row + 1] = count
                if row % 8192 == 8191 and checker.interrupted():
                    break


cdef void _count_subset_csc(const indices_type[::1] indices,
                            const indptr_type[::1] indptr,
                            const int[::1] column_map,
                            const unsigned[::1] rows,
                            const unsigned num_unfiltered_rows,
                            const unsigned row_offset,
                            long long[::1] subset_indptr,
                            unsigned num_threads,
                            SigintChecker checker):
    # A version of `_count_subset()` for a CSC matrix whose row indices are
    # sorted within each column, adding the counts to `subset_indptr`, which
    # must start at 0. Go through the subset's columns, using binary search to
    # find the part of each column in the range of the matrix's rows that each
    # thread's rows of the subset come from.
    cdef unsigned thread_index, start, end, row, column, \
        num_columns = indptr.shape[0] - 1, \
        num_rows = num_unfiltered_rows if rows is None else rows.shape[0]
    cdef int unfiltered_start, unfiltered_end
    cdef unsigned long long offset, end_offset
    cdef int subset_row
    cdef uninitialized_vector[int] row_map_buffer
    cdef int[::1] row_map

    if num_rows == 0 or num_columns == 0 or indptr[num_columns] == 0:
        return
    num_threads = min(num_threads, num_rows)
    if rows is not None:
        row_map_buffer.resize(num_unfiltered_rows)
        row_map = <int[:num_unfiltered_rows]> row_map_buffer.data()
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start = <unsigned long long> thread_index * num_rows / num_threads
        end = <unsigned long long> (thread_index + 1) * num_rows / num_threads
        if rows is None:
            unfiltered_start = start
            unfiltered_end = end
            if column_map is None:
                for column in range(num_columns):
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = indices[offset]
                        subset_indptr[row_offset + subset_row + 1] += 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break
            else:
                for column in range(num_columns):
                    if column_map[column] == -1:
                        continue
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = indices[offset]
                        subset_indptr[row_offset + subset_row + 1] += 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break
        else:
            unfiltered_start = rows[start]
            unfiltered_end = rows[end - 1] + 1
            for row in range(rows[start], rows[end - 1] + 1):
                row_map[row] = -1
            for row in range(start, end):
                row_map[rows[row]] = row
            if column_map is None:
                for column in range(num_columns):
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = row_map[indices[offset]]
                        if subset_row != -1:
                            subset_indptr[row_offset + subset_row + 1] += 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break
            else:
                for column in range(num_columns):
                    if column_map[column] == -1:
                        continue
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = row_map[indices[offset]]
                        if subset_row != -1:
                            subset_indptr[row_offset + subset_row + 1] += 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break


def count_subset(const indices_type[::1] indices,
                 const int[::1] column_map,
                 const unsigned[::1] rows,
                 const unsigned num_unfiltered_rows,
                 const unsigned row_offset,
                 long long[::1] subset_indptr,
                 unsigned num_threads,
                 SigintChecker checker,
                 const bint is_csc,
                 const int[::1] indptr32,
                 const long long[::1] indptr64):
    if is_csc:
        if sizeof(indices_type) == 8 or indptr32 is None:
            _count_subset_csc(indices, indptr64, column_map, rows,
                              num_unfiltered_rows, row_offset, subset_indptr,
                              num_threads, checker)
        else:
            _count_subset_csc(indices, indptr32, column_map, rows,
                              num_unfiltered_rows, row_offset, subset_indptr,
                              num_threads, checker)
    else:
        if sizeof(indices_type) == 8 or indptr32 is None:
            _count_subset(indices, indptr64, column_map, rows, row_offset,
                          subset_indptr, num_threads, checker)
        else:
            _count_subset(indices, indptr32, column_map, rows, row_offset,
                          subset_indptr, num_threads, checker)


cdef void _copy_subset(const float[::1] data,
                       const indices_type[::1] indices,
                       const indptr_type[::1] indptr,
                       const int[::1] column_map,
                       const unsigned[::1] rows,
                       const unsigned row_offset,
                       const long long[::1] subset_indptr,
                       float[::1] subset_data,
                       unsigned_gene[::1] subset_indices,
                       unsigned num_threads,
                       SigintChecker checker):
    # Copy the subset counted by `_count_subset()` to `subset_data` and
    # `subset_indices`, starting each row at `subset_indptr[row_offset + row]`
    # and mapping each column to `column_map[column]` (if `column_map` is not
    # `None`)
    cdef unsigned thread_index, start, end, row, unfiltered_row, \
        num_rows = indptr.shape[0] - 1 if rows is None else rows.shape[0]
    cdef unsigned long long row_start, row_end, subset_offset, offset
    cdef int column

    if subset_indptr[row_offset + num_rows] == subset_indptr[row_offset]:
        return
    num_threads = min(num_threads, num_rows)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start, end = get_thread_offset(indptr, thread_index, num_threads)
        if rows is None:
            if column_map is None:
                for row in range(start, end):
                    row_start = <unsigned long long> indptr[row]
                    row_end = <unsigned long long> indptr[row + 1]
                    subset_offset = subset_indptr[row_offset + row]
                    for offset in range(row_start, row_end):
                        subset_data[subset_offset] = data[offset]
                        subset_indices[subset_offset] = indices[offset]
                        subset_offset = subset_offset + 1
                    if row % 8192 == 8191 and checker.interrupted():
                        break
            else:
                for row in range(start, end):
                    row_start = <unsigned long long> indptr[row]
                    row_end = <unsigned long long> indptr[row + 1]
                    subset_offset = subset_indptr[row_offset + row]
                    for offset in range(row_start, row_end):
                        column = column_map[indices[offset]]
                        if column != -1:
                            subset_data[subset_offset] = data[offset]
                            subset_indices[subset_offset] = column
                            subset_offset = subset_offset + 1
                    if row % 8192 == 8191 and checker.interrupted():
                        break
        else:
            start = lower_bound(&rows[0], &rows[0] + num_rows, start) - \
                &rows[0]
            end = lower_bound(&rows[0], &rows[0] + num_rows, end) - &rows[0]
            if column_map is None:
                for row in range(start, end):
                    unfiltered_row = rows[row]
                    row_start = <unsigned long long> indptr[unfiltered_row]
                    row_end = <unsigned long long> indptr[unfiltered_row + 1]
                    subset_offset = subset_indptr[row_offset + row]
                    for offset in range(row_start, row_end):
                        subset_data[subset_offset] = data[offset]
                        subset_indices[subset_offset] = indices[offset]
                        subset_offset = subset_offset + 1
                    if row % 8192 == 8191 and checker.interrupted():
                        break
            else:
                for row in range(start, end):
                    unfiltered_row = rows[row]
                    row_start = <unsigned long long> indptr[unfiltered_row]
                    row_end = <unsigned long long> indptr[unfiltered_row + 1]
                    subset_offset = subset_indptr[row_offset + row]
                    for offset in range(row_start, row_end):
                        column = column_map[indices[offset]]
                        if column != -1:
                            subset_data[subset_offset] = data[offset]
                            subset_indices[subset_offset] = column
                            subset_offset = subset_offset + 1
                    if row % 8192 == 8191 and checker.interrupted():
                        break


cdef void _copy_subset_csc(const float[::1] data,
                           const indices_type[::1] indices,
                           const indptr_type[::1] indptr,
                           const int[::1] column_map,
                           const unsigned[::1] rows,
                           const unsigned num_unfiltered_rows,
                           const unsigned row_offset,
                           const long long[::1] subset_indptr,
                           float[::1] subset_data,
                           unsigned_gene[::1] subset_indices,
                           unsigned num_threads,
                           SigintChecker checker):
    # A version of `_copy_subset()` for a CSC matrix whose row indices are
    # sorted within each column. Like `_count_subset_csc()`, go through the
    # subset's columns in order, so the copy has the same order of non-zero
    # elements within each row as if the matrix were CSR. `positions[row]`
    # holds the position to copy each row's next non-zero element to.
    cdef unsigned thread_index, start, end, row, column, \
        num_columns = indptr.shape[0] - 1, \
        num_rows = num_unfiltered_rows if rows is None else rows.shape[0]
    cdef int unfiltered_start, unfiltered_end
    cdef unsigned long long offset, end_offset, position
    cdef int subset_column, subset_row
    cdef uninitialized_vector[int] row_map_buffer
    cdef uninitialized_vector[unsigned_long_long_] positions_buffer
    cdef int[::1] row_map
    cdef unsigned long long[::1] positions

    if subset_indptr[row_offset + num_rows] == subset_indptr[row_offset]:
        return
    num_threads = min(num_threads, num_rows)
    if rows is not None:
        row_map_buffer.resize(num_unfiltered_rows)
        row_map = <int[:num_unfiltered_rows]> row_map_buffer.data()
    positions_buffer.resize(num_rows)
    positions = <unsigned long long[:num_rows]> positions_buffer.data()
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start = <unsigned long long> thread_index * num_rows / num_threads
        end = <unsigned long long> (thread_index + 1) * num_rows / num_threads
        for row in range(start, end):
            positions[row] = subset_indptr[row_offset + row]
        if rows is None:
            unfiltered_start = start
            unfiltered_end = end
            if column_map is None:
                for column in range(num_columns):
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = indices[offset]
                        position = positions[subset_row]
                        subset_data[position] = data[offset]
                        subset_indices[position] = column
                        positions[subset_row] = position + 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break
            else:
                for column in range(num_columns):
                    subset_column = column_map[column]
                    if subset_column == -1:
                        continue
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = indices[offset]
                        position = positions[subset_row]
                        subset_data[position] = data[offset]
                        subset_indices[position] = subset_column
                        positions[subset_row] = position + 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break
        else:
            unfiltered_start = rows[start]
            unfiltered_end = rows[end - 1] + 1
            for row in range(rows[start], rows[end - 1] + 1):
                row_map[row] = -1
            for row in range(start, end):
                row_map[rows[row]] = row
            if column_map is None:
                for column in range(num_columns):
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = row_map[indices[offset]]
                        if subset_row != -1:
                            position = positions[subset_row]
                            subset_data[position] = data[offset]
                            subset_indices[position] = column
                            positions[subset_row] = position + 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break
            else:
                for column in range(num_columns):
                    subset_column = column_map[column]
                    if subset_column == -1:
                        continue
                    offset = lower_bound(&indices[0] + indptr[column],
                                         &indices[0] + indptr[column + 1],
                                         unfiltered_start) - &indices[0]
                    end_offset = indptr[column + 1]
                    while offset < end_offset and \
                            indices[offset] < unfiltered_end:
                        subset_row = row_map[indices[offset]]
                        if subset_row != -1:
                            position = positions[subset_row]
                            subset_data[position] = data[offset]
                            subset_indices[position] = subset_column
                            positions[subset_row] = position + 1
                        offset = offset + 1
                    if column % 1024 == 1023 and checker.interrupted():
                        break


def copy_subset(const float[::1] data,
                const indices_type[::1] indices,
                const int[::1] column_map,
                const unsigned[::1] rows,
                const unsigned num_unfiltered_rows,
                const unsigned row_offset,
                const long long[::1] subset_indptr,
                float[::1] subset_data,
                unsigned_gene[::1] subset_indices,
                unsigned num_threads,
                SigintChecker checker,
                const bint is_csc,
                const int[::1] indptr32,
                const long long[::1] indptr64):
    if is_csc:
        if sizeof(indices_type) == 8 or indptr32 is None:
            _copy_subset_csc(data, indices, indptr64, column_map, rows,
                             num_unfiltered_rows, row_offset, subset_indptr,
                             subset_data, subset_indices, num_threads, checker)
        else:
            _copy_subset_csc(data, indices, indptr32, column_map, rows,
                             num_unfiltered_rows, row_offset, subset_indptr,
                             subset_data, subset_indices, num_threads, checker)
    else:
        if sizeof(indices_type) == 8 or indptr32 is None:
            _copy_subset(data, indices, indptr64, column_map, rows, row_offset,
                         subset_indptr, subset_data, subset_indices,
                         num_threads, checker)
        else:
            _copy_subset(data, indices, indptr32, column_map, rows, row_offset,
                         subset_indptr, subset_data, subset_indices,
                         num_threads, checker)


cdef void copy_subsets(list Xs,
                       list column_maps,
                       list rows_per_dataset,
                       const long long[::1] indptr,
                       const unsigned[::1] block_offsets,
                       float[::1] data,
                       unsigned_gene[::1] indices,
                       const unsigned num_threads,
                       const unsigned num_solver_threads):
    # Write to one element per 4096-byte page of `data` and `indices`,
    # splitting rows among threads like `run_pca()` does, to place each page
    # on the NUMA node of the thread that will use it. This lets the copy
    # below split rows among threads differently, to balance the work of
    # reading each dataset's `X`. Then copy each dataset's subset into `data`
    # and `indices`.
    cdef unsigned thread_index, first_block, last_block, dataset_index, \
        num_unfiltered_rows, num_blocks = block_offsets.shape[0] - 1, \
        index_stride = 4096 / sizeof(unsigned_gene), num_datasets = len(Xs), \
        row_offset = 0
    cdef unsigned long long start, end, offset
    cdef const unsigned[::1] dataset_rows
    cdef SigintChecker checker

    if indptr[indptr.shape[0] - 1] == 0:
        return
    if num_threads > 1:
        with nogil, parallel(num_threads=num_solver_threads):
            thread_index = threadid()
            first_block = thread_index * num_blocks / num_solver_threads
            last_block = (thread_index + 1) * num_blocks / num_solver_threads
            start = <unsigned long long> indptr[block_offsets[first_block]]
            end = <unsigned long long> indptr[block_offsets[last_block]]
            for offset in range(start, end, 1024):
                data[offset] = 0
            offset = start
            while offset < end:
                indices[offset] = 0
                offset = offset + index_stride

    with SigintChecker() as checker:
        for dataset_index in range(num_datasets):
            X = Xs[dataset_index]
            dataset_rows = rows_per_dataset[dataset_index]
            num_unfiltered_rows = X.shape[0]
            copy_subset(X.data, X.indices, column_maps[dataset_index],
                        dataset_rows, num_unfiltered_rows, row_offset, indptr,
                        data, indices, num_threads, checker, X.format == 'csc',
                        **split_by_width(indptr=X.indptr))
            if checker.interrupted():
                break
            row_offset += num_unfiltered_rows if dataset_rows is None else \
                dataset_rows.shape[0]


cdef bint run_pca(float[::1] data,
                  const unsigned_gene[::1] indices,
                  const long long[::1] indptr,
                  const unsigned[::1] block_offsets,
                  const unsigned[::1] rows,
                  const unsigned num_genes,
                  const unsigned num_PCs,
                  const double tolerance,
                  const unsigned max_iterations,
                  const long long seed,
                  const bint scale,
                  const bint clip,
                  const float max_value,
                  const unsigned num_threads,
                  float[:, ::1] PCs):
    cdef unsigned thread_index, first_block, last_block, first_gene, \
        last_gene, block, gene, num_active_genes, num_new, subspace_dim, \
        iteration, j, i, last_block_start, orthogonalization_pass, index, \
        num_kept, tile, col, num_cells = indptr.shape[0] - 1, \
        num_blocks = block_offsets.shape[0] - 1, \
        subspace_size = min(max(6 * num_PCs, num_PCs + 64), num_genes + 16), \
        num_restart = min(max(num_PCs + max(num_PCs / 2, 16),
                              subspace_size / 2), subspace_size - 16), \
        num_tiles = (num_PCs + 15) / 16, num_barrier_rounds = 0
    cdef unsigned long long epoch, offset, \
        num_gene_elements = <unsigned long long> num_genes * 16, \
        state = srand(seed)
    cdef int lwork, liwork
    cdef float stddev, mean, raw, clipped, clip_val = <float> 1e-8
    cdef double value, sum, sum_of_squares, variance, sigma_max, sigma, \
        squared_residual
    cdef bint converged
    cdef numa_vector[double] block_sums_buffer, basis_buffer, images_buffer, \
        spare_buffer
    cdef uninitialized_vector[double] block_y_sums_buffer, \
        inv_stddev_buffer, means_buffer, rayleigh_buffer, \
        eigenvectors_buffer, eigenvalues_buffer, new_block_buffer, \
        coefficients_buffer, residual_gram_buffer, reference_norms_buffer, \
        scaled_vectors_buffer, offsets_buffer, projection_buffer, \
        projection_offsets_buffer, work_buffer
    cdef uninitialized_vector[Bounds] bounds
    cdef uninitialized_vector[long long] integer_work_buffer
    cdef vector[unsigned_long_long_] barrier_flags
    cdef vector[Status] status
    cdef double[:, ::1] block_sums, block_y_sums, projection
    cdef double[::1] inv_stddev, means, eigenvalues, reference_norms, \
        scaled_vectors, offsets, projection_offsets, work
    cdef double[::1, :] basis, images, spare, rayleigh, eigenvectors, \
        new_block, coefficients, residual_gram
    cdef long long[::1] integer_work
    cdef SigintChecker checker

    # Allocate per-block partial sums, large enough for the gene sums and
    # squared sums below as well as `multiply_by_covariance()`. They're summed
    # into the first block's.
    block_sums_buffer = numa_vector[double](num_threads)
    block_sums_buffer.resize(num_blocks * num_gene_elements)
    block_sums = <double[:num_blocks, :num_gene_elements]> \
        block_sums_buffer.data()
    block_y_sums_buffer.resize(num_blocks * 16)
    block_y_sums = <double[:num_blocks, :16]> block_y_sums_buffer.data()

    inv_stddev_buffer.resize(num_genes)
    inv_stddev = <double[:num_genes]> inv_stddev_buffer.data()
    means_buffer.resize(num_genes)
    means = <double[:num_genes]> means_buffer.data()
    if clip:
        bounds.resize(num_genes)

    # Allocate the buffers for the block Krylov method below: the orthonormal
    # basis of the Krylov subspace (`basis`), its image under the covariance
    # matrix (`images`), the Rayleigh quotient matrix
    # `rayleigh = basis.T @ images`, a copy of it for LAPACK to overwrite with
    # its eigenvectors (`eigenvectors`), its eigenvalues (`eigenvalues`), the
    # next block of the Krylov subspace (`new_block`), projection coefficients
    # for Gram-Schmidt (`coefficients`), and the Gram matrix of the residuals
    # (`residual_gram`). The subspace holds 6 times as many vectors as PCs,
    # but at least 64 more, and at most 16 more than there are genes, since
    # the basis can't have more vectors than that. Align the buffers passed
    # to LAPACK, since MKL's results depend on their alignment (see
    # limma_voom.pyx).
    basis_buffer = numa_vector[double](num_threads)
    basis_buffer.resize(<unsigned long long> num_genes * subspace_size)
    basis = <double[:num_genes:1, :subspace_size]> basis_buffer.data()
    images_buffer = numa_vector[double](num_threads)
    images_buffer.resize(<unsigned long long> num_genes * subspace_size)
    images = <double[:num_genes:1, :subspace_size]> images_buffer.data()
    spare_buffer = numa_vector[double](num_threads)
    spare_buffer.resize(<unsigned long long> num_genes * subspace_size)
    spare = <double[:num_genes:1, :subspace_size]> spare_buffer.data()
    rayleigh_buffer.resize(<unsigned long long> subspace_size * subspace_size)
    rayleigh = <double[:subspace_size:1, :subspace_size]> \
        rayleigh_buffer.data()
    eigenvectors_buffer.resize(
        <unsigned long long> subspace_size * subspace_size + 8)
    eigenvectors = <double[:subspace_size:1, :subspace_size]> \
        align(eigenvectors_buffer.data())
    eigenvalues_buffer.resize(subspace_size + 8)
    eigenvalues = <double[:subspace_size]> align(eigenvalues_buffer.data())
    new_block_buffer.resize(num_gene_elements)
    new_block = <double[:num_genes:1, :16]> new_block_buffer.data()
    coefficients_buffer.resize(subspace_size * 16)
    coefficients = <double[:subspace_size:1, :16]> coefficients_buffer.data()
    residual_gram_buffer.resize(16 * 16)
    residual_gram = <double[:16:1, :16]> residual_gram_buffer.data()
    reference_norms_buffer.resize(16)
    reference_norms = <double[:16]> reference_norms_buffer.data()
    scaled_vectors_buffer.resize(num_gene_elements)
    scaled_vectors = <double[:num_gene_elements]> scaled_vectors_buffer.data()
    offsets_buffer.resize(16)
    offsets = <double[:16]> offsets_buffer.data()
    projection_buffer.resize(num_tiles * num_gene_elements)
    projection = <double[:num_tiles, :num_gene_elements]> \
        projection_buffer.data()
    projection_offsets_buffer.resize(num_tiles * 16)
    projection_offsets = <double[:num_tiles * 16]> \
        projection_offsets_buffer.data()

    # Allocate the workspaces for LAPACK's `dsyevd()`, using the optimal sizes
    # it reports for the largest possible Rayleigh quotient matrix
    work_buffer.resize(1)
    work = <double[:1]> work_buffer.data()
    integer_work_buffer.resize(1)
    integer_work = <long long[:1]> integer_work_buffer.data()
    eigh(eigenvectors, subspace_size, eigenvalues, work, -1, integer_work, -1)
    lwork = <int> work[0]
    liwork = <int> integer_work[0]
    work_buffer.resize(lwork + 8)
    work = <double[:lwork]> align(work_buffer.data())
    integer_work_buffer.resize(liwork)
    integer_work = <long long[:liwork]> integer_work_buffer.data()

    # Run stats, clipping, Krylov iterations and projection in a single
    # parallel region, with serial steps done by thread 0 between barriers:
    # starting a parallel region wakes up the other threads, which is slow and
    # erratic once they've gone to sleep.
    while (1U << num_barrier_rounds) < num_threads:
        num_barrier_rounds += 1
    barrier_flags.resize(num_barrier_rounds * num_threads * THREAD_STRIDE)
    status.resize(1)

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        epoch = 0
        first_block = thread_index * num_blocks / num_threads
        last_block = (thread_index + 1) * num_blocks / num_threads
        first_gene = <unsigned long long> thread_index * num_genes / \
            num_threads
        last_gene = <unsigned long long> (thread_index + 1) * num_genes / \
            num_threads

        # Calculate the sum (and, when `scale=True`, squared sum) of each gene
        # across cells. Interleave each gene's sum and squared sum so both
        # share a cache line.
        if scale:
            for block in range(first_block, last_block):
                for gene in range(2 * num_genes):
                    block_sums[block, gene] = 0
                for offset in range(
                        <unsigned long long> indptr[block_offsets[block]],
                        <unsigned long long> indptr[block_offsets[block + 1]]):
                    gene = indices[offset]
                    value = <double> data[offset]
                    block_sums[block, 2 * gene] = \
                        block_sums[block, 2 * gene] + value
                    block_sums[block, 2 * gene + 1] = \
                        block_sums[block, 2 * gene + 1] + value * value
            barrier(barrier_flags, num_threads, thread_index, epoch)
            sum_blocks(block_sums, <unsigned long long> first_gene * 2,
                       <unsigned long long> last_gene * 2)
        else:
            for block in range(first_block, last_block):
                for gene in range(num_genes):
                    block_sums[block, gene] = 0
                for offset in range(
                        <unsigned long long> indptr[block_offsets[block]],
                        <unsigned long long> indptr[block_offsets[block + 1]]):
                    gene = indices[offset]
                    block_sums[block, gene] = \
                        block_sums[block, gene] + <double> data[offset]
            barrier(barrier_flags, num_threads, thread_index, epoch)
            sum_blocks(block_sums, first_gene, last_gene)

        # Calculate each gene's mean, inverse standard deviation and clipping
        # bounds, `mean ± max_value * stddev`. Zero out the inverse standard
        # deviation of genes whose standard deviation is below `clip_val`, so
        # constant genes cannot amplify floating-point noise. Rounding can make
        # the variance slightly negative, so clamp it to 0.
        for gene in range(first_gene, last_gene):
            if scale:
                sum = block_sums[0, 2 * gene]
                sum_of_squares = block_sums[0, 2 * gene + 1]
                means[gene] = sum / num_cells
                variance = \
                    (<double> num_cells * sum_of_squares - sum * sum) / \
                    (<double> num_cells * (num_cells - 1))
                stddev = <float> sqrt(max(variance, 0))
                if stddev >= clip_val:
                    inv_stddev[gene] = 1 / sqrt(variance)
                else:
                    inv_stddev[gene] = 0
                if clip:
                    mean = <float> means[gene]
                    bounds[gene].lower = mean - max_value * stddev
                    bounds[gene].upper = mean + max_value * stddev
                    bounds[gene].zero_shift = \
                        max(<float> 0, bounds[gene].lower)
            else:
                means[gene] = block_sums[0, gene] / num_cells
                inv_stddev[gene] = 1
        barrier(barrier_flags, num_threads, thread_index, epoch)
        num_active_genes = 0
        for gene in range(num_genes):
            if inv_stddev[gene] != 0:
                num_active_genes = num_active_genes + 1

        # Clipping the scaled data to `[-max_value, max_value]` is the same as
        # clipping each gene to `mean ± max_value * stddev` before scaling, as
        # described in point #5 of `pca()` in single_cell.py. Clip in-place,
        # then subtract the value that 0 would get clipped to, so that 0s stay
        # 0. Most values are unchanged, so only write back and accumulate mean
        # deltas for entries that actually change.
        if clip:
            for block in range(first_block, last_block):
                for gene in range(num_genes):
                    block_sums[block, gene] = 0
                for offset in range(
                        <unsigned long long> indptr[block_offsets[block]],
                        <unsigned long long> indptr[block_offsets[block + 1]]):
                    gene = indices[offset]
                    raw = data[offset]
                    clipped = min(max(raw, bounds[gene].lower),
                                  bounds[gene].upper) - \
                        bounds[gene].zero_shift
                    if clipped != raw:
                        data[offset] = clipped
                        block_sums[block, gene] = block_sums[block, gene] + \
                            (<double> clipped - <double> raw)
            barrier(barrier_flags, num_threads, thread_index, epoch)
            sum_blocks(block_sums, first_gene, last_gene)
            for gene in range(first_gene, last_gene):
                means[gene] = means[gene] + block_sums[0, gene] / num_cells
            barrier(barrier_flags, num_threads, thread_index, epoch)

        # Find the top eigenvectors of the covariance matrix
        # `scale(X).T @ scale(X)`, i.e. the right singular vectors of
        # `scale(X)`, with a block Krylov method: block Lanczos with full
        # reorthogonalization and thick restarts. Each iteration multiplies a
        # block of 16 vectors by the covariance matrix in a single pass over
        # `X`, which is by far the most expensive step. The next block is
        # what's left of these 16 images after projecting out the current
        # basis: in exact arithmetic, the residuals
        # `images @ s - theta * basis @ s` of all Ritz pairs `(theta, s)` lie
        # in its span, so their norms can be calculated from the block's Gram
        # matrix. Convergence is checked like IRLBA: a PC is converged when its
        # singular vector residual, `||residual|| / sqrt(theta)`, is less than
        # `tolerance` times the largest singular value. When the basis is
        # full, keep only the `num_restart` Ritz vectors with the largest Ritz
        # values (a thick restart).
        num_new = random_block(new_block, inv_stddev, reference_norms, basis,
                               0, coefficients, state, status[0],
                               barrier_flags, epoch, thread_index, num_threads)
        subspace_dim = 0
        converged = num_new == 0
        for iteration in range(max_iterations if num_new > 0 else 0):
            # Add the new block to the basis and multiply it by the covariance
            # matrix, then fill in the corresponding rows and columns of the
            # Rayleigh quotient matrix, symmetrizing them
            for j in range(num_new):
                for gene in range(first_gene, last_gene):
                    basis[gene, subspace_dim + j] = new_block[gene, j]
            multiply_by_covariance(
                data, indices, indptr, block_offsets, inv_stddev, means,
                new_block, num_new, scaled_vectors, offsets, block_sums,
                block_y_sums, images, subspace_dim, barrier_flags, epoch,
                thread_index, num_threads)
            multiply_transpose(basis, subspace_dim + num_new, images,
                               subspace_dim, num_new, coefficients,
                               thread_index, num_threads)
            barrier(barrier_flags, num_threads, thread_index, epoch)
            if thread_index == 0:
                for j in range(num_new):
                    for i in range(subspace_dim + j + 1):
                        value = coefficients[i, j] if i < subspace_dim else \
                            (coefficients[i, j] + coefficients[
                                subspace_dim + j, i - subspace_dim]) / 2
                        rayleigh[i, subspace_dim + j] = value
                        rayleigh[subspace_dim + j, i] = value

                # Get the next block: the images, orthogonalized against the
                # basis (including the new block) below
                for j in range(num_new):
                    value = 0
                    for gene in range(num_genes):
                        new_block[gene, j] = images[gene, subspace_dim + j]
                        value = value + new_block[gene, j] * new_block[gene, j]
                    reference_norms[j] = sqrt(value)
            barrier(barrier_flags, num_threads, thread_index, epoch)
            last_block_start = subspace_dim
            subspace_dim = subspace_dim + num_new
            for orthogonalization_pass in range(2):
                multiply_transpose(basis, subspace_dim, new_block, 0, num_new,
                                   coefficients, thread_index, num_threads)
                barrier(barrier_flags, num_threads, thread_index, epoch)
                multiply(basis, subspace_dim, coefficients, num_new,
                         new_block, True, thread_index, num_threads)
                barrier(barrier_flags, num_threads, thread_index, epoch)

            # Get the Ritz values and their eigenvectors, reversed into
            # descending order, and the Gram matrix of the next block. Also
            # check for KeyboardInterrupts.
            if thread_index == 0:
                for j in range(subspace_dim):
                    for i in range(j + 1):
                        eigenvectors[i, j] = rayleigh[i, j]
                status[0].lapack_info = eigh(
                    eigenvectors, subspace_dim, eigenvalues, work, lwork,
                    integer_work, liwork)
                for j in range(subspace_dim / 2):
                    value = eigenvalues[j]
                    eigenvalues[j] = eigenvalues[subspace_dim - 1 - j]
                    eigenvalues[subspace_dim - 1 - j] = value
                    for i in range(subspace_dim):
                        value = eigenvectors[i, j]
                        eigenvectors[i, j] = \
                            eigenvectors[i, subspace_dim - 1 - j]
                        eigenvectors[i, subspace_dim - 1 - j] = value
                for i in range(num_new):
                    for j in range(i + 1):
                        value = 0
                        for gene in range(num_genes):
                            value = value + \
                                new_block[gene, i] * new_block[gene, j]
                        residual_gram[i, j] = value
                        residual_gram[j, i] = value
                status[0].interrupted = checker.interrupted()
            barrier(barrier_flags, num_threads, thread_index, epoch)
            if status[0].lapack_info != 0 or status[0].interrupted:
                break

            # Check convergence of the top `num_PCs` Ritz pairs. The residual
            # of Ritz pair `j` is `new_block @ s[last_block_start:, j]`. Every
            # thread checks, so they all agree on whether to stop.
            sigma_max = sqrt(max(eigenvalues[0], 0))
            converged = subspace_dim >= num_PCs or \
                subspace_dim >= num_active_genes
            if sigma_max > 0:
                for j in range(min(num_PCs, subspace_dim)):
                    sigma = sqrt(max(eigenvalues[j], 0))
                    if sigma <= 1e-12 * sigma_max:
                        continue
                    squared_residual = 0
                    for i in range(num_new):
                        value = 0
                        for index in range(num_new):
                            value = value + residual_gram[i, index] * \
                                eigenvectors[last_block_start + index, j]
                        squared_residual = squared_residual + \
                            eigenvectors[last_block_start + i, j] * value
                    if sqrt(max(squared_residual, 0)) >= \
                            tolerance * sigma_max * sigma:
                        converged = False
                        break
            if converged or iteration == max_iterations - 1:
                break

            # Orthonormalize the next block. If it's numerically zero, the
            # basis spans an invariant subspace, so continue from random
            # vectors instead; if there are none left, the basis spans every
            # gene with non-zero variance, so the Ritz pairs are exact.
            num_new = orthonormalize(new_block, num_new, reference_norms,
                                     basis, subspace_dim, True, coefficients,
                                     status[0], barrier_flags, epoch,
                                     thread_index, num_threads)
            if num_new == 0:
                num_new = random_block(new_block, inv_stddev,
                                       reference_norms, basis, subspace_dim,
                                       coefficients, state, status[0],
                                       barrier_flags, epoch, thread_index,
                                       num_threads)
                if num_new == 0:
                    converged = True
                    break

            # Thick restart if adding the next block would overflow the basis:
            # replace the basis and its images with the top `num_restart` Ritz
            # vectors and their images, so the Rayleigh quotient matrix
            # becomes diagonal. Each thread only reads and writes its own
            # genes until the barrier.
            if subspace_dim + num_new > subspace_size:
                num_kept = min(num_restart, subspace_dim)
                multiply(basis, subspace_dim, eigenvectors, num_kept, spare,
                         False, thread_index, num_threads)
                for j in range(num_kept):
                    for gene in range(first_gene, last_gene):
                        basis[gene, j] = spare[gene, j]
                multiply(images, subspace_dim, eigenvectors, num_kept, spare,
                         False, thread_index, num_threads)
                for j in range(num_kept):
                    for gene in range(first_gene, last_gene):
                        images[gene, j] = spare[gene, j]
                if thread_index == 0:
                    for j in range(num_kept):
                        for i in range(num_kept):
                            rayleigh[i, j] = 0
                        rayleigh[j, j] = eigenvalues[j]
                subspace_dim = num_kept
                barrier(barrier_flags, num_threads, thread_index, epoch)
        if thread_index == 0:
            status[0].converged = converged

        # Get the top `num_PCs` Ritz vectors, i.e. the right singular vectors
        # of `scale(X)`, `V`, storing them in `spare`. Multiply them by `W` to
        # get the projection matrix `P = W @ V`, stored as 16-PC tiles, so
        # that `PCs = scale(X) @ V = C @ X @ P = X @ P - means @ P`. If there
        # are fewer than `num_PCs` genes with non-zero variance, the remaining
        # PCs are 0.
        if status[0].lapack_info == 0 and not status[0].interrupted:
            num_kept = min(num_PCs, subspace_dim)
            multiply(basis, subspace_dim, eigenvectors, num_kept, spare,
                     False, thread_index, num_threads)
            for tile in range(num_tiles):
                for gene in range(first_gene, last_gene):
                    offset = <unsigned long long> gene * 16
                    for col in range(16):
                        j = tile * 16 + col
                        projection[tile, offset + col] = \
                            inv_stddev[gene] * spare[gene, j] \
                            if j < num_kept else 0
            barrier(barrier_flags, num_threads, thread_index, epoch)
            if thread_index == 0:
                for tile in range(num_tiles):
                    for col in range(16):
                        projection_offsets[tile * 16 + col] = 0
                    for gene in range(num_genes):
                        offset = <unsigned long long> gene * 16
                        for col in range(16):
                            projection_offsets[tile * 16 + col] -= \
                                means[gene] * projection[tile, offset + col]
            barrier(barrier_flags, num_threads, thread_index, epoch)
            for block in range(first_block, last_block):
                project_block(data, indices, indptr, block_offsets[block],
                              block_offsets[block + 1], projection,
                              projection_offsets, rows, PCs)

    if status[0].lapack_info != 0:
        error_message = (
            f'LAPACK dsyevd() failed with error code {status[0].lapack_info} '
            f'during PCA')
        raise RuntimeError(error_message)
    return status[0].converged


def pca(list Xs,
        list column_maps,
        list rows_per_dataset,
        const unsigned num_genes,
        const unsigned num_PCs,
        const double tolerance,
        const unsigned max_iterations,
        const long long seed,
        const bint scale,
        const bint clip,
        const float max_value,
        const unsigned num_threads,
        float[:, ::1] PCs):
    # Copy the matrix to compute PCA across: for each dataset, the rows of `X`
    # in `rows_per_dataset` (or all rows, if `None`) and the columns with
    # `column_map[column] != -1` in `column_maps` (or all columns, if `None`),
    # with each column mapped to `column_map[column]`, stacked across
    # datasets. First count the non-zero elements in each row of the copy,
    # then copy them and run the block Krylov solver. When there are at most
    # 65,536 genes, use 16-bit column indices, which cuts the memory traffic
    # of each pass over the copy.
    cdef unsigned dataset_index, num_unfiltered_rows, num_blocks, \
        num_solver_threads, num_dataset_cells, dataset_num_threads, row, \
        num_datasets = len(Xs), num_cells = 0, row_offset = 0, \
        max_blocks = 1024, num_rows = PCs.shape[0], unfiltered_row_offset = 0
    cdef unsigned long long num_elements, num_data_elements
    cdef numa_vector[long_long_] indptr_buffer
    cdef numa_vector[float] data_buffer
    cdef numa_vector[unsigned_short_] compact_indices_buffer
    cdef numa_vector[unsigned] indices_buffer
    cdef uninitialized_vector[unsigned] block_offsets_buffer, rows_buffer
    cdef const unsigned[::1] dataset_rows, rows
    cdef long long[::1] indptr
    cdef unsigned[::1] block_offsets, stacked_rows, indices
    cdef float[::1] data
    cdef unsigned short[::1] compact_indices
    cdef SigintChecker checker

    for dataset_index in range(num_datasets):
        dataset_rows = rows_per_dataset[dataset_index]
        num_cells += Xs[dataset_index].shape[0] if dataset_rows is None else \
            dataset_rows.shape[0]
    indptr_buffer = numa_vector[long_long_](num_threads)
    indptr_buffer.resize(num_cells + 1)
    indptr = <long long[:num_cells + 1]> indptr_buffer.data()

    with SigintChecker() as checker:
        for dataset_index in range(num_datasets):
            X = Xs[dataset_index]
            dataset_rows = rows_per_dataset[dataset_index]
            num_unfiltered_rows = X.shape[0]
            count_subset(X.indices, column_maps[dataset_index], dataset_rows,
                         num_unfiltered_rows, row_offset, indptr, num_threads,
                         checker, X.format == 'csc',
                         **split_by_width(indptr=X.indptr))
            if checker.interrupted():
                break
            row_offset += num_unfiltered_rows if dataset_rows is None else \
                dataset_rows.shape[0]
    parallel_cumsum(indptr, num_threads)
    num_elements = indptr[num_cells]

    # Split cells into `num_blocks` blocks with about the same number of
    # non-zero elements each: up to 1024, so that the blocks can be divided
    # evenly among threads, but with about 64 non-zero elements per gene or
    # more, so that writing and summing each block's partial sums in
    # `multiply_by_covariance()` takes less memory traffic than reading its
    # part of `X`. The blocks don't depend on `num_threads`, and each gets its
    # own partial sums, which are always added up in the same order, so that
    # the PCs don't depend on `num_threads` either. Cap the solver's threads
    # at `num_blocks` so small datasets don't pay barrier overhead for idle
    # threads.
    num_blocks = min(num_elements / (64 * num_genes) + 1, max_blocks)
    block_offsets_buffer.resize(num_blocks + 1)
    block_offsets = <unsigned[:num_blocks + 1]> block_offsets_buffer.data()
    get_thread_offsets(indptr, &block_offsets[0], num_blocks)
    num_solver_threads = min(num_threads, num_blocks)

    # Get the row of `PCs` to store each cell's PCs in, across all datasets,
    # if any cells fail QC; the rows of cells failing QC are filled with `NaN`.
    if num_cells == num_rows:
        rows = None
    elif num_datasets == 1:
        rows = rows_per_dataset[0]
    else:
        rows_buffer.resize(num_cells)
        stacked_rows = <unsigned[:num_cells]> rows_buffer.data()
        row_offset = 0
        for dataset_index in range(num_datasets):
            dataset_rows = rows_per_dataset[dataset_index]
            num_dataset_cells = Xs[dataset_index].shape[0] \
                if dataset_rows is None else dataset_rows.shape[0]
            if num_dataset_cells > 0:
                dataset_num_threads = min(num_threads, num_dataset_cells)
                if dataset_rows is None:
                    for row in prange(num_dataset_cells, nogil=True,
                                      num_threads=dataset_num_threads):
                        stacked_rows[row_offset + row] = \
                            unfiltered_row_offset + row
                else:
                    for row in prange(num_dataset_cells, nogil=True,
                                      num_threads=dataset_num_threads):
                        stacked_rows[row_offset + row] = \
                            unfiltered_row_offset + dataset_rows[row]
            row_offset += num_dataset_cells
            unfiltered_row_offset += Xs[dataset_index].shape[0]
        rows = stacked_rows

    num_data_elements = num_elements if num_elements > 0 else 1
    data_buffer = numa_vector[float](num_solver_threads)
    data_buffer.resize(num_data_elements)
    data = <float[:num_data_elements]> data_buffer.data()
    if num_genes <= 65536:
        compact_indices_buffer = \
            numa_vector[unsigned_short_](num_solver_threads)
        compact_indices_buffer.resize(num_data_elements)
        compact_indices = <unsigned short[:num_data_elements]> \
            compact_indices_buffer.data()
        copy_subsets(Xs, column_maps, rows_per_dataset, indptr, block_offsets,
                     data, compact_indices, num_threads, num_solver_threads)
        return run_pca(data, compact_indices, indptr, block_offsets, rows,
                       num_genes, num_PCs, tolerance, max_iterations, seed,
                       scale, clip, max_value, num_solver_threads, PCs)
    else:
        indices_buffer = numa_vector[unsigned_](num_solver_threads)
        indices_buffer.resize(num_data_elements)
        indices = <unsigned[:num_data_elements]> indices_buffer.data()
        copy_subsets(Xs, column_maps, rows_per_dataset, indptr, block_offsets,
                     data, indices, num_threads, num_solver_threads)
        return run_pca(data, indices, indptr, block_offsets, rows, num_genes,
                       num_PCs, tolerance, max_iterations, seed, scale, clip,
                       max_value, num_solver_threads, PCs)
