# Functionality for shared-nearest neighbor graph construction

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.stdint cimport INT32_MAX
from libcpp.vector cimport vector
from .cyutils cimport sort
from .numa cimport numa_vector, uninitialized_vector
import numpy as np
from brisc.utils import numa_zeros


def snn(const unsigned[:, ::1] neighbors,
        const long long[::1] QCed_to_full_map,
        const long long total_num_cells,
        const unsigned min_shared_neighbors,
        str neighbors_key,
        unsigned num_threads):
    # Loosely based on the build_snn_graph function from
    # github.com/libscran/scran_graph_cluster

    cdef bint has_QC_column = QCed_to_full_map.shape[0] != 0
    cdef unsigned i, j, k, neighbor_index, thread_index, \
        num_unique_pruned_ks, num_shared, num_neighbors = neighbors.shape[1], \
        twice_num_neighbors_plus_one = \
        2 * (neighbors.shape[1] + 1)  # +1 for self-neighbors
    cdef unsigned long long num_reverse_neighbors, cumsum, count, start, end, \
        l, size, max_size, max_reverse_neighbors = 0, \
        num_cells = QCed_to_full_map.shape[0] if has_QC_column else \
            neighbors.shape[0], \
        reserve_size = (<unsigned long long> neighbors.shape[1] + 1) * \
            (neighbors.shape[1] + 1)
    cdef long long idx, nnz
    cdef numa_vector[unsigned] reverse_indices_buffer
    cdef numa_vector[unsigned long long] reverse_indptr_buffer
    cdef vector[unsigned] shared_neighbors
    cdef vector[uninitialized_vector[unsigned]] thread_shared_neighbors
    cdef unsigned* shared_neighbors_pointer
    cdef bint int32_indices
    cdef unsigned[::1] reverse_indices
    cdef int[::1] indices_int32, indptr_int32
    cdef long long[::1] indices_int64, indptr_int64
    cdef unsigned long long[::1] reverse_indptr
    cdef float[::1] data_view
    cdef str error_message

    # Build the "reverse" mapping: which cells have each cell as a neighbor.
    # Also check that all neighbor indices are in-range.

    reverse_indptr_buffer.resize(num_cells + 1)
    reverse_indptr = <unsigned long long[:num_cells + 1]> \
        reverse_indptr_buffer.data()
    # First pass: count reverse neighbors and validate indices.
    # `reverse_indptr` is used as a temporary workspace for counts.
    num_reverse_neighbors = 0
    for i in range(num_cells):
        for neighbor_index in range(num_neighbors):
            j = neighbors[i, neighbor_index]
            if j >= num_cells:
                error_message = (
                    f'some nearest-neighbor indices in '
                    f'obsm[{neighbors_key!r}] are >= the total number of '
                    f'cells, {num_cells:,}. This may happen if you subset '
                    f'this SingleCell dataset between neighbors() and '
                    f'shared_neighbors(); if so, make sure to run neighbors() '
                    f'after, not before, subsetting.')
                raise ValueError(error_message)
            elif j == i:
                error_message = (
                    f'some nearest-neighbor indices in '
                    f'obsm[{neighbors_key!r}] indicate that a cell is its own '
                    f'neighbor, i.e. obsm[{neighbors_key!r}][i, j] == i for '
                    f'some i and j. This may happen if you created '
                    f'obsm[{neighbors_key!r}] manually rather than following '
                    f'the recommended approach of running neighbors().')
                raise ValueError(error_message)
            reverse_indptr[j] += 1
            num_reverse_neighbors += 1
    # Cumsum `reverse_indptr`, shifting right by 1, to convert it from an array
    # of counts into a true indptr
    cumsum = 0
    for i in range(num_cells):
        count = reverse_indptr[i]
        reverse_indptr[i] = cumsum
        cumsum += count
        max_reverse_neighbors = max(max_reverse_neighbors, count)
    reverse_indptr[num_cells] = num_reverse_neighbors
    # Second pass: populate `reverse_indices`. For each edge (i, j), place `i`
    # at the current position pointed to by `reverse_indptr[j]`, then increment
    # that pointer.
    reverse_indices_buffer.resize(num_reverse_neighbors)
    reverse_indices = \
        <unsigned[:num_reverse_neighbors]> reverse_indices_buffer.data()
    for i in range(num_cells):
        for neighbor_index in range(num_neighbors):
            j = neighbors[i, neighbor_index]
            # Get the next available write position for cell j
            count = reverse_indptr[j]
            # Write cell i into that position
            reverse_indices[count] = i
            # Increment the write position for cell j
            reverse_indptr[j] += 1
    # Reset `reverse_indptr`.
    # The pointers in `reverse_indptr` now point to the end of each block.
    # Shift all the values (except the last) one to the right, so that they
    # point to the start of each block instead.
    i = num_cells
    while i > 0:
        reverse_indptr[i] = reverse_indptr[i - 1]
        i -= 1
    reverse_indptr[0] = 0

    PyErr_CheckSignals()

    # The main SNN graph calculation also involves two passes: first to
    # calculate the number of shared nearest neighbors each cell has so we can
    # allocate `data` and `indices`, second to fill in the graph. This requires
    # repeating the calculation of the shared-nearest neighbor graph weights,
    # but ultimately saves time by avoiding temporary memory allocations for
    # each cell.
    #
    # Rather than maintaining a num_cells-sized counter array for each thread,
    # we collect all shared-neighbor candidate indices (with duplicates) into
    # a small vector, sort it, and count consecutive runs. The vector size per
    # cell is bounded by ~(num_neighbors + 1)^2.

    # First pass: calculate each cell's number of shared nearest neighbors,
    # and their total across cells (`nnz`). Store the per-cell counts in an
    # int32 `indptr` (they always fit in int32); we'll take the cumsum later.
    num_threads = min(num_threads, num_cells)
    indptr = numa_zeros(total_num_cells + 1, dtype=np.int32,
                        num_threads=num_threads)
    indptr_int32 = indptr
    nnz = 0

    if not has_QC_column:
        if num_threads <= 1:
            shared_neighbors.reserve(reserve_size)
            for i in range(num_cells):
                # For this cell `i`, find all pairs of cells `j` and `k` where
                # `j` is a shared nearest neighbor of `i` and `k`. Do this by
                # looking up all neighbors (`j`) of this cell (`i`), then
                # looking up each of these neighbors' reverse neighbors (`k`).
                #
                # A twist: we want to include self-neighbors, but `neighbors`
                # does not include them. Handle self-neighbors in two ways:

                # 1) Perform an extra iteration of the outer loop (below) with
                #    `j = i`.
                start = reverse_indptr[i]
                end = reverse_indptr[i + 1]
                for l in range(start, end):
                    k = reverse_indices[l]
                    shared_neighbors.push_back(k)

                for neighbor_index in range(num_neighbors):  # outer loop
                    j = neighbors[i, neighbor_index]
                    # 2) Perform an extra iteration of the inner loop (below)
                    #    with `k = j`
                    shared_neighbors.push_back(j)

                    start = reverse_indptr[j]
                    end = reverse_indptr[j + 1]
                    for l in range(start, end):  # inner loop
                        k = reverse_indices[l]
                        # Skip the case where `i == k`, so that the output SNN
                        # graph does not include self-edges.
                        if i == k:
                            continue

                        shared_neighbors.push_back(k)

                # For each other cell `k`, if the SNN weight between `i` and `k`
                # exceeds `min_shared_neighbors`, the SNN graph will contain an
                # edge between `i` and `k`; it will not be pruned. Tally up how
                # many `k`s this is true for (`num_unique_pruned_ks`).
                sort(shared_neighbors.begin(), shared_neighbors.end())
                num_unique_pruned_ks = 0
                l = 0
                size = shared_neighbors.size()
                while l < size:
                    k = shared_neighbors[l]
                    num_shared = 1
                    l += 1
                    while l < size and shared_neighbors[l] == k:
                        num_shared += 1
                        l += 1
                    if num_shared >= min_shared_neighbors:
                        num_unique_pruned_ks += 1

                # Store the number of unique `k`s after pruning in
                # `indptr` (we will take the cumsum later)
                indptr_int32[i + 1] = num_unique_pruned_ks
                nnz += num_unique_pruned_ks

                # Clear the list of the unique `k`s, so it can be reused for
                # the next cell. Crucially, do not deallocate its memory when
                # clearing, to avoid allocating new memory for each cell.
                shared_neighbors.clear()
        else:
            # Same as the single-threaded version except that each thread
            # writes the candidates to its own fixed-size buffer in
            # `thread_shared_neighbors` instead of appending to
            # `shared_neighbors`.
            #
            # Each cell has at most `max_size` shared-neighbor candidates:
            # its reverse neighbors, plus each of its `num_neighbors`
            # neighbors and their reverse neighbors.
            # Allocate outside the parallel region, since allocating inside
            # would make each thread acquire the GIL
            max_size = (<unsigned long long> num_neighbors + 1) * \
                (max_reverse_neighbors + 1)
            thread_shared_neighbors.resize(num_threads)
            for thread_index in range(num_threads):
                thread_shared_neighbors[thread_index].resize(max_size)
            with nogil, parallel(num_threads=num_threads):
                thread_index = threadid()
                shared_neighbors_pointer = \
                    thread_shared_neighbors[thread_index].data()
                for i in prange(num_cells):
                    size = 0
                    start = reverse_indptr[i]
                    end = reverse_indptr[i + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        shared_neighbors_pointer[size] = k
                        size = size + 1
                    for neighbor_index in range(num_neighbors):
                        j = neighbors[i, neighbor_index]
                        shared_neighbors_pointer[size] = j
                        size = size + 1
                        start = reverse_indptr[j]
                        end = reverse_indptr[j + 1]
                        for l in range(start, end):
                            k = reverse_indices[l]
                            if i == k:
                                continue
                            shared_neighbors_pointer[size] = k
                            size = size + 1
                    sort(shared_neighbors_pointer,
                         shared_neighbors_pointer + size)
                    num_unique_pruned_ks = 0
                    l = 0
                    while l < size:
                        k = shared_neighbors_pointer[l]
                        num_shared = 1
                        l = l + 1
                        while l < size and shared_neighbors_pointer[l] == k:
                            num_shared = num_shared + 1
                            l = l + 1
                        if num_shared >= min_shared_neighbors:
                            num_unique_pruned_ks = num_unique_pruned_ks + 1
                    indptr_int32[i + 1] = num_unique_pruned_ks
                    nnz += num_unique_pruned_ks
    else:
        # Same as the version without a QC column, but store in
        # `indptr_int32[QCed_to_full_map[i] + 1]` instead of
        # `indptr_int32[i + 1]`. Cells failing QC remain 0 from `numa_zeros()`.
        if num_threads <= 1:
            shared_neighbors.reserve(reserve_size)
            for i in range(num_cells):
                start = reverse_indptr[i]
                end = reverse_indptr[i + 1]
                for l in range(start, end):
                    k = reverse_indices[l]
                    shared_neighbors.push_back(k)
                for neighbor_index in range(num_neighbors):
                    j = neighbors[i, neighbor_index]
                    shared_neighbors.push_back(j)
                    start = reverse_indptr[j]
                    end = reverse_indptr[j + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        if i == k:
                            continue
                        shared_neighbors.push_back(k)
                sort(shared_neighbors.begin(), shared_neighbors.end())
                num_unique_pruned_ks = 0
                l = 0
                size = shared_neighbors.size()
                while l < size:
                    k = shared_neighbors[l]
                    num_shared = 1
                    l += 1
                    while l < size and shared_neighbors[l] == k:
                        num_shared += 1
                        l += 1
                    if num_shared >= min_shared_neighbors:
                        num_unique_pruned_ks += 1
                indptr_int32[QCed_to_full_map[i] + 1] = num_unique_pruned_ks
                nnz += num_unique_pruned_ks
                shared_neighbors.clear()
        else:
            # Each cell has at most `max_size` shared-neighbor candidates:
            # its reverse neighbors, plus each of its `num_neighbors`
            # neighbors and their reverse neighbors.
            # Allocate outside the parallel region, since allocating inside
            # would make each thread acquire the GIL
            max_size = (<unsigned long long> num_neighbors + 1) * \
                (max_reverse_neighbors + 1)
            thread_shared_neighbors.resize(num_threads)
            for thread_index in range(num_threads):
                thread_shared_neighbors[thread_index].resize(max_size)
            with nogil, parallel(num_threads=num_threads):
                thread_index = threadid()
                shared_neighbors_pointer = \
                    thread_shared_neighbors[thread_index].data()
                for i in prange(num_cells):
                    size = 0
                    start = reverse_indptr[i]
                    end = reverse_indptr[i + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        shared_neighbors_pointer[size] = k
                        size = size + 1
                    for neighbor_index in range(num_neighbors):
                        j = neighbors[i, neighbor_index]
                        shared_neighbors_pointer[size] = j
                        size = size + 1
                        start = reverse_indptr[j]
                        end = reverse_indptr[j + 1]
                        for l in range(start, end):
                            k = reverse_indices[l]
                            if i == k:
                                continue
                            shared_neighbors_pointer[size] = k
                            size = size + 1
                    sort(shared_neighbors_pointer,
                         shared_neighbors_pointer + size)
                    num_unique_pruned_ks = 0
                    l = 0
                    while l < size:
                        k = shared_neighbors_pointer[l]
                        num_shared = 1
                        l = l + 1
                        while l < size and \
                                shared_neighbors_pointer[l] == k:
                            num_shared = num_shared + 1
                            l = l + 1
                        if num_shared >= min_shared_neighbors:
                            num_unique_pruned_ks = \
                                num_unique_pruned_ks + 1
                    indptr_int32[QCed_to_full_map[i] + 1] = \
                        num_unique_pruned_ks
                    nnz += num_unique_pruned_ks

    PyErr_CheckSignals()

    # Cumsum `indptr`: in place if `nnz` fits in int32, otherwise in a new
    # int64 `indptr`. Copy the counts into the int64 `indptr` in parallel
    # before taking the cumsum, so each thread first touches its own chunk and
    # its memory is spread across NUMA nodes.
    int32_indices = nnz <= INT32_MAX
    if int32_indices:
        for idx in range(2, total_num_cells + 1):
            indptr_int32[idx] += indptr_int32[idx - 1]
    else:
        indptr = numa_zeros(total_num_cells + 1, dtype=np.int64,
                            num_threads=num_threads)
        indptr_int64 = indptr
        if num_threads <= 1:
            for idx in range(total_num_cells + 1):
                indptr_int64[idx] = indptr_int32[idx]
        else:
            for idx in prange(total_num_cells + 1, nogil=True,
                              num_threads=num_threads):
                indptr_int64[idx] = indptr_int32[idx]
        for idx in range(2, total_num_cells + 1):
            indptr_int64[idx] += indptr_int64[idx - 1]

    # Allocate `indices` and `data` so that their length is the sum of the
    # numbers of unique `k`s across all cells
    if int32_indices:
        indices = numa_zeros(nnz, dtype=np.int32, num_threads=num_threads)
        indices_int32 = indices
    else:
        indices = numa_zeros(nnz, dtype=np.int64, num_threads=num_threads)
        indices_int64 = indices
    data = numa_zeros(nnz, dtype=np.float32, num_threads=num_threads)
    data_view = data

    # Second pass: populate the SNN graph. If `QC_column` was specified, map
    # each element of `indices` through `QCed_to_full_map` so the indices are
    # with respect to all cells, not just QCed cells. Similarly, use
    # `indptr[QCed_to_full_map[i]]` instead of `indptr[i]` when indexing
    # `indptr`.

    if not has_QC_column:
        if num_threads <= 1:
            for i in range(num_cells):
                # Gather unpruned shared nearest neighbors and their counts,
                # using identical logic to the first pass.
                start = reverse_indptr[i]
                end = reverse_indptr[i + 1]
                for l in range(start, end):
                    k = reverse_indices[l]
                    shared_neighbors.push_back(k)
                for neighbor_index in range(num_neighbors):
                    j = neighbors[i, neighbor_index]
                    shared_neighbors.push_back(j)
                    start = reverse_indptr[j]
                    end = reverse_indptr[j + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        if i == k:
                            continue
                        shared_neighbors.push_back(k)
                # Sort the unpruned shared nearest neighbors
                sort(shared_neighbors.begin(), shared_neighbors.end())
                # Iterate through the sorted shared nearest neighbors, prune,
                # calculate SNN weights, and write the SNN graph to the final
                # `indices` and `data` arrays. The SNN weight between `i` and
                # each `k` is the number of shared neighbors, divided by the
                # total number of unique cells in `i` and `k`'s neighbor lists
                # (which is twice the number of total neighbors, minus the
                # number of shared neighbors).
                count = indptr_int32[i] if int32_indices else indptr_int64[i]
                l = 0
                size = shared_neighbors.size()
                while l < size:
                    k = shared_neighbors[l]
                    num_shared = 1
                    l += 1
                    while l < size and shared_neighbors[l] == k:
                        num_shared += 1
                        l += 1
                    if num_shared >= min_shared_neighbors:
                        if int32_indices:
                            indices_int32[count] = k
                        else:
                            indices_int64[count] = k
                        data_view[count] = <float> num_shared / (
                            twice_num_neighbors_plus_one - num_shared)
                        count += 1

                # Clear `shared_neighbors` so it can be reused for the next
                # cell
                shared_neighbors.clear()
        else:
            with nogil, parallel(num_threads=num_threads):
                thread_index = threadid()
                shared_neighbors_pointer = \
                    thread_shared_neighbors[thread_index].data()
                for i in prange(num_cells):
                    size = 0
                    start = reverse_indptr[i]
                    end = reverse_indptr[i + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        shared_neighbors_pointer[size] = k
                        size = size + 1
                    for neighbor_index in range(num_neighbors):
                        j = neighbors[i, neighbor_index]
                        shared_neighbors_pointer[size] = j
                        size = size + 1
                        start = reverse_indptr[j]
                        end = reverse_indptr[j + 1]
                        for l in range(start, end):
                            k = reverse_indices[l]
                            if i == k:
                                continue
                            shared_neighbors_pointer[size] = k
                            size = size + 1
                    sort(shared_neighbors_pointer,
                         shared_neighbors_pointer + size)
                    count = (indptr_int32[i] if int32_indices
                             else indptr_int64[i])
                    l = 0
                    while l < size:
                        k = shared_neighbors_pointer[l]
                        num_shared = 1
                        l = l + 1
                        while l < size and \
                                shared_neighbors_pointer[l] == k:
                            num_shared = num_shared + 1
                            l = l + 1
                        if num_shared >= min_shared_neighbors:
                            if int32_indices:
                                indices_int32[count] = k
                            else:
                                indices_int64[count] = k
                            data_view[count] = <float> num_shared / (
                                twice_num_neighbors_plus_one - num_shared)
                            count = count + 1
    else:
        if num_threads <= 1:
            for i in range(num_cells):
                start = reverse_indptr[i]
                end = reverse_indptr[i + 1]
                for l in range(start, end):
                    k = reverse_indices[l]
                    shared_neighbors.push_back(k)
                for neighbor_index in range(num_neighbors):
                    j = neighbors[i, neighbor_index]
                    shared_neighbors.push_back(j)
                    start = reverse_indptr[j]
                    end = reverse_indptr[j + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        if i == k:
                            continue
                        shared_neighbors.push_back(k)
                sort(shared_neighbors.begin(), shared_neighbors.end())
                if int32_indices:
                    count = indptr_int32[QCed_to_full_map[i]]
                else:
                    count = indptr_int64[QCed_to_full_map[i]]
                l = 0
                size = shared_neighbors.size()
                while l < size:
                    k = shared_neighbors[l]
                    num_shared = 1
                    l += 1
                    while l < size and shared_neighbors[l] == k:
                        num_shared += 1
                        l += 1
                    if num_shared >= min_shared_neighbors:
                        if int32_indices:
                            indices_int32[count] = QCed_to_full_map[k]
                        else:
                            indices_int64[count] = QCed_to_full_map[k]
                        data_view[count] = <float> num_shared / (
                            twice_num_neighbors_plus_one - num_shared)
                        count += 1
                shared_neighbors.clear()
        else:
            with nogil, parallel(num_threads=num_threads):
                thread_index = threadid()
                shared_neighbors_pointer = \
                    thread_shared_neighbors[thread_index].data()
                for i in prange(num_cells):
                    size = 0
                    start = reverse_indptr[i]
                    end = reverse_indptr[i + 1]
                    for l in range(start, end):
                        k = reverse_indices[l]
                        shared_neighbors_pointer[size] = k
                        size = size + 1
                    for neighbor_index in range(num_neighbors):
                        j = neighbors[i, neighbor_index]
                        shared_neighbors_pointer[size] = j
                        size = size + 1
                        start = reverse_indptr[j]
                        end = reverse_indptr[j + 1]
                        for l in range(start, end):
                            k = reverse_indices[l]
                            if i == k:
                                continue
                            shared_neighbors_pointer[size] = k
                            size = size + 1
                    sort(shared_neighbors_pointer,
                         shared_neighbors_pointer + size)
                    if int32_indices:
                        count = indptr_int32[QCed_to_full_map[i]]
                    else:
                        count = indptr_int64[QCed_to_full_map[i]]
                    l = 0
                    while l < size:
                        k = shared_neighbors_pointer[l]
                        num_shared = 1
                        l = l + 1
                        while l < size and \
                                shared_neighbors_pointer[l] == k:
                            num_shared = num_shared + 1
                            l = l + 1
                        if num_shared >= min_shared_neighbors:
                            if int32_indices:
                                indices_int32[count] = QCed_to_full_map[k]
                            else:
                                indices_int64[count] = QCed_to_full_map[k]
                            data_view[count] = <float> num_shared / (
                                twice_num_neighbors_plus_one - num_shared)
                            count = count + 1

    return data, indices, indptr