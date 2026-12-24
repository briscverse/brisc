# Functionality for shared-nearest neighbor graph construction

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.stdint cimport INT32_MAX, UINT32_MAX
from libc.string cimport memcpy, memset
from libcpp.vector cimport vector
from .cyutils cimport atomic_or, sort
from .numa cimport numa_current_socket, numa_num_sockets, numa_vector, \
    uninitialized_vector
from .types cimport indptr_type, unsigned_, unsigned_index
import numpy as np
from .cyutils import numa_zeros


cdef struct Edge:
    unsigned first   # source cell index
    unsigned second  # neighbor cell index


cdef struct HashSlot:
    unsigned key
    unsigned short generation
    unsigned char count
    unsigned char padding  # explicit padding so each slot is 8 bytes


cdef inline unsigned map_add(
        HashSlot* table,
        unsigned mask,
        unsigned shift,
        unsigned short generation,
        unsigned threshold,
        unsigned candidate,
        uninitialized_vector[unsigned]& survivor_slots,
        unsigned num_survivors) noexcept nogil:
    # Open-addressing insert with Fibonacci hashing. Records the slot index
    # the first time `candidate`'s shared-neighbor count reaches `threshold`.
    #
    # Whether a slot is empty (i.e. from an earlier generation) is
    # unpredictable, so avoid branching on it: only branch on collisions, which
    # are rare, and otherwise always write all of the slot's fields.
    cdef HashSlot* slot
    cdef unsigned occupied_mask, count, \
        slot_index = (candidate * 2654435769U) >> shift
    while True:
        slot = table + slot_index
        occupied_mask = -<unsigned> (slot.generation == generation)
        if (slot.key ^ candidate) & occupied_mask:
            slot_index = (slot_index + 1) & mask
            continue
        count = (slot.count & occupied_mask) + 1
        slot.key = candidate
        slot.generation = generation
        slot.count = count
        if count == threshold:
            survivor_slots[num_survivors] = slot_index
            num_survivors += 1
        return num_survivors


cdef unsigned long long build_snn_chunks(
        const unsigned[:, ::1] neighbors,
        unsigned_index[::1] reverse_indptr,
        unsigned[::1] row_counts,
        vector[numa_vector[unsigned]]& chunk_indices,
        vector[numa_vector[unsigned char]]& chunk_num_shared,
        unsigned min_shared_neighbors,
        str neighbors_key,
        unsigned num_threads) except? 0:
    # Phase 1 & 2 of SNN construction: build the "reverse" mapping (which
    # cells have each cell as a neighbor), replicate it once per CPU socket on
    # multi-socket servers for faster access, and store each chunk's surviving
    # neighbor indices (`chunk_indices`) and unnormalized shared-neighbor
    # counts (`chunk_num_shared`) in intermediate buffers. Returns total `nnz`.
    cdef unsigned num_buckets, thread_index, start_cell, end_cell, \
        cell_index, neighbor_index, neighbor, bucket_index, socket, \
        num_chunks, chunk_index, target_capacity, log2_capacity, capacity, \
        mask, shift, num_survivors, candidate, degree, entry_index, count, \
        num_cells = row_counts.shape[0], num_neighbors = neighbors.shape[1], \
        threshold = max(min_shared_neighbors, 1U), bucket_shift = 0, \
        max_buckets = 1024, num_sockets = numa_num_sockets(), \
        max_hash_log2 = 16, max_hash_capacity = 1U << 16
    cdef unsigned short generation
    cdef bint invalid_neighbor = False, out_of_memory = False, \
        replicate = num_sockets > 1 and num_threads > 1
    cdef unsigned long long bucket_span, running_offset, bucket_count, \
        num_edge_pages, page_index, write_offset, num_local_cells, \
        start_edge, end_edge, edge_index, local_index, offset, \
        write_position, estimated_degree, start, end, initial_capacity, \
        self_start, self_end, num_candidates, reverse_index, reverse_start, \
        reverse_end, sort_size, old_size, packed_edge, \
        num_reverse_neighbors = <unsigned long long> num_cells * \
        num_neighbors, max_hash_candidates = 1ULL << 15, nnz = 0
    cdef Edge edge
    cdef unsigned char* edge_bytes
    cdef HashSlot* table
    cdef HashSlot* slot
    cdef unsigned_index* socket_reverse_indptr
    cdef unsigned* socket_reverse_indices
    cdef vector[unsigned long long] thread_bucket_counts_buffer, bucket_offsets
    cdef numa_vector[Edge] edge_buffer
    cdef numa_vector[unsigned] reverse_indices_buffer
    cdef numa_vector[unsigned_index] local_counts_buffer
    cdef vector[numa_vector[unsigned_index]] replica_indptrs
    cdef vector[numa_vector[unsigned]] replica_indices
    cdef vector[unsigned_index*] replica_indptr_pointers
    cdef vector[unsigned*] replica_indices_pointers
    cdef numa_vector[HashSlot] hash_tables
    cdef vector[unsigned short] thread_generations
    cdef vector[uninitialized_vector[unsigned]] thread_survivor_slots, \
        thread_sort_buffers
    cdef vector[uninitialized_vector[unsigned long long]] thread_survivors
    cdef unsigned long long[:, ::1] thread_bucket_counts
    cdef unsigned_index[:, ::1] local_counts

    # Phase 1: build the "reverse" mapping (which cells have each cell as a
    # neighbor) and check that all neighbor indices are in-range.
    #
    # Rather than updating a single global count array with atomics (which
    # causes heavy cache-line contention across many cores), group edges into
    # at most 1,024 buckets by their target cell's top bits so each bucket's
    # cell counts fit in CPU cache and can be counting-sorted lock-free.

    # Step 1: validate neighbor indices and count each thread's edges per
    # bucket
    while ((num_cells - 1) >> bucket_shift) >= max_buckets:
        bucket_shift += 1
    num_buckets = ((num_cells - 1) >> bucket_shift) + 1
    bucket_span = 1ULL << bucket_shift

    thread_bucket_counts_buffer.assign(
        <unsigned long long> num_threads * num_buckets, 0)
    thread_bucket_counts = <unsigned long long[:num_threads, :num_buckets]> \
        thread_bucket_counts_buffer.data()
    bucket_offsets.assign(num_buckets + 1, 0)

    with nogil:
        for thread_index in prange(num_threads, num_threads=num_threads):
            start_cell = <unsigned> (<unsigned long long> num_cells *
                                     thread_index // num_threads)
            end_cell = <unsigned> (<unsigned long long> num_cells *
                                   (thread_index + 1) // num_threads)
            for cell_index in range(start_cell, end_cell):
                for neighbor_index in range(num_neighbors):
                    neighbor = neighbors[cell_index, neighbor_index]
                    if neighbor >= num_cells or neighbor == cell_index:
                        atomic_or(invalid_neighbor, True)
                        break
                    thread_bucket_counts[thread_index,
                                         neighbor >> bucket_shift] += 1

        if not invalid_neighbor:
            # Prefix-sum per-thread bucket counts into flat write offsets in
            # `edge_buffer`
            running_offset = 0
            for bucket_index in range(num_buckets):
                bucket_offsets[bucket_index] = running_offset
                for thread_index in range(num_threads):
                    bucket_count = thread_bucket_counts[thread_index,
                                                        bucket_index]
                    thread_bucket_counts[thread_index, bucket_index] = \
                        running_offset
                    running_offset += bucket_count
            bucket_offsets[num_buckets] = running_offset

    if invalid_neighbor:
        # Deterministic serial scan to preserve exact original error precedence
        for cell_index in range(num_cells):
            for neighbor_index in range(num_neighbors):
                neighbor = neighbors[cell_index, neighbor_index]
                if neighbor >= num_cells:
                    raise ValueError(
                        f'some nearest-neighbor indices in '
                        f'obsm[{neighbors_key!r}] are >= the total number of '
                        f'cells, {num_cells:,}. This may happen if you subset '
                        f'this SingleCell dataset between neighbors() and '
                        f'shared_neighbors(); if so, make sure to run '
                        f'neighbors() after, not before, subsetting.')
                elif neighbor == cell_index:
                    raise ValueError(
                        f'some nearest-neighbor indices in '
                        f'obsm[{neighbors_key!r}] indicate that a cell is its '
                        f'own neighbor, i.e. obsm[{neighbors_key!r}][i, j] == '
                        f'i for some i and j. This may happen if you created '
                        f'obsm[{neighbors_key!r}] manually rather than '
                        f'following the recommended approach of running '
                        f'neighbors().')

    # Step 2: scatter (cell, neighbor) pairs into `edge_buffer`, then
    # counting-sort each bucket directly into `reverse_indptr` and
    # `reverse_indices_buffer`
    edge_buffer = numa_vector[Edge](num_threads)
    edge_buffer.resize(num_reverse_neighbors)
    reverse_indices_buffer = numa_vector[unsigned_](num_threads)
    reverse_indices_buffer.resize(num_reverse_neighbors)
    local_counts_buffer = numa_vector[unsigned_index](num_threads)
    local_counts_buffer.resize(<unsigned long long> num_threads * bucket_span)
    local_counts = <unsigned_index[:num_threads, :bucket_span]> \
        local_counts_buffer.data()

    with nogil:
        # Touch one byte per 4 KB page across threads so scattered writes
        # don't contend on page-fault locks
        edge_bytes = <unsigned char*> edge_buffer.data()
        num_edge_pages = (num_reverse_neighbors * sizeof(Edge) + 4095) >> 12
        for page_index in prange(num_edge_pages, num_threads=num_threads):
            edge_bytes[page_index << 12] = 0

        for thread_index in prange(num_threads, num_threads=num_threads):
            start_cell = <unsigned> (<unsigned long long> num_cells *
                                     thread_index // num_threads)
            end_cell = <unsigned> (<unsigned long long> num_cells *
                                   (thread_index + 1) // num_threads)
            for cell_index in range(start_cell, end_cell):
                for neighbor_index in range(num_neighbors):
                    neighbor = neighbors[cell_index, neighbor_index]
                    bucket_index = neighbor >> bucket_shift
                    write_offset = thread_bucket_counts[thread_index,
                                                        bucket_index]
                    edge_buffer[write_offset].first = cell_index
                    edge_buffer[write_offset].second = neighbor
                    thread_bucket_counts[thread_index, bucket_index] = \
                        write_offset + 1

        with parallel(num_threads=num_threads):
            thread_index = threadid()
            for bucket_index in prange(num_buckets):
                start_cell = <unsigned> ((<unsigned long long> bucket_index) <<
                                         bucket_shift)
                num_local_cells = min(
                    bucket_span, <unsigned long long> (num_cells - start_cell))
                start_edge = bucket_offsets[bucket_index]
                end_edge = bucket_offsets[bucket_index + 1]

                memset(&local_counts[thread_index, 0], 0,
                       num_local_cells * sizeof(reverse_indptr[0]))
                for edge_index in range(start_edge, end_edge):
                    local_index = edge_buffer[edge_index].second - start_cell
                    local_counts[thread_index, local_index] += 1

                offset = start_edge
                for local_index in range(num_local_cells):
                    bucket_count = local_counts[thread_index, local_index]
                    reverse_indptr[start_cell + local_index] = \
                        <unsigned_index> offset
                    local_counts[thread_index, local_index] = \
                        <unsigned_index> offset
                    offset = offset + bucket_count

                for edge_index in range(start_edge, end_edge):
                    edge = edge_buffer[edge_index]
                    local_index = edge.second - start_cell
                    write_position = local_counts[thread_index, local_index]
                    reverse_indices_buffer[write_position] = edge.first
                    local_counts[thread_index, local_index] = \
                        <unsigned_index> (write_position + 1)

        reverse_indptr[num_cells] = <unsigned_index> num_reverse_neighbors
        edge_buffer.clear()
        local_counts_buffer.clear()

    PyErr_CheckSignals()

    # Phase 2: the main SNN calculation. For each cell `i`, find all other
    # cells `k` that share at least `threshold` neighbors with `i` (counting
    # each cell as its own neighbor) and store the surviving neighbor indices
    # (`chunk_indices`) and unnormalized shared-neighbor counts
    # (`chunk_num_shared`) in intermediate `numa_vector` buffers. Using 4
    # chunks per thread lets `populate_csr()` release chunks as it fills the
    # final CSR arrays, so peak RAM stays close to the output size while
    # avoiding computing the graph twice.

    # On multi-socket servers, replicate the read-only reverse mapping once per
    # CPU socket (interleaved across that socket's NUMA nodes) for faster
    # access
    if replicate:
        replica_indptrs.resize(num_sockets)
        replica_indices.resize(num_sockets)
        for socket in range(num_sockets):
            replica_indptrs[socket] = numa_vector[unsigned_index](1, socket)
            replica_indptrs[socket].resize(num_cells + 1)
            replica_indices[socket] = numa_vector[unsigned_](1, socket)
            replica_indices[socket].resize(num_reverse_neighbors)
            replica_indptr_pointers.push_back(replica_indptrs[socket].data())
            replica_indices_pointers.push_back(replica_indices[socket].data())
    else:
        replica_indptr_pointers.push_back(&reverse_indptr[0])
        replica_indices_pointers.push_back(reverse_indices_buffer.data())

    num_chunks = <unsigned> min(4ULL * num_threads,
                                <unsigned long long> num_cells)
    # Reserve generous virtual capacity per chunk to avoid repeatedly resizing
    # and copying chunk buffers; untouched tail pages are not committed to
    # physical RAM on Linux
    estimated_degree = min(8ULL * num_neighbors,
                           <unsigned long long> num_cells)
    chunk_indices.resize(num_chunks)
    chunk_num_shared.resize(num_chunks)

    # Each thread gets a reusable L1-resident open-addressing hash table of up
    # to 65,536 8-byte slots (512 KB, zeroed by `numa_vector`). Incrementing a
    # 16-bit generation stamp clears the table in O(1) between cells without
    # `memset`, except once every 65,535 cells on wraparound.
    hash_tables = numa_vector[HashSlot](num_threads)
    hash_tables.resize(<unsigned long long> num_threads * max_hash_capacity)
    thread_generations.assign(num_threads, 0)
    thread_survivor_slots.resize(num_threads)
    thread_survivors.resize(num_threads)
    thread_sort_buffers.resize(num_threads)
    for thread_index in range(num_threads):
        thread_survivor_slots[thread_index].resize(max_hash_candidates)
        thread_survivors[thread_index].resize(max_hash_candidates)

    if replicate:
        for thread_index in prange(num_threads, nogil=True,
                                   num_threads=num_threads):
            start = (num_cells + 1ULL) * thread_index // num_threads
            end = (num_cells + 1ULL) * (thread_index + 1) // num_threads
            for socket in range(num_sockets):
                memcpy(replica_indptr_pointers[socket] + start,
                       &reverse_indptr[start],
                       (end - start) * sizeof(reverse_indptr[0]))
            start = num_reverse_neighbors * thread_index // num_threads
            end = num_reverse_neighbors * (thread_index + 1) // num_threads
            for socket in range(num_sockets):
                memcpy(replica_indices_pointers[socket] + start,
                       reverse_indices_buffer.data() + start,
                       (end - start) * sizeof(unsigned))
        reverse_indices_buffer.clear()

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        socket = numa_current_socket() if replicate else 0
        socket_reverse_indptr = replica_indptr_pointers[socket]
        socket_reverse_indices = replica_indices_pointers[socket]
        table = hash_tables.data() + \
            <unsigned long long> thread_index * max_hash_capacity

        for chunk_index in prange(num_chunks):
            if out_of_memory:
                continue
            generation = thread_generations[thread_index]
            start_cell = <unsigned> (<unsigned long long> num_cells *
                                     chunk_index // num_chunks)
            end_cell = <unsigned> (<unsigned long long> num_cells *
                                   (chunk_index + 1) // num_chunks)
            initial_capacity = \
                (end_cell - start_cell) * estimated_degree + 1024
            if not chunk_indices[chunk_index].try_reserve(initial_capacity) \
                    or not chunk_num_shared[chunk_index].try_reserve(
                        initial_capacity):
                atomic_or(out_of_memory, True)
                continue

            for cell_index in range(start_cell, end_cell):
                self_start = socket_reverse_indptr[cell_index]
                self_end = socket_reverse_indptr[cell_index + 1]
                num_candidates = self_end - self_start
                for neighbor_index in range(num_neighbors):
                    neighbor = neighbors[cell_index, neighbor_index]
                    num_candidates = num_candidates + \
                        socket_reverse_indptr[neighbor + 1] - \
                        socket_reverse_indptr[neighbor] + 1

                if num_candidates <= max_hash_candidates:
                    # Fast path: deduplicate candidates in the per-thread L1
                    # hash table and sort only the surviving edges
                    target_capacity = <unsigned> (num_candidates * 2)
                    log2_capacity = 6  # minimum capacity = 64
                    while (1U << log2_capacity) < target_capacity and \
                            log2_capacity < max_hash_log2:
                        log2_capacity = log2_capacity + 1
                    capacity = 1U << log2_capacity
                    mask = capacity - 1
                    shift = 32 - log2_capacity

                    generation = <unsigned short> (generation + 1)
                    if generation == 0:
                        memset(table, 0, max_hash_capacity * sizeof(HashSlot))
                        generation = 1

                    num_survivors = 0
                    # 1) Self-neighbor of `cell_index`: extra outer iteration
                    #    with `j = i`
                    for reverse_index in range(self_start, self_end):
                        num_survivors = map_add(
                            table, mask, shift, generation, threshold,
                            socket_reverse_indices[reverse_index],
                            thread_survivor_slots[thread_index], num_survivors)

                    # 2) Neighbors `j` of `cell_index`, including `k = j` as
                    #    its own neighbor
                    for neighbor_index in range(num_neighbors):
                        neighbor = neighbors[cell_index, neighbor_index]
                        num_survivors = map_add(
                            table, mask, shift, generation, threshold,
                            neighbor, thread_survivor_slots[thread_index],
                            num_survivors)
                        reverse_start = socket_reverse_indptr[neighbor]
                        reverse_end = socket_reverse_indptr[neighbor + 1]
                        for reverse_index in range(reverse_start, reverse_end):
                            num_survivors = map_add(
                                table, mask, shift, generation, threshold,
                                socket_reverse_indices[reverse_index],
                                thread_survivor_slots[thread_index],
                                num_survivors)

                    # `cell_index` was itself counted once per neighbor, which
                    # is faster than skipping it above, so skip it here
                    degree = 0
                    for entry_index in range(num_survivors):
                        slot = table + \
                            thread_survivor_slots[thread_index][entry_index]
                        if slot.key != cell_index:
                            thread_survivors[thread_index][degree] = \
                                (<unsigned long long> slot.key << 32) | \
                                slot.count
                            degree = degree + 1
                    sort(thread_survivors[thread_index].data(),
                         thread_survivors[thread_index].data() + degree)
                else:
                    # Fallback for "hub" cells with many neighbors-of-neighbors
                    if not thread_sort_buffers[thread_index].try_resize(
                            num_candidates) or \
                            not thread_survivors[thread_index].try_resize(
                                num_candidates):
                        atomic_or(out_of_memory, True)
                        break
                    sort_size = self_end - self_start
                    memcpy(thread_sort_buffers[thread_index].data(),
                           socket_reverse_indices + self_start,
                           sort_size * sizeof(unsigned))
                    for neighbor_index in range(num_neighbors):
                        neighbor = neighbors[cell_index, neighbor_index]
                        thread_sort_buffers[thread_index][sort_size] = neighbor
                        sort_size = sort_size + 1
                        reverse_start = socket_reverse_indptr[neighbor]
                        reverse_end = socket_reverse_indptr[neighbor + 1]
                        for reverse_index in range(reverse_start, reverse_end):
                            candidate = socket_reverse_indices[reverse_index]
                            if candidate == cell_index:
                                continue
                            thread_sort_buffers[thread_index][sort_size] = \
                                candidate
                            sort_size = sort_size + 1
                    sort(thread_sort_buffers[thread_index].data(),
                         thread_sort_buffers[thread_index].data() + sort_size)

                    degree = 0
                    reverse_index = 0
                    while reverse_index < sort_size:
                        candidate = \
                            thread_sort_buffers[thread_index][reverse_index]
                        count = 1
                        reverse_index = reverse_index + 1
                        while reverse_index < sort_size and \
                                thread_sort_buffers[thread_index][
                                    reverse_index] == candidate:
                            count = count + 1
                            reverse_index = reverse_index + 1
                        if count >= threshold:
                            thread_survivors[thread_index][degree] = \
                                (<unsigned long long> candidate << 32) | count
                            degree = degree + 1

                row_counts[cell_index] = degree
                nnz += degree
                if degree == 0:
                    continue

                old_size = chunk_indices[chunk_index].size()
                if not chunk_indices[chunk_index].try_resize(
                        old_size + degree) or \
                        not chunk_num_shared[chunk_index].try_resize(
                            old_size + degree):
                    atomic_or(out_of_memory, True)
                    break

                for entry_index in range(degree):
                    packed_edge = thread_survivors[thread_index][entry_index]
                    chunk_indices[chunk_index][old_size + entry_index] = \
                        <unsigned> (packed_edge >> 32)
                    chunk_num_shared[chunk_index][old_size + entry_index] = \
                        <unsigned char> packed_edge

            thread_generations[thread_index] = generation

    if out_of_memory:
        raise MemoryError()
    return nnz


cdef void populate_csr(
        indptr_type[::1] indptr,
        indptr_type[::1] indices,
        float[::1] data,
        const unsigned[::1] row_counts,
        const long long[::1] QCed_to_full_map,
        vector[numa_vector[unsigned]]& chunk_indices,
        vector[numa_vector[unsigned char]]& chunk_num_shared,
        unsigned num_neighbors,
        unsigned num_threads) except *:
    # Phase 3 of SNN construction: cumsum `indptr`, then copy each chunk's
    # neighbor indices and Jaccard weights into `indices` and `data` while
    # freeing intermediate chunk memory immediately
    cdef bint has_QC_column = QCed_to_full_map.shape[0] != 0
    cdef unsigned num_shared, cell_index, chunk_index, \
        num_cells = row_counts.shape[0], \
        num_chunks = <unsigned> chunk_indices.size(), \
        twice_num_neighbors_plus_one = 2 * (num_neighbors + 1)
    cdef long long full_cell_index, total_num_cells = indptr.shape[0] - 1
    cdef unsigned long long num_edges, first_cell, base_offset, entry_index
    cdef vector[float] weight_lut

    # Compute Jaccard weights in double to reduce rounding error
    weight_lut.resize(num_neighbors + 2)
    weight_lut[0] = <float> 0
    for num_shared in range(1, num_neighbors + 2):
        weight_lut[num_shared] = <float> (
            <double> num_shared / (twice_num_neighbors_plus_one - num_shared))

    with nogil:
        if not has_QC_column:
            for cell_index in prange(num_cells, num_threads=num_threads):
                indptr[cell_index + 1] = row_counts[cell_index]
        else:
            for cell_index in prange(num_cells, num_threads=num_threads):
                indptr[QCed_to_full_map[cell_index] + 1] = \
                    row_counts[cell_index]

        for full_cell_index in range(2, total_num_cells + 1):
            indptr[full_cell_index] += indptr[full_cell_index - 1]

        for chunk_index in prange(num_chunks, num_threads=num_threads):
            num_edges = chunk_indices[chunk_index].size()
            first_cell = <unsigned long long> num_cells * chunk_index // \
                num_chunks
            base_offset = indptr[QCed_to_full_map[first_cell]] \
                if has_QC_column else indptr[first_cell]
            if not has_QC_column:
                for entry_index in range(num_edges):
                    indices[base_offset + entry_index] = \
                        chunk_indices[chunk_index][entry_index]
                    data[base_offset + entry_index] = weight_lut[
                        chunk_num_shared[chunk_index][entry_index]]
            else:
                for entry_index in range(num_edges):
                    indices[base_offset + entry_index] = QCed_to_full_map[
                        chunk_indices[chunk_index][entry_index]]
                    data[base_offset + entry_index] = weight_lut[
                        chunk_num_shared[chunk_index][entry_index]]
            chunk_indices[chunk_index].clear()
            chunk_num_shared[chunk_index].clear()


def snn(const unsigned[:, ::1] neighbors,
        const long long[::1] QCed_to_full_map,
        const long long total_num_cells,
        const unsigned min_shared_neighbors,
        str neighbors_key,
        unsigned num_threads):
    # Loosely based on the build_snn_graph function from
    # github.com/libscran/scran_graph_cluster

    cdef unsigned num_cells = (QCed_to_full_map.shape[0]
                               if QCed_to_full_map.shape[0] != 0
                               else neighbors.shape[0]), \
        num_neighbors = neighbors.shape[1]
    cdef unsigned long long nnz, \
        num_reverse_neighbors = <unsigned long long> num_cells * num_neighbors
    cdef vector[numa_vector[unsigned]] chunk_indices
    cdef vector[numa_vector[unsigned char]] chunk_num_shared
    cdef unsigned[::1] reverse_indptr_uint32, row_counts_view
    cdef unsigned long long[::1] reverse_indptr_uint64
    cdef int[::1] indptr_int32, indices_int32
    cdef long long[::1] indptr_int64, indices_int64
    cdef float[::1] data_view

    num_threads = min(num_threads, num_cells)

    # Phase 1 & 2: build the reverse-neighbor mapping and store each chunk's
    # surviving neighbor indices (`chunk_indices`) and unnormalized
    # shared-neighbor counts (`chunk_num_shared`) in intermediate buffers
    row_counts_view = numa_zeros(num_cells, dtype=np.uint32,
                                 num_threads=num_threads)
    if num_reverse_neighbors <= UINT32_MAX:
        reverse_indptr_uint32 = numa_zeros(num_cells + 1, dtype=np.uint32,
                                           num_threads=num_threads)
        nnz = build_snn_chunks(neighbors, reverse_indptr_uint32,
                               row_counts_view, chunk_indices,
                               chunk_num_shared, min_shared_neighbors,
                               neighbors_key, num_threads)
        reverse_indptr_uint32 = None
    else:
        reverse_indptr_uint64 = numa_zeros(num_cells + 1, dtype=np.uint64,
                                           num_threads=num_threads)
        nnz = build_snn_chunks(neighbors, reverse_indptr_uint64,
                               row_counts_view, chunk_indices,
                               chunk_num_shared, min_shared_neighbors,
                               neighbors_key, num_threads)
        reverse_indptr_uint64 = None
    PyErr_CheckSignals()

    # Phase 3: allocate final CSR arrays with exact dtype and populate them.
    # `indices` always has the same dtype as `indptr`, so that the graph can be
    # used with SciPy and Scanpy regardless of its size.
    dtype = np.int32 if nnz <= <unsigned long long> INT32_MAX else np.int64
    indptr = numa_zeros(total_num_cells + 1, dtype=dtype,
                        num_threads=num_threads)
    indices = numa_zeros(nnz, dtype=dtype, num_threads=num_threads)
    data = numa_zeros(nnz, dtype=np.float32, num_threads=num_threads)
    data_view = data
    if dtype is np.int32:
        indptr_int32 = indptr
        indices_int32 = indices
        populate_csr(indptr_int32, indices_int32, data_view, row_counts_view,
                     QCed_to_full_map, chunk_indices, chunk_num_shared,
                     num_neighbors, num_threads)
    else:
        indptr_int64 = indptr
        indices_int64 = indices
        populate_csr(indptr_int64, indices_int64, data_view, row_counts_view,
                     QCed_to_full_map, chunk_indices, chunk_num_shared,
                     num_neighbors, num_threads)

    return data, indices, indptr
