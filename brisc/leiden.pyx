# Functionality for Leiden clustering

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.limits cimport UINT_MAX
from libc.math cimport frexp, ldexp, llround
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport PREFETCH, THREAD_STRIDE, SigintChecker, atomic_add, \
    atomic_capture_add, atomic_or, atomic_read, atomic_subtract, barrier, \
    count_trailing_zeros, fill, mix, noinline_void, randint, sort, srand
from .numa cimport numa_current_socket, numa_num_sockets, numa_vector, \
    uninitialized_vector
from .types cimport indices_type, indptr_type, long_long_, unsigned_, \
    unsigned_long_long_


cdef inline unsigned next_pow2_minus_1(unsigned x) noexcept nogil:
    x |= x >> 1
    x |= x >> 2
    x |= x >> 4
    x |= x >> 8
    x |= x >> 16
    return x


# Scratch space for tallying the total edge weight from a node (or a group of
# nodes) to each community it's connected to: an open-addressing hash table
# with linear probing, stored in three arrays. `keys[slot]` is the community in
# each slot (`UINT_MAX` for empty slots) and `weights[slot]` is its total edge
# weight (0 for empty slots); the number of slots is a power of 2. The first
# `num_entries` elements of `slots` list the occupied slots in order of first
# insertion, so iterating over them visits communities in the order a
# sequential scan over the node's edges first encounters them. This makes ties
# break the same way as in a scan over a dense array indexed by community, and
# makes clearing the table proportional to its occupancy.
#
# `map_grow()` and `map_add()` (along with `append_unsigned()`, `append_move()`
# and `append_edge()` below) allocate memory inside parallel regions. When a
# parallel region contains a call that can raise an exception, Cython makes
# every thread acquire the GIL at the start of the region, which costs
# milliseconds per region with hundreds of threads. So these functions are
# `noexcept`: if an allocation fails, they return `False` and the caller sets
# `out_of_memory` so that `MemoryError` can be raised once the parallel region
# is over.

cdef bint map_grow(vector[unsigned]& keys,
                   vector[double]& weights,
                   vector[unsigned]& slots,
                   const unsigned num_entries) noexcept nogil:
    # Double the number of slots, preserving the insertion order. Build the
    # bigger table separately, so the table is left as is if this runs out of
    # memory.
    cdef vector[unsigned] grown_keys, grown_slots
    cdef vector[double] grown_weights
    cdef unsigned entry_index, old_slot, key, slot, \
        grown_size = 2 * keys.size(), grown_mask = grown_size - 1, \
        grown_shift = 32 - count_trailing_zeros(grown_size)
    grown_keys.assign(grown_size, UINT_MAX)
    grown_weights.resize(grown_size)
    grown_slots.resize(keys.size())
    for entry_index in range(num_entries):
        old_slot = slots[entry_index]
        key = keys[old_slot]
        slot = (key * 2654435769U) >> grown_shift
        while grown_keys[slot] != UINT_MAX:
            slot = (slot + 1) & grown_mask
        grown_keys[slot] = key
        grown_weights[slot] = weights[old_slot]
        grown_slots[entry_index] = slot
    keys.swap(grown_keys)
    weights.swap(grown_weights)
    slots.swap(grown_slots)
    return True


cdef inline bint map_add(vector[unsigned]& keys,
                         vector[double]& weights,
                         vector[unsigned]& slots,
                         unsigned& num_entries,
                         unsigned& map_mask,
                         unsigned& map_shift,
                         const unsigned key,
                         const double weight) noexcept nogil:
    # Add `weight` to the total edge weight for `key` using Fibonacci hashing
    # (`(key * 2^32 / phi) >> map_shift`). Returns `False` on allocation
    # failure.
    #
    # Whether `key` is already present is unpredictable, so avoid branching on
    # it: only branch on collisions, which are rare, and otherwise always write
    # the slot, only incrementing `num_entries` if it was empty.
    cdef unsigned slot
    # Keep the load factor at most 1/2
    if 2 * (num_entries + 1) > map_mask + 1:
        if not map_grow(keys, weights, slots, num_entries):
            return False
        map_mask = keys.size() - 1
        map_shift = 32 - count_trailing_zeros(keys.size())
    slot = (key * 2654435769U) >> map_shift
    while (keys[slot] ^ key) & -<unsigned> (keys[slot] != UINT_MAX):
        slot = (slot + 1) & map_mask
    slots[num_entries] = slot
    num_entries += keys[slot] == UINT_MAX
    keys[slot] = key
    weights[slot] += weight
    return True


cdef inline void map_clear(vector[unsigned]& keys,
                           vector[double]& weights,
                           vector[unsigned]& slots,
                           unsigned& num_entries) noexcept nogil:
    cdef unsigned entry_index
    for entry_index in range(num_entries):
        keys[slots[entry_index]] = UINT_MAX
        weights[slots[entry_index]] = 0
    num_entries = 0


cdef inline double aggregate_community_edges(
        const float* data,
        const indices_type* indices,
        const indptr_type* indptr,
        const unsigned leiden_iteration,
        const unsigned[::1] refined_communities,
        const unsigned[::1] group_members,
        const unsigned group_start,
        const unsigned group_end,
        const unsigned community,
        vector[unsigned]& map_keys,
        vector[double]& map_weights,
        vector[unsigned]& map_slots,
        unsigned& num_entries) noexcept nogil:
    # Sum all outgoing edges of `community`'s constituent nodes into
    # `(map_keys, map_weights, map_slots)` (in order of first encounter) and
    # return the halved self-edge weight (or `-1` on allocation failure)
    cdef unsigned k, future_i, i, other_community, \
        map_mask = map_keys.size() - 1, \
        map_shift = 32 - count_trailing_zeros(map_keys.size())
    cdef indptr_type start_index, end_index, j
    cdef double self_weight = 0
    cdef bint out_of_memory = False
    for k in range(group_start, group_end):
        # Prefetch the start of the node's row eight nodes ahead, and its row
        # four nodes ahead. Two nodes ahead, prefetch the refined communities
        # of its first 16 neighbors, which the prefetching in the loop over its
        # edges below doesn't cover.
        if k + 8 < group_end:
            PREFETCH(&indptr[group_members[k + 8]])
        if k + 4 < group_end:
            future_i = group_members[k + 4]
            PREFETCH(&indices[indptr[future_i]])
            PREFETCH(&data[indptr[future_i]])
        if k + 2 < group_end:
            future_i = group_members[k + 2]
            for j in range(indptr[future_i],
                           indptr[future_i] + min(
                               indptr[future_i + 1] - indptr[future_i], 16)):
                PREFETCH(&refined_communities[indices[j]])
        i = group_members[k]
        start_index = indptr[i]
        end_index = indptr[i + 1]
        # The self-loop, if there is one, is the first entry of the row. Add it
        # twice to cancel the halving below, which is there to undo the
        # double-counting of symmetric edges and shouldn't apply to a
        # self-loop.
        if leiden_iteration and start_index != end_index and \
                <unsigned> indices[start_index] == i:
            self_weight += 2 * <double> data[start_index]
            start_index += 1
        for j in range(start_index, end_index):
            if j < end_index - 16:
                PREFETCH(&refined_communities[indices[j + 16]])
            other_community = refined_communities[indices[j]]
            if other_community == community:
                self_weight += <double> data[j]
            elif not map_add(map_keys, map_weights, map_slots, num_entries,
                             map_mask, map_shift, other_community,
                             <double> data[j]):
                out_of_memory = True
    # Halve the intra-community edges, which will become self-edges in the
    # supergraph (undoing the double-counting of symmetric edges i -> j and
    # j -> i)
    return -1 if out_of_memory else self_weight * 0.5


cdef inline void count_communities_chunk(
        const unsigned[::1] final_communities_row,
        unsigned[::1] pre_merge_communities,
        unsigned[::1] community_sizes,
        const unsigned long long start,
        const unsigned long long end) noexcept nogil:
    # Copy pre-merge labels and accumulate cluster sizes using a stack-local
    # 256-entry direct-mapped cache to avoid atomic contention on large
    # clusters
    cdef unsigned local_keys[256]
    cdef unsigned local_counts[256]
    cdef unsigned k, community, slot
    cdef unsigned long long i
    for k in range(256):
        local_keys[k] = UINT_MAX
        local_counts[k] = 0
    for i in range(start, end):
        community = final_communities_row[i]
        pre_merge_communities[i] = community
        slot = (community * 2654435769U) >> 24
        if local_keys[slot] == community:
            local_counts[slot] += 1
        else:
            if local_keys[slot] != UINT_MAX:
                atomic_add(community_sizes[local_keys[slot]],
                           local_counts[slot])
            local_keys[slot] = community
            local_counts[slot] = 1
    for k in range(256):
        if local_keys[k] != UINT_MAX:
            atomic_add(community_sizes[local_keys[k]], local_counts[k])


cdef tuple finalize_clusters(unsigned[::1] final_communities_row,
                             const unsigned[:, ::1] neighbors,
                             unsigned[::1] pre_merge_communities,
                             unsigned[::1] community_sizes,
                             unsigned[::1] original_to_contiguous,
                             unsigned[::1] num_final_communities,
                             const unsigned resolution_index,
                             const float resolution,
                             const unsigned min_cluster_size,
                             const unsigned num_threads):
    # Count cluster sizes, relabel clusters of size `>= min_cluster_size` to
    # contiguous integers, and reassign cells in smaller clusters to their
    # first valid nearest neighbor in a large-enough cluster. Keeping pre-merge
    # labels in `pre_merge_communities` while writing merged labels to
    # `final_communities_row` avoids cell-order dependence.
    cdef unsigned i, community, k, neighbor, other_community, found, \
        thread_index, num_final = 0, num_errors = 0, \
        num_neighbors = neighbors.shape[1]
    cdef unsigned long long start, end, \
        num_cells = final_communities_row.shape[0]
    cdef str error_message

    if num_threads == 1:
        for i in range(num_cells):
            community_sizes[i] = 0
        for i in range(num_cells):
            community = final_communities_row[i]
            pre_merge_communities[i] = community
            community_sizes[community] += 1
    else:
        for i in prange(num_cells, nogil=True, num_threads=num_threads):
            community_sizes[i] = 0
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start = num_cells * thread_index / num_threads
            end = num_cells * (thread_index + 1) / num_threads
            count_communities_chunk(
                final_communities_row, pre_merge_communities, community_sizes,
                start, end)

    for community in range(num_cells):
        if community_sizes[community] >= min_cluster_size:
            original_to_contiguous[community] = num_final
            num_final += 1
    num_final_communities[resolution_index] = num_final

    for i in prange(num_cells, nogil=True, num_threads=num_threads):
        community = pre_merge_communities[i]
        if community_sizes[community] < min_cluster_size:
            found = 0
            for k in range(num_neighbors):
                neighbor = neighbors[i, k]
                if neighbor >= num_cells or neighbor == i:
                    break
                other_community = pre_merge_communities[neighbor]
                if community_sizes[other_community] >= min_cluster_size:
                    final_communities_row[i] = \
                        original_to_contiguous[other_community]
                    found = 1
                    break
            if not found:
                num_errors += 1
        else:
            final_communities_row[i] = original_to_contiguous[community]

    if num_errors:
        # Find the first offending cell, to report the same error as a
        # sequential scan would
        for i in range(num_cells):
            community = pre_merge_communities[i]
            if community_sizes[community] >= min_cluster_size:
                continue
            for neighbor in neighbors[i]:
                if neighbor >= num_cells:
                    return True, False
                elif neighbor == i:
                    return False, True
                other_community = pre_merge_communities[neighbor]
                if community_sizes[other_community] >= min_cluster_size:
                    break
            else:
                error_message = (
                    f'cell {i} and all of its {num_neighbors:,} nearest '
                    f'neighbors are in clusters smaller than min_cluster_size '
                    f'({min_cluster_size:,}), so it cannot be assigned a '
                    f'cluster label; consider decreasing min_cluster_size')
                if resolution > <float> 1:
                    error_message += ' and/or resolution'
                raise ValueError(error_message)
    return False, False


cdef tuple leiden_serial(const float[::1] data,
                         const indices_type[::1] indices,
                         const indptr_type[::1] indptr,
                         const unsigned[:, ::1] neighbors,
                         unsigned[:, ::1] final_communities,
                         const float[::1] resolutions,
                         unsigned[::1] num_final_communities,
                         const unsigned min_cluster_size,
                         const long long seed,
                         const bint verbose):
    # Serial Leiden clustering (`num_threads == 1` and `match_parallel=False`).
    # Faster than the parallel algorithm on a single thread.
    #
    # Note: this code extensively exploits the fact that the number of nodes,
    # edges, communities etc. gets smaller on each iteration. This lets us
    # preallocate everything once and only use a fraction of what we've
    # allocated on subsequent iterations.
    #
    # Note: Leiden expects the input graph to not have self-edges, and our SNN
    # graph created by `shared_neighbors()` excludes them. However, in the
    # aggregated graph, self-edges are important for Leiden.
    #
    # Note: community labels are always the index of some cell, i.e. in
    # `[0, num_cells)`, even after aggregation, so arrays indexed by community
    # have `num_cells` elements.

    cdef unsigned i, resolution_index, leiden_iteration, k, queue_head, \
        queue_tail, future_i, community, other, other_community, \
        new_community, map_mask, map_shift, unrefined_community, entry_index, \
        slot, num_refined_communities, root, num_entries = 0, \
        num_resolutions = resolutions.shape[0], \
        queue_size_minus_1 = next_pow2_minus_1(indptr.shape[0] - 1)
    cdef unsigned long long state, num_nodes, word_index, bit_index, \
        num_edges, edges_written, num_cells = indptr.shape[0] - 1
    cdef indptr_type j, start_index, end_index
    cdef float resolution
    cdef double weighted_degree, scaled_resolution, community_weight, \
        node_to_community_weight, scaled_resolution_times_weighted_degree, \
        base_delta, best_delta_objective, other_node_to_community_weight, \
        delta_objective, total_weighted_degree = 0
    cdef bint any_moved, too_large, self_neighbors, out_of_memory = False
    cdef str error_message
    cdef SigintChecker checker

    cdef numa_vector[double] \
        original_weighted_degrees_buffer = numa_vector[double](1), \
        weighted_degrees_buffer = numa_vector[double](1), \
        community_weights_buffer = numa_vector[double](1), \
        refined_community_weights_buffer = numa_vector[double](1)
    cdef numa_vector[unsigned_] \
        communities_buffer = numa_vector[unsigned_](1), \
        refined_communities_buffer = numa_vector[unsigned_](1), \
        group_offsets_buffer = numa_vector[unsigned_](1), \
        group_members_buffer = numa_vector[unsigned_](1), \
        contiguous_buffer = numa_vector[unsigned_](1), \
        queue_buffer = numa_vector[unsigned_](1)
    cdef numa_vector[unsigned_long_long_] bitset_buffer = \
        numa_vector[unsigned_long_long_](1)
    cdef numa_vector[float] \
        data_buffer = numa_vector[float](1), \
        data_buffer_alt = numa_vector[float](1)
    cdef numa_vector[indices_type] \
        indices_buffer = numa_vector[indices_type](1), \
        indices_buffer_alt = numa_vector[indices_type](1)
    cdef numa_vector[indptr_type] \
        indptr_buffer = numa_vector[indptr_type](1), \
        indptr_buffer_alt = numa_vector[indptr_type](1)
    cdef vector[unsigned] map_keys, map_slots
    cdef vector[double] map_weights

    original_weighted_degrees_buffer.resize(num_cells)
    weighted_degrees_buffer.resize(num_cells)
    community_weights_buffer.resize(num_cells)
    refined_community_weights_buffer.resize(num_cells)
    communities_buffer.resize(num_cells)
    group_offsets_buffer.resize(num_cells + 1)
    group_members_buffer.resize(num_cells)
    contiguous_buffer.resize(num_cells)
    queue_buffer.resize(queue_size_minus_1 + 1)
    bitset_buffer.resize((num_cells + 63) / 64)
    map_keys.assign(1024, UINT_MAX)
    map_weights.resize(1024)
    map_slots.resize(512)

    # Share memory between arrays used in mutually exclusive phases:
    # - `contiguous` (refinement) and `community_sizes` (final merge)
    # - `group_offsets` (aggregation) and `original_to_contiguous` (final
    #   merge)
    # - `refined_community_weights` (refinement) and
    #   `node_to_community_weights` (move phase)
    cdef double[::1] \
        original_weighted_degrees = \
            <double[:num_cells]> original_weighted_degrees_buffer.data(), \
        weighted_degrees = \
            <double[:num_cells]> weighted_degrees_buffer.data(), \
        community_weights = \
            <double[:num_cells]> community_weights_buffer.data(), \
        refined_community_weights = \
            <double[:num_cells]> refined_community_weights_buffer.data(), \
        node_to_community_weights = refined_community_weights
    cdef unsigned[::1] final_communities_row, refined_communities, \
        communities = <unsigned[:num_cells]> communities_buffer.data(), \
        group_offsets = <unsigned[:num_cells + 1]> \
            group_offsets_buffer.data(), \
        group_members = <unsigned[:num_cells]> group_members_buffer.data(), \
        contiguous = <unsigned[:num_cells]> contiguous_buffer.data(), \
        queue = <unsigned[:queue_size_minus_1 + 1]> queue_buffer.data()
    cdef unsigned long long[::1] bitset = \
        <unsigned long long[:(num_cells + 63) / 64]> bitset_buffer.data()
    cdef const float[::1] current_data
    cdef const indices_type[::1] current_indices
    cdef const indptr_type[::1] current_indptr
    cdef float[::1] next_data
    cdef indices_type[::1] next_indices
    cdef indptr_type[::1] next_indptr

    # Get the weighted degree (total edge weight) of each cell in the SNN
    # graph, and `2m`, twice the total edge weight. Since the graph is
    # symmetric, `2m` is simply the sum of the weighted degrees: we
    # deliberately double-count i -> j and j -> i even though they are the same
    # edge. Note that the total edge weight remains constant across Leiden
    # iterations, since aggregation is just a matter of summing the edges.
    for i in range(num_cells):
        weighted_degree = 0
        for j in range(indptr[i], indptr[i + 1]):
            weighted_degree += <double> data[j]
        original_weighted_degrees[i] = weighted_degree
        total_weighted_degree += weighted_degree

    for resolution_index in range(num_resolutions):
        resolution = resolutions[resolution_index]
        if verbose and num_resolutions > 1:
            print(f'\nClustering at resolution = {resolution:g}:')
        scaled_resolution = resolution / total_weighted_degree
        state = srand(seed)

        # For the first Leiden iteration, `refined_communities` points to
        # `final_communities_row`, and on subsequent iterations it switches to
        # `refined_communities_buffer` so `final_communities_row` tracks each
        # cell's refined community while `refined_communities` tracks each
        # supernode's refined community.
        final_communities_row = final_communities[resolution_index]
        refined_communities = final_communities_row
        communities = <unsigned[:num_cells]> communities_buffer.data()
        group_members = <unsigned[:num_cells]> group_members_buffer.data()
        current_data = data
        current_indices = indices
        current_indptr = indptr

        # Initialize each cell as its own community; `community_weights` stays
        # valid across iterations because each supernode starts off in its
        # refined community's unrefined community
        for i in range(num_cells):
            weighted_degrees[i] = original_weighted_degrees[i]
            community_weights[i] = original_weighted_degrees[i]
            communities[i] = i

        leiden_iteration = 0
        num_nodes = num_cells
        while True:
            # 1) Move phase:
            #    Starting from each node as its own community (on the first
            #    iteration), or the previous iteration's clustering (on
            #    subsequent iterations), greedily move nodes from one community
            #    to another to maximize the objective, until no more nodes can
            #    be moved.
            if verbose:
                print(f'Leiden iteration {leiden_iteration:,}, move phase: '
                      f'{num_nodes:,} nodes')

            # Zero `node_to_community_weights`, which is indexed by community
            # (so it needs all `num_cells` elements) and shares memory with
            # `refined_community_weights`. The loops below keep it zeroed
            # between nodes.
            for i in range(num_cells):
                node_to_community_weights[i] = 0

            # Fill the queue with every node, in random order, via the
            # "inside-out" variant of the Fisher-Yates shuffle (the
            # uninitialized variable is intentional!), and mark every node as
            # queued in the bitset
            for k in range(num_nodes):
                i = randint(k + 1, &state)
                queue[k] = queue[i]
                queue[i] = k
            for k in range((num_nodes + 63) / 64):
                bitset[k] = ~0ULL
            queue_head = 0
            queue_tail = num_nodes
            any_moved = False

            # Keep moving nodes until the queue is empty and all nodes are
            # locally optimal
            while queue_head != queue_tail:
                # Nodes are visited in random order, so hardware prefetchers
                # may not predict it. Instead, manually request the node's
                # `indptr` entry 24 nodes beforehand; by 16 nodes beforehand it
                # should be available, so request the node's row of `indices`
                # and `data`, as well as its own community; by 8 nodes
                # beforehand those should be available, so request
                # `communities` at the first 16 of those indices (the
                # prefetching in the loop over the node's edges below covers
                # the rest), as well as the node's own weighted degree and
                # community weight.
                if queue_head + 24 < queue_tail:
                    PREFETCH(&current_indptr[queue[
                        (queue_head + 24) & queue_size_minus_1]])
                if queue_head + 16 < queue_tail:
                    PREFETCH(&current_indices[current_indptr[queue[
                        (queue_head + 16) & queue_size_minus_1]]])
                    PREFETCH(&current_data[current_indptr[queue[
                        (queue_head + 16) & queue_size_minus_1]]])
                    PREFETCH(&communities[queue[
                        (queue_head + 16) & queue_size_minus_1]])
                if queue_head + 8 < queue_tail:
                    future_i = queue[(queue_head + 8) & queue_size_minus_1]
                    for j in range(current_indptr[future_i],
                                   current_indptr[future_i] + min(
                                       current_indptr[future_i + 1] -
                                       current_indptr[future_i], 16)):
                        PREFETCH(&communities[current_indices[j]])
                    PREFETCH(&weighted_degrees[future_i])
                    PREFETCH(&community_weights[communities[future_i]])

                # Pop a node from the queue
                i = queue[queue_head & queue_size_minus_1]
                word_index = i >> 6
                bit_index = i & 63
                bitset[word_index] &= ~(1LL << bit_index)
                queue_head += 1

                community = communities[i]
                weighted_degree = weighted_degrees[i]
                community_weight = community_weights[community]

                # Tabulate `node_to_community_weights`, the total edge weight
                # connecting this node to each community it's connected to.
                # Store the value for the node's own community separately, in
                # `node_to_community_weight`. From iteration 1 onwards the
                # graph has self-loops, and the aggregation phase writes each
                # node's self-loop first in its row, so it sits at
                # `current_indptr[i]` whenever it exists; skip it if it does.
                start_index = current_indptr[i]
                end_index = current_indptr[i + 1]
                if leiden_iteration and start_index != end_index and \
                        <unsigned> current_indices[start_index] == i:
                    start_index += 1
                j = start_index
                while j < end_index - 16:
                    PREFETCH(&communities[current_indices[j + 16]])
                    other = current_indices[j]
                    other_community = communities[other]
                    node_to_community_weights[other_community] += \
                        <double> current_data[j]
                    PREFETCH(&community_weights[other_community])
                    j += 1
                while j < end_index:
                    other = current_indices[j]
                    other_community = communities[other]
                    node_to_community_weights[other_community] += \
                        <double> current_data[j]
                    PREFETCH(&community_weights[other_community])
                    j += 1
                node_to_community_weight = node_to_community_weights[community]
                node_to_community_weights[community] = 0

                # Find `new_community`, the community that would lead to the
                # largest positive change in the objective (`delta_objective`)
                # if we moved this node to it, resetting
                # `node_to_community_weights` for the next node. Loop-hoisting
                # optimization: initialize `best_delta_objective` to
                # `base_delta` instead of 0, to avoid subtracting `base_delta`
                # from `delta_objective` within the loop.
                # Whether a community was already visited (and so has a weight
                # of 0) is unpredictable, so avoid branching on it: a repeat
                # visit's `delta_objective` is always lower than the first's,
                # so it can never be selected.
                scaled_resolution_times_weighted_degree = \
                    scaled_resolution * weighted_degree
                base_delta = node_to_community_weight + \
                    scaled_resolution_times_weighted_degree * \
                    (weighted_degree - community_weight)
                best_delta_objective = base_delta
                for j in range(start_index, end_index):
                    other = current_indices[j]
                    other_community = communities[other]
                    other_node_to_community_weight = \
                        node_to_community_weights[other_community]
                    node_to_community_weights[other_community] = 0
                    delta_objective = other_node_to_community_weight - \
                        scaled_resolution_times_weighted_degree * \
                        community_weights[other_community]
                    if delta_objective > best_delta_objective:
                        best_delta_objective = delta_objective
                        new_community = other_community

                # If a move increases the objective, move the node, update
                # community weights, and enqueue neighbors outside its new
                # community
                if best_delta_objective > base_delta:
                    any_moved = True
                    communities[i] = new_community
                    community_weights[new_community] += weighted_degree
                    community_weights[community] -= weighted_degree
                    for j in range(start_index, end_index):
                        other = current_indices[j]
                        other_community = communities[other]
                        if other_community != new_community:
                            word_index = other >> 6
                            bit_index = other & 63
                            if not bitset[word_index] & 1LL << bit_index:
                                bitset[word_index] |= 1LL << bit_index
                                queue[queue_tail & queue_size_minus_1] = other
                                queue_tail += 1

                # Check for KeyboardInterrupts
                if queue_head % 65536 == 65535:
                    PyErr_CheckSignals()

            # If no nodes moved during this Leiden iteration's move phase, we
            # have globally converged
            if not any_moved:
                if leiden_iteration == 0:
                    error_message = \
                        'every cell ended up in a cluster by itself'
                    if resolution > <float> 1:
                        error_message += '; consider decreasing resolution'
                    raise ValueError(error_message)
                for i in range(num_cells):
                    final_communities_row[i] = \
                        communities[final_communities_row[i]]
                too_large, self_neighbors = finalize_clusters(
                    final_communities_row, neighbors, refined_communities,
                    contiguous, group_offsets, num_final_communities,
                    resolution_index, resolution, min_cluster_size, 1)
                if too_large or self_neighbors:
                    return too_large, self_neighbors
                break

            # 2) Refinement phase:
            #    Refine the communities found in the move phase by allowing
            #    them to be broken up into smaller communities. This avoids
            #    disconnected communities and helps avoid poorly connected
            #    communities. Visit each node in order, moving it if it is
            #    alone in its refined community and moving it to another
            #    refined community in the same unrefined community increases
            #    the objective. Restricting moves to singleton refined
            #    communities guarantees the resulting refined communities
            #    cannot become disconnected, since a singleton node can never
            #    bridge two parts of its community.
            if verbose:
                print(f'Leiden iteration {leiden_iteration:,}, refinement')

            with SigintChecker() as checker, nogil:
                map_mask = map_keys.size() - 1
                map_shift = 32 - count_trailing_zeros(map_keys.size())
                for i in range(num_nodes):
                    refined_communities[i] = i
                    refined_community_weights[i] = weighted_degrees[i]
                for i in range(num_nodes):
                    if i % 65536 == 65535 and checker.interrupted():
                        break
                    if i + 1 < num_nodes:
                        for j in range(current_indptr[i + 1],
                                       current_indptr[i + 1] + min(
                                           current_indptr[i + 2] -
                                           current_indptr[i + 1], 16)):
                            PREFETCH(&communities[current_indices[j]])
                            PREFETCH(&refined_communities[current_indices[j]])
                    weighted_degree = weighted_degrees[i]
                    if weighted_degree != refined_community_weights[i]:
                        continue
                    unrefined_community = communities[i]
                    start_index = current_indptr[i]
                    end_index = current_indptr[i + 1]
                    if leiden_iteration and start_index != end_index and \
                            <unsigned> current_indices[start_index] == i:
                        start_index += 1
                    for j in range(start_index, end_index):
                        if j < end_index - 16:
                            PREFETCH(&communities[current_indices[j + 16]])
                            PREFETCH(
                                &refined_communities[current_indices[j + 16]])
                        other = current_indices[j]
                        if communities[other] != unrefined_community:
                            continue
                        other_community = refined_communities[other]
                        PREFETCH(&refined_community_weights[other_community])
                        if not map_add(map_keys, map_weights, map_slots,
                                       num_entries, map_mask, map_shift,
                                       other_community,
                                       <double> current_data[j]):
                            out_of_memory = True
                            break
                    if num_entries == 0:
                        continue
                    # Unlike in the move phase, `base_delta` (the change in the
                    # objective from leaving the node where it is) is always
                    # exactly zero here, since the node is alone in its refined
                    # community.
                    scaled_resolution_times_weighted_degree = \
                        scaled_resolution * weighted_degree
                    best_delta_objective = 0
                    for entry_index in range(num_entries):
                        slot = map_slots[entry_index]
                        other_community = map_keys[slot]
                        delta_objective = map_weights[slot] - \
                            scaled_resolution_times_weighted_degree * \
                            refined_community_weights[other_community]
                        if delta_objective > best_delta_objective:
                            best_delta_objective = delta_objective
                            new_community = other_community
                    map_clear(map_keys, map_weights, map_slots, num_entries)
                    if best_delta_objective > 0:
                        refined_communities[i] = new_community
                        refined_community_weights[new_community] += \
                            weighted_degree
            if out_of_memory:
                raise MemoryError

            # Relabel refined communities to contiguous integers in ascending
            # order of their root (the one node in each refined community that
            # never moved), and set up the supergraph's `communities` and
            # `weighted_degrees`
            with nogil:
                num_refined_communities = 0
                for i in range(num_nodes):
                    if refined_communities[i] == i:
                        num_refined_communities += 1
                    contiguous[i] = num_refined_communities
                for i in range(num_nodes):
                    root = refined_communities[i]
                    community = contiguous[root] - 1
                    refined_communities[i] = community
                    if root == i:
                        group_members[community] = communities[i]
                        weighted_degrees[community] = \
                            refined_community_weights[i]
            communities, group_members = group_members, communities
            PyErr_CheckSignals()

            # 3) Aggregation phase:
            #    Aggregate the graph into a "supergraph" where each refined
            #    community becomes a node, and edge weights are summed across
            #    inter-community edges.
            if verbose:
                print(f'Leiden iteration {leiden_iteration:,}, aggregation')

            num_edges = min(
                <unsigned long long> num_refined_communities *
                num_refined_communities,
                <unsigned long long> current_indptr[num_nodes])
            if leiden_iteration % 2 == 0:
                if data_buffer.size() < num_edges:
                    data_buffer.resize(num_edges)
                    indices_buffer.resize(num_edges)
                if indptr_buffer.size() < num_refined_communities + 1:
                    indptr_buffer.resize(num_refined_communities + 1)
                next_data = <float[:num_edges]> data_buffer.data()
                next_indices = \
                    <indices_type[:num_edges]> indices_buffer.data()
                next_indptr = \
                    <indptr_type[:num_refined_communities + 1]> \
                    indptr_buffer.data()
            else:
                if data_buffer_alt.size() < num_edges:
                    data_buffer_alt.resize(num_edges)
                    indices_buffer_alt.resize(num_edges)
                if indptr_buffer_alt.size() < num_refined_communities + 1:
                    indptr_buffer_alt.resize(num_refined_communities + 1)
                next_data = <float[:num_edges]> data_buffer_alt.data()
                next_indices = \
                    <indices_type[:num_edges]> indices_buffer_alt.data()
                next_indptr = \
                    <indptr_type[:num_refined_communities + 1]> \
                    indptr_buffer_alt.data()

            with SigintChecker() as checker, nogil:
                if leiden_iteration > 0:
                    for i in range(num_cells):
                        final_communities_row[i] = \
                            refined_communities[final_communities_row[i]]
                # Group nodes by refined community via counting sort
                for community in range(num_refined_communities + 1):
                    group_offsets[community] = 0
                for i in range(num_nodes):
                    group_offsets[refined_communities[i] + 1] += 1
                for community in range(num_refined_communities):
                    group_offsets[community + 1] += group_offsets[community]
                for i in range(num_nodes):
                    community = refined_communities[i]
                    group_members[group_offsets[community]] = i
                    group_offsets[community] += 1
                for community in range(num_refined_communities, 0, -1):
                    group_offsets[community] = group_offsets[community - 1]
                group_offsets[0] = 0

                edges_written = 0
                next_indptr[0] = 0
                for community in range(num_refined_communities):
                    if community % 4096 == 4095 and checker.interrupted():
                        break
                    node_to_community_weight = aggregate_community_edges(
                        &current_data[0], &current_indices[0],
                        &current_indptr[0], leiden_iteration,
                        refined_communities, group_members,
                        group_offsets[community], group_offsets[community + 1],
                        community, map_keys, map_weights, map_slots,
                        num_entries)
                    if node_to_community_weight < 0:
                        out_of_memory = True
                        node_to_community_weight = 0
                    if node_to_community_weight != 0:
                        next_data[edges_written] = \
                            <float> node_to_community_weight
                        next_indices[edges_written] = community
                        edges_written += 1
                    for entry_index in range(num_entries):
                        slot = map_slots[entry_index]
                        next_data[edges_written] = <float> map_weights[slot]
                        next_indices[edges_written] = map_keys[slot]
                        edges_written += 1
                    next_indptr[community + 1] = edges_written
                    map_clear(map_keys, map_weights, map_slots, num_entries)

            if out_of_memory:
                raise MemoryError

            if leiden_iteration == 0:
                if refined_communities_buffer.size() < num_cells:
                    refined_communities_buffer.resize(num_cells)
                refined_communities = \
                    <unsigned[:num_cells]> refined_communities_buffer.data()

            current_data = next_data[:edges_written]
            current_indices = next_indices[:edges_written]
            current_indptr = next_indptr
            num_nodes = num_refined_communities
            PyErr_CheckSignals()
            leiden_iteration += 1
    return False, False


# Per-team shared scalar state for concurrent multi-resolution execution.
# Padded so consecutive teams' state never shares a 64-byte cache line.
cdef struct TeamState:
    unsigned current_resolution
    unsigned num_colors
    unsigned next_work
    unsigned long long bitset_stride
    unsigned long long initial_num_ready
    unsigned long long edges_written
    bint out_of_memory
    bint interrupted
    unsigned long long padding[8]


cdef inline bint append_unsigned(
        uninitialized_vector[unsigned_]& values,
        const unsigned value) noexcept nogil:
    if values.size() == values.capacity():
        if not values.try_reserve(
                values.capacity() * 2 if values.capacity() else 256):
            return False
    values.push_back(value)
    return True


cdef inline bint append_move(
        uninitialized_vector[unsigned_long_long_]& moved_pairs,
        uninitialized_vector[long_long_]& moved_weights,
        const unsigned old_community,
        const unsigned new_community,
        const long long weight) noexcept nogil:
    cdef unsigned long long next_capacity
    if moved_pairs.size() == moved_pairs.capacity():
        next_capacity = moved_pairs.capacity() * 2 \
            if moved_pairs.capacity() else 256
        if not moved_pairs.try_reserve(next_capacity) or \
                not moved_weights.try_reserve(next_capacity):
            return False
    moved_pairs.push_back(
        (<unsigned long long> old_community << 32) | new_community)
    moved_weights.push_back(weight)
    return True


cdef inline bint append_edge(
        uninitialized_vector[float]& thread_data,
        uninitialized_vector[indices_type]& thread_indices,
        const float weight,
        const indices_type index) noexcept nogil:
    cdef unsigned long long next_capacity
    if thread_data.size() == thread_data.capacity():
        next_capacity = thread_data.capacity() * 2 \
            if thread_data.capacity() else 256
        if not thread_data.try_reserve(next_capacity) or \
                not thread_indices.try_reserve(next_capacity):
            return False
    thread_data.push_back(weight)
    thread_indices.push_back(index)
    return True


cdef inline unsigned decrement(unsigned& counter) noexcept nogil:
    # Atomically decrement `counter` and return its new value
    cdef unsigned result = 0
    atomic_subtract(result, counter, 1)
    return result


cdef inline void team_inclusive_scan(
        unsigned[::1] values,
        const unsigned long long n,
        unsigned[::1] chunk_sums,
        vector[unsigned_long_long_]& barrier_flags,
        const unsigned local_thread_index,
        const unsigned team_size,
        unsigned long long& epoch) noexcept nogil:
    # In-place inclusive prefix sum of `values[:n]`, in parallel across a team
    # of `team_size` threads. Integer addition is associative, so the result
    # doesn't depend on `team_size`.
    cdef unsigned running_sum, thread_index, active_threads = team_size
    cdef unsigned long long i, start, end
    if active_threads > n / 65536 + 1:
        active_threads = n / 65536 + 1
    if active_threads == 1:
        if local_thread_index == 0:
            running_sum = 0
            for i in range(n):
                running_sum += values[i]
                values[i] = running_sum
        barrier(barrier_flags, team_size, local_thread_index, epoch)
        return
    if local_thread_index < active_threads:
        start = n * local_thread_index / active_threads
        end = n * (local_thread_index + 1) / active_threads
        running_sum = 0
        for i in range(start, end):
            running_sum += values[i]
            values[i] = running_sum
        chunk_sums[local_thread_index + 1] = running_sum
    barrier(barrier_flags, team_size, local_thread_index, epoch)
    if local_thread_index == 0:
        chunk_sums[0] = 0
        for thread_index in range(active_threads):
            chunk_sums[thread_index + 1] += chunk_sums[thread_index]
    barrier(barrier_flags, team_size, local_thread_index, epoch)
    if local_thread_index > 0 and local_thread_index < active_threads:
        start = n * local_thread_index / active_threads
        end = n * (local_thread_index + 1) / active_threads
        running_sum = chunk_sums[local_thread_index]
        for i in range(start, end):
            values[i] += running_sum
    barrier(barrier_flags, team_size, local_thread_index, epoch)


cdef inline void team_group_by_label(
        const unsigned[::1] labels,
        const unsigned long long num_items,
        const unsigned long long num_labels,
        unsigned[::1] offsets,
        unsigned[::1] members,
        unsigned[::1] chunk_sums,
        unsigned& next_work,
        vector[unsigned_long_long_]& barrier_flags,
        const unsigned local_thread_index,
        const unsigned team_size,
        unsigned long long& epoch) noexcept nogil:
    # Group the items `0, ..., num_items - 1` by their label in
    # `[0, num_labels)`: afterwards, the items with label `label` are
    # `members[offsets[label]:offsets[label + 1]]`, in ascending order.
    # `offsets` must have room for `num_labels + 1` elements. Counting is done
    # with atomics (so it doesn't need per-thread histograms, which would be
    # prohibitively large with millions of labels) and each group is sorted
    # afterwards, so the result doesn't depend on `team_size`.
    cdef unsigned chunk, work_end, work_start, label_index
    cdef unsigned long long start, end, label, item

    start = (num_labels + 1) * local_thread_index / team_size
    end = (num_labels + 1) * (local_thread_index + 1) / team_size
    for label in range(start, end):
        offsets[label] = 0
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    start = num_items * local_thread_index / team_size
    end = num_items * (local_thread_index + 1) / team_size
    for item in range(start, end):
        atomic_add(offsets[labels[item]], 1)
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    # Take inclusive prefix sums, so each label's entry holds the end of its
    # range, then place items by decrementing it: afterwards, each label's
    # entry holds the start of its range
    team_inclusive_scan(offsets, num_labels, chunk_sums, barrier_flags,
                        local_thread_index, team_size, epoch)
    if local_thread_index == 0:
        offsets[num_labels] = num_items
        next_work = 0
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    for item in range(start, end):
        members[decrement(offsets[labels[item]])] = item
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    chunk = num_labels / (8 * team_size)
    if chunk == 0:
        chunk = 1
    elif chunk > 64:
        chunk = 64
    while True:
        work_end = 0
        atomic_capture_add(work_end, next_work, chunk)
        work_start = work_end - chunk
        if work_start >= num_labels:
            break
        if work_end > num_labels:
            work_end = num_labels
        for label_index in range(work_start, work_end):
            if offsets[label_index + 1] - offsets[label_index] > 1:
                sort(&members[offsets[label_index]],
                     &members[offsets[label_index + 1]])
    barrier(barrier_flags, team_size, local_thread_index, epoch)


cdef inline void init_steal_cursor(
        unsigned[::1] work_cursors,
        const unsigned range_start,
        const unsigned range_length,
        const unsigned local_thread_index,
        const unsigned steal_group_size,
        const unsigned num_steal_groups,
        const unsigned thread_group) noexcept nogil:
    if local_thread_index == thread_group * steal_group_size:
        work_cursors[thread_group * THREAD_STRIDE] = range_start + \
            <unsigned long long> range_length * thread_group / num_steal_groups


cdef inline bint claim_steal_chunk(
        unsigned[::1] work_cursors,
        const unsigned range_start,
        const unsigned range_length,
        const unsigned steal_chunk,
        const unsigned num_steal_groups,
        const unsigned thread_group,
        unsigned& group_offset,
        unsigned& work_start,
        unsigned& work_end) noexcept nogil:
    # Claim the next chunk of `[range_start, range_start + range_length)` from
    # this thread's own steal group first, then wrap around to other groups
    # (same NUMA region first) so degree skew doesn't leave threads idle
    cdef unsigned victim, victim_end, victim_slot, cursor
    while group_offset < num_steal_groups:
        victim = thread_group + group_offset
        if victim >= num_steal_groups:
            victim -= num_steal_groups
        victim_end = range_start + \
            <unsigned long long> range_length * (victim + 1) / num_steal_groups
        victim_slot = victim * THREAD_STRIDE
        cursor = 0
        atomic_read(cursor, work_cursors[victim_slot])
        if cursor >= victim_end:
            group_offset += 1
            continue
        work_end = 0
        atomic_capture_add(work_end, work_cursors[victim_slot], steal_chunk)
        work_start = work_end - steal_chunk
        if work_start >= victim_end:
            group_offset += 1
            continue
        if work_end > victim_end:
            work_end = victim_end
        return True
    return False


cdef inline unsigned pick_node_color(
        const indices_type* indices,
        const indptr_type start_index,
        const indptr_type end_index,
        const unsigned long long priority,
        const unsigned long long color_seed,
        const unsigned[::1] colors,
        vector[unsigned_long_long_]& color_bitsets,
        const unsigned long long bitset_start) noexcept nogil:
    # Mark the colors of higher-priority neighbors in the thread's bitset,
    # pick the smallest unused color, and clear the touched bitset words
    cdef indptr_type j
    cdef unsigned other, color, word_index, max_word = 0
    for j in range(start_index, end_index):
        other = indices[j]
        if mix(other ^ color_seed) > priority:
            color = colors[other]
            word_index = color >> 6
            color_bitsets[bitset_start + word_index] |= 1ULL << (color & 63)
            if word_index > max_word:
                max_word = word_index
    word_index = 0
    while ~color_bitsets[bitset_start + word_index] == 0:
        word_index += 1
    color = (word_index << 6) + \
        count_trailing_zeros(~color_bitsets[bitset_start + word_index])
    for word_index in range(max_word + 1):
        color_bitsets[bitset_start + word_index] = 0
    return color


cdef unsigned team_color_and_block(
        const indices_type* indices,
        const indptr_type* indptr,
        const unsigned long long num_nodes,
        const unsigned leiden_iteration,
        const long long seed,
        unsigned[::1] colors,
        unsigned[::1] uncolored_counts,
        unsigned[::1] ready_frontier,
        unsigned[::1] color_order,
        unsigned[::1] blocks,
        uninitialized_vector[unsigned_]& color_offsets,
        uninitialized_vector[unsigned_]& block_offsets,
        uninitialized_vector[unsigned_]& block_to_color,
        unsigned long long[::1] thread_counts,
        vector[unsigned_long_long_]& barrier_flags,
        vector[unsigned_long_long_]& color_bitsets,
        vector[unsigned]& thread_positions,
        vector[uninitialized_vector[unsigned_]]& thread_ready,
        TeamState& state,
        const unsigned team_start,
        const unsigned local_thread_index,
        const unsigned team_size,
        unsigned long long& epoch,
        SigintChecker checker) noexcept nogil:
    # For the parallel move phase: color the graph so that no two neighbors
    # share a color, sort the nodes by color into `color_order`, split each
    # color into blocks of `block_size`, and return the number of colors (or 0
    # if interrupted or out of memory). `ready_frontier` and `color_order` may
    # alias, since `ready_frontier` is only used during coloring and
    # `color_order` is only written afterwards.
    #
    # Uses frontier-based Jones-Plassmann coloring: give each node a
    # pseudorandom priority `mix(i ^ color_seed)` (which never ties since
    # `mix()` is a bijection), and once all its higher-priority neighbors have
    # been colored, give it the smallest color none of them have. Each frontier
    # round colors `ready_frontier` in parallel and gathers newly ready
    # lower-priority neighbors into per-thread lists; once `num_ready <
    # team_size` (or on a single thread), thread 0 finishes the remaining
    # priority DAG with a sequential queue.
    cdef indptr_type start_index, end_index, j
    cdef unsigned i, count, thread_index, word_index, color, other, stride, \
        position, block, num_colors = 0, block_size = 64, \
        local_slot = local_thread_index * THREAD_STRIDE, \
        global_slot = (team_start + local_thread_index) * THREAD_STRIDE
    cdef unsigned long long start, end, priority, max_degree, num_ready, \
        ready_count, bitset_stride, bitset_start, offset, frontier_index, \
        queue_head, queue_tail, k, \
        color_seed = mix(seed ^ mix(leiden_iteration + 1))

    # Count each node's higher-priority neighbors, gather initially ready
    # nodes, and find the maximum degree
    thread_ready[global_slot].clear()
    thread_counts[local_slot] = 0
    thread_counts[local_slot + 1] = 0
    start = num_nodes * local_thread_index / team_size
    end = num_nodes * (local_thread_index + 1) / team_size
    for i in range(start, end):
        if i % 65536 == 65535 and checker.interrupted():
            atomic_or(state.interrupted, True)
            break
        start_index = indptr[i]
        end_index = indptr[i + 1]
        if leiden_iteration and start_index != end_index and \
                <unsigned> indices[start_index] == i:
            start_index += 1
        priority = mix(i ^ color_seed)
        count = 0
        for j in range(start_index, end_index):
            if mix(indices[j] ^ color_seed) > priority:
                count += 1
        uncolored_counts[i] = count
        if count == 0:
            if not append_unsigned(thread_ready[global_slot], i):
                atomic_or(state.out_of_memory, True)
        if <unsigned long long> (end_index - start_index) > \
                thread_counts[local_slot]:
            thread_counts[local_slot] = end_index - start_index
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    # Each node's color is at most its number of higher-priority neighbors, so
    # `max_degree + 1` bits suffice per thread (padded to 64-byte cache lines)
    if local_thread_index == 0:
        max_degree = 0
        num_ready = 0
        for thread_index in range(team_size):
            max_degree = max(
                max_degree, thread_counts[thread_index * THREAD_STRIDE])
            ready_count = thread_ready[
                (team_start + thread_index) * THREAD_STRIDE].size()
            thread_counts[thread_index * THREAD_STRIDE] = ready_count
            num_ready += ready_count
        bitset_stride = (max_degree / 64 + 8) / 8 * 8
        state.bitset_stride = bitset_stride
        state.initial_num_ready = num_ready
        if color_bitsets.size() < team_size * bitset_stride:
            color_bitsets.assign(team_size * bitset_stride, 0)
    barrier(barrier_flags, team_size, local_thread_index, epoch)
    if state.out_of_memory or state.interrupted:
        return 0

    bitset_stride = state.bitset_stride
    bitset_start = local_thread_index * bitset_stride
    for word_index in range(bitset_stride):
        color_bitsets[bitset_start + word_index] = 0
    num_ready = state.initial_num_ready
    offset = 0
    for thread_index in range(local_thread_index):
        offset += thread_counts[thread_index * THREAD_STRIDE]
    if thread_counts[local_slot] > 0:
        memcpy(&ready_frontier[offset], thread_ready[global_slot].data(),
               thread_counts[local_slot] * sizeof(unsigned))
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    # Parallel frontier rounds while there are at least `team_size` ready nodes
    while team_size > 1 and num_ready >= team_size:
        thread_ready[global_slot].clear()
        start = num_ready * local_thread_index / team_size
        end = num_ready * (local_thread_index + 1) / team_size
        for frontier_index in range(start, end):
            if frontier_index % 65536 == 65535 and checker.interrupted():
                atomic_or(state.interrupted, True)
                break
            i = ready_frontier[frontier_index]
            priority = mix(i ^ color_seed)
            start_index = indptr[i]
            end_index = indptr[i + 1]
            if leiden_iteration and start_index != end_index and \
                    <unsigned> indices[start_index] == i:
                start_index += 1
            color = pick_node_color(
                indices, start_index, end_index, priority, color_seed, colors,
                color_bitsets, bitset_start)
            colors[i] = color
            if color >= thread_counts[local_slot + 1]:
                thread_counts[local_slot + 1] = color + 1
            for j in range(start_index, end_index):
                other = indices[j]
                if mix(other ^ color_seed) < priority:
                    if decrement(uncolored_counts[other]) == 0:
                        if not append_unsigned(
                                thread_ready[global_slot], other):
                            atomic_or(state.out_of_memory, True)
        thread_counts[local_slot] = thread_ready[global_slot].size()
        if local_thread_index == 0 and checker.interrupted():
            atomic_or(state.interrupted, True)
        barrier(barrier_flags, team_size, local_thread_index, epoch)
        offset = 0
        num_ready = 0
        for thread_index in range(team_size):
            ready_count = thread_counts[thread_index * THREAD_STRIDE]
            if thread_index < local_thread_index:
                offset += ready_count
            num_ready += ready_count
        if num_ready == 0 or state.out_of_memory or state.interrupted:
            break
        if thread_counts[local_slot] > 0:
            memcpy(&ready_frontier[offset], thread_ready[global_slot].data(),
                   thread_counts[local_slot] * sizeof(unsigned))
        barrier(barrier_flags, team_size, local_thread_index, epoch)

    # Finish the remaining priority DAG sequentially on thread 0
    if num_ready > 0 and not state.out_of_memory and not state.interrupted:
        if local_thread_index == 0:
            queue_head = 0
            queue_tail = num_ready
            while queue_head < queue_tail:
                if queue_head % 65536 == 65535 and checker.interrupted():
                    state.interrupted = True
                    break
                i = ready_frontier[queue_head]
                queue_head += 1
                priority = mix(i ^ color_seed)
                start_index = indptr[i]
                end_index = indptr[i + 1]
                if leiden_iteration and start_index != end_index and \
                        <unsigned> indices[start_index] == i:
                    start_index += 1
                color = pick_node_color(
                    indices, start_index, end_index, priority, color_seed,
                    colors, color_bitsets, bitset_start)
                colors[i] = color
                if color >= thread_counts[local_slot + 1]:
                    thread_counts[local_slot + 1] = color + 1
                for j in range(start_index, end_index):
                    other = indices[j]
                    if mix(other ^ color_seed) < priority:
                        uncolored_counts[other] -= 1
                        if uncolored_counts[other] == 0:
                            ready_frontier[queue_tail] = other
                            queue_tail += 1
        barrier(barrier_flags, team_size, local_thread_index, epoch)

    if state.out_of_memory or state.interrupted:
        return 0
    for thread_index in range(team_size):
        num_colors = max(
            num_colors,
            <unsigned> thread_counts[thread_index * THREAD_STRIDE + 1])

    # Sort nodes by color with per-thread counting-sort histograms (padded to
    # 64-byte cache lines so threads don't false-share) and split each color
    # into blocks of `block_size`
    stride = (num_colors + 15) / 16 * 16
    if local_thread_index == 0:
        if not color_offsets.try_resize(num_colors + 1) or \
                not block_offsets.try_resize(num_colors + 1) or \
                not block_to_color.try_resize(
                    num_nodes / block_size + num_colors):
            state.out_of_memory = True
        else:
            thread_positions.assign(team_size * stride, 0)
    barrier(barrier_flags, team_size, local_thread_index, epoch)
    if state.out_of_memory:
        return 0

    start = num_nodes * local_thread_index / team_size
    end = num_nodes * (local_thread_index + 1) / team_size
    for i in range(start, end):
        thread_positions[local_thread_index * stride + colors[i]] += 1
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    if local_thread_index == 0:
        position = 0
        block_offsets[0] = 0
        for color in range(num_colors):
            color_offsets[color] = position
            for thread_index in range(team_size):
                count = thread_positions[thread_index * stride + color]
                thread_positions[thread_index * stride + color] = position
                position += count
            block_offsets[color + 1] = block_offsets[color] + \
                (position - color_offsets[color] + block_size - 1) / block_size
            for block in range(block_offsets[color], block_offsets[color + 1]):
                block_to_color[block] = color
        color_offsets[num_colors] = position
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    for i in range(start, end):
        color = colors[i]
        k = thread_positions[local_thread_index * stride + color]
        color_order[k] = i
        blocks[i] = block_offsets[color] + \
            (k - color_offsets[color]) / block_size
        thread_positions[local_thread_index * stride + color] = k + 1
    barrier(barrier_flags, team_size, local_thread_index, epoch)
    return num_colors


cdef noinline_void team_run_sweeps(
        const float* data,
        const indices_type* indices,
        const indptr_type* indptr,
        const unsigned leiden_iteration,
        unsigned[::1] communities,
        const long long[::1] weighted_degrees_fixed,
        long long[::1] community_weights_fixed,
        const double scaled_resolution_fixed,
        const unsigned[::1] color_order,
        const unsigned[::1] blocks,
        const uninitialized_vector[unsigned_]& color_offsets,
        const uninitialized_vector[unsigned_]& block_offsets,
        const uninitialized_vector[unsigned_]& block_to_color,
        char[::1] active,
        char[::1] dirty,
        uninitialized_vector[char]& color_dirty,
        const unsigned long long num_nodes,
        const unsigned num_colors,
        unsigned long long[::1] thread_counts,
        unsigned[::1] work_cursors,
        vector[unsigned_long_long_]& barrier_flags,
        uninitialized_vector[unsigned_long_long_]& thread_moved_pairs,
        uninitialized_vector[long_long_]& thread_moved_weights,
        vector[unsigned]& thread_map_keys,
        vector[double]& thread_map_weights,
        vector[unsigned]& thread_map_slots,
        TeamState& state,
        const unsigned local_thread_index,
        const unsigned team_size,
        unsigned long long& epoch,
        SigintChecker checker) noexcept nogil:
    # For the parallel move phase: run sweeps over the colored graph until no
    # node moves. Nodes are sorted by color in `color_order` (nodes of `color`
    # sit at `color_offsets[color]:color_offsets[color + 1]`), and each color's
    # nodes are split into blocks of `block_size`, numbered from
    # `block_offsets[color]`; `blocks` holds each node's block, and
    # `block_to_color` maps each block back to its color.
    #
    # All threads in the team visit colors in lockstep with team-local
    # barriers. For each color:
    # 1. Each thread evaluates active nodes in its dirty blocks (using
    #    NUMA-aware work-stealing on large colors so degree skew doesn't leave
    #    threads idle), unpacking active nodes into a stack buffer before
    #    prefetching, moving nodes that improve the objective, appending
    #    `(old_community, new_community, weighted_degree_fixed)` to a
    #    per-thread buffer, and activating neighbors right away.
    # 2. After a barrier, each thread updates `community_weights_fixed` from
    #    its mover buffer, finds the next dirty color, resets its work-steal
    #    cursor, and hits a second barrier.
    #
    # A sweep runs on thread 0 alone (without color barriers) when the previous
    # sweep evaluated fewer than `sequential_sweep_evaluations_per_color` nodes
    # per color, which gives the same result.
    cdef unsigned next_color, sweep, color, color_block_start, \
        num_color_blocks, steal_chunk, group_offset, chunk_index, num_chunks, \
        first_block, last_block, work_start, work_end, block, num_active, k, \
        i, active_index, community, other_community, new_community, \
        entry_index, slot, neighbor, count, num_entries = 0, \
        map_mask = thread_map_keys.size() - 1, \
        map_shift = 32 - count_trailing_zeros(thread_map_keys.size()), \
        steal_group_size = 1 if team_size <= 48 else (team_size + 23) / 24, \
        num_steal_groups = (team_size + steal_group_size - 1) / \
            steal_group_size, \
        thread_group = local_thread_index / steal_group_size, \
        local_slot = local_thread_index * THREAD_STRIDE, max_sweeps = 1000, \
        sequential_sweep_evaluations_per_color = 16, block_size = 64
    cdef unsigned active_nodes[64]
    cdef unsigned long long num_evaluated, local_evaluations, color_end, \
        block_start, block_end, pair, num_moved, evaluations_since_check = 0
    cdef indptr_type start_index, end_index, j
    cdef long long weighted_degree_fixed
    cdef double node_to_community_weight, \
        scaled_resolution_times_weighted_degree, base_delta, \
        best_delta_objective, delta_objective
    cdef bint sequential_sweep, use_steal

    if team_size > 1:
        init_steal_cursor(
            work_cursors, block_offsets[0],
            block_offsets[1] - block_offsets[0], local_thread_index,
            steal_group_size, num_steal_groups, thread_group)
    if local_thread_index == 0:
        thread_counts[2] = 0
    barrier(barrier_flags, team_size, local_thread_index, epoch)

    num_evaluated = num_nodes
    next_color = 0
    for sweep in range(max_sweeps):
        local_evaluations = 0
        thread_counts[local_slot] = 0
        thread_counts[local_slot + 1] = 0
        sequential_sweep = \
            num_evaluated < sequential_sweep_evaluations_per_color * num_colors
        if not sequential_sweep or local_thread_index == 0:
            for color in range(num_colors):
                if color != next_color:
                    continue

                # Step 1: no node of this color is a neighbor of another, so
                # this color's flags are not set again until the next color
                if local_thread_index == 0:
                    color_dirty[color] = 0
                thread_moved_pairs.clear()
                thread_moved_weights.clear()

                color_block_start = block_offsets[color]
                num_color_blocks = block_offsets[color + 1] - color_block_start
                color_end = color_offsets[color + 1]
                use_steal = not sequential_sweep and team_size > 1 and \
                    num_color_blocks >= 16 * team_size
                group_offset = 0
                if use_steal:
                    steal_chunk = (num_color_blocks / team_size) / 8
                    if steal_chunk < 4:
                        steal_chunk = 4
                    elif steal_chunk > 16:
                        steal_chunk = 16
                else:
                    chunk_index = 0 if sequential_sweep else local_thread_index
                    num_chunks = 1 if sequential_sweep else team_size
                    first_block = color_block_start + \
                        <unsigned long long> num_color_blocks * chunk_index / \
                        num_chunks
                    last_block = color_block_start + \
                        <unsigned long long> num_color_blocks * \
                        (chunk_index + 1) / num_chunks

                while True:
                    if use_steal:
                        if not claim_steal_chunk(
                                work_cursors, color_block_start,
                                num_color_blocks, steal_chunk,
                                num_steal_groups, thread_group, group_offset,
                                work_start, work_end):
                            break
                    else:
                        if group_offset > 0:
                            break
                        group_offset = 1
                        work_start = first_block
                        work_end = last_block

                    for block in range(work_start, work_end):
                        if not dirty[block]:
                            continue
                        dirty[block] = 0
                        block_start = color_offsets[color] + \
                            block_size * (block - color_block_start)
                        block_end = min(block_start + block_size, color_end)
                        num_active = 0
                        for k in range(block_start, block_end):
                            i = color_order[k]
                            if active[i]:
                                active[i] = 0
                                active_nodes[num_active] = i
                                num_active += 1
                        local_evaluations += num_active
                        evaluations_since_check += num_active
                        if evaluations_since_check >= 65536:
                            evaluations_since_check = 0
                            if checker.interrupted():
                                atomic_or(state.interrupted, True)
                                break
                        for active_index in range(num_active):
                            if active_index + 3 < num_active:
                                i = active_nodes[active_index + 3]
                                PREFETCH(&indptr[i])
                                PREFETCH(&communities[i])
                                PREFETCH(&weighted_degrees_fixed[i])
                            if active_index + 2 < num_active:
                                i = active_nodes[active_index + 2]
                                PREFETCH(&indices[indptr[i]])
                                PREFETCH(&data[indptr[i]])
                            if active_index + 1 < num_active:
                                i = active_nodes[active_index + 1]
                                for j in range(
                                        indptr[i],
                                        indptr[i] + min(
                                            indptr[i + 1] - indptr[i], 16)):
                                    PREFETCH(&communities[indices[j]])
                            i = active_nodes[active_index]
                            community = communities[i]
                            start_index = indptr[i]
                            end_index = indptr[i + 1]
                            if leiden_iteration and \
                                    start_index != end_index and \
                                    <unsigned> indices[start_index] == i:
                                start_index += 1

                            node_to_community_weight = 0
                            for j in range(start_index, end_index):
                                if j < end_index - 16:
                                    PREFETCH(&communities[indices[j + 16]])
                                other_community = communities[indices[j]]
                                if other_community == community:
                                    node_to_community_weight += \
                                        <double> data[j]
                                    continue
                                PREFETCH(
                                    &community_weights_fixed[other_community])
                                if not map_add(
                                        thread_map_keys, thread_map_weights,
                                        thread_map_slots, num_entries,
                                        map_mask, map_shift, other_community,
                                        <double> data[j]):
                                    atomic_or(state.out_of_memory, True)
                                    break
                            if num_entries == 0:
                                continue

                            # Find the best move and clear touched hash-table
                            # slots in the same pass
                            weighted_degree_fixed = weighted_degrees_fixed[i]
                            scaled_resolution_times_weighted_degree = \
                                scaled_resolution_fixed * weighted_degree_fixed
                            base_delta = node_to_community_weight + \
                                scaled_resolution_times_weighted_degree * \
                                (weighted_degree_fixed -
                                 community_weights_fixed[community])
                            best_delta_objective = base_delta
                            new_community = community
                            for entry_index in range(num_entries):
                                slot = thread_map_slots[entry_index]
                                other_community = thread_map_keys[slot]
                                delta_objective = thread_map_weights[slot] - \
                                    scaled_resolution_times_weighted_degree * \
                                    community_weights_fixed[other_community]
                                if delta_objective > best_delta_objective:
                                    best_delta_objective = delta_objective
                                    new_community = other_community
                                thread_map_keys[slot] = UINT_MAX
                                thread_map_weights[slot] = 0
                            num_entries = 0

                            # Move the node, record its weight update for
                            # Step 2, and activate neighbors (on sweep 0, color
                            # 0, all neighbors are already active and dirty)
                            if new_community == community:
                                continue
                            communities[i] = new_community
                            if not append_move(
                                    thread_moved_pairs, thread_moved_weights,
                                    community, new_community,
                                    weighted_degree_fixed):
                                atomic_or(state.out_of_memory, True)
                            if sweep > 0 or color > 0:
                                for j in range(start_index, end_index):
                                    neighbor = indices[j]
                                    if communities[neighbor] == \
                                            new_community or active[neighbor]:
                                        continue
                                    active[neighbor] = 1
                                    slot = blocks[neighbor]
                                    if not dirty[slot]:
                                        dirty[slot] = 1
                                        if not color_dirty[
                                                block_to_color[slot]]:
                                            color_dirty[
                                                block_to_color[slot]] = 1
                    if state.interrupted:
                        break

                # Step 2: update community weights, find the next dirty color,
                # and reset work-stealing cursors for it
                if not sequential_sweep:
                    barrier(barrier_flags, team_size, local_thread_index,
                            epoch)
                count = thread_moved_pairs.size()
                thread_counts[local_slot + 1] += count
                if sequential_sweep or team_size == 1:
                    for k in range(count):
                        pair = thread_moved_pairs[k]
                        community_weights_fixed[<unsigned> pair] += \
                            thread_moved_weights[k]
                        community_weights_fixed[pair >> 32] -= \
                            thread_moved_weights[k]
                else:
                    for k in range(count):
                        pair = thread_moved_pairs[k]
                        atomic_add(community_weights_fixed[<unsigned> pair],
                                   thread_moved_weights[k])
                        atomic_add(community_weights_fixed[pair >> 32],
                                   -thread_moved_weights[k])
                if local_thread_index == 0 and checker.interrupted():
                    atomic_or(state.interrupted, True)
                next_color = color + 1
                while next_color < num_colors and not color_dirty[next_color]:
                    next_color += 1
                if not sequential_sweep and team_size > 1 and \
                        next_color < num_colors:
                    init_steal_cursor(
                        work_cursors, block_offsets[next_color],
                        block_offsets[next_color + 1] -
                        block_offsets[next_color], local_thread_index,
                        steal_group_size, num_steal_groups, thread_group)
                if not sequential_sweep:
                    barrier(barrier_flags, team_size, local_thread_index,
                            epoch)
                if state.interrupted:
                    break
            thread_counts[local_slot] = local_evaluations

        # End of sweep: total evaluations/moves and find next first dirty color
        barrier(barrier_flags, team_size, local_thread_index, epoch)
        num_evaluated = 0
        num_moved = 0
        for k in range(team_size):
            num_evaluated += thread_counts[k * THREAD_STRIDE]
            num_moved += thread_counts[k * THREAD_STRIDE + 1]
        if local_thread_index == 0:
            thread_counts[2] += num_moved
            atomic_or(state.interrupted, checker.interrupted())
        next_color = 0
        while next_color < num_colors and not color_dirty[next_color]:
            next_color += 1
        if team_size > 1 and next_color < num_colors:
            init_steal_cursor(
                work_cursors, block_offsets[next_color],
                block_offsets[next_color + 1] - block_offsets[next_color],
                local_thread_index, steal_group_size, num_steal_groups,
                thread_group)
        barrier(barrier_flags, team_size, local_thread_index, epoch)
        if num_moved == 0 or state.interrupted or state.out_of_memory:
            break


cdef noinline_void team_run_refinement(
        const float* data,
        const indices_type* indices,
        const indptr_type* indptr,
        const unsigned leiden_iteration,
        const unsigned[::1] communities,
        unsigned[::1] refined_communities,
        const long long[::1] weighted_degrees_fixed,
        long long[::1] refined_community_weights_fixed,
        const double scaled_resolution_fixed,
        const unsigned[::1] color_order,
        const uninitialized_vector[unsigned_]& color_offsets,
        const unsigned num_colors,
        unsigned[::1] work_cursors,
        vector[unsigned_long_long_]& barrier_flags,
        uninitialized_vector[unsigned_long_long_]& thread_moved_pairs,
        uninitialized_vector[long_long_]& thread_moved_weights,
        vector[unsigned]& thread_map_keys,
        vector[double]& thread_map_weights,
        vector[unsigned]& thread_map_slots,
        TeamState& state,
        const unsigned local_thread_index,
        const unsigned team_size,
        unsigned long long& epoch,
        SigintChecker checker) noexcept nogil:
    # The parallel refinement phase: like a single sweep of the parallel move
    # phase, reusing its coloring in reverse color order (smallest to roughly
    # largest color, so refined communities grow gradually instead of splitting
    # into many tiny pairs, roughly halving supergraph size). For each color:
    # 1. Evaluate each node still alone in its refined community; if moving it
    #    increases the objective, move it and record `(new_community, weight)`.
    # 2. After a barrier, add moved nodes' fixed-point weights to their new
    #    refined communities, followed by a second barrier.
    cdef unsigned next_color, color_index, color, color_start, color_length, \
        steal_chunk, group_offset, work_start, work_end, i, community, other, \
        entry_index, slot, new_community, count, num_entries = 0, \
        map_mask = thread_map_keys.size() - 1, \
        map_shift = 32 - count_trailing_zeros(thread_map_keys.size()), \
        steal_group_size = 1 if team_size <= 48 else (team_size + 23) / 24, \
        num_steal_groups = (team_size + steal_group_size - 1) / \
            steal_group_size, \
        thread_group = local_thread_index / steal_group_size
    cdef unsigned long long first, last, k, pair
    cdef indptr_type start_index, end_index, j
    cdef long long weighted_degree_fixed
    cdef double scaled_resolution_times_weighted_degree, \
        best_delta_objective, delta_objective
    cdef bint use_steal

    if team_size > 1:
        next_color = num_colors - 1
        init_steal_cursor(
            work_cursors, color_offsets[next_color],
            color_offsets[next_color + 1] - color_offsets[next_color],
            local_thread_index, steal_group_size, num_steal_groups,
            thread_group)
        barrier(barrier_flags, team_size, local_thread_index, epoch)

    for color_index in range(num_colors):
        color = num_colors - 1 - color_index
        color_start = color_offsets[color]
        color_length = color_offsets[color + 1] - color_start
        thread_moved_pairs.clear()
        thread_moved_weights.clear()

        use_steal = team_size > 1 and \
            color_length >= <unsigned long long> 512 * team_size
        group_offset = 0
        if use_steal:
            steal_chunk = (color_length / team_size) / 8
            if steal_chunk < 256:
                steal_chunk = 256
            elif steal_chunk > 2048:
                steal_chunk = 2048
        else:
            first = color_start + \
                <unsigned long long> color_length * local_thread_index / \
                team_size
            last = color_start + \
                <unsigned long long> color_length * \
                (local_thread_index + 1) / team_size

        # Step 1
        while True:
            if use_steal:
                if not claim_steal_chunk(
                        work_cursors, color_start, color_length, steal_chunk,
                        num_steal_groups, thread_group, group_offset,
                        work_start, work_end):
                    break
            else:
                if group_offset > 0:
                    break
                group_offset = 1
                work_start = first
                work_end = last

            for k in range(work_start, work_end):
                if k % 65536 == 65535 and checker.interrupted():
                    atomic_or(state.interrupted, True)
                    break
                if k + 3 < work_end:
                    i = color_order[k + 3]
                    PREFETCH(&indptr[i])
                    PREFETCH(&communities[i])
                    PREFETCH(&weighted_degrees_fixed[i])
                    PREFETCH(&refined_community_weights_fixed[i])
                if k + 2 < work_end:
                    i = color_order[k + 2]
                    if refined_community_weights_fixed[i] == \
                            weighted_degrees_fixed[i]:
                        PREFETCH(&indices[indptr[i]])
                        PREFETCH(&data[indptr[i]])
                if k + 1 < work_end:
                    i = color_order[k + 1]
                    if refined_community_weights_fixed[i] == \
                            weighted_degrees_fixed[i]:
                        for j in range(
                                indptr[i],
                                indptr[i] + min(
                                    indptr[i + 1] - indptr[i], 16)):
                            PREFETCH(&communities[indices[j]])
                            PREFETCH(&refined_communities[indices[j]])
                i = color_order[k]

                weighted_degree_fixed = weighted_degrees_fixed[i]
                if refined_community_weights_fixed[i] != weighted_degree_fixed:
                    continue

                community = communities[i]
                start_index = indptr[i]
                end_index = indptr[i + 1]
                if leiden_iteration and start_index != end_index and \
                        <unsigned> indices[start_index] == i:
                    start_index += 1
                for j in range(start_index, end_index):
                    if j < end_index - 16:
                        PREFETCH(&communities[indices[j + 16]])
                        PREFETCH(&refined_communities[indices[j + 16]])
                    other = indices[j]
                    if communities[other] != community:
                        continue
                    other = refined_communities[other]
                    PREFETCH(&refined_community_weights_fixed[other])
                    if not map_add(thread_map_keys, thread_map_weights,
                                   thread_map_slots, num_entries, map_mask,
                                   map_shift, other, <double> data[j]):
                        atomic_or(state.out_of_memory, True)
                        break
                if num_entries == 0:
                    continue

                scaled_resolution_times_weighted_degree = \
                    scaled_resolution_fixed * weighted_degree_fixed
                best_delta_objective = 0
                for entry_index in range(num_entries):
                    slot = thread_map_slots[entry_index]
                    other = thread_map_keys[slot]
                    delta_objective = thread_map_weights[slot] - \
                        scaled_resolution_times_weighted_degree * \
                        refined_community_weights_fixed[other]
                    if delta_objective > best_delta_objective:
                        best_delta_objective = delta_objective
                        new_community = other
                    thread_map_keys[slot] = UINT_MAX
                    thread_map_weights[slot] = 0
                num_entries = 0
                if best_delta_objective > 0:
                    refined_communities[i] = new_community
                    if not append_move(thread_moved_pairs,
                                       thread_moved_weights, 0, new_community,
                                       weighted_degree_fixed):
                        atomic_or(state.out_of_memory, True)
            if state.interrupted:
                break

        # Step 2
        if team_size > 1:
            barrier(barrier_flags, team_size, local_thread_index, epoch)
        count = thread_moved_pairs.size()
        if team_size == 1:
            for k in range(count):
                pair = thread_moved_pairs[k]
                refined_community_weights_fixed[<unsigned> pair] += \
                    thread_moved_weights[k]
        else:
            for k in range(count):
                pair = thread_moved_pairs[k]
                atomic_add(refined_community_weights_fixed[<unsigned> pair],
                           thread_moved_weights[k])
        if team_size > 1 and color_index + 1 < num_colors:
            next_color = num_colors - 2 - color_index
            init_steal_cursor(
                work_cursors, color_offsets[next_color],
                color_offsets[next_color + 1] - color_offsets[next_color],
                local_thread_index, steal_group_size, num_steal_groups,
                thread_group)
        if local_thread_index == 0 and checker.interrupted():
            atomic_or(state.interrupted, True)
        if team_size > 1:
            barrier(barrier_flags, team_size, local_thread_index, epoch)
        if state.interrupted:
            break


cdef noinline_void team_aggregate_graph(
        const float* data,
        const indices_type* indices,
        const indptr_type* indptr,
        const unsigned leiden_iteration,
        const unsigned[::1] refined_communities,
        const unsigned[::1] group_offsets,
        const unsigned[::1] group_members,
        const unsigned long long num_refined_communities,
        numa_vector[float]& next_data,
        numa_vector[indices_type]& next_indices,
        indptr_type[::1] next_indptr,
        unsigned[::1] row_threads,
        long long[::1] row_offsets,
        unsigned[::1] row_lengths,
        vector[uninitialized_vector[float]]& thread_data,
        vector[uninitialized_vector[indices_type]]& thread_indices,
        vector[unsigned]& thread_map_keys,
        vector[double]& thread_map_weights,
        vector[unsigned]& thread_map_slots,
        vector[unsigned_long_long_]& barrier_flags,
        TeamState& state,
        const unsigned team_start,
        const unsigned local_thread_index,
        const unsigned team_size,
        unsigned long long& epoch,
        SigintChecker checker) noexcept nogil:
    # Build the supergraph's rows in `num_aggregation_batches` batches of
    # refined communities, so each thread's temporary row buffer only ever
    # holds about `1 / num_aggregation_batches` of the supergraph at once.
    # For each batch:
    # 1. Build each refined community's row in parallel, into per-thread
    #    buffers, recording which thread's buffer holds each row
    #    (`row_threads`) and where (`row_offsets`). Sum the edge weights to
    #    each other refined community in the order they're first encountered
    #    when visiting the community's nodes in ascending order and each node's
    #    edges in order, then write the self-edge first (so the next iteration
    #    finds each node's self-loop at the start of its row), then the other
    #    edges in order of first encounter. This is exactly what a sequential
    #    pass would produce.
    # 2. Find where each row goes in the supergraph, then copy each row into
    #    place.
    cdef unsigned batch_size, batch_start, batch_end, chunk, work_end, \
        work_start, community, entry_index, slot, source_slot, \
        num_entries = 0, num_aggregation_batches = 16, \
        global_slot = (team_start + local_thread_index) * THREAD_STRIDE
    cdef unsigned long long edges_written, first, last
    cdef double node_to_community_weight

    if local_thread_index == 0:
        state.edges_written = 0
        next_indptr[0] = 0
    batch_size = (num_refined_communities + num_aggregation_batches - 1) / \
        num_aggregation_batches
    batch_start = 0
    while batch_start < num_refined_communities and \
            not state.out_of_memory and not state.interrupted:
        batch_end = min(batch_start + batch_size, num_refined_communities)
        if local_thread_index == 0:
            state.next_work = batch_start
        barrier(barrier_flags, team_size, local_thread_index, epoch)

        # Step 1
        thread_data[global_slot].clear()
        thread_indices[global_slot].clear()
        chunk = (batch_end - batch_start) / (8 * team_size)
        if chunk == 0:
            chunk = 1
        elif chunk > 64:
            chunk = 64
        while True:
            if team_size > 1:
                work_end = 0
                atomic_capture_add(work_end, state.next_work, chunk)
                work_start = work_end - chunk
            else:
                work_start = batch_start
                work_end = batch_end
            if work_start >= batch_end:
                break
            if work_end > batch_end:
                work_end = batch_end
            for community in range(work_start, work_end):
                if community % 4096 == 4095 and checker.interrupted():
                    atomic_or(state.interrupted, True)
                    break
                node_to_community_weight = aggregate_community_edges(
                    data, indices, indptr, leiden_iteration,
                    refined_communities, group_members,
                    group_offsets[community], group_offsets[community + 1],
                    community, thread_map_keys, thread_map_weights,
                    thread_map_slots, num_entries)
                if node_to_community_weight < 0:
                    atomic_or(state.out_of_memory, True)
                    node_to_community_weight = 0

                # Write out the self-edge first, if there is one. Every edge
                # weight is positive, so a nonzero weight here means some node
                # in this community had an edge to another node in it, or to
                # itself. Then write out the remaining edges.
                row_threads[community] = local_thread_index
                row_offsets[community] = thread_data[global_slot].size()
                if node_to_community_weight != 0 and not append_edge(
                        thread_data[global_slot], thread_indices[global_slot],
                        <float> node_to_community_weight, community):
                    atomic_or(state.out_of_memory, True)
                for entry_index in range(num_entries):
                    slot = thread_map_slots[entry_index]
                    if not append_edge(
                            thread_data[global_slot],
                            thread_indices[global_slot],
                            <float> thread_map_weights[slot],
                            thread_map_keys[slot]):
                        atomic_or(state.out_of_memory, True)
                row_lengths[community] = \
                    thread_data[global_slot].size() - row_offsets[community]
                map_clear(thread_map_keys, thread_map_weights,
                          thread_map_slots, num_entries)
            if team_size == 1 or state.interrupted:
                break
        barrier(barrier_flags, team_size, local_thread_index, epoch)

        # Step 2
        if local_thread_index == 0:
            edges_written = state.edges_written
            for community in range(batch_start, batch_end):
                edges_written += row_lengths[community]
                next_indptr[community + 1] = edges_written
            state.edges_written = edges_written
            if checker.interrupted():
                state.interrupted = True
        barrier(barrier_flags, team_size, local_thread_index, epoch)

        if state.interrupted or state.out_of_memory:
            break

        first = batch_start + \
            <unsigned long long> (batch_end - batch_start) * \
            local_thread_index / team_size
        last = batch_start + \
            <unsigned long long> (batch_end - batch_start) * \
            (local_thread_index + 1) / team_size
        for community in range(first, last):
            source_slot = (team_start + row_threads[community]) * THREAD_STRIDE
            memcpy(next_data.data() + next_indptr[community],
                   thread_data[source_slot].data() + row_offsets[community],
                   row_lengths[community] * sizeof(float))
            memcpy(next_indices.data() + next_indptr[community],
                   thread_indices[source_slot].data() + row_offsets[community],
                   row_lengths[community] * sizeof(indices_type))
        barrier(barrier_flags, team_size, local_thread_index, epoch)
        batch_start = batch_end


cdef tuple leiden_parallel(const float[::1] data,
                           const indices_type[::1] indices,
                           const indptr_type[::1] indptr,
                           const unsigned[:, ::1] neighbors,
                           unsigned[:, ::1] final_communities,
                           const float[::1] resolutions,
                           unsigned[::1] num_final_communities,
                           const unsigned min_cluster_size,
                           const long long seed,
                           const bint verbose,
                           const unsigned num_threads):
    # Deterministic parallel Leiden clustering (also used when `num_threads=1`
    # and `match_parallel=True`). When clustering multiple resolutions on many
    # cores, partitions the threads into flat concurrent teams inside one
    # OpenMP parallel region (keeping barriers and NUMA allocations local to
    # each team) while sharing the read-only iteration-0 coloring and
    # fixed-point weighted degrees (and replicating the read-only iteration-0
    # edge arrays once per physical CPU socket on multi-socket servers,
    # matching `snn.pyx`). So the result depends on `seed`, but not on
    # `num_threads`.

    cdef unsigned i, num_barrier_rounds, thread_index, num_colors, socket, \
        max_teams, num_teams, num_resolution_rounds, max_team_size, \
        team_index, team_size, k, team_start, local_thread_index, \
        global_slot, resolution_next, resolution_index, leiden_iteration, \
        community_row, group_row, next_indptr_row, num_blocks, block, \
        num_refined_communities, root, community, next_edge_buffer, \
        num_resolutions = resolutions.shape[0], \
        num_sockets = numa_num_sockets(), original_num_colors = 0, \
        next_resolution = 0
    cdef unsigned long long epoch, start, end, num_nodes, first, last, \
        num_edges, num_cells = indptr.shape[0] - 1, \
        total_edges = indptr[num_cells]
    cdef indptr_type j
    cdef float resolution
    cdef double weighted_degree, scale, scaled_resolution, \
        scaled_resolution_fixed, total_weighted_degree = 0
    cdef int exponent
    cdef bint replicate_edges, replica_ok, too_large, self_neighbors
    cdef str error_message
    cdef SigintChecker checker

    cdef numa_vector[double] original_weighted_degrees_buffer = \
        numa_vector[double](num_threads)
    cdef numa_vector[long_long_] \
        original_weighted_degrees_fixed_buffer = \
            numa_vector[long_long_](num_threads), \
        weighted_degrees_fixed_buffer = numa_vector[long_long_](num_threads), \
        community_weights_fixed_buffer = numa_vector[long_long_](num_threads)
    cdef numa_vector[unsigned_] \
        original_color_order_buffer = numa_vector[unsigned_](num_threads), \
        original_blocks_buffer = numa_vector[unsigned_](num_threads), \
        init_colors_buffer = numa_vector[unsigned_](num_threads), \
        init_uncolored_buffer = numa_vector[unsigned_](num_threads), \
        init_ready_buffer = numa_vector[unsigned_](num_threads), \
        communities_and_members_buffer = numa_vector[unsigned_](num_threads), \
        refined_communities_buffer = numa_vector[unsigned_](num_threads), \
        group_offsets_buffer = numa_vector[unsigned_](num_threads), \
        contiguous_buffer = numa_vector[unsigned_](num_threads), \
        row_threads_buffer = numa_vector[unsigned_](num_threads)
    cdef numa_vector[char] \
        active_buffer = numa_vector[char](num_threads), \
        dirty_buffer = numa_vector[char](num_threads)
    cdef numa_vector[indptr_type] indptr_pair_buffer = \
        numa_vector[indptr_type](num_threads)
    cdef uninitialized_vector[unsigned_] original_color_offsets, \
        original_block_offsets, original_block_to_color
    cdef double[::1] original_weighted_degrees
    cdef long long[::1] original_weighted_degrees_fixed
    cdef unsigned[::1] original_color_order, original_blocks, init_colors, \
        init_uncolored, init_ready
    cdef unsigned long long[::1] init_thread_counts
    cdef int[::1] statuses
    cdef unsigned[:, ::1] communities_and_members, refined_communities_all, \
        group_offsets_all, contiguous_all, row_threads_all, chunk_sums_all, \
        work_cursors_all
    cdef long long[:, ::1] weighted_degrees_fixed_all, \
        community_weights_fixed_all, row_offsets_all
    cdef unsigned long long[:, ::1] thread_counts_all
    cdef char[:, ::1] active_all, dirty_all
    cdef indptr_type[:, ::1] indptr_pair
    cdef vector[unsigned] init_thread_positions, team_starts, thread_to_team, \
        thread_to_local, chunk_sums_buffer, work_cursors_buffer
    cdef vector[int] statuses_buffer
    cdef vector[unsigned_long_long_] init_barrier_flags, \
        init_thread_counts_buffer, init_color_bitsets, thread_counts_buffer
    cdef vector[TeamState] team_states
    cdef TeamState init_state
    cdef vector[numa_vector[float]] replica_data, supergraph_data_buffers
    cdef vector[numa_vector[indices_type]] replica_indices, \
        supergraph_indices_buffers
    cdef vector[uninitialized_vector[unsigned_]] thread_ready, color_offsets, \
        block_offsets, block_to_color
    cdef vector[uninitialized_vector[char]] color_dirty
    cdef vector[uninitialized_vector[unsigned_long_long_]] moved_pairs
    cdef vector[uninitialized_vector[long_long_]] moved_weights
    cdef vector[uninitialized_vector[float]] thread_data
    cdef vector[uninitialized_vector[indices_type]] thread_indices
    cdef vector[vector[unsigned_long_long_]] barrier_flags, color_bitsets
    cdef vector[vector[unsigned]] thread_positions, map_keys, map_slots
    cdef vector[vector[double]] map_weights
    cdef vector[const float*] socket_data_pointers
    cdef vector[const indices_type*] socket_indices_pointers
    cdef const float* current_data_pointer
    cdef const indices_type* current_indices_pointer
    cdef const indptr_type* current_indptr_pointer

    # Get the weighted degree (total edge weight) of each cell in the SNN
    # graph, and `2m`, twice the total edge weight (summed sequentially so
    # rounding doesn't depend on `num_threads`)
    original_weighted_degrees_buffer.resize(num_cells)
    original_weighted_degrees = \
        <double[:num_cells]> original_weighted_degrees_buffer.data()
    for i in prange(num_cells, nogil=True, num_threads=num_threads):
        weighted_degree = 0
        for j in range(indptr[i], indptr[i + 1]):
            weighted_degree = weighted_degree + <double> data[j]
        original_weighted_degrees[i] = weighted_degree
    for i in range(num_cells):
        total_weighted_degree += original_weighted_degrees[i]

    # The parallel move phase tracks weighted degrees and community weights in
    # fixed point, as 64-bit integers in units of `1 / scale`, so that updating
    # community weights in parallel with atomics gives the same result
    # regardless of the order of the updates. Choose `scale` to be a power of 2
    # such that `2m * scale < 2^61`, so no community weight can overflow.
    frexp(total_weighted_degree, &exponent)
    scale = ldexp(1, 61 - exponent)
    original_weighted_degrees_fixed_buffer.resize(num_cells)
    original_weighted_degrees_fixed = \
        <long long[:num_cells]> original_weighted_degrees_fixed_buffer.data()
    for i in prange(num_cells, nogil=True, num_threads=num_threads):
        original_weighted_degrees_fixed[i] = \
            llround(original_weighted_degrees[i] * scale)
    original_weighted_degrees_buffer.clear()

    # Color and sort the input (iteration-0) graph once across all
    # `num_threads`. This depends only on the input graph and `seed` (not on
    # `resolution`), so all resolutions share these read-only arrays.
    original_color_order_buffer.resize(num_cells)
    original_blocks_buffer.resize(num_cells)
    init_colors_buffer.resize(num_cells)
    init_uncolored_buffer.resize(num_cells)
    init_ready_buffer.resize(num_cells)
    original_color_order = \
        <unsigned[:num_cells]> original_color_order_buffer.data()
    original_blocks = <unsigned[:num_cells]> original_blocks_buffer.data()
    init_colors = <unsigned[:num_cells]> init_colors_buffer.data()
    init_uncolored = <unsigned[:num_cells]> init_uncolored_buffer.data()
    init_ready = <unsigned[:num_cells]> init_ready_buffer.data()

    num_barrier_rounds = 0
    while (1U << num_barrier_rounds) < num_threads:
        num_barrier_rounds += 1
    init_barrier_flags.assign(
        num_barrier_rounds * num_threads * THREAD_STRIDE, 0)
    init_thread_counts_buffer.assign(num_threads * THREAD_STRIDE, 0)
    init_thread_counts = \
        <unsigned long long[:num_threads * THREAD_STRIDE]> \
        init_thread_counts_buffer.data()
    thread_ready.resize(num_threads * THREAD_STRIDE)
    init_state.out_of_memory = False
    init_state.interrupted = False
    init_state.num_colors = 0

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        epoch = 0
        num_colors = team_color_and_block(
            &indices[0], &indptr[0], num_cells, 0, seed, init_colors,
            init_uncolored, init_ready, original_color_order, original_blocks,
            original_color_offsets, original_block_offsets,
            original_block_to_color, init_thread_counts, init_barrier_flags,
            init_color_bitsets, init_thread_positions, thread_ready,
            init_state, 0, thread_index, num_threads, epoch, checker)
        if thread_index == 0:
            init_state.num_colors = num_colors
    init_colors_buffer.clear()
    init_uncolored_buffer.clear()
    init_ready_buffer.clear()
    init_barrier_flags.clear()
    init_thread_counts_buffer.clear()
    init_color_bitsets.clear()
    init_thread_positions.clear()
    if init_state.interrupted:
        return False, False
    original_num_colors = init_state.num_colors
    if init_state.out_of_memory or original_num_colors == 0:
        raise MemoryError

    # On multi-socket servers with multiple resolutions, replicate the
    # read-only iteration-0 edge arrays once per physical CPU socket
    # (`MPOL_INTERLEAVE` across that socket's NUMA nodes) so teams don't
    # saturate inter-socket links during sweeps. Fall back gracefully to the
    # shared arrays if allocation fails.
    socket_data_pointers.resize(num_sockets)
    socket_indices_pointers.resize(num_sockets)
    for socket in range(num_sockets):
        socket_data_pointers[socket] = &data[0]
        socket_indices_pointers[socket] = &indices[0]

    replicate_edges = num_sockets > 1 and num_threads > 1 and \
        num_resolutions > 1
    if replicate_edges:
        replica_ok = True
        replica_data.reserve(num_sockets)
        replica_indices.reserve(num_sockets)
        for socket in range(num_sockets):
            replica_data.push_back(numa_vector[float](num_threads, socket))
            replica_indices.push_back(
                numa_vector[indices_type](num_threads, socket))
            if not replica_data[socket].try_resize(total_edges) or \
                    not replica_indices[socket].try_resize(total_edges):
                replica_ok = False
                break
        if replica_ok:
            for thread_index in prange(num_threads, nogil=True,
                                       num_threads=num_threads):
                start = total_edges * thread_index / num_threads
                end = total_edges * (thread_index + 1) / num_threads
                for socket in range(num_sockets):
                    memcpy(replica_data[socket].data() + start, &data[start],
                           (end - start) * sizeof(float))
                    memcpy(replica_indices[socket].data() + start,
                           &indices[start],
                           (end - start) * sizeof(indices_type))
            for socket in range(num_sockets):
                socket_data_pointers[socket] = replica_data[socket].data()
                socket_indices_pointers[socket] = \
                    replica_indices[socket].data()
        else:
            replicate_edges = False
            replica_data.clear()
            replica_indices.clear()

    # Partition threads into concurrent teams when clustering multiple
    # resolutions on >= 24 threads (at least 6 threads per team), choosing the
    # fewest teams that achieve the same number of resolution rounds
    # (`num_resolution_rounds`) so no team sits idle on the final round
    max_teams = min(num_resolutions, num_threads / 6)
    if verbose or max_teams < 2 or num_threads < 24:
        num_teams = 1
    else:
        num_resolution_rounds = (num_resolutions + max_teams - 1) / max_teams
        num_teams = (num_resolutions + num_resolution_rounds - 1) / \
            num_resolution_rounds

    team_starts.resize(num_teams + 1)
    max_team_size = 0
    for team_index in range(num_teams + 1):
        team_starts[team_index] = num_threads * team_index / num_teams
        if team_index > 0:
            max_team_size = max(
                max_team_size,
                team_starts[team_index] - team_starts[team_index - 1])
    thread_to_team.resize(num_threads)
    thread_to_local.resize(num_threads)
    team_states.resize(num_teams)

    # Allocate per-team 2D buffers using `numa_vector` (`MPOL_LOCAL` on Linux),
    # so physical pages are first-touched on each team's own NUMA nodes when
    # the team initializes its row. Within each team:
    # - `communities_and_members` holds two rows per team that swap roles
    #   between `communities` and `group_members` (`colors` during coloring) on
    #   every Leiden iteration
    # - `contiguous_all` is shared by `contiguous` (refinement), `row_lengths`
    #   (aggregation), `community_sizes` (final merge), and `uncolored_counts`
    #   (coloring)
    # - `group_offsets_all` is shared by `group_offsets` (aggregation),
    #   `original_to_contiguous` (final merge), and `ready_frontier` /
    #   `color_order` (iteration >= 1 coloring)
    # - `refined_communities_all` holds `refined_communities` and `blocks`
    # - `community_weights_fixed_all` (move & refinement) and `row_offsets_all`
    #   (aggregation) share `community_weights_fixed_buffer`
    communities_and_members_buffer.resize(
        <unsigned long long> 2 * num_teams * num_cells)
    refined_communities_buffer.resize(
        <unsigned long long> num_teams * num_cells)
    group_offsets_buffer.resize(
        <unsigned long long> num_teams * (num_cells + 1))
    contiguous_buffer.resize(<unsigned long long> num_teams * num_cells)
    row_threads_buffer.resize(<unsigned long long> num_teams * num_cells)
    weighted_degrees_fixed_buffer.resize(
        <unsigned long long> num_teams * num_cells)
    community_weights_fixed_buffer.resize(
        <unsigned long long> num_teams * num_cells)
    active_buffer.resize(<unsigned long long> num_teams * num_cells)
    dirty_buffer.resize(<unsigned long long> num_teams * num_cells)
    indptr_pair_buffer.resize(
        <unsigned long long> 2 * num_teams * (num_cells + 1))

    communities_and_members = <unsigned[:2 * num_teams, :num_cells]> \
        communities_and_members_buffer.data()
    refined_communities_all = <unsigned[:num_teams, :num_cells]> \
        refined_communities_buffer.data()
    group_offsets_all = <unsigned[:num_teams, :num_cells + 1]> \
        group_offsets_buffer.data()
    contiguous_all = <unsigned[:num_teams, :num_cells]> \
        contiguous_buffer.data()
    row_threads_all = <unsigned[:num_teams, :num_cells]> \
        row_threads_buffer.data()
    weighted_degrees_fixed_all = <long long[:num_teams, :num_cells]> \
        weighted_degrees_fixed_buffer.data()
    community_weights_fixed_all = <long long[:num_teams, :num_cells]> \
        community_weights_fixed_buffer.data()
    row_offsets_all = community_weights_fixed_all
    active_all = <char[:num_teams, :num_cells]> active_buffer.data()
    dirty_all = <char[:num_teams, :num_cells]> dirty_buffer.data()
    indptr_pair = <indptr_type[:2 * num_teams, :num_cells + 1]> \
        indptr_pair_buffer.data()

    thread_counts_buffer.assign(num_teams * max_team_size * THREAD_STRIDE, 0)
    chunk_sums_buffer.resize(num_teams * (max_team_size + 1))
    work_cursors_buffer.assign(num_teams * max_team_size * THREAD_STRIDE, 0)
    thread_counts_all = \
        <unsigned long long[:num_teams, :max_team_size * THREAD_STRIDE]> \
        thread_counts_buffer.data()
    chunk_sums_all = <unsigned[:num_teams, :max_team_size + 1]> \
        chunk_sums_buffer.data()
    work_cursors_all = <unsigned[:num_teams, :max_team_size * THREAD_STRIDE]> \
        work_cursors_buffer.data()

    # Per-thread flat buffers (indexed by `thread_index * THREAD_STRIDE`),
    # plus per-team variable-size color and ping-pong edge buffers
    moved_pairs.resize(num_threads * THREAD_STRIDE)
    moved_weights.resize(num_threads * THREAD_STRIDE)
    thread_data.resize(num_threads * THREAD_STRIDE)
    thread_indices.resize(num_threads * THREAD_STRIDE)
    map_keys.resize(num_threads * THREAD_STRIDE)
    map_weights.resize(num_threads * THREAD_STRIDE)
    map_slots.resize(num_threads * THREAD_STRIDE)

    color_offsets.resize(num_teams)
    block_offsets.resize(num_teams)
    block_to_color.resize(num_teams)
    color_dirty.resize(num_teams)
    barrier_flags.resize(num_teams)
    color_bitsets.resize(num_teams)
    thread_positions.resize(num_teams)
    supergraph_data_buffers.reserve(2 * num_teams)
    supergraph_indices_buffers.reserve(2 * num_teams)
    for team_index in range(num_teams):
        team_size = team_starts[team_index + 1] - team_starts[team_index]
        num_barrier_rounds = 0
        while (1U << num_barrier_rounds) < team_size:
            num_barrier_rounds += 1
        barrier_flags[team_index].assign(
            num_barrier_rounds * team_size * THREAD_STRIDE, 0)
        for k in range(2):
            supergraph_data_buffers.push_back(numa_vector[float](team_size))
            supergraph_indices_buffers.push_back(
                numa_vector[indices_type](team_size))
        for thread_index in range(team_starts[team_index],
                                  team_starts[team_index + 1]):
            thread_to_team[thread_index] = team_index
            thread_to_local[thread_index] = \
                thread_index - team_starts[team_index]

    # Per-resolution status: 0 = ok, 1 = OOM, 2 = converged on iteration 0
    statuses_buffer.assign(num_resolutions, 0)
    statuses = <int[:num_resolutions]> statuses_buffer.data()

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        team_index = thread_to_team[thread_index]
        team_start = team_starts[team_index]
        local_thread_index = thread_to_local[thread_index]
        team_size = team_starts[team_index + 1] - team_start
        global_slot = thread_index * THREAD_STRIDE
        socket = numa_current_socket() if replicate_edges else 0
        epoch = 0

        map_keys[global_slot].assign(1024, UINT_MAX)
        map_weights[global_slot].resize(1024)
        map_slots[global_slot].resize(512)

        while True:
            if local_thread_index == 0:
                resolution_next = 0
                atomic_capture_add(resolution_next, next_resolution, 1)
                team_states[team_index].current_resolution = \
                    resolution_next - 1
                team_states[team_index].out_of_memory = False
                team_states[team_index].interrupted = checker.interrupted()
            barrier(barrier_flags[team_index], team_size, local_thread_index,
                    epoch)
            resolution_index = team_states[team_index].current_resolution
            if resolution_index >= num_resolutions or \
                    team_states[team_index].interrupted:
                break

            resolution = resolutions[resolution_index]
            if verbose and local_thread_index == 0 and num_resolutions > 1:
                with gil:
                    print(f'\nClustering at resolution = {resolution:g}:')

            scaled_resolution = resolution / total_weighted_degree
            scaled_resolution_fixed = scaled_resolution / (scale * scale)

            current_data_pointer = socket_data_pointers[socket]
            current_indices_pointer = socket_indices_pointers[socket]
            current_indptr_pointer = &indptr[0]

            start = num_cells * local_thread_index / team_size
            end = num_cells * (local_thread_index + 1) / team_size
            for i in range(start, end):
                communities_and_members[2 * team_index, i] = i
            barrier(barrier_flags[team_index], team_size, local_thread_index,
                    epoch)

            leiden_iteration = 0
            num_nodes = num_cells

            while True:
                # 1) Move phase:
                #    Color the graph so that no two neighbors share a color (on
                #    iteration 0, reuse the shared input-graph coloring), then
                #    visit the colors in order. Within a color, active nodes
                #    are evaluated in parallel: since no two of them are
                #    neighbors, each node sees the same neighbor communities as
                #    in a sequential sweep color by color, and fixed-point
                #    community weights are updated at the end of each color.
                if verbose and local_thread_index == 0:
                    with gil:
                        print(f'Leiden iteration {leiden_iteration:,}, '
                              f'move phase: {num_nodes:,} nodes')

                community_row = 2 * team_index + (leiden_iteration & 1)
                group_row = community_row ^ 1
                next_indptr_row = 2 * team_index + (leiden_iteration & 1)

                if leiden_iteration == 0:
                    num_colors = original_num_colors
                    num_blocks = original_block_offsets[num_colors]
                else:
                    num_colors = team_color_and_block(
                        current_indices_pointer, current_indptr_pointer,
                        num_nodes, leiden_iteration, seed,
                        communities_and_members[group_row],
                        contiguous_all[team_index],
                        group_offsets_all[team_index],
                        group_offsets_all[team_index],
                        refined_communities_all[team_index],
                        color_offsets[team_index], block_offsets[team_index],
                        block_to_color[team_index],
                        thread_counts_all[team_index],
                        barrier_flags[team_index], color_bitsets[team_index],
                        thread_positions[team_index], thread_ready,
                        team_states[team_index], team_start,
                        local_thread_index, team_size, epoch, checker)
                    if num_colors == 0:
                        if team_states[team_index].out_of_memory and \
                                local_thread_index == 0:
                            statuses[resolution_index] = 1
                        break
                    num_blocks = block_offsets[team_index][num_colors]

                if local_thread_index == 0:
                    if not color_dirty[team_index].try_resize(num_colors):
                        team_states[team_index].out_of_memory = True
                    else:
                        fill(color_dirty[team_index].data(),
                             color_dirty[team_index].data() + num_colors, 1)
                barrier(barrier_flags[team_index], team_size,
                        local_thread_index, epoch)
                if team_states[team_index].out_of_memory:
                    if local_thread_index == 0:
                        statuses[resolution_index] = 1
                    break

                first = num_blocks * local_thread_index / team_size
                last = num_blocks * (local_thread_index + 1) / team_size
                for block in range(first, last):
                    dirty_all[team_index, block] = 1

                # Initialize fixed-point community weights and activate all
                # nodes
                start = num_nodes * local_thread_index / team_size
                end = num_nodes * (local_thread_index + 1) / team_size
                if leiden_iteration == 0:
                    for i in range(start, end):
                        community_weights_fixed_all[team_index, i] = \
                            original_weighted_degrees_fixed[i]
                        active_all[team_index, i] = 1
                    team_run_sweeps(
                        current_data_pointer, current_indices_pointer,
                        current_indptr_pointer, 0,
                        communities_and_members[community_row],
                        original_weighted_degrees_fixed,
                        community_weights_fixed_all[team_index],
                        scaled_resolution_fixed, original_color_order,
                        original_blocks, original_color_offsets,
                        original_block_offsets, original_block_to_color,
                        active_all[team_index], dirty_all[team_index],
                        color_dirty[team_index], num_nodes, num_colors,
                        thread_counts_all[team_index],
                        work_cursors_all[team_index],
                        barrier_flags[team_index], moved_pairs[global_slot],
                        moved_weights[global_slot], map_keys[global_slot],
                        map_weights[global_slot], map_slots[global_slot],
                        team_states[team_index], local_thread_index, team_size,
                        epoch, checker)
                else:
                    first = num_cells * local_thread_index / team_size
                    last = num_cells * (local_thread_index + 1) / team_size
                    for i in range(first, last):
                        community_weights_fixed_all[team_index, i] = 0
                    barrier(barrier_flags[team_index], team_size,
                            local_thread_index, epoch)
                    for i in range(start, end):
                        atomic_add(
                            community_weights_fixed_all[
                                team_index,
                                communities_and_members[community_row, i]],
                            weighted_degrees_fixed_all[team_index, i])
                        active_all[team_index, i] = 1
                    team_run_sweeps(
                        current_data_pointer, current_indices_pointer,
                        current_indptr_pointer, leiden_iteration,
                        communities_and_members[community_row],
                        weighted_degrees_fixed_all[team_index],
                        community_weights_fixed_all[team_index],
                        scaled_resolution_fixed, group_offsets_all[team_index],
                        refined_communities_all[team_index],
                        color_offsets[team_index], block_offsets[team_index],
                        block_to_color[team_index], active_all[team_index],
                        dirty_all[team_index], color_dirty[team_index],
                        num_nodes, num_colors, thread_counts_all[team_index],
                        work_cursors_all[team_index],
                        barrier_flags[team_index], moved_pairs[global_slot],
                        moved_weights[global_slot], map_keys[global_slot],
                        map_weights[global_slot], map_slots[global_slot],
                        team_states[team_index], local_thread_index, team_size,
                        epoch, checker)

                if team_states[team_index].out_of_memory:
                    if local_thread_index == 0:
                        statuses[resolution_index] = 1
                    break
                if team_states[team_index].interrupted:
                    break

                # If no nodes moved during this Leiden iteration's move phase,
                # we have globally converged: map each cell's refined community
                # through the supergraph's final `communities`, then finalize
                # contiguous cluster labels after the parallel region
                if thread_counts_all[team_index, 2] == 0:
                    if leiden_iteration == 0:
                        if local_thread_index == 0:
                            statuses[resolution_index] = 2
                        break
                    first = num_cells * local_thread_index / team_size
                    last = num_cells * (local_thread_index + 1) / team_size
                    for i in range(first, last):
                        final_communities[resolution_index, i] = \
                            communities_and_members[
                                community_row,
                                final_communities[resolution_index, i]]
                    barrier(barrier_flags[team_index], team_size,
                            local_thread_index, epoch)
                    break

                # 2) Refinement phase:
                #    Refine the communities found in the move phase by allowing
                #    them to be broken up into smaller communities (see
                #    `leiden_serial()` and `team_run_refinement()`).
                if verbose and local_thread_index == 0:
                    with gil:
                        print(f'Leiden iteration {leiden_iteration:,}, '
                              f'refinement')

                start = num_nodes * local_thread_index / team_size
                end = num_nodes * (local_thread_index + 1) / team_size
                for i in range(start, end):
                    refined_communities_all[team_index, i] = i
                    community_weights_fixed_all[team_index, i] = \
                        original_weighted_degrees_fixed[i] \
                        if leiden_iteration == 0 else \
                        weighted_degrees_fixed_all[team_index, i]
                barrier(barrier_flags[team_index], team_size,
                        local_thread_index, epoch)
                if leiden_iteration == 0:
                    team_run_refinement(
                        current_data_pointer, current_indices_pointer,
                        current_indptr_pointer, 0,
                        communities_and_members[community_row],
                        refined_communities_all[team_index],
                        original_weighted_degrees_fixed,
                        community_weights_fixed_all[team_index],
                        scaled_resolution_fixed, original_color_order,
                        original_color_offsets, num_colors,
                        work_cursors_all[team_index],
                        barrier_flags[team_index], moved_pairs[global_slot],
                        moved_weights[global_slot], map_keys[global_slot],
                        map_weights[global_slot], map_slots[global_slot],
                        team_states[team_index], local_thread_index, team_size,
                        epoch, checker)
                else:
                    team_run_refinement(
                        current_data_pointer, current_indices_pointer,
                        current_indptr_pointer, leiden_iteration,
                        communities_and_members[community_row],
                        refined_communities_all[team_index],
                        weighted_degrees_fixed_all[team_index],
                        community_weights_fixed_all[team_index],
                        scaled_resolution_fixed, group_offsets_all[team_index],
                        color_offsets[team_index], num_colors,
                        work_cursors_all[team_index],
                        barrier_flags[team_index], moved_pairs[global_slot],
                        moved_weights[global_slot], map_keys[global_slot],
                        map_weights[global_slot], map_slots[global_slot],
                        team_states[team_index], local_thread_index, team_size,
                        epoch, checker)

                if team_states[team_index].out_of_memory:
                    if local_thread_index == 0:
                        statuses[resolution_index] = 1
                    break
                if team_states[team_index].interrupted:
                    break

                # Relabel refined communities to contiguous integers in
                # ascending order of root, and set up the supergraph's
                # `communities` (in `group_row`, which becomes `community_row`
                # on the next iteration) and `weighted_degrees_fixed`
                for i in range(start, end):
                    contiguous_all[team_index, i] = \
                        refined_communities_all[team_index, i] == i
                barrier(barrier_flags[team_index], team_size,
                        local_thread_index, epoch)
                team_inclusive_scan(
                    contiguous_all[team_index], num_nodes,
                    chunk_sums_all[team_index], barrier_flags[team_index],
                    local_thread_index, team_size, epoch)
                num_refined_communities = \
                    contiguous_all[team_index, num_nodes - 1]

                for i in range(start, end):
                    root = refined_communities_all[team_index, i]
                    community = contiguous_all[team_index, root] - 1
                    refined_communities_all[team_index, i] = community
                    if leiden_iteration == 0:
                        final_communities[resolution_index, i] = community
                    if root == i:
                        communities_and_members[group_row, community] = \
                            communities_and_members[community_row, i]
                        weighted_degrees_fixed_all[team_index, community] = \
                            community_weights_fixed_all[team_index, i]
                barrier(barrier_flags[team_index], team_size,
                        local_thread_index, epoch)

                # 3) Aggregation phase:
                #    Aggregate the graph into a "supergraph" where each refined
                #    community becomes a node, and edge weights are summed
                #    across inter-community edges.
                if verbose and local_thread_index == 0:
                    with gil:
                        print(f'Leiden iteration {leiden_iteration:,}, '
                              f'aggregation')

                # Set up ping-pong edge buffers for the supergraph, since the
                # current graph is read while the supergraph is written
                next_edge_buffer = 2 * team_index + (leiden_iteration & 1)
                if local_thread_index == 0:
                    num_edges = min(
                        <unsigned long long> num_refined_communities *
                        num_refined_communities,
                        <unsigned long long> current_indptr_pointer[num_nodes])
                    if supergraph_data_buffers[next_edge_buffer].size() < \
                            num_edges:
                        if not supergraph_data_buffers[
                                next_edge_buffer].try_resize(num_edges) or \
                                not supergraph_indices_buffers[
                                    next_edge_buffer].try_resize(num_edges):
                            team_states[team_index].out_of_memory = True
                barrier(barrier_flags[team_index], team_size,
                        local_thread_index, epoch)
                if team_states[team_index].out_of_memory:
                    if local_thread_index == 0:
                        statuses[resolution_index] = 1
                    break

                if leiden_iteration > 0:
                    first = num_cells * local_thread_index / team_size
                    last = num_cells * (local_thread_index + 1) / team_size
                    for i in range(first, last):
                        final_communities[resolution_index, i] = \
                            refined_communities_all[
                                team_index,
                                final_communities[resolution_index, i]]
                    barrier(barrier_flags[team_index], team_size,
                            local_thread_index, epoch)

                # Group nodes by refined community (into `community_row`, which
                # is free now because the next iteration's `communities` were
                # written to `group_row`) and build the supergraph in batches
                team_group_by_label(
                    refined_communities_all[team_index], num_nodes,
                    num_refined_communities, group_offsets_all[team_index],
                    communities_and_members[community_row],
                    chunk_sums_all[team_index],
                    team_states[team_index].next_work,
                    barrier_flags[team_index], local_thread_index, team_size,
                    epoch)
                team_aggregate_graph(
                    current_data_pointer, current_indices_pointer,
                    current_indptr_pointer, leiden_iteration,
                    refined_communities_all[team_index],
                    group_offsets_all[team_index],
                    communities_and_members[community_row],
                    num_refined_communities,
                    supergraph_data_buffers[next_edge_buffer],
                    supergraph_indices_buffers[next_edge_buffer],
                    indptr_pair[next_indptr_row], row_threads_all[team_index],
                    row_offsets_all[team_index], contiguous_all[team_index],
                    thread_data, thread_indices, map_keys[global_slot],
                    map_weights[global_slot], map_slots[global_slot],
                    barrier_flags[team_index], team_states[team_index],
                    team_start, local_thread_index, team_size, epoch, checker)

                if team_states[team_index].out_of_memory:
                    if local_thread_index == 0:
                        statuses[resolution_index] = 1
                    break
                if team_states[team_index].interrupted:
                    break

                current_data_pointer = \
                    supergraph_data_buffers[next_edge_buffer].data()
                current_indices_pointer = \
                    supergraph_indices_buffers[next_edge_buffer].data()
                current_indptr_pointer = &indptr_pair[next_indptr_row, 0]
                num_nodes = num_refined_communities
                leiden_iteration = leiden_iteration + 1

    for resolution_index in range(num_resolutions):
        if statuses[resolution_index] == 1:
            raise MemoryError
        elif statuses[resolution_index] == 2:
            error_message = 'every cell ended up in a cluster by itself'
            if resolutions[resolution_index] > <float> 1:
                error_message += '; consider decreasing resolution'
            raise ValueError(error_message)
        too_large, self_neighbors = finalize_clusters(
            final_communities[resolution_index], neighbors,
            refined_communities_all[0], contiguous_all[0],
            group_offsets_all[0], num_final_communities, resolution_index,
            resolutions[resolution_index], min_cluster_size, num_threads)
        if too_large or self_neighbors:
            return too_large, self_neighbors
    return False, False


def leiden(const float[::1] data,
           const indices_type[::1] indices,
           const int[::1] indptr32,
           const long long[::1] indptr64,
           const unsigned[:, ::1] neighbors,
           unsigned[:, ::1] final_communities,
           const float[::1] resolutions,
           unsigned[::1] num_final_communities,
           const unsigned min_cluster_size,
           const long long seed,
           const bint verbose,
           const bint match_parallel,
           const unsigned num_threads):
    if num_threads == 1 and not match_parallel:
        if sizeof(indices_type) == 8 or indptr32 is None:
            return leiden_serial(data, indices, indptr64, neighbors,
                                 final_communities, resolutions,
                                 num_final_communities, min_cluster_size, seed,
                                 verbose)
        else:
            return leiden_serial(data, indices, indptr32, neighbors,
                                 final_communities, resolutions,
                                 num_final_communities, min_cluster_size, seed,
                                 verbose)
    else:
        if sizeof(indices_type) == 8 or indptr32 is None:
            return leiden_parallel(data, indices, indptr64, neighbors,
                                   final_communities, resolutions,
                                   num_final_communities, min_cluster_size,
                                   seed, verbose, num_threads)
        else:
            return leiden_parallel(data, indices, indptr32, neighbors,
                                   final_communities, resolutions,
                                   num_final_communities, min_cluster_size,
                                   seed, verbose, num_threads)
