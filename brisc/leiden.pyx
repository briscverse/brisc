# Functionality for Leiden clustering

from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.limits cimport UINT_MAX
from libc.math cimport frexp, ldexp, llround
from libc.string cimport memcpy
from libcpp.vector cimport vector
from .cyutils cimport PREFETCH, THREAD_STRIDE, SigintChecker, atomic_add, \
    atomic_or, atomic_subtract, barrier, fill, randint, sort, srand
from .numa cimport numa_vector, uninitialized_vector
from .types cimport long_long_, signed_integer, unsigned_, unsigned_long_long_


cdef enum:
    # The parallel move phase's maximum number of sweeps
    MAX_SWEEPS = 1000
    # Run a sweep on a single thread when the previous sweep evaluated fewer
    # than this many nodes per color, since then synchronizing threads (twice
    # per color) would take longer than the evaluations themselves
    SEQUENTIAL_SWEEP_EVALUATIONS_PER_COLOR = 16
    # Each color's nodes are split into blocks of this many nodes; a block is
    # skipped if none of its nodes are active
    BLOCK_SIZE = 64
    # The aggregation phase builds the supergraph's rows in this many waves,
    # so its per-thread row buffers only ever hold about this fraction of the
    # supergraph
    NUM_AGGREGATION_WAVES = 16


cdef inline unsigned next_pow2_minus_1(unsigned x) noexcept nogil:
    x |= x >> 1
    x |= x >> 2
    x |= x >> 4
    x |= x >> 8
    x |= x >> 16
    return x


cdef inline unsigned long long mix(unsigned long long x) noexcept nogil:
    # The SplitMix64 finalizer: a bijection on 64-bit integers that scrambles
    # every input bit into every output bit
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL
    return x ^ (x >> 31)


# `append_edge()`, `map_grow()` and `map_add()` allocate memory inside parallel
# regions. When a parallel region contains a call that can raise an exception,
# Cython makes every thread acquire the GIL at the start of the region, which
# costs milliseconds per region with hundreds of threads. So these functions
# are `noexcept`: if an allocation fails, Cython prints the `MemoryError` and
# the function returns `False`, and the caller sets `out_of_memory` so that
# `leiden()` can raise `MemoryError` once the parallel region is over.

cdef inline bint append_edge(uninitialized_vector[float]& thread_data,
                             uninitialized_vector[signed_integer]& \
                                 thread_indices,
                             const float weight,
                             const signed_integer index) noexcept nogil:
    thread_data.push_back(weight)
    thread_indices.push_back(index)
    return True


cdef inline unsigned decrement(unsigned& counter) noexcept nogil:
    # Atomically decrement `counter` and return its new value
    cdef unsigned result = 0
    atomic_subtract(result, counter, 1)
    return result


# Each thread's scratch space for tallying the total edge weight from a node
# (or a group of nodes) to each community it's connected to: an open-addressing
# hash table with linear probing, stored in three arrays. `keys[slot]` is the
# community in each slot (`UINT_MAX` for empty slots) and `weights[slot]` is
# its total edge weight; the number of slots is a power of 2. `slots` lists the
# occupied slots in order of first insertion, so iterating over it visits
# communities in the order a sequential scan over the node's edges first
# encounters them. This makes ties break the same way as in a scan over a dense
# array indexed by community, and makes clearing the table proportional to its
# occupancy.

cdef inline unsigned map_find(vector[unsigned]& keys,
                              const unsigned key) noexcept nogil:
    # Return the slot holding `key`, or the empty slot where it would go.
    # Fibonacci hashing: multiply the key by 2^32 / phi, and take the top bits
    # of the result (by multiplying it by the number of slots and keeping the
    # top 32 bits of the product).
    cdef unsigned mask = keys.size() - 1, \
        slot = (key * 2654435769U) * keys.size() >> 32
    while keys[slot] != key and keys[slot] != UINT_MAX:
        slot = (slot + 1) & mask
    return slot


cdef bint map_grow(vector[unsigned]& keys,
                   vector[double]& weights,
                   vector[unsigned]& slots) noexcept nogil:
    # Double the number of slots, preserving the insertion order. Build the
    # bigger table separately, so the table is left as is if this runs out of
    # memory.
    cdef vector[unsigned] grown_keys, grown_slots
    cdef vector[double] grown_weights
    cdef unsigned entry_index, old_slot, slot
    grown_keys.assign(2 * keys.size(), UINT_MAX)
    grown_weights.resize(2 * keys.size())
    grown_slots.reserve(keys.size())
    for entry_index in range(slots.size()):
        old_slot = slots[entry_index]
        slot = map_find(grown_keys, keys[old_slot])
        grown_keys[slot] = keys[old_slot]
        grown_weights[slot] = weights[old_slot]
        grown_slots.push_back(slot)
    keys.swap(grown_keys)
    weights.swap(grown_weights)
    slots.swap(grown_slots)
    return True


cdef inline bint map_add(vector[unsigned]& keys,
                         vector[double]& weights,
                         vector[unsigned]& slots,
                         const unsigned key,
                         const double weight) noexcept nogil:
    # Add `weight` to the total edge weight for `key`
    cdef unsigned slot = map_find(keys, key)
    if keys[slot] == key:
        weights[slot] += weight
        return True
    # Keep the load factor at most 1/2. `slots` has room for that many keys, so
    # `push_back()` only allocates when the table grows.
    if 2 * (slots.size() + 1) > keys.size():
        if not map_grow(keys, weights, slots):
            return False
        slot = map_find(keys, key)
    keys[slot] = key
    weights[slot] = weight
    slots.push_back(slot)
    return True


cdef inline void map_clear(vector[unsigned]& keys,
                           vector[unsigned]& slots) noexcept nogil:
    cdef unsigned entry_index
    for entry_index in range(slots.size()):
        keys[slots[entry_index]] = UINT_MAX
    slots.clear()


cdef int inclusive_scan(unsigned[::1] values, const unsigned long long n,
                        unsigned num_threads) except -1 nogil:
    # In-place inclusive prefix sum of `values[:n]`, in parallel. Integer
    # addition is associative, so the result doesn't depend on `num_threads`.
    cdef unsigned thread_index, running_sum
    cdef unsigned long long i, start, end
    cdef vector[unsigned] chunk_sums
    if num_threads > n / 65536 + 1:
        num_threads = n / 65536 + 1
    chunk_sums.resize(num_threads + 1)
    with parallel(num_threads=num_threads):
        thread_index = threadid()
        start = n * thread_index / num_threads
        end = n * (thread_index + 1) / num_threads
        running_sum = 0
        for i in range(start, end):
            running_sum = running_sum + values[i]
            values[i] = running_sum
        chunk_sums[thread_index + 1] = running_sum
    chunk_sums[0] = 0
    for thread_index in range(num_threads):
        chunk_sums[thread_index + 1] += chunk_sums[thread_index]
    with parallel(num_threads=num_threads):
        thread_index = threadid()
        if thread_index > 0:
            start = n * thread_index / num_threads
            end = n * (thread_index + 1) / num_threads
            running_sum = chunk_sums[thread_index]
            for i in range(start, end):
                values[i] = values[i] + running_sum
    return 0


cdef int group_by_label(const unsigned[::1] labels,
                        const unsigned long long num_items,
                        const unsigned long long num_labels,
                        unsigned[::1] offsets,
                        unsigned[::1] members,
                        const unsigned num_threads) except -1 nogil:
    # Group the items `0, ..., num_items - 1` by their label in
    # `[0, num_labels)`: afterwards, the items with label `label` are
    # `members[offsets[label]:offsets[label + 1]]`, in ascending order.
    # `offsets` must have room for `num_labels + 1` elements. Counting is done
    # with atomics (so it doesn't need per-thread histograms, which would be
    # prohibitively large with millions of labels) and each group is sorted
    # afterwards, so the result doesn't depend on `num_threads`.
    cdef unsigned long long item, label
    for label in prange(num_labels + 1, num_threads=num_threads):
        offsets[label] = 0
    for item in prange(num_items, num_threads=num_threads):
        atomic_add(offsets[labels[item]], 1)
    # Take inclusive prefix sums, so each label's entry holds the end of its
    # range, then place items by decrementing it: afterwards, each label's
    # entry holds the start of its range
    inclusive_scan(offsets, num_labels, num_threads)
    offsets[num_labels] = num_items
    for item in prange(num_items, num_threads=num_threads):
        members[decrement(offsets[labels[item]])] = item
    for label in prange(num_labels, num_threads=num_threads,
                        schedule='guided'):
        if offsets[label + 1] - offsets[label] > 1:
            sort(&members[offsets[label]], &members[offsets[label + 1]])
    return 0


cdef int sort_by_color(const unsigned[::1] colors,
                       const unsigned long long num_nodes,
                       const unsigned num_colors,
                       uninitialized_vector[unsigned_]& color_offsets,
                       unsigned[::1] color_order,
                       const unsigned num_threads) except -1 nogil:
    # Sort the nodes `0, ..., num_nodes - 1` by color, with a counting sort:
    # afterwards, the nodes with color `color` are
    # `color_order[color_offsets[color]:color_offsets[color + 1]]`, in
    # ascending order. `color_offsets` must have room for `num_colors + 1`
    # elements. Unlike `group_by_label()`, this uses per-thread histograms,
    # since there are few colors. Each thread counts the colors of a contiguous
    # range of nodes, then places its nodes of each color right after the
    # previous threads' nodes of that color, so the result doesn't depend on
    # `num_threads`.
    cdef unsigned thread_index, color, count, position = 0, \
        stride = (num_colors + 15) / 16 * 16
    cdef unsigned long long i, start, end
    cdef vector[unsigned] thread_positions
    # Pad each thread's histogram to a multiple of 64 bytes, so that no two
    # threads' histograms share a cache line
    thread_positions.resize(num_threads * stride)
    with parallel(num_threads=num_threads):
        thread_index = threadid()
        start = num_nodes * thread_index / num_threads
        end = num_nodes * (thread_index + 1) / num_threads
        for i in range(start, end):
            thread_positions[thread_index * stride + colors[i]] = \
                thread_positions[thread_index * stride + colors[i]] + 1
    # Turn the counts into the position of each thread's first node of each
    # color
    for color in range(num_colors):
        color_offsets[color] = position
        for thread_index in range(num_threads):
            count = thread_positions[thread_index * stride + color]
            thread_positions[thread_index * stride + color] = position
            position += count
    color_offsets[num_colors] = position
    with parallel(num_threads=num_threads):
        thread_index = threadid()
        start = num_nodes * thread_index / num_threads
        end = num_nodes * (thread_index + 1) / num_threads
        for i in range(start, end):
            color = colors[i]
            color_order[thread_positions[thread_index * stride + color]] = i
            thread_positions[thread_index * stride + color] = \
                thread_positions[thread_index * stride + color] + 1
    return 0


cdef unsigned color_graph(const signed_integer[::1] indices,
                          const signed_integer[::1] indptr,
                          const unsigned long long num_nodes,
                          const unsigned leiden_iteration,
                          const long long seed,
                          unsigned[::1] colors,
                          unsigned[::1] uncolored_counts,
                          unsigned[::1] ready_rounds,
                          unsigned[::1] block_ready_rounds,
                          const unsigned num_threads) except 0:
    # For the parallel move phase: color the graph so that no two neighbors
    # share a color, and return the number of colors. `uncolored_counts`,
    # `ready_rounds` and `block_ready_rounds` are scratch space.
    #
    # Color the graph with the Jones-Plassmann algorithm: give each node a
    # pseudorandom priority, and once all its higher-priority neighbors have
    # been colored, give it the smallest color none of them have. This gives
    # the same colors as coloring the nodes one at a time in descending order
    # of priority. The priorities are `mix(i ^ color_seed)`, which never tie
    # since `mix()` is a bijection. `uncolored_counts` holds each node's number
    # of uncolored higher-priority neighbors.
    #
    # Color in rounds: round `r` colors the nodes whose `ready_rounds` is `r`,
    # and a node whose last uncolored higher-priority neighbor is colored in
    # round `r` becomes ready in round `r + 1`. (Coloring it in round `r` would
    # not be safe, since that neighbor's color might not be visible yet to the
    # thread coloring it.) So that each round doesn't need to check every node,
    # `block_ready_rounds` holds, for each block of `BLOCK_SIZE` consecutive
    # nodes, the last round in which any of them is ready.
    cdef signed_integer start_index, end_index, j
    cdef unsigned i, other, color, count, block, thread_index, thread_slot, \
        num_colors = 0, color_round = 0
    cdef unsigned long long priority, num_ready, block_start, block_end, \
        bitset_start, bitset_stride, max_degree = 0, \
        color_seed = mix(seed ^ mix(leiden_iteration + 1)), \
        num_node_blocks = (num_nodes + BLOCK_SIZE - 1) / BLOCK_SIZE
    cdef vector[unsigned_long_long_] color_bitsets, thread_counts

    with nogil:
        # First, count each node's higher-priority neighbors, and find the
        # maximum degree
        thread_counts.resize(num_threads * THREAD_STRIDE)
        with parallel(num_threads=num_threads):
            thread_slot = threadid() * THREAD_STRIDE
            for i in prange(num_nodes):
                start_index = indptr[i]
                end_index = indptr[i + 1]
                if leiden_iteration and start_index != end_index and \
                        <unsigned> indices[start_index] == i:
                    start_index = start_index + 1
                priority = mix(i ^ color_seed)
                count = 0
                for j in range(start_index, end_index):
                    if mix(indices[j] ^ color_seed) > priority:
                        count = count + 1
                uncolored_counts[i] = count
                ready_rounds[i] = 0 if count == 0 else UINT_MAX
                if <unsigned long long> (end_index - start_index) > \
                        thread_counts[thread_slot]:
                    thread_counts[thread_slot] = end_index - start_index
            for block in prange(num_node_blocks):
                block_ready_rounds[block] = 0

        # Each node's color is at most its number of higher-priority neighbors,
        # so `max_degree + 1` bits are enough for each thread's bitset of the
        # colors its node's higher-priority neighbors have. Pad each thread's
        # bitset to a multiple of 64 bytes, so no two threads' bitsets share a
        # cache line.
        for thread_index in range(num_threads):
            max_degree = max(max_degree,
                             thread_counts[thread_index * THREAD_STRIDE])
        bitset_stride = (max_degree / 64 + 8) / 8 * 8
        color_bitsets.resize(num_threads * bitset_stride)

        # Color the graph, round by round. Each thread counts the nodes it
        # makes ready for the next round (reusing the slot it stored its
        # maximum degree in, which it zeroes at the start of each round), and
        # tracks the number of colors.
        while True:
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                thread_slot = thread_index * THREAD_STRIDE
                bitset_start = thread_index * bitset_stride
                thread_counts[thread_slot] = 0
                for block in prange(num_node_blocks, schedule='guided'):
                    if block_ready_rounds[block] < color_round:
                        continue
                    block_start = block * BLOCK_SIZE
                    block_end = min(block_start + BLOCK_SIZE, num_nodes)
                    for i in range(block_start, block_end):
                        if ready_rounds[i] != color_round:
                            continue
                        priority = mix(i ^ color_seed)
                        start_index = indptr[i]
                        end_index = indptr[i + 1]
                        if leiden_iteration and start_index != end_index and \
                                <unsigned> indices[start_index] == i:
                            start_index = start_index + 1
                        # Set the bits for the colors of higher-priority
                        # neighbors, then take the smallest color whose bit is
                        # not set
                        for j in range(start_index, end_index):
                            other = indices[j]
                            if mix(other ^ color_seed) > priority:
                                color = colors[other]
                                color_bitsets[bitset_start + color / 64] |= \
                                    1ULL << (color % 64)
                        color = 0
                        while color_bitsets[bitset_start + color / 64] >> \
                                (color % 64) & 1:
                            color = color + 1
                        colors[i] = color
                        if color >= thread_counts[thread_slot + 1]:
                            thread_counts[thread_slot + 1] = color + 1
                        # Clear the bitset, and make each lower-priority
                        # neighbor whose higher-priority neighbors are now all
                        # colored ready for the next round
                        for j in range(start_index, end_index):
                            other = indices[j]
                            if mix(other ^ color_seed) > priority:
                                color_bitsets[
                                    bitset_start + colors[other] / 64] = 0
                            elif decrement(uncolored_counts[other]) == 0:
                                ready_rounds[other] = color_round + 1
                                block_ready_rounds[other / BLOCK_SIZE] = \
                                    color_round + 1
                                thread_counts[thread_slot] = \
                                    thread_counts[thread_slot] + 1
            num_ready = 0
            for thread_index in range(num_threads):
                num_ready += thread_counts[thread_index * THREAD_STRIDE]
            if num_ready == 0:
                break
            color_round = color_round + 1
        for thread_index in range(num_threads):
            num_colors = max(num_colors,
                             thread_counts[thread_index * THREAD_STRIDE + 1])
    return num_colors


cdef bint run_sweeps(const float[::1] data,
                     const signed_integer[::1] indices,
                     const signed_integer[::1] indptr,
                     const unsigned leiden_iteration,
                     unsigned[::1] communities,
                     unsigned[::1] old_communities,
                     const double[::1] weighted_degrees,
                     long long[::1] community_weights_fixed,
                     const double scale,
                     const double scaled_resolution_fixed,
                     const unsigned[::1] colors,
                     const unsigned[::1] color_order,
                     const unsigned[::1] blocks,
                     uninitialized_vector[unsigned_]& color_offsets,
                     uninitialized_vector[unsigned_]& block_offsets,
                     char[::1] active,
                     char[::1] dirty,
                     uninitialized_vector[char]& color_dirty,
                     vector[vector[unsigned]]& map_keys,
                     vector[vector[double]]& map_weights,
                     vector[vector[unsigned]]& map_slots,
                     const unsigned long long num_nodes,
                     const unsigned num_colors,
                     const unsigned num_threads) except -1:
    # For the parallel move phase: run sweeps over the colored graph until no
    # node moves, and return whether any node moved. Nodes are sorted by color
    # in `color_order` (the nodes with color `color` are
    # `color_order[color_offsets[color]:color_offsets[color + 1]]`), and each
    # color's nodes are split into blocks of `BLOCK_SIZE`, numbered from
    # `block_offsets[color]`; `blocks` holds each node's block. Weighted
    # degrees and community weights are in fixed point, and
    # `scaled_resolution_fixed` is the scaled resolution divided by the square
    # of the fixed-point scale. `map_keys`, `map_weights` and `map_slots` are
    # the per-thread hash tables (see `map_find()`).
    #
    # Run all the sweeps inside one parallel region, with all threads visiting
    # the colors in lockstep and synchronizing with barriers, which is much
    # cheaper than starting a parallel region for each color. For each color:
    #
    # 1. Each thread evaluates the active nodes in its share of the color's
    #    dirty blocks: a contiguous run of `1 / num_threads` of the blocks,
    #    which is much faster than interleaving the threads' blocks. It moves
    #    each node that should move and activates its neighbors right away,
    #    while the node's edges and neighbors' communities are still in cache.
    #    This is safe because no node being evaluated is a neighbor of the
    #    node, and the neighbors being activated are not being evaluated. The
    #    community weights, which every evaluation reads, must wait, so each
    #    thread sets its movers' `active` flags to 2 rather than 0, and records
    #    their old communities in `old_communities`.
    # 2. After a barrier, each thread revisits the same blocks, clearing their
    #    dirty flags and updating the community weights for the nodes that
    #    moved. Then each thread finds the next color with its `color_dirty`
    #    flag set, followed by a second barrier. No thread sets flags between
    #    the two barriers, so every thread finds the same next color.
    #
    # Likewise, at the end of each sweep, each thread totals up every thread's
    # evaluations and moves (counted in `thread_counts`) and finds the next
    # sweep's first color between two barriers. A sweep runs on thread 0 alone
    # (without barriers) when the previous sweep evaluated few nodes, which
    # gives exactly the same result.
    cdef signed_integer start_index, end_index, j
    cdef unsigned i, k, color, block, community, other_community, \
        new_community, neighbor, entry_index, slot, sweep, next_color, \
        first_block, last_block, chunk_index, num_chunks, thread_index, \
        thread_slot, num_barrier_rounds = 0
    cdef unsigned long long num_evaluated, num_moved, epoch, block_start, \
        block_end
    cdef long long weighted_degree_fixed
    cdef double node_to_community_weight, delta_objective, \
        best_delta_objective, base_delta, \
        scaled_resolution_times_weighted_degree
    cdef bint sequential_sweep, interrupted = False, out_of_memory = False
    cdef vector[unsigned_long_long_] thread_counts, barrier_flags
    cdef SigintChecker checker

    # `thread_counts` holds each thread's number of evaluations and moves in
    # the current sweep (at `thread_slot` and `thread_slot + 1`), as well as
    # the total number of moves across all sweeps (at 2, tracked by thread 0)
    while (1U << num_barrier_rounds) < num_threads:
        num_barrier_rounds += 1
    thread_counts.resize(num_threads * THREAD_STRIDE)
    barrier_flags.resize(num_barrier_rounds * num_threads * THREAD_STRIDE)

    with SigintChecker() as checker, nogil, \
            parallel(num_threads=num_threads):
        thread_index = threadid()
        thread_slot = thread_index * THREAD_STRIDE
        epoch = 0
        num_evaluated = num_nodes
        next_color = 0
        for sweep in range(<unsigned> MAX_SWEEPS):
            thread_counts[thread_slot] = 0
            thread_counts[thread_slot + 1] = 0
            sequential_sweep = num_evaluated < \
                SEQUENTIAL_SWEEP_EVALUATIONS_PER_COLOR * num_colors
            chunk_index = 0 if sequential_sweep else thread_index
            num_chunks = 1 if sequential_sweep else num_threads
            if sequential_sweep and thread_index != 0:
                next_color = num_colors
            for color in range(num_colors):
                if color != next_color:
                    continue

                # Step 1: no node of this color is a neighbor of another, so
                # this color's flags are not set again until the next color
                if thread_index == 0:
                    color_dirty[color] = 0
                first_block = block_offsets[color] + \
                    <unsigned long long> (block_offsets[color + 1] -
                                          block_offsets[color]) * \
                    chunk_index / num_chunks
                last_block = block_offsets[color] + \
                    <unsigned long long> (block_offsets[color + 1] -
                                          block_offsets[color]) * \
                    (chunk_index + 1) / num_chunks
                for block in range(first_block, last_block):
                    if not dirty[block]:
                        continue
                    block_start = color_offsets[color] + \
                        BLOCK_SIZE * (block - block_offsets[color])
                    block_end = min(block_start + BLOCK_SIZE,
                                    color_offsets[color + 1])
                    for k in range(block_start, block_end):
                        # Prefetch the start of the node's row and its data 3
                        # nodes ahead, and its row 2 nodes ahead. 1 node ahead,
                        # if the node is active, prefetch the communities of
                        # its first 16 neighbors, which the prefetching in the
                        # loop over its edges below doesn't cover.
                        if k + 3 < block_end:
                            i = color_order[k + 3]
                            PREFETCH(&indptr[i])
                            PREFETCH(&active[i])
                            PREFETCH(&communities[i])
                            PREFETCH(&weighted_degrees[i])
                        if k + 2 < block_end:
                            i = color_order[k + 2]
                            PREFETCH(&indices[indptr[i]])
                            PREFETCH(&data[indptr[i]])
                        if k + 1 < block_end:
                            i = color_order[k + 1]
                            if active[i]:
                                for j in range(indptr[i],
                                               indptr[i] + min(
                                                   indptr[i + 1] - indptr[i],
                                                   16)):
                                    PREFETCH(&communities[indices[j]])
                        i = color_order[k]
                        if not active[i]:
                            continue
                        thread_counts[thread_slot] = \
                            thread_counts[thread_slot] + 1
                        community = communities[i]
                        start_index = indptr[i]
                        end_index = indptr[i + 1]
                        if leiden_iteration and \
                                start_index != end_index and \
                                <unsigned> indices[start_index] == i:
                            start_index = start_index + 1

                        # Tabulate the total edge weight from the node to its
                        # own community, and to each other community it has
                        # edges to
                        node_to_community_weight = 0
                        for j in range(start_index, end_index):
                            if j < end_index - 16:
                                PREFETCH(&communities[indices[j + 16]])
                            other_community = communities[indices[j]]
                            if other_community == community:
                                node_to_community_weight = \
                                    node_to_community_weight + \
                                    <double> data[j]
                                continue
                            if not map_add(map_keys[thread_slot],
                                           map_weights[thread_slot],
                                           map_slots[thread_slot],
                                           other_community,
                                           <double> data[j]):
                                atomic_or(out_of_memory, True)
                            PREFETCH(&community_weights_fixed[
                                other_community])

                        # Find the community with the largest positive change
                        # in the objective, if any. As in the sequential move
                        # phase, initialize `best_delta_objective` to
                        # `base_delta` (the change from staying put) instead of
                        # 0, to avoid subtracting `base_delta` from
                        # `delta_objective` within the loop.
                        weighted_degree_fixed = \
                            llround(weighted_degrees[i] * scale)
                        scaled_resolution_times_weighted_degree = \
                            scaled_resolution_fixed * weighted_degree_fixed
                        base_delta = node_to_community_weight + \
                            scaled_resolution_times_weighted_degree * \
                            (weighted_degree_fixed -
                             community_weights_fixed[community])
                        best_delta_objective = base_delta
                        new_community = community
                        for entry_index in range(
                                map_slots[thread_slot].size()):
                            slot = map_slots[thread_slot][entry_index]
                            other_community = map_keys[thread_slot][slot]
                            delta_objective = \
                                map_weights[thread_slot][slot] - \
                                scaled_resolution_times_weighted_degree * \
                                community_weights_fixed[other_community]
                            if delta_objective > best_delta_objective:
                                best_delta_objective = delta_objective
                                new_community = other_community
                        map_clear(map_keys[thread_slot],
                                  map_slots[thread_slot])

                        # Move the node if needed, then activate each of
                        # its neighbors that is not in its new community,
                        # and mark their blocks and colors as dirty. Check
                        # flags before setting them, to avoid contention
                        # for their cache lines.
                        if new_community == community:
                            active[i] = 0
                            continue
                        active[i] = 2
                        old_communities[i] = community
                        communities[i] = new_community
                        for j in range(start_index, end_index):
                            neighbor = indices[j]
                            if communities[neighbor] == new_community or \
                                    active[neighbor]:
                                continue
                            active[neighbor] = 1
                            if not dirty[blocks[neighbor]]:
                                dirty[blocks[neighbor]] = 1
                            if not color_dirty[colors[neighbor]]:
                                color_dirty[colors[neighbor]] = 1

                # Step 2
                if not sequential_sweep:
                    barrier(barrier_flags, num_threads, thread_index,
                            epoch)
                for block in range(first_block, last_block):
                    if not dirty[block]:
                        continue
                    dirty[block] = 0
                    block_start = color_offsets[color] + \
                        BLOCK_SIZE * (block - block_offsets[color])
                    block_end = min(block_start + BLOCK_SIZE,
                                    color_offsets[color + 1])
                    for k in range(block_start, block_end):
                        i = color_order[k]
                        if active[i] != 2:
                            continue
                        active[i] = 0
                        thread_counts[thread_slot + 1] = \
                            thread_counts[thread_slot + 1] + 1
                        weighted_degree_fixed = \
                            llround(weighted_degrees[i] * scale)
                        atomic_add(community_weights_fixed[communities[i]],
                                   weighted_degree_fixed)
                        atomic_add(community_weights_fixed[old_communities[i]],
                                   -weighted_degree_fixed)
                next_color = color + 1
                while next_color < num_colors and not color_dirty[next_color]:
                    next_color = next_color + 1
                if not sequential_sweep:
                    barrier(barrier_flags, num_threads, thread_index, epoch)

            # End of the sweep. Thread 0 also keeps a running total of
            # moves, and checks for KeyboardInterrupts.
            barrier(barrier_flags, num_threads, thread_index, epoch)
            num_evaluated = 0
            num_moved = 0
            for k in range(num_threads):
                num_evaluated = num_evaluated + \
                    thread_counts[k * THREAD_STRIDE]
                num_moved = num_moved + \
                    thread_counts[k * THREAD_STRIDE + 1]
            if thread_index == 0:
                thread_counts[2] = thread_counts[2] + num_moved
                atomic_or(interrupted, checker.interrupted())
            next_color = 0
            while next_color < num_colors and \
                    not color_dirty[next_color]:
                next_color = next_color + 1
            barrier(barrier_flags, num_threads, thread_index, epoch)
            # Stop when no node moved. Stale community weights could in
            # principle make a set of nodes cycle forever, so the number of
            # sweeps is capped.
            if num_moved == 0 or interrupted:
                break
    if out_of_memory:
        raise MemoryError
    return thread_counts[2] > 0


cdef int run_refinement(const float[::1] data,
                        const signed_integer[::1] indices,
                        const signed_integer[::1] indptr,
                        const unsigned leiden_iteration,
                        const unsigned[::1] communities,
                        unsigned[::1] refined_communities,
                        const double[::1] weighted_degrees,
                        long long[::1] refined_community_weights_fixed,
                        const double scale,
                        const double scaled_resolution_fixed,
                        const unsigned[::1] color_order,
                        uninitialized_vector[unsigned_]& color_offsets,
                        char[::1] moved,
                        vector[vector[unsigned]]& map_keys,
                        vector[vector[double]]& map_weights,
                        vector[vector[unsigned]]& map_slots,
                        const unsigned num_colors,
                        const unsigned num_threads) except -1:
    # The parallel refinement phase: like a single sweep of the parallel move
    # phase, reusing its coloring. Visit the colors in reverse order; for each
    # color, each thread takes a contiguous chunk of the color's nodes:
    # 1. Evaluate each node that is still alone in its refined community, and
    #    if it has a move that increases the objective, move it and set its
    #    `moved` flag. No node of this color is a neighbor of another, so each
    #    node sees exactly the same neighboring refined communities as it would
    #    if the nodes of this color were evaluated one after another. Nor can
    #    a node of this color join another's refined community: that community
    #    must be the other node alone (otherwise the other node wouldn't
    #    move), and joining it takes an edge to the other node.
    # 2. After a barrier, add each moved node's weighted degree to its new
    #    refined community's weight, followed by a second barrier. As in the
    #    move phase, weights are fixed-point, so the result doesn't depend on
    #    the order of these atomic updates, or on `num_threads`.
    #
    # Lower-numbered colors have more nodes: color 0 has the most. Visiting
    # it first would have a large fraction of the nodes each join a neighbor
    # that is still alone, all at once, leaving many small refined communities
    # that can no longer grow, since nodes that have been joined can't move.
    # Visiting the colors from smallest to (roughly) largest lets refined
    # communities grow gradually instead, as they would in a sequential pass.
    # This roughly halves the number of refined communities, and thus the size
    # of the supergraph, without changing the quality of the clustering.
    cdef signed_integer start_index, end_index, j
    cdef unsigned i, color, community, other, new_community, entry_index, \
        slot, thread_index, thread_slot, num_barrier_rounds = 0
    cdef unsigned long long k, first, last, epoch
    cdef long long weighted_degree_fixed
    cdef double delta_objective, best_delta_objective, \
        scaled_resolution_times_weighted_degree
    cdef bint out_of_memory = False
    cdef unsigned color_index
    cdef vector[unsigned_long_long_] barrier_flags

    while (1U << num_barrier_rounds) < num_threads:
        num_barrier_rounds += 1
    barrier_flags.resize(num_barrier_rounds * num_threads * THREAD_STRIDE)

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        thread_slot = thread_index * THREAD_STRIDE
        epoch = 0
        for color_index in range(num_colors):
            color = num_colors - 1 - color_index
            # Step 1
            first = color_offsets[color] + \
                <unsigned long long> (color_offsets[color + 1] -
                                      color_offsets[color]) * \
                thread_index / num_threads
            last = color_offsets[color] + \
                <unsigned long long> (color_offsets[color + 1] -
                                      color_offsets[color]) * \
                (thread_index + 1) / num_threads
            for k in range(first, last):
                # Prefetch the start of the node's row and its data three
                # nodes ahead, and its row two nodes ahead. One node ahead,
                # prefetch the communities and refined communities of its
                # first 16 neighbors, which the prefetching in the loop over
                # its edges below doesn't cover.
                if k + 3 < last:
                    i = color_order[k + 3]
                    PREFETCH(&indptr[i])
                    PREFETCH(&communities[i])
                    PREFETCH(&weighted_degrees[i])
                    PREFETCH(&refined_community_weights_fixed[i])
                if k + 2 < last:
                    i = color_order[k + 2]
                    PREFETCH(&indices[indptr[i]])
                    PREFETCH(&data[indptr[i]])
                if k + 1 < last:
                    i = color_order[k + 1]
                    for j in range(indptr[i],
                                   indptr[i] + min(
                                       indptr[i + 1] - indptr[i], 16)):
                        PREFETCH(&communities[indices[j]])
                        PREFETCH(&refined_communities[indices[j]])
                i = color_order[k]

                # Only move nodes that are still alone in their refined
                # community (see the sequential refinement phase in `leiden()`
                # for why). Every node is visited exactly once, so a node that
                # is visited is still in the refined community it started in,
                # whose label is its own index, and is alone in it if and only
                # if that community's weight is still its own weighted degree.
                weighted_degree_fixed = llround(weighted_degrees[i] * scale)
                if refined_community_weights_fixed[i] != weighted_degree_fixed:
                    continue

                # Tabulate the total edge weight connecting this node to each
                # refined community in the same unrefined community, skipping
                # the self-loop, if any
                community = communities[i]
                start_index = indptr[i]
                end_index = indptr[i + 1]
                if leiden_iteration and start_index != end_index and \
                        <unsigned> indices[start_index] == i:
                    start_index = start_index + 1
                for j in range(start_index, end_index):
                    if j < end_index - 16:
                        PREFETCH(&communities[indices[j + 16]])
                        PREFETCH(&refined_communities[indices[j + 16]])
                    other = indices[j]
                    if communities[other] != community:
                        continue
                    if not map_add(map_keys[thread_slot],
                                   map_weights[thread_slot],
                                   map_slots[thread_slot],
                                   refined_communities[other],
                                   <double> data[j]):
                        atomic_or(out_of_memory, True)
                    PREFETCH(&refined_community_weights_fixed[
                        refined_communities[other]])

                # Find the refined community with the largest positive change
                # in the objective, if any (staying put changes it by exactly
                # 0; see the sequential refinement phase)
                scaled_resolution_times_weighted_degree = \
                    scaled_resolution_fixed * weighted_degree_fixed
                best_delta_objective = 0
                for entry_index in range(map_slots[thread_slot].size()):
                    slot = map_slots[thread_slot][entry_index]
                    other = map_keys[thread_slot][slot]
                    delta_objective = map_weights[thread_slot][slot] - \
                        scaled_resolution_times_weighted_degree * \
                        refined_community_weights_fixed[other]
                    if delta_objective > best_delta_objective:
                        best_delta_objective = delta_objective
                        new_community = other
                map_clear(map_keys[thread_slot], map_slots[thread_slot])
                if best_delta_objective > 0:
                    refined_communities[i] = new_community
                    moved[i] = 1

            # Step 2. (Don't bother subtracting a moved node's weighted degree
            # from the refined community it left, which is now empty and can't
            # be joined, since no other node is labeled with it.)
            barrier(barrier_flags, num_threads, thread_index, epoch)
            for k in range(first, last):
                i = color_order[k]
                if moved[i]:
                    atomic_add(refined_community_weights_fixed[
                                   refined_communities[i]],
                               llround(weighted_degrees[i] * scale))
            barrier(barrier_flags, num_threads, thread_index, epoch)
    if out_of_memory:
        raise MemoryError
    return 0


def leiden(float[::1] data,
           signed_integer[::1] indices,
           signed_integer[::1] indptr,
           const unsigned[:, ::1] neighbors,
           unsigned[::1] final_communities,
           const float resolution,
           const unsigned min_cluster_size,
           const long long seed,
           const bint verbose,
           const bint match_parallel,
           const unsigned num_threads):

    # Note: this code extensively exploits the fact that the number of nodes,
    # edges, communities etc. gets smaller on each iteration. This lets us
    # preallocate everything once and only use a fraction of what we've
    # allocated on subsequent iterations.

    # Note: Leiden expects the input graph to not have self-edges, and our SNN
    # graph created by `shared_neighbors()` excludes them. However, in the
    # aggregated graph, self-edges are important for Leiden.

    # Note: community labels are always the index of some cell, i.e. in
    # `[0, num_cells)`, even after aggregation, so arrays indexed by community
    # have `num_cells` elements.

    # Parallelization: the move phase dominates the runtime. It and the
    # refinement phase use deterministic parallel algorithms (see below),
    # unless `num_threads` is 1 and `match_parallel` is `False`, in which case
    # they use sequential algorithms, which are faster on one thread. The
    # aggregation phase is always parallel, but gives exactly the same result
    # as running it sequentially. So the result depends on `seed`, but not on
    # `num_threads` (unless `match_parallel` is `False`).

    cdef unsigned i, k, entry_index, slot, leiden_iteration, queue_head, \
        queue_tail, community, other, other_community, new_community, \
        num_refined_communities, num_final_communities, community_size, \
        neighbor, future_i, unrefined_community, root, thread_index, \
        thread_slot, num_errors, found, color, num_colors, wave_start, \
        wave_end, wave_size, queue_size_minus_1 = 0
    cdef unsigned long long num_nodes, word_index, bit_index, num_edges, \
        edges_written, num_cells = indptr.shape[0] - 1, state = srand(seed)
    cdef signed_integer start_index, end_index, j
    cdef double weighted_degree, total_weighted_degree, scaled_resolution, \
        community_weight, node_to_community_weight, best_delta_objective, \
        scaled_resolution_times_weighted_degree, base_delta, \
        other_node_to_community_weight, other_community_weight, \
        delta_objective, scale, scaled_resolution_fixed
    cdef int exponent
    cdef bint any_moved, out_of_memory = False
    cdef str error_message

    # Buffers for all phases
    cdef numa_vector[unsigned_] \
        communities_buffer = numa_vector[unsigned_](num_threads), \
        refined_communities_buffer = numa_vector[unsigned_](num_threads), \
        group_offsets_buffer = numa_vector[unsigned_](num_threads), \
        group_members_buffer = numa_vector[unsigned_](num_threads), \
        contiguous_buffer = numa_vector[unsigned_](num_threads), \
        row_threads_buffer = numa_vector[unsigned_](num_threads), \
        queue_buffer
    cdef numa_vector[double] \
        weighted_degrees_buffer = numa_vector[double](num_threads), \
        community_weights_buffer = numa_vector[double](num_threads), \
        refined_community_weights_buffer = numa_vector[double](num_threads)
    cdef numa_vector[unsigned_long_long_] \
        row_offsets_buffer = numa_vector[unsigned_long_long_](num_threads), \
        bitset_buffer
    cdef numa_vector[float] \
        data_buffer = numa_vector[float](num_threads), \
        data_buffer_alt = numa_vector[float](num_threads)
    cdef numa_vector[signed_integer] \
        indices_buffer = numa_vector[signed_integer](num_threads), \
        indices_buffer_alt = numa_vector[signed_integer](num_threads), \
        indptr_buffer = numa_vector[signed_integer](num_threads), \
        indptr_buffer_alt = numa_vector[signed_integer](num_threads)
    # Buffers for the parallel move phase
    cdef numa_vector[long_long_] community_weights_fixed_buffer = \
        numa_vector[long_long_](num_threads)
    cdef numa_vector[char] \
        active_buffer = numa_vector[char](num_threads), \
        dirty_buffer = numa_vector[char](num_threads)
    cdef uninitialized_vector[unsigned_] color_offsets, block_offsets
    cdef uninitialized_vector[char] color_dirty
    # Per-thread row buffers for the aggregation phase, and hash tables (see
    # `map_find()`)
    cdef vector[uninitialized_vector[float]] thread_data
    cdef vector[uninitialized_vector[signed_integer]] thread_indices
    cdef vector[vector[unsigned]] map_keys, map_slots
    cdef vector[vector[double]] map_weights

    communities_buffer.resize(num_cells)
    group_offsets_buffer.resize(num_cells + 1)
    group_members_buffer.resize(num_cells)
    contiguous_buffer.resize(num_cells)
    weighted_degrees_buffer.resize(num_cells)
    thread_data.resize(num_threads * THREAD_STRIDE)
    thread_indices.resize(num_threads * THREAD_STRIDE)
    map_keys.resize(num_threads * THREAD_STRIDE)
    map_weights.resize(num_threads * THREAD_STRIDE)
    map_slots.resize(num_threads * THREAD_STRIDE)
    for thread_index in range(num_threads):
        thread_slot = thread_index * THREAD_STRIDE
        map_keys[thread_slot].assign(1024, UINT_MAX)
        map_weights[thread_slot].resize(1024)
        map_slots[thread_slot].reserve(512)

    # For the first Leiden iteration, `refined_communities` points to
    # `final_communities`, but on subsequent iterations it will point to a
    # separate buffer, `refined_communities_buffer`. This separation allows
    # `final_communities` to track each cell's refined community, while
    # `refined_communities` tracks each node's refined community. (On the first
    # iteration, nodes are cells, but on subsequent iterations they are groups
    # of cells that formed a refined community on the previous iteration.)
    # Also, share memory between arrays used in mutually exclusive phases or
    # steps:
    # - `contiguous` (refinement phase), `row_lengths` (aggregation phase),
    #   `community_sizes` (the very end), and `uncolored_counts` and then
    #   `old_communities` (parallel move phase) share memory
    # - as do `group_offsets` (aggregation phase), `original_to_contiguous`
    #   (the very end), and `ready_rounds` and then `color_order` (parallel
    #   move and refinement phases)
    # - as do `refined_communities` (refinement and aggregation phases), and
    #   `block_ready_rounds` and then `blocks` (parallel move phase)
    # - as do `group_members` (aggregation phase) and `colors` (parallel move
    #   phase)
    # - as do `refined_community_weights` (sequential refinement phase) and
    #   `node_to_community_weights` (sequential move phase)
    # The parallel refinement phase reuses the parallel move phase's
    # `community_weights_fixed` for the refined communities' weights, and
    # `active` for its `moved` flags. The refinement phase also builds the
    # next iteration's `communities` in `group_members`, then swaps the two.
    cdef unsigned[::1] \
        queue, row_threads, uncolored_counts, old_communities, ready_rounds, \
        color_order, block_ready_rounds, blocks, colors, \
        refined_communities = final_communities, \
        communities = <unsigned[:num_cells]> communities_buffer.data(), \
        group_offsets = \
            <unsigned[:num_cells + 1]> group_offsets_buffer.data(), \
        group_members = <unsigned[:num_cells]> group_members_buffer.data(), \
        contiguous = <unsigned[:num_cells]> contiguous_buffer.data(), \
        community_sizes = contiguous, row_lengths = contiguous, \
        original_to_contiguous = group_offsets
    cdef double[::1] \
        weighted_degrees = \
            <double[:num_cells]> weighted_degrees_buffer.data(), \
        refined_community_weights, node_to_community_weights, community_weights
    cdef long long[::1] community_weights_fixed
    cdef unsigned long long[::1] bitset, row_offsets
    cdef char[::1] active, dirty

    cdef float* next_data
    cdef signed_integer* next_indices
    cdef signed_integer* next_indptr

    # Get the weighted degree (total edge weight) of each cell in the SNN
    # graph, and initialize `communities` (the mapping from nodes to
    # communities) so that each cell is its own community
    for i in prange(num_cells, nogil=True, num_threads=num_threads):
        weighted_degree = 0
        for j in range(indptr[i], indptr[i + 1]):
            weighted_degree = weighted_degree + <double> data[j]
        weighted_degrees[i] = weighted_degree
        communities[i] = i

    # Get `2m`, twice the total edge weight of the SNN graph. Since the graph
    # is symmetric, `2m` is simply the sum of the weighted degrees: we
    # deliberately double-count i -> j and j -> i even though they are the same
    # edge. Note that the total edge weight remains constant across Leiden
    # iterations, since aggregation is just a matter of summing the edges. Sum
    # sequentially, so the rounding doesn't depend on `num_threads`.
    total_weighted_degree = 0
    for i in range(num_cells):
        total_weighted_degree += weighted_degrees[i]

    # Get the 'scaled' resolution (resolution divided by `2m`), used in the
    # move and refinement phases
    scaled_resolution = resolution / total_weighted_degree

    # The parallel move phase tracks weighted degrees and community weights in
    # fixed point, as 64-bit integers in units of `1 / scale`, so that updating
    # community weights in parallel with atomics gives the same result
    # regardless of the order of the updates. (Each node's weighted degree is
    # converted to fixed point whenever it's needed, rather than stored.)
    # Choose `scale` to be a power of 2 such that `2m * scale < 2^61`, so no
    # community weight can overflow. `scaled_resolution_fixed` is the scaled
    # resolution in fixed point: since the objective multiplies it by a
    # weighted degree and a community weight, it's the scaled resolution
    # divided by `scale` squared.
    frexp(total_weighted_degree, &exponent)
    scale = ldexp(1, 61 - exponent)
    scaled_resolution_fixed = scaled_resolution / (scale * scale)

    # Start the Leiden iterations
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

        if num_threads == 1 and not match_parallel:
            # Allocate the sequential move and refinement phases' buffers the
            # first time they're run (i.e. on the first iteration), and
            # initialize `community_weights` (the total weighted degree of all
            # nodes in the community) so that each cell is its own community.
            # From then on, `community_weights` stays valid across iterations,
            # since each supernode starts off in its refined community's
            # unrefined community.
            if queue_size_minus_1 == 0:
                community_weights_buffer.resize(num_cells)
                refined_community_weights_buffer.resize(num_cells)
                community_weights = \
                    <double[:num_cells]> community_weights_buffer.data()
                refined_community_weights = node_to_community_weights = \
                    <double[:num_cells]> \
                    refined_community_weights_buffer.data()
                for i in range(num_cells):
                    community_weights[i] = weighted_degrees[i]
                queue_size_minus_1 = next_pow2_minus_1(num_nodes)
                queue_buffer.resize(queue_size_minus_1 + 1)
                bitset_buffer.resize((num_nodes + 63) / 64)
                queue = <unsigned[:queue_size_minus_1 + 1]> queue_buffer.data()
                bitset = <unsigned long long[:(num_nodes + 63) / 64]> \
                    bitset_buffer.data()

            # Zero `node_to_community_weights`, which is indexed by community
            # (so it needs all `num_cells` elements) and shares memory with
            # `refined_community_weights`. The loops below keep it zeroed
            # between nodes.
            for i in prange(num_cells, nogil=True, num_threads=num_threads):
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
                    PREFETCH(&indptr[queue[
                        (queue_head + 24) & queue_size_minus_1]])
                if queue_head + 16 < queue_tail:
                    PREFETCH(&indices[indptr[queue[
                        (queue_head + 16) & queue_size_minus_1]]])
                    PREFETCH(&data[indptr[queue[
                        (queue_head + 16) & queue_size_minus_1]]])
                    PREFETCH(&communities[queue[
                        (queue_head + 16) & queue_size_minus_1]])
                if queue_head + 8 < queue_tail:
                    future_i = queue[(queue_head + 8) & queue_size_minus_1]
                    for j in range(indptr[future_i],
                                   indptr[future_i] + min(
                                       indptr[future_i + 1] -
                                       indptr[future_i], 16)):
                        PREFETCH(&communities[indices[j]])
                    PREFETCH(&weighted_degrees[future_i])
                    PREFETCH(&community_weights[communities[future_i]])

                # Pop a node from the queue
                i = queue[queue_head & queue_size_minus_1]
                word_index = i >> 6
                bit_index = i & 63
                bitset[word_index] &= ~(1LL << bit_index)
                queue_head += 1

                # Get the node's community, weighted degree, and community
                # weight
                community = communities[i]
                weighted_degree = weighted_degrees[i]
                community_weight = community_weights[community]

                # Tabulate `node_to_community_weights`, the total edge weight
                # connecting this node to each community it's connected to.
                # Store the value for the node's own community separately, in
                # `node_to_community_weight`.
                #
                # From iteration 1 onwards the graph has self-loops, and the
                # aggregation phase writes each node's self-loop first in its
                # row, so it sits at `indptr[i]` whenever it exists; skip it if
                # it does. Advance `start_index` rather than `j` so the two
                # loops below skip it too.
                start_index = indptr[i]
                end_index = indptr[i + 1]
                if leiden_iteration and start_index != end_index and \
                        <unsigned> indices[start_index] == i:
                    start_index += 1
                j = start_index
                while j < end_index - 16:
                    # `indices` is sequential and will be hardware-prefetched,
                    # but `communities[indices[j]]` is a random access that
                    # hardware prefetching may not predict
                    PREFETCH(&communities[indices[j + 16]])
                    other = indices[j]
                    other_community = communities[other]
                    node_to_community_weights[other_community] += \
                        <double> data[j]
                    # Prefetch the random read the scan below makes for this
                    # community
                    PREFETCH(&community_weights[other_community])
                    j += 1
                while j < end_index:
                    other = indices[j]
                    other_community = communities[other]
                    node_to_community_weights[other_community] += \
                        <double> data[j]
                    PREFETCH(&community_weights[other_community])
                    j += 1
                node_to_community_weight = node_to_community_weights[community]
                node_to_community_weights[community] = 0

                # Find `new_community`, the community that would lead to the
                # largest positive change in the objective (`delta_objective`)
                # if we moved this node to it. Reset
                # `node_to_community_weights` so it can be used for the next
                # node. Loop-hoisting optimization: initialize
                # `best_delta_objective` to `base_delta` instead of 0, to avoid
                # subtracting `base_delta` from `delta_objective` within the
                # loop.
                scaled_resolution_times_weighted_degree = \
                    scaled_resolution * weighted_degree
                base_delta = node_to_community_weight + \
                    scaled_resolution_times_weighted_degree * \
                    (weighted_degree - community_weight)
                best_delta_objective = base_delta
                for j in range(start_index, end_index):
                    other = indices[j]
                    other_community = communities[other]
                    other_node_to_community_weight = \
                        node_to_community_weights[other_community]
                    if other_node_to_community_weight > 0:
                        # First time seeing this community in this pass; reset
                        # `node_to_community_weights` (so it's fresh for the
                        # next node and to avoid evaluating the same community
                        # twice) and evaluate whether to move the node to this
                        # community
                        node_to_community_weights[other_community] = 0
                        other_community_weight = \
                            community_weights[other_community]
                        delta_objective = \
                            other_node_to_community_weight - \
                            scaled_resolution_times_weighted_degree * \
                            other_community_weight
                        if delta_objective > best_delta_objective:
                            best_delta_objective = delta_objective
                            new_community = other_community
                # If this node's community assignment is suboptimal (i.e. at
                # least one community had `delta_objective` larger than
                # `base_delta`), move it to the community with the largest
                # `delta_objective`. Update the community weights to account
                # for the move: add the moved node's weighted degree to its new
                # community's weight, and subtract it from its old community's.
                # Add all the node's neighbors that are not part of the node's
                # new community to the queue, to force us to revisit them. Use
                # the bitset to skip adding nodes that are already in the
                # queue.
                if best_delta_objective > base_delta:
                    any_moved = True
                    communities[i] = new_community
                    community_weights[new_community] += weighted_degree
                    community_weights[community] -= weighted_degree
                    for j in range(start_index, end_index):
                        other = indices[j]
                        other_community = communities[other]
                        if other_community != new_community:
                            word_index = other >> 6
                            bit_index = other & 63
                            if not bitset[word_index] & 1LL << bit_index:
                                bitset[word_index] |= 1LL << bit_index
                                queue[queue_tail & queue_size_minus_1] = other
                                queue_tail += 1

                # Check for KeyboardInterrupts
                if queue_head % 131072 == 131071:
                    PyErr_CheckSignals()

        else:
            # Parallel move phase. First, color the graph so that no two
            # neighbors share a color. Each sweep then visits the colors in
            # order. Within a color, active nodes are evaluated in parallel.
            # Since no two of them are neighbors, each node sees exactly the
            # same neighbor communities as it would in a sequential sweep that
            # visits the nodes color by color; only the community weights are
            # stale, since they are only updated at the end of each color. As
            # in the sequential move phase, a node is active if one of its
            # neighbors moved to a community other than the node's since the
            # node was last evaluated, and sweeps continue until no node moves.
            #
            # To make each sweep's cost proportional to the number of active
            # nodes rather than the total number of nodes, each color's nodes
            # are split into blocks of `BLOCK_SIZE`, and both blocks and colors
            # have a "dirty" flag that is set whenever any of their nodes
            # becomes active.
            #
            # The result does not depend on `num_threads`: the coloring only
            # depends on the seed, community weights are fixed-point so their
            # atomic updates are order-independent, and within a color,
            # evaluations only read state that is not being changed, apart from
            # the activity flags of other colors, which are only ever set.

            # Allocate the parallel move phase's buffers the first time it's
            # run, and point its other arrays at the arrays they share memory
            # with (which change from iteration to iteration)
            if active_buffer.size() == 0:
                community_weights_fixed_buffer.resize(num_cells)
                active_buffer.resize(num_nodes)
                community_weights_fixed = <long long[:num_cells]> \
                    community_weights_fixed_buffer.data()
                active = <char[:num_nodes]> active_buffer.data()
            uncolored_counts = old_communities = contiguous
            ready_rounds = color_order = group_offsets
            block_ready_rounds = blocks = refined_communities
            colors = group_members

            # Color the graph
            num_colors = color_graph(indices, indptr, num_nodes,
                                     leiden_iteration, seed, colors,
                                     uncolored_counts, ready_rounds,
                                     block_ready_rounds, num_threads)

            # Allocate the per-color arrays, and enough dirty flags for every
            # color's blocks (each color has at most one partial block)
            color_offsets.resize(num_colors + 1)
            block_offsets.resize(num_colors + 1)
            color_dirty.resize(num_colors)
            dirty_buffer.resize(num_nodes / BLOCK_SIZE + num_colors)
            dirty = <char[:num_nodes / BLOCK_SIZE + num_colors]> \
                dirty_buffer.data()

            with nogil:
                # Sort nodes by color, split each color's nodes into blocks,
                # and mark every color and block as dirty
                sort_by_color(colors, num_nodes, num_colors, color_offsets,
                              color_order, num_threads)
                block_offsets[0] = 0
                for color in range(num_colors):
                    block_offsets[color + 1] = block_offsets[color] + \
                        (color_offsets[color + 1] - color_offsets[color] +
                         BLOCK_SIZE - 1) / BLOCK_SIZE
                    color_dirty[color] = 1
                fill(&dirty[0], &dirty[0] + block_offsets[num_colors], 1)
                for k in prange(num_nodes, num_threads=num_threads):
                    i = color_order[k]
                    color = colors[i]
                    blocks[i] = block_offsets[color] + \
                        (k - color_offsets[color]) / BLOCK_SIZE

                # Initialize the fixed-point community weights, and mark every
                # node as active
                for i in prange(num_cells, num_threads=num_threads):
                    community_weights_fixed[i] = 0
                for i in prange(num_nodes, num_threads=num_threads):
                    atomic_add(community_weights_fixed[communities[i]],
                               llround(weighted_degrees[i] * scale))
                    active[i] = 1

            # Run sweeps until no node moves
            any_moved = run_sweeps(data, indices, indptr, leiden_iteration,
                                   communities, old_communities,
                                   weighted_degrees, community_weights_fixed,
                                   scale, scaled_resolution_fixed, colors,
                                   color_order, blocks, color_offsets,
                                   block_offsets, active, dirty, color_dirty,
                                   map_keys, map_weights, map_slots, num_nodes,
                                   num_colors, num_threads)

        # If no nodes moved during this Leiden iteration's move phase, we have
        # globally converged
        if not any_moved:
            # If Leiden converged on the very first iteration, every cell ended
            # up in a cluster by itself. This is rarely what the user wants.
            if leiden_iteration == 0:
                error_message = 'every cell ended up in a cluster by itself'
                if resolution > <float> 1:
                    error_message += '; consider decreasing resolution'
                raise ValueError(error_message)

            # Map each cell's refined community through `communities` (the
            # move-phase labels of the nodes in the supergraph) into
            # `refined_communities` (already allocated and no longer needed)
            # and count cluster sizes in the same pass. Keeping the pre-merge
            # labels in `refined_communities` while writing merged, contiguous
            # labels to `final_communities` avoids cell-order dependence when
            # merging clusters smaller than `min_cluster_size`.
            for i in prange(num_cells, nogil=True, num_threads=num_threads):
                community_sizes[i] = 0
            for i in prange(num_cells, nogil=True, num_threads=num_threads):
                community = communities[final_communities[i]]
                refined_communities[i] = community
                atomic_add(community_sizes[community], 1)
            num_final_communities = 0
            for community in range(num_cells):
                community_size = community_sizes[community]
                if community_size >= min_cluster_size:
                    original_to_contiguous[community] = num_final_communities
                    num_final_communities += 1
            num_errors = 0
            for i in prange(num_cells, nogil=True, num_threads=num_threads):
                community = refined_communities[i]
                if community_sizes[community] < min_cluster_size:
                    # Cell's community is too small, reassign to one of its
                    # neighbors' communities
                    found = 0
                    for k in range(neighbors.shape[1]):
                        neighbor = neighbors[i, k]
                        if neighbor >= num_cells or neighbor == i:
                            break
                        other_community = refined_communities[neighbor]
                        if community_sizes[other_community] >= \
                                min_cluster_size:
                            final_communities[i] = \
                                original_to_contiguous[other_community]
                            found = 1
                            break
                    if not found:
                        num_errors += 1
                else:
                    # Cell's community is large enough, just remap its label
                    final_communities[i] = original_to_contiguous[community]
            if num_errors:
                # Find the first offending cell, to report the same error as a
                # sequential scan would
                for i in range(num_cells):
                    community = refined_communities[i]
                    if community_sizes[community] >= min_cluster_size:
                        continue
                    for neighbor in neighbors[i]:
                        if neighbor >= num_cells:
                            # Out-of-bounds neighbor index
                            return num_final_communities, True, False
                        elif neighbor == i:
                            # Self-neighbors
                            return num_final_communities, False, True
                        other_community = refined_communities[neighbor]
                        if community_sizes[other_community] >= \
                                min_cluster_size:
                            break
                    else:
                        error_message = (
                            f'cell {i} and all of its '
                            f'{neighbors.shape[1]:,} nearest neighbors '
                            f'are in clusters smaller than '
                            f'min_cluster_size ({min_cluster_size:,}), so '
                            f'it cannot be assigned a cluster label; '
                            f'consider decreasing min_cluster_size')
                        if resolution > <float> 1:
                            error_message += ' and/or resolution'
                        raise ValueError(error_message)
            return num_final_communities, False, False

        # 2) Refinement phase:
        #    Refine the communities found in the move phase by allowing them to
        #    be broken up into smaller communities. This avoids disconnected
        #    communities (i.e. communities that do not form a single
        #    connected component, where the only way to get from one part of
        #    the community to another is to take a path that goes outside the
        #    community), and helps avoid poorly connected communities.
        #
        #    This phase starts by placing each node in its own "refined
        #    community", then moves nodes from one "refined community" to
        #    another to improve the objective, subject to the constraint that
        #    nodes cannot be moved across the boundaries of the communities
        #    found in the move phase. In effect, we perform a second round of
        #    community detection within each of the original ("unrefined")
        #    communities.

        if verbose:
            print(f'Leiden iteration {leiden_iteration:,}, refinement')

        # Initialize `refined_communities` (each node's refined community) so
        # that each node is its own refined community. To reflect this,
        # initialize `refined_community_weights` (the total weighted degree of
        # all nodes in the refined community) to the weighted degree of the
        # node itself. The parallel refinement phase tracks these weights in
        # fixed point, in `community_weights_fixed` (which the parallel move
        # phase no longer needs), and also needs each node's `moved` flag
        # (`active`) to start off cleared.
        with nogil:
            if num_threads == 1 and not match_parallel:
                for i in range(num_nodes):
                    refined_communities[i] = i
                    refined_community_weights[i] = weighted_degrees[i]
            else:
                for i in prange(num_nodes, num_threads=num_threads):
                    refined_communities[i] = i
                    community_weights_fixed[i] = \
                        llround(weighted_degrees[i] * scale)
                    active[i] = 0

        if num_threads == 1 and not match_parallel:
            # Sequential refinement phase: visit each node in order, moving it
            # if it is alone in its refined community and moving it to another
            # refined community in the same unrefined community increases the
            # objective. Visiting the nodes of each unrefined community in
            # order gives the same result, since only nodes in the same
            # unrefined community affect each other.
            with nogil:
                for i in range(num_nodes):
                    # Nodes are visited in order, so hardware prefetchers
                    # handle `indptr`, `indices` and `data`, but not the
                    # communities and refined communities of the next node's
                    # neighbors; prefetch those for its first 16 neighbors
                    # (the prefetching in the loop over the node's edges below
                    # covers the rest)
                    if i + 1 < num_nodes:
                        for j in range(indptr[i + 1],
                                       indptr[i + 1] + min(
                                           indptr[i + 2] - indptr[i + 1],
                                           16)):
                            PREFETCH(&communities[indices[j]])
                            PREFETCH(&refined_communities[indices[j]])

                    # Nodes can only be moved if they are in a refined
                    # community by themselves. Once a node has been merged into
                    # a refined community, it can no longer be moved. To check
                    # whether this is the case, see if the node's refined
                    # community weight still equals its own weighted degree.
                    # (Every node is visited exactly once, so when a node is
                    # visited, it is still in the refined community it started
                    # in, whose label is its own index.)
                    #
                    # This condition guarantees the resulting refined
                    # communities will never become disconnected, since
                    # disconnected communities can only happen when a node gets
                    # moved that was forming a bridge between two parts of its
                    # community, and a node that is in a community by itself
                    # will never form such a bridge, as there are no other
                    # nodes in its community for it to form a bridge between!
                    weighted_degree = weighted_degrees[i]
                    if weighted_degree != refined_community_weights[i]:
                        continue

                    # Tabulate the total edge weight connecting this node to
                    # each refined community in the same unrefined community.
                    # We only get here when the node is alone in its refined
                    # community, so its one edge into that community is the
                    # self-loop, which sits at `indptr[i]` from iteration 1
                    # onwards; skip it, as in the move phase.
                    unrefined_community = communities[i]
                    start_index = indptr[i]
                    end_index = indptr[i + 1]
                    if leiden_iteration and start_index != end_index and \
                            <unsigned> indices[start_index] == i:
                        start_index = start_index + 1
                    for j in range(start_index, end_index):
                        if j < end_index - 16:
                            PREFETCH(&communities[indices[j + 16]])
                            PREFETCH(&refined_communities[indices[j + 16]])
                        other = indices[j]
                        if communities[other] != unrefined_community:
                            continue
                        other_community = refined_communities[other]
                        if not map_add(map_keys[0], map_weights[0],
                                       map_slots[0], other_community,
                                       <double> data[j]):
                            out_of_memory = True
                        PREFETCH(&refined_community_weights[other_community])

                    # Find `new_community`, the community that would lead to
                    # the largest positive change in the objective
                    # (`delta_objective`) if we moved this node to it.
                    #
                    # Unlike in the move phase, `base_delta` (the change in the
                    # objective from leaving the node where it is) is always
                    # exactly zero here, so we don't compute it. The node is
                    # alone in its refined community, so `community_weight`
                    # equals `weighted_degree` and the resolution term cancels
                    # out, and its only edge to its own refined community is
                    # the self-loop we skipped above.
                    scaled_resolution_times_weighted_degree = \
                        scaled_resolution * weighted_degree
                    best_delta_objective = 0
                    for entry_index in range(map_slots[0].size()):
                        slot = map_slots[0][entry_index]
                        other_community = map_keys[0][slot]
                        delta_objective = map_weights[0][slot] - \
                            scaled_resolution_times_weighted_degree * \
                            refined_community_weights[other_community]
                        if delta_objective > best_delta_objective:
                            best_delta_objective = delta_objective
                            new_community = other_community
                    map_clear(map_keys[0], map_slots[0])

                    # If this node's community assignment is suboptimal (i.e.
                    # at least one community had `delta_objective` larger than
                    # 0), move it to the community with the largest
                    # `delta_objective`. Update the community weights to
                    # account for the move: add the moved node's weighted
                    # degree to its new community's weight. (Don't bother
                    # subtracting it from its old community, which is now empty
                    # and will not be visited again.)
                    if best_delta_objective > 0:
                        refined_communities[i] = new_community
                        refined_community_weights[new_community] += \
                            weighted_degree
            if out_of_memory:
                raise MemoryError
        else:
            run_refinement(data, indices, indptr, leiden_iteration,
                           communities, refined_communities, weighted_degrees,
                           community_weights_fixed, scale,
                           scaled_resolution_fixed, color_order, color_offsets,
                           active, map_keys, map_weights, map_slots,
                           num_colors, num_threads)

        with nogil:
            # Each refined community's label is the index of its "root", the
            # one node in it that never moved. Relabel the refined communities
            # to make them contiguous integers, numbering them in ascending
            # order of root. This makes it easier to create a new CSR graph in
            # the aggregation phase, where each refined community becomes a
            # single node. `contiguous[i]` is the number of roots up to and
            # including node `i`.
            for i in prange(num_nodes, num_threads=num_threads):
                contiguous[i] = refined_communities[i] == i
            inclusive_scan(contiguous, num_nodes, num_threads)
            num_refined_communities = contiguous[num_nodes - 1]

            # Relabel, and set up the supergraph's `communities` and
            # `weighted_degrees`: each supernode starts off in its refined
            # community's unrefined community (so if multiple refined
            # communities were part of the same unrefined community, their
            # nodes in the supergraph start off with the same community label
            # as each other), and its weighted degree is its refined
            # community's weight. Write the supergraph's `communities` to
            # `group_members`, which is free now, and then swap the two.
            # `weighted_degrees` can be overwritten in place, since nothing
            # reads it until the next iteration.
            for i in prange(num_nodes, num_threads=num_threads):
                root = refined_communities[i]
                community = contiguous[root] - 1
                refined_communities[i] = community
                if root == i:
                    group_members[community] = communities[i]
                    if num_threads == 1 and not match_parallel:
                        weighted_degrees[community] = \
                            refined_community_weights[i]
                    else:
                        weighted_degrees[community] = \
                            community_weights_fixed[i] / scale
        communities, group_members = group_members, communities
        PyErr_CheckSignals()

        # 3) Aggregation phase:
        #    Aggregate the graph into a "supergraph" where each refined
        #    community becomes a node, and edge weights are summed across
        #    inter-community edges.
        if verbose:
            print(f'Leiden iteration {leiden_iteration:,}, aggregation')

        # If this is not the first Leiden iteration, update each cell's refined
        # community in `final_communities` by mapping it through
        # `refined_communities`, to account for the aggregation. In other
        # words, if a cell's community label was `x` before the aggregation,
        # its new community label will be `refined_communities[x]`.
        #
        # For instance, if this is the second iteration, then right before this
        # step, `final_communities` contained each cell's refined community
        # from the first iteration's move phase (because `refined_communities`
        # pointed to it on the first iteration). But during the second
        # iteration's move and refine phases, some of these refined communities
        # (which each became a node in the supergraph during the first
        # iteration's aggregation phase) changed labels. `refined_communities`
        # contains a mapping from nodes (i.e. the previous iteration's refined
        # communities) to the current iteration's refined communities. So by
        # mapping through `refined_communities`, we update the constituent
        # cells of these refined communities from the previous iteration's
        # refined communities to the current iteration's refined communities.
        #
        # Allocate the row buffers on the first iteration, when there are the
        # most refined communities
        if row_threads_buffer.size() == 0:
            row_threads_buffer.resize(num_refined_communities)
            row_offsets_buffer.resize(num_refined_communities)
            row_threads = <unsigned[:num_refined_communities]> \
                row_threads_buffer.data()
            row_offsets = <unsigned long long[:num_refined_communities]> \
                row_offsets_buffer.data()

        # Set up ping-pong pointers for the supergraph, since the current graph
        # is read while the supergraph is written. On the first two
        # iterations, allocate the buffers underlying these pointers.
        # A supergraph with `num_refined_communities` nodes has at most
        # `num_refined_communities ** 2` edges. Thus, the new
        # edge count must be at most `num_refined_communities ** 2` or
        # the current graph's number of edges, whichever is less. (Memory is
        # only used once it is written, so the excess costs nothing.)
        if leiden_iteration % 2 == 0:
            if leiden_iteration == 0:
                num_edges = min(<unsigned long long> num_refined_communities *
                                num_refined_communities,
                                <unsigned long long> indptr[num_nodes])
                data_buffer.resize(num_edges)
                indices_buffer.resize(num_edges)
                indptr_buffer.resize(num_refined_communities + 1)
            next_data = data_buffer.data()
            next_indices = indices_buffer.data()
            next_indptr = indptr_buffer.data()
        else:
            if leiden_iteration == 1:
                num_edges = min(<unsigned long long> num_refined_communities *
                                num_refined_communities,
                                <unsigned long long> indptr[num_nodes])
                data_buffer_alt.resize(num_edges)
                indices_buffer_alt.resize(num_edges)
                indptr_buffer_alt.resize(num_refined_communities + 1)
            next_data = data_buffer_alt.data()
            next_indices = indices_buffer_alt.data()
            next_indptr = indptr_buffer_alt.data()

        with nogil:
            if leiden_iteration > 0:
                for i in prange(num_cells, num_threads=num_threads):
                    final_communities[i] = \
                        refined_communities[final_communities[i]]

            # Group nodes by refined community
            group_by_label(refined_communities, num_nodes,
                           num_refined_communities, group_offsets,
                           group_members, num_threads)

            # Build the supergraph's rows in `NUM_AGGREGATION_WAVES` waves of
            # refined communities. For each wave:
            # 1. Build each refined community's row in parallel, into
            #    per-thread buffers, recording which thread's buffer holds each
            #    row (`row_threads`) and where (`row_offsets`). Sum the edge
            #    weights to each other refined community in the order they're
            #    first encountered when visiting the community's nodes in
            #    ascending order and each node's edges in order, then write the
            #    self-edge first (so the next iteration finds each node's
            #    self-loop at the start of its row), then the other edges in
            #    order of first encounter. This is exactly what a sequential
            #    pass would produce.
            # 2. Find where each row goes in the supergraph, then copy each row
            #    into place.
            edges_written = 0
            next_indptr[0] = 0
            wave_size = \
                (num_refined_communities + NUM_AGGREGATION_WAVES - 1) / \
                NUM_AGGREGATION_WAVES
            wave_start = 0
            while wave_start < num_refined_communities and not out_of_memory:
                wave_end = min(wave_start + wave_size, num_refined_communities)

                # Step 1
                with parallel(num_threads=num_threads):
                    thread_index = threadid()
                    thread_slot = thread_index * THREAD_STRIDE
                    thread_data[thread_slot].clear()
                    thread_indices[thread_slot].clear()
                    for community in prange(wave_start, wave_end,
                                            schedule='guided'):
                        node_to_community_weight = 0
                        for k in range(group_offsets[community],
                                       group_offsets[community + 1]):
                            # Prefetch the start of the node's row eight nodes
                            # ahead, and its row four nodes ahead. Two nodes
                            # ahead, prefetch the refined communities of its
                            # first 16 neighbors, which the prefetching in the
                            # loop over its edges below doesn't cover.
                            if k + 8 < group_offsets[community + 1]:
                                PREFETCH(&indptr[group_members[k + 8]])
                            if k + 4 < group_offsets[community + 1]:
                                future_i = group_members[k + 4]
                                PREFETCH(&indices[indptr[future_i]])
                                PREFETCH(&data[indptr[future_i]])
                            if k + 2 < group_offsets[community + 1]:
                                future_i = group_members[k + 2]
                                for j in range(indptr[future_i],
                                               indptr[future_i] + min(
                                                   indptr[future_i + 1] -
                                                   indptr[future_i], 16)):
                                    PREFETCH(&refined_communities[indices[j]])
                            i = group_members[k]
                            start_index = indptr[i]
                            end_index = indptr[i + 1]
                            # The self-loop, if there is one, is the first
                            # entry of the row. Add it twice to cancel the
                            # halving below, which is there to undo the
                            # double-counting of symmetric edges and shouldn't
                            # apply to a self-loop.
                            if leiden_iteration and \
                                    start_index != end_index and \
                                    <unsigned> indices[start_index] == i:
                                node_to_community_weight = \
                                    node_to_community_weight + \
                                    2 * <double> data[start_index]
                                start_index = start_index + 1
                            for j in range(start_index, end_index):
                                if j < end_index - 16:
                                    PREFETCH(&refined_communities[
                                        indices[j + 16]])
                                other_community = \
                                    refined_communities[indices[j]]
                                if other_community == community:
                                    node_to_community_weight = \
                                        node_to_community_weight + \
                                        <double> data[j]
                                elif not map_add(map_keys[thread_slot],
                                                 map_weights[thread_slot],
                                                 map_slots[thread_slot],
                                                 other_community,
                                                 <double> data[j]):
                                    atomic_or(out_of_memory, True)

                        # Halve the intra-community edges, which will become
                        # self-edges in the supergraph. This is necessary
                        # because the input graph is symmetric, so if nodes `i`
                        # and `j` are in the same community `community`, edges
                        # i -> j and j -> i will both count towards the
                        # self-edge. Non-self-edges are not a problem because
                        # edge i -> j and edge j -> i will appear separately in
                        # the supergraph with the same weight: thus, the
                        # supergraph will be symmetric, like the input graph.
                        node_to_community_weight = \
                            node_to_community_weight * 0.5

                        # Write out the self-edge first, if there is one. Every
                        # edge weight is positive, so a nonzero weight here
                        # means some node in this community had an edge to
                        # another node in it, or to itself. Then write out the
                        # remaining edges.
                        row_threads[community] = thread_index
                        row_offsets[community] = \
                            thread_data[thread_slot].size()
                        if node_to_community_weight != 0 and not append_edge(
                                thread_data[thread_slot],
                                thread_indices[thread_slot],
                                <float> node_to_community_weight,
                                community):
                            atomic_or(out_of_memory, True)
                        for entry_index in range(
                                map_slots[thread_slot].size()):
                            slot = map_slots[thread_slot][entry_index]
                            if not append_edge(
                                    thread_data[thread_slot],
                                    thread_indices[thread_slot],
                                    <float> map_weights[thread_slot][slot],
                                    map_keys[thread_slot][slot]):
                                atomic_or(out_of_memory, True)
                        row_lengths[community] = \
                            thread_data[thread_slot].size() - \
                            row_offsets[community]
                        map_clear(map_keys[thread_slot],
                                  map_slots[thread_slot])

                # Step 2
                for community in range(wave_start, wave_end):
                    edges_written += row_lengths[community]
                    next_indptr[community + 1] = edges_written
                for community in prange(wave_start, wave_end,
                                        num_threads=num_threads):
                    thread_slot = row_threads[community] * THREAD_STRIDE
                    memcpy(next_data + next_indptr[community],
                           thread_data[thread_slot].data() +
                           row_offsets[community],
                           row_lengths[community] * sizeof(float))
                    memcpy(next_indices + next_indptr[community],
                           thread_indices[thread_slot].data() +
                           row_offsets[community],
                           row_lengths[community] * sizeof(signed_integer))
                wave_start = wave_end

        if out_of_memory:
            raise MemoryError

        # If this is the first iteration, switch `refined_communities` to a
        # separate buffer to avoid overwriting the original (which we need to
        # determine the final clusters)
        if leiden_iteration == 0:
            refined_communities_buffer.resize(num_cells)
            refined_communities = \
                <unsigned[:num_cells]> refined_communities_buffer.data()

        # Swap memoryviews so the next iteration uses the new graph
        data = <float[:edges_written]> next_data
        indices = <signed_integer[:edges_written]> next_indices
        indptr = <signed_integer[:num_refined_communities + 1]> next_indptr

        # Update `num_nodes` to reflect that the number of nodes in the
        # supergraph is the number of refined communities
        num_nodes = num_refined_communities
        PyErr_CheckSignals()

        # Now we are done this Leiden iteration
        leiden_iteration += 1