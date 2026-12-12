from libcpp.vector cimport vector


# NUMA-aware allocation of zeroed memory, underlying `numa_zeros()` in
# utils.py and `numa_vector` below. Large allocations get fresh pages from
# `mmap()` on Linux, bypassing glibc's malloc arena so that each thread gets
# memory on its own NUMA node on first touch, with huge pages used where they
# won't cause NUMA imbalance or OS defragmentation stalls. Smaller allocations,
# and all allocations on other platforms, use `calloc()`. Either way, the
# memory is zero-initialized.
#
# `num_threads` is the number of threads that will first touch the memory
# (i.e. write to it before anything else does), each touching a contiguous
# chunk. When it is 1, or there is only one NUMA node, the memory cannot be
# split across NUMA nodes, so it is eligible for huge pages. Otherwise, we
# bind the mapping to `MPOL_LOCAL` so Linux AutoNUMA won't migrate pages away
# from their first-touch nodes, and use huge pages only if each NUMA node's
# share is at least 8 huge pages (16 MB on x86): below that, the huge page
# straddling each boundary between NUMA nodes is a large fraction of a node's
# share and is placed entirely on one node, risking NUMA imbalance.
#
# System information is read once (per extension module, since each module
# compiles its own copy of this code) on the first allocation.

cdef extern from * nogil:
    """
    #include <cstdint>
    #include <cstdio>
    #include <cstdlib>
    #include <cstring>
    #include <new>
    #ifdef __linux__
    #include <sched.h>
    #include <sys/mman.h>
    #include <sys/syscall.h>
    #include <unistd.h>
    #endif

    #ifdef __linux__
    // Allocations of at least this many bytes use `mmap()`
    constexpr size_t NUMA_MMAP_MIN_BYTES = 1ULL << 20;

    // Linux `mbind()` policy: place each page on the node that first writes it
    constexpr int NUMA_MPOL_LOCAL = 4;

    // Multi-threaded allocations split across NUMA nodes only use huge pages
    // if each node's share is at least this many huge pages
    constexpr size_t NUMA_MIN_HUGE_PAGES_PER_NODE = 8;

    struct numa_system_info {
        size_t huge_page_size = 2ULL << 20;  // fallback if unreadable
        unsigned huge_page_order = 9;        // log2(huge page / normal page)
        bool thp_always = false;             // OS uses huge pages by default
        bool thp_madvise = false;            // OS uses huge pages on request
        bool defrag_can_pause = false;       // huge-page fault can pause to defrag
        unsigned num_numa_nodes = 1;
        uint64_t usable_node_mask = 1;       // bitmask of usable NUMA nodes (< 64)
    };

    // Read a small system file (at most `size - 1` bytes) into `buffer`;
    // return false if it can't be read
    inline bool numa_read_file(const char* path, char* buffer, size_t size) {
        FILE* file = std::fopen(path, "r");
        if (!file) return false;
        size_t length = std::fread(buffer, 1, size - 1, file);
        std::fclose(file);
        buffer[length] = '\\0';
        return length > 0;
    }

    // Call `f(i)` for each number in a range list like "0-47,96-143"
    template<class F>
    inline void numa_for_each_in_list(const char* list, F f) {
        char* end;
        for (;;) {
            long first = std::strtol(list, &end, 10);
            if (end == list) return;
            long last = *end == '-' ? std::strtol(end + 1, &end, 10) : first;
            for (long i = first; i <= last; i++) f(i);
            if (*end != ',') return;
            list = end + 1;
        }
    }

    inline numa_system_info numa_read_system_info() {
        numa_system_info info;
        char buffer[4096];

        // Huge page size: 2 MB on x86, but e.g. 512 MB on ARM with 64 KB
        // normal pages. Also record how many doublings of a normal page make
        // one huge page (needed to read /proc/buddyinfo below).
        if (numa_read_file(
                "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size",
                buffer, sizeof(buffer))) {
            unsigned long long size = std::strtoull(buffer, nullptr, 10);
            if (size > 0) info.huge_page_size = size;
        }
        long base_page_size = sysconf(_SC_PAGESIZE);
        if (base_page_size > 0) {
            unsigned order = 0;
            for (size_t s = static_cast<size_t>(base_page_size);
                 s < info.huge_page_size; s <<= 1)
                ++order;
            info.huge_page_order = order;
        }

        // Read Linux's Transparent Huge Page (THP) settings. Each file lists
        // options with the active one in brackets, e.g. "[madvise]":
        // - `enabled`: "always" (OS uses huge pages automatically), "madvise"
        //   (only when we opt in), or "never".
        // - `defrag`: what happens when no free huge page is ready. Under
        //   "defer" or "never", the OS immediately falls back to normal pages.
        //   Under the other modes ("always", "madvise", "defer+madvise"), a
        //   huge-page allocation can pause the thread to defragment RAM
        //   (causing ~10x slowdowns on busy machines), so we check for free
        //   huge pages first.
        if (numa_read_file("/sys/kernel/mm/transparent_hugepage/enabled",
                           buffer, sizeof(buffer))) {
            info.thp_always = std::strstr(buffer, "[always]") != nullptr;
            info.thp_madvise = std::strstr(buffer, "[madvise]") != nullptr;
            if ((info.thp_always || info.thp_madvise) &&
                numa_read_file("/sys/kernel/mm/transparent_hugepage/defrag",
                               buffer, sizeof(buffer))) {
                info.defrag_can_pause = info.thp_madvise
                    ? !std::strstr(buffer, "[defer]") &&
                      !std::strstr(buffer, "[never]")
                    : std::strstr(buffer, "[always]") != nullptr;
            }
        }

        // Count the NUMA nodes containing at least one CPU this process may
        // run on, which excludes memory-only nodes (e.g. HBM or CXL memory)
        // and nodes outside the process's cpuset (e.g. under Slurm)
        cpu_set_t cpus;
        char cpu_list[4096];
        unsigned num_nodes = 0;
        uint64_t node_mask = 0;
        if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0 &&
                numa_read_file("/sys/devices/system/node/has_cpu", buffer,
                               sizeof(buffer))) {
            numa_for_each_in_list(buffer, [&](long node) {
                char path[64];
                std::snprintf(path, sizeof(path),
                              "/sys/devices/system/node/node%ld/cpulist",
                              node);
                bool usable = false;
                if (numa_read_file(path, cpu_list, sizeof(cpu_list)))
                    numa_for_each_in_list(cpu_list, [&](long cpu) {
                        usable |= cpu < CPU_SETSIZE && CPU_ISSET(cpu, &cpus);
                    });
                if (usable) {
                    if (node >= 0 && node < 64)
                        node_mask |= 1ULL << node;
                    num_nodes += 1;
                }
            });
        }
        if (num_nodes > 0) {
            info.num_numa_nodes = num_nodes;
            info.usable_node_mask = node_mask;
        }
        return info;
    }

    inline const numa_system_info& numa_get_system_info() {
        static const numa_system_info info = numa_read_system_info();
        return info;
    }

    // Check /proc/buddyinfo to see if every usable NUMA node already has at
    // least 2x `needed_pages` ready-to-use huge pages in RAM (the 2x margin
    // accounts for other threads or processes grabbing memory before we touch
    // ours). Each line in /proc/buddyinfo lists counts of free contiguous
    // blocks of 2^0, 2^1, 2^2, ... normal pages, so blocks at index
    // `order >= huge_page_order` can satisfy huge-page allocations without
    // pausing to defragment RAM. Returns false if /proc/buddyinfo can't be
    // read.
    inline bool numa_has_free_hugepages(const numa_system_info& info,
                                        size_t needed_pages) {
        if (info.usable_node_mask == 0) return false;
        FILE* file = std::fopen("/proc/buddyinfo", "r");
        if (!file) return false;

        size_t free_pages[64] = {};
        char line[512];
        while (std::fgets(line, sizeof(line), file)) {
            long node = -1;
            int offset = 0;
            if (std::sscanf(line, "Node %ld, zone %*s %n",
                            &node, &offset) != 1 || offset <= 0 ||
                    node < 0 || node >= 64 ||
                    !(info.usable_node_mask & (1ULL << node)))
                continue;

            const char* p = line + offset;
            char* end = nullptr;
            for (unsigned order = 0; ; ++order) {
                unsigned long long count = std::strtoull(p, &end, 10);
                if (end == p) break;
                if (order >= info.huge_page_order)
                    free_pages[node] += static_cast<size_t>(count) <<
                        (order - info.huge_page_order);
                p = end;
            }
        }
        std::fclose(file);

        for (unsigned n = 0; n < 64; ++n) {
            if ((info.usable_node_mask & (1ULL << n)) &&
                    free_pages[n] / 2 < needed_pages)
                return false;
        }
        return true;
    }

    // Round the length of large mappings up to a multiple of the huge page
    // size, so that recent kernels (6.7+) align them to huge page boundaries.
    // Don't round up mappings smaller than one huge page: they can't contain
    // a huge page anyway, and rounding them up could let a single write
    // commit an entire huge page (e.g. 512 MB with 64 KB base pages).
    inline size_t numa_mapping_length(size_t num_bytes) {
        size_t huge_page_size = numa_get_system_info().huge_page_size;
        if (num_bytes < huge_page_size) return num_bytes;
        return (num_bytes + huge_page_size - 1) / huge_page_size *
            huge_page_size;
    }
    #endif

    inline void* numa_allocate(size_t num_bytes, unsigned num_threads) {
    #ifdef __linux__
        if (num_bytes >= NUMA_MMAP_MIN_BYTES) {
            const numa_system_info& info = numa_get_system_info();
            size_t length = numa_mapping_length(num_bytes);
            void* pointer = mmap(nullptr, length, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (pointer == MAP_FAILED) throw std::bad_alloc();
            #ifdef SYS_mbind
            if (info.num_numa_nodes > 1 && num_threads > 1)
                (void) syscall(SYS_mbind, pointer, length, NUMA_MPOL_LOCAL,
                               nullptr, 0UL, 0U);
            #endif
            if (num_bytes >= info.huge_page_size) {
                unsigned active_nodes = num_threads < info.num_numa_nodes
                    ? num_threads : info.num_numa_nodes;
                if (active_nodes == 0) active_nodes = 1;
                size_t pages_per_node =
                    length / info.huge_page_size / active_nodes;
                bool huge = active_nodes == 1 ||
                    pages_per_node >= NUMA_MIN_HUGE_PAGES_PER_NODE;
                if (huge && info.defrag_can_pause)
                    huge = numa_has_free_hugepages(info, pages_per_node);
                if (!huge && info.thp_always)
                    madvise(pointer, length, MADV_NOHUGEPAGE);
                else if (huge && info.thp_madvise)
                    madvise(pointer, length, MADV_HUGEPAGE);
            }
            return pointer;
        }
    #endif
        (void) num_threads;
        void* pointer = std::calloc(num_bytes > 0 ? num_bytes : 1, 1);
        if (!pointer) throw std::bad_alloc();
        return pointer;
    }

    inline void numa_free(void* pointer, size_t num_bytes) noexcept {
    #ifdef __linux__
        if (num_bytes >= NUMA_MMAP_MIN_BYTES) {
            munmap(pointer, numa_mapping_length(num_bytes));
            return;
        }
    #endif
        (void) num_bytes;
        std::free(pointer);
    }
    """
    void* numa_allocate(size_t num_bytes, unsigned num_threads) except +
    void numa_free(void* pointer, size_t num_bytes) noexcept


# Two drop-in replacements for Cython's `vector` that avoid needless
# zero-initialization. Both are `std::vector`s with custom allocators, so they
# support the full `vector` interface.
# - `uninitialized_vector`: leaves new elements uninitialized. Use it for small
#   arrays and for arrays resized many times.
# - `numa_vector`: gets its memory from `numa_allocate()`, so new elements are
#   already zero. Use it for large arrays resized at most a few times. Its
#   constructor takes the number of threads that will first touch its memory
#   (default 1; see `numa_allocate()`), e.g.
#   `buffer = numa_vector[float](num_threads)`.

cdef extern from * nogil:
    """
    #include <memory>
    #include <type_traits>
    #include <vector>

    // A simplified standalone version of boost::noinit_adaptor: an allocator
    // adaptor that default-initializes new elements instead of
    // value-initializing them, i.e. leaves them uninitialized
    template<class A>
    struct noinit_adaptor : A {
        noinit_adaptor() = default;
        using A::A;

        template<class B>
        noinit_adaptor(const noinit_adaptor<B>& other) noexcept
            : A(static_cast<const B&>(other)) {}

        template<class U>
        struct rebind {
            typedef noinit_adaptor<typename std::allocator_traits<A>::template
                                   rebind_alloc<U>> other;
        };

        template<class U>
        void construct(U* p) {
            ::new(p) U;
        }

        template<class U, class V>
        void construct(U* p, const V& v) {
            ::new(p) U(v);
        }

        template<class U>
        void destroy(U* p) {
            p->~U();
        }
    };

    // An allocator that allocates with `numa_allocate()`
    template<class T>
    struct numa_allocator {
        using value_type = T;

        // On assignment and swap, adopt the other vector's allocator (and
        // thus its `num_threads`), so that e.g.
        // `buffer = numa_vector[float](num_threads)` works
        using propagate_on_container_copy_assignment = std::true_type;
        using propagate_on_container_move_assignment = std::true_type;
        using propagate_on_container_swap = std::true_type;

        unsigned num_threads = 1;

        numa_allocator() noexcept = default;
        explicit numa_allocator(unsigned num_threads) noexcept
            : num_threads(num_threads) {}
        template<class U>
        numa_allocator(const numa_allocator<U>& other) noexcept
            : num_threads(other.num_threads) {}

        T* allocate(size_t n) {
            return static_cast<T*>(numa_allocate(n * sizeof(T), num_threads));
        }
        void deallocate(T* p, size_t n) noexcept {
            numa_free(p, n * sizeof(T));
        }

        // Any `numa_allocator` can free memory from any other
        template<class U>
        bool operator==(const numa_allocator<U>&) const noexcept {
            return true;
        }
        template<class U>
        bool operator!=(const numa_allocator<U>&) const noexcept {
            return false;
        }
    };

    template<class T>
    using noinit_allocator = noinit_adaptor<std::allocator<T>>;
    template<class T>
    using numa_noinit_allocator = noinit_adaptor<numa_allocator<T>>;

    template<class T>
    using uninitialized_vector = std::vector<T, noinit_allocator<T>>;

    // Skip zero-initialization, since `numa_allocate()` zeroes memory itself.
    // Make `clear()` free the memory, so a later `resize()` gets freshly
    // zeroed memory from `numa_allocate()` instead of reusing old elements.
    template<class T>
    struct numa_vector : std::vector<T, numa_noinit_allocator<T>> {
        explicit numa_vector(unsigned num_threads = 1)
            : numa_vector::vector(numa_noinit_allocator<T>(num_threads)) {}
        void clear() noexcept {
            typename numa_vector::vector(this->get_allocator()).swap(*this);
        }
    };
    """
    cdef cppclass noinit_allocator[T]:
        pass

    cdef cppclass numa_noinit_allocator[T]:
        pass

    # Inherit `vector`'s declarations, including its iterators, which take
    # the allocator into account
    cdef cppclass uninitialized_vector[T](vector[T, noinit_allocator[T]]):
        uninitialized_vector() except +
        uninitialized_vector(uninitialized_vector&) except +
        uninitialized_vector(size_t) except +
        uninitialized_vector(size_t, T&) except +

    cdef cppclass numa_vector[T](vector[T, numa_noinit_allocator[T]]):
        numa_vector() except +
        numa_vector(unsigned num_threads) except +
        void clear() noexcept
