from libcpp.vector cimport vector


# NUMA-aware allocation of zeroed memory, underlying `numa_zeros()` in
# utils.py and `numa_vector` below. Large allocations get fresh pages from
# `mmap()` on Linux, bypassing glibc's malloc arena so that NUMA first-touch
# placement is guaranteed, with Transparent Huge Pages (THP) requested where
# they won't cause NUMA skew. Smaller allocations, and all allocations on other
# platforms, use `calloc()`. Either way, the memory is zero-initialized.
#
# `num_threads` is the number of threads that will first touch the memory
# (i.e. write to it before anything else does), each touching a contiguous
# chunk. When it is 1, or there is only one NUMA node, the memory cannot be
# split across NUMA nodes, so it always gets huge pages. Otherwise, we bind
# the mapping to `MPOL_LOCAL` so Linux AutoNUMA won't scan or migrate pages
# away from their first-touch nodes, and use huge pages only if each NUMA
# node's share is at least 8 huge pages (16 MB on x86): below that, the huge
# page straddling each boundary between NUMA nodes is a large fraction of a
# node's share and is placed entirely on one node, risking NUMA skew.
#
# System information is read once (per extension module, since each module
# compiles its own copy of this code) on the first allocation.

cdef extern from * nogil:
    """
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

    // Linux `mbind()` policy for first-touch allocation without AutoNUMA
    constexpr int NUMA_MPOL_LOCAL = 4;

    // Memory first touched by multiple threads on a multi-NUMA-node system
    // only gets huge pages if each NUMA node's share is at least this many
    // huge pages
    constexpr size_t NUMA_MIN_HUGE_PAGES_PER_NODE = 8;

    struct numa_system_info {
        size_t huge_page_size = 2ULL << 20;  // fallback if sysfs is unreadable
        bool advise_hugepage = false;
        unsigned num_numa_nodes = 1;
    };

    // Read a sysfs file (at most `size - 1` bytes) into `buffer`; return
    // false if the file can't be read
    inline bool numa_read_file(const char* path, char* buffer, size_t size) {
        FILE* file = std::fopen(path, "r");
        if (!file) return false;
        size_t length = std::fread(buffer, 1, size - 1, file);
        std::fclose(file);
        buffer[length] = '\\0';
        return length > 0;
    }

    // Call `f(i)` for each number in a sysfs list like "0-47,96-143"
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
        // base pages
        if (numa_read_file(
                "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size",
                buffer, sizeof(buffer))) {
            unsigned long long size = std::strtoull(buffer, nullptr, 10);
            if (size > 0) info.huge_page_size = size;
        }

        // Request huge pages only when THP is in "madvise" mode (in "always"
        // mode the kernel uses them anyway, and in "never" mode it never
        // does), and only when the kernel won't compact memory synchronously
        // to satisfy the request (~10x slowdowns on fragmented nodes). The
        // selected option in each file is in brackets, e.g. "[madvise]".
        info.advise_hugepage =
            numa_read_file("/sys/kernel/mm/transparent_hugepage/enabled",
                           buffer, sizeof(buffer)) &&
            std::strstr(buffer, "[madvise]") &&
            numa_read_file("/sys/kernel/mm/transparent_hugepage/defrag",
                           buffer, sizeof(buffer)) &&
            (std::strstr(buffer, "[defer]") || std::strstr(buffer, "[never]"));

        // Count the NUMA nodes containing at least one CPU this process may
        // run on, which excludes memory-only nodes (e.g. HBM or CXL memory)
        // and nodes outside the process's cpuset (e.g. under Slurm)
        cpu_set_t cpus;
        char cpu_list[4096];
        if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0 &&
                numa_read_file("/sys/devices/system/node/has_cpu", buffer,
                               sizeof(buffer))) {
            unsigned num_nodes = 0;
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
                num_nodes += usable;
            });
            if (num_nodes > 0) info.num_numa_nodes = num_nodes;
        }
        return info;
    }

    inline const numa_system_info& numa_get_system_info() {
        static const numa_system_info info = numa_read_system_info();
        return info;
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
                bool huge = info.num_numa_nodes == 1 || num_threads <= 1;
                if (!huge) {
                    unsigned num_nodes = num_threads < info.num_numa_nodes ?
                        num_threads : info.num_numa_nodes;
                    huge = num_bytes / num_nodes >=
                        NUMA_MIN_HUGE_PAGES_PER_NODE * info.huge_page_size;
                }
                if (!huge)
                    madvise(pointer, length, MADV_NOHUGEPAGE);
                else if (info.advise_hugepage)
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
