from libc.limits cimport UINT_MAX
from libc.math cimport M_PI
from libcpp.vector cimport vector
from .types cimport indptr_type, unsigned_long_long_


# Cython's `libcpp.cmath` and `libcpp.algorithm` declare every function
# `except +`. Calling one inside a parallel region makes every thread acquire
# the GIL at the start of the region, and also slows down the loop itself. None
# of these functions actually throw, so we redeclare them `noexcept` here.

cdef extern from "<cmath>" namespace "std" nogil:
    int abs(int x) noexcept
    long abs(long x) noexcept
    long long abs(long long x) noexcept
    float abs(float x) noexcept
    double abs(double x) noexcept
    float atan2(float y, float x) noexcept
    double atan2(double y, double x) noexcept
    float ceil(float x) noexcept
    double ceil(double x) noexcept
    float cos(float x) noexcept
    double cos(double x) noexcept
    double erfc(double x) noexcept
    float exp(float x) noexcept
    double exp(double x) noexcept
    float exp2(float x) noexcept
    double exp2(double x) noexcept
    float floor(float x) noexcept
    double floor(double x) noexcept
    double lgamma(double x) noexcept
    float log(float x) noexcept
    double log(double x) noexcept
    float log10(float x) noexcept
    double log10(double x) noexcept
    float log1p(float x) noexcept
    double log1p(double x) noexcept
    float log2(float x) noexcept
    double log2(double x) noexcept
    float nearbyint(float x) noexcept
    double nearbyint(double x) noexcept
    float pow(float x, float y) noexcept
    double pow(double x, double y) noexcept
    float sin(float x) noexcept
    double sin(double x) noexcept
    float sqrt(float x) noexcept
    double sqrt(double x) noexcept
    float tanh(float x) noexcept
    double tanh(double x) noexcept


cdef extern from "<algorithm>" namespace "std" nogil:
    void fill[Iter, T](Iter first, Iter last, const T& value) noexcept
    Iter lower_bound[Iter, T](Iter first, Iter last, const T& value) noexcept
    void nth_element[Iter](Iter first, Iter nth, Iter last) noexcept
    void nth_element[Iter, Compare](Iter first, Iter nth, Iter last,
                                    Compare comp) noexcept
    void sort[Iter](Iter first, Iter last) noexcept
    void sort[Iter, Compare](Iter first, Iter last, Compare comp) noexcept
    Iter upper_bound[Iter, T](Iter first, Iter last, const T& value) noexcept


cdef extern from * nogil:
    """
    #define atomic_add(x, y) _Pragma("omp atomic") x += y
    #define atomic_and(x, y) _Pragma("omp atomic") x &= y
    #define atomic_or(x, y) _Pragma("omp atomic") x |= y
    #define atomic_read(v, x) _Pragma("omp atomic read") v = x
    #define atomic_write(x, y) _Pragma("omp atomic write") x = y
    #define MEMORY_FENCE() _Pragma("omp flush")
    #if defined(_MSC_VER) && defined(_M_ARM64)
    // MSVC's OpenMP library lacks the functions that `omp atomic capture`
    // calls on ARM
    #include <intrin.h>
    #define atomic_capture_add(v, x, y) \\
        v = (unsigned) _InterlockedExchangeAdd((volatile long*) &(x), \\
                                               (long) (y)) + (y)
    #define atomic_subtract(v, x, y) \\
        v = (unsigned) _InterlockedExchangeAdd((volatile long*) &(x), \\
                                               -(long) (y)) - (y)
    #else
    #define atomic_capture_add(v, x, y) \\
        _Pragma("omp atomic capture") v = x += y
    #define atomic_subtract(v, x, y) _Pragma("omp atomic capture") v = x -= y
    #endif
    """
    void atomic_add(unsigned &x, unsigned y)
    void atomic_add(long long &x, long long y)
    void atomic_and(bint &x, bint y)
    void atomic_capture_add(unsigned &v, unsigned &x, unsigned y)
    void atomic_or(bint &x, bint y)
    void atomic_read(unsigned &v, unsigned &x)
    void atomic_read(unsigned long long &v, unsigned long long &x)
    void atomic_write(unsigned long long &x, unsigned long long y)
    void atomic_subtract(unsigned &v, unsigned &x, unsigned y)
    void MEMORY_FENCE()


cdef extern from * nogil:
    """
    #if defined(__GNUC__) || defined(__clang__)
    #define PREFETCH __builtin_prefetch
    #else
    #define PREFETCH
    #endif
    """
    void PREFETCH(const void *addr)


cdef extern from * nogil:
    """
    #if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \\
        defined(_M_IX86)
    #include <immintrin.h>
    #define CPU_PAUSE() _mm_pause()
    #elif defined(_MSC_VER) && defined(_M_ARM64)
    #include <intrin.h>
    #define CPU_PAUSE() __yield()
    #elif defined(__aarch64__)
    #define CPU_PAUSE() __asm__ __volatile__("yield")
    #else
    #define CPU_PAUSE()
    #endif
    """
    # Hint to the CPU that we're in a spin-wait loop
    void CPU_PAUSE()


cdef extern from * nogil:
    """
    #if defined(_MSC_VER)
    #define NOINLINE_VOID __declspec(noinline) void
    #else
    #define NOINLINE_VOID __attribute__((noinline, unused)) void
    #endif
    """
    # A return type that keeps the compiler from inlining a function. Use it
    # for functions with hot loops that are called from a large parallel
    # region: the compiler inlines any static function called only once, and
    # in a function that large, it can vectorize them poorly.
    ctypedef void noinline_void "NOINLINE_VOID"


cdef extern from "<thread>" nogil:
    void thread_yield "std::this_thread::yield" () noexcept


# Per-thread state stored in a vector (e.g. per-thread lists and counters) is
# spaced `THREAD_STRIDE` elements apart, so that different threads' state never
# shares a cache line
cdef enum:
    THREAD_STRIDE = 8


cdef class SigintChecker:
    cdef bint active
    cdef bint interrupted(self) noexcept nogil


cdef inline double* align(double* pointer) noexcept nogil:
    # Round `pointer` up to a multiple of 64 bytes; the buffer it points to
    # must have 8 extra elements
    return <double*> ((<unsigned long long> pointer + 63) / 64 * 64)


cdef inline void barrier(vector[unsigned_long_long_]& flags,
                         const unsigned num_threads,
                         const unsigned thread_index,
                         unsigned long long& epoch) noexcept nogil:
    # Wait until all `num_threads` threads have called `barrier()` as many
    # times as this one; `epoch` counts each thread's calls. In round `r`, each
    # thread sets its flag for the thread `2^r` after it and waits for its own
    # flag to be set. Each flag has one writer and its own cache line, which
    # makes this much faster than OpenMP's barrier with hundreds of threads.
    cdef unsigned round_offset = 0, distance = 1, spins = 0
    cdef unsigned long long flag = 0
    epoch += 1
    while distance < num_threads:
        MEMORY_FENCE()
        atomic_write(flags[(round_offset + (thread_index + distance) %
                            num_threads) * THREAD_STRIDE], epoch)
        # Spin, but yield occasionally in case there are more threads than
        # cores
        while True:
            atomic_read(flag, flags[(round_offset + thread_index) *
                                    THREAD_STRIDE])
            if flag >= epoch:
                break
            CPU_PAUSE()
            spins += 1
            if spins % 1024 == 0:
                thread_yield()
        MEMORY_FENCE()
        round_offset += num_threads
        distance <<= 1


cdef inline double betacf(const double a,
                          const double b,
                          const double x) noexcept nogil:
    # Modified Lentz's method for the continued fraction of the regularized
    # incomplete beta function I_x(a, b) (DLMF 8.17.22). Caller guarantees
    # 0 < x < 1 and x < (a + 1) / (a + b + 2).
    cdef double h, aa, delta, m2, qab = a + b, qap = a + 1, qam = a - 1, \
        c = 1, d = 1 - qab * x / qap
    cdef int m

    if abs(d) < 1e-30:
        d = 1e-30
    d = 1 / d
    h = d
    for m in range(1, 100_000):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return h


cdef extern from * nogil:
    """
    #if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    #include <intrin.h>
    #endif

    static inline unsigned count_trailing_zeros(
            unsigned long long x) noexcept {
    #if defined(__GNUC__) || defined(__clang__)
        return static_cast<unsigned>(__builtin_ctzll(x));
    #elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
        unsigned long index;
        _BitScanForward64(&index, x);
        return static_cast<unsigned>(index);
    #else
        unsigned count = 0;
        while ((x & 1ULL) == 0) {
            x >>= 1;
            count += 1;
        }
        return count;
    #endif
    }
    """
    # Return the number of trailing zero bits in a nonzero 64-bit integer
    unsigned count_trailing_zeros(unsigned long long x) noexcept


cdef void copy_cast_to(char* dest,
                       const char dest_kind,
                       const unsigned dest_size,
                       const char* src,
                       const char src_kind,
                       const unsigned src_size,
                       const unsigned long long n,
                       const long long offset) noexcept nogil


cdef void dgemm(const char transa,
                const char transb,
                const int m,
                const int n,
                const int k,
                const double alpha,
                const double* a,
                const int lda,
                const double* b,
                const int ldb,
                const double beta,
                double* c,
                const int ldc) noexcept nogil


cdef int dsyevd(const char jobz,
                const char uplo,
                const int n,
                double* a,
                const int lda,
                double* w,
                double* work,
                const int lwork,
                long long* iwork,
                const int liwork) noexcept nogil


cdef inline (unsigned long long, unsigned long long) get_thread_offset(
        const indptr_type[::1] indptr,
        const unsigned thread_index,
        const unsigned num_threads) noexcept nogil:
    # A helper function for load-balancing parallel iteration over sparse
    # arrays. Gets the start and end row (for CSR) or column (for CSC) index
    # that each thread will work on, to ensure each thread works on about the
    # same number of sparse matrix elements.
    #
    # Return 64-bit integers to work around a regression in MSVC build 37032:
    # when two 32-bit integers are returned packed into one register, it can
    # use the whole register as `start`, without masking out `end`. This should
    # have no performance cost on Linux and Mac, which return both 64-bit
    # integers in registers even when the call isn't inlined.

    cdef unsigned start, end, num_major = indptr.shape[0] - 1
    cdef unsigned long long base = indptr[0], \
        num_elements_per_thread = (indptr[num_major] - base) / num_threads, \
        num_elements_start = base + thread_index * num_elements_per_thread, \
        num_elements_end = base + (thread_index + 1) * num_elements_per_thread

    start = 0 if thread_index == 0 else min(
        <unsigned>(lower_bound(&indptr[0], &indptr[0] + indptr.shape[0],
                               num_elements_start) - &indptr[0]),
        num_major)
    end = num_major if thread_index == num_threads - 1 else min(
        <unsigned>(lower_bound(&indptr[0], &indptr[0] + indptr.shape[0],
                               num_elements_end) - &indptr[0]),
        num_major)
    return start, end


cdef inline (unsigned long long, unsigned long long) get_thread_offset_indptr(
        const int[::1] indptr32,
        const long long[::1] indptr64,
        const unsigned thread_index,
        const unsigned num_threads) noexcept nogil:
    # A variant of `get_thread_offset()` for kernels that take a sparse array's
    # `indptr` as either `indptr32` or `indptr64`, with the other being `None`,
    # instead of being compiled separately for each
    if indptr64 is None:
        return get_thread_offset(indptr32, thread_index, num_threads)
    return get_thread_offset(indptr64, thread_index, num_threads)


cdef inline void get_thread_offsets(const indptr_type[::1] indptr,
                                    unsigned* thread_offsets,
                                    const unsigned num_threads) noexcept nogil:
    # A variant of `get_thread_offset()` that gets the start and end row (for
    # CSR) or column (for CSC) index that each thread will work on, for all
    # threads simultaneously. For each thread, `thread_offsets[thread_index]`
    # will contain the start index, and `thread_offsets[thread_index + 1]` will
    # contain the end index.

    cdef unsigned thread_index, num_major = indptr.shape[0] - 1
    cdef unsigned long long num_elements_start, base = indptr[0], \
        num_elements_per_thread = (indptr[num_major] - base) / num_threads

    thread_offsets[0] = 0
    for thread_index in range(1, num_threads):
        num_elements_start = base + thread_index * num_elements_per_thread
        thread_offsets[thread_index] = min(
            <unsigned>(lower_bound(&indptr[0], &indptr[0] + indptr.shape[0],
                                   num_elements_start) - &indptr[0]),
            num_major)
    thread_offsets[num_threads] = num_major


cdef inline unsigned hypergeometric(const unsigned good,
                                    const unsigned bad,
                                    const unsigned sample,
                                    unsigned long long* state) noexcept nogil:
    # Exact mode-based hypergeometric inverse-CDF sampler
    cdef unsigned low, high, mode, up, down
    cdef unsigned long long total = <unsigned long long> good + bad
    cdef double p_mode, p_up, p_down, u

    if sample == 0 or good == 0:
        return 0
    if bad == 0:
        return sample
    if sample >= total:
        return good

    low = sample - bad if sample > bad else 0
    high = min(good, sample)
    mode = (<unsigned long long> good + 1) * \
        (<unsigned long long> sample + 1) / (total + 2)
    p_mode = exp(
        lgamma(<double> good + 1) + lgamma(<double> bad + 1) +
        lgamma(<double> sample + 1) + lgamma(<double> (total - sample) + 1) -
        lgamma(<double> total + 1) - lgamma(<double> mode + 1) -
        lgamma(<double> (good - mode) + 1) -
        lgamma(<double> (sample - mode) + 1) -
        lgamma(<double> bad + mode - sample + 1))

    # 53-bit uniform draw in [0, 1)
    u = rand(state)
    u = (u * 2097152 + (rand(state) >> 11)) / <double> (1ULL << 53)
    u -= p_mode
    if u <= 0:
        return mode

    up = down = mode
    p_up = p_down = p_mode
    while True:
        if up < high:
            p_up *= <double> (good - up) * (sample - up) / \
                (<double> (up + 1) * (<double> bad + up + 1 - sample))
            up += 1
            u -= p_up
            if u <= 0:
                return up
        if down > low:
            p_down *= <double> down * (<double> bad + down - sample) / \
                (<double> (good - down + 1) * (sample - down + 1))
            down -= 1
            u -= p_down
            if u <= 0:
                return down
        if (up >= high or p_up == 0) and (down <= low or p_down == 0):
            return up if p_up >= p_down else down


cdef inline void max_heap_pop(unsigned* labels_i,
                              float* distances_i,
                              const unsigned k) noexcept nogil:
    # Pops the top element from the max-heap defined by `distances_i[0..k-1]`
    # and `labels_i[0..k-1]`. On output the `k-1`th element is undefined.

    cdef unsigned label, j = 1, child
    cdef float distance
    distances_i -= 1  # use 1-based indexing for easier node->child translation
    labels_i -= 1
    distance = distances_i[k]
    label = labels_i[k]
    while True:
        child = j << 1
        if child > k:
            break
        child += child < k and distances_i[child] <= distances_i[child + 1]
        if distance > distances_i[child]:
            break
        distances_i[j] = distances_i[child]
        labels_i[j] = labels_i[child]
        j = child
    distances_i[j] = distance
    labels_i[j] = label


cdef inline void max_heap_replace_top(unsigned* labels_i,
                                      float* distances_i,
                                      const unsigned label,
                                      const float distance,
                                      const unsigned k) noexcept nogil:
    # Replaces the top element from the max-heap defined by
    # `distances_i[0..k-1]` and `labels_i[0..k-1]`. Equivalent to
    # `std::pop_heap` followed by `std::push_heap`, but done more efficiently
    # as a single operation.

    cdef unsigned j = 1, child
    distances_i -= 1  # use 1-based indexing for easier node->child translation
    labels_i -= 1
    while True:
        child = j << 1
        if child > k:
            break
        child += child < k and distances_i[child] <= distances_i[child + 1]
        if distance > distances_i[child]:
            break
        distances_i[j] = distances_i[child]
        labels_i[j] = labels_i[child]
        j = child
    distances_i[j] = distance
    labels_i[j] = label


cdef inline void max_heap_sort(unsigned* labels_i,
                               float* distances_i,
                               const unsigned k) noexcept nogil:
    cdef unsigned j, label
    cdef float distance
    for j in range(k):
        # Save the root (maximum element)
        distance = distances_i[0]
        label = labels_i[0]
        # Restore the heap property with reduced size `k - i`
        max_heap_pop(labels_i, distances_i, k - j)
        # Place the maximum element after the end of the heap
        distances_i[k - j - 1] = distance
        labels_i[k - j - 1] = label


cdef inline void min_heap_pop(unsigned* labels_i,
                              float* distances_i,
                              const unsigned k) noexcept nogil:
    # Pops the top element from the min-heap defined by `distances_i[0..k-1]`
    # and `labels_i[0..k-1]`. On output the `k-1`th element is undefined.

    cdef unsigned label, j = 1, child
    cdef float distance
    distances_i -= 1  # use 1-based indexing for easier node->child translation
    labels_i -= 1
    distance = distances_i[k]
    label = labels_i[k]
    while True:
        child = j << 1
        if child > k:
            break
        child += child < k and distances_i[child] >= distances_i[child + 1]
        if distance < distances_i[child]:
            break
        distances_i[j] = distances_i[child]
        labels_i[j] = labels_i[child]
        j = child
    distances_i[j] = distance
    labels_i[j] = label


cdef inline void min_heap_replace_top(unsigned* labels_i,
                                      float* distances_i,
                                      const unsigned label,
                                      const float distance,
                                      const unsigned k) noexcept nogil:
    # Replaces the top element from the min-heap defined by
    # `distances_i[0..k-1]` and `labels_i[0..k-1]`. Equivalent to
    # `std::pop_heap` followed by `std::push_heap`, but done more efficiently
    # as a single operation.

    cdef unsigned j = 1, child
    distances_i -= 1  # use 1-based indexing for easier node->child translation
    labels_i -= 1
    while True:
        child = j << 1
        if child > k:
            break
        child += child < k and distances_i[child] >= distances_i[child + 1]
        if distance < distances_i[child]:
            break
        distances_i[j] = distances_i[child]
        labels_i[j] = labels_i[child]
        j = child
    distances_i[j] = distance
    labels_i[j] = label


cdef inline void min_heap_sort(unsigned* labels_i,
                               float* distances_i,
                               const unsigned k) noexcept nogil:
    cdef unsigned j, label
    cdef float distance
    for j in range(k):
        # Save the root (minimum element)
        distance = distances_i[0]
        label = labels_i[0]
        # Restore the heap property with reduced size `k - i`
        min_heap_pop(labels_i, distances_i, k - j)
        # Place the minimum element after the end of the heap
        distances_i[k - j - 1] = distance
        labels_i[k - j - 1] = label


cdef inline unsigned long long mix(unsigned long long x) noexcept nogil:
    # The SplitMix64 finalizer: a bijection on 64-bit integers that scrambles
    # every input bit into every output bit
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL
    return x ^ (x >> 31)


cdef inline float norm(float[::1] array) noexcept nogil:
    cdef unsigned i
    cdef float norm = 0
    for i in range(array.shape[0]):
        norm += array[i] * array[i]
    return sqrt(norm)


cdef inline void partial_distances(const float* A,
                                   const float* B,
                                   const float* B_norms,
                                   float* distances,
                                   const unsigned num_A,
                                   const unsigned num_B,
                                   const unsigned ldc,
                                   const unsigned num_dimensions) \
        noexcept nogil:
    # Calculate the "partial" distance from each row of A (of shape
    # `num_A × num_dimensions`) to each row of B (of shape
    # `num_B × num_dimensions`). Use the identity:
    # ||A - B||² = ||A||² - 2 * A.dot(B.T) + ||B||²,
    # but skip calculating the ||A||² term since the closest row of `B` for a
    # given row of `A` does not depend on ||A||². This is why we call it a
    # "partial" distance. `ldc` is the row stride of `distances`; pass
    # `ldc == num_B` for the untiled case.

    cdef char transA = b'T', transB = b'N'
    cdef float alpha = -2, beta = 1
    cdef unsigned i, j

    for i in range(num_A):
        for j in range(num_B):
            # distances = ||B||²
            distances[i * ldc + j] = B_norms[j]

    # distances -= 2 * A.dot(B.T)
    sgemm(transA, transB, num_B, num_A, num_dimensions, alpha, B,
          num_dimensions, A, num_dimensions, beta, distances, ldc)


cdef inline unsigned rand(unsigned long long* state) noexcept nogil:
    cdef unsigned long long x = state[0]
    state[0] = x * 6364136223846793005ULL + 1442695040888963407ULL
    cdef unsigned s = (x ^ (x >> 18)) >> 27
    cdef unsigned rot = x >> 59
    return (s >> rot) | (s << ((-rot) & 31))


cdef inline unsigned randint(const unsigned bound, unsigned long long* state) \
        noexcept nogil:
    # Lemire's method
    cdef unsigned long long m = \
        <unsigned long long> rand(state) * <unsigned long long> bound
    cdef unsigned threshold, l = <unsigned> m
    if l < bound:
        threshold = -bound % bound
        while l < threshold:
            m = <unsigned long long> rand(state) * <unsigned long long> bound
            l = <unsigned> m
    return <unsigned>(m >> 32)


cdef inline float random_normal(unsigned long long* state) noexcept nogil:
    # Samples a random number from the standard normal distribution
    # using the Box-Muller transform
    cdef float u1, u2, r, theta
    while True:
        u1 = random_uniform(state)
        if u1:
            break
    u2 = random_uniform(state)
    r = sqrt(<float> -2 * log(u1))
    theta = <float> 2 * <float> M_PI * u2
    return r * cos(theta)


cdef inline float random_uniform(unsigned long long* state) noexcept nogil:
    # Returns a random number in U(0, 1)
    return <float> rand(state) / UINT_MAX


cdef void sgemm(const char transa,
                const char transb,
                const int m,
                const int n,
                const int k,
                const float alpha,
                const float* a,
                const int lda,
                const float* b,
                const int ldb,
                const float beta,
                float* c,
                const int ldc) noexcept nogil


cdef inline unsigned long long srand(const unsigned long long seed) \
        noexcept nogil:
    cdef unsigned long long state = seed + 1442695040888963407ULL
    rand(&state)
    return state


cdef inline void update_cell_embedding_adam(
        float& embedding,
        const float gradient,
        float& momentum,
        float& velocity,
        const float beta1,
        const float beta2,
        const float learning_rate,
        const float epsilon) noexcept nogil:
    momentum += (<float> 1 - beta1) * (gradient - momentum)
    velocity += (<float> 1 - beta2) * (gradient * gradient - velocity)
    embedding -= learning_rate * momentum / (sqrt(velocity) + epsilon)
