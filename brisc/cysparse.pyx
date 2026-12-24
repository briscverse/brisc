# Cython code underlying sparse.py

cimport numpy as np
from cpython.exc cimport PyErr_CheckSignals
from cython.parallel cimport parallel, prange, threadid
from libc.string cimport memcpy
from .cyutils cimport PREFETCH, SigintChecker, atomic_add, atomic_and, \
    get_thread_offset, lower_bound
from .numa cimport numa_vector, uninitialized_vector
from .types cimport bit_width, indices_type, indices_type2, indptr_type, \
    indptr_type2, unsigned_, unsigned_index, unsigned_index2, \
    unsigned_long_long_, unsigned_numeric
np.import_array()


# Code to sort two arrays, one with indices and one with corresponding data, by
# index

cdef extern from * nogil:
    """
    #include <algorithm>
    #include <iterator>

    template<typename I, typename T>
    struct RefTuple;

    template<typename I, typename T>
    struct Tuple {
        I i;
        T x;
        Tuple(const RefTuple<I, T>& t) noexcept : i(t.i), x(t.x) {}
        bool operator<(const Tuple<I, T>& t) const noexcept {
            return i < t.i; };
        bool operator<(const RefTuple<I, T>& t) const noexcept {
            return i < t.i; };
    };

    template<typename I, typename T>
    struct RefTuple {
        I& i;
        T& x;
        RefTuple(I& i, T& x) noexcept : i(i), x(x) {}
        void operator=(const Tuple<I, T>& t) noexcept { i = t.i; x = t.x; };
        void operator=(const RefTuple<I, T>& t) noexcept { i = t.i; x = t.x; };
        bool operator<(const Tuple<I, T>& t) const noexcept {
            return i < t.i; };
    };

    template<typename I, typename T>
    inline void swap(RefTuple<I, T>&& t1, RefTuple<I, T>&& t2) noexcept {
        std::swap(t1.i, t2.i);
        std::swap(t1.x, t2.x);
    }

    template<typename I, typename T>
    class IterTuple {
        I* i;
        T* x;
    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = Tuple<I, T>;
        using difference_type = std::ptrdiff_t;
        using pointer = Tuple<I, T>*;
        using reference = RefTuple<I, T>;
        IterTuple(I* i, T* t) noexcept : i(i), x(t) {}
        IterTuple(const IterTuple&) noexcept = default;
        IterTuple& operator=(const IterTuple&) noexcept = default;
        RefTuple<I, T> operator*() const noexcept {
            return RefTuple<I, T>(*i, *x); }
        RefTuple<I, T> operator[](difference_type n) const noexcept {
            return RefTuple<I, T>(i[n], x[n]); }
        IterTuple& operator++() noexcept { i++; x++; return *this; }
        IterTuple& operator--() noexcept { i--; x--; return *this; }
        IterTuple operator++(int) noexcept {
            IterTuple tmp(*this); i++; x++; return tmp; }
        IterTuple operator--(int) noexcept {
            IterTuple tmp(*this); i--; x--; return tmp; }
        difference_type operator-(const IterTuple& rhs) const noexcept {
            return i - rhs.i; }
        IterTuple operator+(difference_type n) const noexcept {
            IterTuple tmp(*this); tmp.i += n; tmp.x += n; return tmp; }
        IterTuple operator-(difference_type n) const noexcept {
            IterTuple tmp(*this); tmp.i -= n; tmp.x -= n; return tmp; }
        IterTuple& operator+=(difference_type n) noexcept {
            i += n; x += n; return *this; }
        IterTuple& operator-=(difference_type n) noexcept {
            i -= n; x -= n; return *this; }
        bool operator==(const IterTuple& rhs) const noexcept {
            return i == rhs.i; }
        bool operator!=(const IterTuple& rhs) const noexcept {
            return i != rhs.i; }
        bool operator<(const IterTuple& rhs) const noexcept { return i < rhs.i; }
        bool operator>=(const IterTuple& rhs) const noexcept { return i >= rhs.i; }
    };

    template<typename I, typename T>
    void sort_both_by_indices(I* Aj_start, I* Aj_end,
                              T* Ax_start, T* Ax_end) noexcept {
        IterTuple<I, T> begin(Aj_start, Ax_start);
        IterTuple<I, T> end(Aj_end, Ax_end);
        std::sort(begin, end);
    }
    """
    cdef void sort_both_by_indices[I, T](I* Aj_start, I* Aj_end,
                                         T* Ax_start, T* Ax_end) noexcept


def check_indices(const unsigned_index[::1] x,
                  const unsigned_index length,
                  unsigned_index[::1] wrapped,
                  unsigned num_threads):
    # Return whether any index in `x` is out of bounds. Signed indices must be
    # passed in as unsigned, so that negative indices look like huge ones. If
    # `wrapped` is not None, first wrap negative indices around by adding
    # `length` (which overflows back to the correct index), and store the
    # result in `wrapped`.
    cdef unsigned i, array_length = x.shape[0]
    cdef unsigned_index index
    cdef bint out_of_bounds = False

    num_threads = min(num_threads, array_length)
    if wrapped is None:
        for i in prange(array_length, nogil=True, num_threads=num_threads):
            out_of_bounds |= x[i] >= length
    else:
        for i in prange(array_length, nogil=True, num_threads=num_threads):
            index = x[i]
            if index >= length:
                index = index + length
            wrapped[i] = index
            out_of_bounds |= index >= length
    return out_of_bounds


cdef bint _csr_has_canonical_format(const unsigned n_row,
                                    const indptr_type[::1] Ap,
                                    const indices_type[::1] Aj,
                                    unsigned num_threads) noexcept:
    cdef unsigned i
    cdef indptr_type jj
    cdef bint has_canonical_format = True

    num_threads = min(num_threads, n_row)
    if num_threads <= 1:
        for i in range(n_row):
            if Ap[i] > Ap[i + 1]:
                return False
            for jj in range(Ap[i] + 1, Ap[i + 1]):
                if not Aj[jj - 1] < Aj[jj]:
                    return False
    else:
        for i in prange(n_row, nogil=True, num_threads=num_threads):
            if Ap[i] > Ap[i + 1]:
                atomic_and(has_canonical_format, False)
                break
            for jj in range(Ap[i] + 1, Ap[i + 1]):
                if not Aj[jj - 1] < Aj[jj]:
                    atomic_and(has_canonical_format, False)
                    break
            # Stop all threads early once any row is non-canonical
            if not has_canonical_format:
                break
    return has_canonical_format


def csr_has_canonical_format(const unsigned n_row,
                             const indices_type[::1] Aj,
                             unsigned num_threads,
                             const int[::1] Ap32,
                             const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        return _csr_has_canonical_format(n_row, Ap64, Aj, num_threads)
    else:
        return _csr_has_canonical_format(n_row, Ap32, Aj, num_threads)


cdef bint _csr_has_sorted_indices(const unsigned n_row,
                                  const indptr_type[::1] Ap,
                                  const indices_type[::1] Aj,
                                  unsigned num_threads) noexcept:
    cdef unsigned i
    cdef indptr_type jj
    cdef bint has_sorted_indices = True

    num_threads = min(num_threads, n_row)
    if num_threads <= 1:
        for i in range(n_row):
            for jj in range(Ap[i], Ap[i + 1] - 1):
                if Aj[jj] > Aj[jj + 1]:
                    return False
    else:
        for i in prange(n_row, nogil=True, num_threads=num_threads):
            for jj in range(Ap[i], Ap[i + 1] - 1):
                if Aj[jj] > Aj[jj + 1]:
                    atomic_and(has_sorted_indices, False)
                    break
            # Stop all threads early once any row is unsorted
            if not has_sorted_indices:
                break

    return has_sorted_indices


def csr_has_sorted_indices(const unsigned n_row,
                           const indices_type[::1] Aj,
                           unsigned num_threads,
                           const int[::1] Ap32,
                           const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        return _csr_has_sorted_indices(n_row, Ap64, Aj, num_threads)
    else:
        return _csr_has_sorted_indices(n_row, Ap32, Aj, num_threads)


cdef void _csr_sort_indices(const unsigned n_row,
                            const indptr_type[::1] Ap,
                            indices_type[::1] Aj,
                            bit_width[::1] Ax,
                            unsigned num_threads) noexcept:
    cdef unsigned i, thread_index
    cdef indptr_type row_start, row_end
    cdef unsigned start_row, end_row

    num_threads = min(num_threads, n_row)
    if num_threads <= 1:
        for i in range(n_row):
            row_start = Ap[i]
            row_end = Ap[i + 1]
            sort_both_by_indices(&Aj[0] + row_start, &Aj[0] + row_end,
                                 &Ax[0] + row_start, &Ax[0] + row_end)
    else:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(Ap, thread_index, num_threads)
            for i in range(start_row, end_row):
                row_start = Ap[i]
                row_end = Ap[i + 1]
                sort_both_by_indices(&Aj[0] + row_start, &Aj[0] + row_end,
                                     &Ax[0] + row_start, &Ax[0] + row_end)


def csr_sort_indices(const unsigned n_row,
                     indices_type[::1] Aj,
                     bit_width[::1] Ax,
                     unsigned num_threads,
                     const int[::1] Ap32,
                     const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_sort_indices(n_row, Ap64, Aj, Ax, num_threads)
    else:
        _csr_sort_indices(n_row, Ap32, Aj, Ax, num_threads)


def dense_to_csr1(const bit_width[:, ::1] dense,
                  const bint is_float,
                  int[::1] indptr,
                  unsigned num_threads):
    # Pass 1 of converting a bit-viewed dense matrix to CSR: write the number
    # of non-zero elements in each row to `indptr[1:]` and return their total.
    # `indptr` is always int32 here, since no row has over 2^31 - 1 elements;
    # `_finalize_indptr()` makes it int64 if the cumulative sum needs it. For
    # floats, ignore the sign bit, so that -0.0 counts as zero.
    cdef unsigned i, j, row_nnz, num_rows = dense.shape[0], \
        num_cols = dense.shape[1]
    cdef unsigned long long nnz = 0
    cdef bit_width mask = <bit_width>(~(<bit_width> 0)) >> is_float

    for i in prange(num_rows, nogil=True,
                    num_threads=min(num_threads, num_rows)):
        row_nnz = 0
        for j in range(num_cols):
            row_nnz = row_nnz + ((dense[i, j] & mask) != 0)
        indptr[i + 1] = row_nnz
        nnz += row_nnz
    return nnz


def dense_to_csr2(const bit_width[:, ::1] dense,
                  const bint is_float,
                  const indptr_type[::1] indptr,
                  indices_type[::1] indices,
                  bit_width[::1] data,
                  unsigned num_threads):
    # Pass 2 of converting a bit-viewed dense matrix to CSR: populate `indices`
    # and `data`
    cdef unsigned i, j, num_rows = dense.shape[0]
    cdef indptr_type dest, row_end
    cdef bit_width x, mask = <bit_width>(~(<bit_width> 0)) >> is_float

    for i in prange(num_rows, nogil=True,
                    num_threads=min(num_threads, num_rows)):
        dest = indptr[i]
        row_end = indptr[i + 1]
        j = 0
        # Whether an element is zero is unpredictable, so avoid branching on
        # it: always write it, then overwrite it if it was zero
        while dest < row_end:
            x = dense[i, j]
            indices[dest] = j
            data[dest] = x
            dest = dest + ((x & mask) != 0)
            j = j + 1


cdef long long _get_csr_submatrix1(const indptr_type[::1] Ap,
                                   const indices_type[::1] Aj,
                                   const unsigned ir0,
                                   const unsigned ir1,
                                   const int ic0,
                                   const int ic1,
                                   int[::1] Bp,
                                   unsigned num_threads) except *:
    cdef SigintChecker checker
    cdef unsigned i, thread_index, start_row, end_row, new_n_row = ir1 - ir0
    cdef indptr_type jj, row_start, row_end
    cdef int new_nnz
    cdef long long thread_sum, total_nnz = 0
    cdef const indptr_type[::1] Ap_subset = Ap[ir0:ir1 + 1]

    Bp[0] = 0
    num_threads = min(num_threads, new_n_row)
    if num_threads <= 1:
        for i in range(new_n_row):
            new_nnz = 0
            row_start = Ap[ir0 + i]
            row_end = Ap[ir0 + i + 1]
            for jj in range(row_start, row_end):
                if Aj[jj] >= ic0 and Aj[jj] < ic1:
                    new_nnz += 1
            Bp[i + 1] = new_nnz
            total_nnz += new_nnz

            # Check for KeyboardInterrupts
            if i % 8192 == 8191:
                PyErr_CheckSignals()
    else:
        with SigintChecker() as checker, nogil, \
                parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(Ap_subset, thread_index, num_threads)
            thread_sum = 0
            for i in range(start_row, end_row):
                new_nnz = 0
                row_start = Ap[ir0 + i]
                row_end = Ap[ir0 + i + 1]
                for jj in range(row_start, row_end):
                    if Aj[jj] >= ic0 and Aj[jj] < ic1:
                        new_nnz = new_nnz + 1
                Bp[i + 1] = new_nnz
                thread_sum = thread_sum + new_nnz

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break
            atomic_add(total_nnz, thread_sum)
    return total_nnz


def get_csr_submatrix1(const indices_type[::1] Aj,
                       const unsigned ir0,
                       const unsigned ir1,
                       const int ic0,
                       const int ic1,
                       int[::1] Bp,
                       unsigned num_threads,
                       const int[::1] Ap32,
                       const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        return _get_csr_submatrix1(Ap64, Aj, ir0, ir1, ic0, ic1, Bp,
                                   num_threads)
    else:
        return _get_csr_submatrix1(Ap32, Aj, ir0, ir1, ic0, ic1, Bp,
                                   num_threads)


cdef (long long, bint, bint) _get_csr_submatrix1_check(
        const indptr_type[::1] Ap,
        const indices_type[::1] Aj,
        const unsigned ir0,
        const unsigned ir1,
        const int ic0,
        const int ic1,
        int[::1] Bp,
        unsigned num_threads) except *:
    cdef SigintChecker checker
    cdef unsigned i, thread_index, start_row, end_row, new_n_row = ir1 - ir0
    cdef indptr_type jj, row_start, row_end
    cdef int new_nnz
    cdef long long thread_sum, total_nnz = 0
    cdef const indptr_type[::1] Ap_subset = Ap[ir0:ir1 + 1]
    cdef bint local_canonical, local_sorted, has_canonical_format = True, \
        has_sorted_indices = True

    Bp[0] = 0
    if new_n_row == 0:
        return 0, True, True

    num_threads = min(num_threads, new_n_row)
    with SigintChecker() as checker, nogil, \
            parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = \
            get_thread_offset(Ap_subset, thread_index, num_threads)
        thread_sum = 0
        local_canonical = True
        local_sorted = True
        for i in range(start_row, end_row):
            new_nnz = 0
            row_start = Ap[ir0 + i]
            row_end = Ap[ir0 + i + 1]
            if row_start < row_end:
                if Aj[row_start] >= ic0 and Aj[row_start] < ic1:
                    new_nnz = new_nnz + 1
                if local_canonical or local_sorted:
                    for jj in range(row_start + 1, row_end):
                        if Aj[jj - 1] >= Aj[jj]:
                            local_canonical = False
                            if Aj[jj - 1] > Aj[jj]:
                                local_sorted = False
                        if Aj[jj] >= ic0 and Aj[jj] < ic1:
                            new_nnz = new_nnz + 1
                else:
                    for jj in range(row_start + 1, row_end):
                        if Aj[jj] >= ic0 and Aj[jj] < ic1:
                            new_nnz = new_nnz + 1
            Bp[i + 1] = new_nnz
            thread_sum = thread_sum + new_nnz

            if i % 8192 == 8191 and checker.interrupted():
                break
        atomic_add(total_nnz, thread_sum)
        if not local_canonical:
            atomic_and(has_canonical_format, False)
        if not local_sorted:
            atomic_and(has_sorted_indices, False)
    return total_nnz, has_canonical_format, has_sorted_indices


def get_csr_submatrix1_check(const indices_type[::1] Aj,
                             const unsigned ir0,
                             const unsigned ir1,
                             const int ic0,
                             const int ic1,
                             int[::1] Bp,
                             unsigned num_threads,
                             const int[::1] Ap32,
                             const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        return _get_csr_submatrix1_check(Ap64, Aj, ir0, ir1, ic0, ic1, Bp,
                                         num_threads)
    else:
        return _get_csr_submatrix1_check(Ap32, Aj, ir0, ir1, ic0, ic1, Bp,
                                         num_threads)


cdef long long _get_csr_submatrix1_sorted(const indptr_type[::1] Ap,
                                          const indices_type[::1] Aj,
                                          const unsigned ir0,
                                          const unsigned ir1,
                                          const int ic0,
                                          const int ic1,
                                          int[::1] Bp,
                                          unsigned num_threads) noexcept:
    cdef unsigned i, thread_index, start_row, end_row, new_n_row = ir1 - ir0
    cdef indptr_type row_start, row_end, start_idx, end_idx
    cdef long long thread_sum, total_nnz = 0
    cdef const indptr_type[::1] Ap_subset = Ap[ir0:ir1 + 1]

    Bp[0] = 0
    num_threads = min(num_threads, new_n_row)
    if num_threads <= 1:
        for i in range(new_n_row):
            row_start = Ap[ir0 + i]
            row_end = Ap[ir0 + i + 1]
            if row_start < row_end:
                start_idx = lower_bound(
                    &Aj[0] + row_start, &Aj[0] + row_end, ic0) - &Aj[0]
                end_idx = lower_bound(
                    &Aj[0] + start_idx, &Aj[0] + row_end, ic1) - &Aj[0]
                Bp[i + 1] = end_idx - start_idx
                total_nnz += end_idx - start_idx
            else:
                Bp[i + 1] = 0
    else:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(Ap_subset, thread_index, num_threads)
            thread_sum = 0
            for i in range(start_row, end_row):
                row_start = Ap[ir0 + i]
                row_end = Ap[ir0 + i + 1]
                if row_start < row_end:
                    start_idx = lower_bound(
                        &Aj[0] + row_start, &Aj[0] + row_end, ic0) - &Aj[0]
                    end_idx = lower_bound(
                        &Aj[0] + start_idx, &Aj[0] + row_end, ic1) - &Aj[0]
                    Bp[i + 1] = end_idx - start_idx
                    thread_sum = thread_sum + end_idx - start_idx
                else:
                    Bp[i + 1] = 0
            atomic_add(total_nnz, thread_sum)
    return total_nnz


def get_csr_submatrix1_sorted(const indices_type[::1] Aj,
                              const unsigned ir0,
                              const unsigned ir1,
                              const int ic0,
                              const int ic1,
                              int[::1] Bp,
                              unsigned num_threads,
                              const int[::1] Ap32,
                              const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        return _get_csr_submatrix1_sorted(Ap64, Aj, ir0, ir1, ic0, ic1, Bp,
                                          num_threads)
    else:
        return _get_csr_submatrix1_sorted(Ap32, Aj, ir0, ir1, ic0, ic1, Bp,
                                          num_threads)


cdef void _get_csr_submatrix2(const indptr_type[::1] Ap,
                              const indices_type[::1] Aj,
                              const bit_width[::1] Ax,
                              const unsigned ir0,
                              const unsigned ir1,
                              const int ic0,
                              const int ic1,
                              indptr_type2[::1] Bp,
                              indices_type2[::1] Bj,
                              bit_width[::1] Bx,
                              unsigned num_threads) except *:
    cdef SigintChecker checker
    cdef unsigned i, thread_index, start_row, end_row, new_n_row = ir1 - ir0
    cdef indptr_type jj
    cdef indptr_type2 kk
    cdef const indptr_type[::1] Ap_subset = Ap[ir0:ir1 + 1]

    num_threads = min(num_threads, new_n_row)
    if num_threads <= 1:
        kk = 0
        for i in range(new_n_row):
            for jj in range(Ap[ir0 + i], Ap[ir0 + i + 1]):
                if Aj[jj] >= ic0 and Aj[jj] < ic1:
                    Bj[kk] = Aj[jj] - ic0
                    Bx[kk] = Ax[jj]
                    kk = kk + 1

            # Check for KeyboardInterrupts
            if i % 8192 == 8191:
                PyErr_CheckSignals()
    else:
        with SigintChecker() as checker, nogil, \
                parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(Ap_subset, thread_index, num_threads)
            for i in range(start_row, end_row):
                kk = Bp[i]
                for jj in range(Ap[ir0 + i], Ap[ir0 + i + 1]):
                    if Aj[jj] >= ic0 and Aj[jj] < ic1:
                        Bj[kk] = Aj[jj] - ic0
                        Bx[kk] = Ax[jj]
                        kk = kk + 1

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break


def get_csr_submatrix2(const indices_type[::1] Aj,
                       const bit_width[::1] Ax,
                       const unsigned ir0,
                       const unsigned ir1,
                       const int ic0,
                       const int ic1,
                       indices_type[::1] Bj,
                       int[::1] Bj32,
                       bit_width[::1] Bx,
                       unsigned num_threads,
                       const int[::1] Ap32,
                       const long long[::1] Ap64,
                       int[::1] Bp32,
                       long long[::1] Bp64):
    if sizeof(indices_type) == 8 and Bj32 is not None:
        _get_csr_submatrix2(Ap64, Aj, Ax, ir0, ir1, ic0, ic1, Bp32, Bj32, Bx,
                            num_threads)
    elif sizeof(indices_type) == 8 or Bp32 is None:
        _get_csr_submatrix2(Ap64, Aj, Ax, ir0, ir1, ic0, ic1, Bp64, Bj, Bx,
                            num_threads)
    elif Ap64 is not None:
        _get_csr_submatrix2(Ap64, Aj, Ax, ir0, ir1, ic0, ic1, Bp32, Bj, Bx,
                            num_threads)
    else:
        _get_csr_submatrix2(Ap32, Aj, Ax, ir0, ir1, ic0, ic1, Bp32, Bj, Bx,
                            num_threads)


cdef void _get_csr_submatrix2_sorted(const indptr_type[::1] Ap,
                                     const indices_type[::1] Aj,
                                     const bit_width[::1] Ax,
                                     const unsigned ir0,
                                     const unsigned ir1,
                                     const int ic0,
                                     const int ic1,
                                     indptr_type2[::1] Bp,
                                     indices_type2[::1] Bj,
                                     bit_width[::1] Bx,
                                     unsigned num_threads) noexcept:
    cdef unsigned i, thread_index, start_row, end_row, new_n_row = ir1 - ir0
    cdef indptr_type jj, start_idx, end_idx, row_start, row_end
    cdef indptr_type2 kk
    cdef const indptr_type[::1] Ap_subset = Ap[ir0:ir1 + 1]

    num_threads = min(num_threads, new_n_row)
    if num_threads <= 1:
        kk = 0
        for i in range(new_n_row):
            row_start = Ap[ir0 + i]
            row_end = Ap[ir0 + i + 1]
            if row_start < row_end:
                start_idx = lower_bound(
                    &Aj[0] + row_start, &Aj[0] + row_end, ic0) - &Aj[0]
                end_idx = lower_bound(
                    &Aj[0] + start_idx, &Aj[0] + row_end, ic1) - &Aj[0]
                for jj in range(start_idx, end_idx):
                    Bj[kk] = Aj[jj] - ic0
                    Bx[kk] = Ax[jj]
                    kk += 1
    else:
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            start_row, end_row = \
                get_thread_offset(Ap_subset, thread_index, num_threads)
            for i in range(start_row, end_row):
                kk = Bp[i]
                row_start = Ap[ir0 + i]
                row_end = Ap[ir0 + i + 1]
                if row_start < row_end:
                    start_idx = lower_bound(
                        &Aj[0] + row_start, &Aj[0] + row_end, ic0) - &Aj[0]
                    end_idx = lower_bound(
                        &Aj[0] + start_idx, &Aj[0] + row_end, ic1) - &Aj[0]
                    for jj in range(start_idx, end_idx):
                        Bj[kk] = Aj[jj] - ic0
                        Bx[kk] = Ax[jj]
                        kk = kk + 1


def get_csr_submatrix2_sorted(const indices_type[::1] Aj,
                              const bit_width[::1] Ax,
                              const unsigned ir0,
                              const unsigned ir1,
                              const int ic0,
                              const int ic1,
                              indices_type[::1] Bj,
                              int[::1] Bj32,
                              bit_width[::1] Bx,
                              unsigned num_threads,
                              const int[::1] Ap32,
                              const long long[::1] Ap64,
                              int[::1] Bp32,
                              long long[::1] Bp64):
    if sizeof(indices_type) == 8 and Bj32 is not None:
        _get_csr_submatrix2_sorted(Ap64, Aj, Ax, ir0, ir1, ic0, ic1, Bp32,
                                   Bj32, Bx, num_threads)
    elif sizeof(indices_type) == 8 or Bp32 is None:
        _get_csr_submatrix2_sorted(Ap64, Aj, Ax, ir0, ir1, ic0, ic1, Bp64, Bj,
                                   Bx, num_threads)
    elif Ap64 is not None:
        _get_csr_submatrix2_sorted(Ap64, Aj, Ax, ir0, ir1, ic0, ic1, Bp32, Bj,
                                   Bx, num_threads)
    else:
        _get_csr_submatrix2_sorted(Ap32, Aj, Ax, ir0, ir1, ic0, ic1, Bp32, Bj,
                                   Bx, num_threads)


cdef inline void copy_indices(const indices_type[::1] Aj,
                              const unsigned long long row_start,
                              const unsigned long long row_len,
                              indices_type2[::1] Bj,
                              const unsigned long long dest_row_start) \
        noexcept nogil:
    cdef unsigned long long jj
    if indices_type is indices_type2:
        memcpy(&Bj[dest_row_start], &Aj[row_start],
               row_len * sizeof(indices_type))
    else:
        for jj in range(row_len):
            Bj[dest_row_start + jj] = Aj[row_start + jj]


def csr_row_index_lengths(const unsigned_index[::1] rows,
                          const indptr_type[::1] Ap,
                          int[::1] Bp,
                          unsigned num_threads):
    # Write per-row nnz for major-axis fancy indexing into `Bp[1:]` and return
    # `total_nnz`
    cdef unsigned i, row, num_row_indices = rows.shape[0]
    cdef int row_len
    cdef long long total_nnz = 0

    Bp[0] = 0
    num_threads = min(num_threads, num_row_indices)
    for i in prange(num_row_indices, nogil=True, num_threads=num_threads):
        row = rows[i]
        row_len = Ap[row + 1] - Ap[row]
        Bp[i + 1] = row_len
        total_nnz += row_len
    return total_nnz


def csr_row_slice_lengths(const long long start_index,
                          const long long step,
                          const unsigned num_iterations,
                          const indptr_type[::1] Ap,
                          int[::1] Bp,
                          unsigned num_threads):
    # Write per-row nnz for major-axis strided slicing into `Bp[1:]` and
    # return `total_nnz`
    cdef unsigned i
    cdef long long row, total_nnz = 0
    cdef int row_len

    Bp[0] = 0
    num_threads = min(num_threads, num_iterations)
    for i in prange(num_iterations, nogil=True, num_threads=num_threads):
        row = start_index + i * step
        row_len = Ap[row + 1] - Ap[row]
        Bp[i + 1] = row_len
        total_nnz += row_len
    return total_nnz


cdef (bint, bint) _csr_row_index(const unsigned_index[::1] rows,
                                 const indptr_type[::1] Ap,
                                 const indices_type[::1] Aj,
                                 const unsigned char[::1] Ax,
                                 const indptr_type2[::1] Bp,
                                 indices_type2[::1] Bj,
                                 unsigned char[::1] Bx,
                                 const unsigned long long itemsize,
                                 unsigned num_threads,
                                 const bint check_canonical) except *:
    cdef SigintChecker checker
    cdef unsigned thread_index, start_row, end_row, i, row, \
        num_row_indices = rows.shape[0]
    cdef indptr_type row_start, row_end, row_len, jj
    cdef indptr_type2 dest_row_start
    cdef bint local_canonical, local_sorted, has_canonical_format = True, \
        has_sorted_indices = True

    if Bp[num_row_indices] == 0:
        return True, True

    num_threads = min(num_threads, num_row_indices)
    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = get_thread_offset(Bp, thread_index, num_threads)
        if check_canonical:
            local_canonical = True
            local_sorted = True
            for i in range(start_row, end_row):
                row = rows[i]
                row_start = Ap[row]
                row_end = Ap[row + 1]
                row_len = row_end - row_start
                if row_len > 0:
                    if local_canonical or local_sorted:
                        for jj in range(row_start + 1, row_end):
                            if Aj[jj - 1] >= Aj[jj]:
                                local_canonical = False
                                if Aj[jj - 1] > Aj[jj]:
                                    local_sorted = False
                    dest_row_start = Bp[i]
                    copy_indices(Aj, row_start, row_len, Bj, dest_row_start)
                    memcpy(&Bx[dest_row_start * itemsize],
                           &Ax[row_start * itemsize], row_len * itemsize)

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break
            if not local_canonical:
                atomic_and(has_canonical_format, False)
            if not local_sorted:
                atomic_and(has_sorted_indices, False)
        else:
            for i in range(start_row, end_row):
                row = rows[i]
                row_start = Ap[row]
                row_end = Ap[row + 1]
                row_len = row_end - row_start
                if row_len > 0:
                    dest_row_start = Bp[i]
                    copy_indices(Aj, row_start, row_len, Bj, dest_row_start)
                    memcpy(&Bx[dest_row_start * itemsize],
                           &Ax[row_start * itemsize], row_len * itemsize)

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break

    return has_canonical_format, has_sorted_indices


def csr_row_index(const unsigned_index[::1] rows,
                  const indices_type[::1] Aj,
                  const unsigned char[::1] Ax,
                  const indptr_type[::1] Bp,
                  indices_type[::1] Bj,
                  int[::1] Bj32,
                  unsigned char[::1] Bx,
                  const unsigned long long itemsize,
                  unsigned num_threads,
                  const bint check_canonical,
                  const int[::1] Ap32,
                  const long long[::1] Ap64):
    if sizeof(indices_type) == 8 and sizeof(indptr_type) == 4:
        return _csr_row_index(rows, Ap64, Aj, Ax, Bp, Bj32, Bx, itemsize,
                              num_threads, check_canonical)
    elif sizeof(indices_type) == 8 or Ap32 is None:
        return _csr_row_index(rows, Ap64, Aj, Ax, Bp, Bj, Bx, itemsize,
                              num_threads, check_canonical)
    else:
        return _csr_row_index(rows, Ap32, Aj, Ax, Bp, Bj, Bx, itemsize,
                              num_threads, check_canonical)


cdef (bint, bint) _csr_row_slice(const long long start,
                                 const long long step,
                                 const unsigned num_iterations,
                                 const indptr_type[::1] Ap,
                                 const indices_type[::1] Aj,
                                 const unsigned char[::1] Ax,
                                 const indptr_type2[::1] Bp,
                                 indices_type2[::1] Bj,
                                 unsigned char[::1] Bx,
                                 const unsigned long long itemsize,
                                 unsigned num_threads,
                                 const bint check_canonical) except *:
    cdef SigintChecker checker
    cdef unsigned thread_index, start_row, end_row, i, row
    cdef indptr_type row_start, row_end, row_len, jj
    cdef indptr_type2 dest_row_start
    cdef bint local_canonical, local_sorted, has_canonical_format = True, \
        has_sorted_indices = True

    if Bp[num_iterations] == 0:
        return True, True

    num_threads = min(num_threads, num_iterations)
    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = get_thread_offset(Bp, thread_index, num_threads)
        if check_canonical:
            local_canonical = True
            local_sorted = True
            for i in range(start_row, end_row):
                row = start + i * step
                row_start = Ap[row]
                row_end = Ap[row + 1]
                row_len = row_end - row_start
                if row_len > 0:
                    if local_canonical or local_sorted:
                        for jj in range(row_start + 1, row_end):
                            if Aj[jj - 1] >= Aj[jj]:
                                local_canonical = False
                                if Aj[jj - 1] > Aj[jj]:
                                    local_sorted = False
                    dest_row_start = Bp[i]
                    copy_indices(Aj, row_start, row_len, Bj, dest_row_start)
                    memcpy(&Bx[dest_row_start * itemsize],
                           &Ax[row_start * itemsize], row_len * itemsize)

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break
            if not local_canonical:
                atomic_and(has_canonical_format, False)
            if not local_sorted:
                atomic_and(has_sorted_indices, False)
        else:
            for i in range(start_row, end_row):
                row = start + i * step
                row_start = Ap[row]
                row_end = Ap[row + 1]
                row_len = row_end - row_start
                if row_len > 0:
                    dest_row_start = Bp[i]
                    copy_indices(Aj, row_start, row_len, Bj, dest_row_start)
                    memcpy(&Bx[dest_row_start * itemsize],
                           &Ax[row_start * itemsize], row_len * itemsize)

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break

    return has_canonical_format, has_sorted_indices


def csr_row_slice(const long long start,
                  const long long step,
                  const unsigned num_iterations,
                  const indices_type[::1] Aj,
                  const unsigned char[::1] Ax,
                  indices_type[::1] Bj,
                  int[::1] Bj32,
                  unsigned char[::1] Bx,
                  const unsigned long long itemsize,
                  unsigned num_threads,
                  const bint check_canonical,
                  const int[::1] Ap32,
                  const long long[::1] Ap64,
                  const int[::1] Bp32,
                  const long long[::1] Bp64):
    if sizeof(indices_type) == 8 and Bj32 is not None:
        return _csr_row_slice(start, step, num_iterations, Ap64, Aj, Ax, Bp32,
                              Bj32, Bx, itemsize, num_threads, check_canonical)
    elif sizeof(indices_type) == 8 or Bp32 is None:
        return _csr_row_slice(start, step, num_iterations, Ap64, Aj, Ax, Bp64,
                              Bj, Bx, itemsize, num_threads, check_canonical)
    elif Ap64 is not None:
        return _csr_row_slice(start, step, num_iterations, Ap64, Aj, Ax, Bp32,
                              Bj, Bx, itemsize, num_threads, check_canonical)
    else:
        return _csr_row_slice(start, step, num_iterations, Ap32, Aj, Ax, Bp32,
                              Bj, Bx, itemsize, num_threads, check_canonical)


def csr_build_column_map(const unsigned_index[::1] column_indices,
                         int[::1] column_map):
    # Build `column_map[old_column] = new_column` (or -1 if absent), while
    # detecting duplicates, sortedness, and strict monotonicity in one pass
    cdef unsigned i, num_indices = column_indices.shape[0]
    cdef unsigned long long column, previous_column = 0
    cdef bint has_duplicates = False, is_sorted = True, \
        is_strictly_increasing = True

    column_map[:] = -1
    for i in range(num_indices):
        column = column_indices[i]
        if i > 0:
            if previous_column > column:
                is_sorted = False
                is_strictly_increasing = False
            elif previous_column == column:
                is_strictly_increasing = False
        previous_column = column
        if column_map[column] != -1:
            has_duplicates = True
        else:
            column_map[column] = i
    return has_duplicates, is_sorted, is_strictly_increasing


cdef long long _csr_column_index1_unique(
        const int[::1] column_map,
        const indptr_type[::1] Ap,
        const indices_type[::1] Aj,
        int[::1] Bp,
        unsigned num_threads,
        const unsigned[::1] row_indices) noexcept:
    # Fast pass 1 for duplicate-free minor-axis / 2D outer fancy indexing using
    # an L2-resident `int32` `column_map`; writes per-row nnz into `Bp[1:]` and
    # returns `total_nnz`
    cdef unsigned thread_index, start_row, end_row, i, row, \
        num_rows = Bp.shape[0] - 1
    cdef indptr_type jj
    cdef int row_nnz
    cdef long long thread_sum, total_nnz = 0

    Bp[0] = 0
    if num_rows == 0 or Ap[Ap.shape[0] - 1] == 0:
        return 0

    num_threads = min(num_threads, num_rows)
    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        thread_sum = 0
        if row_indices is None:
            start_row, end_row = \
                get_thread_offset(Ap, thread_index, num_threads)
            for row in range(start_row, end_row):
                row_nnz = 0
                for jj in range(Ap[row], Ap[row + 1]):
                    if column_map[Aj[jj]] >= 0:
                        row_nnz = row_nnz + 1
                Bp[row + 1] = row_nnz
                thread_sum = thread_sum + row_nnz
        else:
            start_row = \
                <unsigned long long> thread_index * num_rows / num_threads
            end_row = <unsigned long long> (thread_index + 1) * num_rows / \
                num_threads
            for i in range(start_row, end_row):
                row = row_indices[i]
                row_nnz = 0
                for jj in range(Ap[row], Ap[row + 1]):
                    if column_map[Aj[jj]] >= 0:
                        row_nnz = row_nnz + 1
                Bp[i + 1] = row_nnz
                thread_sum = thread_sum + row_nnz
        atomic_add(total_nnz, thread_sum)
    return total_nnz


def csr_column_index1_unique(const int[::1] column_map,
                             const indices_type[::1] Aj,
                             int[::1] Bp,
                             unsigned num_threads,
                             const unsigned[::1] row_indices,
                             const int[::1] Ap32,
                             const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        return _csr_column_index1_unique(column_map, Ap64, Aj, Bp, num_threads,
                                         row_indices)
    else:
        return _csr_column_index1_unique(column_map, Ap32, Aj, Bp, num_threads,
                                         row_indices)


cdef void _csr_column_index2_unique(const int[::1] column_map,
                                    const indptr_type[::1] Ap,
                                    const indices_type[::1] Aj,
                                    const bit_width[::1] Ax,
                                    const indptr_type2[::1] Bp,
                                    indices_type2[::1] Bj,
                                    bit_width[::1] Bx,
                                    unsigned num_threads,
                                    const unsigned[::1] row_indices) except *:
    # Fast pass 2 for duplicate-free minor-axis / 2D outer fancy indexing
    cdef SigintChecker checker
    cdef unsigned thread_index, start_row, end_row, i, row, \
        num_rows = Bp.shape[0] - 1
    cdef indptr_type jj
    cdef indptr_type2 n
    cdef int new_column

    if Bp[num_rows] == 0:
        return

    num_threads = min(num_threads, num_rows)
    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        if row_indices is None:
            start_row, end_row = \
                get_thread_offset(Ap, thread_index, num_threads)
            for row in range(start_row, end_row):
                n = Bp[row]
                for jj in range(Ap[row], Ap[row + 1]):
                    new_column = column_map[Aj[jj]]
                    if new_column >= 0:
                        Bj[n] = new_column
                        Bx[n] = Ax[jj]
                        n = n + 1
                if row % 8192 == 8191 and checker.interrupted():
                    break
        else:
            start_row, end_row = \
                get_thread_offset(Bp, thread_index, num_threads)
            for i in range(start_row, end_row):
                row = row_indices[i]
                n = Bp[i]
                for jj in range(Ap[row], Ap[row + 1]):
                    new_column = column_map[Aj[jj]]
                    if new_column >= 0:
                        Bj[n] = new_column
                        Bx[n] = Ax[jj]
                        n = n + 1
                if i % 8192 == 8191 and checker.interrupted():
                    break


def csr_column_index2_unique(const int[::1] column_map,
                             const indices_type[::1] Aj,
                             const bit_width[::1] Ax,
                             const indptr_type[::1] Bp,
                             indices_type[::1] Bj,
                             int[::1] Bj32,
                             bit_width[::1] Bx,
                             unsigned num_threads,
                             const unsigned[::1] row_indices,
                             const int[::1] Ap32,
                             const long long[::1] Ap64):
    if sizeof(indices_type) == 8 and sizeof(indptr_type) == 4:
        _csr_column_index2_unique(column_map, Ap64, Aj, Ax, Bp, Bj32, Bx,
                                  num_threads, row_indices)
    elif sizeof(indices_type) == 8 or Ap32 is None:
        _csr_column_index2_unique(column_map, Ap64, Aj, Ax, Bp, Bj, Bx,
                                  num_threads, row_indices)
    else:
        _csr_column_index2_unique(column_map, Ap32, Aj, Ax, Bp, Bj, Bx,
                                  num_threads, row_indices)


cdef void _csr_column_index1(
        const unsigned n_col,
        const indptr_type[::1] Ap,
        const indices_type[::1] Aj,
        long long[::1] col_offsets,
        long long[::1] Bp,
        unsigned num_threads,
        const unsigned[::1] row_indices,
        const unsigned[::1] col_idxs32,
        const unsigned long long[::1] col_idxs64) noexcept:
    cdef unsigned i, j, thread_index, start_row, end_row, row, \
        num_rows = Bp.shape[0] - 1
    cdef indptr_type jj
    cdef long long new_nnz

    # bincount(col_idxs)
    col_offsets[:] = 0
    if col_idxs64 is None:
        for i in range(col_idxs32.shape[0]):
            col_offsets[col_idxs32[i]] += 1
    else:
        for i in range(col_idxs64.shape[0]):
            col_offsets[col_idxs64[i]] += 1

    # Compute per-row nnz into `Bp[1:]`
    Bp[0] = 0
    if num_rows > 0 and Ap[Ap.shape[0] - 1] > 0:
        num_threads = min(num_threads, num_rows)
        with nogil, parallel(num_threads=num_threads):
            thread_index = threadid()
            if row_indices is None:
                start_row, end_row = \
                    get_thread_offset(Ap, thread_index, num_threads)
                for row in range(start_row, end_row):
                    new_nnz = 0
                    for jj in range(Ap[row], Ap[row + 1]):
                        new_nnz = new_nnz + col_offsets[Aj[jj]]
                    Bp[row + 1] = new_nnz
            else:
                start_row = \
                    <unsigned long long> thread_index * num_rows / num_threads
                end_row = <unsigned long long> (thread_index + 1) * \
                    num_rows / num_threads
                for i in range(start_row, end_row):
                    row = row_indices[i]
                    new_nnz = 0
                    for jj in range(Ap[row], Ap[row + 1]):
                        new_nnz = new_nnz + col_offsets[Aj[jj]]
                    Bp[i + 1] = new_nnz

    # cumsum in-place
    for j in range(1, n_col):
        col_offsets[j] += col_offsets[j - 1]


def csr_column_index1(const unsigned n_col,
                      const indices_type[::1] Aj,
                      long long[::1] col_offsets,
                      long long[::1] Bp,
                      unsigned num_threads,
                      const unsigned[::1] row_indices,
                      const unsigned[::1] col_idxs32,
                      const unsigned long long[::1] col_idxs64,
                      const int[::1] Ap32,
                      const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_column_index1(n_col, Ap64, Aj, col_offsets, Bp, num_threads,
                           row_indices, col_idxs32, col_idxs64)
    else:
        _csr_column_index1(n_col, Ap32, Aj, col_offsets, Bp, num_threads,
                           row_indices, col_idxs32, col_idxs64)


cdef void _csr_column_index2(const long long[::1] col_order,
                             const long long[::1] col_offsets,
                             const indptr_type[::1] Ap,
                             const indices_type[::1] Aj,
                             const bit_width[::1] Ax,
                             const indptr_type2[::1] Bp,
                             indices_type2[::1] Bj,
                             bit_width[::1] Bx,
                             unsigned num_threads,
                             const unsigned[::1] row_indices) except *:
    cdef SigintChecker checker
    cdef unsigned thread_index, start_row, end_row, i, row, \
        num_rows = Bp.shape[0] - 1
    cdef indptr_type jj
    cdef indices_type j
    cdef long long offset, prev_offset, k
    cdef indptr_type2 n
    cdef bit_width v

    if Bp[num_rows] == 0:
        return

    num_threads = min(num_threads, num_rows)
    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        if row_indices is None:
            start_row, end_row = \
                get_thread_offset(Ap, thread_index, num_threads)
            for row in range(start_row, end_row):
                n = Bp[row]
                for jj in range(Ap[row], Ap[row + 1]):
                    j = Aj[jj]
                    offset = col_offsets[j]
                    prev_offset = 0 if j == 0 else col_offsets[j - 1]
                    if offset != prev_offset:
                        v = Ax[jj]
                        for k in range(prev_offset, offset):
                            Bj[n] = col_order[k]
                            Bx[n] = v
                            n = n + 1

                # Check for KeyboardInterrupts
                if row % 8192 == 8191 and checker.interrupted():
                    break
        else:
            start_row, end_row = \
                get_thread_offset(Bp, thread_index, num_threads)
            for i in range(start_row, end_row):
                row = row_indices[i]
                n = Bp[i]
                for jj in range(Ap[row], Ap[row + 1]):
                    j = Aj[jj]
                    offset = col_offsets[j]
                    prev_offset = 0 if j == 0 else col_offsets[j - 1]
                    if offset != prev_offset:
                        v = Ax[jj]
                        for k in range(prev_offset, offset):
                            Bj[n] = col_order[k]
                            Bx[n] = v
                            n = n + 1

                # Check for KeyboardInterrupts
                if i % 8192 == 8191 and checker.interrupted():
                    break


def csr_column_index2(const long long[::1] col_order,
                      const long long[::1] col_offsets,
                      const indices_type[::1] Aj,
                      const bit_width[::1] Ax,
                      const indptr_type[::1] Bp,
                      indices_type[::1] Bj,
                      int[::1] Bj32,
                      bit_width[::1] Bx,
                      unsigned num_threads,
                      const unsigned[::1] row_indices,
                      const int[::1] Ap32,
                      const long long[::1] Ap64):
    if sizeof(indices_type) == 8 and sizeof(indptr_type) == 4:
        _csr_column_index2(col_order, col_offsets, Ap64, Aj, Ax, Bp, Bj32, Bx,
                           num_threads, row_indices)
    elif sizeof(indices_type) == 8 or Ap32 is None:
        _csr_column_index2(col_order, col_offsets, Ap64, Aj, Ax, Bp, Bj, Bx,
                           num_threads, row_indices)
    else:
        _csr_column_index2(col_order, col_offsets, Ap32, Aj, Ax, Bp, Bj, Bx,
                           num_threads, row_indices)


cdef void _csr_sample_sorted_values(
        const indptr_type[::1] Ap,
        const indices_type[::1] Aj,
        const unsigned_numeric[::1] Ax,
        const unsigned long long start,
        const unsigned long long end,
        const unsigned_index[::1] Bi,
        const unsigned_index2[::1] Bj,
        unsigned_numeric[::1] Bx,
        SigintChecker checker) noexcept nogil:
    # Look up samples `start` to `end` for `_csr_sample_values()`, when
    # `indices` are sorted within each row. Almost all the time in a binary
    # search is spent waiting for memory, so do 128 searches at once: advance
    # each by one step in turn, prefetching the element it needs next, so that
    # it's already in cache by the time we come back to it.
    cdef unsigned k, batch_size
    cdef unsigned long long n
    cdef indices_type j
    cdef indptr_type i_start, i_end, half, max_length, offset, \
        last = Aj.shape[0] - 1
    cdef unsigned_numeric x
    cdef indptr_type[128] offsets, lengths

    for n in range(start, end, 128):
        batch_size = min(end - n, 128ULL)
        for k in range(batch_size):
            PREFETCH(&Ap[Bi[n + k]])
        max_length = 0
        for k in range(batch_size):
            # Clip to `last` so that `Aj[offsets[k]]` is always in bounds, even
            # for empty rows at the end
            offset = Ap[Bi[n + k]]
            offsets[k] = min(offset, last)
            lengths[k] = Ap[Bi[n + k] + 1] - offset
            max_length = max(max_length, lengths[k])
            PREFETCH(&Aj[offsets[k] + lengths[k] / 2])

        # Find the last element of each row that's at most `j`. This is
        # branchless, since each comparison's outcome is unpredictable.
        while max_length > 1:
            for k in range(batch_size):
                j = Bj[n + k]
                half = lengths[k] / 2
                offsets[k] += half * (Aj[offsets[k] + half] <= j)
                lengths[k] -= half
                PREFETCH(&Aj[offsets[k] + lengths[k] / 2])
            max_length -= max_length / 2

        # Sum the element with any duplicates, which are just before it
        for k in range(batch_size):
            j = Bj[n + k]
            i_start = Ap[Bi[n + k]]
            i_end = Ap[Bi[n + k] + 1]
            offset = offsets[k]
            x = 0
            if i_start < i_end:
                while offset >= i_start and Aj[offset] == j:
                    x += Ax[offset]
                    offset -= 1
            Bx[n + k] = x

        # Check for KeyboardInterrupts
        if (n - start) % 8192 == 0 and checker.interrupted():
            break


cdef void _csr_sample_values(const indptr_type[::1] Ap,
                             const indices_type[::1] Aj,
                             const unsigned_numeric[::1] Ax,
                             const unsigned long long n_samples,
                             const unsigned_index[::1] Bi,
                             const unsigned_index2[::1] Bj,
                             unsigned_numeric[::1] Bx,
                             unsigned num_threads,
                             const bint is_sorted) except *:
    # Look up the values at `(Bi[n], Bj[n])`, summing any duplicates. Use
    # binary search if `is_sorted`; otherwise, scan each row.
    cdef SigintChecker checker
    cdef unsigned long long n
    cdef unsigned thread_index
    cdef indices_type j
    cdef indptr_type jj
    cdef unsigned_numeric x

    if Aj.shape[0] == 0:
        Bx[:] = 0
        return
    num_threads = min(num_threads, n_samples)
    with SigintChecker() as checker, nogil:
        if is_sorted:
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                _csr_sample_sorted_values(
                    Ap, Aj, Ax, thread_index * n_samples / num_threads,
                    (thread_index + 1) * n_samples / num_threads, Bi, Bj, Bx,
                    checker)
        else:
            for n in prange(n_samples, num_threads=num_threads):
                j = Bj[n]
                x = 0
                for jj in range(Ap[Bi[n]], Ap[Bi[n] + 1]):
                    if Aj[jj] == j:
                        x = x + Ax[jj]
                Bx[n] = x

                # Check for KeyboardInterrupts
                if n % 8192 == 8191 and checker.interrupted():
                    break


def csr_sample_values(const indices_type[::1] Aj,
                      const unsigned_numeric[::1] Ax,
                      const unsigned long long n_samples,
                      const unsigned_index[::1] Bi,
                      const unsigned_index2[::1] Bj,
                      unsigned_numeric[::1] Bx,
                      unsigned num_threads,
                      const bint is_sorted,
                      const int[::1] Ap32,
                      const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_sample_values(Ap64, Aj, Ax, n_samples, Bi, Bj, Bx, num_threads,
                           is_sorted)
    else:
        _csr_sample_values(Ap32, Aj, Ax, n_samples, Bi, Bj, Bx, num_threads,
                           is_sorted)


def csr_split_major1(const unsigned[::1] group_ids,
                     const unsigned num_groups,
                     const indptr_type[::1] Ap,
                     unsigned[:, ::1] thread_row_offsets,
                     unsigned long long[:, ::1] thread_nnz_offsets,
                     const unsigned num_threads):
    # Pass 1 of major-axis multi-way split: count rows and nnz per thread-group
    # pair and prefix-sum across threads in-place so row `t` is thread `t`'s
    # starting offset and row `num_threads` holds per-group totals
    cdef unsigned thread_index, start_row, end_row, row, group, \
        num_major = group_ids.shape[0]
    cdef bint has_nnz = Ap[num_major] > 0

    with nogil:
        with parallel(num_threads=num_threads):
            thread_index = threadid()
            if has_nnz:
                start_row, end_row = \
                    get_thread_offset(Ap, thread_index, num_threads)
            else:
                start_row = \
                    <unsigned long long> thread_index * num_major / num_threads
                end_row = <unsigned long long> (thread_index + 1) * \
                    num_major / num_threads
            for row in range(start_row, end_row):
                group = group_ids[row]
                if group < num_groups:
                    thread_row_offsets[thread_index + 1, group] += 1
                    thread_nnz_offsets[thread_index + 1, group] += \
                        Ap[row + 1] - Ap[row]

        for group in prange(num_groups,
                            num_threads=min(num_threads, num_groups)):
            for thread_index in range(num_threads):
                thread_row_offsets[thread_index + 1, group] += \
                    thread_row_offsets[thread_index, group]
                thread_nnz_offsets[thread_index + 1, group] += \
                    thread_nnz_offsets[thread_index, group]


cdef void _csr_split_major2(const unsigned[::1] group_ids,
                            const unsigned num_groups,
                            const indptr_type[::1] Ap,
                            const indices_type[::1] Aj,
                            const unsigned char[::1] Ax,
                            const unsigned long long itemsize,
                            unsigned[:, ::1] thread_row_offsets,
                            unsigned long long[:, ::1] thread_nnz_offsets,
                            list row_indices_list,
                            list Bp_list,
                            list Bj_list,
                            list Bx_list,
                            unsigned char[::1] group_canonical,
                            unsigned char[::1] group_sorted,
                            const unsigned num_threads) except *:
    # Pass 2 of major-axis multi-way split: copy rows into preallocated
    # per-group outputs in one sequential pass over `A`
    cdef SigintChecker checker
    cdef unsigned group, thread_index, start_row, end_row, row, dest_row, \
        num_major = group_ids.shape[0], stride = max(num_groups, 16u)
    cdef indptr_type row_start, row_end, row_len, jj
    cdef unsigned long long dest_nnz
    cdef bint has_nnz = Ap[num_major] > 0, \
        check_canonical = group_canonical is not None
    cdef uninitialized_vector[unsigned*] row_index_pointers
    cdef uninitialized_vector[int*] Bp32_pointers
    cdef uninitialized_vector[long long*] Bp64_pointers
    cdef uninitialized_vector[char*] Bj_pointers, Bx_pointers
    cdef uninitialized_vector[unsigned char] thread_canonical_buffer, \
        thread_sorted_buffer
    cdef unsigned char[:, ::1] thread_canonical, thread_sorted
    cdef int* Bj32

    row_index_pointers.resize(num_groups)
    Bp32_pointers.resize(num_groups)
    Bp64_pointers.resize(num_groups)
    Bj_pointers.resize(num_groups)
    Bx_pointers.resize(num_groups)
    for group in range(num_groups):
        row_index_pointers[group] = \
            <unsigned*> np.PyArray_DATA(row_indices_list[group])
        if Bp_list[group].itemsize == 8:
            Bp64_pointers[group] = \
                <long long*> np.PyArray_DATA(Bp_list[group])
            Bp32_pointers[group] = NULL
        else:
            Bp32_pointers[group] = <int*> np.PyArray_DATA(Bp_list[group])
            Bp64_pointers[group] = NULL
        Bj_pointers[group] = <char*> np.PyArray_DATA(Bj_list[group])
        Bx_pointers[group] = <char*> np.PyArray_DATA(Bx_list[group])

    if check_canonical:
        thread_canonical_buffer.resize(
            <unsigned long long> num_threads * stride)
        thread_sorted_buffer.resize(<unsigned long long> num_threads * stride)
        thread_canonical = \
            <unsigned char[:num_threads, :stride]> \
            thread_canonical_buffer.data()
        thread_sorted = \
            <unsigned char[:num_threads, :stride]> thread_sorted_buffer.data()
        thread_canonical[:] = 1
        thread_sorted[:] = 1

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        if has_nnz:
            start_row, end_row = \
                get_thread_offset(Ap, thread_index, num_threads)
        else:
            start_row = \
                <unsigned long long> thread_index * num_major / num_threads
            end_row = <unsigned long long> (thread_index + 1) * num_major / \
                num_threads
        if check_canonical:
            for row in range(start_row, end_row):
                group = group_ids[row]
                if group < num_groups:
                    dest_row = thread_row_offsets[thread_index, group]
                    thread_row_offsets[thread_index, group] = dest_row + 1
                    row_index_pointers[group][dest_row] = row
                    row_start = Ap[row]
                    row_end = Ap[row + 1]
                    row_len = row_end - row_start
                    dest_nnz = thread_nnz_offsets[thread_index, group]
                    thread_nnz_offsets[thread_index, group] = \
                        dest_nnz + row_len
                    if sizeof(indptr_type) == 8 and \
                            Bp64_pointers[group] != NULL:
                        Bp64_pointers[group][dest_row + 1] = dest_nnz + row_len
                    else:
                        Bp32_pointers[group][dest_row + 1] = dest_nnz + row_len
                    if row_len > 0:
                        if thread_canonical[thread_index, group] or \
                                thread_sorted[thread_index, group]:
                            for jj in range(row_start + 1, row_end):
                                if Aj[jj - 1] >= Aj[jj]:
                                    thread_canonical[thread_index, group] = 0
                                    if Aj[jj - 1] > Aj[jj]:
                                        thread_sorted[thread_index, group] = 0
                        if sizeof(indices_type) == 8 and \
                                Bp64_pointers[group] == NULL:
                            Bj32 = <int*> Bj_pointers[group] + dest_nnz
                            for jj in range(row_len):
                                Bj32[jj] = Aj[row_start + jj]
                        else:
                            memcpy(Bj_pointers[group] +
                                   dest_nnz * sizeof(indices_type),
                                   &Aj[row_start],
                                   row_len * sizeof(indices_type))
                        memcpy(Bx_pointers[group] + dest_nnz * itemsize,
                               &Ax[row_start * itemsize], row_len * itemsize)
                if row % 8192 == 8191 and checker.interrupted():
                    break
        else:
            for row in range(start_row, end_row):
                group = group_ids[row]
                if group < num_groups:
                    dest_row = thread_row_offsets[thread_index, group]
                    thread_row_offsets[thread_index, group] = dest_row + 1
                    row_index_pointers[group][dest_row] = row
                    row_start = Ap[row]
                    row_end = Ap[row + 1]
                    row_len = row_end - row_start
                    dest_nnz = thread_nnz_offsets[thread_index, group]
                    thread_nnz_offsets[thread_index, group] = \
                        dest_nnz + row_len
                    if sizeof(indptr_type) == 8 and \
                            Bp64_pointers[group] != NULL:
                        Bp64_pointers[group][dest_row + 1] = dest_nnz + row_len
                    else:
                        Bp32_pointers[group][dest_row + 1] = dest_nnz + row_len
                    if row_len > 0:
                        if sizeof(indices_type) == 8 and \
                                Bp64_pointers[group] == NULL:
                            Bj32 = <int*> Bj_pointers[group] + dest_nnz
                            for jj in range(row_len):
                                Bj32[jj] = Aj[row_start + jj]
                        else:
                            memcpy(Bj_pointers[group] +
                                   dest_nnz * sizeof(indices_type),
                                   &Aj[row_start],
                                   row_len * sizeof(indices_type))
                        memcpy(Bx_pointers[group] + dest_nnz * itemsize,
                               &Ax[row_start * itemsize], row_len * itemsize)
                if row % 8192 == 8191 and checker.interrupted():
                    break

    if check_canonical:
        for group in range(num_groups):
            for thread_index in range(num_threads):
                if not thread_canonical[thread_index, group]:
                    group_canonical[group] = 0
                if not thread_sorted[thread_index, group]:
                    group_sorted[group] = 0


def csr_split_major2(const unsigned[::1] group_ids,
                     const unsigned num_groups,
                     const indices_type[::1] Aj,
                     const unsigned char[::1] Ax,
                     const unsigned long long itemsize,
                     unsigned[:, ::1] thread_row_offsets,
                     unsigned long long[:, ::1] thread_nnz_offsets,
                     list row_indices_list,
                     list Bp_list,
                     list Bj_list,
                     list Bx_list,
                     unsigned char[::1] group_canonical,
                     unsigned char[::1] group_sorted,
                     const unsigned num_threads,
                     const int[::1] Ap32,
                     const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_split_major2(group_ids, num_groups, Ap64, Aj, Ax, itemsize,
                          thread_row_offsets, thread_nnz_offsets,
                          row_indices_list, Bp_list, Bj_list, Bx_list,
                          group_canonical, group_sorted, num_threads)
    else:
        _csr_split_major2(group_ids, num_groups, Ap32, Aj, Ax, itemsize,
                          thread_row_offsets, thread_nnz_offsets,
                          row_indices_list, Bp_list, Bj_list, Bx_list,
                          group_canonical, group_sorted, num_threads)


cdef void _csr_split_minor1(const unsigned[::1] column_group,
                            const indptr_type[::1] Ap,
                            const indices_type[::1] Aj,
                            list Bp_list,
                            unsigned long long[::1] group_nnz,
                            unsigned num_threads) except *:
    # Pass 1 of minor-axis multi-way split: count per-row per-group nnz into
    # preallocated `int32` `Bp_list[group][1:]` and accumulate totals in
    # `group_nnz`
    cdef unsigned group, thread_index, start_row, end_row, row, num_touched, \
        k, num_groups = group_nnz.shape[0], num_major = Ap.shape[0] - 1, \
        stride = max(num_groups, 16u)
    cdef indptr_type jj
    cdef int count
    cdef unsigned long long nnz_count
    cdef numa_vector[unsigned long long] thread_nnz_buffer
    cdef numa_vector[unsigned] thread_counts_buffer
    cdef uninitialized_vector[unsigned] thread_touched_buffer
    cdef uninitialized_vector[int*] Bp32_pointers
    cdef unsigned long long[:, ::1] thread_nnz
    cdef unsigned[:, ::1] thread_counts, thread_touched

    Bp32_pointers.resize(num_groups)
    for group in range(num_groups):
        Bp32_pointers[group] = <int*> np.PyArray_DATA(Bp_list[group])

    num_threads = min(num_threads, num_major)
    thread_nnz_buffer = numa_vector[unsigned_long_long_](num_threads)
    thread_nnz_buffer.resize(<unsigned long long> num_threads * stride)
    thread_nnz = \
        <unsigned long long[:num_threads, :stride]> thread_nnz_buffer.data()
    thread_counts_buffer = numa_vector[unsigned_](num_threads)
    thread_counts_buffer.resize(<unsigned long long> num_threads * stride)
    thread_counts = \
        <unsigned[:num_threads, :stride]> thread_counts_buffer.data()
    if num_groups > 64:
        thread_touched_buffer.resize(
            <unsigned long long> num_threads * num_groups)
        thread_touched = \
            <unsigned[:num_threads, :num_groups]> thread_touched_buffer.data()

    with nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = get_thread_offset(Ap, thread_index, num_threads)
        if num_groups <= 64:
            for row in range(start_row, end_row):
                for jj in range(Ap[row], Ap[row + 1]):
                    group = column_group[Aj[jj]]
                    if group < num_groups:
                        thread_counts[thread_index, group] += 1
                for group in range(num_groups):
                    count = thread_counts[thread_index, group]
                    if count != 0:
                        thread_counts[thread_index, group] = 0
                        Bp32_pointers[group][row + 1] = count
                        thread_nnz[thread_index, group] += count
        else:
            for row in range(start_row, end_row):
                num_touched = 0
                for jj in range(Ap[row], Ap[row + 1]):
                    group = column_group[Aj[jj]]
                    if group < num_groups:
                        if thread_counts[thread_index, group] == 0:
                            thread_touched[thread_index, num_touched] = group
                            num_touched = num_touched + 1
                        thread_counts[thread_index, group] += 1
                for k in range(num_touched):
                    group = thread_touched[thread_index, k]
                    count = thread_counts[thread_index, group]
                    thread_counts[thread_index, group] = 0
                    Bp32_pointers[group][row + 1] = count
                    thread_nnz[thread_index, group] += count

    for group in range(num_groups):
        nnz_count = 0
        for thread_index in range(num_threads):
            nnz_count += thread_nnz[thread_index, group]
        group_nnz[group] = nnz_count


def csr_split_minor1(const unsigned[::1] column_group,
                     const indices_type[::1] Aj,
                     list Bp_list,
                     unsigned long long[::1] group_nnz,
                     unsigned num_threads,
                     const int[::1] Ap32,
                     const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_split_minor1(column_group, Ap64, Aj, Bp_list, group_nnz,
                          num_threads)
    else:
        _csr_split_minor1(column_group, Ap32, Aj, Bp_list, group_nnz,
                          num_threads)


cdef void _csr_split_minor2(const unsigned[::1] column_group,
                            const unsigned[::1] column_local_index,
                            const indptr_type[::1] Ap,
                            const indices_type[::1] Aj,
                            const bit_width[::1] Ax,
                            list Bp_list,
                            list Bj_list,
                            list Bx_list,
                            unsigned num_threads) except *:
    # Pass 2 of minor-axis multi-way split: scatter entries into preallocated
    # per-group outputs in one parallel pass over `A`
    cdef SigintChecker checker
    cdef unsigned group, thread_index, start_row, end_row, row, num_touched, \
        k, num_groups = len(Bp_list), num_major = Ap.shape[0] - 1, \
        stride = max(num_groups, 8u)
    cdef indptr_type jj
    cdef indices_type column
    cdef long long dest
    cdef uninitialized_vector[int*] Bp32_pointers, Bj32_pointers
    cdef uninitialized_vector[long long*] Bp64_pointers
    cdef uninitialized_vector[indices_type*] Bj_pointers
    cdef uninitialized_vector[bit_width*] Bx_pointers
    cdef uninitialized_vector[long long] thread_positions_buffer
    cdef uninitialized_vector[unsigned] thread_touched_buffer
    cdef long long[:, ::1] thread_positions
    cdef unsigned[:, ::1] thread_touched

    Bp32_pointers.resize(num_groups)
    Bp64_pointers.resize(num_groups)
    Bj_pointers.resize(num_groups)
    Bj32_pointers.resize(num_groups)
    Bx_pointers.resize(num_groups)
    for group in range(num_groups):
        if Bp_list[group].itemsize == 8:
            Bp64_pointers[group] = \
                <long long*> np.PyArray_DATA(Bp_list[group])
            Bp32_pointers[group] = NULL
        else:
            Bp32_pointers[group] = <int*> np.PyArray_DATA(Bp_list[group])
            Bp64_pointers[group] = NULL
        # Only used if `indices` are int32 but the input `indices` are int64
        Bj32_pointers[group] = <int*> np.PyArray_DATA(Bj_list[group])
        Bj_pointers[group] = <indices_type*> np.PyArray_DATA(Bj_list[group])
        Bx_pointers[group] = <bit_width*> np.PyArray_DATA(Bx_list[group])

    num_threads = min(num_threads, num_major)
    thread_positions_buffer.resize(<unsigned long long> num_threads * stride)
    thread_positions = \
        <long long[:num_threads, :stride]> thread_positions_buffer.data()
    if num_groups > 64:
        thread_touched_buffer.resize(
            <unsigned long long> num_threads * num_groups)
        thread_touched = \
            <unsigned[:num_threads, :num_groups]> thread_touched_buffer.data()
        thread_positions[:] = -1

    with SigintChecker() as checker, nogil, parallel(num_threads=num_threads):
        thread_index = threadid()
        start_row, end_row = get_thread_offset(Ap, thread_index, num_threads)
        if num_groups <= 64:
            for row in range(start_row, end_row):
                for group in range(num_groups):
                    thread_positions[thread_index, group] = \
                        Bp64_pointers[group][row] \
                        if sizeof(indptr_type) == 8 and \
                        Bp64_pointers[group] != NULL else \
                        Bp32_pointers[group][row]
                for jj in range(Ap[row], Ap[row + 1]):
                    column = Aj[jj]
                    group = column_group[column]
                    if group < num_groups:
                        dest = thread_positions[thread_index, group]
                        if sizeof(indices_type) == 8 and \
                                Bp64_pointers[group] == NULL:
                            Bj32_pointers[group][dest] = \
                                column_local_index[column]
                        else:
                            Bj_pointers[group][dest] = \
                                column_local_index[column]
                        Bx_pointers[group][dest] = Ax[jj]
                        thread_positions[thread_index, group] = dest + 1
                if row % 8192 == 8191 and checker.interrupted():
                    break
        else:
            for row in range(start_row, end_row):
                num_touched = 0
                for jj in range(Ap[row], Ap[row + 1]):
                    column = Aj[jj]
                    group = column_group[column]
                    if group < num_groups:
                        dest = thread_positions[thread_index, group]
                        if dest < 0:
                            dest = Bp64_pointers[group][row] \
                                if sizeof(indptr_type) == 8 and \
                                Bp64_pointers[group] != NULL else \
                                Bp32_pointers[group][row]
                            thread_touched[thread_index, num_touched] = group
                            num_touched = num_touched + 1
                        if sizeof(indices_type) == 8 and \
                                Bp64_pointers[group] == NULL:
                            Bj32_pointers[group][dest] = \
                                column_local_index[column]
                        else:
                            Bj_pointers[group][dest] = \
                                column_local_index[column]
                        Bx_pointers[group][dest] = Ax[jj]
                        thread_positions[thread_index, group] = dest + 1
                for k in range(num_touched):
                    thread_positions[
                        thread_index, thread_touched[thread_index, k]] = -1
                if row % 8192 == 8191 and checker.interrupted():
                    break


def csr_split_minor2(const unsigned[::1] column_group,
                     const unsigned[::1] column_local_index,
                     const indices_type[::1] Aj,
                     const bit_width[::1] Ax,
                     list Bp_list,
                     list Bj_list,
                     list Bx_list,
                     unsigned num_threads,
                     const int[::1] Ap32,
                     const long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_split_minor2(column_group, column_local_index, Ap64, Aj, Ax,
                          Bp_list, Bj_list, Bx_list, num_threads)
    else:
        _csr_split_minor2(column_group, column_local_index, Ap32, Aj, Ax,
                          Bp_list, Bj_list, Bx_list, num_threads)


cdef void _csr_tocsc(const unsigned n_row,
                     const unsigned n_col,
                     const indptr_type[::1] Ap,
                     const indices_type[::1] Aj,
                     const bit_width[::1] Ax,
                     indptr_type[::1] Bp,
                     indices_type2[::1] Bi,
                     bit_width[::1] Bx,
                     unsigned num_threads) except *:
    cdef SigintChecker checker
    cdef unsigned col, row, thread_index
    cdef indptr_type n, cumsum, count, jj, dest, preceding_count, \
        Bp_col, nnz = Ap[n_row]
    cdef unsigned start_row, end_row
    cdef numa_vector[unsigned] thread_col_counts
    cdef numa_vector[indptr_type] thread_col_offsets
    cdef unsigned* col_counts
    cdef indptr_type* col_offsets

    num_threads = min(num_threads, n_row)
    if num_threads <= 1:
        # Count the number of non-zero entries per column of `A`
        Bp[:n_col] = 0
        for n in range(nnz):
            Bp[Aj[n]] += 1

        # Cumsum the nnz per column, shifting right by 1, to get `Bp`
        cumsum = 0
        for col in range(n_col):
            count = Bp[col]
            Bp[col] = cumsum
            cumsum += count
        Bp[n_col] = nnz

        # Fill in `Bi` and `Bx`, using `Bp[col]` to keep track of the current
        # insertion index for each column
        for row in range(n_row):
            for jj in range(Ap[row], Ap[row + 1]):
                col = Aj[jj]
                dest = Bp[col]
                Bi[dest] = row
                Bx[dest] = Ax[jj]
                Bp[col] += 1

            # Check for KeyboardInterrupts
            if row % 8192 == 8191:
                PyErr_CheckSignals()

        # After the previous step, `Bp[col]` now points to the start of
        # `col + 1`'s column. Reset it to point to the start of `col`'s column.
        col = n_col
        while col > 0:
            Bp[col] = Bp[col - 1]
            col -= 1
        Bp[0] = 0
    else:
        # Allocate outside the parallel region, since allocating inside would
        # make each thread acquire the GIL
        thread_col_counts = numa_vector[unsigned_](num_threads)
        thread_col_offsets = numa_vector[indptr_type](num_threads)
        thread_col_counts.resize(<unsigned long long> num_threads * n_col)
        thread_col_offsets.resize(<unsigned long long> num_threads * n_col)

        with SigintChecker() as checker, nogil:
            # Count the number of non-zero entries per column of `A`
            # per thread
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                start_row, end_row = \
                    get_thread_offset(Ap, thread_index, num_threads)
                col_counts = thread_col_counts.data() + \
                    <unsigned long long> thread_index * n_col
                for row in range(start_row, end_row):
                    for jj in range(Ap[row], Ap[row + 1]):
                        col = Aj[jj]
                        col_counts[col] += 1

            # Sum these numbers of non-zero entries across threads
            for col in prange(n_col, num_threads=num_threads):
                Bp_col = 0
                for thread_index in range(num_threads):
                    Bp_col = Bp_col + thread_col_counts[
                        <unsigned long long> thread_index * n_col + col]
                Bp[col] = Bp_col

            # Cumsum the nnz per column, shifting right by 1, to get `Bp`
            cumsum = 0
            for col in range(n_col):
                count = Bp[col]
                Bp[col] = cumsum
                cumsum += count
            Bp[n_col] = nnz

            # Compute each thread's starting offset per column in O(T * n_col)
            for col in prange(n_col, num_threads=num_threads):
                preceding_count = Bp[col]
                for thread_index in range(num_threads):
                    thread_col_offsets[
                        <unsigned long long> thread_index * n_col + col] = \
                        preceding_count
                    preceding_count = preceding_count + thread_col_counts[
                        <unsigned long long> thread_index * n_col + col]

            # Fill in `Bi` and `Bx`, using `thread_col_offsets[col]` to keep
            # track of the current insertion index for each column
            with parallel(num_threads=num_threads):
                thread_index = threadid()
                col_offsets = thread_col_offsets.data() + \
                    <unsigned long long> thread_index * n_col
                start_row, end_row = \
                    get_thread_offset(Ap, thread_index, num_threads)
                for row in range(start_row, end_row):
                    for jj in range(Ap[row], Ap[row + 1]):
                        col = Aj[jj]
                        dest = col_offsets[col]
                        Bi[dest] = row
                        Bx[dest] = Ax[jj]
                        col_offsets[col] += 1

                    # Check for KeyboardInterrupts
                    if row % 8192 == 8191 and checker.interrupted():
                        break


def csr_tocsc(const unsigned n_row,
              const unsigned n_col,
              const indices_type[::1] Aj,
              const bit_width[::1] Ax,
              unsigned short[::1] Bi16,
              int[::1] Bi32,
              long long[::1] Bi64,
              bit_width[::1] Bx,
              unsigned num_threads,
              const int[::1] Ap32,
              const long long[::1] Ap64,
              int[::1] Bp32,
              long long[::1] Bp64):
    if sizeof(indices_type) == 8:
        _csr_tocsc(n_row, n_col, Ap64, Aj, Ax, Bp64, Bi64, Bx, num_threads)
    elif Ap64 is not None:
        if Bi16 is not None:
            _csr_tocsc(n_row, n_col, Ap64, Aj, Ax, Bp64, Bi16, Bx, num_threads)
        else:
            _csr_tocsc(n_row, n_col, Ap64, Aj, Ax, Bp64, Bi32, Bx, num_threads)
    elif Bi16 is not None:
        if sizeof(indices_type) == 2:
            _csr_tocsc(n_row, n_col, Ap32, Aj, Ax, Bp32, Bi16, Bx, num_threads)
    else:
        _csr_tocsc(n_row, n_col, Ap32, Aj, Ax, Bp32, Bi32, Bx, num_threads)


cdef void _csr_eliminate_zeros(const unsigned n_row,
                               const unsigned n_col,
                               indptr_type[::1] Ap,
                               indices_type[::1] Aj,
                               bit_width[::1] Ax,
                               const bint is_float) noexcept:
    cdef unsigned i
    cdef indptr_type jj, row_end = 0, nnz = 0
    cdef indices_type j
    cdef bit_width x, mask = <bit_width>(~(<bit_width> 0)) >> is_float

    for i in range(n_row):
        jj = row_end
        row_end = Ap[i+1]
        while jj < row_end:
            j = Aj[jj]
            x = Ax[jj]
            if x & mask:
                Aj[nnz] = j
                Ax[nnz] = x
                nnz += 1
            jj += 1
        Ap[i + 1] = nnz


def csr_eliminate_zeros(const unsigned n_row,
                        const unsigned n_col,
                        indices_type[::1] Aj,
                        bit_width[::1] Ax,
                        const bint is_float,
                        int[::1] Ap32,
                        long long[::1] Ap64):
    if sizeof(indices_type) == 8 or Ap32 is None:
        _csr_eliminate_zeros(n_row, n_col, Ap64, Aj, Ax, is_float)
    else:
        _csr_eliminate_zeros(n_row, n_col, Ap32, Aj, Ax, is_float)