from libcpp cimport bool


# Fused types. Functions are compiled once for every combination of fused types
# in their inputs, which can be a lot of compile time, so where signedness
# doesn't matter, pass unsigned views via `bitview()`: `bit_width` is used for
# data that's only copied, `indices_type` and `indptr_type` for sparse arrays'
# `indices` and `indptr` (`indices_type2` and `indptr_type2` if there are two),
# `unsigned_gene` for gene indices or numbers of genes (16-bit if they fit,
# 32-bit otherwise), `unsigned_index`/`unsigned_index2` for non-negative (e.g.
# already bounds-checked) indices, `unsigned_integer` for 1-, 2-, 4-, or 8-byte
# bit-viewed values, `unsigned_numeric` for non-negative counts or
# sign-agnostic operations, and `unsigned_total` for sums of counts.
#
# `indices` may be narrower than `indptr`, but never wider, so functions that
# take both are usually only compiled for each `indices_type`, and take
# `indptr` as either `indptr32` or `indptr64` (see `split_by_width()`) to pass
# to a `cdef` function that does the work. 64-bit `indices` always have 64-bit
# `indptr`, so checking `if sizeof(indices_type) == 8 or indptr32 is None`
# avoids compiling the latter for 64-bit `indices` and 32-bit `indptr`.
#
# 16-bit `indices` can't store -1, or 65,536 (e.g. as the end of a range), so
# variables that may have these values must have a wider type.

ctypedef fused bit_width:
    unsigned short
    unsigned
    unsigned long long


ctypedef fused castable:
    bool
    signed char
    short
    unsigned short
    int
    long long
    float
    double


ctypedef fused floating:
    float
    double


ctypedef fused indices_type:
    unsigned short
    int
    long long


ctypedef fused indices_type2:
    unsigned short
    int
    long long


ctypedef fused indptr_type:
    int
    long long


ctypedef fused indptr_type2:
    int
    long long


ctypedef fused integer_or_floating:
    long long
    float
    double


ctypedef fused unsigned_code:
    unsigned char
    unsigned short
    unsigned


ctypedef fused unsigned_gene:
    unsigned short
    unsigned


ctypedef fused unsigned_index:
    unsigned
    unsigned long long


ctypedef fused unsigned_index2:
    unsigned
    unsigned long long


ctypedef fused unsigned_integer:
    unsigned char
    unsigned short
    unsigned
    unsigned long long


ctypedef fused unsigned_numeric:
    unsigned short
    unsigned
    unsigned long long
    float
    double


ctypedef fused unsigned_or_double:
    unsigned
    double


ctypedef fused unsigned_total:
    unsigned
    unsigned long long


# Hack to allow Cython to parse `unsigned` and multi-word types as template
# arguments inside expressions, e.g. `numa_vector[unsigned_](...)`
ctypedef signed char signed_char_
ctypedef unsigned char unsigned_char_
ctypedef unsigned short unsigned_short_
ctypedef unsigned unsigned_
ctypedef long long long_long_
ctypedef unsigned long long unsigned_long_long_
