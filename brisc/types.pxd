from libcpp cimport bool


# Fused types. Functions are compiled once for every combination of fused types
# in their inputs, which can be a lot of compile time, so where signedness
# doesn't matter, pass unsigned views via `bitview()`: `bit_width` is used for
# data that's only copied, `unsigned_gene` for gene indices or numbers of genes
# (16-bit if they fit, 32-bit otherwise), `unsigned_index`/`unsigned_index2`
# for non-negative (e.g. already bounds-checked) indices, `unsigned_integer`
# for 1-, 2-, 4-, or 8-byte bit-viewed values, `unsigned_numeric` for
# non-negative counts or sign-agnostic operations, and `unsigned_total` for
# sums of counts.

ctypedef fused bit_width:
    unsigned short
    unsigned
    unsigned long long


ctypedef fused castable:
    bool
    signed char
    short
    int
    long long
    float
    double


ctypedef fused floating:
    float
    double


ctypedef fused signed_integer:
    int
    long long


ctypedef fused signed_integer2:
    int
    long long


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
