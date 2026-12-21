from libcpp cimport bool


# Fused types. Functions are compiled once for every combination of fused types
# in their inputs, which can be a lot of compile time, so where signedness
# doesn't matter, pass unsigned views via `bitview()`: `bit_width` is used for
# data that's only copied, `unsigned_value` for 1-, 2-, 4-, or 8-byte
# bit-viewed values, `unsigned_integer`/`unsigned_integer2` for non-negative
# (e.g. already bounds-checked) indices, and `unsigned_numeric` for
# non-negative counts or sign-agnostic operations.

ctypedef fused bit_width:
    unsigned short
    unsigned
    unsigned long long


ctypedef fused unsigned_numeric:
    unsigned short
    unsigned
    unsigned long long
    float
    double


ctypedef fused signed_integer:
    int
    long long


ctypedef fused signed_integer2:
    int
    long long


ctypedef fused column_index:
    unsigned short
    int


ctypedef fused unsigned_code:
    unsigned char
    unsigned short
    unsigned


ctypedef fused unsigned_value:
    unsigned char
    unsigned short
    unsigned
    unsigned long long


ctypedef fused unsigned_integer:
    unsigned
    unsigned long long


ctypedef fused unsigned_integer2:
    unsigned
    unsigned long long


ctypedef fused floating:
    float
    double


ctypedef fused count_type:
    unsigned
    unsigned long long
    float
    double


ctypedef fused castable:
    bool
    signed char
    short
    int
    long long
    float
    double


# Hack to allow Cython to parse `unsigned` and multi-word types as template
# arguments inside expressions, e.g. `numa_vector[unsigned_](...)`
ctypedef signed char signed_char_
ctypedef unsigned char unsigned_char_
ctypedef unsigned short unsigned_short_
ctypedef unsigned unsigned_
ctypedef long long long_long_
ctypedef unsigned long long unsigned_long_long_
