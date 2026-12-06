# Locally weighted regression (LOESS), as used by `SingleCell.hvg()`.
#
# This is a line-by-line Cython port of scikit-misc's `skmisc.loess` module
# (https://github.com/has2k1/scikit-misc, version 0.5.2), which in turn wraps
# the netlib `dloess` C and Fortran library by Cleveland, Grosse and Shyu
# (http://www.netlib.org/a/dloess). The linear algebra uses scipy's cython_blas
# and cython_lapack in place of the reference BLAS and the LINPACK routines
# that `dloess` uses: the local least-squares fits use a Householder QR
# decomposition (LAPACK's dgeqrf and dormqr instead of LINPACK's dqrdc and
# dqrsl) followed by a singular value decomposition of the triangular factor
# (dgesvd instead of dsvdc). The results therefore match scikit-misc to within
# floating-point error rather than bit for bit, and depend slightly on which
# BLAS and LAPACK scipy is linked to. (Before this substitution, results were
# bit-for-bit identical to scikit-misc on x86-64 Linux when compiling without
# fast-math semantics or fused multiply-adds.)
#
# Behavior that intentionally differs from scikit-misc:
# - only exposes a single `loess(x, y, span=0.75)` function for the 1D
#   degree-2 Gaussian interpolated fitting path used by `SingleCell.hvg()`,
#   returning `fitted_values`; the `skmisc.loess` class wrappers,
#   multi-predictor (`p > 1`), direct-surface, symmetric/robust fitting,
#   prediction, confidence intervals and ANOVA paths have been removed
# - computes Euclidean norms with an inline reference-BLAS `dnrm2` (before
#   LAPACK 3.10) rather than calling `cython_blas.dnrm2`, because MKL 2026.2's
#   `dnrm2` gives results that depend on the input's alignment in memory
# - fitting with a `span` so small that neighborhoods contain no points (or
#   needing a workspace of over INT_MAX elements) raises ValueError, where
#   scikit-misc dereferences a stale or null pointer and usually segfaults
# - k-d trees deeper than 20 levels, or with more than 256 cells touching a
#   vertex, still raise ValueError, but no longer overflow fixed-size arrays
# - warning messages are always intact; scikit-misc builds them in a stack
#   buffer that is no longer live when Python reads it, so they are
#   occasionally garbage
#
# Behavior that is intentionally preserved, even though it looks like a bug:
# - every warning from the Fortran code (e.g. "pseudoinverse used at ...")
#   makes `loess()` raise ValueError, with the last warning or error (as bytes,
#   without a trailing newline) as the message, after the computation has run
#   to completion
#
# Original copyright notices:
#
# The authors of dloess are Cleveland, Grosse, and Shyu.
# Copyright (c) 1989, 1992 by AT&T.
# Permission to use, copy, modify, and distribute this software for any
# purpose without fee is hereby granted, provided that this entire notice
# is included in all copies of any software which is or includes a copy
# or modification of this software and in all copies of the supporting
# documentation for such software.
# THIS SOFTWARE IS BEING PROVIDED "AS IS", WITHOUT ANY EXPRESS OR IMPLIED
# WARRANTY. IN PARTICULAR, NEITHER THE AUTHORS NOR AT&T MAKE ANY
# REPRESENTATION OR WARRANTY OF ANY KIND CONCERNING THE MERCHANTABILITY
# OF THIS SOFTWARE OR ITS FITNESS FOR ANY PARTICULAR PURPOSE.
#
# scikit-misc: Copyright (c) 2016, Hassan Kibirige. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#  * Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of  nor the names of its contributors may be used to
#    endorse or promote products derived from this software without specific
#    prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# Conventions: Fortran arrays are column-major and one-based. Each Fortran
# routine keeps its original name and one-based loop variables, and an
# element `a(i, j)` of an array with leading dimension `lda` is accessed as
# `a[(i - 1) + (j - 1) * lda]`. Scalar arguments that the Fortran routine
# modifies are passed as pointers. Fortran's `x**2` and `x**3` are written as
# `x * x` and `x * x * x`, which is how gfortran evaluates them.

cimport numpy as np
np.import_array()
from libc.float cimport DBL_EPSILON, DBL_MAX
from libc.limits cimport INT_MAX
from libc.stdio cimport snprintf
from libc.stdlib cimport calloc, free
from libcpp.cmath cimport abs, floor, pow, sqrt
from libcpp.vector cimport vector
from scipy.linalg cimport cython_blas, cython_lapack

###############################################################################
# Error handling (`ehg182`, `ehg183a` and `ehg184a` from loessc.c)
###############################################################################

# Like the original, errors and warnings are recorded in module-level state
# but do not stop the computation; `loess()` checks the state afterwards and
# raises ValueError with the most recent message. `fatal` marks the cases where
# the original would go on to read or write out of bounds; these stop the
# computation immediately.

cdef int error_status = 0
cdef bint fatal = False
cdef const char* error_message = NULL
cdef char error_buffer[4000]


cdef inline void reset_error() noexcept nogil:
    global error_status, error_message, fatal
    error_status = 0
    error_message = NULL
    fatal = False


cdef inline void set_error(const char* message) noexcept nogil:
    global error_status, error_message
    error_status = 1
    error_message = message


cdef inline void set_fatal_error(const char* message) noexcept nogil:
    global fatal
    set_error(message)
    fatal = True


cdef void ehg182(const int i) noexcept nogil:
    cdef const char* mess
    if i == 100:
        mess = "Wrong version number in lowesd.  Probably typo in caller."
    elif i == 101:
        mess = "d>dMAX in ehg131.  Need to recompile with increased " \
               "dimensions."
    elif i == 102:
        mess = "liv too small. (Discovered by lowesd)"
    elif i == 103:
        mess = "lv too small. (Discovered by lowesd)"
    elif i == 104:
        mess = "Span too small. Fewer data values than degrees of freedom."
    elif i == 105:
        mess = "k>d2MAX in ehg136.  Need to recompile with increased " \
               "dimensions."
    elif i == 106:
        mess = "lwork too small"
    elif i == 107:
        mess = "Invalid value for kernel"
    elif i == 108:
        mess = "Invalid value for ideg"
    elif i == 109:
        mess = "lowstt only applies when kernel=1."
    elif i == 110:
        mess = "Not enough extra workspace for robustness calculation"
    elif i == 120:
        mess = "Zero-width neighborhood. Make span bigger"
    elif i == 121:
        mess = "All data on boundary of neighborhood. make span bigger"
    elif i == 122:
        mess = "Extrapolation not allowed with blending"
    elif i == 123:
        mess = "ihat=1 (diag L) in l2fit only makes sense if z=x (eval=data)."
    elif i == 171:
        mess = "lowesd must be called first."
    elif i == 172:
        mess = "lowesf must not come between lowesb and lowese, lowesr, or " \
               "lowesl."
    elif i == 173:
        mess = "lowesb must come before lowese, lowesr, or lowesl."
    elif i == 174:
        mess = "lowesb need not be called twice."
    elif i == 175:
        mess = "Need setLf=.true. for lowesl."
    elif i == 180:
        mess = "nv>nvmax in cpvert."
    elif i == 181:
        mess = "nt>20 in eval."
    elif i == 182:
        mess = "svddc failed in l2fit."
    elif i == 183:
        mess = "Did not find edge in vleaf."
    elif i == 184:
        mess = "Zero-width cell found in vleaf."
    elif i == 185:
        mess = "Trouble descending to leaf in vleaf."
    elif i == 186:
        mess = "Insufficient workspace for lowesf."
    elif i == 187:
        mess = "Insufficient stack space."
    elif i == 188:
        mess = "lv too small for computing explicit L."
    elif i == 191:
        mess = "Computed trace L was negative; something is wrong!"
    elif i == 192:
        mess = "Computed delta was negative; something is wrong!"
    elif i == 193:
        mess = "Workspace in loread appears to be corrupted."
    elif i == 194:
        mess = "Trouble in l2fit/l2tr"
    elif i == 195:
        mess = "Only constant, linear, or quadratic local models allowed"
    elif i == 196:
        mess = "degree must be at least 1 for vertex influence matrix"
    elif i == 999:
        mess = "not yet implemented"
    else:
        snprintf(error_buffer, sizeof(error_buffer),
                 "Assert failed; error code %d\n", i)
        mess = error_buffer
    set_error(mess)


# `ehg183a` and `ehg184a` build their message in a stack buffer, append "\n"
# and store a pointer to the buffer. The compiler drops the final append
# (since the buffer's lifetime ends), so scikit-misc's messages have no
# trailing newline; these ports match that.

cdef void ehg183(const char* s, const int* i, const int n,
                 const int inc) noexcept nogil:
    cdef int j, length
    length = snprintf(error_buffer, sizeof(error_buffer), "%s", s)
    for j in range(n):
        length += snprintf(error_buffer + length,
                           sizeof(error_buffer) - <size_t> length, " %d",
                           i[j * inc])
    set_error(error_buffer)


cdef void ehg184(const char* s, const double* x, const int n,
                 const int inc) noexcept nogil:
    cdef int j, length
    length = snprintf(error_buffer, sizeof(error_buffer), "%s", s)
    for j in range(n):
        length += snprintf(error_buffer + length,
                           sizeof(error_buffer) - <size_t> length, " %.5g",
                           x[j * inc])
    set_error(error_buffer)

###############################################################################
# Fortran intrinsics
###############################################################################

cdef inline int ifloor(const double x) noexcept nogil:
    cdef int result = <int> x
    if result > x:
        result -= 1
    return result

###############################################################################
# BLAS and LAPACK (scipy.linalg.cython_blas and cython_lapack)
###############################################################################

# scipy's BLAS and LAPACK take every argument by pointer, Fortran-style; these
# wrappers take scalars by value (and read-only arrays as const pointers)

cdef inline double ddot(const int n, const double* dx, const int incx,
                        const double* dy, const int incy) noexcept nogil:
    return cython_blas.ddot(<int*> &n, <double*> dx, <int*> &incx,
                            <double*> dy, <int*> &incy)


cdef inline double dnrm2(const int n, const double* x) noexcept nogil:
    # The Euclidean norm, computed as by the reference BLAS's dnrm2 (before
    # LAPACK 3.10) rather than by calling the BLAS: MKL 2026.2's dnrm2 gives
    # results that depend on the input's alignment in memory
    cdef int i
    cdef double scale = 0, ssq = 1, absxi
    for i in range(n):
        absxi = abs(x[i])
        if absxi > scale:
            ssq = 1 + ssq * (scale / absxi) * (scale / absxi)
            scale = absxi
        elif absxi > 0:
            ssq += (absxi / scale) * (absxi / scale)
    return scale * sqrt(ssq)


cdef inline int idamax(const int n, const double* dx,
                       const int incx) noexcept nogil:
    # Returns a one-based index
    return cython_blas.idamax(<int*> &n, <double*> dx, <int*> &incx)


# LAPACK workspace size; ample for the at most 15-column local design
# matrices (dgeqrf and dormqr need at least 15 and 1 elements, dgesvd 75)
cdef enum:
    LWORK = 1024


cdef void qr_decompose(double* b, const int nf, const int k,
                       double* tau) noexcept nogil:
    # Householder QR decomposition of the nf x k matrix b (replaces LINPACK's
    # dqrdc with job = 0). R is left in the upper triangle of b, and the
    # reflectors in its lower triangle and in `tau`, which must hold min(nf, k)
    # elements.
    cdef int info, lwork = LWORK
    cdef double work[LWORK]
    cython_lapack.dgeqrf(<int*> &nf, <int*> &k, b, <int*> &nf, tau, work,
                         &lwork, &info)


cdef void qr_multiply(const bint transpose, const double* b, const int nf,
                      const int k, const double* tau,
                      double* y) noexcept nogil:
    # y <- Q^T y if transpose, else y <- Q y, for the Q of `qr_decompose` and
    # a length-nf vector y (replaces LINPACK's dqrsl with job = 1000 or 10000)
    cdef char side = b'L'
    cdef char trans = b'T' if transpose else b'N'
    cdef int one = 1, num_reflectors = min(nf, k), info, lwork = LWORK
    cdef double work[LWORK]
    if num_reflectors == 0:
        return
    cython_lapack.dormqr(&side, &trans, <int*> &nf, &one, &num_reflectors,
                         <double*> b, <int*> &nf, <double*> tau, y, <int*> &nf,
                         work, &lwork, &info)


cdef int svd(double* u, double* sigma, double* v, const int k) noexcept nogil:
    # Singular value decomposition of the k x k matrix u (leading dimension
    # 15), replacing LINPACK's dsvdc with job = 21: u is overwritten with the
    # left singular vectors, sigma receives the singular values in decreasing
    # order, and v (leading dimension 15) the right singular vectors, as
    # columns. Returns LAPACK's `info`, which is nonzero if it failed.
    cdef char jobu = b'O', jobvt = b'A'
    cdef int ld = 15, info, lwork = LWORK, i, j
    cdef double unused[1]
    cdef double vt[15 * 15]
    cdef double work[LWORK]
    cython_lapack.dgesvd(&jobu, &jobvt, <int*> &k, <int*> &k, u, &ld, sigma,
                         unused, &ld, vt, &ld, work, &lwork, &info)
    for i in range(k):
        for j in range(k):
            v[i + j * 15] = vt[j + i * 15]
    return info

###############################################################################
# dloess Fortran routines (loessf.f)
###############################################################################

cdef void ehg126(const int d, const int n, const int vc, const double* x,
                 double* v, const int nvmax) noexcept nogil:
    # Fill in the vertices of the bounding box of x
    cdef int i, j, k
    cdef double machin, alpha, beta, mu, t
    machin = DBL_MAX
    # Lower left, upper right
    for k in range(1, d + 1):
        alpha = machin
        beta = -machin
        for i in range(1, n + 1):
            t = x[(i - 1) + (k - 1) * n]
            alpha = min(alpha, t)
            beta = max(beta, t)
        # Expand the box a little
        mu = 0.005 * max(beta - alpha,
                         1e-10 * max(abs(alpha), abs(beta)) + 1e-30)
        alpha = alpha - mu
        beta = beta + mu
        v[(k - 1) * nvmax] = alpha
        v[(vc - 1) + (k - 1) * nvmax] = beta
    # Remaining vertices
    for i in range(2, vc):
        j = i - 1
        for k in range(1, d + 1):
            v[(i - 1) + (k - 1) * nvmax] = \
                v[(j % 2) * (vc - 1) + (k - 1) * nvmax]
            j = j / 2


cdef void ehg125(const int p, int* nv, double* v, int* vhit, const int nvmax,
                 const int d, const int k, const double t, const int r,
                 const int s, const int* f, int* l, int* u) noexcept nogil:
    # Add the vertices created by splitting cell p at x_k = t; f, l and u
    # are the vertex lists of the cell and of its two children, each
    # dimensioned (r, 0:1, s)
    cdef int h, i, i3, j, m, mm
    cdef bint match
    h = nv[0]
    for i in range(1, r + 1):
        for j in range(1, s + 1):
            h = h + 1
            for i3 in range(1, d + 1):
                v[(h - 1) + (i3 - 1) * nvmax] = \
                    v[(f[(i - 1) + (j - 1) * 2 * r] - 1) + (i3 - 1) * nvmax]
            v[(h - 1) + (k - 1) * nvmax] = t
            # Check for redundant vertex
            match = False
            m = 1
            while not match and m <= nv[0]:
                match = v[m - 1] == v[h - 1]
                mm = 2
                while match and mm <= d:
                    match = v[(m - 1) + (mm - 1) * nvmax] == \
                        v[(h - 1) + (mm - 1) * nvmax]
                    mm = mm + 1
                m = m + 1
            m = m - 1
            if match:
                h = h - 1
            else:
                m = h
                if vhit[0] >= 0:
                    vhit[m - 1] = p
            l[(i - 1) + (j - 1) * 2 * r] = f[(i - 1) + (j - 1) * 2 * r]
            l[(i - 1) + r + (j - 1) * 2 * r] = m
            u[(i - 1) + (j - 1) * 2 * r] = m
            u[(i - 1) + r + (j - 1) * 2 * r] = \
                f[(i - 1) + r + (j - 1) * 2 * r]
    nv[0] = h
    if not nv[0] <= nvmax:
        ehg182(180)


cdef void ehg106(const int il, const int ir, const int k, const int nk,
                 const double* p, int* pi, const int n) noexcept nogil:
    # Partial sort of p(1, il:ir) (Floyd and Rivest, CACM Mar '75, Algorithm
    # 489), returning the sort indices pi only, such that p(1, pi(k)) is the
    # k-th smallest element
    cdef double t
    cdef int i, ii, j, l, r
    l = il
    r = ir
    while l < r:
        # To avoid recursion, sophisticated partition deleted; partition
        # x[l..r] about t
        t = p[(pi[k - 1] - 1) * nk]
        i = l
        j = r
        ii = pi[l - 1]
        pi[l - 1] = pi[k - 1]
        pi[k - 1] = ii
        if t < p[(pi[r - 1] - 1) * nk]:
            ii = pi[l - 1]
            pi[l - 1] = pi[r - 1]
            pi[r - 1] = ii
        while i < j:
            ii = pi[i - 1]
            pi[i - 1] = pi[j - 1]
            pi[j - 1] = ii
            i = i + 1
            j = j - 1
            while p[(pi[i - 1] - 1) * nk] < t:
                i = i + 1
            while t < p[(pi[j - 1] - 1) * nk]:
                j = j - 1
        if p[(pi[l - 1] - 1) * nk] == t:
            ii = pi[l - 1]
            pi[l - 1] = pi[j - 1]
            pi[j - 1] = ii
        else:
            j = j + 1
            ii = pi[r - 1]
            pi[r - 1] = pi[j - 1]
            pi[j - 1] = ii
        if j <= k:
            l = j + 1
        if k <= j:
            r = j - 1


cdef void ehg127(const double* q, const int n, const int d, const int nf,
                 const double f, const double* x, int* psi, const double* y,
                 const double* rw, int* k, double* dist, double* eta,
                 double* b, const int od, double* w, double* rcond, int* sing,
                 double* sigma, double* u, double* e, double* dgamma,
                 double* qraux, double* tol, const int dd, const int tdeg,
                 const int* cdeg, double* s) noexcept nogil:
    # Fit the local regression at q: find the nf nearest neighbors, compute
    # the tricube weights, and solve the weighted least-squares problem via
    # QR and SVD. `qraux` receives the QR decomposition's Householder scalars,
    # `u` and `e` the left and right singular vectors of R (the latter scaled
    # to undo the column equilibration), and `sigma` its singular values. The
    # neighborhood kernel is always tricube (kernel = 1) in dloess, so the
    # original's unused boxcar branch (kernel = 2) is omitted.
    cdef int column, i, i3, i9, info, inorm2, j, jj
    cdef double machep, i2, i4, i5, i6, i7, i8, i10, rho, scal, tmp, tmp3, \
        sqrt_rho
    cdef double colnor[15]
    machep = DBL_EPSILON

    # Sort by distance
    for i3 in range(1, n + 1):
        dist[i3 - 1] = 0
    for j in range(1, dd + 1):
        i4 = q[j - 1]
        for i3 in range(1, n + 1):
            tmp = x[(i3 - 1) + (j - 1) * n] - i4
            dist[i3 - 1] = dist[i3 - 1] + tmp * tmp
    ehg106(1, n, nf, 1, dist, psi, n)
    rho = dist[psi[nf - 1] - 1] * max(1.0, f)
    if rho <= 0:
        ehg182(120)

    # Compute neighborhood weights
    for i3 in range(1, nf + 1):
        w[i3 - 1] = sqrt(dist[psi[i3 - 1] - 1] / rho)
    for i3 in range(1, nf + 1):
        tmp = w[i3 - 1]
        tmp3 = 1 - tmp * tmp * tmp
        w[i3 - 1] = sqrt(rw[psi[i3 - 1] - 1] * (tmp3 * tmp3 * tmp3))
    if abs(w[idamax(nf, w, 1) - 1]) == 0:
        ehg184("at ", q, dd, 1)
        ehg184("radius ", &rho, 1, 1)
        ehg182(121)

    # Fill design matrix
    column = 1
    for i3 in range(1, nf + 1):
        b[(i3 - 1) + (column - 1) * nf] = w[i3 - 1]
    if tdeg >= 1:
        for j in range(1, d + 1):
            if cdeg[j - 1] >= 1:
                column = column + 1
                i5 = q[j - 1]
                for i3 in range(1, nf + 1):
                    b[(i3 - 1) + (column - 1) * nf] = w[i3 - 1] * (
                        x[(psi[i3 - 1] - 1) + (j - 1) * n] - i5)
    if tdeg >= 2:
        for j in range(1, d + 1):
            if cdeg[j - 1] >= 1:
                if cdeg[j - 1] >= 2:
                    column = column + 1
                    i6 = q[j - 1]
                    for i3 in range(1, nf + 1):
                        tmp = x[(psi[i3 - 1] - 1) + (j - 1) * n] - i6
                        b[(i3 - 1) + (column - 1) * nf] = \
                            w[i3 - 1] * (tmp * tmp)
                for jj in range(j + 1, d + 1):
                    if cdeg[jj - 1] >= 1:
                        column = column + 1
                        i7 = q[j - 1]
                        i8 = q[jj - 1]
                        for i3 in range(1, nf + 1):
                            b[(i3 - 1) + (column - 1) * nf] = w[i3 - 1] * (
                                x[(psi[i3 - 1] - 1) + (j - 1) * n] - i7) * (
                                x[(psi[i3 - 1] - 1) + (jj - 1) * n] - i8)
        k[0] = column
    for i3 in range(1, nf + 1):
        eta[i3 - 1] = w[i3 - 1] * y[psi[i3 - 1] - 1]

    # Equilibrate columns
    for j in range(1, k[0] + 1):
        scal = 0
        for inorm2 in range(1, nf + 1):
            tmp = b[(inorm2 - 1) + (j - 1) * nf]
            scal = scal + tmp * tmp
        scal = sqrt(scal)
        if 0 < scal:
            for i3 in range(1, nf + 1):
                b[(i3 - 1) + (j - 1) * nf] = b[(i3 - 1) + (j - 1) * nf] / scal
            colnor[j - 1] = scal
        else:
            colnor[j - 1] = 1

    # Singular value decomposition
    qr_decompose(b, nf, k[0], qraux)
    qr_multiply(True, b, nf, k[0], qraux, eta)
    for i9 in range(1, k[0] + 1):
        for i3 in range(1, k[0] + 1):
            u[(i3 - 1) + (i9 - 1) * 15] = 0
    for i in range(1, min(k[0], nf) + 1):
        for j in range(i, k[0] + 1):
            # When nf < k, rows past nf of R are zero (the original reads
            # past the end of b's columns instead)
            u[(i - 1) + (j - 1) * 15] = b[(i - 1) + (j - 1) * nf]
    info = svd(u, sigma, e, k[0])
    if not info == 0:
        ehg182(182)
    tol[0] = sigma[0] * (100 * machep)
    rcond[0] = min(rcond[0], sigma[k[0] - 1] / sigma[0])
    if sigma[k[0] - 1] <= tol[0]:
        sing[0] = sing[0] + 1
        if sing[0] == 1:
            ehg184("pseudoinverse used at", q, d, 1)
            sqrt_rho = sqrt(rho)
            ehg184("neighborhood radius", &sqrt_rho, 1, 1)
            ehg184("reciprocal condition number ", rcond, 1, 1)
        elif sing[0] == 2:
            ehg184("There are other near singularities as well.", &rho, 1,
                   1)

    # Compensate for equilibration
    for j in range(1, k[0] + 1):
        i10 = colnor[j - 1]
        for i3 in range(1, k[0] + 1):
            e[(j - 1) + (i3 - 1) * 15] = e[(j - 1) + (i3 - 1) * 15] / i10

    # Solve least squares problem
    for j in range(1, k[0] + 1):
        if tol[0] < sigma[j - 1]:
            i2 = ddot(k[0], &u[(j - 1) * 15], 1, eta, 1) / sigma[j - 1]
        else:
            i2 = 0.0
        dgamma[j - 1] = i2
    for j in range(0, od + 1):
        # Bug fix 2006-07-04 for k = 1, od > 1 (thanks btyner@gmail.com)
        if j < k[0]:
            s[j] = ddot(k[0], &e[j], 15, dgamma, 1)
        else:
            s[j] = 0.0


cdef void ehg131(const double* x, const double* y, const double* rw,
                 int* k, const int n, const int d, int* nc,
                 const int ncmax, const int vc, int* nv, const int nvmax,
                 const int nf, const double f, int* a, int* c, int* hi,
                 int* lo, int* pi, int* psi, double* v, int* vhit,
                 double* vval, double* xi, double* dist, double* eta,
                 double* b, const int ntol, double* fd, double* w,
                 double* rcond, int* sing, const int dd, const int tdeg,
                 const int* cdeg) noexcept nogil:
    cdef int i1, j, identi
    cdef double delta[8]
    if not d <= 8:
        ehg182(101)
        set_fatal_error(error_message)
        return

    # Build k-d tree
    ehg126(d, n, vc, x, v, nvmax)
    nv[0] = vc
    nc[0] = 1
    for j in range(1, vc + 1):
        c[(j - 1) + (nc[0] - 1) * vc] = j
        vhit[j - 1] = 0
    for i1 in range(1, d + 1):
        delta[i1 - 1] = v[(vc - 1) + (i1 - 1) * nvmax] - v[(i1 - 1) * nvmax]
    fd[0] = fd[0] * dnrm2(d, delta)
    for identi in range(1, n + 1):
        pi[identi - 1] = identi
    ehg124(1, n, d, n, nv, nc, ncmax, vc, x, pi, a, xi, lo, hi, c, v, vhit,
           nvmax, ntol, fd[0], dd)

    # Smooth
    ehg139(v, nvmax, nv[0], n, d, nf, f, x, psi, y, rw, k, dist,
           eta, b, d, w, rcond, sing, dd, tdeg, cdeg, vval)


cdef void ehg133(const int d, const int vc, const int nvmax, const int ncmax,
                 const int* a, const int* c, const int* hi, const int* lo,
                 const double* v, const double* vval, const double* xi,
                 const int m, const double* z, double* s) noexcept nogil:
    # Evaluate the interpolated surface at the m points z(m, d)
    cdef int i, i1
    cdef double delta[8]
    for i in range(1, m + 1):
        for i1 in range(1, d + 1):
            delta[i1 - 1] = z[(i - 1) + <Py_ssize_t> (i1 - 1) * m]
        s[i - 1] = ehg128(delta, d, ncmax, vc, a, xi, lo, hi, c, v, nvmax,
                          vval)
        if fatal:
            return


cdef inline void hermite(const double h, double* phi0, double* phi1,
                         double* psi0, double* psi1) noexcept nogil:
    # Hermite basis
    phi0[0] = (1 - h) * (1 - h) * (1 + 2 * h)
    phi1[0] = h * h * (3 - 2 * h)
    psi0[0] = h * ((1 - h) * (1 - h))
    psi1[0] = h * h * (h - 1)


# Maximum k-d tree depth for `ehg128`; the original's limit is 20, past which
# it reports an error and then overflows its stack buffer
cdef enum:
    MAX_DEPTH = 1024

cdef double ehg128(const double* z, const int d, const int ncmax, const int vc,
                   const int* a, const double* xi, const int* lo,
                   const int* hi, const int* c, const double* v,
                   const int nvmax, const double* vval) noexcept nogil:
    # Evaluate the k-d tree's blended cubic Hermite interpolant at z
    cdef bint i2, i3
    cdef int i, i1, i11, i12, ig, ii, j, lg, ll, m, nt, ur, side
    cdef int t[MAX_DEPTH]
    cdef double ge, gn, gs, gw, gpe, gpn, gps, gpw, h, phi0, phi1, psi0, \
        psi1, s, sew, sns, v0, v1, xibar
    cdef double g[9 * 256]
    cdef double g0[9]
    cdef double g1[9]

    # Locate enclosing cell
    nt = 1
    t[nt - 1] = 1
    j = 1
    while a[j - 1] != 0:
        nt = nt + 1
        if z[a[j - 1] - 1] <= xi[j - 1]:
            i1 = lo[j - 1]
        else:
            i1 = hi[j - 1]
        if nt > MAX_DEPTH:
            ehg182(181)
            set_fatal_error(error_message)
            return 0
        t[nt - 1] = i1
        if not nt < 20:
            ehg182(181)
        j = t[nt - 1]

    # Tensor
    for i12 in range(1, vc + 1):
        for i11 in range(0, d + 1):
            g[i11 + (i12 - 1) * 9] = \
                vval[i11 + (c[(i12 - 1) + (j - 1) * vc] - 1) * (d + 1)]
    lg = vc
    ll = c[(j - 1) * vc]
    ur = c[(vc - 1) + (j - 1) * vc]
    for i in range(d, 0, -1):
        h = (z[i - 1] - v[(ll - 1) + (i - 1) * nvmax]) / (
            v[(ur - 1) + (i - 1) * nvmax] - v[(ll - 1) + (i - 1) * nvmax])
        if h < -.001:
            ehg184("eval ", z, d, 1)
            ehg184("lowerlimit ", &v[ll - 1], d, nvmax)
        elif 1.001 < h:
            ehg184("eval ", z, d, 1)
            ehg184("upperlimit ", &v[ur - 1], d, nvmax)
        if -.001 <= h:
            i2 = h <= 1.001
        else:
            i2 = False
        if not i2:
            ehg182(122)
        lg = lg / 2
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        for ig in range(1, lg + 1):
            g[(ig - 1) * 9] = phi0 * g[(ig - 1) * 9] + \
                phi1 * g[(ig + lg - 1) * 9] + \
                (psi0 * g[i + (ig - 1) * 9] +
                 psi1 * g[i + (ig + lg - 1) * 9]) * (
                    v[(ur - 1) + (i - 1) * nvmax] -
                    v[(ll - 1) + (i - 1) * nvmax])
            for ii in range(1, i):
                g[ii + (ig - 1) * 9] = phi0 * g[ii + (ig - 1) * 9] + \
                    phi1 * g[ii + (ig + lg - 1) * 9]
    s = g[0]

    # Blending
    if d == 2:
        # ----- North -----
        v0 = v[ll - 1]
        v1 = v[ur - 1]
        for i11 in range(0, d + 1):
            g0[i11] = vval[i11 + (c[2 + (j - 1) * vc] - 1) * (d + 1)]
        for i11 in range(0, d + 1):
            g1[i11] = vval[i11 + (c[3 + (j - 1) * vc] - 1) * (d + 1)]
        xibar = v[(ur - 1) + nvmax]
        m = nt - 1
        while True:
            if m == 0:
                i3 = True
            elif a[t[m - 1] - 1] == 2:
                i3 = xi[t[m - 1] - 1] == xibar
            else:
                i3 = False
            if i3:
                break
            m = m - 1
        if m >= 1:
            m = hi[t[m - 1] - 1]
            while a[m - 1] != 0:
                if z[a[m - 1] - 1] <= xi[m - 1]:
                    m = lo[m - 1]
                else:
                    m = hi[m - 1]
            if v0 < v[c[(m - 1) * vc] - 1]:
                v0 = v[c[(m - 1) * vc] - 1]
                for i11 in range(0, d + 1):
                    g0[i11] = vval[i11 + (c[(m - 1) * vc] - 1) * (d + 1)]
            if v[c[1 + (m - 1) * vc] - 1] < v1:
                v1 = v[c[1 + (m - 1) * vc] - 1]
                for i11 in range(0, d + 1):
                    g1[i11] = vval[i11 + (c[1 + (m - 1) * vc] - 1) * (d + 1)]
        h = (z[0] - v0) / (v1 - v0)
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        gn = phi0 * g0[0] + phi1 * g1[0] + \
            (psi0 * g0[1] + psi1 * g1[1]) * (v1 - v0)
        gpn = phi0 * g0[2] + phi1 * g1[2]

        # ----- South -----
        v0 = v[ll - 1]
        v1 = v[ur - 1]
        for i11 in range(0, d + 1):
            g0[i11] = vval[i11 + (c[(j - 1) * vc] - 1) * (d + 1)]
        for i11 in range(0, d + 1):
            g1[i11] = vval[i11 + (c[1 + (j - 1) * vc] - 1) * (d + 1)]
        xibar = v[(ll - 1) + nvmax]
        m = nt - 1
        while True:
            if m == 0:
                i3 = True
            elif a[t[m - 1] - 1] == 2:
                i3 = xi[t[m - 1] - 1] == xibar
            else:
                i3 = False
            if i3:
                break
            m = m - 1
        if m >= 1:
            m = lo[t[m - 1] - 1]
            while a[m - 1] != 0:
                if z[a[m - 1] - 1] <= xi[m - 1]:
                    m = lo[m - 1]
                else:
                    m = hi[m - 1]
            if v0 < v[c[2 + (m - 1) * vc] - 1]:
                v0 = v[c[2 + (m - 1) * vc] - 1]
                for i11 in range(0, d + 1):
                    g0[i11] = vval[i11 + (c[2 + (m - 1) * vc] - 1) * (d + 1)]
            if v[c[3 + (m - 1) * vc] - 1] < v1:
                v1 = v[c[3 + (m - 1) * vc] - 1]
                for i11 in range(0, d + 1):
                    g1[i11] = vval[i11 + (c[3 + (m - 1) * vc] - 1) * (d + 1)]
        h = (z[0] - v0) / (v1 - v0)
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        gs = phi0 * g0[0] + phi1 * g1[0] + \
            (psi0 * g0[1] + psi1 * g1[1]) * (v1 - v0)
        gps = phi0 * g0[2] + phi1 * g1[2]

        # ----- East -----
        v0 = v[(ll - 1) + nvmax]
        v1 = v[(ur - 1) + nvmax]
        for i11 in range(0, d + 1):
            g0[i11] = vval[i11 + (c[1 + (j - 1) * vc] - 1) * (d + 1)]
        for i11 in range(0, d + 1):
            g1[i11] = vval[i11 + (c[3 + (j - 1) * vc] - 1) * (d + 1)]
        xibar = v[ur - 1]
        m = nt - 1
        while True:
            if m == 0:
                i3 = True
            elif a[t[m - 1] - 1] == 1:
                i3 = xi[t[m - 1] - 1] == xibar
            else:
                i3 = False
            if i3:
                break
            m = m - 1
        if m >= 1:
            m = hi[t[m - 1] - 1]
            while a[m - 1] != 0:
                if z[a[m - 1] - 1] <= xi[m - 1]:
                    m = lo[m - 1]
                else:
                    m = hi[m - 1]
            if v0 < v[(c[(m - 1) * vc] - 1) + nvmax]:
                v0 = v[(c[(m - 1) * vc] - 1) + nvmax]
                for i11 in range(0, d + 1):
                    g0[i11] = vval[i11 + (c[(m - 1) * vc] - 1) * (d + 1)]
            if v[(c[2 + (m - 1) * vc] - 1) + nvmax] < v1:
                v1 = v[(c[2 + (m - 1) * vc] - 1) + nvmax]
                for i11 in range(0, d + 1):
                    g1[i11] = vval[i11 + (c[2 + (m - 1) * vc] - 1) * (d + 1)]
        h = (z[1] - v0) / (v1 - v0)
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        ge = phi0 * g0[0] + phi1 * g1[0] + \
            (psi0 * g0[2] + psi1 * g1[2]) * (v1 - v0)
        gpe = phi0 * g0[1] + phi1 * g1[1]

        # ----- West -----
        v0 = v[(ll - 1) + nvmax]
        v1 = v[(ur - 1) + nvmax]
        for i11 in range(0, d + 1):
            g0[i11] = vval[i11 + (c[(j - 1) * vc] - 1) * (d + 1)]
        for i11 in range(0, d + 1):
            g1[i11] = vval[i11 + (c[2 + (j - 1) * vc] - 1) * (d + 1)]
        xibar = v[ll - 1]
        m = nt - 1
        while True:
            if m == 0:
                i3 = True
            elif a[t[m - 1] - 1] == 1:
                i3 = xi[t[m - 1] - 1] == xibar
            else:
                i3 = False
            if i3:
                break
            m = m - 1
        if m >= 1:
            m = lo[t[m - 1] - 1]
            while a[m - 1] != 0:
                if z[a[m - 1] - 1] <= xi[m - 1]:
                    m = lo[m - 1]
                else:
                    m = hi[m - 1]
            if v0 < v[(c[1 + (m - 1) * vc] - 1) + nvmax]:
                v0 = v[(c[1 + (m - 1) * vc] - 1) + nvmax]
                for i11 in range(0, d + 1):
                    g0[i11] = vval[i11 + (c[1 + (m - 1) * vc] - 1) * (d + 1)]
            if v[(c[3 + (m - 1) * vc] - 1) + nvmax] < v1:
                v1 = v[(c[3 + (m - 1) * vc] - 1) + nvmax]
                for i11 in range(0, d + 1):
                    g1[i11] = vval[i11 + (c[3 + (m - 1) * vc] - 1) * (d + 1)]
        h = (z[1] - v0) / (v1 - v0)
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        gw = phi0 * g0[0] + phi1 * g1[0] + \
            (psi0 * g0[2] + psi1 * g1[2]) * (v1 - v0)
        gpw = phi0 * g0[1] + phi1 * g1[1]

        # NS
        h = (z[1] - v[(ll - 1) + nvmax]) / (
            v[(ur - 1) + nvmax] - v[(ll - 1) + nvmax])
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        sns = phi0 * gs + phi1 * gn + (psi0 * gps + psi1 * gpn) * (
            v[(ur - 1) + nvmax] - v[(ll - 1) + nvmax])

        # EW
        h = (z[0] - v[ll - 1]) / (v[ur - 1] - v[ll - 1])
        hermite(h, &phi0, &phi1, &psi0, &psi1)
        sew = phi0 * gw + phi1 * ge + (psi0 * gpw + psi1 * gpe) * (
            v[ur - 1] - v[ll - 1])
        s = (sns + sew) - s
    return s


cdef void ehg139(const double* v, const int nvmax, const int nv, const int n,
                 const int d, const int nf, const double f, const double* x,
                 int* psi, const double* y, const double* rw, int* k,
                 double* dist, double* eta, double* b, const int od,
                 double* w, double* rcond, int* sing, const int dd,
                 const int tdeg, const int* cdeg, double* s) noexcept nogil:
    # Called from lowesb: fit at each vertex of the k-d tree
    cdef int identi, i5, l
    cdef double tol
    cdef double sigma[15]
    cdef double u[15 * 15]
    cdef double e[15 * 15]
    cdef double dgamma[15]
    cdef double q[8]
    cdef double qraux[15]

    if k[0] > nf - 1:
        ehg182(104)
    if k[0] > 15:
        ehg182(105)
        set_fatal_error(error_message)
        return
    for identi in range(1, n + 1):
        psi[identi - 1] = identi
    for l in range(1, nv + 1):
        for i5 in range(1, d + 1):
            q[i5 - 1] = v[(l - 1) + (i5 - 1) * nvmax]
        ehg127(q, n, d, nf, f, x, psi, y, rw, k, dist, eta, b, od, w, rcond,
               sing, sigma, u, e, dgamma, qraux, &tol, dd, tdeg, cdeg,
               &s[(l - 1) * (od + 1)])


cdef void lowesb(const double* xx, const double* yy, const double* ww,
                 int* iv, double* wv) noexcept nogil:
    # Build the k-d tree and fit at its vertices
    if not iv[27] != 173:
        ehg182(174)
    if iv[27] != 172:
        if not iv[27] == 171:
            ehg182(171)
    iv[27] = 173
    ehg131(xx, yy, ww, &iv[28], iv[2], iv[1], &iv[4], iv[16],
           iv[3], &iv[5], iv[13], iv[18], wv[0], &iv[iv[6] - 1],
           &iv[iv[7] - 1], &iv[iv[8] - 1], &iv[iv[9] - 1], &iv[iv[21] - 1],
           &iv[iv[26] - 1], &wv[iv[10] - 1], &iv[iv[22] - 1],
           &wv[iv[12] - 1], &wv[iv[11] - 1], &wv[iv[14] - 1],
           &wv[iv[15] - 1], &wv[iv[17] - 1], ifloor(iv[2] * wv[1]), &wv[2],
           &wv[iv[25] - 1], &wv[3], &iv[29], iv[32], iv[31],
           &iv[40])
    if fatal:
        return
    if iv[13] < iv[5] + <double> iv[3] / 2.0:
        ehg183("k-d tree limited by memory; nvmax=", &iv[13], 1, 1)
    elif iv[16] < iv[4] + 2:
        ehg183("k-d tree limited by memory. ncmax=", &iv[16], 1, 1)


cdef void lowesd(int* iv, const int liv, const int lv, double* v, const int d,
                 const int n, const double f, const int ideg, const int nf,
                 const int nvmax, const int setlf) noexcept nogil:
    # Initialize iv and v(1:4)
    cdef int bound, i, i1, i2, j, ncmax, vc
    i1 = 0
    iv[27] = 171
    iv[1] = d
    iv[2] = n
    vc = 1 << d
    iv[3] = vc
    if not 0 < f:
        ehg182(120)
    iv[18] = nf
    iv[19] = 1
    if ideg == 0:
        i1 = 1
    elif ideg == 1:
        i1 = d + 1
    elif ideg == 2:
        i1 = ((d + 2) * (d + 1)) / 2
    iv[28] = i1
    iv[20] = 1
    iv[13] = nvmax
    ncmax = nvmax
    iv[16] = ncmax
    iv[29] = 0
    iv[31] = ideg
    if not ideg >= 0:
        ehg182(195)
    if not ideg <= 2:
        ehg182(195)
    iv[32] = d
    for i2 in range(41, 50):
        iv[i2 - 1] = ideg
    iv[6] = 50
    iv[7] = iv[6] + ncmax
    iv[8] = iv[7] + vc * ncmax
    iv[9] = iv[8] + ncmax
    iv[21] = iv[9] + ncmax
    # Initialize permutation
    j = iv[21] - 1
    for i in range(1, n + 1):
        iv[j + i - 1] = i
    iv[22] = iv[21] + n
    iv[24] = iv[22] + nvmax
    if setlf != 0:
        iv[26] = iv[24] + nvmax * nf
    else:
        iv[26] = iv[24]
    bound = iv[26] + n
    if not bound - 1 <= liv:
        ehg182(102)
    iv[10] = 50
    iv[12] = iv[10] + nvmax * d
    iv[11] = iv[12] + (d + 1) * nvmax
    iv[14] = iv[11] + ncmax
    iv[15] = iv[14] + n
    iv[17] = iv[15] + nf
    iv[23] = iv[17] + iv[28] * nf
    iv[33] = iv[23] + (d + 1) * nvmax
    if setlf != 0:
        iv[25] = iv[33] + (d + 1) * nvmax * nf
    else:
        iv[25] = iv[33]
    bound = iv[25] + nf
    if not bound - 1 <= lv:
        ehg182(103)
    v[0] = f
    v[1] = 0.05
    v[2] = 0.0
    v[3] = 1.0


cdef void lowese(const int* iv, const double* wv, const int m,
                 const double* z, double* s) noexcept nogil:
    # Evaluate the interpolated surface at the m points z(m, d)
    if not iv[27] != 172:
        ehg182(172)
    if not iv[27] == 173:
        ehg182(173)
    ehg133(iv[1], iv[3], iv[13], iv[16], &iv[iv[6] - 1], &iv[iv[7] - 1],
           &iv[iv[8] - 1], &iv[iv[9] - 1], &wv[iv[10] - 1], &wv[iv[12] - 1],
           &wv[iv[11] - 1], m, z, s)


cdef void ehg124(const int ll, const int uu, const int d, const int n,
                 int* nv, int* nc, const int ncmax, const int vc,
                 const double* x, int* pi, int* a, double* xi, int* lo,
                 int* hi, int* c, double* v, int* vhit, const int nvmax,
                 const int fc, const double fd, const int dd) noexcept nogil:
    # Build the k-d tree
    cdef bint i1, i2, leaf
    cdef int i4, inorm2, k, l, m, p, u, upper, lower, check, offset
    cdef double diam
    cdef double diag[8]
    cdef double sigma[8]
    p = 1
    l = ll
    u = uu
    lo[p - 1] = l
    hi[p - 1] = u
    while p <= nc[0]:
        for i4 in range(1, dd + 1):
            diag[i4 - 1] = v[(c[(vc - 1) + (p - 1) * vc] - 1) +
                             (i4 - 1) * nvmax] - \
                v[(c[(p - 1) * vc] - 1) + (i4 - 1) * nvmax]
        diam = 0
        for inorm2 in range(1, dd + 1):
            diam = diam + diag[inorm2 - 1] * diag[inorm2 - 1]
        diam = sqrt(diam)
        if (u - l) + 1 <= fc:
            i1 = True
        else:
            i1 = diam <= fd
        if i1:
            leaf = True
        else:
            if ncmax < nc[0] + 2:
                i2 = True
            else:
                i2 = nvmax < nv[0] + <double> vc / 2.0
            leaf = i2
        if not leaf:
            ehg129(l, u, dd, x, pi, n, sigma)
            k = idamax(dd, sigma, 1)
            m = (l + u) / 2
            ehg106(l, u, m, 1, &x[(k - 1) * n], pi, n)

            # All ties go with hi son (bug fix from btyner@gmail.com
            # 2006-07-20)
            offset = 0
            while not (m + offset >= u or m + offset < l):
                if offset < 0:
                    lower = l
                    check = m + offset
                    upper = check
                else:
                    lower = m + offset + 1
                    check = lower
                    upper = u
                ehg106(lower, upper, check, 1, &x[(k - 1) * n], pi, n)
                if x[(pi[m + offset - 1] - 1) + (k - 1) * n] == \
                        x[(pi[m + offset] - 1) + (k - 1) * n]:
                    offset = -offset
                    if offset >= 0:
                        offset = offset + 1
                else:
                    m = m + offset
                    break

            if v[(c[(p - 1) * vc] - 1) + (k - 1) * nvmax] == \
                    x[(pi[m - 1] - 1) + (k - 1) * n]:
                leaf = True
            else:
                leaf = v[(c[(vc - 1) + (p - 1) * vc] - 1) +
                         (k - 1) * nvmax] == x[(pi[m - 1] - 1) + (k - 1) * n]
        if leaf:
            a[p - 1] = 0
        else:
            a[p - 1] = k
            xi[p - 1] = x[(pi[m - 1] - 1) + (k - 1) * n]
            # Left son
            nc[0] = nc[0] + 1
            lo[p - 1] = nc[0]
            lo[nc[0] - 1] = l
            hi[nc[0] - 1] = m
            # Right son
            nc[0] = nc[0] + 1
            hi[p - 1] = nc[0]
            lo[nc[0] - 1] = m + 1
            hi[nc[0] - 1] = u
            ehg125(p, nv, v, vhit, nvmax, d, k, xi[p - 1], 1 << (k - 1),
                   1 << (d - k), &c[(p - 1) * vc], &c[(lo[p - 1] - 1) * vc],
                   &c[(hi[p - 1] - 1) * vc])
        p = p + 1
        if p <= nc[0]:
            l = lo[p - 1]
            u = hi[p - 1]


cdef void ehg129(const int l, const int u, const int d, const double* x,
                 const int* pi, const int n, double* sigma) noexcept nogil:
    # Compute the range of each coordinate of x(pi(l:u), :)
    cdef int i, k
    cdef double machin, alpha, beta, t
    machin = DBL_MAX
    for k in range(1, d + 1):
        alpha = machin
        beta = -machin
        for i in range(l, u + 1):
            t = x[(pi[i - 1] - 1) + (k - 1) * n]
            alpha = min(alpha, x[(pi[i - 1] - 1) + (k - 1) * n])
            beta = max(beta, t)
        sigma[k - 1] = beta - alpha


###############################################################################
# dloess C driver routines (loessc.c)
###############################################################################

# The original keeps the Fortran workspace (`iv`, `v`, `liv`, `lv`, `tau`) in
# static globals; this port passes it around explicitly
cdef struct Workspace:
    int* iv
    double* v
    int liv
    int lv
    int tau


cdef void loess_free(Workspace* ws) noexcept nogil:
    free(ws.v)
    free(ws.iv)
    ws.v = NULL
    ws.iv = NULL


cdef bint loess_workspace(Workspace* ws, const int d, const int n,
                          const double span, const int degree,
                          const int nonparametric, const int* drop_square,
                          const int sum_drop_sqr,
                          const int setLf) noexcept nogil:
    # Set tau, lv and liv, and allocate and initialize iv and v. Returns
    # whether it succeeded.
    cdef int D, N, tau0, nvmax, nf, i
    cdef double dlv, dliv
    ws.iv = NULL
    ws.v = NULL
    D = d
    N = n
    nvmax = max(200, N)
    nf = min(N, <int> floor(N * span + 1e-5))
    if nf <= 0:
        set_fatal_error("span is too small")
        return False
    tau0 = ((D + 2) * (D + 1) / 2) if degree > 1 else (D + 1)
    ws.tau = tau0 - sum_drop_sqr
    dlv = 50 + (3 * D + 3) * nvmax + N + (tau0 + 2) * nf
    dliv = 50 + (pow(2.0, <double> D) + 4.0) * nvmax + 2.0 * N
    if setLf:
        dlv = dlv + (D + 1.0) * nf * <double> nvmax
        dliv = dliv + nf * <double> nvmax
    if dlv < INT_MAX and dliv < INT_MAX:
        ws.lv = <int> dlv
        ws.liv = <int> dliv
    else:
        set_fatal_error("workspace required is too large")
        return False
    ws.iv = <int*> calloc(ws.liv, sizeof(int))
    ws.v = <double*> calloc(ws.lv, sizeof(double))
    if ws.iv == NULL or ws.v == NULL:
        loess_free(ws)
        set_fatal_error("out of memory")
        return False
    lowesd(ws.iv, ws.liv, ws.lv, ws.v, d, n, span, degree, nf, nvmax, setLf)
    ws.iv[32] = nonparametric
    for i in range(D):
        ws.iv[i + 40] = drop_square[i]
    return True


def loess(const double[::1] x, const double[::1] y, const double span=0.75):
    """
    Fit a 1D degree-2 Gaussian LOESS model with interpolated surface and
    return the fitted values at `x`.
    """
    cdef int n = x.shape[0], drop_square = 2
    cdef np.npy_intp dim = n
    cdef vector[double] weights_buffer
    cdef const double[::1] weights
    cdef np.ndarray fitted
    cdef double[::1] fitted_view
    cdef Workspace ws

    # fitted = np.zeros(dim, dtype=np.float64)
    fitted = np.PyArray_ZEROS(1, &dim, np.NPY_DOUBLE, 0)
    fitted_view = fitted

    reset_error()
    if loess_workspace(&ws, 1, n, span, 2, 1, &drop_square, 0, 0):
        weights_buffer.assign(n, 1)
        weights = <double[:n]> weights_buffer.data()
        ws.v[1] = span * 0.2
        lowesb(&x[0], &y[0], &weights[0], ws.iv, ws.v)
        if not fatal:
            lowese(ws.iv, ws.v, n, &x[0], &fitted_view[0])
        loess_free(&ws)
    if error_status:
        raise ValueError(<bytes> error_message)
    return fitted
