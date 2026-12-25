# SIMD helpers for kmeans/knn

from cython.parallel cimport parallel, threadid
from libc.float cimport FLT_MAX
from libc.limits cimport UINT_MAX
from libc.math cimport nearbyintf
from libc.string cimport memset
from libcpp.vector cimport vector
from .cyutils cimport abs, count_trailing_zeros, max_heap_replace_top
from .numa cimport uninitialized_vector
from .types cimport unsigned_


# Minimal 16-lane SIMD primitives and a templated batch panel kernel that
# compile cleanly across x86_64_v4 (AVX-512 VNNI), x86_64_v3 (AVX2), ARM64 with
# i8mm or dotprod (Apple Silicon / server CPUs with SVE), and FP32 fallback
cdef extern from * nogil:
    """
    #include <cstring>

    #if defined(__AVX512BW__) && defined(__AVX512VNNI__)
    #include <immintrin.h>
    #define HAS_INT8_SIMD 1
    #define IS_AVX512 1
    #define SIMD_B_MAX 127
    #define SIMD_B_OFF 128
    typedef __m512i vec16i;
    typedef __m512 vec16f;
    static inline vec16i v16_zero() { return _mm512_setzero_si512(); }
    static inline vec16i v16_load_u8(const unsigned char* p) {
        return _mm512_loadu_si512((const void*)p);
    }
    static inline vec16i v16_madd(vec16i acc, vec16i bv,
                                  const signed char* q) {
        int w; std::memcpy(&w, q, 4);
        return _mm512_dpbusd_epi32(acc, bv, _mm512_set1_epi32(w));
    }
    static inline vec16f v16_score(vec16i dots, int qsum, float qs,
                                   const float* scales, const float* norms) {
        return _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(
                _mm512_sub_epi32(dots, _mm512_set1_epi32(qsum))),
            _mm512_mul_ps(_mm512_loadu_ps(scales), _mm512_set1_ps(qs)),
            _mm512_loadu_ps(norms));
    }
    static inline unsigned v16_lt_mask(vec16f d, float thresh) {
        return (unsigned)_mm512_cmp_ps_mask(
            d, _mm512_set1_ps(thresh), _CMP_LT_OQ);
    }
    static inline void v16_store_f32(float* out, vec16f d) {
        _mm512_storeu_ps(out, d);
    }

    #elif defined(__AVX2__)
    #include <immintrin.h>
    #define HAS_INT8_SIMD 1
    #define IS_AVX512 0
    #define SIMD_B_MAX 63
    #define SIMD_B_OFF 64
    struct vec16i { __m256i lo, hi; };
    struct vec16f { __m256 lo, hi; };
    static inline vec16i v16_zero() {
        return {_mm256_setzero_si256(), _mm256_setzero_si256()};
    }
    static inline vec16i v16_load_u8(const unsigned char* p) {
        return {_mm256_loadu_si256((const __m256i*)p),
                _mm256_loadu_si256((const __m256i*)(p + 32))};
    }
    static inline vec16i v16_madd(vec16i acc, vec16i bv,
                                  const signed char* q) {
        int w; std::memcpy(&w, q, 4);
        __m256i qv = _mm256_set1_epi32(w), ones = _mm256_set1_epi16(1);
        return {
            _mm256_add_epi32(acc.lo, _mm256_madd_epi16(
                _mm256_maddubs_epi16(bv.lo, qv), ones)),
            _mm256_add_epi32(acc.hi, _mm256_madd_epi16(
                _mm256_maddubs_epi16(bv.hi, qv), ones))};
    }
    static inline vec16f v16_score(vec16i dots, int qsum, float qs,
                                   const float* scales, const float* norms) {
        __m256i sv = _mm256_set1_epi32(qsum);
        __m256 qsv = _mm256_set1_ps(qs);
        __m256 a0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(dots.lo, sv));
        __m256 a1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(dots.hi, sv));
        __m256 b0 = _mm256_mul_ps(_mm256_loadu_ps(scales), qsv);
        __m256 b1 = _mm256_mul_ps(_mm256_loadu_ps(scales + 8), qsv);
    #if defined(__FMA__) || defined(_MSC_VER)
        return {_mm256_fmadd_ps(a0, b0, _mm256_loadu_ps(norms)),
                _mm256_fmadd_ps(a1, b1, _mm256_loadu_ps(norms + 8))};
    #else
        return {_mm256_add_ps(_mm256_mul_ps(a0, b0), _mm256_loadu_ps(norms)),
                _mm256_add_ps(_mm256_mul_ps(a1, b1),
                              _mm256_loadu_ps(norms + 8))};
    #endif
    }
    static inline unsigned v16_lt_mask(vec16f d, float thresh) {
        __m256 tv = _mm256_set1_ps(thresh);
        return (unsigned)_mm256_movemask_ps(
            _mm256_cmp_ps(d.lo, tv, _CMP_LT_OQ)) |
            ((unsigned)_mm256_movemask_ps(
                _mm256_cmp_ps(d.hi, tv, _CMP_LT_OQ)) << 8);
    }
    static inline void v16_store_f32(float* out, vec16f d) {
        _mm256_storeu_ps(out, d.lo);
        _mm256_storeu_ps(out + 8, d.hi);
    }

    #elif defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
    #include <arm_neon.h>
    #define HAS_INT8_SIMD 1
    #define IS_AVX512 0
    #define SIMD_B_MAX 127
    #define SIMD_B_OFF 0
    struct vec16i { int32x4_t v[4]; };
    struct vec16f { float32x4_t v[4]; };
    #if !defined(__ARM_FEATURE_MATMUL_INT8)
    static inline vec16i v16_zero() {
        int32x4_t z = vdupq_n_s32(0);
        return {{z, z, z, z}};
    }
    static inline vec16i v16_load_u8(const unsigned char* p) {
        const signed char* s = (const signed char*)p;
        return {{vreinterpretq_s32_s8(vld1q_s8(s)),
                 vreinterpretq_s32_s8(vld1q_s8(s + 16)),
                 vreinterpretq_s32_s8(vld1q_s8(s + 32)),
                 vreinterpretq_s32_s8(vld1q_s8(s + 48))}};
    }
    static inline vec16i v16_madd(vec16i acc, vec16i bv,
                                  const signed char* q) {
        int w; std::memcpy(&w, q, 4);
        int8x16_t qv = vreinterpretq_s8_s32(vdupq_n_s32(w));
        return {{vdotq_s32(acc.v[0], vreinterpretq_s8_s32(bv.v[0]), qv),
                 vdotq_s32(acc.v[1], vreinterpretq_s8_s32(bv.v[1]), qv),
                 vdotq_s32(acc.v[2], vreinterpretq_s8_s32(bv.v[2]), qv),
                 vdotq_s32(acc.v[3], vreinterpretq_s8_s32(bv.v[3]), qv)}};
    }
    #endif
    static inline vec16f v16_score(vec16i dots, int qsum, float qs,
                                   const float* scales, const float* norms) {
        (void)qsum;
        float32x4_t qsv = vdupq_n_f32(qs);
        vec16f d;
        for (int i = 0; i < 4; ++i)
            d.v[i] = vfmaq_f32(vld1q_f32(norms + i * 4),
                               vcvtq_f32_s32(dots.v[i]),
                               vmulq_f32(vld1q_f32(scales + i * 4), qsv));
        return d;
    }
    // Get 16 bytes, each with bit `lane % 8` set if `d[lane] < thresh`
    static inline uint8x16_t v16_lt_bytes(vec16f d, float thresh) {
        static const unsigned char bits[16] = {
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        float32x4_t tv = vdupq_n_f32(thresh);
        uint16x8_t lt[2];
        for (int i = 0; i < 2; ++i)
            lt[i] = vuzp1q_u16(
                vreinterpretq_u16_u32(vcltq_f32(d.v[i * 2], tv)),
                vreinterpretq_u16_u32(vcltq_f32(d.v[i * 2 + 1], tv)));
        return vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(lt[0]),
                                  vreinterpretq_u8_u16(lt[1])),
                        vld1q_u8(bits));
    }
    static inline void v16_store_f32(float* out, vec16f d) {
        for (int i = 0; i < 4; ++i) vst1q_f32(out + i * 4, d.v[i]);
    }

    #else
    #define HAS_INT8_SIMD 0
    #define IS_AVX512 0
    #define SIMD_B_MAX 63
    #define SIMD_B_OFF 64
    struct vec16i { int _; };
    struct vec16f { int _; };
    static inline vec16i v16_zero() { return {0}; }
    static inline vec16i v16_load_u8(const unsigned char*) { return {0}; }
    static inline vec16i v16_madd(vec16i, vec16i, const signed char*) {
        return {0};
    }
    static inline vec16f v16_score(vec16i, int, float, const float*,
                                   const float*) { return {0}; }
    static inline unsigned v16_lt_mask(vec16f, float) { return 0; }
    static inline void v16_store_f32(float*, vec16f) {}
    #endif

    // The number of consecutive dimensions of each lane stored next to
    // each other in a panel: 8 for ARM's `smmla` instruction (i8mm), else 4
    #if defined(__ARM_FEATURE_MATMUL_INT8)
    #define SIMD_GROUP 8
    #else
    #define SIMD_GROUP 4
    #endif
    static inline unsigned simd_panel_offset(unsigned lane, unsigned k) {
        return k / SIMD_GROUP * SIMD_GROUP * 16 + lane * SIMD_GROUP +
            k % SIMD_GROUP;
    }
    static inline unsigned simd_num_quads(unsigned num_dimensions) {
        return (num_dimensions + SIMD_GROUP - 1) / SIMD_GROUP *
            (SIMD_GROUP / 4);
    }
    static inline int has_int8_simd() { return HAS_INT8_SIMD; }
    static inline int is_avx512() { return IS_AVX512; }
    static inline int simd_b_max() { return SIMD_B_MAX; }
    static inline int simd_b_off() { return SIMD_B_OFF; }

    // Dot products of `B` queries with a panel's 16 lanes
    template<int B>
    static inline void v16_dots(
            const unsigned char* panel, const signed char* queries,
            unsigned padded_dims, unsigned num_quads, vec16i* acc) {
    #if defined(__ARM_FEATURE_MATMUL_INT8)
        // Each `smmla` multiplies 8 dimensions of 2 queries by 2 lanes
        constexpr int P = (B + 1) / 2;
        int32x4_t pairs[P][8];
        for (int p = 0; p < P; ++p)
            for (int i = 0; i < 8; ++i) pairs[p][i] = vdupq_n_s32(0);
        for (unsigned q = 0; q < num_quads; q += 2) {
            int8x16_t qv[P];
            for (int p = 0; p < P; ++p) {
                const signed char* query = queries +
                    (unsigned long long)p * 2 * padded_dims +
                    (unsigned long long)q * 4;
                qv[p] = vcombine_s8(vld1_s8(query), vld1_s8(
                    p * 2 + 1 < B ? query + padded_dims : query));
            }
            for (int i = 0; i < 8; ++i) {
                int8x16_t bv = vld1q_s8((const signed char*)panel +
                    (unsigned long long)q * 64 + i * 16);
                for (int p = 0; p < P; ++p)
                    pairs[p][i] = vmmlaq_s32(pairs[p][i], qv[p], bv);
            }
        }
        for (int r = 0; r < B; ++r)
            for (int i = 0; i < 4; ++i) {
                int64x2_t lo = vreinterpretq_s64_s32(pairs[r / 2][i * 2]);
                int64x2_t hi = vreinterpretq_s64_s32(pairs[r / 2][i * 2 + 1]);
                acc[r].v[i] = vreinterpretq_s32_s64(
                    r % 2 ? vzip2q_s64(lo, hi) : vzip1q_s64(lo, hi));
            }
    #else
        for (int r = 0; r < B; ++r) acc[r] = v16_zero();
        for (unsigned q = 0; q < num_quads; ++q) {
            vec16i bv = v16_load_u8(panel + (unsigned long long)q * 64);
            for (int r = 0; r < B; ++r)
                acc[r] = v16_madd(
                    acc[r], bv,
                    queries + (unsigned long long)r * padded_dims +
                    (unsigned long long)q * 4);
        }
    #endif
    }

    // Set bit `lane` of `masks[r]` if `dist[r][lane] < thresholds[r]`; return
    // non-zero if any bits are set
    template<int B>
    static inline unsigned v16_lt_masks(
            const vec16f* dist, const float* thresholds, unsigned* masks) {
        unsigned any_hit = 0;
    #if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
        // Horizontal operations are slow, so do 4 queries at once
        for (int start = 0; start < B; start += 4) {
            uint8x16_t lt[4];
            for (int r = 0; r < 4; ++r)
                lt[r] = start + r < B ? v16_lt_bytes(
                    dist[start + r], thresholds[start + r]) : vdupq_n_u8(0);
            uint8x16_t packed = vpaddq_u8(vpaddq_u8(lt[0], lt[1]),
                                          vpaddq_u8(lt[2], lt[3]));
            unsigned long long bits = vgetq_lane_u64(
                vreinterpretq_u64_u8(vpaddq_u8(packed, packed)), 0);
            for (int r = start; r < B && r < start + 4; ++r)
                masks[r] = (bits >> ((r - start) * 16)) & 0xffff;
            any_hit |= bits != 0;
        }
    #else
        for (int r = 0; r < B; ++r) {
            masks[r] = v16_lt_mask(dist[r], thresholds[r]);
            any_hit |= masks[r];
        }
    #endif
        return any_hit;
    }

    template<int B>
    static inline unsigned v16_panel_batch(
            const unsigned char* panel, const float* scales,
            const float* norms, const signed char* queries,
            unsigned padded_dims, unsigned num_quads, const int* qsums,
            const float* qscales, const float* thresholds,
            unsigned* masks_out, float* dists_out) {
        vec16i acc[B];
        v16_dots<B>(panel, queries, padded_dims, num_quads, acc);
        vec16f dist[B];
        unsigned masks[B];
        for (int r = 0; r < B; ++r)
            dist[r] = v16_score(acc[r], qsums[r], qscales[r], scales, norms);
        unsigned any_hit = v16_lt_masks<B>(dist, thresholds, masks);
    #if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(any_hit != 0, 0)) {
    #else
        if (any_hit != 0) {
    #endif
            for (int r = 0; r < B; ++r) {
                masks_out[r] = masks[r];
                if (masks[r]) v16_store_f32(dists_out + r * 16, dist[r]);
            }
        }
        return any_hit;
    }
    #define v16_panel_8 v16_panel_batch<8>
    #define v16_panel_4 v16_panel_batch<4>
    #define v16_panel_1 v16_panel_batch<1>
    """
    int has_int8_simd()
    int is_avx512()
    int simd_b_max()
    int simd_b_off()
    unsigned simd_num_quads(unsigned num_dimensions)
    unsigned simd_panel_offset(unsigned lane, unsigned k)
    unsigned v16_panel_8(const unsigned char* panel, const float* scales,
                         const float* norms, const signed char* queries,
                         unsigned padded_dims, unsigned num_quads,
                         const int* qsums, const float* qscales,
                         const float* thresholds, unsigned* masks_out,
                         float* dists_out)
    unsigned v16_panel_4(const unsigned char* panel, const float* scales,
                         const float* norms, const signed char* queries,
                         unsigned padded_dims, unsigned num_quads,
                         const int* qsums, const float* qscales,
                         const float* thresholds, unsigned* masks_out,
                         float* dists_out)
    unsigned v16_panel_1(const unsigned char* panel, const float* scales,
                         const float* norms, const signed char* queries,
                         unsigned padded_dims, unsigned num_quads,
                         const int* qsums, const float* qscales,
                         const float* thresholds, unsigned* masks_out,
                         float* dists_out)


cdef inline void pack_block_16(const float* data,
                               const float* centroid,
                               const unsigned long long row_start,
                               const unsigned num_valid,
                               const unsigned num_dimensions,
                               const unsigned num_quads,
                               unsigned char* panel_output,
                               float* panel_scales,
                               float* panel_norms) noexcept nogil:
    # Quantize up to 16 vectors (or residuals `data[row] - centroid` when
    # `centroid != NULL`) into 8-bit integers interleaved as `[num_quads, 16,
    # 4]`. Invalid padding lanes get `scale = 0, norm = FLT_MAX` so they never
    # trigger a threshold hit during `scan_panels_topk()`.
    cdef unsigned lane, k
    cdef float value, abs_value, squared_norm, max_abs, inv_scale
    cdef float max_quantized = <float> simd_b_max()
    cdef int quantized, quantized_offset = simd_b_off()
    cdef const float* row

    memset(panel_output, 0, <unsigned long long> num_quads * 64)
    for lane in range(16):
        if lane >= num_valid:
            panel_scales[lane] = <float> 0
            panel_norms[lane] = FLT_MAX
            continue
        row = data + (row_start + lane) * num_dimensions
        squared_norm = <float> 0
        max_abs = <float> 0
        for k in range(num_dimensions):
            value = row[k] - centroid[k] if centroid != NULL else row[k]
            squared_norm = squared_norm + value * value
            abs_value = abs(value)
            if abs_value > max_abs:
                max_abs = abs_value
        panel_norms[lane] = squared_norm
        if max_abs == <float> 0:
            panel_scales[lane] = <float> 0
            continue
        inv_scale = max_quantized / max_abs
        panel_scales[lane] = max_abs / max_quantized
        for k in range(num_dimensions):
            value = (row[k] - centroid[k] if centroid != NULL else row[k]) * \
                inv_scale
            value = min(max(value, -max_quantized), max_quantized)
            quantized = <int> nearbyintf(value)
            panel_output[simd_panel_offset(lane, k)] = \
                <unsigned char>(quantized + quantized_offset)


cdef inline float quantize_query(const float* query,
                                 const float* centroid,
                                 const unsigned num_dimensions,
                                 const unsigned padded_dimensions,
                                 signed char* quantized_output,
                                 float& scale,
                                 int& query_sum) noexcept nogil:
    # Quantize a single query vector (or residual `query - centroid`) into
    # signed 8-bit integers in [-127, 127], storing its scale `max_abs / 127`
    # and `quantized_offset * sum(q)` to undo the x86 unsigned shift in one
    # subtraction. Returns its squared norm `||v||²`.
    cdef unsigned k
    cdef float value, abs_value, squared_norm = <float> 0, \
        max_abs = <float> 0, inv_scale
    cdef int quantized, sum_quantized = 0, quantized_offset = simd_b_off()

    for k in range(num_dimensions):
        value = query[k] - centroid[k] if centroid != NULL else query[k]
        squared_norm += value * value
        abs_value = abs(value)
        if abs_value > max_abs:
            max_abs = abs_value
    if max_abs == <float> 0:
        memset(quantized_output, 0, padded_dimensions)
        scale = <float> 0
        query_sum = 0
        return squared_norm
    inv_scale = <float> 127 / max_abs
    scale = max_abs / <float> 127
    for k in range(num_dimensions):
        value = (query[k] - centroid[k] if centroid != NULL else query[k]) * \
            inv_scale
        value = min(max(value, <float> -127), <float> 127)
        quantized = <int> nearbyintf(value)
        quantized_output[k] = <signed char> quantized
        sum_quantized += quantized
    for k in range(num_dimensions, padded_dimensions):
        quantized_output[k] = 0
    query_sum = sum_quantized * quantized_offset
    return squared_norm


cdef inline void scan_panels_topk(const unsigned num_queries,
                                  const signed char* quantized_queries,
                                  const unsigned padded_dimensions,
                                  const float* query_scales,
                                  const float* query_norms,
                                  const int* query_sums,
                                  const unsigned* query_self_ids,
                                  const unsigned* query_heap_rows,
                                  unsigned* heap_indices,
                                  float* heap_distances,
                                  const unsigned heap_size,
                                  const unsigned char* panels,
                                  const float* panel_scales,
                                  const float* panel_norms,
                                  const unsigned base_id,
                                  const unsigned num_items,
                                  const unsigned num_quads) noexcept nogil:
    # 8-bit panel scanner shared by `kmeans()`, `knn()`, and
    # `label_transfer()`. Tiles over 32-panel slabs so packed data stays in
    # L1/L2 cache while batches of 8 (on AVX-512), 4, and 1 queries scan in
    # registers. Callers guarantee `num_queries > 0` and `num_items > 0`.
    cdef unsigned num_panels = (num_items + 15) >> 4
    cdef unsigned long long panel_bytes = <unsigned long long> num_quads * 64
    cdef unsigned long long heap_offsets[8]
    cdef float scaled_alphas[8]
    cdef float norms[8]
    cdef float thresholds[8]
    cdef float lane_distances[128]
    cdef int sums[8]
    cdef unsigned self_ids[8]
    cdef unsigned masks[8]
    cdef float dist
    cdef unsigned panel_start = 0, panel_end, panel_index, q, batch_size, r, \
        panel_base_id, any_hit, mask, lane, item_id
    cdef const unsigned char* panel
    cdef const signed char* batch_queries

    while panel_start < num_panels:
        panel_end = min(panel_start + 32, num_panels)
        q = 0
        while q < num_queries:
            batch_size = 8 if is_avx512() and q + 8 <= num_queries \
                else 4 if q + 4 <= num_queries else 1
            batch_queries = quantized_queries + \
                <unsigned long long> q * padded_dimensions
            for r in range(batch_size):
                scaled_alphas[r] = <float> -2 * query_scales[q + r]
                norms[r] = query_norms[q + r] if query_norms != NULL \
                    else <float> 0
                sums[r] = query_sums[q + r]
                self_ids[r] = query_self_ids[q + r] \
                    if query_self_ids != NULL else UINT_MAX
                heap_offsets[r] = (<unsigned long long> query_heap_rows[q + r]
                                   if query_heap_rows != NULL
                                   else <unsigned long long>(q + r)) * \
                    heap_size
                thresholds[r] = heap_distances[heap_offsets[r]] - norms[r]

            for panel_index in range(panel_start, panel_end):
                panel = panels + panel_index * panel_bytes
                if batch_size == 8:
                    any_hit = v16_panel_8(
                        panel,
                        panel_scales + <unsigned long long> panel_index * 16,
                        panel_norms + <unsigned long long> panel_index * 16,
                        batch_queries, padded_dimensions, num_quads, sums,
                        scaled_alphas, thresholds, masks, lane_distances)
                elif batch_size == 4:
                    any_hit = v16_panel_4(
                        panel,
                        panel_scales + <unsigned long long> panel_index * 16,
                        panel_norms + <unsigned long long> panel_index * 16,
                        batch_queries, padded_dimensions, num_quads, sums,
                        scaled_alphas, thresholds, masks, lane_distances)
                else:
                    any_hit = v16_panel_1(
                        panel,
                        panel_scales + <unsigned long long> panel_index * 16,
                        panel_norms + <unsigned long long> panel_index * 16,
                        batch_queries, padded_dimensions, num_quads, sums,
                        scaled_alphas, thresholds, masks, lane_distances)
                if any_hit != 0:
                    panel_base_id = base_id + panel_index * 16
                    for r in range(batch_size):
                        mask = masks[r]
                        while mask != 0:
                            lane = count_trailing_zeros(mask)
                            mask = mask & (mask - 1)
                            dist = lane_distances[r * 16 + lane]
                            if dist < thresholds[r]:
                                item_id = panel_base_id + lane
                                if item_id != self_ids[r]:
                                    max_heap_replace_top(
                                        heap_indices + heap_offsets[r],
                                        heap_distances + heap_offsets[r],
                                        item_id, norms[r] + dist, heap_size)
                                    thresholds[r] = \
                                        heap_distances[heap_offsets[r]] - \
                                        norms[r]
            q += batch_size
        panel_start = panel_end


cdef inline int counting_sort_labels(const unsigned[::1] labels,
                                     unsigned[::1] counts,
                                     unsigned[::1] offsets,
                                     unsigned[::1] sorted_order,
                                     const bint compute_order,
                                     const unsigned num_threads) \
        except -1 nogil:
    # Deterministic stable parallel counting sort of `labels[0..num_items-1]`
    # in `[0, num_clusters)`. Writes per-cluster counts, prefix offsets (length
    # `num_clusters + 1`), and sorted indices when `compute_order` is True.
    cdef unsigned long long i, start, end, num_items = labels.shape[0]
    cdef unsigned num_clusters = counts.shape[0], thread_index, cluster, \
        count, position, effective_threads = min(num_threads, num_items)
    cdef vector[uninitialized_vector[unsigned_]] thread_counts

    # Allocate outside the parallel region, since allocating inside it would
    # make every thread acquire the GIL at the start of the region
    thread_counts.resize(effective_threads)
    for thread_index in range(effective_threads):
        thread_counts[thread_index].resize(num_clusters)
    with parallel(num_threads=effective_threads):
        thread_index = threadid()
        memset(thread_counts[thread_index].data(), 0,
               <unsigned long long> num_clusters * sizeof(unsigned))
        start = (num_items * thread_index) / effective_threads
        end = (num_items * (thread_index + 1)) / effective_threads
        for i in range(start, end):
            thread_counts[thread_index][labels[i]] = \
                thread_counts[thread_index][labels[i]] + 1

    offsets[0] = 0
    for cluster in range(num_clusters):
        count = 0
        for thread_index in range(effective_threads):
            count = count + thread_counts[thread_index][cluster]
        counts[cluster] = count
        offsets[cluster + 1] = offsets[cluster] + count
        position = offsets[cluster]
        for thread_index in range(effective_threads):
            count = thread_counts[thread_index][cluster]
            thread_counts[thread_index][cluster] = position
            position += count

    if compute_order:
        with parallel(num_threads=effective_threads):
            thread_index = threadid()
            start = (num_items * thread_index) / effective_threads
            end = (num_items * (thread_index + 1)) / effective_threads
            for i in range(start, end):
                cluster = labels[i]
                position = thread_counts[thread_index][cluster]
                sorted_order[position] = i
                thread_counts[thread_index][cluster] = position + 1
    return 0
