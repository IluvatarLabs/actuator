/*
 * Actuator first-party reviewed C11 + SIMD + optional PCRE2 tokenizer kernel.
 *
 * Implements the canonical .atok v1 binary table ABI:
 *   - const int32_t ACTUATOR_REPLACED_COUNT = 1;
 *   - AtokCtx* atok_init(const uint8_t* table_bytes, size_t table_len, int32_t num_threads);
 *   - void     atok_free(AtokCtx* ctx);
 *   - int64_t  atok_encode_batch(AtokCtx* ctx, const uint8_t* text_buf,
 *                                const uint64_t* doc_offsets, int32_t num_docs,
 *                                int32_t add_special_tokens, int32_t* out_ids,
 *                                uint64_t* out_offsets, size_t out_capacity);
 *
 * Strictly adheres to Actuator's C11 static security allowlist:
 *   - Allowed standard/SIMD/PCRE2 headers ONLY.
 *   - Zero #pragma, zero __attribute__, zero inline asm, zero non-ABI externs,
 *     zero file/process/network I/O.
 *   - Read-only shared AtokCtx after atok_init; per-thread scratch & piece memo
 *     cache guarantee 0 TSan races and bit-exact multi-thread determinism.
 */

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef ATOK_HAVE_PCRE2
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#endif

const int32_t ACTUATOR_REPLACED_COUNT = 1;

typedef struct AtokCtx AtokCtx;

/* Format constants matching actuator/kernels/tokenizer_spec.py */
enum {
    ATOK_HEADER_LEN = 128,
    ATOK_VERSION_V1 = 1,

    ATOK_MODEL_BPE_BYTE_LEVEL = 1,
    ATOK_MODEL_BPE_METASPACE  = 2,
    ATOK_MODEL_UNIGRAM        = 3,

    ATOK_FLAG_BYTE_FALLBACK  = 1u << 0,
    ATOK_FLAG_FUSE_UNK       = 1u << 1,
    ATOK_FLAG_IGNORE_MERGES  = 1u << 2,
    ATOK_FLAG_HAS_NFC_TABLE  = 1u << 3,
    ATOK_FLAG_HAS_SCORES     = 1u << 4,
    ATOK_FLAG_REQUIRES_PCRE2 = 1u << 5,
    ATOK_FLAG_F64_SCORES     = 1u << 6,

    ATOK_TOK_NORMAL       = 0,
    ATOK_TOK_UNKNOWN      = 1,
    ATOK_TOK_CONTROL      = 2,
    ATOK_TOK_USER_DEFINED = 3,
    ATOK_TOK_UNUSED       = 4,
    ATOK_TOK_BYTE         = 5,
    ATOK_TOK_ADDED_ONLY   = 6,

    ATOK_NORM_NFC            = 1,
    ATOK_NORM_REPLACE_STRING = 2,
    ATOK_NORM_REPLACE_REGEX  = 3,
    ATOK_NORM_PREPEND        = 4,
    ATOK_NORM_STRIP          = 5,
    ATOK_NORM_BYTE_LEVEL     = 6,
    ATOK_NORM_PRECOMPILED    = 7,

    ATOK_PRETOK_SPLIT_REGEX      = 1,
    ATOK_PRETOK_SPLIT_STRING     = 2,
    ATOK_PRETOK_BYTE_LEVEL       = 3,
    ATOK_PRETOK_METASPACE        = 4,
    ATOK_PRETOK_WHITESPACE_SPLIT = 5,
    ATOK_PRETOK_DIGITS           = 6,

    ATOK_SPLIT_ISOLATED             = 0,
    ATOK_SPLIT_REMOVED              = 1,
    ATOK_SPLIT_MERGED_WITH_PREVIOUS = 2,
    ATOK_SPLIT_MERGED_WITH_NEXT     = 3,
    ATOK_SPLIT_CONTIGUOUS           = 4,

    ATOK_PREPEND_ALWAYS = 0,
    ATOK_PREPEND_NEVER  = 1,
    ATOK_PREPEND_FIRST  = 2,

    ATOK_ADDED_SPECIAL     = 1u << 0,
    ATOK_ADDED_LSTRIP      = 1u << 1,
    ATOK_ADDED_RSTRIP      = 1u << 2,
    ATOK_ADDED_SINGLE_WORD = 1u << 3,
    ATOK_ADDED_NORMALIZED  = 1u << 4,

    ATOK_ERR_INVALID_ARG    = -1,
    ATOK_ERR_CAPACITY       = -2,
    ATOK_ERR_OOM            = -3,
    ATOK_ERR_NO_PCRE2       = -10,
    ATOK_ERR_REGEX_FAILED   = -11,
    ATOK_ERR_INVALID_TABLE  = -12
};

/* Safe alignment-free little-endian readers (UBSan clean) */
static uint32_t atok_rd_u32(const uint8_t* p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static int32_t atok_rd_i32(const uint8_t* p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static float atok_rd_f32(const uint8_t* p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static double atok_rd_f64(const uint8_t* p) {
    double v = 0.0;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Safe pointer offset helper avoiding UBSan NULL + 0 pointer arithmetic */
static const uint8_t* atok_pool_ptr(const uint8_t* pool, size_t off, size_t len) {
    static const uint8_t empty_sentinel = 0;
    if (!pool || len == 0) {
        return &empty_sentinel;
    }
    return pool + off;
}

static uint64_t atok_fnv1a_bytes(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t atok_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static size_t atok_next_pow2(size_t n) {
    size_t p = 16;
    while (p < n && p < ((size_t)1 << 30)) {
        p <<= 1;
    }
    return p;
}

/* Compile-time SIMD byte/UTF-8 helpers */
static bool atok_is_all_ascii(const uint8_t* p, size_t n) {
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(p + i));
        if (_mm256_movemask_epi8(v) != 0) {
            return false;
        }
    }
#elif defined(__ARM_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(p + i);
        if (vmaxvq_u8(v) >= 0x80u) {
            return false;
        }
    }
#else
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        memcpy(&w, p + i, sizeof(w));
        if ((w & 0x8080808080808080ULL) != 0ULL) {
            return false;
        }
    }
#endif
    for (; i < n; ++i) {
        if (p[i] >= 0x80u) {
            return false;
        }
    }
    return true;
}

static size_t atok_find_byte_simd(const uint8_t* p, size_t n, uint8_t needle) {
    size_t i = 0;
#if defined(__AVX2__)
    __m256i target = _mm256_set1_epi8((char)needle);
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(const void*)(p + i));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, target));
        if (mask != 0u) {
            return i + (size_t)__builtin_ctz(mask);
        }
    }
#elif defined(__ARM_NEON)
    uint8x16_t target = vdupq_n_u8(needle);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(p + i);
        uint8x16_t eq = vceqq_u8(v, target);
        if (vmaxvq_u8(eq) != 0u) {
            for (size_t j = 0; j < 16; ++j) {
                if (p[i + j] == needle) {
                    return i + j;
                }
            }
        }
    }
#endif
    for (; i < n; ++i) {
        if (p[i] == needle) {
            return i;
        }
    }
    return n;
}

/* UTF-8 helpers */
static size_t atok_utf8_decode(const uint8_t* s, size_t len, uint32_t* out_cp) {
    if (len == 0) {
        *out_cp = 0;
        return 0;
    }
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2 && (s[1] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        return 2;
    }
    if ((b0 & 0xF0u) == 0xE0u && len >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) | (uint32_t)(s[2] & 0x3Fu);
        return 3;
    }
    if ((b0 & 0xF8u) == 0xF0u && len >= 4 && (s[1] & 0xC0u) == 0x80u &&
        (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) |
                  ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
        return 4;
    }
    *out_cp = 0xFFFDu;
    return 1;
}

static size_t atok_utf8_encode(uint32_t cp, uint8_t out[4]) {
    if (cp < 0x80u) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = (uint8_t)(0xF0u | (cp >> 18));
    out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

static size_t atok_utf8_char_len(const uint8_t* s, size_t len) {
    uint32_t cp = 0;
    return atok_utf8_decode(s, len, &cp);
}

static bool atok_is_unicode_whitespace(uint32_t cp) {
    if (cp <= 0x20u) {
        return cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du);
    }
    if (cp < 0x85u) {
        return false;
    }
    if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u || cp == 0x2028u ||
        cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return (cp >= 0x2000u && cp <= 0x200Au);
}

static bool atok_is_word_char(uint32_t cp) {
    if (cp < 0x80u) {
        return (cp >= '0' && cp <= '9') ||
               (cp >= 'A' && cp <= 'Z') ||
               (cp >= 'a' && cp <= 'z') ||
               cp == '_';
    }
    if (atok_is_unicode_whitespace(cp)) {
        return false;
    }
    /* Non-ASCII punctuation block U+2000..U+206F / U+3000..U+303F treated as non-word */
    if ((cp >= 0x2000u && cp <= 0x206Fu) || (cp >= 0x3000u && cp <= 0x303Fu)) {
        return false;
    }
    return true;
}

/* Unicode numeric character check matching Rust char::is_numeric() / HF tokenizers Digits */
typedef struct {
    uint32_t lo;
    uint32_t hi;
} AtokCpRange;

static const AtokCpRange ATOK_UNICODE_NUMERIC_RANGES[] = {
    {0x00B2u, 0x00B3u}, {0x00B9u, 0x00B9u}, {0x00BCu, 0x00BEu}, {0x0660u, 0x0669u},
    {0x06F0u, 0x06F9u}, {0x07C0u, 0x07C9u}, {0x0966u, 0x096Fu}, {0x09E6u, 0x09EFu},
    {0x09F4u, 0x09F9u}, {0x0A66u, 0x0A6Fu}, {0x0AE6u, 0x0AEFu}, {0x0B66u, 0x0B6Fu},
    {0x0B72u, 0x0B77u}, {0x0BE6u, 0x0BF2u}, {0x0C66u, 0x0C6Fu}, {0x0C78u, 0x0C7Eu},
    {0x0CE6u, 0x0CEFu}, {0x0D58u, 0x0D5Eu}, {0x0D66u, 0x0D78u}, {0x0DE6u, 0x0DEFu},
    {0x0E50u, 0x0E59u}, {0x0ED0u, 0x0ED9u}, {0x0F20u, 0x0F33u}, {0x1040u, 0x1049u},
    {0x1090u, 0x1099u}, {0x1369u, 0x137Cu}, {0x16EEu, 0x16F0u}, {0x17E0u, 0x17E9u},
    {0x17F0u, 0x17F9u}, {0x1810u, 0x1819u}, {0x1946u, 0x194Fu}, {0x19D0u, 0x19DAu},
    {0x1A80u, 0x1A89u}, {0x1A90u, 0x1A99u}, {0x1B50u, 0x1B59u}, {0x1BB0u, 0x1BB9u},
    {0x1C40u, 0x1C49u}, {0x1C50u, 0x1C59u}, {0x2070u, 0x2070u}, {0x2074u, 0x2079u},
    {0x2080u, 0x2089u}, {0x2150u, 0x2182u}, {0x2185u, 0x2189u}, {0x2460u, 0x249Bu},
    {0x24EAu, 0x24FFu}, {0x2776u, 0x2793u}, {0x2CFDu, 0x2CFDu}, {0x3007u, 0x3007u},
    {0x3021u, 0x3029u}, {0x3038u, 0x303Au}, {0x3192u, 0x3195u}, {0x3220u, 0x3229u},
    {0x3248u, 0x324Fu}, {0x3251u, 0x325Fu}, {0x3280u, 0x3289u}, {0x32B1u, 0x32BFu},
    {0xA620u, 0xA629u}, {0xA6E6u, 0xA6EFu}, {0xA830u, 0xA835u}, {0xA8D0u, 0xA8D9u},
    {0xA900u, 0xA909u}, {0xA9D0u, 0xA9D9u}, {0xA9F0u, 0xA9F9u}, {0xAA50u, 0xAA59u},
    {0xABF0u, 0xABF9u}, {0xFF10u, 0xFF19u}, {0x10107u, 0x10133u}, {0x10140u, 0x10178u},
    {0x1018Au, 0x1018Bu}, {0x102E1u, 0x102FBu}, {0x10320u, 0x10323u}, {0x10341u, 0x10341u},
    {0x1034Au, 0x1034Au}, {0x103D1u, 0x103D5u}, {0x104A0u, 0x104A9u}, {0x10858u, 0x1085Fu},
    {0x10879u, 0x1087Fu}, {0x108A7u, 0x108AFu}, {0x108FBu, 0x108FFu}, {0x10916u, 0x1091Bu},
    {0x109BCu, 0x109BDu}, {0x109C0u, 0x109CFu}, {0x109D2u, 0x109FFu}, {0x10A40u, 0x10A48u},
    {0x10A7Du, 0x10A7Eu}, {0x10A9Du, 0x10A9Fu}, {0x10AEBu, 0x10AEFu}, {0x10B58u, 0x10B5Fu},
    {0x10B78u, 0x10B7Fu}, {0x10BA9u, 0x10BAFu}, {0x10CFAu, 0x10CFFu}, {0x10D30u, 0x10D39u},
    {0x10D40u, 0x10D49u}, {0x10E60u, 0x10E7Eu}, {0x10F1Du, 0x10F26u}, {0x10F51u, 0x10F54u},
    {0x10FC5u, 0x10FCBu}, {0x11052u, 0x1106Fu}, {0x110F0u, 0x110F9u}, {0x11136u, 0x1113Fu},
    {0x111D0u, 0x111D9u}, {0x111E1u, 0x111F4u}, {0x112F0u, 0x112F9u}, {0x11450u, 0x11459u},
    {0x114D0u, 0x114D9u}, {0x11650u, 0x11659u}, {0x116C0u, 0x116C9u}, {0x116D0u, 0x116E3u},
    {0x11730u, 0x1173Bu}, {0x118E0u, 0x118F2u}, {0x11950u, 0x11959u}, {0x11BF0u, 0x11BF9u},
    {0x11C50u, 0x11C6Cu}, {0x11D50u, 0x11D59u}, {0x11DA0u, 0x11DA9u}, {0x11F50u, 0x11F59u},
    {0x11FC0u, 0x11FD4u}, {0x12400u, 0x1246Eu}, {0x16130u, 0x16139u}, {0x16A60u, 0x16A69u},
    {0x16AC0u, 0x16AC9u}, {0x16B50u, 0x16B59u}, {0x16B5Bu, 0x16B61u}, {0x16D70u, 0x16D79u},
    {0x16E80u, 0x16E96u}, {0x1CCF0u, 0x1CCF9u}, {0x1D2C0u, 0x1D2D3u}, {0x1D2E0u, 0x1D2F3u},
    {0x1D360u, 0x1D378u}, {0x1D7CEu, 0x1D7FFu}, {0x1E140u, 0x1E149u}, {0x1E2F0u, 0x1E2F9u},
    {0x1E4F0u, 0x1E4F9u}, {0x1E5F1u, 0x1E5FAu}, {0x1E8C7u, 0x1E8CFu}, {0x1E950u, 0x1E959u},
    {0x1EC71u, 0x1ECABu}, {0x1ECADu, 0x1ECAFu}, {0x1ECB1u, 0x1ECB4u}, {0x1ED01u, 0x1ED2Du},
    {0x1ED2Fu, 0x1ED3Du}, {0x1F100u, 0x1F10Cu}, {0x1FBF0u, 0x1FBF9u},
};

static bool atok_is_unicode_digit(uint32_t cp) {
    if (cp < 0x80u) {
        return cp >= '0' && cp <= '9';
    }
    size_t lo = 0;
    size_t hi = sizeof(ATOK_UNICODE_NUMERIC_RANGES) / sizeof(ATOK_UNICODE_NUMERIC_RANGES[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (cp < ATOK_UNICODE_NUMERIC_RANGES[mid].lo) {
            hi = mid;
        } else if (cp > ATOK_UNICODE_NUMERIC_RANGES[mid].hi) {
            lo = mid + 1u;
        } else {
            return true;
        }
    }
    return false;
}

/* Dynamic byte buffer */
typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} AtokBuf;

static void atok_buf_free(AtokBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static bool atok_buf_reserve(AtokBuf* b, size_t need) {
    if (need <= b->cap) {
        return true;
    }
    size_t ncap = b->cap ? b->cap : 256;
    while (ncap < need) {
        if (ncap > (SIZE_MAX / 2)) {
            return false;
        }
        ncap *= 2;
    }
    uint8_t* nd = (uint8_t*)realloc(b->data, ncap);
    if (!nd) {
        return false;
    }
    b->data = nd;
    b->cap = ncap;
    return true;
}

static bool atok_buf_append(AtokBuf* b, const uint8_t* src, size_t n) {
    if (n == 0) {
        return true;
    }
    if (n > SIZE_MAX - b->len) {
        return false;
    }
    if (!atok_buf_reserve(b, b->len + n)) {
        return false;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

/* Dynamic int32 vector */
typedef struct {
    int32_t* data;
    size_t len;
    size_t cap;
} AtokI32Vec;

static void atok_i32vec_free(AtokI32Vec* v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static bool atok_i32vec_push(AtokI32Vec* v, int32_t val) {
    if (v->len == v->cap) {
        const size_t max_elems = SIZE_MAX / sizeof(int32_t);
        if (v->cap > max_elems / 2u) {
            return false;
        }
        size_t ncap = v->cap ? v->cap * 2u : 256u;
        int32_t* nd = (int32_t*)realloc(v->data, ncap * sizeof(int32_t));
        if (!nd) {
            return false;
        }
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = val;
    return true;
}

static bool atok_i32vec_append(AtokI32Vec* v, const int32_t* src, size_t n) {
    if (n == 0) {
        return true;
    }
    const size_t max_elems = SIZE_MAX / sizeof(int32_t);
    if (n > max_elems - v->len) {
        return false;
    }
    size_t need = v->len + n;
    if (need > v->cap) {
        size_t ncap = v->cap ? v->cap : 256u;
        while (ncap < need) {
            if (ncap > max_elems / 2u) {
                return false;
            }
            ncap *= 2u;
        }
        int32_t* nd = (int32_t*)realloc(v->data, ncap * sizeof(int32_t));
        if (!nd) {
            return false;
        }
        v->data = nd;
        v->cap = ncap;
    }
    memcpy(v->data + v->len, src, n * sizeof(int32_t));
    v->len += n;
    return true;
}

/* Slice piece list (offsets into an owning AtokBuf) */
typedef struct {
    size_t off;
    size_t len;
} AtokSlice;

typedef struct {
    AtokSlice* items;
    size_t len;
    size_t cap;
} AtokSliceVec;

static void atok_slicevec_free(AtokSliceVec* v) {
    free(v->items);
    v->items = NULL;
    v->len = 0;
    v->cap = 0;
}

static bool atok_slicevec_push(AtokSliceVec* v, size_t off, size_t len) {
    if (v->len == v->cap) {
        const size_t max_elems = SIZE_MAX / sizeof(AtokSlice);
        if (v->cap > max_elems / 2u) {
            return false;
        }
        size_t ncap = v->cap ? v->cap * 2u : 64u;
        AtokSlice* ni = (AtokSlice*)realloc(v->items, ncap * sizeof(AtokSlice));
        if (!ni) {
            return false;
        }
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->len].off = off;
    v->items[v->len].len = len;
    v->len++;
    return true;
}

/* Added token segments */
typedef struct {
    bool is_special;
    int32_t token_id;
    size_t off;
    size_t len;
} AtokSegment;

typedef struct {
    AtokSegment* items;
    size_t len;
    size_t cap;
} AtokSegVec;

static void atok_segvec_free(AtokSegVec* v) {
    free(v->items);
    v->items = NULL;
    v->len = 0;
    v->cap = 0;
}

static bool atok_segvec_push(AtokSegVec* v, bool is_special, int32_t tid, size_t off, size_t len) {
    if (v->len == v->cap) {
        const size_t max_elems = SIZE_MAX / sizeof(AtokSegment);
        if (v->cap > max_elems / 2u) {
            return false;
        }
        size_t ncap = v->cap ? v->cap * 2u : 16u;
        AtokSegment* ni = (AtokSegment*)realloc(v->items, ncap * sizeof(AtokSegment));
        if (!ni) {
            return false;
        }
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->len].is_special = is_special;
    v->items[v->len].token_id = tid;
    v->items[v->len].off = off;
    v->items[v->len].len = len;
    v->len++;
    return true;
}

/* Table structures stored in read-only AtokCtx */
typedef struct {
    uint32_t off;
    uint32_t len;
    uint32_t type;
} AtokVocabEntry;

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t merged_id;
} AtokMergeSlot;

typedef struct {
    int32_t id;
    uint32_t off;
    uint32_t len;
    uint32_t flags;
} AtokAddedToken;

typedef struct {
    uint32_t op_kind;
    uint32_t arg0_off;
    uint32_t arg0_len;
    uint32_t arg1_off;
    uint32_t arg1_len;
    uint32_t flags;
#ifdef ATOK_HAVE_PCRE2
    pcre2_code* compiled_re;
#endif
} AtokOp;

typedef struct {
    uint32_t cp;
    uint32_t ccc;
} AtokNfcCcc;

typedef struct {
    uint32_t cp;
    uint32_t len;
    uint32_t nfd[4];
} AtokNfcDecomp;

typedef struct {
    uint32_t first;
    uint32_t second;
    uint32_t composed;
} AtokNfcComp;

typedef struct {
    uint8_t bytes[4];
    uint8_t len;
} AtokByteUtf8;

typedef struct {
    uint32_t* indices;
    uint32_t count;
} AtokAddedBucket;

struct AtokCtx {
    uint32_t model_kind;
    uint32_t vocab_size;
    uint32_t model_vocab_size;
    uint32_t num_merges;
    uint32_t num_added;
    uint32_t num_normalizers;
    uint32_t num_pretokenizers;
    int32_t unk_id;
    uint32_t flags;
    uint32_t num_post_prefix;
    uint32_t num_post_suffix;
    int32_t num_threads;
    bool pcre2_missing;

    AtokVocabEntry* vocab;
    uint8_t* vocab_pool;
    size_t vocab_pool_len;

    double* scores;
    double unigram_unk_score;
    uint32_t first_byte_max_len[256];

    /* Open-addressing FNV-1a vocab string -> token id */
    int32_t* vocab_ht;
    size_t vocab_ht_mask;

    /* Open-addressing merge table (left, right) -> (rank, merged_id) */
    AtokMergeSlot* merge_ht;
    size_t merge_ht_mask;

    int32_t byte_token_ids[256];
    AtokByteUtf8 byte_level_utf8[256];

    uint8_t* aux_pool;
    size_t aux_pool_len;

    AtokAddedToken* added;
    uint8_t raw_added_first[256];
    uint8_t norm_added_first[256];
    bool has_raw_added;
    bool has_norm_added;
    AtokAddedBucket raw_added_buckets[256];
    AtokAddedBucket norm_added_buckets[256];

    AtokOp* normalizers;
    AtokOp* pretokenizers;

    int32_t* post_prefix;
    int32_t* post_suffix;

    AtokNfcCcc* nfc_ccc;
    uint32_t nfc_ccc_count;
    AtokNfcDecomp* nfc_decomp;
    uint32_t nfc_decomp_count;
    AtokNfcComp* nfc_comp;
    uint32_t nfc_comp_count;
};

/* Per-thread private scratch (zero shared mutable state across threads!) */
enum {
    ATOK_MEMO_SLOTS = 1024,
    ATOK_MEMO_MAX_KEY = 64,
    ATOK_MEMO_MAX_IDS = 32
};

typedef struct {
    uint64_t hash;
    uint16_t key_len;
    uint16_t num_ids;
    uint8_t key[ATOK_MEMO_MAX_KEY];
    int32_t ids[ATOK_MEMO_MAX_IDS];
} AtokMemoEntry;

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    uint32_t version;
    bool alive;
} AtokBpeNode;

typedef struct {
    uint32_t rank;
    int32_t left_pos;
    int32_t right_pos;
    uint32_t left_ver;
    uint32_t right_ver;
    int32_t merged_id;
} AtokHeapItem;

typedef struct {
    AtokBuf norm_a;
    AtokBuf norm_b;
    AtokBuf piece_buf_a;
    AtokBuf piece_buf_b;
    AtokSliceVec slices_a;
    AtokSliceVec slices_b;
    AtokSegVec raw_segs;
    AtokSegVec norm_segs;

    uint32_t* nfc_cps;
    size_t nfc_cps_cap;
    uint32_t* nfc_ccc_buf;
    size_t nfc_ccc_cap;

    AtokBpeNode* bpe_nodes;
    size_t bpe_nodes_cap;
    AtokHeapItem* heap;
    size_t heap_cap;

    double* uni_score;
    int32_t* uni_prev;
    int32_t* uni_id;
    int32_t* uni_bt;
    size_t uni_cap;

    AtokMemoEntry* memo;

#ifdef ATOK_HAVE_PCRE2
    pcre2_match_data* pcre_md;
#endif
} AtokThreadScratch;

static bool atok_scratch_init(AtokThreadScratch* sc) {
    memset(sc, 0, sizeof(*sc));
    sc->memo = (AtokMemoEntry*)calloc(ATOK_MEMO_SLOTS, sizeof(AtokMemoEntry));
    if (!sc->memo) {
        return false;
    }
#ifdef ATOK_HAVE_PCRE2
    sc->pcre_md = pcre2_match_data_create(16, NULL);
    if (!sc->pcre_md) {
        free(sc->memo);
        sc->memo = NULL;
        return false;
    }
#endif
    return true;
}

static void atok_scratch_free(AtokThreadScratch* sc) {
    atok_buf_free(&sc->norm_a);
    atok_buf_free(&sc->norm_b);
    atok_buf_free(&sc->piece_buf_a);
    atok_buf_free(&sc->piece_buf_b);
    atok_slicevec_free(&sc->slices_a);
    atok_slicevec_free(&sc->slices_b);
    atok_segvec_free(&sc->raw_segs);
    atok_segvec_free(&sc->norm_segs);
    free(sc->nfc_cps);
    free(sc->nfc_ccc_buf);
    free(sc->bpe_nodes);
    free(sc->heap);
    free(sc->uni_score);
    free(sc->uni_prev);
    free(sc->uni_id);
    free(sc->uni_bt);
    free(sc->memo);
#ifdef ATOK_HAVE_PCRE2
    if (sc->pcre_md) {
        pcre2_match_data_free(sc->pcre_md);
    }
#endif
    memset(sc, 0, sizeof(*sc));
}

/* Lookup helpers */
static int32_t atok_vocab_lookup(const AtokCtx* ctx, const uint8_t* s, size_t len) {
    uint64_t h = atok_fnv1a_bytes(s, len);
    size_t slot = (size_t)h & ctx->vocab_ht_mask;
    for (;;) {
        int32_t tid = ctx->vocab_ht[slot];
        if (tid < 0) {
            return -1;
        }
        const AtokVocabEntry* e = &ctx->vocab[tid];
        if (e->len == len && (len == 0 || memcmp(atok_pool_ptr(ctx->vocab_pool, e->off, len), s, len) == 0)) {
            return tid;
        }
        slot = (slot + 1) & ctx->vocab_ht_mask;
    }
}

static int32_t atok_vocab_lookup_hash(const AtokCtx* ctx, const uint8_t* s, size_t len, uint64_t h) {
    size_t slot = (size_t)h & ctx->vocab_ht_mask;
    for (;;) {
        int32_t tid = ctx->vocab_ht[slot];
        if (tid < 0) {
            return -1;
        }
        const AtokVocabEntry* e = &ctx->vocab[tid];
        if (e->len == len && (len == 0 || memcmp(atok_pool_ptr(ctx->vocab_pool, e->off, len), s, len) == 0)) {
            return tid;
        }
        slot = (slot + 1) & ctx->vocab_ht_mask;
    }
}

static bool atok_merge_lookup(const AtokCtx* ctx, int32_t left, int32_t right, uint32_t* out_rank, int32_t* out_merged) {
    if (!ctx->merge_ht) {
        return false;
    }
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint64_t)(uint32_t)right;
    size_t slot = (size_t)atok_mix64(key) & ctx->merge_ht_mask;
    for (;;) {
        const AtokMergeSlot* s = &ctx->merge_ht[slot];
        if (s->rank == UINT32_MAX) {
            return false;
        }
        if (s->key == key) {
            *out_rank = s->rank;
            *out_merged = s->merged_id;
            return true;
        }
        slot = (slot + 1) & ctx->merge_ht_mask;
    }
}

static void atok_init_byte_level_table(AtokByteUtf8 table[256]) {
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        table[b].len = (uint8_t)atok_utf8_encode(cp, table[b].bytes);
    }
}

/* Bucket builder for leftmost-longest added-token matching */
static bool atok_build_added_buckets(
    const AtokAddedToken* added,
    uint32_t num_added,
    const uint8_t* aux_pool,
    bool normalized_flag,
    uint8_t first_map[256],
    AtokAddedBucket buckets[256],
    bool* has_any
) {
    memset(first_map, 0, 256);
    memset(buckets, 0, 256 * sizeof(AtokAddedBucket));
    *has_any = false;

    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (uint32_t i = 0; i < num_added; ++i) {
        bool is_norm = (added[i].flags & ATOK_ADDED_NORMALIZED) != 0;
        if (is_norm != normalized_flag || added[i].len == 0) {
            continue;
        }
        uint8_t fb = aux_pool[added[i].off];
        counts[fb]++;
        first_map[fb] = 1;
        *has_any = true;
    }
    for (int b = 0; b < 256; ++b) {
        if (counts[b] > 0) {
            buckets[b].indices = (uint32_t*)malloc(counts[b] * sizeof(uint32_t));
            if (!buckets[b].indices) {
                return false;
            }
            buckets[b].count = 0;
        }
    }
    for (uint32_t i = 0; i < num_added; ++i) {
        bool is_norm = (added[i].flags & ATOK_ADDED_NORMALIZED) != 0;
        if (is_norm != normalized_flag || added[i].len == 0) {
            continue;
        }
        uint8_t fb = aux_pool[added[i].off];
        buckets[fb].indices[buckets[fb].count++] = i;
    }
    /* Sort each bucket descending by string length for leftmost-longest priority */
    for (int b = 0; b < 256; ++b) {
        uint32_t n = buckets[b].count;
        uint32_t* arr = buckets[b].indices;
        for (uint32_t i = 1; i < n; ++i) {
            uint32_t cur = arr[i];
            uint32_t cur_len = added[cur].len;
            uint32_t j = i;
            while (j > 0 && added[arr[j - 1]].len < cur_len) {
                arr[j] = arr[j - 1];
                j--;
            }
            arr[j] = cur;
        }
    }
    return true;
}

void atok_free(AtokCtx* ctx) {
    if (!ctx) {
        return;
    }
#ifdef ATOK_HAVE_PCRE2
    if (ctx->normalizers) {
        for (uint32_t i = 0; i < ctx->num_normalizers; ++i) {
            if (ctx->normalizers[i].compiled_re) {
                pcre2_code_free(ctx->normalizers[i].compiled_re);
            }
        }
    }
    if (ctx->pretokenizers) {
        for (uint32_t i = 0; i < ctx->num_pretokenizers; ++i) {
            if (ctx->pretokenizers[i].compiled_re) {
                pcre2_code_free(ctx->pretokenizers[i].compiled_re);
            }
        }
    }
#endif
    for (int b = 0; b < 256; ++b) {
        free(ctx->raw_added_buckets[b].indices);
        free(ctx->norm_added_buckets[b].indices);
    }
    free(ctx->vocab);
    free(ctx->vocab_pool);
    free(ctx->scores);
    free(ctx->vocab_ht);
    free(ctx->merge_ht);
    free(ctx->aux_pool);
    free(ctx->added);
    free(ctx->normalizers);
    free(ctx->pretokenizers);
    free(ctx->post_prefix);
    free(ctx->post_suffix);
    free(ctx->nfc_ccc);
    free(ctx->nfc_decomp);
    free(ctx->nfc_comp);
    free(ctx);
}

AtokCtx* atok_init(const uint8_t* table_bytes, size_t table_len, int32_t num_threads) {
    if (!table_bytes || table_len < ATOK_HEADER_LEN) {
        return NULL;
    }
    if (memcmp(table_bytes, "ATOK0001", 8) != 0) {
        return NULL;
    }
    uint32_t version = atok_rd_u32(table_bytes + 8);
    uint32_t model_kind = atok_rd_u32(table_bytes + 12);
    uint32_t vocab_size = atok_rd_u32(table_bytes + 16);
    uint32_t num_merges = atok_rd_u32(table_bytes + 20);
    uint32_t num_added = atok_rd_u32(table_bytes + 24);
    uint32_t num_norm = atok_rd_u32(table_bytes + 28);
    uint32_t num_pretok = atok_rd_u32(table_bytes + 32);
    int32_t unk_id = atok_rd_i32(table_bytes + 36);
    uint32_t flags = atok_rd_u32(table_bytes + 40);
    uint32_t num_post_prefix = atok_rd_u32(table_bytes + 44);
    uint32_t num_post_suffix = atok_rd_u32(table_bytes + 48);
    uint32_t vocab_pool_bytes = atok_rd_u32(table_bytes + 52);
    uint32_t aux_pool_bytes = atok_rd_u32(table_bytes + 56);
    uint32_t nfc_ccc_count = atok_rd_u32(table_bytes + 60);
    uint32_t nfc_decomp_count = atok_rd_u32(table_bytes + 64);
    uint32_t nfc_comp_count = atok_rd_u32(table_bytes + 68);
    uint32_t raw_model_vocab_size = atok_rd_u32(table_bytes + 72);
    uint32_t total_size = atok_rd_u32(table_bytes + 76);

    if (version != ATOK_VERSION_V1 || total_size != table_len || vocab_size == 0) {
        return NULL;
    }
    uint32_t model_vocab_size = raw_model_vocab_size > 0u ? raw_model_vocab_size : vocab_size;
    if (model_vocab_size == 0u || model_vocab_size > vocab_size) {
        return NULL;
    }
    if (model_kind != ATOK_MODEL_BPE_BYTE_LEVEL &&
        model_kind != ATOK_MODEL_BPE_METASPACE &&
        model_kind != ATOK_MODEL_UNIGRAM) {
        return NULL;
    }

    bool has_scores = (flags & ATOK_FLAG_HAS_SCORES) != 0;
    bool f64_scores = (flags & ATOK_FLAG_F64_SCORES) != 0;
    bool has_nfc = (flags & ATOK_FLAG_HAS_NFC_TABLE) != 0;
    if (model_kind == ATOK_MODEL_UNIGRAM) {
        if (!has_scores || unk_id < 0 || (uint32_t)unk_id >= model_vocab_size) {
            return NULL;
        }
    }

    /* Bounds-check every section size before allocating (overflow-safe) */
    size_t off = ATOK_HEADER_LEN;
    size_t score_elem_sz = f64_scores ? 8u : 4u;
    size_t sz_vocab = (size_t)vocab_size * 12u;
    size_t sz_scores = has_scores ? (size_t)vocab_size * score_elem_sz : 0u;
    size_t sz_merges = (size_t)num_merges * 16u;
    size_t sz_added = (size_t)num_added * 20u;
    size_t sz_norm = (size_t)num_norm * 24u;
    size_t sz_pretok = (size_t)num_pretok * 24u;
    size_t sz_post = ((size_t)num_post_prefix + (size_t)num_post_suffix) * 4u;
    size_t sz_nfc = has_nfc
        ? ((size_t)nfc_ccc_count * 8u + (size_t)nfc_decomp_count * 24u + (size_t)nfc_comp_count * 12u)
        : 0u;

    size_t expected_len = off;
    const size_t section_sizes[] = {
        sz_vocab, (size_t)vocab_pool_bytes, sz_scores, sz_merges,
        sz_added, sz_norm, sz_pretok, sz_post, (size_t)aux_pool_bytes, sz_nfc
    };
    for (size_t si = 0; si < sizeof(section_sizes) / sizeof(section_sizes[0]); ++si) {
        if (section_sizes[si] > SIZE_MAX - expected_len) {
            return NULL;
        }
        expected_len += section_sizes[si];
    }
    if (expected_len != table_len) {
        return NULL;
    }

    AtokCtx* ctx = (AtokCtx*)calloc(1, sizeof(AtokCtx));
    if (!ctx) {
        return NULL;
    }
    ctx->model_kind = model_kind;
    ctx->vocab_size = vocab_size;
    ctx->model_vocab_size = model_vocab_size;
    ctx->num_merges = num_merges;
    ctx->num_added = num_added;
    ctx->num_normalizers = num_norm;
    ctx->num_pretokenizers = num_pretok;
    ctx->unk_id = unk_id;
    ctx->flags = flags;
    ctx->num_post_prefix = num_post_prefix;
    ctx->num_post_suffix = num_post_suffix;
    ctx->num_threads = num_threads > 0 ? num_threads : 1;
    atok_init_byte_level_table(ctx->byte_level_utf8);
    for (int i = 0; i < 256; ++i) {
        ctx->byte_token_ids[i] = -1;
    }

    /* 1. Vocab entries */
    ctx->vocab = (AtokVocabEntry*)malloc((size_t)vocab_size * sizeof(AtokVocabEntry));
    if (!ctx->vocab) {
        atok_free(ctx);
        return NULL;
    }
    for (uint32_t i = 0; i < vocab_size; ++i) {
        ctx->vocab[i].off = atok_rd_u32(table_bytes + off);
        ctx->vocab[i].len = atok_rd_u32(table_bytes + off + 4);
        ctx->vocab[i].type = atok_rd_u32(table_bytes + off + 8);
        off += 12;
        if ((size_t)ctx->vocab[i].off + (size_t)ctx->vocab[i].len > (size_t)vocab_pool_bytes) {
            atok_free(ctx);
            return NULL;
        }
    }

    /* 2. Vocab pool */
    ctx->vocab_pool_len = vocab_pool_bytes;
    if (vocab_pool_bytes > 0) {
        ctx->vocab_pool = (uint8_t*)malloc(vocab_pool_bytes);
        if (!ctx->vocab_pool) {
            atok_free(ctx);
            return NULL;
        }
        memcpy(ctx->vocab_pool, table_bytes + off, vocab_pool_bytes);
        off += vocab_pool_bytes;
    }

    /* 3. Scores (float64 when ATOK_FLAG_F64_SCORES is set; compute unigram_unk_score strictly over [0, model_vocab_size)) */
    if (has_scores) {
        ctx->scores = (double*)malloc((size_t)vocab_size * sizeof(double));
        if (!ctx->scores) {
            atok_free(ctx);
            return NULL;
        }
        double min_sc = 0.0;
        bool init_min = false;
        for (uint32_t i = 0; i < vocab_size; ++i) {
            double sc = f64_scores ? atok_rd_f64(table_bytes + off) : (double)atok_rd_f32(table_bytes + off);
            ctx->scores[i] = sc;
            off += score_elem_sz;
            if (i < model_vocab_size &&
                ctx->vocab[i].type != ATOK_TOK_UNUSED &&
                ctx->vocab[i].type != ATOK_TOK_ADDED_ONLY &&
                (!init_min || sc < min_sc)) {
                min_sc = sc;
                init_min = true;
            }
        }
        ctx->unigram_unk_score = (init_min ? min_sc : -10.0) - 10.0;
    }

    /* Build vocab hash table + byte_token_ids + first_byte_max_len STRICTLY over base model vocab [0, model_vocab_size) */
    size_t vht_cap = atok_next_pow2((size_t)model_vocab_size * 2u + 16u);
    ctx->vocab_ht = (int32_t*)malloc(vht_cap * sizeof(int32_t));
    if (!ctx->vocab_ht) {
        atok_free(ctx);
        return NULL;
    }
    for (size_t i = 0; i < vht_cap; ++i) {
        ctx->vocab_ht[i] = -1;
    }
    ctx->vocab_ht_mask = vht_cap - 1u;

    for (uint32_t i = 0; i < model_vocab_size; ++i) {
        if (ctx->vocab[i].type == ATOK_TOK_UNUSED ||
            ctx->vocab[i].type == ATOK_TOK_ADDED_ONLY ||
            ctx->vocab[i].len == 0) {
            continue;
        }
        if (model_kind == ATOK_MODEL_UNIGRAM && (int32_t)i == unk_id) {
            continue;
        }
        const uint8_t* s = atok_pool_ptr(ctx->vocab_pool, ctx->vocab[i].off, ctx->vocab[i].len);
        size_t slen = ctx->vocab[i].len;
        if (slen > ctx->first_byte_max_len[s[0]]) {
            ctx->first_byte_max_len[s[0]] = (uint32_t)slen;
        }
        /* Detect <0xNN> byte fallback tokens */
        if (slen == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            int hi = -1, lo = -1;
            if (s[3] >= '0' && s[3] <= '9') hi = s[3] - '0';
            else if (s[3] >= 'A' && s[3] <= 'F') hi = 10 + (s[3] - 'A');
            else if (s[3] >= 'a' && s[3] <= 'f') hi = 10 + (s[3] - 'a');
            if (s[4] >= '0' && s[4] <= '9') lo = s[4] - '0';
            else if (s[4] >= 'A' && s[4] <= 'F') lo = 10 + (s[4] - 'A');
            else if (s[4] >= 'a' && s[4] <= 'f') lo = 10 + (s[4] - 'a');
            if (hi >= 0 && lo >= 0) {
                ctx->byte_token_ids[(hi << 4) | lo] = (int32_t)i;
            }
        }
        uint64_t h = atok_fnv1a_bytes(s, slen);
        size_t slot = (size_t)h & ctx->vocab_ht_mask;
        while (ctx->vocab_ht[slot] >= 0) {
            int32_t existing = ctx->vocab_ht[slot];
            if (ctx->vocab[existing].len == slen &&
                memcmp(atok_pool_ptr(ctx->vocab_pool, ctx->vocab[existing].off, slen), s, slen) == 0) {
                break;
            }
            slot = (slot + 1u) & ctx->vocab_ht_mask;
        }
        if (ctx->vocab_ht[slot] < 0) {
            ctx->vocab_ht[slot] = (int32_t)i;
        }
    }

    /* 4. BPE merges */
    if (num_merges > 0) {
        size_t mht_cap = atok_next_pow2((size_t)num_merges * 2u + 16u);
        ctx->merge_ht = (AtokMergeSlot*)malloc(mht_cap * sizeof(AtokMergeSlot));
        if (!ctx->merge_ht) {
            atok_free(ctx);
            return NULL;
        }
        for (size_t i = 0; i < mht_cap; ++i) {
            ctx->merge_ht[i].rank = UINT32_MAX;
            ctx->merge_ht[i].key = 0;
            ctx->merge_ht[i].merged_id = -1;
        }
        ctx->merge_ht_mask = mht_cap - 1u;
        for (uint32_t i = 0; i < num_merges; ++i) {
            int32_t left_id = atok_rd_i32(table_bytes + off);
            int32_t right_id = atok_rd_i32(table_bytes + off + 4);
            int32_t merged_id = atok_rd_i32(table_bytes + off + 8);
            uint32_t rank = atok_rd_u32(table_bytes + off + 12);
            off += 16;
            uint64_t key = ((uint64_t)(uint32_t)left_id << 32) | (uint64_t)(uint32_t)right_id;
            size_t slot = (size_t)atok_mix64(key) & ctx->merge_ht_mask;
            while (ctx->merge_ht[slot].rank != UINT32_MAX && ctx->merge_ht[slot].key != key) {
                slot = (slot + 1u) & ctx->merge_ht_mask;
            }
            if (ctx->merge_ht[slot].rank == UINT32_MAX) {
                ctx->merge_ht[slot].key = key;
                ctx->merge_ht[slot].rank = rank;
                ctx->merge_ht[slot].merged_id = merged_id;
            }
        }
    }

    /* 5. Added tokens */
    if (num_added > 0) {
        ctx->added = (AtokAddedToken*)malloc((size_t)num_added * sizeof(AtokAddedToken));
        if (!ctx->added) {
            atok_free(ctx);
            return NULL;
        }
        for (uint32_t i = 0; i < num_added; ++i) {
            ctx->added[i].id = atok_rd_i32(table_bytes + off);
            ctx->added[i].off = atok_rd_u32(table_bytes + off + 4);
            ctx->added[i].len = atok_rd_u32(table_bytes + off + 8);
            ctx->added[i].flags = atok_rd_u32(table_bytes + off + 12);
            off += 20;
            if ((size_t)ctx->added[i].off + (size_t)ctx->added[i].len > (size_t)aux_pool_bytes) {
                atok_free(ctx);
                return NULL;
            }
        }
    }

    /* 6. Normalizers */
    if (num_norm > 0) {
        ctx->normalizers = (AtokOp*)calloc((size_t)num_norm, sizeof(AtokOp));
        if (!ctx->normalizers) {
            atok_free(ctx);
            return NULL;
        }
        for (uint32_t i = 0; i < num_norm; ++i) {
            ctx->normalizers[i].op_kind = atok_rd_u32(table_bytes + off);
            ctx->normalizers[i].arg0_off = atok_rd_u32(table_bytes + off + 4);
            ctx->normalizers[i].arg0_len = atok_rd_u32(table_bytes + off + 8);
            ctx->normalizers[i].arg1_off = atok_rd_u32(table_bytes + off + 12);
            ctx->normalizers[i].arg1_len = atok_rd_u32(table_bytes + off + 16);
            ctx->normalizers[i].flags = atok_rd_u32(table_bytes + off + 20);
            off += 24;
            if ((size_t)ctx->normalizers[i].arg0_off + (size_t)ctx->normalizers[i].arg0_len > (size_t)aux_pool_bytes ||
                (size_t)ctx->normalizers[i].arg1_off + (size_t)ctx->normalizers[i].arg1_len > (size_t)aux_pool_bytes) {
                atok_free(ctx);
                return NULL;
            }
        }
    }

    /* 7. Pretokenizers */
    if (num_pretok > 0) {
        ctx->pretokenizers = (AtokOp*)calloc((size_t)num_pretok, sizeof(AtokOp));
        if (!ctx->pretokenizers) {
            atok_free(ctx);
            return NULL;
        }
        for (uint32_t i = 0; i < num_pretok; ++i) {
            ctx->pretokenizers[i].op_kind = atok_rd_u32(table_bytes + off);
            ctx->pretokenizers[i].arg0_off = atok_rd_u32(table_bytes + off + 4);
            ctx->pretokenizers[i].arg0_len = atok_rd_u32(table_bytes + off + 8);
            ctx->pretokenizers[i].arg1_off = atok_rd_u32(table_bytes + off + 12);
            ctx->pretokenizers[i].arg1_len = atok_rd_u32(table_bytes + off + 16);
            ctx->pretokenizers[i].flags = atok_rd_u32(table_bytes + off + 20);
            off += 24;
            if ((size_t)ctx->pretokenizers[i].arg0_off + (size_t)ctx->pretokenizers[i].arg0_len > (size_t)aux_pool_bytes ||
                (size_t)ctx->pretokenizers[i].arg1_off + (size_t)ctx->pretokenizers[i].arg1_len > (size_t)aux_pool_bytes) {
                atok_free(ctx);
                return NULL;
            }
        }
    }

    /* 8. Post-processor prefix/suffix */
    if (num_post_prefix > 0) {
        ctx->post_prefix = (int32_t*)malloc((size_t)num_post_prefix * sizeof(int32_t));
        if (!ctx->post_prefix) {
            atok_free(ctx);
            return NULL;
        }
        for (uint32_t i = 0; i < num_post_prefix; ++i) {
            ctx->post_prefix[i] = atok_rd_i32(table_bytes + off);
            off += 4;
        }
    }
    if (num_post_suffix > 0) {
        ctx->post_suffix = (int32_t*)malloc((size_t)num_post_suffix * sizeof(int32_t));
        if (!ctx->post_suffix) {
            atok_free(ctx);
            return NULL;
        }
        for (uint32_t i = 0; i < num_post_suffix; ++i) {
            ctx->post_suffix[i] = atok_rd_i32(table_bytes + off);
            off += 4;
        }
    }

    /* 9. Aux pool */
    ctx->aux_pool_len = aux_pool_bytes;
    if (aux_pool_bytes > 0) {
        ctx->aux_pool = (uint8_t*)malloc(aux_pool_bytes);
        if (!ctx->aux_pool) {
            atok_free(ctx);
            return NULL;
        }
        memcpy(ctx->aux_pool, table_bytes + off, aux_pool_bytes);
        off += aux_pool_bytes;
    }

    /* 10. Optional NFC tables */
    if (has_nfc) {
        ctx->nfc_ccc_count = nfc_ccc_count;
        ctx->nfc_decomp_count = nfc_decomp_count;
        ctx->nfc_comp_count = nfc_comp_count;
        if (nfc_ccc_count > 0) {
            ctx->nfc_ccc = (AtokNfcCcc*)malloc((size_t)nfc_ccc_count * sizeof(AtokNfcCcc));
            if (!ctx->nfc_ccc) {
                atok_free(ctx);
                return NULL;
            }
            for (uint32_t i = 0; i < nfc_ccc_count; ++i) {
                ctx->nfc_ccc[i].cp = atok_rd_u32(table_bytes + off);
                ctx->nfc_ccc[i].ccc = atok_rd_u32(table_bytes + off + 4);
                off += 8;
            }
        }
        if (nfc_decomp_count > 0) {
            ctx->nfc_decomp = (AtokNfcDecomp*)malloc((size_t)nfc_decomp_count * sizeof(AtokNfcDecomp));
            if (!ctx->nfc_decomp) {
                atok_free(ctx);
                return NULL;
            }
            for (uint32_t i = 0; i < nfc_decomp_count; ++i) {
                ctx->nfc_decomp[i].cp = atok_rd_u32(table_bytes + off);
                ctx->nfc_decomp[i].len = atok_rd_u32(table_bytes + off + 4);
                ctx->nfc_decomp[i].nfd[0] = atok_rd_u32(table_bytes + off + 8);
                ctx->nfc_decomp[i].nfd[1] = atok_rd_u32(table_bytes + off + 12);
                ctx->nfc_decomp[i].nfd[2] = atok_rd_u32(table_bytes + off + 16);
                ctx->nfc_decomp[i].nfd[3] = atok_rd_u32(table_bytes + off + 20);
                off += 24;
                if (ctx->nfc_decomp[i].len > 4u) {
                    atok_free(ctx);
                    return NULL;
                }
            }
        }
        if (nfc_comp_count > 0) {
            ctx->nfc_comp = (AtokNfcComp*)malloc((size_t)nfc_comp_count * sizeof(AtokNfcComp));
            if (!ctx->nfc_comp) {
                atok_free(ctx);
                return NULL;
            }
            for (uint32_t i = 0; i < nfc_comp_count; ++i) {
                ctx->nfc_comp[i].first = atok_rd_u32(table_bytes + off);
                ctx->nfc_comp[i].second = atok_rd_u32(table_bytes + off + 4);
                ctx->nfc_comp[i].composed = atok_rd_u32(table_bytes + off + 8);
                off += 12;
            }
        }
    }

    if (num_added > 0) {
        if (!atok_build_added_buckets(
                ctx->added, num_added, ctx->aux_pool, false,
                ctx->raw_added_first, ctx->raw_added_buckets, &ctx->has_raw_added) ||
            !atok_build_added_buckets(
                ctx->added, num_added, ctx->aux_pool, true,
                ctx->norm_added_first, ctx->norm_added_buckets, &ctx->has_norm_added)) {
            atok_free(ctx);
            return NULL;
        }
    }

    /* Compile PCRE2 regexes if required */
    bool needs_pcre2 = (flags & ATOK_FLAG_REQUIRES_PCRE2) != 0;
#ifdef ATOK_HAVE_PCRE2
    if (needs_pcre2) {
        for (uint32_t i = 0; i < num_norm; ++i) {
            if (ctx->normalizers[i].op_kind == ATOK_NORM_REPLACE_REGEX) {
                int errcode = 0;
                PCRE2_SIZE erroff = 0;
                pcre2_code* re = pcre2_compile(
                    (PCRE2_SPTR)atok_pool_ptr(ctx->aux_pool, ctx->normalizers[i].arg0_off, ctx->normalizers[i].arg0_len),
                    (PCRE2_SIZE)ctx->normalizers[i].arg0_len,
                    PCRE2_UTF | PCRE2_UCP,
                    &errcode,
                    &erroff,
                    NULL
                );
                if (!re) {
                    atok_free(ctx);
                    return NULL;
                }
                (void)pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
                ctx->normalizers[i].compiled_re = re;
            }
        }
        for (uint32_t i = 0; i < num_pretok; ++i) {
            bool has_re = (ctx->pretokenizers[i].op_kind == ATOK_PRETOK_SPLIT_REGEX) ||
                          (ctx->pretokenizers[i].op_kind == ATOK_PRETOK_BYTE_LEVEL &&
                           (ctx->pretokenizers[i].flags & 2u) != 0);
            if (has_re) {
                int errcode = 0;
                PCRE2_SIZE erroff = 0;
                pcre2_code* re = pcre2_compile(
                    (PCRE2_SPTR)atok_pool_ptr(ctx->aux_pool, ctx->pretokenizers[i].arg0_off, ctx->pretokenizers[i].arg0_len),
                    (PCRE2_SIZE)ctx->pretokenizers[i].arg0_len,
                    PCRE2_UTF | PCRE2_UCP,
                    &errcode,
                    &erroff,
                    NULL
                );
                if (!re) {
                    atok_free(ctx);
                    return NULL;
                }
                (void)pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
                ctx->pretokenizers[i].compiled_re = re;
            }
        }
    }
#else
    if (needs_pcre2) {
        ctx->pcre2_missing = true;
    }
#endif

    return ctx;
}

/* Added token splitter (leftmost-longest, lstrip/rstrip/single_word) */
static bool atok_split_added_tokens(
    const AtokCtx* ctx,
    const uint8_t* text,
    size_t len,
    bool normalized_phase,
    AtokSegVec* out
) {
    out->len = 0;
    if (len == 0) {
        return true;
    }
    const bool has_any = normalized_phase ? ctx->has_norm_added : ctx->has_raw_added;
    if (!has_any) {
        return atok_segvec_push(out, false, -1, 0, len);
    }
    const uint8_t* first_map = normalized_phase ? ctx->norm_added_first : ctx->raw_added_first;
    const AtokAddedBucket* buckets = normalized_phase ? ctx->norm_added_buckets : ctx->raw_added_buckets;

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < len) {
        uint8_t b = text[pos];
        if (!first_map[b]) {
            pos++;
            continue;
        }
        const AtokAddedBucket* bk = &buckets[b];
        int32_t matched_idx = -1;
        for (uint32_t k = 0; k < bk->count; ++k) {
            uint32_t aidx = bk->indices[k];
            const AtokAddedToken* tok = &ctx->added[aidx];
            if (pos + tok->len > len) {
                continue;
            }
            if (memcmp(text + pos, atok_pool_ptr(ctx->aux_pool, tok->off, tok->len), tok->len) != 0) {
                continue;
            }
            if ((tok->flags & ATOK_ADDED_SINGLE_WORD) != 0) {
                if (pos > 0) {
                    /* Walk back 1 UTF-8 char */
                    size_t p = pos - 1;
                    while (p > 0 && (text[p] & 0xC0u) == 0x80u) {
                        p--;
                    }
                    uint32_t prev_cp = 0;
                    atok_utf8_decode(text + p, pos - p, &prev_cp);
                    if (atok_is_word_char(prev_cp)) {
                        continue;
                    }
                }
                if (pos + tok->len < len) {
                    uint32_t next_cp = 0;
                    atok_utf8_decode(text + pos + tok->len, len - (pos + tok->len), &next_cp);
                    if (atok_is_word_char(next_cp)) {
                        continue;
                    }
                }
            }
            matched_idx = (int32_t)aidx;
            break;
        }
        if (matched_idx < 0) {
            pos++;
            continue;
        }

        const AtokAddedToken* m = &ctx->added[matched_idx];
        size_t seg_end = pos;
        if ((m->flags & ATOK_ADDED_LSTRIP) != 0) {
            while (seg_end > seg_start) {
                size_t p = seg_end - 1;
                while (p > seg_start && (text[p] & 0xC0u) == 0x80u) {
                    p--;
                }
                uint32_t cp = 0;
                atok_utf8_decode(text + p, seg_end - p, &cp);
                if (!atok_is_unicode_whitespace(cp)) {
                    break;
                }
                seg_end = p;
            }
        }
        if (seg_end > seg_start) {
            if (!atok_segvec_push(out, false, -1, seg_start, seg_end - seg_start)) {
                return false;
            }
        }
        if (!atok_segvec_push(out, true, m->id, pos, m->len)) {
            return false;
        }
        pos += m->len;
        if ((m->flags & ATOK_ADDED_RSTRIP) != 0) {
            while (pos < len) {
                uint32_t cp = 0;
                size_t clen = atok_utf8_decode(text + pos, len - pos, &cp);
                if (!atok_is_unicode_whitespace(cp)) {
                    break;
                }
                pos += clen;
            }
        }
        seg_start = pos;
    }

    if (seg_start < len) {
        if (!atok_segvec_push(out, false, -1, seg_start, len - seg_start)) {
            return false;
        }
    }
    return true;
}

/* NFC normalization (UAX #15 with binary-searched tables + algorithmic Hangul) */
static uint32_t atok_nfc_get_ccc(const AtokCtx* ctx, uint32_t cp) {
    uint32_t lo = 0, hi = ctx->nfc_ccc_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        uint32_t mcp = ctx->nfc_ccc[mid].cp;
        if (mcp == cp) return ctx->nfc_ccc[mid].ccc;
        if (mcp < cp) lo = mid + 1u;
        else hi = mid;
    }
    return 0;
}

static const AtokNfcDecomp* atok_nfc_find_decomp(const AtokCtx* ctx, uint32_t cp) {
    uint32_t lo = 0, hi = ctx->nfc_decomp_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        uint32_t mcp = ctx->nfc_decomp[mid].cp;
        if (mcp == cp) return &ctx->nfc_decomp[mid];
        if (mcp < cp) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

static uint32_t atok_nfc_compose_pair(const AtokCtx* ctx, uint32_t a, uint32_t b) {
    /* Hangul algorithmic composition */
    if (a >= 0x1100u && a <= 0x1112u && b >= 0x1161u && b <= 0x1175u) {
        return 0xAC00u + ((a - 0x1100u) * 21u + (b - 0x1161u)) * 28u;
    }
    if (a >= 0xAC00u && a <= 0xD7A3u && ((a - 0xAC00u) % 28u) == 0u &&
        b >= 0x11A8u && b <= 0x11C2u) {
        return a + (b - 0x11A7u);
    }
    uint32_t lo = 0, hi = ctx->nfc_comp_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        uint32_t f = ctx->nfc_comp[mid].first;
        uint32_t s = ctx->nfc_comp[mid].second;
        if (f == a && s == b) return ctx->nfc_comp[mid].composed;
        if (f < a || (f == a && s < b)) lo = mid + 1u;
        else hi = mid;
    }
    return 0;
}

static bool atok_apply_nfc(const AtokCtx* ctx, const uint8_t* in, size_t in_len, AtokBuf* out, AtokThreadScratch* sc) {
    out->len = 0;
    if (in_len == 0) {
        return true;
    }
    if (atok_is_all_ascii(in, in_len)) {
        return atok_buf_append(out, in, in_len);
    }

    if (in_len > (SIZE_MAX / sizeof(uint32_t) - 16u) / 4u) {
        return false;
    }
    size_t max_cps = in_len * 4u + 16u;
    if (sc->nfc_cps_cap < max_cps) {
        uint32_t* np = (uint32_t*)realloc(sc->nfc_cps, max_cps * sizeof(uint32_t));
        uint32_t* nc = (uint32_t*)realloc(sc->nfc_ccc_buf, max_cps * sizeof(uint32_t));
        if (!np || !nc) {
            if (np) sc->nfc_cps = np;
            if (nc) sc->nfc_ccc_buf = nc;
            return false;
        }
        sc->nfc_cps = np;
        sc->nfc_ccc_buf = nc;
        sc->nfc_cps_cap = max_cps;
        sc->nfc_ccc_cap = max_cps;
    }

    /* 1. Canonical decomposition (NFD) */
    size_t n = 0;
    size_t pos = 0;
    while (pos < in_len) {
        uint32_t cp = 0;
        pos += atok_utf8_decode(in + pos, in_len - pos, &cp);
        if (cp >= 0xAC00u && cp <= 0xD7A3u) {
            uint32_t sidx = cp - 0xAC00u;
            uint32_t l = 0x1100u + sidx / 588u;
            uint32_t v = 0x1161u + (sidx % 588u) / 28u;
            uint32_t t = sidx % 28u;
            sc->nfc_cps[n++] = l;
            sc->nfc_cps[n++] = v;
            if (t > 0) sc->nfc_cps[n++] = 0x11A7u + t;
        } else if (cp < 0x80u) {
            sc->nfc_cps[n++] = cp;
        } else {
            const AtokNfcDecomp* d = atok_nfc_find_decomp(ctx, cp);
            if (d) {
                for (uint32_t k = 0; k < d->len; ++k) {
                    sc->nfc_cps[n++] = d->nfd[k];
                }
            } else {
                sc->nfc_cps[n++] = cp;
            }
        }
    }

    /* 2. Canonical ordering */
    for (size_t i = 0; i < n; ++i) {
        sc->nfc_ccc_buf[i] = (sc->nfc_cps[i] < 0x80u) ? 0u : atok_nfc_get_ccc(ctx, sc->nfc_cps[i]);
    }
    size_t i = 0;
    while (i < n) {
        if (sc->nfc_ccc_buf[i] == 0u) {
            i++;
            continue;
        }
        size_t start = i;
        while (i < n && sc->nfc_ccc_buf[i] > 0u) {
            i++;
        }
        /* Stable insertion sort on [start..i) */
        for (size_t j = start + 1; j < i; ++j) {
            uint32_t cp_v = sc->nfc_cps[j];
            uint32_t cc_v = sc->nfc_ccc_buf[j];
            size_t k = j;
            while (k > start && sc->nfc_ccc_buf[k - 1] > cc_v) {
                sc->nfc_cps[k] = sc->nfc_cps[k - 1];
                sc->nfc_ccc_buf[k] = sc->nfc_ccc_buf[k - 1];
                k--;
            }
            sc->nfc_cps[k] = cp_v;
            sc->nfc_ccc_buf[k] = cc_v;
        }
    }

    /* 3. Canonical composition */
    size_t out_n = 0;
    size_t starter_idx = SIZE_MAX;
    uint32_t last_cc = 0;
    for (size_t idx = 0; idx < n; ++idx) {
        uint32_t ch = sc->nfc_cps[idx];
        uint32_t cc = sc->nfc_ccc_buf[idx];
        if (starter_idx != SIZE_MAX && (last_cc == 0u || last_cc < cc)) {
            uint32_t comp = atok_nfc_compose_pair(ctx, sc->nfc_cps[starter_idx], ch);
            if (comp != 0u) {
                sc->nfc_cps[starter_idx] = comp;
                continue;
            }
        }
        if (cc == 0u) {
            starter_idx = out_n;
            last_cc = 0u;
        } else {
            last_cc = cc;
        }
        sc->nfc_cps[out_n++] = ch;
    }

    /* 4. Encode UTF-8 */
    for (size_t idx = 0; idx < out_n; ++idx) {
        uint8_t tmp[4];
        size_t w = atok_utf8_encode(sc->nfc_cps[idx], tmp);
        if (!atok_buf_append(out, tmp, w)) {
            return false;
        }
    }
    return true;
}

/* Unicode combining/extend character check for SentencePiece Precompiled grapheme clustering */
static bool atok_is_grapheme_control(uint32_t cp) {
    return cp < 0x20u || cp == 0x7Fu || (cp >= 0x80u && cp <= 0x9Fu) ||
           cp == 0x2028u || cp == 0x2029u;
}

static bool atok_is_combining_extend(uint32_t cp) {
    if (cp < 0x0300u) return false;
    if (cp <= 0x036Fu) return true;  /* Combining Diacritical Marks */
    if (cp >= 0x0483u && cp <= 0x0489u) return true;
    if (cp >= 0x0591u && cp <= 0x05BDu) return true;
    if (cp == 0x05BFu || cp == 0x05C1u || cp == 0x05C2u || cp == 0x05C4u || cp == 0x05C5u || cp == 0x05C7u) return true;
    if (cp >= 0x0610u && cp <= 0x061Au) return true;
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true;
    if (cp == 0x0670u) return true;
    if (cp >= 0x06D6u && cp <= 0x06DCu) return true;
    if (cp >= 0x06DFu && cp <= 0x06E4u) return true;
    if (cp >= 0x06E7u && cp <= 0x06E8u) return true;
    if (cp >= 0x06EAu && cp <= 0x06EDu) return true;
    if (cp >= 0x0900u && cp <= 0x0903u) return true;  /* Devanagari */
    if (cp >= 0x093Au && cp <= 0x094Fu) return true;
    if (cp >= 0x0951u && cp <= 0x0957u) return true;
    if (cp >= 0x0962u && cp <= 0x0963u) return true;
    if (cp >= 0x1AB0u && cp <= 0x1AFFu) return true;
    if (cp >= 0x1DC0u && cp <= 0x1DFFu) return true;
    if (cp >= 0x20D0u && cp <= 0x20FFu) return true;
    if (cp >= 0xFE00u && cp <= 0xFE0Fu) return true;  /* Variation Selectors */
    if (cp >= 0xFE20u && cp <= 0xFE2Fu) return true;  /* Combining Half Marks */
    if (cp == 0x200Cu || cp == 0x200Du) return true;  /* ZWNJ / ZWJ */
    return false;
}

/* Return the FIRST Darts trie prefix match (matching HF tokenizers Precompiled::transform results[0])
 * along with its exact matched byte length. */
static bool atok_darts_first_prefix(
    const uint8_t* arr_base,
    uint32_t arr_len,
    uint32_t root_pos,
    const uint8_t* s,
    size_t slen,
    uint32_t* out_val,
    size_t* out_matched_len
) {
    uint32_t node_pos = root_pos;
    for (size_t k = 0; k < slen; ++k) {
        uint8_t b = s[k];
        if (b == 0) {
            break;
        }
        node_pos ^= (uint32_t)b;
        if (node_pos >= arr_len) {
            break;
        }
        uint32_t u = atok_rd_u32(arr_base + (size_t)node_pos * 4u);
        if ((u & ((1u << 31) | 0xFFu)) != (uint32_t)b) {
            break;
        }
        node_pos ^= (u >> 10) << ((u & (1u << 9)) >> 6);
        if ((u & (1u << 8)) != 0u) {
            if (node_pos >= arr_len) {
                break;
            }
            uint32_t leaf = atok_rd_u32(arr_base + (size_t)node_pos * 4u);
            *out_val = leaf & ((1u << 31) - 1u);
            if (out_matched_len) {
                *out_matched_len = k + 1u;
            }
            return true;
        }
    }
    return false;
}

/* SentencePiece Precompiled Darts-clone normalizer (matches HF tokenizers precompiled.rs exactly) */
static bool atok_apply_precompiled(const uint8_t* blob, size_t blob_len, const uint8_t* in, size_t in_len, AtokBuf* out) {
    out->len = 0;
    if (in_len == 0) {
        return true;
    }
    if (blob_len < 4) {
        return false;
    }
    uint32_t trie_bytes = atok_rd_u32(blob);
    if (trie_bytes == 0 || (trie_bytes % 4u) != 0 || 4u + (size_t)trie_bytes > blob_len) {
        return false;
    }
    uint32_t arr_len = trie_bytes / 4u;
    const uint8_t* arr_base = blob + 4;
    const uint8_t* norm_pool = blob + 4 + trie_bytes;
    size_t norm_pool_len = blob_len - 4u - (size_t)trie_bytes;

    uint32_t root_unit = atok_rd_u32(arr_base);
    uint32_t root_pos = (root_unit >> 10) << ((root_unit & (1u << 9)) >> 6);

    size_t i = 0;
    while (i < in_len) {
        /* Advance one UAX #29 extended grapheme cluster (CRLF pair; control break) */
        size_t g_start = i;
        uint32_t cp0 = 0;
        size_t cl0 = atok_utf8_decode(in + i, in_len - i, &cp0);
        size_t g_end = i + cl0;
        if (cl0 == 1 && in[i] == '\r' && g_end < in_len && in[g_end] == '\n') {
            g_end++;
        } else if (!atok_is_grapheme_control(cp0)) {
            while (g_end < in_len && in[g_end] >= 0x80u) {
                uint32_t ncp = 0;
                size_t ncl = atok_utf8_decode(in + g_end, in_len - g_end, &ncp);
                if (!atok_is_combining_extend(ncp)) {
                    break;
                }
                g_end += ncl;
            }
        }
        size_t g_len = g_end - g_start;

        bool handled = false;
        if (g_len < 6u) {
            uint32_t val = 0;
            size_t matched_len = 0;
            if (atok_darts_first_prefix(arr_base, arr_len, root_pos, in + g_start, g_len, &val, &matched_len) &&
                matched_len > 0u &&
                (size_t)val < norm_pool_len) {
                const uint8_t* rep = norm_pool + val;
                size_t max_r = norm_pool_len - (size_t)val;
                size_t rlen = 0;
                while (rlen < max_r && rep[rlen] != 0) rlen++;
                if (!atok_buf_append(out, rep, rlen)) return false;
                handled = true;
            }
        }
        if (!handled) {
            /* Fall back to per-character Darts lookup */
            size_t p = g_start;
            while (p < g_end) {
                size_t cl = atok_utf8_char_len(in + p, g_end - p);
                uint32_t val = 0;
                size_t matched_len = 0;
                if (atok_darts_first_prefix(arr_base, arr_len, root_pos, in + p, cl, &val, &matched_len) &&
                    matched_len == cl &&
                    (size_t)val < norm_pool_len) {
                    const uint8_t* rep = norm_pool + val;
                    size_t max_r = norm_pool_len - (size_t)val;
                    size_t rlen = 0;
                    while (rlen < max_r && rep[rlen] != 0) rlen++;
                    if (!atok_buf_append(out, rep, rlen)) return false;
                } else {
                    if (!atok_buf_append(out, in + p, cl)) return false;
                }
                p += cl;
            }
        }
        i = g_end;
    }
    return true;
}

static bool atok_replace_string(
    const uint8_t* in, size_t in_len,
    const uint8_t* pat, size_t pat_len,
    const uint8_t* rep, size_t rep_len,
    AtokBuf* out
) {
    out->len = 0;
    if (pat_len == 0) {
        return atok_buf_append(out, in, in_len);
    }
    size_t pos = 0;
    while (pos < in_len) {
        size_t hit = atok_find_byte_simd(in + pos, in_len - pos, pat[0]);
        if (hit == in_len - pos) {
            return atok_buf_append(out, in + pos, in_len - pos);
        }
        size_t abs_hit = pos + hit;
        if (abs_hit + pat_len <= in_len && memcmp(in + abs_hit, pat, pat_len) == 0) {
            if (!atok_buf_append(out, in + pos, abs_hit - pos)) return false;
            if (!atok_buf_append(out, rep, rep_len)) return false;
            pos = abs_hit + pat_len;
        } else {
            if (!atok_buf_append(out, in + pos, (abs_hit - pos) + 1u)) return false;
            pos = abs_hit + 1u;
        }
    }
    return true;
}

static int atok_run_normalizers(
    const AtokCtx* ctx,
    const uint8_t* in,
    size_t in_len,
    AtokThreadScratch* sc,
    const uint8_t** out_ptr,
    size_t* out_len
) {
    if (ctx->num_normalizers == 0) {
        *out_ptr = in;
        *out_len = in_len;
        return 0;
    }
    sc->norm_a.len = 0;
    if (!atok_buf_append(&sc->norm_a, in, in_len)) {
        return ATOK_ERR_OOM;
    }
    AtokBuf* cur = &sc->norm_a;
    AtokBuf* nxt = &sc->norm_b;

    for (uint32_t i = 0; i < ctx->num_normalizers; ++i) {
        const AtokOp* op = &ctx->normalizers[i];
        nxt->len = 0;
        switch (op->op_kind) {
            case ATOK_NORM_NFC:
                if (!atok_apply_nfc(ctx, cur->data, cur->len, nxt, sc)) {
                    return ATOK_ERR_OOM;
                }
                break;
            case ATOK_NORM_REPLACE_STRING:
                if (!atok_replace_string(
                        cur->data, cur->len,
                        atok_pool_ptr(ctx->aux_pool, op->arg0_off, op->arg0_len), op->arg0_len,
                        atok_pool_ptr(ctx->aux_pool, op->arg1_off, op->arg1_len), op->arg1_len,
                        nxt)) {
                    return ATOK_ERR_OOM;
                }
                break;
            case ATOK_NORM_REPLACE_REGEX: {
#ifdef ATOK_HAVE_PCRE2
                if (!op->compiled_re) {
                    return ATOK_ERR_REGEX_FAILED;
                }
                const uint8_t* rep = atok_pool_ptr(ctx->aux_pool, op->arg1_off, op->arg1_len);
                size_t rep_len = op->arg1_len;
                size_t pos = 0;
                while (pos <= cur->len) {
                    int rc = pcre2_match(
                        op->compiled_re,
                        (PCRE2_SPTR)(cur->data ? cur->data : (const uint8_t*)""),
                        (PCRE2_SIZE)cur->len,
                        (PCRE2_SIZE)pos,
                        0,
                        sc->pcre_md,
                        NULL
                    );
                    if (rc == PCRE2_ERROR_NOMATCH) {
                        if (pos < cur->len && !atok_buf_append(nxt, cur->data + pos, cur->len - pos)) {
                            return ATOK_ERR_OOM;
                        }
                        break;
                    }
                    if (rc < 0) {
                        return ATOK_ERR_REGEX_FAILED;
                    }
                    PCRE2_SIZE* ov = pcre2_get_ovector_pointer(sc->pcre_md);
                    size_t m0 = (size_t)ov[0];
                    size_t m1 = (size_t)ov[1];
                    if (m0 > pos && !atok_buf_append(nxt, cur->data + pos, m0 - pos)) {
                        return ATOK_ERR_OOM;
                    }
                    if (!atok_buf_append(nxt, rep, rep_len)) {
                        return ATOK_ERR_OOM;
                    }
                    if (m1 == m0) {
                        if (m0 >= cur->len) break;
                        size_t cl = atok_utf8_char_len(cur->data + m0, cur->len - m0);
                        if (!atok_buf_append(nxt, cur->data + m0, cl)) return ATOK_ERR_OOM;
                        pos = m0 + cl;
                    } else {
                        pos = m1;
                    }
                }
                break;
#else
                return ATOK_ERR_NO_PCRE2;
#endif
            }
            case ATOK_NORM_PREPEND:
                if (cur->len > 0) {
                    if (!atok_buf_append(nxt, atok_pool_ptr(ctx->aux_pool, op->arg0_off, op->arg0_len), op->arg0_len) ||
                        !atok_buf_append(nxt, cur->data, cur->len)) {
                        return ATOK_ERR_OOM;
                    }
                }
                break;
            case ATOK_NORM_STRIP: {
                size_t s = 0, e = cur->len;
                if ((op->flags & 1u) != 0u) {
                    while (s < e) {
                        uint32_t cp = 0;
                        size_t cl = atok_utf8_decode(cur->data + s, e - s, &cp);
                        if (!atok_is_unicode_whitespace(cp)) break;
                        s += cl;
                    }
                }
                if ((op->flags & 2u) != 0u) {
                    while (e > s) {
                        size_t p = e - 1;
                        while (p > s && (cur->data[p] & 0xC0u) == 0x80u) p--;
                        uint32_t cp = 0;
                        atok_utf8_decode(cur->data + p, e - p, &cp);
                        if (!atok_is_unicode_whitespace(cp)) break;
                        e = p;
                    }
                }
                if (e > s && !atok_buf_append(nxt, cur->data + s, e - s)) {
                    return ATOK_ERR_OOM;
                }
                break;
            }
            case ATOK_NORM_PRECOMPILED:
                if (!atok_apply_precompiled(atok_pool_ptr(ctx->aux_pool, op->arg0_off, op->arg0_len), op->arg0_len, cur->data, cur->len, nxt)) {
                    return ATOK_ERR_INVALID_TABLE;
                }
                break;
            default:
                return ATOK_ERR_INVALID_TABLE;
        }
        AtokBuf* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    *out_ptr = cur->data;
    *out_len = cur->len;
    return 0;
}

/* Generic Split emitter supporting all 5 HF behaviors + invert */
typedef struct {
    size_t start;
    size_t end;
    bool is_match;
} AtokSplitSpan;

static bool atok_emit_split_spans(
    const uint8_t* piece,
    const AtokSplitSpan* spans,
    size_t num_spans,
    uint32_t behavior,
    bool invert,
    AtokBuf* dst_buf,
    AtokSliceVec* dst_slices
) {
    if (num_spans == 0) {
        return true;
    }
    /* When invert is true, flip is_match */
    if (behavior == ATOK_SPLIT_ISOLATED) {
        for (size_t i = 0; i < num_spans; ++i) {
            if (spans[i].end > spans[i].start) {
                size_t off = dst_buf->len;
                size_t ln = spans[i].end - spans[i].start;
                if (!atok_buf_append(dst_buf, piece + spans[i].start, ln) ||
                    !atok_slicevec_push(dst_slices, off, ln)) {
                    return false;
                }
            }
        }
        return true;
    }
    if (behavior == ATOK_SPLIT_REMOVED) {
        for (size_t i = 0; i < num_spans; ++i) {
            bool matched = invert ? !spans[i].is_match : spans[i].is_match;
            if (!matched && spans[i].end > spans[i].start) {
                size_t off = dst_buf->len;
                size_t ln = spans[i].end - spans[i].start;
                if (!atok_buf_append(dst_buf, piece + spans[i].start, ln) ||
                    !atok_slicevec_push(dst_slices, off, ln)) {
                    return false;
                }
            }
        }
        return true;
    }
    if (behavior == ATOK_SPLIT_MERGED_WITH_PREVIOUS) {
        bool have_prev = false;
        size_t cur_s = 0;
        size_t cur_e = 0;
        bool prev_matched = false;
        for (size_t i = 0; i < num_spans; ++i) {
            bool matched = invert ? !spans[i].is_match : spans[i].is_match;
            size_t s = spans[i].start;
            size_t e = spans[i].end;
            if (have_prev && matched && !prev_matched) {
                /* Extend the immediately preceding unmatched span (never merge two consecutive
                 * matched spans together, matching HF tokenizers MergedWithPrevious). */
                cur_e = e;
                prev_matched = true;
            } else {
                if (have_prev && cur_e > cur_s) {
                    size_t off = dst_buf->len;
                    size_t ln = cur_e - cur_s;
                    if (!atok_buf_append(dst_buf, piece + cur_s, ln) ||
                        !atok_slicevec_push(dst_slices, off, ln)) {
                        return false;
                    }
                }
                cur_s = s;
                cur_e = e;
                prev_matched = matched;
                have_prev = true;
            }
        }
        if (have_prev && cur_e > cur_s) {
            size_t off = dst_buf->len;
            size_t ln = cur_e - cur_s;
            if (!atok_buf_append(dst_buf, piece + cur_s, ln) ||
                !atok_slicevec_push(dst_slices, off, ln)) {
                return false;
            }
        }
        return true;
    }
    if (behavior == ATOK_SPLIT_MERGED_WITH_NEXT) {
        size_t i = 0;
        while (i < num_spans) {
            bool matched = invert ? !spans[i].is_match : spans[i].is_match;
            size_t s = spans[i].start;
            size_t e = spans[i].end;
            if (matched && i + 1 < num_spans) {
                bool next_matched = invert ? !spans[i + 1].is_match : spans[i + 1].is_match;
                if (!next_matched) {
                    e = spans[i + 1].end;
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
            if (e > s) {
                size_t off = dst_buf->len;
                size_t ln = e - s;
                if (!atok_buf_append(dst_buf, piece + s, ln) ||
                    !atok_slicevec_push(dst_slices, off, ln)) {
                    return false;
                }
            }
        }
        return true;
    }
    /* ATOK_SPLIT_CONTIGUOUS: coalesce consecutive spans sharing the same match flag
     * (invariant under invert, preserving zero-width match boundaries before dropping empties). */
    size_t i = 0;
    while (i < num_spans) {
        bool run_match = spans[i].is_match;
        size_t s = spans[i].start;
        size_t e = spans[i].end;
        i++;
        while (i < num_spans && spans[i].is_match == run_match) {
            e = spans[i].end;
            i++;
        }
        if (e > s) {
            size_t off = dst_buf->len;
            size_t ln = e - s;
            if (!atok_buf_append(dst_buf, piece + s, ln) ||
                !atok_slicevec_push(dst_slices, off, ln)) {
                return false;
            }
        }
    }
    return true;
}

static int atok_split_piece_regex(
    const AtokOp* op,
    const uint8_t* piece,
    size_t piece_len,
    uint32_t behavior,
    bool invert,
    AtokThreadScratch* sc,
    AtokBuf* dst_buf,
    AtokSliceVec* dst_slices
) {
#ifdef ATOK_HAVE_PCRE2
    if (!op->compiled_re) {
        return ATOK_ERR_REGEX_FAILED;
    }
    if (piece_len == 0) {
        return 0;
    }
    /* Fast path for Isolated (most common: Qwen3/Llama3/GPT-2) without span array allocation */
    if (behavior == ATOK_SPLIT_ISOLATED) {
        size_t pos = 0;
        size_t search_pos = 0;
        while (pos < piece_len) {
            int rc = (search_pos <= piece_len)
                ? pcre2_match(
                      op->compiled_re,
                      (PCRE2_SPTR)piece,
                      (PCRE2_SIZE)piece_len,
                      (PCRE2_SIZE)search_pos,
                      0,
                      sc->pcre_md,
                      NULL
                  )
                : PCRE2_ERROR_NOMATCH;
            if (rc == PCRE2_ERROR_NOMATCH) {
                size_t off = dst_buf->len;
                size_t ln = piece_len - pos;
                if (!atok_buf_append(dst_buf, piece + pos, ln) ||
                    !atok_slicevec_push(dst_slices, off, ln)) {
                    return ATOK_ERR_OOM;
                }
                break;
            }
            if (rc < 0) {
                return ATOK_ERR_REGEX_FAILED;
            }
            PCRE2_SIZE* ov = pcre2_get_ovector_pointer(sc->pcre_md);
            size_t m0 = (size_t)ov[0];
            size_t m1 = (size_t)ov[1];
            if (m0 > pos) {
                size_t off = dst_buf->len;
                size_t ln = m0 - pos;
                if (!atok_buf_append(dst_buf, piece + pos, ln) ||
                    !atok_slicevec_push(dst_slices, off, ln)) {
                    return ATOK_ERR_OOM;
                }
            }
            if (m1 > m0) {
                size_t off = dst_buf->len;
                size_t ln = m1 - m0;
                if (!atok_buf_append(dst_buf, piece + m0, ln) ||
                    !atok_slicevec_push(dst_slices, off, ln)) {
                    return ATOK_ERR_OOM;
                }
                pos = m1;
                search_pos = m1;
            } else {
                pos = m0;
                if (m0 >= piece_len) {
                    break;
                }
                search_pos = m0 + atok_utf8_char_len(piece + m0, piece_len - m0);
            }
        }
        return 0;
    }

    const size_t max_spans = SIZE_MAX / sizeof(AtokSplitSpan);
    size_t cap = 32;
    size_t count = 0;
    AtokSplitSpan* spans = (AtokSplitSpan*)malloc(cap * sizeof(AtokSplitSpan));
    if (!spans) return ATOK_ERR_OOM;

    size_t pos = 0;
    size_t search_pos = 0;
    while (pos < piece_len) {
        int rc = (search_pos <= piece_len)
            ? pcre2_match(
                  op->compiled_re,
                  (PCRE2_SPTR)piece,
                  (PCRE2_SIZE)piece_len,
                  (PCRE2_SIZE)search_pos,
                  0,
                  sc->pcre_md,
                  NULL
              )
            : PCRE2_ERROR_NOMATCH;
        if (rc == PCRE2_ERROR_NOMATCH) {
            if (count + 1 > cap) {
                if (cap > max_spans / 2u) { free(spans); return ATOK_ERR_OOM; }
                cap *= 2u;
                AtokSplitSpan* ns = (AtokSplitSpan*)realloc(spans, cap * sizeof(AtokSplitSpan));
                if (!ns) { free(spans); return ATOK_ERR_OOM; }
                spans = ns;
            }
            spans[count].start = pos;
            spans[count].end = piece_len;
            spans[count].is_match = false;
            count++;
            break;
        }
        if (rc < 0) {
            free(spans);
            return ATOK_ERR_REGEX_FAILED;
        }
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(sc->pcre_md);
        size_t m0 = (size_t)ov[0];
        size_t m1 = (size_t)ov[1];
        if (count + 2 > cap) {
            if (cap > max_spans / 2u) { free(spans); return ATOK_ERR_OOM; }
            cap *= 2u;
            AtokSplitSpan* ns = (AtokSplitSpan*)realloc(spans, cap * sizeof(AtokSplitSpan));
            if (!ns) { free(spans); return ATOK_ERR_OOM; }
            spans = ns;
        }
        if (m0 > pos) {
            spans[count].start = pos;
            spans[count].end = m0;
            spans[count].is_match = false;
            count++;
        }
        if (m1 > m0) {
            spans[count].start = m0;
            spans[count].end = m1;
            spans[count].is_match = true;
            count++;
            pos = m1;
            search_pos = m1;
        } else {
            if (m0 > pos) {
                /* Preserve zero-width match boundary so Split behaviors (notably
                 * Contiguous/MergedWith* with invert=true) never coalesce across it. */
                spans[count].start = m0;
                spans[count].end = m0;
                spans[count].is_match = true;
                count++;
            }
            pos = m0;
            if (m0 >= piece_len) {
                break;
            }
            search_pos = m0 + atok_utf8_char_len(piece + m0, piece_len - m0);
        }
    }
    bool ok = atok_emit_split_spans(piece, spans, count, behavior, invert, dst_buf, dst_slices);
    free(spans);
    return ok ? 0 : ATOK_ERR_OOM;
#else
    (void)op; (void)piece; (void)piece_len; (void)behavior; (void)invert;
    (void)sc; (void)dst_buf; (void)dst_slices;
    return ATOK_ERR_NO_PCRE2;
#endif
}

static int atok_split_piece_string(
    const uint8_t* piece,
    size_t piece_len,
    const uint8_t* pat,
    size_t pat_len,
    uint32_t behavior,
    bool invert,
    AtokBuf* dst_buf,
    AtokSliceVec* dst_slices
) {
    if (piece_len == 0) {
        return 0;
    }
    if (pat_len == 0) {
        size_t off = dst_buf->len;
        if (!atok_buf_append(dst_buf, piece, piece_len) ||
            !atok_slicevec_push(dst_slices, off, piece_len)) {
            return ATOK_ERR_OOM;
        }
        return 0;
    }

    const size_t max_spans = SIZE_MAX / sizeof(AtokSplitSpan);
    size_t cap = 32;
    size_t count = 0;
    AtokSplitSpan* spans = (AtokSplitSpan*)malloc(cap * sizeof(AtokSplitSpan));
    if (!spans) return ATOK_ERR_OOM;

    size_t pos = 0;
    while (pos < piece_len) {
        size_t search = pos;
        size_t found = piece_len;
        while (search + pat_len <= piece_len) {
            size_t rel = atok_find_byte_simd(piece + search, piece_len - search, pat[0]);
            if (rel == piece_len - search) break;
            size_t cand = search + rel;
            if (cand + pat_len <= piece_len && memcmp(piece + cand, pat, pat_len) == 0) {
                found = cand;
                break;
            }
            search = cand + 1u;
        }
        if (count + 2 > cap) {
            if (cap > max_spans / 2u) { free(spans); return ATOK_ERR_OOM; }
            cap *= 2u;
            AtokSplitSpan* ns = (AtokSplitSpan*)realloc(spans, cap * sizeof(AtokSplitSpan));
            if (!ns) { free(spans); return ATOK_ERR_OOM; }
            spans = ns;
        }
        if (found == piece_len) {
            spans[count].start = pos;
            spans[count].end = piece_len;
            spans[count].is_match = false;
            count++;
            break;
        }
        if (found > pos) {
            spans[count].start = pos;
            spans[count].end = found;
            spans[count].is_match = false;
            count++;
        }
        spans[count].start = found;
        spans[count].end = found + pat_len;
        spans[count].is_match = true;
        count++;
        pos = found + pat_len;
    }

    bool ok = atok_emit_split_spans(piece, spans, count, behavior, invert, dst_buf, dst_slices);
    free(spans);
    return ok ? 0 : ATOK_ERR_OOM;
}

static int atok_run_pretokenizers(
    const AtokCtx* ctx,
    const uint8_t* seg,
    size_t seg_len,
    bool is_first_doc_seg,
    AtokThreadScratch* sc,
    AtokBuf** out_buf,
    AtokSliceVec** out_slices
) {
    sc->piece_buf_a.len = 0;
    sc->slices_a.len = 0;
    if (seg_len == 0) {
        *out_buf = &sc->piece_buf_a;
        *out_slices = &sc->slices_a;
        return 0;
    }
    if (!atok_buf_append(&sc->piece_buf_a, seg, seg_len) ||
        !atok_slicevec_push(&sc->slices_a, 0, seg_len)) {
        return ATOK_ERR_OOM;
    }

    AtokBuf* cur_b = &sc->piece_buf_a;
    AtokSliceVec* cur_s = &sc->slices_a;
    AtokBuf* nxt_b = &sc->piece_buf_b;
    AtokSliceVec* nxt_s = &sc->slices_b;

    for (uint32_t oi = 0; oi < ctx->num_pretokenizers; ++oi) {
        const AtokOp* op = &ctx->pretokenizers[oi];
        nxt_b->len = 0;
        nxt_s->len = 0;

        for (size_t pi = 0; pi < cur_s->len; ++pi) {
            const uint8_t* piece = cur_b->data + cur_s->items[pi].off;
            size_t plen = cur_s->items[pi].len;
            if (plen == 0) continue;

            switch (op->op_kind) {
                case ATOK_PRETOK_SPLIT_REGEX: {
                    uint32_t beh = op->flags & 0x0Fu;
                    bool inv = (op->flags & 16u) != 0u;
                    int rc = atok_split_piece_regex(op, piece, plen, beh, inv, sc, nxt_b, nxt_s);
                    if (rc != 0) return rc;
                    break;
                }
                case ATOK_PRETOK_SPLIT_STRING: {
                    uint32_t beh = op->flags & 0x0Fu;
                    bool inv = (op->flags & 16u) != 0u;
                    int rc = atok_split_piece_string(
                        piece, plen,
                        atok_pool_ptr(ctx->aux_pool, op->arg0_off, op->arg0_len), op->arg0_len,
                        beh, inv, nxt_b, nxt_s
                    );
                    if (rc != 0) return rc;
                    break;
                }
                case ATOK_PRETOK_BYTE_LEVEL: {
                    bool add_prefix_space = (op->flags & 1u) != 0u;
                    bool use_regex = (op->flags & 2u) != 0u;
                    /* Optional prefix space on first piece if doesn't start with ' ' */
                    AtokBuf tmp_in;
                    memset(&tmp_in, 0, sizeof(tmp_in));
                    const uint8_t* work_ptr = piece;
                    size_t work_len = plen;
                    if (add_prefix_space && pi == 0 && piece[0] != ' ') {
                        uint8_t sp = ' ';
                        if (!atok_buf_append(&tmp_in, &sp, 1) ||
                            !atok_buf_append(&tmp_in, piece, plen)) {
                            atok_buf_free(&tmp_in);
                            return ATOK_ERR_OOM;
                        }
                        work_ptr = tmp_in.data;
                        work_len = tmp_in.len;
                    }
                    if (use_regex) {
                        AtokBuf reg_b;
                        AtokSliceVec reg_s;
                        memset(&reg_b, 0, sizeof(reg_b));
                        memset(&reg_s, 0, sizeof(reg_s));
                        int rc = atok_split_piece_regex(
                            op, work_ptr, work_len, ATOK_SPLIT_ISOLATED, false, sc, &reg_b, &reg_s
                        );
                        atok_buf_free(&tmp_in);
                        if (rc != 0) {
                            atok_buf_free(&reg_b);
                            atok_slicevec_free(&reg_s);
                            return rc;
                        }
                        for (size_t ri = 0; ri < reg_s.len; ++ri) {
                            const uint8_t* rp = reg_b.data + reg_s.items[ri].off;
                            size_t rlen = reg_s.items[ri].len;
                            size_t off = nxt_b->len;
                            for (size_t bi = 0; bi < rlen; ++bi) {
                                const AtokByteUtf8* m = &ctx->byte_level_utf8[rp[bi]];
                                if (!atok_buf_append(nxt_b, m->bytes, m->len)) {
                                    atok_buf_free(&reg_b);
                                    atok_slicevec_free(&reg_s);
                                    return ATOK_ERR_OOM;
                                }
                            }
                            if (!atok_slicevec_push(nxt_s, off, nxt_b->len - off)) {
                                atok_buf_free(&reg_b);
                                atok_slicevec_free(&reg_s);
                                return ATOK_ERR_OOM;
                            }
                        }
                        atok_buf_free(&reg_b);
                        atok_slicevec_free(&reg_s);
                    } else {
                        size_t off = nxt_b->len;
                        for (size_t bi = 0; bi < work_len; ++bi) {
                            const AtokByteUtf8* m = &ctx->byte_level_utf8[work_ptr[bi]];
                            if (!atok_buf_append(nxt_b, m->bytes, m->len)) {
                                atok_buf_free(&tmp_in);
                                return ATOK_ERR_OOM;
                            }
                        }
                        atok_buf_free(&tmp_in);
                        if (!atok_slicevec_push(nxt_s, off, nxt_b->len - off)) {
                            return ATOK_ERR_OOM;
                        }
                    }
                    break;
                }
                case ATOK_PRETOK_METASPACE: {
                    const uint8_t* rep = atok_pool_ptr(ctx->aux_pool, op->arg0_off, op->arg0_len);
                    size_t rep_len = op->arg0_len;
                    uint32_t scheme = op->flags & 3u;
                    bool do_split = (op->flags & 4u) != 0u;
                    bool prepend = false;
                    if (scheme == ATOK_PREPEND_ALWAYS) {
                        prepend = true;
                    } else if (scheme == ATOK_PREPEND_FIRST) {
                        prepend = (is_first_doc_seg && pi == 0);
                    }
                    /* Build metaspace-transformed string */
                    AtokBuf ms;
                    memset(&ms, 0, sizeof(ms));
                    bool starts_with_rep = (rep_len > 0 && plen >= rep_len && memcmp(piece, rep, rep_len) == 0);
                    if (prepend && !starts_with_rep && piece[0] != ' ') {
                        if (!atok_buf_append(&ms, rep, rep_len)) {
                            atok_buf_free(&ms);
                            return ATOK_ERR_OOM;
                        }
                    }
                    /* Replace ASCII ' ' with replacement */
                    uint8_t sp = ' ';
                    AtokBuf ms_rep;
                    memset(&ms_rep, 0, sizeof(ms_rep));
                    if (!atok_replace_string(piece, plen, &sp, 1, rep, rep_len, &ms_rep) ||
                        !atok_buf_append(&ms, ms_rep.data, ms_rep.len)) {
                        atok_buf_free(&ms_rep);
                        atok_buf_free(&ms);
                        return ATOK_ERR_OOM;
                    }
                    atok_buf_free(&ms_rep);

                    if (do_split && rep_len > 0) {
                        int rc = atok_split_piece_string(
                            ms.data, ms.len, rep, rep_len,
                            ATOK_SPLIT_MERGED_WITH_NEXT, false, nxt_b, nxt_s
                        );
                        atok_buf_free(&ms);
                        if (rc != 0) return rc;
                    } else {
                        size_t off = nxt_b->len;
                        if (!atok_buf_append(nxt_b, ms.data, ms.len) ||
                            !atok_slicevec_push(nxt_s, off, ms.len)) {
                            atok_buf_free(&ms);
                            return ATOK_ERR_OOM;
                        }
                        atok_buf_free(&ms);
                    }
                    break;
                }
                case ATOK_PRETOK_WHITESPACE_SPLIT: {
                    size_t pos = 0;
                    while (pos < plen) {
                        while (pos < plen) {
                            uint32_t cp = 0;
                            size_t cl = atok_utf8_decode(piece + pos, plen - pos, &cp);
                            if (!atok_is_unicode_whitespace(cp)) break;
                            pos += cl;
                        }
                        size_t start = pos;
                        while (pos < plen) {
                            uint32_t cp = 0;
                            size_t cl = atok_utf8_decode(piece + pos, plen - pos, &cp);
                            if (atok_is_unicode_whitespace(cp)) break;
                            pos += cl;
                        }
                        if (pos > start) {
                            size_t off = nxt_b->len;
                            if (!atok_buf_append(nxt_b, piece + start, pos - start) ||
                                !atok_slicevec_push(nxt_s, off, pos - start)) {
                                return ATOK_ERR_OOM;
                            }
                        }
                    }
                    break;
                }
                case ATOK_PRETOK_DIGITS: {
                    bool indiv = (op->flags & 1u) != 0u;
                    size_t pos = 0;
                    while (pos < plen) {
                        uint32_t cp = 0;
                        size_t cl = atok_utf8_decode(piece + pos, plen - pos, &cp);
                        if (atok_is_unicode_digit(cp)) {
                            if (indiv) {
                                size_t off = nxt_b->len;
                                if (!atok_buf_append(nxt_b, piece + pos, cl) ||
                                    !atok_slicevec_push(nxt_s, off, cl)) {
                                    return ATOK_ERR_OOM;
                                }
                                pos += cl;
                            } else {
                                size_t start = pos;
                                pos += cl;
                                while (pos < plen) {
                                    uint32_t cp2 = 0;
                                    size_t cl2 = atok_utf8_decode(piece + pos, plen - pos, &cp2);
                                    if (!atok_is_unicode_digit(cp2)) break;
                                    pos += cl2;
                                }
                                size_t off = nxt_b->len;
                                if (!atok_buf_append(nxt_b, piece + start, pos - start) ||
                                    !atok_slicevec_push(nxt_s, off, pos - start)) {
                                    return ATOK_ERR_OOM;
                                }
                            }
                        } else {
                            size_t start = pos;
                            pos += cl;
                            while (pos < plen) {
                                uint32_t cp2 = 0;
                                size_t cl2 = atok_utf8_decode(piece + pos, plen - pos, &cp2);
                                if (atok_is_unicode_digit(cp2)) break;
                                pos += cl2;
                            }
                            size_t off = nxt_b->len;
                            if (!atok_buf_append(nxt_b, piece + start, pos - start) ||
                                !atok_slicevec_push(nxt_s, off, pos - start)) {
                                return ATOK_ERR_OOM;
                            }
                        }
                    }
                    break;
                }
                default:
                    return ATOK_ERR_INVALID_TABLE;
            }
        }

        AtokBuf* tb = cur_b; cur_b = nxt_b; nxt_b = tb;
        AtokSliceVec* ts = cur_s; cur_s = nxt_s; nxt_s = ts;
    }

    *out_buf = cur_b;
    *out_slices = cur_s;
    return 0;
}

/* Min-heap operations for O(N log N) BPE merging (tie-break: leftmost left_pos) */
static bool atok_heap_less(const AtokHeapItem* a, const AtokHeapItem* b) {
    if (a->rank != b->rank) {
        return a->rank < b->rank;
    }
    return a->left_pos < b->left_pos;
}

static bool atok_heap_push(AtokThreadScratch* sc, size_t* heap_len, AtokHeapItem item) {
    if (*heap_len == sc->heap_cap) {
        const size_t max_elems = SIZE_MAX / sizeof(AtokHeapItem);
        if (sc->heap_cap > max_elems / 2u) {
            return false;
        }
        size_t ncap = sc->heap_cap ? sc->heap_cap * 2u : 256u;
        AtokHeapItem* nh = (AtokHeapItem*)realloc(sc->heap, ncap * sizeof(AtokHeapItem));
        if (!nh) return false;
        sc->heap = nh;
        sc->heap_cap = ncap;
    }
    size_t idx = (*heap_len)++;
    sc->heap[idx] = item;
    while (idx > 0) {
        size_t parent = (idx - 1u) / 2u;
        if (!atok_heap_less(&sc->heap[idx], &sc->heap[parent])) {
            break;
        }
        AtokHeapItem tmp = sc->heap[parent];
        sc->heap[parent] = sc->heap[idx];
        sc->heap[idx] = tmp;
        idx = parent;
    }
    return true;
}

static AtokHeapItem atok_heap_pop(AtokThreadScratch* sc, size_t* heap_len) {
    AtokHeapItem top = sc->heap[0];
    size_t n = --(*heap_len);
    if (n > 0) {
        sc->heap[0] = sc->heap[n];
        size_t idx = 0;
        for (;;) {
            size_t l = idx * 2u + 1u;
            size_t r = l + 1u;
            size_t best = idx;
            if (l < n && atok_heap_less(&sc->heap[l], &sc->heap[best])) best = l;
            if (r < n && atok_heap_less(&sc->heap[r], &sc->heap[best])) best = r;
            if (best == idx) break;
            AtokHeapItem tmp = sc->heap[idx];
            sc->heap[idx] = sc->heap[best];
            sc->heap[best] = tmp;
            idx = best;
        }
    }
    return top;
}

static int atok_encode_piece_bpe(
    const AtokCtx* ctx,
    const uint8_t* piece,
    size_t plen,
    AtokThreadScratch* sc,
    AtokI32Vec* out_ids
) {
    if (plen == 0) {
        return 0;
    }

    /* Thread-local piece memoization cache (pieces <= 128 bytes) */
    uint64_t piece_hash = 0;
    size_t memo_slot = 0;
    if (plen <= ATOK_MEMO_MAX_KEY) {
        piece_hash = atok_fnv1a_bytes(piece, plen);
        memo_slot = (size_t)piece_hash & (ATOK_MEMO_SLOTS - 1u);
        const AtokMemoEntry* me = &sc->memo[memo_slot];
        if (me->key_len == plen && me->hash == piece_hash && me->num_ids > 0 &&
            memcmp(me->key, piece, plen) == 0) {
            return atok_i32vec_append(out_ids, me->ids, me->num_ids) ? 0 : ATOK_ERR_OOM;
        }
    }

    /* Fast path: if ignore_merges is enabled and whole piece is in vocab */
    if ((ctx->flags & ATOK_FLAG_IGNORE_MERGES) != 0u) {
        int32_t whole_id = (plen <= ATOK_MEMO_MAX_KEY)
            ? atok_vocab_lookup_hash(ctx, piece, plen, piece_hash)
            : atok_vocab_lookup(ctx, piece, plen);
        if (whole_id >= 0) {
            if (!atok_i32vec_push(out_ids, whole_id)) return ATOK_ERR_OOM;
            if (plen <= ATOK_MEMO_MAX_KEY) {
                AtokMemoEntry* me = &sc->memo[memo_slot];
                me->hash = piece_hash;
                me->key_len = (uint16_t)plen;
                me->num_ids = 1;
                memcpy(me->key, piece, plen);
                me->ids[0] = whole_id;
            }
            return 0;
        }
    }

    /* Allocate at most plen nodes (worst case: 1 byte per node via byte_fallback) */
    const size_t max_bpe_nodes = SIZE_MAX / sizeof(AtokBpeNode);
    if (plen > max_bpe_nodes || plen > (size_t)0x7FFFFFFFu) {
        return ATOK_ERR_OOM;
    }
    if (sc->bpe_nodes_cap < plen) {
        size_t ncap = sc->bpe_nodes_cap ? sc->bpe_nodes_cap : 256u;
        while (ncap < plen) {
            if (ncap > max_bpe_nodes / 2u) {
                return ATOK_ERR_OOM;
            }
            ncap *= 2u;
        }
        AtokBpeNode* nn = (AtokBpeNode*)realloc(sc->bpe_nodes, ncap * sizeof(AtokBpeNode));
        if (!nn) return ATOK_ERR_OOM;
        sc->bpe_nodes = nn;
        sc->bpe_nodes_cap = ncap;
    }

    bool byte_fb = (ctx->flags & ATOK_FLAG_BYTE_FALLBACK) != 0u;
    bool fuse_unk = (ctx->flags & ATOK_FLAG_FUSE_UNK) != 0u;
    bool has_pending_unk = false;
    int32_t n_nodes = 0;
    size_t pos = 0;
    while (pos < plen) {
        size_t cl = atok_utf8_char_len(piece + pos, plen - pos);
        int32_t tid = atok_vocab_lookup(ctx, piece + pos, cl);
        if (tid >= 0) {
            if (has_pending_unk) {
                sc->bpe_nodes[n_nodes].id = ctx->unk_id;
                sc->bpe_nodes[n_nodes].prev = n_nodes - 1;
                sc->bpe_nodes[n_nodes].next = n_nodes + 1;
                sc->bpe_nodes[n_nodes].version = 0;
                sc->bpe_nodes[n_nodes].alive = true;
                n_nodes++;
                has_pending_unk = false;
            }
            sc->bpe_nodes[n_nodes].id = tid;
            sc->bpe_nodes[n_nodes].prev = n_nodes - 1;
            sc->bpe_nodes[n_nodes].next = n_nodes + 1;
            sc->bpe_nodes[n_nodes].version = 0;
            sc->bpe_nodes[n_nodes].alive = true;
            n_nodes++;
        } else {
            bool emitted_bytes = false;
            if (byte_fb) {
                /* Check ALL UTF-8 bytes of the character have <0xNN> tokens before emitting any */
                bool all_bytes = true;
                for (size_t k = 0; k < cl; ++k) {
                    if (ctx->byte_token_ids[piece[pos + k]] < 0) {
                        all_bytes = false;
                        break;
                    }
                }
                if (all_bytes) {
                    /* Match HF tokenizers BPE::merge_word: byte_fallback pushes byte
                     * tokens directly without flushing a pending unk first. */
                    for (size_t k = 0; k < cl; ++k) {
                        int32_t btid = ctx->byte_token_ids[piece[pos + k]];
                        sc->bpe_nodes[n_nodes].id = btid;
                        sc->bpe_nodes[n_nodes].prev = n_nodes - 1;
                        sc->bpe_nodes[n_nodes].next = n_nodes + 1;
                        sc->bpe_nodes[n_nodes].version = 0;
                        sc->bpe_nodes[n_nodes].alive = true;
                        n_nodes++;
                    }
                    emitted_bytes = true;
                }
            }
            if (!emitted_bytes && ctx->unk_id >= 0) {
                if (has_pending_unk) {
                    if (!fuse_unk) {
                        sc->bpe_nodes[n_nodes].id = ctx->unk_id;
                        sc->bpe_nodes[n_nodes].prev = n_nodes - 1;
                        sc->bpe_nodes[n_nodes].next = n_nodes + 1;
                        sc->bpe_nodes[n_nodes].version = 0;
                        sc->bpe_nodes[n_nodes].alive = true;
                        n_nodes++;
                    }
                } else {
                    has_pending_unk = true;
                }
            }
        }
        pos += cl;
    }
    if (has_pending_unk) {
        sc->bpe_nodes[n_nodes].id = ctx->unk_id;
        sc->bpe_nodes[n_nodes].prev = n_nodes - 1;
        sc->bpe_nodes[n_nodes].next = n_nodes + 1;
        sc->bpe_nodes[n_nodes].version = 0;
        sc->bpe_nodes[n_nodes].alive = true;
        n_nodes++;
    }

    if (n_nodes == 0) {
        return 0;
    }
    sc->bpe_nodes[n_nodes - 1].next = -1;

    if (n_nodes > 1 && ctx->num_merges > 0) {
        size_t heap_len = 0;
        for (int32_t i = 0; i + 1 < n_nodes; ++i) {
            uint32_t rank = 0;
            int32_t merged = -1;
            if (atok_merge_lookup(ctx, sc->bpe_nodes[i].id, sc->bpe_nodes[i + 1].id, &rank, &merged)) {
                AtokHeapItem hi;
                hi.rank = rank;
                hi.left_pos = i;
                hi.right_pos = i + 1;
                hi.left_ver = 0;
                hi.right_ver = 0;
                hi.merged_id = merged;
                if (!atok_heap_push(sc, &heap_len, hi)) return ATOK_ERR_OOM;
            }
        }

        while (heap_len > 0) {
            AtokHeapItem top = atok_heap_pop(sc, &heap_len);
            AtokBpeNode* ln = &sc->bpe_nodes[top.left_pos];
            AtokBpeNode* rn = &sc->bpe_nodes[top.right_pos];
            if (!ln->alive || !rn->alive || ln->next != top.right_pos ||
                ln->version != top.left_ver || rn->version != top.right_ver) {
                continue;
            }
            ln->id = top.merged_id;
            ln->version++;
            int32_t rnext = rn->next;
            ln->next = rnext;
            rn->alive = false;
            if (rnext >= 0) {
                sc->bpe_nodes[rnext].prev = top.left_pos;
            }

            if (ln->prev >= 0) {
                uint32_t rank = 0;
                int32_t merged = -1;
                int32_t p = ln->prev;
                if (atok_merge_lookup(ctx, sc->bpe_nodes[p].id, ln->id, &rank, &merged)) {
                    AtokHeapItem hi;
                    hi.rank = rank;
                    hi.left_pos = p;
                    hi.right_pos = top.left_pos;
                    hi.left_ver = sc->bpe_nodes[p].version;
                    hi.right_ver = ln->version;
                    hi.merged_id = merged;
                    if (!atok_heap_push(sc, &heap_len, hi)) return ATOK_ERR_OOM;
                }
            }
            if (ln->next >= 0) {
                uint32_t rank = 0;
                int32_t merged = -1;
                int32_t nx = ln->next;
                if (atok_merge_lookup(ctx, ln->id, sc->bpe_nodes[nx].id, &rank, &merged)) {
                    AtokHeapItem hi;
                    hi.rank = rank;
                    hi.left_pos = top.left_pos;
                    hi.right_pos = nx;
                    hi.left_ver = ln->version;
                    hi.right_ver = sc->bpe_nodes[nx].version;
                    hi.merged_id = merged;
                    if (!atok_heap_push(sc, &heap_len, hi)) return ATOK_ERR_OOM;
                }
            }
        }
    }

    size_t start_out = out_ids->len;
    for (int32_t cur = 0; cur >= 0; cur = sc->bpe_nodes[cur].next) {
        if (!atok_i32vec_push(out_ids, sc->bpe_nodes[cur].id)) {
            return ATOK_ERR_OOM;
        }
    }
    size_t emitted = out_ids->len - start_out;
    if (plen <= ATOK_MEMO_MAX_KEY && emitted > 0 && emitted <= ATOK_MEMO_MAX_IDS) {
        AtokMemoEntry* me = &sc->memo[memo_slot];
        me->hash = piece_hash;
        me->key_len = (uint16_t)plen;
        me->num_ids = (uint16_t)emitted;
        memcpy(me->key, piece, plen);
        memcpy(me->ids, out_ids->data + start_out, emitted * sizeof(int32_t));
    }
    return 0;
}

/* Exact Unigram Viterbi DP with <0xNN> byte fallback and unk_id fusion */
static int atok_encode_piece_unigram(
    const AtokCtx* ctx,
    const uint8_t* piece,
    size_t plen,
    AtokThreadScratch* sc,
    AtokI32Vec* out_ids
) {
    if (plen == 0) {
        return 0;
    }

    uint64_t piece_hash = 0;
    size_t memo_slot = 0;
    if (plen <= ATOK_MEMO_MAX_KEY) {
        piece_hash = atok_fnv1a_bytes(piece, plen);
        memo_slot = (size_t)piece_hash & (ATOK_MEMO_SLOTS - 1u);
        const AtokMemoEntry* me = &sc->memo[memo_slot];
        if (me->key_len == plen && me->hash == piece_hash && me->num_ids > 0 &&
            memcmp(me->key, piece, plen) == 0) {
            return atok_i32vec_append(out_ids, me->ids, me->num_ids) ? 0 : ATOK_ERR_OOM;
        }
    }

    const size_t max_uni_elems = SIZE_MAX / sizeof(double);
    if (plen >= max_uni_elems || plen > (size_t)0x7FFFFFFEu) {
        return ATOK_ERR_OOM;
    }
    size_t need = plen + 1u;
    if (sc->uni_cap < need) {
        size_t ncap = sc->uni_cap ? sc->uni_cap : 256u;
        while (ncap < need) {
            if (ncap > max_uni_elems / 2u) {
                return ATOK_ERR_OOM;
            }
            ncap *= 2u;
        }
        double* ns = (double*)realloc(sc->uni_score, ncap * sizeof(double));
        int32_t* np = (int32_t*)realloc(sc->uni_prev, ncap * sizeof(int32_t));
        int32_t* ni = (int32_t*)realloc(sc->uni_id, ncap * sizeof(int32_t));
        int32_t* nb = (int32_t*)realloc(sc->uni_bt, ncap * sizeof(int32_t));
        if (!ns || !np || !ni || !nb) {
            if (ns) sc->uni_score = ns;
            if (np) sc->uni_prev = np;
            if (ni) sc->uni_id = ni;
            if (nb) sc->uni_bt = nb;
            return ATOK_ERR_OOM;
        }
        sc->uni_score = ns;
        sc->uni_prev = np;
        sc->uni_id = ni;
        sc->uni_bt = nb;
        sc->uni_cap = ncap;
    }

    const double neg_inf = -1e300;
    sc->uni_score[0] = 0.0;
    sc->uni_prev[0] = -1;
    sc->uni_id[0] = -1;
    for (size_t i = 1; i <= plen; ++i) {
        sc->uni_score[i] = neg_inf;
        sc->uni_prev[i] = -1;
        sc->uni_id[i] = -1;
    }

    size_t pos = 0;
    while (pos < plen) {
        size_t first_cl = atok_utf8_char_len(piece + pos, plen - pos);
        if (sc->uni_score[pos] <= neg_inf * 0.5) {
            pos += first_cl;
            continue;
        }
        double base_sc = sc->uni_score[pos];
        bool has_single = false;
        size_t max_l = ctx->first_byte_max_len[piece[pos]];
        if (pos + max_l > plen) max_l = plen - pos;

        uint64_t h = 14695981039346656037ULL;
        size_t end_off = 0;
        while (end_off < max_l) {
            size_t step = atok_utf8_char_len(piece + pos + end_off, max_l - end_off);
            for (size_t k = 0; k < step; ++k) {
                h ^= (uint64_t)piece[pos + end_off + k];
                h *= 1099511628211ULL;
            }
            end_off += step;
            int32_t tid = atok_vocab_lookup_hash(ctx, piece + pos, end_off, h);
            if (tid >= 0) {
                if (end_off == first_cl) {
                    has_single = true;
                }
                double cand = base_sc + (double)ctx->scores[tid];
                if (cand > sc->uni_score[pos + end_off]) {
                    sc->uni_score[pos + end_off] = cand;
                    sc->uni_prev[pos + end_off] = (int32_t)pos;
                    sc->uni_id[pos + end_off] = tid;
                }
            }
        }

        if (!has_single) {
            double cand = base_sc + ctx->unigram_unk_score;
            if (cand > sc->uni_score[pos + first_cl]) {
                sc->uni_score[pos + first_cl] = cand;
                sc->uni_prev[pos + first_cl] = (int32_t)pos;
                sc->uni_id[pos + first_cl] = ctx->unk_id;
            }
        }
        pos += first_cl;
    }

    /* Backtrack token positions */
    size_t bt_len = 0;
    int32_t cur = (int32_t)plen;
    while (cur > 0) {
        sc->uni_bt[bt_len++] = cur;
        int32_t p = sc->uni_prev[cur];
        if (p < 0 || p >= cur) {
            return ATOK_ERR_INVALID_TABLE;
        }
        cur = p;
    }

    bool byte_fb = (ctx->flags & ATOK_FLAG_BYTE_FALLBACK) != 0u;
    bool fuse_unk = (ctx->flags & ATOK_FLAG_FUSE_UNK) != 0u;
    size_t start_out = out_ids->len;
    bool prev_was_unk = false;
    for (size_t bi = bt_len; bi > 0; --bi) {
        int32_t end_pos = sc->uni_bt[bi - 1u];
        int32_t start_pos = sc->uni_prev[end_pos];
        int32_t tid = sc->uni_id[end_pos];
        if (tid == ctx->unk_id && byte_fb) {
            bool all_bytes = true;
            for (int32_t k = start_pos; k < end_pos; ++k) {
                if (ctx->byte_token_ids[piece[k]] < 0) {
                    all_bytes = false;
                    break;
                }
            }
            if (all_bytes) {
                for (int32_t k = start_pos; k < end_pos; ++k) {
                    if (!atok_i32vec_push(out_ids, ctx->byte_token_ids[piece[k]])) {
                        return ATOK_ERR_OOM;
                    }
                }
                prev_was_unk = false;
                continue;
            }
        }
        if (tid == ctx->unk_id) {
            if (fuse_unk && prev_was_unk) {
                continue;
            }
            prev_was_unk = true;
            if (tid >= 0 && !atok_i32vec_push(out_ids, tid)) return ATOK_ERR_OOM;
        } else {
            prev_was_unk = false;
            if (!atok_i32vec_push(out_ids, tid)) return ATOK_ERR_OOM;
        }
    }

    size_t emitted = out_ids->len - start_out;
    if (plen <= ATOK_MEMO_MAX_KEY && emitted > 0 && emitted <= ATOK_MEMO_MAX_IDS) {
        AtokMemoEntry* me = &sc->memo[memo_slot];
        me->hash = piece_hash;
        me->key_len = (uint16_t)plen;
        me->num_ids = (uint16_t)emitted;
        memcpy(me->key, piece, plen);
        memcpy(me->ids, out_ids->data + start_out, emitted * sizeof(int32_t));
    }
    return 0;
}

static int atok_encode_single_doc(
    const AtokCtx* ctx,
    const uint8_t* doc,
    size_t doc_len,
    int32_t add_special_tokens,
    AtokThreadScratch* sc,
    AtokI32Vec* out_ids
) {
    if (add_special_tokens != 0 && ctx->num_post_prefix > 0) {
        if (!atok_i32vec_append(out_ids, ctx->post_prefix, ctx->num_post_prefix)) {
            return ATOK_ERR_OOM;
        }
    }

    if (doc_len > 0) {
        if (!atok_split_added_tokens(ctx, doc, doc_len, false, &sc->raw_segs)) {
            return ATOK_ERR_OOM;
        }
        bool first_doc_seg = true;
        for (size_t ri = 0; ri < sc->raw_segs.len; ++ri) {
            AtokSegment rseg = sc->raw_segs.items[ri];
            if (rseg.is_special) {
                if (!atok_i32vec_push(out_ids, rseg.token_id)) return ATOK_ERR_OOM;
                first_doc_seg = false;
                continue;
            }
            const uint8_t* normed_ptr = NULL;
            size_t normed_len = 0;
            int rc = atok_run_normalizers(ctx, doc + rseg.off, rseg.len, sc, &normed_ptr, &normed_len);
            if (rc != 0) return rc;

            if (!atok_split_added_tokens(ctx, normed_ptr, normed_len, true, &sc->norm_segs)) {
                return ATOK_ERR_OOM;
            }
            for (size_t ni = 0; ni < sc->norm_segs.len; ++ni) {
                AtokSegment nseg = sc->norm_segs.items[ni];
                if (nseg.is_special) {
                    if (!atok_i32vec_push(out_ids, nseg.token_id)) return ATOK_ERR_OOM;
                    first_doc_seg = false;
                    continue;
                }
                AtokBuf* pbuf = NULL;
                AtokSliceVec* pslices = NULL;
                rc = atok_run_pretokenizers(
                    ctx, normed_ptr + nseg.off, nseg.len, first_doc_seg, sc, &pbuf, &pslices
                );
                if (rc != 0) return rc;
                first_doc_seg = false;

                for (size_t pi = 0; pi < pslices->len; ++pi) {
                    const uint8_t* piece = pbuf->data + pslices->items[pi].off;
                    size_t plen = pslices->items[pi].len;
                    if (ctx->model_kind == ATOK_MODEL_UNIGRAM) {
                        rc = atok_encode_piece_unigram(ctx, piece, plen, sc, out_ids);
                    } else {
                        rc = atok_encode_piece_bpe(ctx, piece, plen, sc, out_ids);
                    }
                    if (rc != 0) return rc;
                }
            }
        }
    }

    if (add_special_tokens != 0 && ctx->num_post_suffix > 0) {
        if (!atok_i32vec_append(out_ids, ctx->post_suffix, ctx->num_post_suffix)) {
            return ATOK_ERR_OOM;
        }
    }
    return 0;
}

/* Multi-threaded worker argument struct */
typedef struct {
    const AtokCtx* ctx;
    const uint8_t* text_buf;
    const uint64_t* doc_offsets;
    int32_t doc_start;
    int32_t doc_end;
    int32_t add_special_tokens;
    AtokI32Vec local_ids;
    uint64_t* local_doc_lens;
    int status;
} AtokThreadTask;

static void* atok_thread_entry(void* arg) {
    AtokThreadTask* task = (AtokThreadTask*)arg;
    AtokThreadScratch sc;
    if (!atok_scratch_init(&sc)) {
        task->status = ATOK_ERR_OOM;
        return NULL;
    }
    int32_t count = task->doc_end - task->doc_start;
    task->local_doc_lens = (uint64_t*)malloc((size_t)count * sizeof(uint64_t));
    if (!task->local_doc_lens) {
        atok_scratch_free(&sc);
        task->status = ATOK_ERR_OOM;
        return NULL;
    }
    task->status = 0;
    for (int32_t d = task->doc_start; d < task->doc_end; ++d) {
        uint64_t off0 = task->doc_offsets[d];
        uint64_t off1 = task->doc_offsets[d + 1];
        if (off1 < off0 || (off1 > off0 && !task->text_buf)) {
            task->status = ATOK_ERR_INVALID_ARG;
            break;
        }
        size_t before = task->local_ids.len;
        const uint8_t* doc_ptr = (off1 > off0) ? (task->text_buf + off0) : NULL;
        int rc = atok_encode_single_doc(
            task->ctx,
            doc_ptr,
            (size_t)(off1 - off0),
            task->add_special_tokens,
            &sc,
            &task->local_ids
        );
        if (rc != 0) {
            task->status = rc;
            break;
        }
        task->local_doc_lens[d - task->doc_start] = (uint64_t)(task->local_ids.len - before);
    }
    atok_scratch_free(&sc);
    return NULL;
}

int64_t atok_encode_batch(
    AtokCtx* ctx,
    const uint8_t* text_buf,
    const uint64_t* doc_offsets,
    int32_t num_docs,
    int32_t add_special_tokens,
    int32_t* out_ids,
    uint64_t* out_offsets,
    size_t out_capacity
) {
    if (!ctx || !doc_offsets || !out_offsets || num_docs < 0) {
        return ATOK_ERR_INVALID_ARG;
    }
    if (ctx->pcre2_missing) {
        return ATOK_ERR_NO_PCRE2;
    }
    out_offsets[0] = 0;
    if (num_docs == 0) {
        return 0;
    }
    if (!out_ids && out_capacity > 0) {
        return ATOK_ERR_INVALID_ARG;
    }

    int32_t n_threads = ctx->num_threads;
    if (n_threads <= 1 || num_docs < 4) {
        AtokThreadScratch sc;
        if (!atok_scratch_init(&sc)) {
            return ATOK_ERR_OOM;
        }
        AtokI32Vec doc_ids;
        memset(&doc_ids, 0, sizeof(doc_ids));
        size_t total = 0;
        int status = 0;
        for (int32_t d = 0; d < num_docs; ++d) {
            uint64_t off0 = doc_offsets[d];
            uint64_t off1 = doc_offsets[d + 1];
            if (off1 < off0 || (off1 > off0 && !text_buf)) {
                status = ATOK_ERR_INVALID_ARG;
                break;
            }
            doc_ids.len = 0;
            const uint8_t* doc_ptr = (off1 > off0) ? (text_buf + off0) : NULL;
            status = atok_encode_single_doc(
                ctx,
                doc_ptr,
                (size_t)(off1 - off0),
                add_special_tokens,
                &sc,
                &doc_ids
            );
            if (status != 0) break;
            if (total + doc_ids.len > out_capacity) {
                status = ATOK_ERR_CAPACITY;
                break;
            }
            if (doc_ids.len > 0) {
                memcpy(out_ids + total, doc_ids.data, doc_ids.len * sizeof(int32_t));
            }
            total += doc_ids.len;
            out_offsets[d + 1] = (uint64_t)total;
        }
        atok_i32vec_free(&doc_ids);
        atok_scratch_free(&sc);
        if (status != 0) {
            return (int64_t)status;
        }
        return (int64_t)total;
    }

    if (n_threads > num_docs) {
        n_threads = num_docs;
    }
    if (n_threads > 64) {
        n_threads = 64;
    }

    AtokThreadTask* tasks = (AtokThreadTask*)calloc((size_t)n_threads, sizeof(AtokThreadTask));
    pthread_t* threads = (pthread_t*)calloc((size_t)n_threads, sizeof(pthread_t));
    if (!tasks || !threads) {
        free(tasks);
        free(threads);
        return ATOK_ERR_OOM;
    }

    int32_t base_chunk = num_docs / n_threads;
    int32_t rem = num_docs % n_threads;
    int32_t cur_doc = 0;
    for (int32_t t = 0; t < n_threads; ++t) {
        int32_t cnt = base_chunk + (t < rem ? 1 : 0);
        tasks[t].ctx = ctx;
        tasks[t].text_buf = text_buf;
        tasks[t].doc_offsets = doc_offsets;
        tasks[t].doc_start = cur_doc;
        tasks[t].doc_end = cur_doc + cnt;
        tasks[t].add_special_tokens = add_special_tokens;
        cur_doc += cnt;
    }

    bool thread_started[64];
    memset(thread_started, 0, sizeof(thread_started));
    for (int32_t t = 1; t < n_threads; ++t) {
        if (pthread_create(&threads[t], NULL, atok_thread_entry, &tasks[t]) != 0) {
            /* Fall back to running remaining slices on calling thread */
            atok_thread_entry(&tasks[t]);
        } else {
            thread_started[t] = true;
        }
    }
    atok_thread_entry(&tasks[0]);

    for (int32_t t = 1; t < n_threads; ++t) {
        if (thread_started[t]) {
            (void)pthread_join(threads[t], NULL);
        }
    }

    int status = 0;
    size_t total = 0;
    for (int32_t t = 0; t < n_threads; ++t) {
        if (tasks[t].status != 0 && status == 0) {
            status = tasks[t].status;
        }
        total += tasks[t].local_ids.len;
    }

    if (status == 0 && total > out_capacity) {
        status = ATOK_ERR_CAPACITY;
    }

    if (status == 0) {
        size_t cursor = 0;
        for (int32_t t = 0; t < n_threads; ++t) {
            if (tasks[t].local_ids.len > 0) {
                memcpy(out_ids + cursor, tasks[t].local_ids.data, tasks[t].local_ids.len * sizeof(int32_t));
            }
            int32_t count = tasks[t].doc_end - tasks[t].doc_start;
            for (int32_t i = 0; i < count; ++i) {
                cursor += (size_t)tasks[t].local_doc_lens[i];
                out_offsets[tasks[t].doc_start + i + 1] = (uint64_t)cursor;
            }
        }
    }

    for (int32_t t = 0; t < n_threads; ++t) {
        atok_i32vec_free(&tasks[t].local_ids);
        free(tasks[t].local_doc_lens);
    }
    free(tasks);
    free(threads);

    if (status != 0) {
        return (int64_t)status;
    }
    return (int64_t)total;
}
