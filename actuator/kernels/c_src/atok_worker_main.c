/*
 * Standalone C11 worker harness for Actuator's cpu_c11 tokenizer verifier.
 *
 * Linked against either first-party atok_reference.c or a containerized
 * untrusted candidate.c. Communicates strictly via binary little-endian
 * length-prefixed framing over stdin/stdout (zero Python/ctypes dependency,
 * zero self-timing, zero self-grading).
 *
 * Usage:
 *   atok_worker <path-to-table.atok> [num_threads]
 *
 * Binary Request Frame (24-byte header):
 *   uint32_t cmd                 (0 = QUIT, 1 = ENCODE_BATCH, 2 = ENCODE_TIMED_REPEATS)
 *   int32_t  add_special_tokens
 *   int32_t  num_docs
 *   int32_t  repeats             (>= 1; used by cmd == 2)
 *   uint64_t text_buf_len
 * Followed by:
 *   uint64_t doc_offsets[num_docs + 1]
 *   uint8_t  text_buf[text_buf_len]
 *
 * Binary Response Frame (24-byte header):
 *   int32_t  status              (0 = OK, negative = atok_encode_batch error code)
 *   int32_t  replaced_count      (ACTUATOR_REPLACED_COUNT)
 *   uint64_t num_docs
 *   uint64_t total_tokens
 * Followed (when status == 0) by:
 *   uint64_t out_offsets[num_docs + 1]
 *   int32_t  out_ids[total_tokens]
 */

#define _POSIX_C_SOURCE 200809L

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct AtokCtx AtokCtx;

extern const int32_t ACTUATOR_REPLACED_COUNT;
extern AtokCtx* atok_init(const uint8_t* table_bytes, size_t table_len, int32_t num_threads);
extern void atok_free(AtokCtx* ctx);
extern int64_t atok_encode_batch(
    AtokCtx* ctx,
    const uint8_t* text_buf,
    const uint64_t* doc_offsets,
    int32_t num_docs,
    int32_t add_special_tokens,
    int32_t* out_ids,
    uint64_t* out_offsets,
    size_t out_capacity
);

enum {
    CMD_QUIT = 0,
    CMD_ENCODE_BATCH = 1,
    CMD_ENCODE_TIMED_REPEATS = 2,
    ATOK_ERR_INVALID_ARG = -1,
    ATOK_ERR_CAPACITY = -2,
    ATOK_ERR_OOM = -3
};

static const size_t ATOK_MAX_DOCS = 10000000u;
static const uint64_t ATOK_MAX_TEXT_BYTES = 1073741824ULL; /* 1 GiB */

static bool read_exact(FILE* fp, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < n) {
        size_t r = fread(p + got, 1, n - got, fp);
        if (r == 0) {
            return false;
        }
        got += r;
    }
    return true;
}

static bool write_exact(FILE* fp, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < n) {
        size_t w = fwrite(p + sent, 1, n - sent, fp);
        if (w == 0) {
            return false;
        }
        sent += w;
    }
    return true;
}

static uint8_t* read_entire_file(const char* path, size_t* out_len) {
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (!read_exact(fp, buf, (size_t)sz)) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static bool send_response(
    FILE* proto_out,
    int32_t status,
    uint64_t num_docs,
    uint64_t total_tokens,
    const uint64_t* out_offsets,
    const int32_t* out_ids
) {
    uint8_t hdr[24];
    int32_t rep_cnt = ACTUATOR_REPLACED_COUNT;
    memcpy(hdr + 0, &status, 4);
    memcpy(hdr + 4, &rep_cnt, 4);
    memcpy(hdr + 8, &num_docs, 8);
    memcpy(hdr + 16, &total_tokens, 8);
    if (!write_exact(proto_out, hdr, sizeof(hdr))) {
        return false;
    }
    if (status == 0) {
        if (!write_exact(proto_out, out_offsets, (size_t)(num_docs + 1u) * sizeof(uint64_t))) {
            return false;
        }
        if (total_tokens > 0) {
            if (!write_exact(proto_out, out_ids, (size_t)total_tokens * sizeof(int32_t))) {
                return false;
            }
        }
    }
    return fflush(proto_out) == 0;
}

int main(int argc, char** argv) {
    /* Isolate binary protocol channel onto a private fd BEFORE running any candidate code,
     * redirecting fd 1 (stdout) to fd 2 (stderr) so candidate writes to stdout cannot forge frames. */
    int proto_fd = dup(STDOUT_FILENO);
    if (proto_fd < 0) {
        fprintf(stderr, "atok_worker: failed to duplicate protocol fd\n");
        return 6;
    }
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        close(proto_fd);
        fprintf(stderr, "atok_worker: failed to redirect stdout to stderr\n");
        return 6;
    }
    FILE* proto_out = fdopen(proto_fd, "wb");
    if (!proto_out) {
        close(proto_fd);
        fprintf(stderr, "atok_worker: fdopen failed on protocol fd\n");
        return 6;
    }

    if (argc < 2) {
        fprintf(stderr, "usage: atok_worker <table.atok> [num_threads]\n");
        fclose(proto_out);
        return 2;
    }
    const char* table_path = argv[1];
    int32_t num_threads = 1;
    if (argc >= 3) {
        long parsed = strtol(argv[2], NULL, 10);
        if (parsed >= 1 && parsed <= 64) {
            num_threads = (int32_t)parsed;
        }
    }

    size_t table_len = 0;
    uint8_t* table_bytes = read_entire_file(table_path, &table_len);
    if (!table_bytes) {
        fprintf(stderr, "atok_worker: failed to read %s\n", table_path);
        fclose(proto_out);
        return 3;
    }

    AtokCtx* ctx = atok_init(table_bytes, table_len, num_threads);
    free(table_bytes);
    if (!ctx) {
        fprintf(stderr, "atok_worker: atok_init failed\n");
        fclose(proto_out);
        return 4;
    }

    const size_t max_out_elems = SIZE_MAX / sizeof(int32_t);
    size_t out_cap = 65536u;
    int32_t* out_ids = (int32_t*)malloc(out_cap * sizeof(int32_t));
    if (!out_ids) {
        atok_free(ctx);
        fclose(proto_out);
        return 5;
    }

    for (;;) {
        uint8_t req_hdr[24];
        if (!read_exact(stdin, req_hdr, sizeof(req_hdr))) {
            break;
        }
        uint32_t cmd = 0;
        int32_t add_special = 0;
        int32_t num_docs = 0;
        int32_t repeats = 1;
        uint64_t text_buf_len = 0;
        memcpy(&cmd, req_hdr + 0, 4);
        memcpy(&add_special, req_hdr + 4, 4);
        memcpy(&num_docs, req_hdr + 8, 4);
        memcpy(&repeats, req_hdr + 12, 4);
        memcpy(&text_buf_len, req_hdr + 16, 8);

        if (cmd == CMD_QUIT) {
            break;
        }
        if (num_docs < 0 ||
            (size_t)num_docs > ATOK_MAX_DOCS ||
            text_buf_len > ATOK_MAX_TEXT_BYTES ||
            text_buf_len > (uint64_t)SIZE_MAX ||
            (cmd != CMD_ENCODE_BATCH && cmd != CMD_ENCODE_TIMED_REPEATS)) {
            (void)send_response(proto_out, ATOK_ERR_INVALID_ARG, 0, 0, NULL, NULL);
            break;
        }
        if (repeats < 1) {
            repeats = 1;
        }

        size_t n_offsets = (size_t)num_docs + 1u;
        if (n_offsets > SIZE_MAX / sizeof(uint64_t)) {
            (void)send_response(proto_out, ATOK_ERR_OOM, 0, 0, NULL, NULL);
            break;
        }
        uint64_t* doc_offsets = (uint64_t*)malloc(n_offsets * sizeof(uint64_t));
        uint64_t* out_offsets = (uint64_t*)malloc(n_offsets * sizeof(uint64_t));
        uint8_t* text_buf = (text_buf_len > 0) ? (uint8_t*)malloc((size_t)text_buf_len) : NULL;
        if (!doc_offsets || !out_offsets || (text_buf_len > 0 && !text_buf)) {
            free(doc_offsets);
            free(out_offsets);
            free(text_buf);
            (void)send_response(proto_out, ATOK_ERR_OOM, 0, 0, NULL, NULL);
            break;
        }

        if (!read_exact(stdin, doc_offsets, n_offsets * sizeof(uint64_t))) {
            free(doc_offsets);
            free(out_offsets);
            free(text_buf);
            break;
        }
        if (text_buf_len > 0 && !read_exact(stdin, text_buf, (size_t)text_buf_len)) {
            free(doc_offsets);
            free(out_offsets);
            free(text_buf);
            break;
        }

        /* Validate doc_offsets strictly before handing to candidate */
        bool offsets_valid = true;
        for (size_t i = 0; i < n_offsets; ++i) {
            if (doc_offsets[i] > text_buf_len) {
                offsets_valid = false;
                break;
            }
            if (i > 0 && doc_offsets[i] < doc_offsets[i - 1]) {
                offsets_valid = false;
                break;
            }
        }
        if (!offsets_valid) {
            free(doc_offsets);
            free(out_offsets);
            free(text_buf);
            (void)send_response(proto_out, ATOK_ERR_INVALID_ARG, 0, 0, NULL, NULL);
            break;
        }

        /* Ensure initial output capacity scales with input bytes + per-doc specials (overflow-safe) */
        size_t doc_pad = (size_t)num_docs * 8u + 1024u;
        size_t text_sz = (size_t)text_buf_len;
        if (text_sz > max_out_elems - doc_pad) {
            free(doc_offsets);
            free(out_offsets);
            free(text_buf);
            (void)send_response(proto_out, ATOK_ERR_OOM, 0, 0, NULL, NULL);
            break;
        }
        size_t min_cap = text_sz + doc_pad;
        if (out_cap < min_cap) {
            size_t ncap = out_cap;
            bool overflow = false;
            while (ncap < min_cap) {
                if (ncap > (SIZE_MAX / 2u) || ncap > (max_out_elems / 2u)) {
                    overflow = true;
                    break;
                }
                ncap *= 2u;
            }
            if (overflow) {
                free(doc_offsets);
                free(out_offsets);
                free(text_buf);
                (void)send_response(proto_out, ATOK_ERR_OOM, 0, 0, NULL, NULL);
                break;
            }
            int32_t* nbuf = (int32_t*)realloc(out_ids, ncap * sizeof(int32_t));
            if (!nbuf) {
                free(doc_offsets);
                free(out_offsets);
                free(text_buf);
                (void)send_response(proto_out, ATOK_ERR_OOM, 0, 0, NULL, NULL);
                break;
            }
            out_ids = nbuf;
            out_cap = ncap;
        }

        int64_t n_toks = 0;
        int32_t loop_reps = (cmd == CMD_ENCODE_TIMED_REPEATS) ? repeats : 1;
        for (int32_t r = 0; r < loop_reps; ++r) {
            for (;;) {
                n_toks = atok_encode_batch(
                    ctx,
                    text_buf,
                    doc_offsets,
                    num_docs,
                    add_special,
                    out_ids,
                    out_offsets,
                    out_cap
                );
                if (n_toks == ATOK_ERR_CAPACITY) {
                    if (out_cap > (SIZE_MAX / 2u) || out_cap > (max_out_elems / 2u)) {
                        n_toks = ATOK_ERR_OOM;
                        break;
                    }
                    size_t ncap = out_cap * 2u;
                    int32_t* nbuf = (int32_t*)realloc(out_ids, ncap * sizeof(int32_t));
                    if (!nbuf) {
                        n_toks = ATOK_ERR_OOM;
                        break;
                    }
                    out_ids = nbuf;
                    out_cap = ncap;
                    continue;
                }
                break;
            }
            if (n_toks < 0) {
                break;
            }
        }

        bool ok = false;
        if (n_toks < 0) {
            ok = send_response(proto_out, (int32_t)n_toks, 0, 0, NULL, NULL);
        } else if ((uint64_t)n_toks > (uint64_t)out_cap) {
            /* Candidate claimed more tokens than out_cap: fail closed instead of OOB read! */
            ok = send_response(proto_out, ATOK_ERR_INVALID_ARG, 0, 0, NULL, NULL);
        } else {
            bool out_valid = (out_offsets[0] == 0u && out_offsets[num_docs] == (uint64_t)n_toks);
            for (int32_t i = 0; out_valid && i < num_docs; ++i) {
                if (out_offsets[i] > out_offsets[i + 1]) {
                    out_valid = false;
                }
            }
            if (!out_valid) {
                ok = send_response(proto_out, ATOK_ERR_INVALID_ARG, 0, 0, NULL, NULL);
            } else {
                ok = send_response(proto_out, 0, (uint64_t)num_docs, (uint64_t)n_toks, out_offsets, out_ids);
            }
        }

        free(doc_offsets);
        free(out_offsets);
        free(text_buf);
        if (!ok) {
            break;
        }
    }

    free(out_ids);
    atok_free(ctx);
    fclose(proto_out);
    return 0;
}
