/*
----------------------------------------------------------------------------

Designed by Leonardo Javier Russo
https://www.lrusso.com

C Engine for LLM Inference - Llama-3 and Gemma-3 Transformer models.
Supports GGUF file format with various quantization types.

----------------------------------------------------------------------------
*/

#if defined _WIN32
    #define _CRT_SECURE_NO_WARNINGS
#endif

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_thread_num() 0
#define omp_get_max_threads() 1
#endif
#if defined _WIN32
    #include <windows.h>
    #include <io.h>
    #include <malloc.h>

    #define open    _open
    #define close   _close
    #define lseek   _lseeki64
    #define ftell   _ftelli64
    #define fseek   _fseeki64
    #define strdup  _strdup
    typedef __int64 off_t;

    #define PROT_READ     0x1
    #define MAP_PRIVATE   0x02
    #define MAP_FAILED    ((void*)-1)

    static void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
        (void)addr; (void)prot; (void)flags; (void)offset;
        HANDLE hFile = (HANDLE)_get_osfhandle(fd);
        if (hFile == INVALID_HANDLE_VALUE) return MAP_FAILED;
        HANDLE hMapping = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!hMapping) return MAP_FAILED;
        void* ptr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hMapping);
        return ptr ? ptr : MAP_FAILED;
    }

    static int munmap(void* addr, size_t length) {
        (void)length;
        return UnmapViewOfFile(addr) ? 0 : -1;
    }
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif

// ----------------------------------------------------------------------------
// Global debug flag (set via -debug command line argument)
int debug_mode = 0;

// ----------------------------------------------------------------------------
// GGUF file format definitions

#define GGUF_MAGIC 0x46554747  // "GGUF" in little-endian

// GGUF value types
enum gguf_type {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

// GGML tensor types (quantization formats)
enum ggml_type {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_BF16    = 29,
    GGML_TYPE_BF16_ALT = 30,
};

// Block sizes for quantized types
#define QK4_0 32
#define QK4_1 32
#define QK5_0 32
#define QK5_1 32
#define QK8_0 32
#define QK_K 256
#define QK4_NL 32  // IQ4_NL block size
#define Q8_0_BLOCK_SIZE 34  // 2 bytes FP16 scale + 32 bytes int8 quants
#define PREFILL_BATCH_SIZE 32
#define RELEASE_INTERVAL 64  // positions between two releases of the memory of the past ones
#define VOCAB_STRIDE 32  // tokens per offset kept once the prompt is tokenized

// Quantization block structures
typedef struct {
    uint16_t d;       // delta (fp16)
    uint8_t qs[QK4_0 / 2];  // nibbles / quants
} block_q4_0;

typedef struct {
    uint16_t d;       // delta (fp16)
    uint16_t m;       // min (fp16)
    uint8_t qs[QK4_1 / 2];  // nibbles / quants
} block_q4_1;

typedef struct {
    uint16_t d;       // delta (fp16)
    uint8_t qh[4];    // 5th bit of quants
    uint8_t qs[QK5_0 / 2];  // nibbles / quants
} block_q5_0;

typedef struct {
    uint16_t d;       // delta (fp16)
    uint16_t m;       // min (fp16)
    uint8_t qh[4];    // 5th bit of quants
    uint8_t qs[QK5_1 / 2];  // nibbles / quants
} block_q5_1;

typedef struct {
    uint16_t d;       // delta (fp16)
    int8_t  qs[QK8_0];    // quants
} block_q8_0;

// Q4_K block
typedef struct {
    uint16_t d;       // super-block scale (fp16)
    uint16_t dmin;    // super-block min (fp16)
    uint8_t scales[12];  // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];  // 4-bit quants
} block_q4_K;

// Q2_K block
typedef struct {
    uint8_t scales[QK_K/16]; // scales and mins, quantized with 4 bits
    uint8_t qs[QK_K/4];      // quants, 2 bits per weight
    uint16_t d;              // super-block scale (fp16)
    uint16_t dmin;           // super-block min (fp16)
} block_q2_K;

// Q3_K block
typedef struct {
    uint8_t hmask[QK_K/8];   // quants - high bit
    uint8_t qs[QK_K/4];      // quants - low 2 bits
    uint8_t scales[12];      // scales, quantized with 6 bits
    uint16_t d;              // super-block scale (fp16)
} block_q3_K;

// Q5_K block
typedef struct {
    uint16_t d;              // super-block scale (fp16)
    uint16_t dmin;           // super-block min (fp16)
    uint8_t scales[12];      // scales and mins, quantized with 6 bits
    uint8_t qh[QK_K/8];      // quants, high bit
    uint8_t qs[QK_K/2];      // quants, low 4 bits
} block_q5_K;

// Q6_K block
typedef struct {
    uint8_t ql[QK_K/2];   // quants, lower 4 bits
    uint8_t qh[QK_K/4];   // quants, upper 2 bits
    int8_t  scales[QK_K/16]; // scales, quantized with 8 bits
    uint16_t d;           // super-block scale (fp16)
} block_q6_K;

// IQ4_NL block - non-linear 4-bit quantization
typedef struct {
    uint16_t d;           // delta (fp16)
    uint8_t qs[QK4_NL/2]; // nibbles / quants
} block_iq4_nl;

// IQ4_NL lookup table for dequantization (non-linear values)
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ----------------------------------------------------------------------------
// Transformer and RunState structs, and related memory management

typedef struct {
    int dim;           // transformer dimension
    int hidden_dim;    // for ffn layers
    int n_layers;      // number of layers
    int n_heads;       // number of query heads
    int n_kv_heads;    // number of key/value heads (can be < query heads because of multiquery/GQA)
    int vocab_size;    // vocabulary size
    int seq_len;       // max sequence length
    float rope_theta;  // RoPE theta base frequency (500000.0 for Llama 3, 1000000.0 for Gemma3)
    float rope_scale;  // linear scaling of the positions, layers without a window (8.0 for Gemma3 4B)
    int head_dim;      // explicit head dimension (for Gemma3 where it differs from dim/n_heads)
    // Gemma3-specific parameters
    int is_gemma3;                    // flag to indicate Gemma3 architecture
    float final_logit_softcapping;    // final logit softcapping value (30.0 for Gemma3)
    float rms_norm_eps;               // RMS norm epsilon
    // Sliding window attention parameters
    int swa_window;                   // sliding window attention window size (0 = no SWA)
    float rope_theta_swa;             // RoPE theta for SWA layers (default 10000.0)
    int swa_pattern;                  // SWA pattern (6 for Gemma3: every 6th layer is dense)
} Config;

// Forward declarations for function pointer types used in QuantizedTensor
// Actual typed versions (vec_dot_q8_func, vec_dot_func) defined later
typedef float (*cached_q8_func)(const block_q8_0*, const void*, int);
typedef float (*cached_dot_func)(const float*, const void*, int);
typedef void (*deq_row_func)(const void* src, float* dst, int k);
typedef void (*rows4_func)(const void* src, size_t row_size, float* restrict dst, int k);

// Quantized tensor - keeps weights in compressed form
typedef struct {
    void* data;           // raw quantized data (points into mmap'd file)
    enum ggml_type type;  // quantization type
    int n_elements;       // total number of elements (for output dimension)
    int rows;             // number of rows (output dim for matmul)
    int cols;             // number of cols (input dim for matmul)
    // cached per-tensor values to avoid re-dispatch in matmul
    size_t row_size;                // bytes per row (precomputed)
    cached_q8_func q8_func;        // cached Q8_0 input dot function
    cached_dot_func dot_func;      // cached float input dot function
    deq_row_func deq_func;        // cached dequantize-row function (Q8_0 + K-quants)
    rows4_func rows4_func;        // cached 4-row interleaved conversion (float formats, Q8_0, K-quants)
} QuantizedTensor;

typedef struct {
    // token embedding - kept quantized, dequantized on-demand per token
    void* token_embedding_data;       // raw quantized data (points into mmap'd file)
    enum ggml_type token_embedding_type;  // quantization type of embeddings
    size_t token_embedding_row_size;  // bytes per embedding row
    // weights for rmsnorms - small, kept as float
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls - QUANTIZED - note: for GQA, wk and wv have different sizes
    QuantizedTensor* wq; // (layer) each: (n_heads * head_size, dim)
    QuantizedTensor* wk; // (layer) each: (n_kv_heads * head_size, dim)
    QuantizedTensor* wv; // (layer) each: (n_kv_heads * head_size, dim)
    QuantizedTensor* wo; // (layer) each: (dim, n_heads * head_size)
    // weights for ffn - QUANTIZED
    QuantizedTensor* w1; // (layer) each: (hidden_dim, dim)
    QuantizedTensor* w2; // (layer) each: (dim, hidden_dim)
    QuantizedTensor* w3; // (layer) each: (hidden_dim, dim)
    // final rmsnorm - small, kept as float
    float* rms_final_weight; // (dim,)
    float* rope_factors;     // (head_size / 2,) what divides every RoPE frequency (Llama 3.1 and 3.2), or NULL
    // (optional) classifier weights for the logits - QUANTIZED
    QuantizedTensor wcls;

    // Gemma3-specific weights - small, kept as float
    float* attn_q_norm;     // (layer, head_dim) Q projection normalization
    float* attn_k_norm;     // (layer, head_dim) K projection normalization
    float* attn_post_norm;  // (layer, dim) post-attention normalization
    float* ffn_post_norm;   // (layer, dim) post-FFN normalization
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x;      // activation at current time stamp (dim,)
    float *xb;     // same, but inside a residual branch (dim,)
    float *xb2;    // an additional buffer just for convenience (dim,)
    float *hb;     // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2;    // buffer for hidden dimension in the ffn (hidden_dim,)
    float *q;      // query (n_heads * head_size,)
    float *k;      // key (n_kv_heads * head_size,)
    float *v;      // value (n_kv_heads * head_size,)
    float *att;    // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache - Q8_0 quantized for memory efficiency (34 bytes per 32 floats)
    uint8_t* key_cache;    // Q8_0 KV cache, [layer][kv_head][position][K head, V head]
    uint8_t* value_cache;  // key_cache + head_q8_bytes: the V head of every position
    // pre-computed RoPE frequencies (avoids powf in hot loop)
    float* rope_freqs;      // (head_size / 2,) - for dense (non-SWA) layers
    float* rope_freqs_swa;  // (head_size / 2,) - for SWA layers (different theta)
    // Pre-computed RoPE sin/cos for ALL positions (eliminates sin/cos from hot loop)
    float* rope_cos_all;     // (seq_len * head_size/2) - cos for all positions (dense layers)
    float* rope_sin_all;     // (seq_len * head_size/2) - sin for all positions (dense layers)
    float* rope_cos_swa_all; // (seq_len * head_size/2) - cos for all positions (SWA layers)
    float* rope_sin_swa_all; // (seq_len * head_size/2) - sin for all positions (SWA layers)
    int rope_filled;         // positions [0, rope_filled) of the sin/cos tables are computed
    // cached constants to avoid recomputation in transformer
    int head_size;
    int kv_dim;
    int q_dim;
    int kv_mul;
    size_t head_seq_bytes;       // seq_len * kv_pos_bytes (per-head KV stride)
    int kv_pos_bytes;            // 2 * head_q8_bytes: K and V of one position
    size_t kv_cache_layer_size;  // n_kv_heads * head_seq_bytes (for layer offset calculation)
    int head_q8_bytes;        // bytes per head in Q8_0 format (precomputed)
    float attn_scale;         // 1/sqrt(head_size) for attention scaling
    float embed_scale;        // sqrt(dim) for Gemma3 embedding scaling
    float inv_dim;            // 1.0/dim for rmsnorm
    float inv_head_size;      // 1.0/head_size for per-head rmsnorm
    // pre-computed head offset tables (avoid repeated multiply/divide in attention loop)
    int* head_q_offsets;      // (n_heads,) h * head_size
    int* head_att_offsets;    // (n_heads,) h * seq_len
    int* head_kv_indices;     // (n_heads,) h / kv_mul (GQA mapping)
    size_t* head_kv_byte_offsets; // (n_heads,) kv_head * head_seq_bytes
    // Q8_0 quantized query buffer for int8*int8 attention scoring
    uint8_t* qQ8;             // (n_heads * head_q8_bytes,) Q8_0 quantized query
    int8_t*  qQ8i8;           // int8 view of qQ8
    // per-layer RoPE table pointers (avoid modulo check per layer)
    float** rope_cos_layer;   // (n_layers,) pointer to correct cos table + pos offset base
    float** rope_sin_layer;   // (n_layers,) pointer to correct sin table + pos offset base
    // Batch buffers for prefill (flat arrays, stride = dimension)
    float* batch_x;       // PREFILL_BATCH_SIZE * dim
    float* batch_xb;      // PREFILL_BATCH_SIZE * max_dim
    float* batch_xb2;     // PREFILL_BATCH_SIZE * dim
    float* batch_q;       // PREFILL_BATCH_SIZE * q_dim
    float* batch_k;       // PREFILL_BATCH_SIZE * kv_dim
    float* batch_v;       // PREFILL_BATCH_SIZE * kv_dim
    float* batch_hb;      // PREFILL_BATCH_SIZE * hidden_dim
    float* batch_hb2;     // PREFILL_BATCH_SIZE * hidden_dim
    block_q8_0* batch_q8; // PREFILL_BATCH_SIZE * max_q8_blocks
    int batch_q8_stride;  // max_q8_blocks per batch element
    int max_dim;          // max(dim, q_dim) - stride for batch_xb
} RunState;

// Global memory tracking for cleanup
static void* mapped_data = NULL;
static size_t mapped_size = 0;
static float** weight_allocations = NULL;
static int num_weight_allocations = 0;

// One block shared by the three phases of a run, which never overlap:
// tokenization (vocabulary lookup tables), prefill (batch buffers) and
// generation (logits). Sized for the largest of the three.
static void* run_scratch = NULL;
static size_t run_scratch_size = 0;

void malloc_run_state(RunState* s, Config* p, const float* rope_factors) {
    // Use explicit head_dim for Gemma3, computed for others
    int head_size = p->head_dim > 0 ? p->head_dim : p->dim / p->n_heads;
    int kv_dim = p->n_kv_heads * head_size;
    int q_dim = p->n_heads * head_size;  // total Q dimension (for Gemma3)

    // For Gemma3, q_dim may differ from dim, so use max of both for buffers that need both
    int max_dim = p->dim > q_dim ? p->dim : q_dim;

    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(max_dim, sizeof(float));  // needs dim for rmsnorm input, q_dim for attention output
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->q = calloc(q_dim, sizeof(float));   // use q_dim for query
    s->k = calloc(kv_dim, sizeof(float));
    s->v = calloc(kv_dim, sizeof(float));
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = NULL;  // set by use_logits_buffer() once the prefill is done
    // Q8_0 KV cache: 34 bytes per 32 floats
    // Per-head layout: [layer][kv_head][position][K head][V head] for cache
    // locality; K and V of a position side by side, so the pages the positions
    // used so far touch are as few as possible (calloc only maps what is written)
    int head_q8_bytes_init = (head_size / QK8_0) * Q8_0_BLOCK_SIZE;
    size_t head_seq_bytes = (size_t)p->seq_len * 2 * head_q8_bytes_init;
    size_t kv_cache_layer_bytes = p->n_kv_heads * head_seq_bytes;
    size_t kv_cache_total = (size_t)p->n_layers * kv_cache_layer_bytes;
    s->key_cache = calloc(kv_cache_total, 1);
    s->value_cache = s->key_cache ? s->key_cache + head_q8_bytes_init : NULL;
    if (!s->key_cache) {
        fprintf(stderr, "Failed to allocate KV cache (%.1f GB requested per cache, %.1f GB total)\n",
                (double)kv_cache_total / 2.0 / (1024.0 * 1024.0 * 1024.0),
                (double)kv_cache_total / (1024.0 * 1024.0 * 1024.0));
        fprintf(stderr, "Try reducing with: -context_size 4096\n");
        exit(1);
    }

    // Pre-compute RoPE frequencies to avoid powf in hot loop
    int rope_size = head_size / 2;
    s->rope_freqs = calloc(rope_size, sizeof(float));
    for (int i = 0; i < rope_size; i++) {
        s->rope_freqs[i] = 1.0f / powf(p->rope_theta, (float)(i * 2) / (float)head_size) / p->rope_scale;
        if (rope_factors) s->rope_freqs[i] /= rope_factors[i];
    }

    // Pre-compute SWA RoPE frequencies (for Gemma3 sliding window attention layers)
    s->rope_freqs_swa = calloc(rope_size, sizeof(float));
    float swa_theta = p->rope_theta_swa > 0 ? p->rope_theta_swa : 10000.0f;
    for (int i = 0; i < rope_size; i++) {
        s->rope_freqs_swa[i] = 1.0f / powf(swa_theta, (float)(i * 2) / (float)head_size);
    }

    // RoPE sin/cos tables for all positions (eliminates sin/cos from transformer hot loop).
    // Only allocated here: rope_fill() computes the rows of a position the first
    // time it is used, so the pages of unused positions are never touched.
    int seq_len = p->seq_len;
    s->rope_filled = 0;
    s->rope_cos_all = calloc((size_t)seq_len * rope_size, sizeof(float));
    s->rope_sin_all = calloc((size_t)seq_len * rope_size, sizeof(float));
    // SWA sin/cos tables (only for Gemma models)
    if (p->is_gemma3) {
        s->rope_cos_swa_all = calloc((size_t)seq_len * rope_size, sizeof(float));
        s->rope_sin_swa_all = calloc((size_t)seq_len * rope_size, sizeof(float));
    } else {
        s->rope_cos_swa_all = s->rope_cos_all;
        s->rope_sin_swa_all = s->rope_sin_all;
    }

    // Cache frequently used values
    s->head_size = head_size;
    s->kv_dim = kv_dim;
    s->q_dim = q_dim;
    int kv_mul = p->n_heads / p->n_kv_heads;
    s->kv_mul = kv_mul;
    int head_q8_bytes = (head_size / QK8_0) * Q8_0_BLOCK_SIZE;
    s->head_q8_bytes = head_q8_bytes;
    s->kv_pos_bytes = 2 * head_q8_bytes;
    s->head_seq_bytes = (size_t)p->seq_len * s->kv_pos_bytes;
    s->kv_cache_layer_size = p->n_kv_heads * s->head_seq_bytes;
    s->attn_scale = 1.0f / sqrtf((float)head_size);
    s->embed_scale = sqrtf((float)p->dim);
    s->inv_dim = 1.0f / (float)p->dim;
    s->inv_head_size = 1.0f / (float)head_size;

    // Q8_0 quantized query buffer for int8*int8 attention scoring
    int qQ8TotalBytes = p->n_heads * head_q8_bytes;
    s->qQ8 = calloc(qQ8TotalBytes, 1);
    s->qQ8i8 = (int8_t*)s->qQ8;

    // Pre-compute head offset tables (avoid repeated multiply/divide in attention loop)
    s->head_q_offsets = calloc(p->n_heads, sizeof(int));
    s->head_att_offsets = calloc(p->n_heads, sizeof(int));
    s->head_kv_indices = calloc(p->n_heads, sizeof(int));
    s->head_kv_byte_offsets = calloc(p->n_heads, sizeof(size_t));
    for (int h = 0; h < p->n_heads; h++) {
        s->head_q_offsets[h] = h * head_size;
#ifdef _OPENMP
        s->head_att_offsets[h] = h * p->seq_len;
#else
        // The groups of heads run one after the other and share the same rows
        s->head_att_offsets[h] = h % kv_mul * p->seq_len;
#endif
        s->head_kv_indices[h] = h / kv_mul;
        s->head_kv_byte_offsets[h] = (h / kv_mul) * s->head_seq_bytes;
    }

    // Pre-compute per-layer RoPE table pointers (avoid modulo check per layer)
    s->rope_cos_layer = calloc(p->n_layers, sizeof(float*));
    s->rope_sin_layer = calloc(p->n_layers, sizeof(float*));
    for (int l = 0; l < p->n_layers; l++) {
        int is_swa = (p->swa_pattern > 0) && (l % p->swa_pattern < p->swa_pattern - 1);
        if (p->is_gemma3 && is_swa) {
            s->rope_cos_layer[l] = s->rope_cos_swa_all;
            s->rope_sin_layer[l] = s->rope_sin_swa_all;
        } else {
            s->rope_cos_layer[l] = s->rope_cos_all;
            s->rope_sin_layer[l] = s->rope_sin_all;
        }
    }

    // Batch buffers for prefill: carved out of the scratch block by use_prefill_buffers()
    s->max_dim = max_dim;

    int max_cols = p->dim;
    if (q_dim > max_cols) max_cols = q_dim;
    if (p->hidden_dim > max_cols) max_cols = p->hidden_dim;
    s->batch_q8_stride = (max_cols + QK8_0 - 1) / QK8_0;

    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->k || !s->v || !s->att || !s->key_cache
     || !s->rope_freqs || !s->rope_freqs_swa
     || !s->rope_cos_all || !s->rope_sin_all || !s->rope_cos_swa_all || !s->rope_sin_swa_all
     || !s->head_q_offsets || !s->head_att_offsets
     || !s->head_kv_indices || !s->head_kv_byte_offsets
     || !s->qQ8
     || !s->rope_cos_layer || !s->rope_sin_layer) {
        fprintf(stderr, "malloc failed!\n");
        exit(1);
    }
}

// Compute the RoPE sin/cos rows of the positions below `upto` that are not filled yet
static void rope_fill(RunState* s, int upto) {
    int rope_size = s->head_size / 2;
    int has_swa = (s->rope_cos_swa_all != s->rope_cos_all);
    for (int pos = s->rope_filled; pos < upto; pos++) {
        int base = pos * rope_size;
        for (int i = 0; i < rope_size; i++) {
            float val = pos * s->rope_freqs[i];
            s->rope_cos_all[base + i] = cosf(val);
            s->rope_sin_all[base + i] = sinf(val);
        }
        if (has_swa) {
            for (int i = 0; i < rope_size; i++) {
                float val = pos * s->rope_freqs_swa[i];
                s->rope_cos_swa_all[base + i] = cosf(val);
                s->rope_sin_swa_all[base + i] = sinf(val);
            }
        }
    }
    if (upto > s->rope_filled) s->rope_filled = upto;
}

// Bytes of the prefill batch buffers (PREFILL_BATCH_SIZE rows of each)
static size_t prefill_buffers_size(RunState* s, Config* p) {
    size_t row_floats = (size_t)p->dim * 2 + s->max_dim + s->q_dim + (size_t)s->kv_dim * 2 + (size_t)p->hidden_dim * 2;
    return (size_t)PREFILL_BATCH_SIZE * (row_floats * sizeof(float) + (size_t)s->batch_q8_stride * sizeof(block_q8_0));
}

// Prefill phase: the batch buffers take the scratch block
static void use_prefill_buffers(RunState* s, Config* p) {
    memset(run_scratch, 0, prefill_buffers_size(s, p));
    float* next = (float*)run_scratch;
    s->batch_x = next;
    next += (size_t)PREFILL_BATCH_SIZE * p->dim;
    s->batch_xb = next;
    next += (size_t)PREFILL_BATCH_SIZE * s->max_dim;
    s->batch_xb2 = next;
    next += (size_t)PREFILL_BATCH_SIZE * p->dim;
    s->batch_q = next;
    next += (size_t)PREFILL_BATCH_SIZE * s->q_dim;
    s->batch_k = next;
    next += (size_t)PREFILL_BATCH_SIZE * s->kv_dim;
    s->batch_v = next;
    next += (size_t)PREFILL_BATCH_SIZE * s->kv_dim;
    s->batch_hb = next;
    next += (size_t)PREFILL_BATCH_SIZE * p->hidden_dim;
    s->batch_hb2 = next;
    next += (size_t)PREFILL_BATCH_SIZE * p->hidden_dim;
    s->batch_q8 = (block_q8_0*)next;
}

// Generation phase: the logits take the scratch block
static void use_logits_buffer(RunState* s, Config* p) {
    s->batch_x = s->batch_xb = s->batch_xb2 = NULL;
    s->batch_q = s->batch_k = s->batch_v = NULL;
    s->batch_hb = s->batch_hb2 = NULL;
    s->batch_q8 = NULL;
    s->logits = (float*)run_scratch;
    memset(s->logits, 0, (size_t)p->vocab_size * sizeof(float));
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->key_cache);  // value_cache points inside it
    free(s->rope_freqs);
    free(s->rope_freqs_swa);
    free(s->rope_cos_all);
    free(s->rope_sin_all);
    if (s->rope_cos_swa_all != s->rope_cos_all) free(s->rope_cos_swa_all);
    if (s->rope_sin_swa_all != s->rope_sin_all) free(s->rope_sin_swa_all);
    free(s->head_q_offsets);
    free(s->head_att_offsets);
    free(s->head_kv_indices);
    free(s->head_kv_byte_offsets);
    free(s->qQ8);
    free(s->rope_cos_layer);
    free(s->rope_sin_layer);
}

// ----------------------------------------------------------------------------
// FP16 conversion utilities - Pre-computed lookup table for O(1) conversion

// Pre-computed FP16 to FP32 lookup table (256KB - all 65536 possible FP16 values)
static float fp16_table[65536];

static void init_fp16_table(void) {
    for (int i = 0; i < 65536; i++) {
        uint16_t h = (uint16_t)i;
        uint32_t sign = (h & 0x8000) << 16;
        uint32_t exp = (h >> 10) & 0x1F;
        uint32_t mant = h & 0x3FF;

        if (exp == 0) {
            if (mant == 0) {
                uint32_t result = sign;
                fp16_table[i] = *(float*)&result;
                continue;
            } else {
                while (!(mant & 0x400)) {
                    mant <<= 1;
                    exp--;
                }
                exp++;
                mant &= ~0x400;
            }
        } else if (exp == 31) {
            uint32_t result = sign | 0x7F800000 | (mant << 13);
            fp16_table[i] = *(float*)&result;
            continue;
        }

        exp = exp + (127 - 15);
        mant = mant << 13;
        uint32_t result = sign | (exp << 23) | mant;
        fp16_table[i] = *(float*)&result;
    }
}

static inline float fp16_to_fp32(uint16_t h) {
    return fp16_table[h];
}

// FP32 to FP16 conversion (for Q8_0 input quantization)
static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    // To the nearest, and to the even one in the middle
    x += 0xfff + ((x >> 13) & 1);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FF;
    if (exp <= 0) {
        // Denormalized or zero
        if (exp < -10) return sign;  // Too small, return signed zero
        mant = (mant | 0x400) >> (1 - exp);
        return sign | mant;
    }
    if (exp >= 31) return sign | 0x7C00;
    return sign | (exp << 10) | mant;
}

// The hot kernels start on a 64-byte boundary (one instruction-fetch line), so
// their speed does not move with the code laid out before them
#if defined(__GNUC__)
#define HOT_KERNEL __attribute__((aligned(64)))
#else
#define HOT_KERNEL
#endif

// BF16 (bfloat16) to FP32 conversion
// BF16 is simply the upper 16 bits of a float32
static inline float bf16_to_fp32(uint16_t h) {
    uint32_t result = (uint32_t)h << 16;
    return *(float*)&result;
}

// ----------------------------------------------------------------------------
// Dequantization functions

void dequantize_row_q4_0(const void* src, float* dst, int k) {
    const block_q4_0* blocks = (const block_q4_0*)src;
    int nb = k / QK4_0;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);

        for (int j = 0; j < QK4_0/2; j++) {
            const int x0 = (blocks[i].qs[j] & 0x0F) - 8;
            const int x1 = (blocks[i].qs[j] >> 4) - 8;

            dst[i*QK4_0 + j]           = x0 * d;
            dst[i*QK4_0 + j + QK4_0/2] = x1 * d;
        }
    }
}

void dequantize_row_q4_1(const void* src, float* dst, int k) {
    const block_q4_1* blocks = (const block_q4_1*)src;
    int nb = k / QK4_1;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float m = fp16_to_fp32(blocks[i].m);

        for (int j = 0; j < QK4_1/2; j++) {
            const int x0 = blocks[i].qs[j] & 0x0F;
            const int x1 = blocks[i].qs[j] >> 4;

            dst[i*QK4_1 + j]           = x0 * d + m;
            dst[i*QK4_1 + j + QK4_1/2] = x1 * d + m;
        }
    }
}

void dequantize_row_q5_0(const void* src, float* dst, int k) {
    const block_q5_0* blocks = (const block_q5_0*)src;
    int nb = k / QK5_0;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        uint32_t qh = blocks[i].qh[0] | (blocks[i].qh[1] << 8) |
                      (blocks[i].qh[2] << 16) | (blocks[i].qh[3] << 24);

        for (int j = 0; j < QK5_0/2; j++) {
            const int xh_0 = ((qh >> j) & 1) << 4;
            const int xh_1 = ((qh >> (j + 16)) & 1) << 4;

            const int x0 = (blocks[i].qs[j] & 0x0F) | xh_0;
            const int x1 = (blocks[i].qs[j] >> 4) | xh_1;

            dst[i*QK5_0 + j]           = (x0 - 16) * d;
            dst[i*QK5_0 + j + QK5_0/2] = (x1 - 16) * d;
        }
    }
}

void dequantize_row_q5_1(const void* src, float* dst, int k) {
    const block_q5_1* blocks = (const block_q5_1*)src;
    int nb = k / QK5_1;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float m = fp16_to_fp32(blocks[i].m);
        uint32_t qh = blocks[i].qh[0] | (blocks[i].qh[1] << 8) |
                      (blocks[i].qh[2] << 16) | (blocks[i].qh[3] << 24);

        for (int j = 0; j < QK5_1/2; j++) {
            const int xh_0 = ((qh >> j) & 1) << 4;
            const int xh_1 = ((qh >> (j + 16)) & 1) << 4;

            const int x0 = (blocks[i].qs[j] & 0x0F) | xh_0;
            const int x1 = (blocks[i].qs[j] >> 4) | xh_1;

            dst[i*QK5_1 + j]           = x0 * d + m;
            dst[i*QK5_1 + j + QK5_1/2] = x1 * d + m;
        }
    }
}

void HOT_KERNEL dequantize_row_q8_0(const void* src, float* restrict dst, int k) {
    const block_q8_0* blocks = (const block_q8_0*)src;
    int nb = k / QK8_0;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const int8_t* restrict q = blocks[i].qs;
        float* restrict out = dst + i * QK8_0;

        // Four elements per statement group: lets the compiler emit NEON/SSE
        // int8->float converts and multiplies (the plain 32-iteration loop is
        // left scalar by clang's cost model). Same (float)q * d per element.
        for (int j = 0; j < QK8_0; j += 4) {
            out[j]     = q[j]     * d;
            out[j + 1] = q[j + 1] * d;
            out[j + 2] = q[j + 2] * d;
            out[j + 3] = q[j + 3] * d;
        }
    }
}

// Helper function to decode scale and min for Q4_K/Q5_K formats
static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

void HOT_KERNEL dequantize_row_q4_K(const void* src, float* restrict dst, int k) {
    const block_q4_K* blocks = (const block_q4_K*)src;
    int nb = k / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float dmin = fp16_to_fp32(blocks[i].dmin);

        const uint8_t* restrict q = blocks[i].qs;
        uint8_t sc, m;
        float* restrict y = dst + i * QK_K;

        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, blocks[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = dmin * m;
            get_scale_min_k4(is + 1, blocks[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = dmin * m;

            // Low and high nibbles of the same 32 bytes in one loop: the
            // compiler vectorizes it, the per-element expression is unchanged.
            for (int l = 0; l < 32; ++l) {
                y[l] = d1 * (q[l] & 0xF) - m1;
                y[l + 32] = d2 * (q[l] >> 4) - m2;
            }
            y += 64;
            q += 32;
            is += 2;
        }
    }
}

// 32 Q2_K values at one 2-bit position: 16 with scale/min 1, 16 with scale/min 2.
// A constant shift per call is what lets clang vectorize this loop.
static inline void dequantize_q2_K_32(float* restrict y, const uint8_t* restrict q, int shift,
                                      float dl1, float ml1, float dl2, float ml2) {
    for (int l = 0; l < 16; ++l) {
        y[l] = dl1 * ((q[l] >> shift) & 3) - ml1;
        y[l + 16] = dl2 * ((q[l + 16] >> shift) & 3) - ml2;
    }
}

void HOT_KERNEL dequantize_row_q2_K(const void* src, float* restrict dst, int k) {
    const block_q2_K* blocks = (const block_q2_K*)src;
    int nb = k / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float min = fp16_to_fp32(blocks[i].dmin);

        const uint8_t* q = blocks[i].qs;
        const uint8_t* scales = blocks[i].scales;

        float* y = dst + i * QK_K;
        float dl[8], ml[8];

        for (int n = 0; n < QK_K; n += 128) {
            for (int j = 0; j < 8; ++j) {
                uint8_t sc = scales[j];
                dl[j] = d * (sc & 0xF);
                ml[j] = min * (sc >> 4);
            }
            dequantize_q2_K_32(y, q, 0, dl[0], ml[0], dl[1], ml[1]);
            dequantize_q2_K_32(y + 32, q, 2, dl[2], ml[2], dl[3], ml[3]);
            dequantize_q2_K_32(y + 64, q, 4, dl[4], ml[4], dl[5], ml[5]);
            dequantize_q2_K_32(y + 96, q, 6, dl[6], ml[6], dl[7], ml[7]);
            y += 128;
            q += 32;
            scales += 8;
        }
    }
}

void HOT_KERNEL dequantize_row_q3_K(const void* src, float* restrict dst, int k) {
    const block_q3_K* x = (const block_q3_K*)src;
    int nb = k / QK_K;

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    uint32_t aux[4];
    const int8_t* scales = (const int8_t*)aux;

    for (int i = 0; i < nb; i++) {
        const float d_all = fp16_to_fp32(x[i].d);

        const uint8_t* restrict q = x[i].qs;
        const uint8_t* restrict hm = x[i].hmask;
        uint8_t m = 1;

        memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        float* restrict y = dst + i * QK_K;
        for (int n = 0; n < QK_K; n += 128) {
            for (int j = 0; j < 4; ++j) {
                const int shift = 2 * j;
                const float dl1 = d_all * (scales[is++] - 32);
                const float dl2 = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    y[l] = dl1 * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    y[l + 16] = dl2 * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                y += 32;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void HOT_KERNEL dequantize_row_q5_K(const void* src, float* dst, int k) {
    const block_q5_K* x = (const block_q5_K*)src;
    int nb = k / QK_K;

    for (int i = 0; i < nb; i++) {
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;

        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        float* y = dst + i * QK_K;

        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;

            for (int l = 0; l < 32; ++l) {
                *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            }

            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void HOT_KERNEL dequantize_row_q6_K(const void* src, float* restrict dst, int k) {
    const block_q6_K* x = (const block_q6_K*)src;
    int nb = k / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);

        const uint8_t* restrict ql = x[i].ql;
        const uint8_t* restrict qh = x[i].qh;
        const int8_t* sc = x[i].scales;

        float* restrict y = dst + i * QK_K;

        for (int n = 0; n < QK_K; n += 128) {
            // 16-element halves so each scale product is loop-invariant;
            // d * sc[...] * q evaluates left to right, as before.
            for (int h = 0; h < 2; h++) {
                const float d0 = d * sc[h + 0];
                const float d2 = d * sc[h + 2];
                const float d4 = d * sc[h + 4];
                const float d6 = d * sc[h + 6];
                const uint8_t* restrict qlh = ql + 16 * h;
                const uint8_t* restrict qhh = qh + 16 * h;
                float* restrict yh = y + 16 * h;
                for (int l = 0; l < 16; ++l) {
                    const int8_t q1 = (int8_t)((qlh[l +  0] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = (int8_t)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = (int8_t)((qlh[l +  0]  >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = (int8_t)((qlh[l + 32]  >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                    yh[l +  0] = d0 * q1;
                    yh[l + 32] = d2 * q2;
                    yh[l + 64] = d4 * q3;
                    yh[l + 96] = d6 * q4;
                }
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequantize_row_f16(const void* src, float* dst, int k) {
    const uint16_t* src16 = (const uint16_t*)src;
    for (int i = 0; i < k; i++) {
        dst[i] = fp16_to_fp32(src16[i]);
    }
}

void dequantize_row_bf16(const void* src, float* dst, int k) {
    const uint16_t* src16 = (const uint16_t*)src;
    for (int i = 0; i < k; i++) {
        dst[i] = bf16_to_fp32(src16[i]);
    }
}

// IQ4_NL dequantization - uses non-linear lookup table
void dequantize_row_iq4_nl(const void* src, float* dst, int k) {
    const block_iq4_nl* blocks = (const block_iq4_nl*)src;
    int nb = k / QK4_NL;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const uint8_t* qs = blocks[i].qs;

        for (int j = 0; j < QK4_NL/2; ++j) {
            dst[i*QK4_NL + j]             = d * kvalues_iq4nl[qs[j] & 0xf];
            dst[i*QK4_NL + j + QK4_NL/2]  = d * kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

// Generic dequantization dispatcher
float* dequantize_tensor(const void* src, int n_elements, enum ggml_type type) {
    float* dst = malloc(n_elements * sizeof(float));
    if (!dst) {
        fprintf(stderr, "Failed to allocate memory for dequantization\n");
        exit(1);
    }

    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, src, n_elements * sizeof(float));
            break;
        case GGML_TYPE_F16:
            dequantize_row_f16(src, dst, n_elements);
            break;
        case GGML_TYPE_Q4_0:
            dequantize_row_q4_0(src, dst, n_elements);
            break;
        case GGML_TYPE_Q4_1:
            dequantize_row_q4_1(src, dst, n_elements);
            break;
        case GGML_TYPE_Q5_0:
            dequantize_row_q5_0(src, dst, n_elements);
            break;
        case GGML_TYPE_Q5_1:
            dequantize_row_q5_1(src, dst, n_elements);
            break;
        case GGML_TYPE_Q8_0:
            dequantize_row_q8_0(src, dst, n_elements);
            break;
        case GGML_TYPE_Q2_K:
            dequantize_row_q2_K(src, dst, n_elements);
            break;
        case GGML_TYPE_Q3_K:
            dequantize_row_q3_K(src, dst, n_elements);
            break;
        case GGML_TYPE_Q4_K:
            dequantize_row_q4_K(src, dst, n_elements);
            break;
        case GGML_TYPE_Q5_K:
            dequantize_row_q5_K(src, dst, n_elements);
            break;
        case GGML_TYPE_Q6_K:
            dequantize_row_q6_K(src, dst, n_elements);
            break;
        case GGML_TYPE_IQ4_NL:
            dequantize_row_iq4_nl(src, dst, n_elements);
            break;
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_ALT:
            dequantize_row_bf16(src, dst, n_elements);
            break;
        default:
            fprintf(stderr, "Unsupported quantization type: %d\n", type);
            free(dst);
            exit(1);
    }

    return dst;
}

// Dequantize a single row from quantized data into a caller-provided float buffer
void dequantize_row(float* dst, const void* src, int n_cols, enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, src, n_cols * sizeof(float));
            break;
        case GGML_TYPE_F16:
            dequantize_row_f16(src, dst, n_cols);
            break;
        case GGML_TYPE_Q4_0:
            dequantize_row_q4_0(src, dst, n_cols);
            break;
        case GGML_TYPE_Q4_1:
            dequantize_row_q4_1(src, dst, n_cols);
            break;
        case GGML_TYPE_Q5_0:
            dequantize_row_q5_0(src, dst, n_cols);
            break;
        case GGML_TYPE_Q5_1:
            dequantize_row_q5_1(src, dst, n_cols);
            break;
        case GGML_TYPE_Q8_0:
            dequantize_row_q8_0(src, dst, n_cols);
            break;
        case GGML_TYPE_Q2_K:
            dequantize_row_q2_K(src, dst, n_cols);
            break;
        case GGML_TYPE_Q3_K:
            dequantize_row_q3_K(src, dst, n_cols);
            break;
        case GGML_TYPE_Q4_K:
            dequantize_row_q4_K(src, dst, n_cols);
            break;
        case GGML_TYPE_Q5_K:
            dequantize_row_q5_K(src, dst, n_cols);
            break;
        case GGML_TYPE_Q6_K:
            dequantize_row_q6_K(src, dst, n_cols);
            break;
        case GGML_TYPE_IQ4_NL:
            dequantize_row_iq4_nl(src, dst, n_cols);
            break;
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_ALT:
            dequantize_row_bf16(src, dst, n_cols);
            break;
        default:
            fprintf(stderr, "Unsupported quantization type in dequantize_row: %d\n", type);
            exit(1);
    }
}

// Get block size for quantization type
int get_block_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return 1;
        case GGML_TYPE_F16: return 1;
        case GGML_TYPE_Q4_0: return QK4_0;
        case GGML_TYPE_Q4_1: return QK4_1;
        case GGML_TYPE_Q5_0: return QK5_0;
        case GGML_TYPE_Q5_1: return QK5_1;
        case GGML_TYPE_Q8_0: return QK8_0;
        case GGML_TYPE_Q4_K: return QK_K;
        case GGML_TYPE_Q6_K: return QK_K;
        case GGML_TYPE_Q2_K: return QK_K;
        case GGML_TYPE_Q3_K: return QK_K;
        case GGML_TYPE_Q5_K: return QK_K;
        case GGML_TYPE_IQ4_NL: return QK4_NL;
        case GGML_TYPE_BF16: return 1;
        case GGML_TYPE_BF16_ALT: return 1;
        default: return 1;
    }
}

// Get bytes per block for quantization type
size_t get_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return sizeof(float);
        case GGML_TYPE_F16: return sizeof(uint16_t);
        case GGML_TYPE_BF16: return sizeof(uint16_t);
        case GGML_TYPE_BF16_ALT: return sizeof(uint16_t);
        case GGML_TYPE_Q4_0: return sizeof(block_q4_0);
        case GGML_TYPE_Q4_1: return sizeof(block_q4_1);
        case GGML_TYPE_Q5_0: return sizeof(block_q5_0);
        case GGML_TYPE_Q5_1: return sizeof(block_q5_1);
        case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
        case GGML_TYPE_Q2_K: return sizeof(block_q2_K);
        case GGML_TYPE_Q3_K: return sizeof(block_q3_K);
        case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K: return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
        case GGML_TYPE_IQ4_NL: return sizeof(block_iq4_nl);
        default: return 0;
    }
}

// ----------------------------------------------------------------------------
// Fused quantized vector-matrix multiplication
// These compute dot products directly from quantized weights without full dequantization
// Each row is processed independently: xout[i] = dot(x, w_row[i])

// Fused dot product for Q4_0: computes dot(x, quantized_row) for one row
static inline float vec_dot_q4_0(const float* x, const void* w, int n) {
    const block_q4_0* blocks = (const block_q4_0*)w;
    int nb = n / QK4_0;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const uint8_t* qs = blocks[i].qs;
        const float* xb = x + i * QK4_0;

        float block_sum = 0.0f;
        for (int j = 0; j < QK4_0/2; j++) {
            const int x0 = (qs[j] & 0x0F) - 8;
            const int x1 = (qs[j] >> 4) - 8;
            block_sum += xb[j] * x0 + xb[j + QK4_0/2] * x1;
        }
        sum += block_sum * d;
    }
    return sum;
}

// Fused dot product for Q4_1
static inline float vec_dot_q4_1(const float* x, const void* w, int n) {
    const block_q4_1* blocks = (const block_q4_1*)w;
    int nb = n / QK4_1;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float m = fp16_to_fp32(blocks[i].m);
        const uint8_t* qs = blocks[i].qs;
        const float* xb = x + i * QK4_1;

        float block_sum = 0.0f;
        float x_sum = 0.0f;
        for (int j = 0; j < QK4_1/2; j++) {
            const int x0 = qs[j] & 0x0F;
            const int x1 = qs[j] >> 4;
            block_sum += xb[j] * x0 + xb[j + QK4_1/2] * x1;
            x_sum += xb[j] + xb[j + QK4_1/2];
        }
        sum += block_sum * d + x_sum * m;
    }
    return sum;
}

// Fused dot product for Q5_0
static inline float vec_dot_q5_0(const float* x, const void* w, int n) {
    const block_q5_0* blocks = (const block_q5_0*)w;
    int nb = n / QK5_0;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        uint32_t qh = blocks[i].qh[0] | (blocks[i].qh[1] << 8) |
                      (blocks[i].qh[2] << 16) | (blocks[i].qh[3] << 24);
        const uint8_t* qs = blocks[i].qs;
        const float* xb = x + i * QK5_0;

        float block_sum = 0.0f;
        for (int j = 0; j < QK5_0/2; j++) {
            const int xh_0 = ((qh >> j) & 1) << 4;
            const int xh_1 = ((qh >> (j + 16)) & 1) << 4;
            const int x0 = ((qs[j] & 0x0F) | xh_0) - 16;
            const int x1 = ((qs[j] >> 4) | xh_1) - 16;
            block_sum += xb[j] * x0 + xb[j + QK5_0/2] * x1;
        }
        sum += block_sum * d;
    }
    return sum;
}

// Fused dot product for Q5_1
static inline float vec_dot_q5_1(const float* x, const void* w, int n) {
    const block_q5_1* blocks = (const block_q5_1*)w;
    int nb = n / QK5_1;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float m = fp16_to_fp32(blocks[i].m);
        uint32_t qh = blocks[i].qh[0] | (blocks[i].qh[1] << 8) |
                      (blocks[i].qh[2] << 16) | (blocks[i].qh[3] << 24);
        const uint8_t* qs = blocks[i].qs;
        const float* xb = x + i * QK5_1;

        float block_sum = 0.0f;
        float x_sum = 0.0f;
        for (int j = 0; j < QK5_1/2; j++) {
            const int xh_0 = ((qh >> j) & 1) << 4;
            const int xh_1 = ((qh >> (j + 16)) & 1) << 4;
            const int x0 = (qs[j] & 0x0F) | xh_0;
            const int x1 = (qs[j] >> 4) | xh_1;
            block_sum += xb[j] * x0 + xb[j + QK5_1/2] * x1;
            x_sum += xb[j] + xb[j + QK5_1/2];
        }
        sum += block_sum * d + x_sum * m;
    }
    return sum;
}

// Fused dot product for Q8_0
static inline float vec_dot_q8_0(const float* x, const void* w, int n) {
    const block_q8_0* blocks = (const block_q8_0*)w;
    int nb = n / QK8_0;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const int8_t* qs = blocks[i].qs;
        const float* xb = x + i * QK8_0;

        float block_sum = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            block_sum += xb[j] * qs[j];
        }
        sum += block_sum * d;
    }
    return sum;
}

// Fused dot product for Q2_K
static inline float vec_dot_q2_K(const float* x, const void* w, int n) {
    const block_q2_K* blocks = (const block_q2_K*)w;
    int nb = n / QK_K;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float dmin = fp16_to_fp32(blocks[i].dmin);
        const uint8_t* q = blocks[i].qs;
        const uint8_t* scales = blocks[i].scales;
        const float* xb = x + i * QK_K;

        int is = 0;
        float block_sum = 0.0f;

        for (int n_outer = 0; n_outer < QK_K; n_outer += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);

                for (int l = 0; l < 16; ++l) {
                    int idx = n_outer + j * 32 + l;
                    float w_val = dl * ((q[l] >> shift) & 3) - ml;
                    block_sum += xb[idx] * w_val;
                }

                sc = scales[is++];
                dl = d * (sc & 0xF);
                ml = dmin * (sc >> 4);

                for (int l = 0; l < 16; ++l) {
                    int idx = n_outer + j * 32 + 16 + l;
                    float w_val = dl * ((q[l + 16] >> shift) & 3) - ml;
                    block_sum += xb[idx] * w_val;
                }

                shift += 2;
            }
            q += 32;
        }
        sum += block_sum;
    }
    return sum;
}

// Fused dot product for Q3_K
static inline float vec_dot_q3_K(const float* x, const void* w, int n) {
    const block_q3_K* blocks = (const block_q3_K*)w;
    int nb = n / QK_K;
    float sum = 0.0f;

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    for (int i = 0; i < nb; i++) {
        const float d_all = fp16_to_fp32(blocks[i].d);
        const uint8_t* q = blocks[i].qs;
        const uint8_t* hm = blocks[i].hmask;
        const float* xb = x + i * QK_K;

        uint32_t aux[4];
        const int8_t* scales = (const int8_t*)aux;
        memcpy(aux, blocks[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        float block_sum = 0.0f;
        uint8_t m = 1;

        for (int n_outer = 0; n_outer < QK_K; n_outer += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int idx = n_outer + j * 32 + l;
                    int8_t w_val = ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    block_sum += xb[idx] * dl * w_val;
                }

                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int idx = n_outer + j * 32 + 16 + l;
                    int8_t w_val = ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    block_sum += xb[idx] * dl * w_val;
                }

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
        sum += block_sum;
    }
    return sum;
}

// Fused dot product for Q4_K
static inline float vec_dot_q4_K(const float* x, const void* w, int n) {
    const block_q4_K* blocks = (const block_q4_K*)w;
    int nb = n / QK_K;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const float dmin = fp16_to_fp32(blocks[i].dmin);
        const uint8_t* q = blocks[i].qs;
        const float* xb = x + i * QK_K;

        int is = 0;
        float block_sum = 0.0f;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blocks[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = dmin * m;
            get_scale_min_k4(is + 1, blocks[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = dmin * m;

            for (int l = 0; l < 32; ++l) {
                float w_val = d1 * (q[l] & 0xF) - m1;
                block_sum += xb[j + l] * w_val;
            }
            for (int l = 0; l < 32; ++l) {
                float w_val = d2 * (q[l] >> 4) - m2;
                block_sum += xb[j + 32 + l] * w_val;
            }
            q += 32;
            is += 2;
        }
        sum += block_sum;
    }
    return sum;
}

// Fused dot product for Q5_K
static inline float vec_dot_q5_K(const float* x, const void* w, int n) {
    const block_q5_K* blocks = (const block_q5_K*)w;
    int nb = n / QK_K;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const uint8_t* ql = blocks[i].qs;
        const uint8_t* qh = blocks[i].qh;
        const float d = fp16_to_fp32(blocks[i].d);
        const float dmin = fp16_to_fp32(blocks[i].dmin);
        const float* xb = x + i * QK_K;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        float block_sum = 0.0f;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blocks[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = dmin * m;
            get_scale_min_k4(is + 1, blocks[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = dmin * m;

            for (int l = 0; l < 32; ++l) {
                float w_val = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                block_sum += xb[j + l] * w_val;
            }
            for (int l = 0; l < 32; ++l) {
                float w_val = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
                block_sum += xb[j + 32 + l] * w_val;
            }

            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        sum += block_sum;
    }
    return sum;
}

// Fused dot product for Q6_K
static inline float vec_dot_q6_K(const float* x, const void* w, int n) {
    const block_q6_K* blocks = (const block_q6_K*)w;
    int nb = n / QK_K;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const uint8_t* ql = blocks[i].ql;
        const uint8_t* qh = blocks[i].qh;
        const int8_t* sc = blocks[i].scales;
        const float* xb = x + i * QK_K;

        float block_sum = 0.0f;

        for (int n_outer = 0; n_outer < QK_K; n_outer += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

                block_sum += xb[n_outer + l +  0] * d * sc[is + 0] * q1;
                block_sum += xb[n_outer + l + 32] * d * sc[is + 2] * q2;
                block_sum += xb[n_outer + l + 64] * d * sc[is + 4] * q3;
                block_sum += xb[n_outer + l + 96] * d * sc[is + 6] * q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += block_sum;
    }
    return sum;
}

// Fused dot product for IQ4_NL
static inline float vec_dot_iq4_nl(const float* x, const void* w, int n) {
    const block_iq4_nl* blocks = (const block_iq4_nl*)w;
    int nb = n / QK4_NL;
    float sum = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(blocks[i].d);
        const uint8_t* qs = blocks[i].qs;
        const float* xb = x + i * QK4_NL;

        float block_sum = 0.0f;
        for (int j = 0; j < QK4_NL/2; ++j) {
            block_sum += xb[j] * kvalues_iq4nl[qs[j] & 0xf];
            block_sum += xb[j + QK4_NL/2] * kvalues_iq4nl[qs[j] >> 4];
        }
        sum += block_sum * d;
    }
    return sum;
}

// Fused dot product for F16
static inline float vec_dot_f16(const float* x, const void* w, int n) {
    const uint16_t* w16 = (const uint16_t*)w;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * fp16_to_fp32(w16[i]);
    }
    return sum;
}

// Fused dot product for BF16
static inline float vec_dot_bf16(const float* x, const void* w, int n) {
    const uint16_t* w16 = (const uint16_t*)w;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * bf16_to_fp32(w16[i]);
    }
    return sum;
}

// Fused dot product for F32 (reference)
static inline float vec_dot_f32(const float* x, const void* w, int n) {
    const float* wf = (const float*)w;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * wf[i];
    }
    return sum;
}

// ----------------------------------------------------------------------------
// Quantized input (Q8_0) dot products - integer arithmetic for faster matmul
// Quantize input x to Q8_0 once, then use int8*int dot products per row

// Global Q8_0 buffer for quantized input (allocated once, reused per matmul)
static block_q8_0* q8_buf = NULL;

// Per-thread dequantize buffer for 4-row matmul (4 * max_cols floats per thread)
static float* deq_buf = NULL;
static int deq_buf_stride = 0;

// Quantize a float vector to Q8_0 format
static void quantize_row_q8_0(const float* x, block_q8_0* y, int n) {
    int nb = n / QK8_0;
    for (int i = 0; i < nb; i++) {
        const float* xb = x + i * QK8_0;
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float v = xb[j] < 0 ? -xb[j] : xb[j];
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = d > 0.0f ? 127.0f / amax : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < QK8_0; j++) {
            float v = xb[j] * id;
            int q = (int)roundf(v);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            y[i].qs[j] = (int8_t)q;
        }
    }
}

// ----------------------------------------------------------------------------
// Q8_0 KV Cache functions
// Q8_0 format: 2 bytes (FP16 scale) + 32 bytes (int8 quants) = 34 bytes per 32 floats

// Quantize a float vector to Q8_0 format in cache buffer
static void HOT_KERNEL quantize_to_q8_0_cache(const float* src, uint8_t* dst, int count) {
    int nb = count / QK8_0;
    int bo = 0;

    for (int i = 0; i < nb; i++) {
        const float* block_src = src + i * QK8_0;

        // Find max absolute value in block
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float v = block_src[j] < 0 ? -block_src[j] : block_src[j];
            if (v > amax) amax = v;
        }

        // Compute scale
        float d = amax / 127.0f;
        float id = d > 0.0f ? 127.0f / amax : 0.0f;

        // Store scale as FP16 (little-endian)
        uint16_t d_fp16 = fp32_to_fp16(d);
        dst[bo] = d_fp16 & 0xff;
        dst[bo + 1] = (d_fp16 >> 8) & 0xff;

        // Quantize and store values
        int8_t* qs = (int8_t*)(dst + bo + 2);
        for (int j = 0; j < QK8_0; j++) {
            float v = block_src[j] * id;
            int q = (int)roundf(v);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            qs[j] = (int8_t)q;
        }

        bo += Q8_0_BLOCK_SIZE;
    }
}

// Dot product of Q8_0 quantized query with Q8_0 cached key (int8 * int8)
// Both sides are Q8_0: avoids float*int8, uses cheaper integer arithmetic
static float HOT_KERNEL dot_q8_0_q8_0_cache(const uint8_t* aQ8, const int8_t* aI8,
                                  const uint8_t* bQ8, const int8_t* bI8, int count) {
    int nb = count / QK8_0;
    float sum = 0.0f;
    int ao = 0;
    int bo = 0;

    for (int i = 0; i < nb; i++) {
        float da = fp16_to_fp32(aQ8[ao] | (aQ8[ao + 1] << 8));
        float db = fp16_to_fp32(bQ8[bo] | (bQ8[bo + 1] << 8));
        const int8_t* aqs = aI8 + ao + 2;
        const int8_t* bqs = bI8 + bo + 2;

        int isum = 0;
        for (int j = 0; j < 32; j++) {
            isum += aqs[j] * bqs[j];
        }

        sum += da * db * (float)isum;
        ao += Q8_0_BLOCK_SIZE;
        bo += Q8_0_BLOCK_SIZE;
    }
    return sum;
}

// Weighted accumulation from Q8_0 cached value to float output
static void HOT_KERNEL accum_q8_0_cache(float* restrict out, const uint8_t* restrict cache, float weight, int count) {
    // Skip near-zero attention weights
    if (weight > -1e-8f && weight < 1e-8f) {
        return;
    }

    int nb = count / QK8_0;
    int bo = 0;
    int ob = 0;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32(cache[bo] | (cache[bo + 1] << 8));
        float scale = d * weight;
        const int8_t* qs = (const int8_t*)(cache + bo + 2);

        for (int j = 0; j < QK8_0; j++) {
            out[ob + j] += qs[j] * scale;
        }

        bo += Q8_0_BLOCK_SIZE;
        ob += QK8_0;
    }
}

// Q8_0 input dot product for Q4_0 weights
static inline float vec_dot_q4_0_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q4_0* y = (const block_q4_0*)vy;
    int nb = n / QK4_0;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dw = fp16_to_fp32(y[i].d);
        float dx = fp16_to_fp32(xq[i].d);
        const uint8_t* qs = y[i].qs;
        const int8_t* xqs = xq[i].qs;
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t qByte = qs[j];
            isum += xqs[j] * ((qByte & 0x0F) - 8)
                  + xqs[j + 16] * ((qByte >> 4) - 8);
        }
        sum += dw * dx * (float)isum;
    }
    return sum;
}

// Q8_0 input dot product for Q4_1 weights
static inline float vec_dot_q4_1_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q4_1* y = (const block_q4_1*)vy;
    int nb = n / QK4_1;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dw = fp16_to_fp32(y[i].d);
        float mw = fp16_to_fp32(y[i].m);
        float dx = fp16_to_fp32(xq[i].d);
        const uint8_t* qs = y[i].qs;
        const int8_t* xqs = xq[i].qs;
        int isum = 0, xsum = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t qByte = qs[j];
            isum += xqs[j] * (qByte & 0x0F) + xqs[j + 16] * (qByte >> 4);
            xsum += xqs[j] + xqs[j + 16];
        }
        sum += dw * dx * (float)isum + mw * dx * (float)xsum;
    }
    return sum;
}

// Q8_0 input dot product for Q5_0 weights
static inline float vec_dot_q5_0_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q5_0* y = (const block_q5_0*)vy;
    int nb = n / QK5_0;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dw = fp16_to_fp32(y[i].d);
        float dx = fp16_to_fp32(xq[i].d);
        uint32_t qh = y[i].qh[0] | ((uint32_t)y[i].qh[1] << 8)
                     | ((uint32_t)y[i].qh[2] << 16) | ((uint32_t)y[i].qh[3] << 24);
        const uint8_t* qs = y[i].qs;
        const int8_t* xqs = xq[i].qs;
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            int xh_0 = ((qh >> j) & 1) << 4;
            int xh_1 = ((qh >> (j + 16)) & 1) << 4;
            uint8_t qByte = qs[j];
            isum += xqs[j] * (((qByte & 0x0F) | xh_0) - 16)
                  + xqs[j + 16] * (((qByte >> 4) | xh_1) - 16);
        }
        sum += dw * dx * (float)isum;
    }
    return sum;
}

// Q8_0 input dot product for Q5_1 weights
static inline float vec_dot_q5_1_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q5_1* y = (const block_q5_1*)vy;
    int nb = n / QK5_1;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dw = fp16_to_fp32(y[i].d);
        float mw = fp16_to_fp32(y[i].m);
        float dx = fp16_to_fp32(xq[i].d);
        uint32_t qh = y[i].qh[0] | ((uint32_t)y[i].qh[1] << 8)
                     | ((uint32_t)y[i].qh[2] << 16) | ((uint32_t)y[i].qh[3] << 24);
        const uint8_t* qs = y[i].qs;
        const int8_t* xqs = xq[i].qs;
        int isum = 0, xsum = 0;
        for (int j = 0; j < 16; j++) {
            int xh_0 = ((qh >> j) & 1) << 4;
            int xh_1 = ((qh >> (j + 16)) & 1) << 4;
            uint8_t qByte = qs[j];
            isum += xqs[j] * ((qByte & 0x0F) | xh_0)
                  + xqs[j + 16] * ((qByte >> 4) | xh_1);
            xsum += xqs[j] + xqs[j + 16];
        }
        sum += dw * dx * (float)isum + mw * dx * (float)xsum;
    }
    return sum;
}

// Q8_0 input dot product for Q8_0 weights (int8 * int8)
static inline float vec_dot_q8_0_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q8_0* y = (const block_q8_0*)vy;
    int nb = n / QK8_0;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dw = fp16_to_fp32(y[i].d);
        float dx = fp16_to_fp32(xq[i].d);
        const int8_t* wqs = y[i].qs;
        const int8_t* xqs = xq[i].qs;
        int isum = 0;
        for (int j = 0; j < 32; j++) {
            isum += xqs[j] * wqs[j];
        }
        sum += dw * dx * (float)isum;
    }
    return sum;
}

// Q8_0 input dot product for Q2_K weights
static inline float vec_dot_q2_K_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q2_K* y = (const block_q2_K*)vy;
    int nb = n / QK_K;
    float sum = 0.0f;
    int xq_idx = 0;
    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32(y[i].d);
        float dmin = fp16_to_fp32(y[i].dmin);
        const uint8_t* q = y[i].qs;
        int is = 0;
        int q_idx = 0;
        float blockSum = 0.0f;
        for (int nOuter = 0; nOuter < 256; nOuter += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dx = fp16_to_fp32(xq[xq_idx].d);
                const int8_t* xqs = xq[xq_idx].qs;
                uint8_t sc = y[i].scales[is++];
                float dl = d * (sc & 0xF);
                float ml = dmin * (sc >> 4);
                int isum1 = 0, xsum1 = 0;
                for (int l = 0; l < 16; l++) {
                    isum1 += xqs[l] * ((q[q_idx + l] >> shift) & 3);
                    xsum1 += xqs[l];
                }
                sc = y[i].scales[is++];
                float dl2 = d * (sc & 0xF);
                float ml2 = dmin * (sc >> 4);
                int isum2 = 0, xsum2 = 0;
                for (int l = 0; l < 16; l++) {
                    isum2 += xqs[16 + l] * ((q[q_idx + 16 + l] >> shift) & 3);
                    xsum2 += xqs[16 + l];
                }
                blockSum += dx * (dl * isum1 - ml * xsum1 + dl2 * isum2 - ml2 * xsum2);
                shift += 2;
                xq_idx++;
            }
            q_idx += 32;
        }
        sum += blockSum;
    }
    return sum;
}

// Q8_0 input dot product for Q3_K weights
static inline float vec_dot_q3_K_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q3_K* y = (const block_q3_K*)vy;
    int nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    float sum = 0.0f;
    int xq_idx = 0;
    for (int i = 0; i < nb; i++) {
        float d_all = fp16_to_fp32(y[i].d);
        const uint8_t* q = y[i].qs;
        const uint8_t* hm = y[i].hmask;

        uint32_t aux[4];
        const int8_t* scales = (const int8_t*)aux;
        memcpy(aux, y[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        uint8_t m = 1;
        int q_idx = 0;
        float blockSum = 0.0f;
        for (int nOuter = 0; nOuter < 256; nOuter += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dx = fp16_to_fp32(xq[xq_idx].d);
                const int8_t* xqs = xq[xq_idx].qs;
                float dl = d_all * (scales[is++] - 32);
                int isum1 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = ((q[q_idx + l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    isum1 += xqs[l] * qv;
                }
                float dl2 = d_all * (scales[is++] - 32);
                int isum2 = 0;
                for (int l = 0; l < 16; l++) {
                    int qv = ((q[q_idx + l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    isum2 += xqs[16 + l] * qv;
                }
                blockSum += dx * (dl * isum1 + dl2 * isum2);
                shift += 2;
                m <<= 1;
                xq_idx++;
            }
            q_idx += 32;
        }
        sum += blockSum;
    }
    return sum;
}

// Q8_0 input dot product for Q4_K weights
static inline float vec_dot_q4_K_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q4_K* y = (const block_q4_K*)vy;
    int nb = n / QK_K;
    float sum = 0.0f;
    int xq_idx = 0;
    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32(y[i].d);
        float dmin = fp16_to_fp32(y[i].dmin);
        const uint8_t* q = y[i].qs;
        int is = 0;
        float blockSum = 0.0f;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m_val;
            get_scale_min_k4(is + 0, y[i].scales, &sc, &m_val);
            float d1 = d * sc;
            float dm1 = dmin * m_val;
            get_scale_min_k4(is + 1, y[i].scales, &sc, &m_val);
            float d2 = d * sc;
            float dm2 = dmin * m_val;

            float dx0 = fp16_to_fp32(xq[xq_idx].d);
            const int8_t* xqs0 = xq[xq_idx].qs;
            float dx1 = fp16_to_fp32(xq[xq_idx + 1].d);
            const int8_t* xqs1 = xq[xq_idx + 1].qs;
            int isum0 = 0, xsum0 = 0, isum1 = 0, xsum1 = 0;
            for (int l = 0; l < 32; l++) {
                uint8_t qByte = q[l];
                isum0 += xqs0[l] * (qByte & 0xF);
                xsum0 += xqs0[l];
                isum1 += xqs1[l] * (qByte >> 4);
                xsum1 += xqs1[l];
            }
            blockSum += d1 * dx0 * isum0 - dm1 * dx0 * xsum0
                      + d2 * dx1 * isum1 - dm2 * dx1 * xsum1;
            q += 32;
            is += 2;
            xq_idx += 2;
        }
        sum += blockSum;
    }
    return sum;
}

// Q8_0 input dot product for Q5_K weights
static inline float vec_dot_q5_K_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q5_K* y = (const block_q5_K*)vy;
    int nb = n / QK_K;
    float sum = 0.0f;
    int xq_idx = 0;
    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32(y[i].d);
        float dmin = fp16_to_fp32(y[i].dmin);
        const uint8_t* ql = y[i].qs;
        const uint8_t* qh = y[i].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        int ql_idx = 0;
        float blockSum = 0.0f;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m_val;
            get_scale_min_k4(is + 0, y[i].scales, &sc, &m_val);
            float d1 = d * sc;
            float m1 = dmin * m_val;
            get_scale_min_k4(is + 1, y[i].scales, &sc, &m_val);
            float d2 = d * sc;
            float m2 = dmin * m_val;

            float dx0 = fp16_to_fp32(xq[xq_idx].d);
            const int8_t* xqs0 = xq[xq_idx].qs;
            float dx1 = fp16_to_fp32(xq[xq_idx + 1].d);
            const int8_t* xqs1 = xq[xq_idx + 1].qs;
            int isum0 = 0, xsum0 = 0, isum1 = 0, xsum1 = 0;
            for (int l = 0; l < 32; l++) {
                int qw_lo = (ql[ql_idx + l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                int qw_hi = (ql[ql_idx + l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                isum0 += xqs0[l] * qw_lo;
                xsum0 += xqs0[l];
                isum1 += xqs1[l] * qw_hi;
                xsum1 += xqs1[l];
            }
            blockSum += d1 * dx0 * isum0 - m1 * dx0 * xsum0
                      + d2 * dx1 * isum1 - m2 * dx1 * xsum1;
            ql_idx += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
            xq_idx += 2;
        }
        sum += blockSum;
    }
    return sum;
}

// Q8_0 input dot product for Q6_K weights
static inline float vec_dot_q6_K_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_q6_K* y = (const block_q6_K*)vy;
    int nb = n / QK_K;
    float sum = 0.0f;
    int xq_idx = 0;
    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32(y[i].d);
        const uint8_t* ql = y[i].ql;
        const uint8_t* qh = y[i].qh;
        const int8_t* sc = y[i].scales;
        float blockSum = 0.0f;
        for (int nOuter = 0; nOuter < 256; nOuter += 128) {
            int sc_base = (nOuter >> 7) * 8;
            int ql_base = nOuter >> 1;
            int qh_base = nOuter >> 2;
            float dx0 = fp16_to_fp32(xq[xq_idx].d);
            const int8_t* xqs0 = xq[xq_idx].qs;
            float dx1 = fp16_to_fp32(xq[xq_idx + 1].d);
            const int8_t* xqs1 = xq[xq_idx + 1].qs;
            float dx2 = fp16_to_fp32(xq[xq_idx + 2].d);
            const int8_t* xqs2 = xq[xq_idx + 2].qs;
            float dx3 = fp16_to_fp32(xq[xq_idx + 3].d);
            const int8_t* xqs3 = xq[xq_idx + 3].qs;
            float ds0 = d * sc[sc_base + 0], ds1 = d * sc[sc_base + 1];
            float ds2 = d * sc[sc_base + 2], ds3 = d * sc[sc_base + 3];
            float ds4 = d * sc[sc_base + 4], ds5 = d * sc[sc_base + 5];
            float ds6 = d * sc[sc_base + 6], ds7 = d * sc[sc_base + 7];
            int isum0a = 0, isum1a = 0, isum2a = 0, isum3a = 0;
            for (int l = 0; l < 16; l++) {
                int q1 = ((ql[ql_base + l] & 0xF) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[ql_base + l + 32] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32;
                isum0a += xqs0[l] * q1;
                isum1a += xqs1[l] * q2;
                isum2a += xqs2[l] * q3;
                isum3a += xqs3[l] * q4;
            }
            int isum0b = 0, isum1b = 0, isum2b = 0, isum3b = 0;
            for (int l = 16; l < 32; l++) {
                int q1 = ((ql[ql_base + l] & 0xF) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[ql_base + l + 32] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32;
                isum0b += xqs0[l] * q1;
                isum1b += xqs1[l] * q2;
                isum2b += xqs2[l] * q3;
                isum3b += xqs3[l] * q4;
            }
            blockSum += dx0 * (ds0 * isum0a + ds1 * isum0b)
                      + dx1 * (ds2 * isum1a + ds3 * isum1b)
                      + dx2 * (ds4 * isum2a + ds5 * isum2b)
                      + dx3 * (ds6 * isum3a + ds7 * isum3b);
            xq_idx += 4;
        }
        sum += blockSum;
    }
    return sum;
}

// Q8_0 input dot product for IQ4_NL weights
static inline float vec_dot_iq4_nl_q8_0(const block_q8_0* xq, const void* vy, int n) {
    const block_iq4_nl* y = (const block_iq4_nl*)vy;
    int nb = n / QK4_NL;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dw = fp16_to_fp32(y[i].d);
        float dx = fp16_to_fp32(xq[i].d);
        const uint8_t* qs = y[i].qs;
        const int8_t* xqs = xq[i].qs;
        int isum = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t qByte = qs[j];
            isum += xqs[j] * kvalues_iq4nl[qByte & 0xF]
                  + xqs[j + 16] * kvalues_iq4nl[qByte >> 4];
        }
        sum += dw * dx * (float)isum;
    }
    return sum;
}

// Function pointer type for Q8_0 input dot products
typedef float (*vec_dot_q8_func)(const block_q8_0*, const void*, int);

// Get the appropriate Q8_0 input dot function for a quantization type
// Returns NULL for types that don't benefit from Q8_0 input (F16, BF16, F32)
static inline vec_dot_q8_func get_vec_dot_q8_func(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:  return vec_dot_q4_0_q8_0;
        case GGML_TYPE_Q4_1:  return vec_dot_q4_1_q8_0;
        case GGML_TYPE_Q5_0:  return vec_dot_q5_0_q8_0;
        case GGML_TYPE_Q5_1:  return vec_dot_q5_1_q8_0;
        case GGML_TYPE_Q8_0:  return vec_dot_q8_0_q8_0;
        case GGML_TYPE_Q2_K:  return vec_dot_q2_K_q8_0;
        case GGML_TYPE_Q3_K:  return vec_dot_q3_K_q8_0;
        case GGML_TYPE_Q4_K:  return vec_dot_q4_K_q8_0;
        case GGML_TYPE_Q5_K:  return vec_dot_q5_K_q8_0;
        case GGML_TYPE_Q6_K:  return vec_dot_q6_K_q8_0;
        case GGML_TYPE_IQ4_NL: return vec_dot_iq4_nl_q8_0;
        default:              return NULL;
    }
}

// Function pointer type for vec_dot functions
typedef float (*vec_dot_func)(const float*, const void*, int);

// Get the appropriate vec_dot function for a quantization type
static inline vec_dot_func get_vec_dot_func(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:  return vec_dot_q4_0;
        case GGML_TYPE_Q4_1:  return vec_dot_q4_1;
        case GGML_TYPE_Q5_0:  return vec_dot_q5_0;
        case GGML_TYPE_Q5_1:  return vec_dot_q5_1;
        case GGML_TYPE_Q8_0:  return vec_dot_q8_0;
        case GGML_TYPE_Q2_K:  return vec_dot_q2_K;
        case GGML_TYPE_Q3_K:  return vec_dot_q3_K;
        case GGML_TYPE_Q4_K:  return vec_dot_q4_K;
        case GGML_TYPE_Q5_K:  return vec_dot_q5_K;
        case GGML_TYPE_Q6_K:  return vec_dot_q6_K;
        case GGML_TYPE_IQ4_NL: return vec_dot_iq4_nl;
        case GGML_TYPE_F16:   return vec_dot_f16;
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_ALT: return vec_dot_bf16;
        case GGML_TYPE_F32:   return vec_dot_f32;
        default:              return NULL;
    }
}

// Get the appropriate dequantize-row function for a quantization type
// Returns NULL for types that don't have row dequantizers (Q4_0, Q5_0, IQ4_NL, F16, etc.)
static inline deq_row_func get_deq_row_func(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return dequantize_row_q8_0;
        case GGML_TYPE_Q2_K: return dequantize_row_q2_K;
        case GGML_TYPE_Q3_K: return dequantize_row_q3_K;
        case GGML_TYPE_Q4_K: return dequantize_row_q4_K;
        case GGML_TYPE_Q5_K: return dequantize_row_q5_K;
        case GGML_TYPE_Q6_K: return dequantize_row_q6_K;
        default:             return NULL;
    }
}

// Get row size in bytes for a quantized type
static inline size_t get_row_size(int n_cols, enum ggml_type type) {
    int block_size = get_block_size(type);
    size_t type_size = get_type_size(type);
    return (n_cols / block_size) * type_size;
}

// Forward declarations for optimized matmul variants (defined after matmul_quantized)
void matmul_deq_4row(float* xout, const float* x, const QuantizedTensor* qw);
void matmul_deq_batch_4row(float* xout, const float* x, const QuantizedTensor* qw,
                           int batch_size, int in_stride, int out_stride);
void matmul_deq_4row(float* xout, const float* x, const QuantizedTensor* qw);
static void matmul_deq_16row(float* xout, const float* x, const QuantizedTensor* qw);

// ---------------------------------------------------------------------------
// Block-32 formats with Q8_0 activations (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL)
//
// The per-row vec_dot_*_q8_0 kernels unpack the nibbles of a weight row every
// time they run; in the batched prefill that happened once per token for every
// row. The kernels below unpack a group of 4 rows once into the per-thread
// deq_buf (the int8 weights first, then the per-block scales and mins as
// floats) and run the dot products from there. The integer block sums are
// exact, and the scale products are applied per block with the very same
// expressions and in the same order as the per-row kernels, so the results are
// bit-identical to them.

typedef void (*unpack_b32_func)(const void* src, int8_t* restrict w8,
                                float* restrict dsc, float* restrict msc, int nb);

static void unpack_row_q4_0(const void* src, int8_t* restrict w8,
                            float* restrict dsc, float* restrict msc, int nb) {
    const block_q4_0* y = (const block_q4_0*)src;
    (void)msc;
    for (int i = 0; i < nb; i++) {
        dsc[i] = fp16_to_fp32(y[i].d);
        const uint8_t* restrict qs = y[i].qs;
        int8_t* restrict o = w8 + i * 32;
        for (int j = 0; j < 16; j++) {
            o[j] = (int8_t)((qs[j] & 0x0F) - 8);
            o[j + 16] = (int8_t)((qs[j] >> 4) - 8);
        }
    }
}

static void unpack_row_q4_1(const void* src, int8_t* restrict w8,
                            float* restrict dsc, float* restrict msc, int nb) {
    const block_q4_1* y = (const block_q4_1*)src;
    for (int i = 0; i < nb; i++) {
        dsc[i] = fp16_to_fp32(y[i].d);
        msc[i] = fp16_to_fp32(y[i].m);
        const uint8_t* restrict qs = y[i].qs;
        int8_t* restrict o = w8 + i * 32;
        for (int j = 0; j < 16; j++) {
            o[j] = (int8_t)(qs[j] & 0x0F);
            o[j + 16] = (int8_t)(qs[j] >> 4);
        }
    }
}

// Bit j of the 32-bit qh word of Q5_0/Q5_1 lives in byte j >> 3, bit j & 7
static const uint8_t kbit_b32[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

static void unpack_row_q5_0(const void* src, int8_t* restrict w8,
                            float* restrict dsc, float* restrict msc, int nb) {
    const block_q5_0* y = (const block_q5_0*)src;
    (void)msc;
    for (int i = 0; i < nb; i++) {
        dsc[i] = fp16_to_fp32(y[i].d);
        const uint8_t* restrict qh = y[i].qh;
        const uint8_t* restrict qs = y[i].qs;
        int8_t* restrict o = w8 + i * 32;
        for (int j = 0; j < 16; j++) {
            const uint8_t h0 = qh[j >> 3];
            const uint8_t h1 = qh[2 + (j >> 3)];
            o[j] = (int8_t)(((qs[j] & 0x0F) | ((h0 & kbit_b32[j]) ? 16 : 0)) - 16);
            o[j + 16] = (int8_t)(((qs[j] >> 4) | ((h1 & kbit_b32[j]) ? 16 : 0)) - 16);
        }
    }
}

static void unpack_row_q5_1(const void* src, int8_t* restrict w8,
                            float* restrict dsc, float* restrict msc, int nb) {
    const block_q5_1* y = (const block_q5_1*)src;
    for (int i = 0; i < nb; i++) {
        dsc[i] = fp16_to_fp32(y[i].d);
        msc[i] = fp16_to_fp32(y[i].m);
        const uint8_t* restrict qh = y[i].qh;
        const uint8_t* restrict qs = y[i].qs;
        int8_t* restrict o = w8 + i * 32;
        for (int j = 0; j < 16; j++) {
            const uint8_t h0 = qh[j >> 3];
            const uint8_t h1 = qh[2 + (j >> 3)];
            o[j] = (int8_t)((qs[j] & 0x0F) | ((h0 & kbit_b32[j]) ? 16 : 0));
            o[j + 16] = (int8_t)((qs[j] >> 4) | ((h1 & kbit_b32[j]) ? 16 : 0));
        }
    }
}

static void unpack_row_iq4_nl(const void* src, int8_t* restrict w8,
                              float* restrict dsc, float* restrict msc, int nb) {
    const block_iq4_nl* y = (const block_iq4_nl*)src;
    (void)msc;
    for (int i = 0; i < nb; i++) {
        dsc[i] = fp16_to_fp32(y[i].d);
        const uint8_t* restrict qs = y[i].qs;
        int8_t* restrict o = w8 + i * 32;
        for (int j = 0; j < 16; j++) {
            o[j] = kvalues_iq4nl[qs[j] & 0xF];
            o[j + 16] = kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

// Unpacker for the block-32 formats (NULL for every other type); has_min tells
// whether the format carries a per-block min (Q4_1, Q5_1).
static inline unpack_b32_func get_unpack_b32_func(enum ggml_type type, int* has_min) {
    *has_min = 0;
    switch (type) {
        case GGML_TYPE_Q4_0:   return unpack_row_q4_0;
        case GGML_TYPE_Q4_1:   *has_min = 1; return unpack_row_q4_1;
        case GGML_TYPE_Q5_0:   return unpack_row_q5_0;
        case GGML_TYPE_Q5_1:   *has_min = 1; return unpack_row_q5_1;
        case GGML_TYPE_IQ4_NL: return unpack_row_iq4_nl;
        default:               return NULL;
    }
}

// Per-block sums of a Q8_0 activation row (the xsum term of the min formats).
static void block_sums_q8_0(const block_q8_0* restrict xq, int32_t* restrict xs, int nb) {
    for (int i = 0; i < nb; i++) {
        const int8_t* restrict q = xq[i].qs;
        int sum = 0;
        for (int k = 0; k < 32; k++) {
            sum += q[k];
        }
        xs[i] = sum;
    }
}

// 4 unpacked rows (int8 weights w8 with row stride n, per-block scales dsc)
// against one Q8_0 activation row: out[0..3] = the 4 dot products.
// Per row and block this is exactly vec_dot_*_q8_0: an exact integer block
// sum, then sum += dw * dx * (float)isum.
static void dot4_b32_q8_0(const int8_t* restrict w8, int n, const float* restrict dsc,
                          const block_q8_0* restrict xq, int nb, float* restrict out) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dx = fp16_to_fp32(xq[i].d);
        const int8_t* restrict x8 = xq[i].qs;
        const int8_t* restrict w0 = w8 + i * 32;
        const int8_t* restrict w1 = w0 + n;
        const int8_t* restrict w2 = w0 + 2 * n;
        const int8_t* restrict w3 = w0 + 3 * n;
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int k = 0; k < 32; k++) {
            int xk = x8[k];
            i0 += w0[k] * xk;
            i1 += w1[k] * xk;
            i2 += w2[k] * xk;
            i3 += w3[k] * xk;
        }
        s0 += dsc[i] * dx * (float)i0;
        s1 += dsc[nb + i] * dx * (float)i1;
        s2 += dsc[2 * nb + i] * dx * (float)i2;
        s3 += dsc[3 * nb + i] * dx * (float)i3;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

// Same for the formats with a per-block min (Q4_1, Q5_1): the block term is
// sum += dw * dx * (float)isum + mw * dx * (float)xsum, like vec_dot_q4_1_q8_0.
static void dot4_b32_q8_0_min(const int8_t* restrict w8, int n, const float* restrict dsc,
                              const float* restrict msc, const block_q8_0* restrict xq,
                              const int32_t* restrict xs, int nb, float* restrict out) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = 0; i < nb; i++) {
        float dx = fp16_to_fp32(xq[i].d);
        const int8_t* restrict x8 = xq[i].qs;
        const int8_t* restrict w0 = w8 + i * 32;
        const int8_t* restrict w1 = w0 + n;
        const int8_t* restrict w2 = w0 + 2 * n;
        const int8_t* restrict w3 = w0 + 3 * n;
        int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int k = 0; k < 32; k++) {
            int xk = x8[k];
            i0 += w0[k] * xk;
            i1 += w1[k] * xk;
            i2 += w2[k] * xk;
            i3 += w3[k] * xk;
        }
        float xsum = (float)xs[i];
        s0 += dsc[i] * dx * (float)i0 + msc[i] * dx * xsum;
        s1 += dsc[nb + i] * dx * (float)i1 + msc[nb + i] * dx * xsum;
        s2 += dsc[2 * nb + i] * dx * (float)i2 + msc[2 * nb + i] * dx * xsum;
        s3 += dsc[3 * nb + i] * dx * (float)i3 + msc[3 * nb + i] * dx * xsum;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

// Scratch layout inside a thread's deq_buf region (4 * max_input floats):
//   [0, n)              int8 weights of the 4 rows (4 * n bytes)
//   [n, n + 4 * nb)     per-block scales of the 4 rows
//   [n + 4 * nb, ...)   per-block mins of the 4 rows (min formats)
// which ends below n + n / 4 floats, and the per-token block sums of the
// activations, shared by all threads, live in the upper half of thread 0's
// region (at most PREFILL_BATCH_SIZE * nb <= n ints), so nothing overlaps.

// Block-32 matmul for one Q8_0-quantized activation row, 4 weight rows per pass.
static void HOT_KERNEL matmul_b32_q8_0(float* xout, const QuantizedTensor* qw, const block_q8_0* xq,
                            unpack_b32_func unpack, int has_min) {
    int d = qw->rows;
    int n = qw->cols;
    int nb = n / 32;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    int32_t* xs = (int32_t*)(deq_buf + deq_buf_stride / 2);
    if (has_min) {
        block_sums_q8_0(xq, xs, nb);
    }

    int ngroups = d / 4;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 4;
        float* region = deq_buf + omp_get_thread_num() * deq_buf_stride;
        int8_t* w8 = (int8_t*)region;
        float* dsc = region + n;
        float* msc = dsc + 4 * nb;
        for (int r = 0; r < 4; r++) {
            unpack(data + (size_t)(i + r) * row_size, w8 + r * n, dsc + r * nb, msc + r * nb, nb);
        }
        if (has_min) {
            dot4_b32_q8_0_min(w8, n, dsc, msc, xq, xs, nb, xout + i);
        } else {
            dot4_b32_q8_0(w8, n, dsc, xq, nb, xout + i);
        }
    }

    cached_q8_func q8_func = qw->q8_func;
    for (int r = ngroups * 4; r < d; r++) {
        xout[r] = q8_func(xq, data + (size_t)r * row_size, n);
    }
}

// Batched block-32 matmul: every 4-row group is unpacked once and multiplied
// with all the quantized activation rows of the batch.
static void HOT_KERNEL matmul_b32_q8_0_batch(float* xout, const QuantizedTensor* qw, int batch_size, int out_stride,
                                  const block_q8_0* q8_bufs, int q8_stride,
                                  unpack_b32_func unpack, int has_min) {
    int d = qw->rows;
    int n = qw->cols;
    int nb = n / 32;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    int32_t* xs = (int32_t*)(deq_buf + deq_buf_stride / 2);
    if (has_min) {
        for (int b = 0; b < batch_size; b++) {
            block_sums_q8_0(q8_bufs + b * q8_stride, xs + b * nb, nb);
        }
    }

    int ngroups = d / 4;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 4;
        float* region = deq_buf + omp_get_thread_num() * deq_buf_stride;
        int8_t* w8 = (int8_t*)region;
        float* dsc = region + n;
        float* msc = dsc + 4 * nb;
        for (int r = 0; r < 4; r++) {
            unpack(data + (size_t)(i + r) * row_size, w8 + r * n, dsc + r * nb, msc + r * nb, nb);
        }
        if (has_min) {
            for (int b = 0; b < batch_size; b++) {
                dot4_b32_q8_0_min(w8, n, dsc, msc, q8_bufs + b * q8_stride, xs + b * nb, nb,
                                  xout + b * out_stride + i);
            }
        } else {
            for (int b = 0; b < batch_size; b++) {
                dot4_b32_q8_0(w8, n, dsc, q8_bufs + b * q8_stride, nb, xout + b * out_stride + i);
            }
        }
    }

    cached_q8_func q8_func = qw->q8_func;
    for (int r = ngroups * 4; r < d; r++) {
        const void* row = data + (size_t)r * row_size;
        for (int b = 0; b < batch_size; b++) {
            xout[b * out_stride + r] = q8_func(q8_bufs + b * q8_stride, row, n);
        }
    }
}

// ---------------------------------------------------------------------------
// Interleaved-row matmul kernels (every format with a row dequantizer or a
// float conversion)
//
// The weight rows are turned into floats four at a time, interleaved by row
// (dst[4 * j + r] = row r, column j), so the running sums of four rows sit in
// one vector register and advance together, one column per step. Every sum is
// the sequential one, in column order, of the kernels this replaces:
//  - Q8_0 and the K-quants ("fused"): sum += w * x as a single expression, the
//    multiply-add of the dequantize-then-dot kernels below;
//  - F16, BF16 and F32 ("split"): the product is rounded first and then added,
//    which is what the per-row dot products (vec_dot_f16 and friends) compile
//    to when the row length is a multiple of 4; tensors with any other row
//    length keep using them.
// Rows left over after the groups go through the previous kernels.

// AArch64 has the half -> single conversion as an instruction, four values at
// a time once the loop is vectorized. It gives the same floats as fp16_table
// for every input except that a signaling NaN comes out quiet.
#if defined(__aarch64__) && defined(__GNUC__)
typedef __fp16 fp16_elem;
#define FP16_ELEM_TO_FP32(v) ((float)(v))
#else
typedef uint16_t fp16_elem;
#define FP16_ELEM_TO_FP32(v) fp16_to_fp32(v)
#endif

static void HOT_KERNEL rows4_f16(const void* src, size_t row_size, float* restrict dst, int k) {
    const fp16_elem* restrict r0 = (const fp16_elem*)src;
    const fp16_elem* restrict r1 = (const fp16_elem*)((const char*)src + row_size);
    const fp16_elem* restrict r2 = (const fp16_elem*)((const char*)src + 2 * row_size);
    const fp16_elem* restrict r3 = (const fp16_elem*)((const char*)src + 3 * row_size);
    for (int j = 0; j < k; j++) {
        dst[4 * j] = FP16_ELEM_TO_FP32(r0[j]);
        dst[4 * j + 1] = FP16_ELEM_TO_FP32(r1[j]);
        dst[4 * j + 2] = FP16_ELEM_TO_FP32(r2[j]);
        dst[4 * j + 3] = FP16_ELEM_TO_FP32(r3[j]);
    }
}

static void HOT_KERNEL rows4_bf16(const void* src, size_t row_size, float* restrict dst, int k) {
    const uint16_t* restrict r0 = (const uint16_t*)src;
    const uint16_t* restrict r1 = (const uint16_t*)((const char*)src + row_size);
    const uint16_t* restrict r2 = (const uint16_t*)((const char*)src + 2 * row_size);
    const uint16_t* restrict r3 = (const uint16_t*)((const char*)src + 3 * row_size);
    for (int j = 0; j < k; j++) {
        dst[4 * j] = bf16_to_fp32(r0[j]);
        dst[4 * j + 1] = bf16_to_fp32(r1[j]);
        dst[4 * j + 2] = bf16_to_fp32(r2[j]);
        dst[4 * j + 3] = bf16_to_fp32(r3[j]);
    }
}

static void HOT_KERNEL rows4_f32(const void* src, size_t row_size, float* restrict dst, int k) {
    const float* restrict r0 = (const float*)src;
    const float* restrict r1 = (const float*)((const char*)src + row_size);
    const float* restrict r2 = (const float*)((const char*)src + 2 * row_size);
    const float* restrict r3 = (const float*)((const char*)src + 3 * row_size);
    for (int j = 0; j < k; j++) {
        dst[4 * j] = r0[j];
        dst[4 * j + 1] = r1[j];
        dst[4 * j + 2] = r2[j];
        dst[4 * j + 3] = r3[j];
    }
}

// 4 rows of Q8_0 blocks (k a multiple of 32) -> interleaved floats, the same
// (float)q * d per element as dequantize_row_q8_0, without the per-row float
// pass of rows4_convert
static void HOT_KERNEL rows4_q8_0(const void* src, size_t row_size, float* restrict dst, int k) {
    const block_q8_0* restrict b0 = (const block_q8_0*)src;
    const block_q8_0* restrict b1 = (const block_q8_0*)((const char*)src + row_size);
    const block_q8_0* restrict b2 = (const block_q8_0*)((const char*)src + 2 * row_size);
    const block_q8_0* restrict b3 = (const block_q8_0*)((const char*)src + 3 * row_size);
    int nb = k / QK8_0;
    for (int i = 0; i < nb; i++) {
        const float d0 = fp16_to_fp32(b0[i].d);
        const float d1 = fp16_to_fp32(b1[i].d);
        const float d2 = fp16_to_fp32(b2[i].d);
        const float d3 = fp16_to_fp32(b3[i].d);
        const int8_t* restrict q0 = b0[i].qs;
        const int8_t* restrict q1 = b1[i].qs;
        const int8_t* restrict q2 = b2[i].qs;
        const int8_t* restrict q3 = b3[i].qs;
        float* restrict out = dst + i * (4 * QK8_0);
        for (int j = 0; j < QK8_0; j++) {
            out[4 * j]     = q0[j] * d0;
            out[4 * j + 1] = q1[j] * d1;
            out[4 * j + 2] = q2[j] * d2;
            out[4 * j + 3] = q3[j] * d3;
        }
    }
}

// 4 rows of a Q2_K / Q4_K block -> interleaved floats: the per-element
// expressions of the row dequantizers above, one row per lane of 4, written
// straight into the interleaved layout (no per-row float pass). Each inner loop
// stores one group of 4 streams, which the compiler turns into interleaved
// vector stores. (Q3_K, Q5_K and Q6_K read two sources per weight and spill
// registers in this form, so they keep the row dequantizers.)
#define ROWS4_K_HEAD(BLOCK) \
    const BLOCK* b[4]; \
    for (int r = 0; r < 4; r++) b[r] = (const BLOCK*)((const char*)src + r * row_size); \
    int nb = k / QK_K;

static void HOT_KERNEL rows4_q4_K(const void* src, size_t row_size, float* restrict dst, int k) {
    ROWS4_K_HEAD(block_q4_K)
    for (int i = 0; i < nb; i++) {
        float d[4], dmin[4];
        const uint8_t* q[4];
        for (int r = 0; r < 4; r++) {
            d[r] = fp16_to_fp32(b[r][i].d);
            dmin[r] = fp16_to_fp32(b[r][i].dmin);
            q[r] = b[r][i].qs;
        }
        float* restrict out = dst + i * (4 * QK_K);
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            float d1[4], m1[4], d2[4], m2[4];
            for (int r = 0; r < 4; r++) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, b[r][i].scales, &sc, &m);
                d1[r] = d[r] * sc;
                m1[r] = dmin[r] * m;
                get_scale_min_k4(is + 1, b[r][i].scales, &sc, &m);
                d2[r] = d[r] * sc;
                m2[r] = dmin[r] * m;
            }
            const uint8_t* restrict q0 = q[0];
            const uint8_t* restrict q1 = q[1];
            const uint8_t* restrict q2 = q[2];
            const uint8_t* restrict q3 = q[3];
            float* restrict lo = out;
            float* restrict hi = out + 4 * 32;
            for (int l = 0; l < 32; ++l) {
                lo[4 * l]     = d1[0] * (q0[l] & 0xF) - m1[0];
                lo[4 * l + 1] = d1[1] * (q1[l] & 0xF) - m1[1];
                lo[4 * l + 2] = d1[2] * (q2[l] & 0xF) - m1[2];
                lo[4 * l + 3] = d1[3] * (q3[l] & 0xF) - m1[3];
            }
            for (int l = 0; l < 32; ++l) {
                hi[4 * l]     = d2[0] * (q0[l] >> 4) - m2[0];
                hi[4 * l + 1] = d2[1] * (q1[l] >> 4) - m2[1];
                hi[4 * l + 2] = d2[2] * (q2[l] >> 4) - m2[2];
                hi[4 * l + 3] = d2[3] * (q3[l] >> 4) - m2[3];
            }
            out += 4 * 64;
            for (int r = 0; r < 4; r++) q[r] += 32;
            is += 2;
        }
    }
}

// 32 Q2_K values of 4 rows at one 2-bit position (see dequantize_q2_K_32)
static inline void rows4_q2_K_32(float* restrict out, const uint8_t* const* q, int shift,
                                 const float* dl1, const float* ml1, const float* dl2, const float* ml2) {
    const uint8_t* restrict q0 = q[0];
    const uint8_t* restrict q1 = q[1];
    const uint8_t* restrict q2 = q[2];
    const uint8_t* restrict q3 = q[3];
    float* restrict hi = out + 4 * 16;
    for (int l = 0; l < 16; ++l) {
        out[4 * l]     = dl1[0] * ((q0[l] >> shift) & 3) - ml1[0];
        out[4 * l + 1] = dl1[1] * ((q1[l] >> shift) & 3) - ml1[1];
        out[4 * l + 2] = dl1[2] * ((q2[l] >> shift) & 3) - ml1[2];
        out[4 * l + 3] = dl1[3] * ((q3[l] >> shift) & 3) - ml1[3];
    }
    for (int l = 0; l < 16; ++l) {
        hi[4 * l]     = dl2[0] * ((q0[l + 16] >> shift) & 3) - ml2[0];
        hi[4 * l + 1] = dl2[1] * ((q1[l + 16] >> shift) & 3) - ml2[1];
        hi[4 * l + 2] = dl2[2] * ((q2[l + 16] >> shift) & 3) - ml2[2];
        hi[4 * l + 3] = dl2[3] * ((q3[l + 16] >> shift) & 3) - ml2[3];
    }
}

static void HOT_KERNEL rows4_q2_K(const void* src, size_t row_size, float* restrict dst, int k) {
    ROWS4_K_HEAD(block_q2_K)
    for (int i = 0; i < nb; i++) {
        float d[4], min[4];
        const uint8_t* q[4];
        const uint8_t* scales[4];
        for (int r = 0; r < 4; r++) {
            d[r] = fp16_to_fp32(b[r][i].d);
            min[r] = fp16_to_fp32(b[r][i].dmin);
            q[r] = b[r][i].qs;
            scales[r] = b[r][i].scales;
        }
        float* restrict out = dst + i * (4 * QK_K);
        for (int n = 0; n < QK_K; n += 128) {
            float dl[8][4], ml[8][4];
            for (int r = 0; r < 4; r++) {
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = scales[r][j];
                    dl[j][r] = d[r] * (sc & 0xF);
                    ml[j][r] = min[r] * (sc >> 4);
                }
            }
            rows4_q2_K_32(out, q, 0, dl[0], ml[0], dl[1], ml[1]);
            rows4_q2_K_32(out + 4 * 32, q, 2, dl[2], ml[2], dl[3], ml[3]);
            rows4_q2_K_32(out + 4 * 64, q, 4, dl[4], ml[4], dl[5], ml[5]);
            rows4_q2_K_32(out + 4 * 96, q, 6, dl[6], ml[6], dl[7], ml[7]);
            out += 4 * 128;
            for (int r = 0; r < 4; r++) {
                q[r] += 32;
                scales[r] += 8;
            }
        }
    }
}

// 4 rows of Q6_K blocks -> interleaved floats (per-element expressions of
// dequantize_row_q6_K). Only the whole-row kernel of the output projection uses
// it: in the chunked kernel it loses to the row dequantizer (two sources per
// weight spill registers)
static void rows4_q6_K(const void* src, size_t row_size, float* restrict dst, int k) {
    ROWS4_K_HEAD(block_q6_K)
    for (int i = 0; i < nb; i++) {
        float d[4];
        const uint8_t* ql[4];
        const uint8_t* qh[4];
        const int8_t* sc[4];
        for (int r = 0; r < 4; r++) {
            d[r] = fp16_to_fp32(b[r][i].d);
            ql[r] = b[r][i].ql;
            qh[r] = b[r][i].qh;
            sc[r] = b[r][i].scales;
        }
        float* restrict out = dst + i * (4 * QK_K);
        for (int n = 0; n < QK_K; n += 128) {
            for (int h = 0; h < 2; h++) {
                float d0[4], d2[4], d4[4], d6[4];
                for (int r = 0; r < 4; r++) {
                    d0[r] = d[r] * sc[r][h + 0];
                    d2[r] = d[r] * sc[r][h + 2];
                    d4[r] = d[r] * sc[r][h + 4];
                    d6[r] = d[r] * sc[r][h + 6];
                }
                const uint8_t* restrict l0 = ql[0] + 16 * h;
                const uint8_t* restrict l1 = ql[1] + 16 * h;
                const uint8_t* restrict l2 = ql[2] + 16 * h;
                const uint8_t* restrict l3 = ql[3] + 16 * h;
                const uint8_t* restrict h0 = qh[0] + 16 * h;
                const uint8_t* restrict h1 = qh[1] + 16 * h;
                const uint8_t* restrict h2 = qh[2] + 16 * h;
                const uint8_t* restrict h3 = qh[3] + 16 * h;
                float* restrict y0 = out + 4 * (16 * h);
                float* restrict y1 = y0 + 4 * 32;
                float* restrict y2 = y0 + 4 * 64;
                float* restrict y3 = y0 + 4 * 96;
                for (int l = 0; l < 16; ++l) {
                    y0[4 * l]     = d0[0] * ((int8_t)((l0[l] & 0xF) | (((h0[l] >> 0) & 3) << 4)) - 32);
                    y0[4 * l + 1] = d0[1] * ((int8_t)((l1[l] & 0xF) | (((h1[l] >> 0) & 3) << 4)) - 32);
                    y0[4 * l + 2] = d0[2] * ((int8_t)((l2[l] & 0xF) | (((h2[l] >> 0) & 3) << 4)) - 32);
                    y0[4 * l + 3] = d0[3] * ((int8_t)((l3[l] & 0xF) | (((h3[l] >> 0) & 3) << 4)) - 32);
                }
                for (int l = 0; l < 16; ++l) {
                    y1[4 * l]     = d2[0] * ((int8_t)((l0[l + 32] & 0xF) | (((h0[l] >> 2) & 3) << 4)) - 32);
                    y1[4 * l + 1] = d2[1] * ((int8_t)((l1[l + 32] & 0xF) | (((h1[l] >> 2) & 3) << 4)) - 32);
                    y1[4 * l + 2] = d2[2] * ((int8_t)((l2[l + 32] & 0xF) | (((h2[l] >> 2) & 3) << 4)) - 32);
                    y1[4 * l + 3] = d2[3] * ((int8_t)((l3[l + 32] & 0xF) | (((h3[l] >> 2) & 3) << 4)) - 32);
                }
                for (int l = 0; l < 16; ++l) {
                    y2[4 * l]     = d4[0] * ((int8_t)((l0[l] >> 4) | (((h0[l] >> 4) & 3) << 4)) - 32);
                    y2[4 * l + 1] = d4[1] * ((int8_t)((l1[l] >> 4) | (((h1[l] >> 4) & 3) << 4)) - 32);
                    y2[4 * l + 2] = d4[2] * ((int8_t)((l2[l] >> 4) | (((h2[l] >> 4) & 3) << 4)) - 32);
                    y2[4 * l + 3] = d4[3] * ((int8_t)((l3[l] >> 4) | (((h3[l] >> 4) & 3) << 4)) - 32);
                }
                for (int l = 0; l < 16; ++l) {
                    y3[4 * l]     = d6[0] * ((int8_t)((l0[l + 32] >> 4) | (((h0[l] >> 6) & 3) << 4)) - 32);
                    y3[4 * l + 1] = d6[1] * ((int8_t)((l1[l + 32] >> 4) | (((h1[l] >> 6) & 3) << 4)) - 32);
                    y3[4 * l + 2] = d6[2] * ((int8_t)((l2[l + 32] >> 4) | (((h2[l] >> 6) & 3) << 4)) - 32);
                    y3[4 * l + 3] = d6[3] * ((int8_t)((l3[l + 32] >> 4) | (((h3[l] >> 6) & 3) << 4)) - 32);
                }
            }
            out += 4 * 128;
            for (int r = 0; r < 4; r++) {
                ql[r] += 64;
                qh[r] += 32;
                sc[r] += 8;
            }
        }
    }
}

// Get the 4-row conversion for a tensor (NULL: a format without one, or rows
// whose length is not a multiple of 4)
static inline rows4_func get_rows4_func(enum ggml_type type, int n_cols) {
    if (n_cols & 3) return NULL;
    switch (type) {
        case GGML_TYPE_Q8_0:  return (n_cols % QK8_0) ? NULL : rows4_q8_0;
        case GGML_TYPE_Q2_K:  return (n_cols % QK_K) ? NULL : rows4_q2_K;
        case GGML_TYPE_Q4_K:  return (n_cols % QK_K) ? NULL : rows4_q4_K;
        case GGML_TYPE_F16:   return rows4_f16;
        case GGML_TYPE_BF16:
        case GGML_TYPE_BF16_ALT: return rows4_bf16;
        case GGML_TYPE_F32:   return rows4_f32;
        default:              return NULL;
    }
}

// Columns converted per step by the 32-column and float formats (the K-quants
// take one 256-column block, whose converted rows stay in the L1 cache): each
// weight row is read in fewer pieces, which the big matrices pay for
#define ROWS4_CHUNK 384

// cn columns of 4 consecutive weight rows -> interleaved floats. `rows` points
// at the first of those columns in the first row; dequantized formats go
// through a small stack buffer.
static inline void rows4_convert(const QuantizedTensor* qw, const char* rows, int cn, float* restrict dst) {
    if (qw->rows4_func) {
        qw->rows4_func(rows, qw->row_size, dst, cn);
    } else {
        float rowbuf[4 * 256];
        deq_row_func dfunc = qw->deq_func;
        size_t row_size = qw->row_size;
        dfunc(rows, rowbuf, cn);
        dfunc(rows + row_size, rowbuf + cn, cn);
        dfunc(rows + 2 * row_size, rowbuf + 2 * cn, cn);
        dfunc(rows + 3 * row_size, rowbuf + 3 * cn, cn);
        rows4_f32(rowbuf, (size_t)cn * sizeof(float), dst, cn);
    }
}

// Four floats handled as one value: a vector type where the compiler has them
// (GCC, clang: one register, one instruction per step), a plain struct otherwise.
// A step of four running sums is s += w * xv with xv the same for the four:
//  - FUSED4_STEP: a single expression (the compiler may contract it into a
//    multiply-add, exactly as it does for the scalar sum += w * x);
//  - SPLIT4_STEP: the product is rounded before the add (two statements, so
//    it is never contracted).
#if defined(__GNUC__)
typedef float float4 __attribute__((vector_size(16)));
#define FUSED4_STEP(s, w, xv) ((s) += (w) * (xv))
#define SPLIT4_STEP(s, w, xv) do { float4 p_ = (w) * (xv); (s) += p_; } while (0)
#else
typedef struct { float v[4]; } float4;
#define FUSED4_STEP(s, w, xv) do { \
    (s).v[0] += (w).v[0] * (xv); (s).v[1] += (w).v[1] * (xv); \
    (s).v[2] += (w).v[2] * (xv); (s).v[3] += (w).v[3] * (xv); \
} while (0)
#define SPLIT4_STEP(s, w, xv) do { \
    float p0_ = (w).v[0] * (xv), p1_ = (w).v[1] * (xv), p2_ = (w).v[2] * (xv), p3_ = (w).v[3] * (xv); \
    (s).v[0] += p0_; (s).v[1] += p1_; (s).v[2] += p2_; (s).v[3] += p3_; \
} while (0)
#endif

static inline float4 load4(const float* p) {
    float4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store4(float* p, float4 v) {
    memcpy(p, &v, sizeof(v));
}

// 32 running sums (8 groups of 4 rows, buf + gs * group) over cn columns of one token
#define DOT32_BODY(STEP) \
    const float* b1 = buf + gs; \
    const float* b2 = buf + 2 * gs; \
    const float* b3 = buf + 3 * gs; \
    const float* b4 = buf + 4 * gs; \
    const float* b5 = buf + 5 * gs; \
    const float* b6 = buf + 6 * gs; \
    const float* b7 = buf + 7 * gs; \
    float4 a0 = load4(sums), a1 = load4(sums + 4), a2 = load4(sums + 8), a3 = load4(sums + 12); \
    float4 a4 = load4(sums + 16), a5 = load4(sums + 20), a6 = load4(sums + 24), a7 = load4(sums + 28); \
    for (int j = 0; j < cn; j++) { \
        float xj = x[j]; \
        STEP(a0, load4(buf + 4 * j), xj); \
        STEP(a1, load4(b1 + 4 * j), xj); \
        STEP(a2, load4(b2 + 4 * j), xj); \
        STEP(a3, load4(b3 + 4 * j), xj); \
        STEP(a4, load4(b4 + 4 * j), xj); \
        STEP(a5, load4(b5 + 4 * j), xj); \
        STEP(a6, load4(b6 + 4 * j), xj); \
        STEP(a7, load4(b7 + 4 * j), xj); \
    } \
    store4(sums, a0); store4(sums + 4, a1); store4(sums + 8, a2); store4(sums + 12, a3); \
    store4(sums + 16, a4); store4(sums + 20, a5); store4(sums + 24, a6); store4(sums + 28, a7);

static void dot32_fused(float* sums, const float* buf, int gs, int cn, const float* x) {
    DOT32_BODY(FUSED4_STEP)
}

static void dot32_split(float* sums, const float* buf, int gs, int cn, const float* x) {
    DOT32_BODY(SPLIT4_STEP)
}

// 64 running sums (8 tokens x 8 rows: sums[8 * token + row], the rows as two
// interleaved groups wa and wb) over cn columns
#define DOT8X8_BODY(STEP) \
    const float* x0 = xt[0]; \
    const float* x1 = xt[1]; \
    const float* x2 = xt[2]; \
    const float* x3 = xt[3]; \
    const float* x4 = xt[4]; \
    const float* x5 = xt[5]; \
    const float* x6 = xt[6]; \
    const float* x7 = xt[7]; \
    float4 a0 = load4(sums), a1 = load4(sums + 4), a2 = load4(sums + 8), a3 = load4(sums + 12); \
    float4 a4 = load4(sums + 16), a5 = load4(sums + 20), a6 = load4(sums + 24), a7 = load4(sums + 28); \
    float4 a8 = load4(sums + 32), a9 = load4(sums + 36), a10 = load4(sums + 40), a11 = load4(sums + 44); \
    float4 a12 = load4(sums + 48), a13 = load4(sums + 52), a14 = load4(sums + 56), a15 = load4(sums + 60); \
    for (int j = 0; j < cn; j++) { \
        float4 w0 = load4(wa + 4 * j); \
        float4 w1 = load4(wb + 4 * j); \
        float xv; \
        xv = x0[j]; STEP(a0, w0, xv); STEP(a1, w1, xv); \
        xv = x1[j]; STEP(a2, w0, xv); STEP(a3, w1, xv); \
        xv = x2[j]; STEP(a4, w0, xv); STEP(a5, w1, xv); \
        xv = x3[j]; STEP(a6, w0, xv); STEP(a7, w1, xv); \
        xv = x4[j]; STEP(a8, w0, xv); STEP(a9, w1, xv); \
        xv = x5[j]; STEP(a10, w0, xv); STEP(a11, w1, xv); \
        xv = x6[j]; STEP(a12, w0, xv); STEP(a13, w1, xv); \
        xv = x7[j]; STEP(a14, w0, xv); STEP(a15, w1, xv); \
    } \
    store4(sums, a0); store4(sums + 4, a1); store4(sums + 8, a2); store4(sums + 12, a3); \
    store4(sums + 16, a4); store4(sums + 20, a5); store4(sums + 24, a6); store4(sums + 28, a7); \
    store4(sums + 32, a8); store4(sums + 36, a9); store4(sums + 40, a10); store4(sums + 44, a11); \
    store4(sums + 48, a12); store4(sums + 52, a13); store4(sums + 56, a14); store4(sums + 60, a15);

static void dot8x8_fused(float* sums, const float* wa, const float* wb, int cn, const float* const* xt) {
    DOT8X8_BODY(FUSED4_STEP)
}

static void dot8x8_split(float* sums, const float* wa, const float* wb, int cn, const float* const* xt) {
    DOT8X8_BODY(SPLIT4_STEP)
}

// 24 and 16 running sums (6 and 4 groups of 4 rows, buf + gs * group) over cn
// columns of one token, like DOT32_BODY
#define DOT24_BODY(STEP) \
    const float* b1 = buf + gs; \
    const float* b2 = buf + 2 * gs; \
    const float* b3 = buf + 3 * gs; \
    const float* b4 = buf + 4 * gs; \
    const float* b5 = buf + 5 * gs; \
    float4 a0 = load4(sums), a1 = load4(sums + 4), a2 = load4(sums + 8); \
    float4 a3 = load4(sums + 12), a4 = load4(sums + 16), a5 = load4(sums + 20); \
    for (int j = 0; j < cn; j++) { \
        float xj = x[j]; \
        STEP(a0, load4(buf + 4 * j), xj); \
        STEP(a1, load4(b1 + 4 * j), xj); \
        STEP(a2, load4(b2 + 4 * j), xj); \
        STEP(a3, load4(b3 + 4 * j), xj); \
        STEP(a4, load4(b4 + 4 * j), xj); \
        STEP(a5, load4(b5 + 4 * j), xj); \
    } \
    store4(sums, a0); store4(sums + 4, a1); store4(sums + 8, a2); \
    store4(sums + 12, a3); store4(sums + 16, a4); store4(sums + 20, a5);

#define DOT16_BODY(STEP) \
    const float* b1 = buf + gs; \
    const float* b2 = buf + 2 * gs; \
    const float* b3 = buf + 3 * gs; \
    float4 a0 = load4(sums), a1 = load4(sums + 4), a2 = load4(sums + 8), a3 = load4(sums + 12); \
    for (int j = 0; j < cn; j++) { \
        float xj = x[j]; \
        STEP(a0, load4(buf + 4 * j), xj); \
        STEP(a1, load4(b1 + 4 * j), xj); \
        STEP(a2, load4(b2 + 4 * j), xj); \
        STEP(a3, load4(b3 + 4 * j), xj); \
    } \
    store4(sums, a0); store4(sums + 4, a1); store4(sums + 8, a2); store4(sums + 12, a3);

static void dot24_fused(float* sums, const float* buf, int gs, int cn, const float* x) {
    DOT24_BODY(FUSED4_STEP)
}

static void dot24_split(float* sums, const float* buf, int gs, int cn, const float* x) {
    DOT24_BODY(SPLIT4_STEP)
}

static void dot16_fused(float* sums, const float* buf, int gs, int cn, const float* x) {
    DOT16_BODY(FUSED4_STEP)
}

static void dot16_split(float* sums, const float* buf, int gs, int cn, const float* x) {
    DOT16_BODY(SPLIT4_STEP)
}

// Single-token matmul of the output projection (65536 rows or more) for the
// formats with a 4-row converter: whole rows, G groups of 4 rows per pass (8
// or 6, as many as the thread's region holds), so every weight row is read
// once and sequentially instead of in column chunks, which is what a matrix
// of that many rows is bound by (the layer matrices lose with it: their
// converted rows no longer fit the L1 cache). The groups sit gs floats apart.
// Same conversion and the same per-row left-to-right sums as the chunked
// kernel, so the results are identical.
static void HOT_KERNEL matmul_rows_full(float* xout, const float* x, const QuantizedTensor* qw, rows4_func conv, int G, int gs) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    int fused = (qw->deq_func != NULL);
    int R = 4 * G;
    int ngroups = d / R;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * R;
        float* buf = deq_buf + omp_get_thread_num() * deq_buf_stride;
        float sums[32] = {0};
        for (int q = 0; q < G; q++) {
            conv(data + (size_t)(i + 4 * q) * row_size, row_size, buf + q * gs, n);
        }
        if (G == 8) {
            if (fused) dot32_fused(sums, buf, gs, n, x); else dot32_split(sums, buf, gs, n, x);
        } else if (G == 6) {
            if (fused) dot24_fused(sums, buf, gs, n, x); else dot24_split(sums, buf, gs, n, x);
        } else {
            if (fused) dot16_fused(sums, buf, gs, n, x); else dot16_split(sums, buf, gs, n, x);
        }
        memcpy(xout + i, sums, R * sizeof(float));
    }

    int done = ngroups * R;
    if (done < d) {
        if (fused) {
            QuantizedTensor tail = *qw;
            tail.data = (void*)(data + (size_t)done * row_size);
            tail.rows = d - done;
            matmul_deq_16row(xout + done, x, &tail);
        } else {
            cached_dot_func dot_func = qw->dot_func;
            for (int r = done; r < d; r++) {
                xout[r] = dot_func(x, data + (size_t)r * row_size, n);
            }
        }
    }
}

// Groups of 4 whole rows the thread's region holds for n columns (8, 6, 4 or
// 0) and their stride: 16 floats of padding between groups when it fits
static inline int rows_full_groups(int n, int* gs_out) {
    int gs = 4 * n + 16;
    int G = (int)(deq_buf_stride / gs);
    int gs0 = 4 * n;
    int G0 = (int)(deq_buf_stride / gs0);
    int c = G >= 8 ? 8 : G >= 6 ? 6 : G >= 4 ? 4 : 0;
    int c0 = G0 >= 8 ? 8 : G0 >= 6 ? 6 : G0 >= 4 ? 4 : 0;
    if (c0 > c) {
        gs = gs0;
        c = c0;
    }
    *gs_out = gs;
    return c;
}

// Single-token matmul: 32 rows per pass, converted in column chunks into the
// per-thread deq_buf (8 interleaved groups of 4 rows); whole rows instead when
// the format has a 4-row converter and at least 16 rows fit the region
static void HOT_KERNEL matmul_rows32(float* xout, const float* x, const QuantizedTensor* qw) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    int block_size = get_block_size(qw->type);
    size_t type_size = get_type_size(qw->type);
    int fused = (qw->deq_func != NULL);

    if (d >= 65536) {
        rows4_func conv = qw->rows4_func;
        if (!conv && qw->type == GGML_TYPE_Q6_K && (n % QK_K) == 0) conv = rows4_q6_K;
        if (conv) {
            int gs;
            int G = rows_full_groups(n, &gs);
            // 16 rows only pay for the dequantized formats (their conversion
            // dominates); the float formats need 24 or more
            if (G >= 6 || (G >= 4 && fused)) {
                matmul_rows_full(xout, x, qw, conv, G, gs);
                return;
            }
        }
    }

    // Column chunks are whole blocks; the 32 converted rows of a chunk fit the
    // thread's region. For the 32-column and float formats the 8 groups of 4
    // rows sit 16 floats (64 bytes) further apart than their size when there is
    // room, so the 8 streams dot32 reads do not fall on the same cache sets when
    // 16 * cn bytes is a power of two (the K-quants keep their 256-column
    // layout: their conversion dominates and showed no gain).
    int max_chunk = block_size >= 256 ? 256 : ROWS4_CHUNK;
    int pad = block_size >= 256 ? 0 : 16;
    int chunk = (deq_buf_stride - 7 * pad) / 32;
    if (chunk > max_chunk) chunk = max_chunk;
    chunk -= chunk % block_size;
    if (chunk <= 0) {
        pad = 0;
        chunk = deq_buf_stride / 32;
        if (chunk > max_chunk) chunk = max_chunk;
        chunk -= chunk % block_size;
    }

    int ngroups = chunk > 0 ? d / 32 : 0;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 32;
        float* buf = deq_buf + omp_get_thread_num() * deq_buf_stride;
        float sums[32] = {0};
        for (int c0 = 0; c0 < n; c0 += chunk) {
            int cn = n - c0;
            if (cn > chunk) cn = chunk;
            size_t boff = (size_t)(c0 / block_size) * type_size;
            int gs = 4 * cn + pad;
            for (int q = 0; q < 8; q++) {
                rows4_convert(qw, data + (size_t)(i + 4 * q) * row_size + boff, cn, buf + q * gs);
            }
            if (fused) {
                dot32_fused(sums, buf, gs, cn, x + c0);
            } else {
                dot32_split(sums, buf, gs, cn, x + c0);
            }
        }
        memcpy(xout + i, sums, sizeof(sums));
    }

    int done = ngroups * 32;
    if (done < d) {
        if (fused) {
            QuantizedTensor tail = *qw;
            tail.data = (void*)(data + (size_t)done * row_size);
            tail.rows = d - done;
            matmul_deq_16row(xout + done, x, &tail);
        } else {
            cached_dot_func dot_func = qw->dot_func;
            for (int r = done; r < d; r++) {
                xout[r] = dot_func(x, data + (size_t)r * row_size, n);
            }
        }
    }
}

// Prefill matmul: 8 rows per pass, converted in column chunks and multiplied
// with the tokens of the batch 8 at a time (a last group with fewer tokens
// repeats its first one and drops the extra results)
static void HOT_KERNEL matmul_rows8_batch(float* xout, const float* x, const QuantizedTensor* qw,
                               int batch_size, int in_stride, int out_stride) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    int block_size = get_block_size(qw->type);
    size_t type_size = get_type_size(qw->type);
    int fused = (qw->deq_func != NULL);

    // 256 columns per step; for the 32-column and float formats the second
    // group of 4 rows sits 16 floats past the first when the buffer has room
    // (see matmul_rows32)
    int pad = block_size >= 256 ? 0 : 16;
    int chunk = (deq_buf_stride - pad) / 8;
    if (chunk > 256) chunk = 256;
    chunk -= chunk % block_size;
    if (chunk <= 0) {
        pad = 0;
        chunk = deq_buf_stride / 8;
        if (chunk > 256) chunk = 256;
        chunk -= chunk % block_size;
    }

    int ngroups = (chunk > 0 && batch_size <= PREFILL_BATCH_SIZE) ? d / 8 : 0;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 8;
        float* buf = deq_buf + omp_get_thread_num() * deq_buf_stride;
        float sums[(PREFILL_BATCH_SIZE + 7) / 8][64];
        memset(sums, 0, sizeof(sums));
        for (int c0 = 0; c0 < n; c0 += chunk) {
            int cn = n - c0;
            if (cn > chunk) cn = chunk;
            size_t boff = (size_t)(c0 / block_size) * type_size;
            rows4_convert(qw, data + (size_t)i * row_size + boff, cn, buf);
            rows4_convert(qw, data + (size_t)(i + 4) * row_size + boff, cn, buf + 4 * cn + pad);
            for (int b = 0; b < batch_size; b += 8) {
                const float* xt[8];
                for (int t = 0; t < 8; t++) {
                    xt[t] = x + (size_t)(b + t < batch_size ? b + t : b) * in_stride + c0;
                }
                if (fused) {
                    dot8x8_fused(sums[b / 8], buf, buf + 4 * cn + pad, cn, xt);
                } else {
                    dot8x8_split(sums[b / 8], buf, buf + 4 * cn + pad, cn, xt);
                }
            }
        }
        for (int b = 0; b < batch_size; b++) {
            memcpy(xout + (size_t)b * out_stride + i, sums[b / 8] + 8 * (b % 8), 8 * sizeof(float));
        }
    }

    int done = ngroups * 8;
    if (done < d) {
        if (fused) {
            QuantizedTensor tail = *qw;
            tail.data = (void*)(data + (size_t)done * row_size);
            tail.rows = d - done;
            matmul_deq_batch_4row(xout + done, x, &tail, batch_size, in_stride, out_stride);
        } else {
            cached_dot_func dot_func = qw->dot_func;
            for (int r = done; r < d; r++) {
                const void* row = data + (size_t)r * row_size;
                for (int b = 0; b < batch_size; b++) {
                    xout[b * out_stride + r] = dot_func(x + b * in_stride, row, n);
                }
            }
        }
    }
}

// Fused quantized matrix-vector multiplication
// Computes xout = W @ x where W is quantized (d rows, n cols)
// W is stored row-major: each row has n elements in quantized form
// Uses Q8_0 quantized input path when available for integer dot products
void HOT_KERNEL matmul_quantized(float* xout, const float* x, const QuantizedTensor* qw) {
    // Dequantizable types (Q8_0, K-quants) and float formats (F16, BF16, F32):
    // 32-row convert-then-dot kernel
    if ((qw->deq_func || qw->rows4_func) && deq_buf) {
        matmul_rows32(xout, x, qw);
        return;
    }

    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;  // use cached row_size
    const char* data = (const char*)qw->data;

    // Try Q8_0 quantized input path (integer dot products - faster)
    // Use cached function pointer from tensor (avoids switch dispatch per call)
    cached_q8_func q8_func = qw->q8_func;
    if (q8_func && q8_buf) {
        // Quantize x to Q8_0 once before the parallel loop
        quantize_row_q8_0(x, q8_buf, n);

        // Block-32 formats: 4-row kernel over unpacked int8 weights
        int has_min;
        unpack_b32_func unpack = deq_buf ? get_unpack_b32_func(qw->type, &has_min) : NULL;
        if (unpack) {
            matmul_b32_q8_0(xout, qw, q8_buf, unpack, has_min);
            return;
        }

        int i;
        #pragma omp parallel for private(i)
        for (i = 0; i < d; i++) {
            const void* row = data + i * row_size;
            xout[i] = q8_func(q8_buf, row, n);
        }
        return;
    }

    // Fallback: float dot products (for F16, BF16, F32 weights)
    // Use cached function pointer from tensor
    cached_dot_func dot_func = qw->dot_func;
    if (!dot_func) {
        fprintf(stderr, "Unsupported quantization type in matmul: %d\n", qw->type);
        exit(1);
    }

    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const void* row = data + i * row_size;
        xout[i] = dot_func(x, row, n);
    }
}

// Single-token matmul for the dequantizable types (Q8_0 and the K-quants),
// used by matmul_rows32 for the rows left over after its 32-row groups and
// when the per-thread deq_buf cannot hold one of its chunks:
// 16 rows per pass. Dequantizes the 16 rows into the
// per-thread deq_buf (in column chunks when 16 full rows do not fit) and runs 16
// independent multiply-accumulate chains, so the CPU can overlap four times
// more FMAs than the 4-row kernel. Per row the operations and their order are
// identical to matmul_deq_4row (same dequantized values, same sequential
// sum += w * x), so results match it bit for bit; rows left over after the
// 16-row groups go through matmul_deq_4row itself.
static void HOT_KERNEL matmul_deq_16row(float* xout, const float* x, const QuantizedTensor* qw) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    deq_row_func dfunc = qw->deq_func;
    int block_size = get_block_size(qw->type);
    size_t type_size = get_type_size(qw->type);

    // Column chunks are whole blocks (32 for Q8_0, 256 for the K-quants)
    int chunk = deq_buf_stride / 16;
    chunk -= chunk % block_size;
    if (chunk > n) chunk = n;
    if (chunk < block_size) {
        matmul_deq_4row(xout, x, qw);
        return;
    }

    int ngroups = d / 16;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 16;
        float* buf = deq_buf + omp_get_thread_num() * deq_buf_stride;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        float s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;
        for (int c0 = 0; c0 < n; c0 += chunk) {
            int cn = n - c0;
            if (cn > chunk) cn = chunk;
            size_t boff = (size_t)(c0 / block_size) * type_size;
            for (int r = 0; r < 16; r++) {
                dfunc(data + (size_t)(i + r) * row_size + boff, buf + r * cn, cn);
            }
            const float* xc = x + c0;
            for (int j = 0; j < cn; j++) {
                float xj = xc[j];
                s0 += buf[j] * xj;
                s1 += buf[cn + j] * xj;
                s2 += buf[2 * cn + j] * xj;
                s3 += buf[3 * cn + j] * xj;
                s4 += buf[4 * cn + j] * xj;
                s5 += buf[5 * cn + j] * xj;
                s6 += buf[6 * cn + j] * xj;
                s7 += buf[7 * cn + j] * xj;
                s8 += buf[8 * cn + j] * xj;
                s9 += buf[9 * cn + j] * xj;
                s10 += buf[10 * cn + j] * xj;
                s11 += buf[11 * cn + j] * xj;
                s12 += buf[12 * cn + j] * xj;
                s13 += buf[13 * cn + j] * xj;
                s14 += buf[14 * cn + j] * xj;
                s15 += buf[15 * cn + j] * xj;
            }
        }
        xout[i] = s0;
        xout[i + 1] = s1;
        xout[i + 2] = s2;
        xout[i + 3] = s3;
        xout[i + 4] = s4;
        xout[i + 5] = s5;
        xout[i + 6] = s6;
        xout[i + 7] = s7;
        xout[i + 8] = s8;
        xout[i + 9] = s9;
        xout[i + 10] = s10;
        xout[i + 11] = s11;
        xout[i + 12] = s12;
        xout[i + 13] = s13;
        xout[i + 14] = s14;
        xout[i + 15] = s15;
    }

    int done = ngroups * 16;
    if (done < d) {
        QuantizedTensor tail = *qw;
        tail.data = (void*)(data + (size_t)done * row_size);
        tail.rows = d - done;
        matmul_deq_4row(xout + done, x, &tail);
    }
}

// Optimized single-token matmul: dequantize 4 weight rows, flat dot product sharing x reads
void matmul_deq_4row(float* xout, const float* x, const QuantizedTensor* qw) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    deq_row_func dfunc = qw->deq_func;

    int ngroups = d / 4;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 4;
        float* buf = deq_buf + omp_get_thread_num() * deq_buf_stride;

        dfunc(data + (size_t)i * row_size, buf, n);
        dfunc(data + (size_t)(i + 1) * row_size, buf + n, n);
        dfunc(data + (size_t)(i + 2) * row_size, buf + 2 * n, n);
        dfunc(data + (size_t)(i + 3) * row_size, buf + 3 * n, n);

        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int j = 0; j < n; j++) {
            float xj = x[j];
            s0 += buf[j] * xj;
            s1 += buf[n + j] * xj;
            s2 += buf[2 * n + j] * xj;
            s3 += buf[3 * n + j] * xj;
        }
        xout[i] = s0;
        xout[i + 1] = s1;
        xout[i + 2] = s2;
        xout[i + 3] = s3;
    }

    for (int r = ngroups * 4; r < d; r++) {
        float* buf = deq_buf;
        dfunc(data + (size_t)r * row_size, buf, n);
        float s = 0;
        for (int j = 0; j < n; j++) s += buf[j] * x[j];
        xout[r] = s;
    }
}

// Batch matmul used by matmul_rows8_batch for the rows left over after its
// 8-row groups and when the per-thread deq_buf cannot hold one of its chunks:
// dequantize 4 rows once, 4-token sharing dot product
// (16 independent multiply-accumulate chains, one per row and token; each chain
// is the same sequential sum += w * x as the single-token kernels)
void matmul_deq_batch_4row(float* xout, const float* x, const QuantizedTensor* qw,
                           int batch_size, int in_stride, int out_stride) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    deq_row_func dfunc = qw->deq_func;

    int ngroups = d / 4;
    int g;
    #pragma omp parallel for private(g)
    for (g = 0; g < ngroups; g++) {
        int i = g * 4;
        float* buf = deq_buf + omp_get_thread_num() * deq_buf_stride;

        dfunc(data + (size_t)i * row_size, buf, n);
        dfunc(data + (size_t)(i + 1) * row_size, buf + n, n);
        dfunc(data + (size_t)(i + 2) * row_size, buf + 2 * n, n);
        dfunc(data + (size_t)(i + 3) * row_size, buf + 3 * n, n);

        int b = 0;
        for (; b + 3 < batch_size; b += 4) {
            const float* x0 = x + b * in_stride;
            const float* x1 = x + (b + 1) * in_stride;
            const float* x2 = x + (b + 2) * in_stride;
            const float* x3 = x + (b + 3) * in_stride;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            for (int j = 0; j < n; j++) {
                float b0 = buf[j], b1 = buf[n + j], b2 = buf[2 * n + j], b3 = buf[3 * n + j];
                float a0 = x0[j], a1 = x1[j], a2 = x2[j], a3 = x3[j];
                s0 += b0 * a0; s1 += b1 * a0; s2 += b2 * a0; s3 += b3 * a0;
                t0 += b0 * a1; t1 += b1 * a1; t2 += b2 * a1; t3 += b3 * a1;
                u0 += b0 * a2; u1 += b1 * a2; u2 += b2 * a2; u3 += b3 * a2;
                v0 += b0 * a3; v1 += b1 * a3; v2 += b2 * a3; v3 += b3 * a3;
            }
            xout[b * out_stride + i] = s0;
            xout[b * out_stride + i + 1] = s1;
            xout[b * out_stride + i + 2] = s2;
            xout[b * out_stride + i + 3] = s3;
            xout[(b + 1) * out_stride + i] = t0;
            xout[(b + 1) * out_stride + i + 1] = t1;
            xout[(b + 1) * out_stride + i + 2] = t2;
            xout[(b + 1) * out_stride + i + 3] = t3;
            xout[(b + 2) * out_stride + i] = u0;
            xout[(b + 2) * out_stride + i + 1] = u1;
            xout[(b + 2) * out_stride + i + 2] = u2;
            xout[(b + 2) * out_stride + i + 3] = u3;
            xout[(b + 3) * out_stride + i] = v0;
            xout[(b + 3) * out_stride + i + 1] = v1;
            xout[(b + 3) * out_stride + i + 2] = v2;
            xout[(b + 3) * out_stride + i + 3] = v3;
        }

        for (; b < batch_size; b++) {
            const float* xb = x + b * in_stride;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < n; j++) {
                float bv = xb[j];
                s0 += buf[j] * bv;
                s1 += buf[n + j] * bv;
                s2 += buf[2 * n + j] * bv;
                s3 += buf[3 * n + j] * bv;
            }
            xout[b * out_stride + i] = s0;
            xout[b * out_stride + i + 1] = s1;
            xout[b * out_stride + i + 2] = s2;
            xout[b * out_stride + i + 3] = s3;
        }
    }

    for (int r = ngroups * 4; r < d; r++) {
        float* buf = deq_buf;
        dfunc(data + (size_t)r * row_size, buf, n);
        int b = 0;
        for (; b + 2 < batch_size; b += 3) {
            const float* x0 = x + b * in_stride;
            const float* x1 = x + (b + 1) * in_stride;
            const float* x2 = x + (b + 2) * in_stride;
            float s = 0, t = 0, u = 0;
            for (int j = 0; j < n; j++) {
                float bv = buf[j];
                s += bv * x0[j];
                t += bv * x1[j];
                u += bv * x2[j];
            }
            xout[b * out_stride + r] = s;
            xout[(b + 1) * out_stride + r] = t;
            xout[(b + 2) * out_stride + r] = u;
        }
        for (; b < batch_size; b++) {
            const float* xb = x + b * in_stride;
            float s = 0;
            for (int j = 0; j < n; j++) s += buf[j] * xb[j];
            xout[b * out_stride + r] = s;
        }
    }
}

// Quantized matmul using pre-quantized input (avoids redundant quantization)
// Call quantize_row_q8_0(x, q8_buf, n) once, then call this for multiple weight matrices
void matmul_quantized_preq8(float* xout, const QuantizedTensor* qw) {
    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;
    cached_q8_func q8_func = qw->q8_func;

    // Block-32 formats: 4-row kernel over unpacked int8 weights
    int has_min;
    unpack_b32_func unpack = deq_buf ? get_unpack_b32_func(qw->type, &has_min) : NULL;
    if (unpack) {
        matmul_b32_q8_0(xout, qw, q8_buf, unpack, has_min);
        return;
    }

    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        const void* row = data + i * row_size;
        xout[i] = q8_func(q8_buf, row, n);
    }
}

// Batched matmul: read each weight row once, compute dot products for all batch elements
void HOT_KERNEL matmul_quantized_batch(float* xout, const float* x, const QuantizedTensor* qw,
                            int batch_size, int in_stride, int out_stride,
                            block_q8_0* q8_bufs, int q8_stride) {
    // Dequantizable types (Q8_0, K-quants) and float formats (F16, BF16, F32):
    // 8 rows x 8 tokens per pass
    if ((qw->deq_func || qw->rows4_func) && deq_buf) {
        matmul_rows8_batch(xout, x, qw, batch_size, in_stride, out_stride);
        return;
    }

    int d = qw->rows;
    int n = qw->cols;
    size_t row_size = qw->row_size;
    const char* data = (const char*)qw->data;

    cached_q8_func q8_func = qw->q8_func;
    if (q8_func) {
        // Quantize all batch inputs to Q8_0
        for (int b = 0; b < batch_size; b++) {
            quantize_row_q8_0(x + b * in_stride, q8_bufs + b * q8_stride, n);
        }
        // Block-32 formats: unpack each 4-row group once for the whole batch
        int has_min;
        unpack_b32_func unpack = deq_buf ? get_unpack_b32_func(qw->type, &has_min) : NULL;
        if (unpack) {
            matmul_b32_q8_0_batch(xout, qw, batch_size, out_stride, q8_bufs, q8_stride, unpack, has_min);
            return;
        }
        // Read each weight row once, compute all batch dot products
        int i;
        #pragma omp parallel for private(i)
        for (i = 0; i < d; i++) {
            const void* row = data + i * row_size;
            for (int b = 0; b < batch_size; b++) {
                xout[b * out_stride + i] = q8_func(q8_bufs + b * q8_stride, row, n);
            }
        }
    } else {
        cached_dot_func dot_func = qw->dot_func;
        if (!dot_func) {
            fprintf(stderr, "Unsupported quantization type in matmul: %d\n", qw->type);
            exit(1);
        }

        int i;
        #pragma omp parallel for private(i)
        for (i = 0; i < d; i++) {
            const void* row = data + i * row_size;
            for (int b = 0; b < batch_size; b++) {
                xout[b * out_stride + i] = dot_func(x + b * in_stride, row, n);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GGUF parsing

typedef struct {
    char* key;
    enum gguf_type type;
    union {
        uint8_t  u8;
        int8_t   i8;
        uint16_t u16;
        int16_t  i16;
        uint32_t u32;
        int32_t  i32;
        uint64_t u64;
        int64_t  i64;
        float    f32;
        double   f64;
        bool     b;
        char*    str;
    } value;
} GGUFKeyValue;

typedef struct {
    char* name;
    uint32_t n_dims;
    uint64_t ne[4];  // dimensions
    enum ggml_type type;
    uint64_t offset;  // offset from start of tensor data
    void* data;       // pointer to tensor data after loading
} GGUFTensor;

typedef struct {
    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    GGUFKeyValue* kv;
    GGUFTensor* tensors;
    void* tensor_data_start;
    // Tokenizer vocabulary from GGUF: the token strings back to back, each one
    // NUL-terminated (handed over to the tokenizer by init_tokenizer_from_gguf)
    char* vocab_data;
    uint32_t* vocab_offsets;  // (vocab_size + 1) start of every token in vocab_data
    uint64_t vocab_size;
} GGUFFile;

// Helper to read a string from GGUF file
char* read_gguf_string(FILE* f) {
    uint64_t len;
    if (fread(&len, sizeof(uint64_t), 1, f) != 1) return NULL;

    char* str = malloc(len + 1);
    if (!str) return NULL;

    if (fread(str, 1, len, f) != len) {
        free(str);
        return NULL;
    }
    str[len] = '\0';
    return str;
}

int read_gguf_value(FILE* f, enum gguf_type type, GGUFKeyValue* kv);

// Block reader for the long string arrays of the header (the vocabulary has
// hundreds of thousands of strings): one fread per block instead of two per string
typedef struct {
    FILE* f;
    size_t at;    // next unread byte of buf
    size_t have;  // bytes of buf that are valid
    unsigned char buf[65536];
} GGUFBlockReader;

// Copy (or, with dst == NULL, skip) the next n bytes of the file
static int block_reader_take(GGUFBlockReader* r, char* dst, uint64_t n) {
    while (n > 0) {
        if (r->at == r->have) {
            r->have = fread(r->buf, 1, sizeof(r->buf), r->f);
            r->at = 0;
            if (r->have == 0) return 0;
        }
        size_t part = r->have - r->at;
        if (part > n) part = (size_t)n;
        if (dst) {
            memcpy(dst, r->buf + r->at, part);
            dst += part;
        }
        r->at += part;
        n -= part;
    }
    return 1;
}

// Give back to the FILE the bytes that were read ahead
static int block_reader_close(GGUFBlockReader* r) {
    if (r->have == r->at) return 1;
    return fseek(r->f, -(long)(r->have - r->at), SEEK_CUR) == 0;
}

// Skip the elements of a GGUF array: one seek for the fixed-size types, the
// strings through the block reader (no allocation per element)
static int skip_gguf_array(FILE* f, uint32_t arr_type, uint64_t arr_len) {
    uint64_t elem_size = 0;
    switch (arr_type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            elem_size = 1; break;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            elem_size = 2; break;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            elem_size = 4; break;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            elem_size = 8; break;
        case GGUF_TYPE_STRING: {
            GGUFBlockReader reader;
            reader.f = f;
            reader.at = reader.have = 0;
            for (uint64_t i = 0; i < arr_len; i++) {
                uint64_t len;
                if (!block_reader_take(&reader, (char*)&len, sizeof(uint64_t))) return 0;
                if (!block_reader_take(&reader, NULL, len)) return 0;
            }
            return block_reader_close(&reader);
        }
        default:
            // Nested arrays: element by element
            for (uint64_t i = 0; i < arr_len; i++) {
                GGUFKeyValue dummy;
                if (!read_gguf_value(f, arr_type, &dummy)) return 0;
            }
            return 1;
    }
    return fseek(f, arr_len * elem_size, SEEK_CUR) == 0;
}

// Read the tokenizer.ggml.tokens array into one block: the token strings back
// to back, each NUL-terminated, plus the offset of every token (a token ends
// at its first NUL byte, like the C strings this replaces)
static int read_gguf_vocab(FILE* f, GGUFFile* gguf) {
    uint32_t arr_type;
    uint64_t arr_len;
    if (fread(&arr_type, sizeof(uint32_t), 1, f) != 1) return 0;
    if (fread(&arr_len, sizeof(uint64_t), 1, f) != 1) return 0;
    if (arr_type != GGUF_TYPE_STRING || gguf->vocab_data) {
        return skip_gguf_array(f, arr_type, arr_len);
    }

    if (debug_mode) {
        printf("Loading vocabulary from GGUF: %llu tokens\n", (unsigned long long)arr_len);
    }

    // The capacity is only address space until it is written
    size_t capacity = (size_t)arr_len * 16 + 64;
    size_t used = 0;
    char* data = (char*)malloc(capacity);
    uint32_t* offsets = (uint32_t*)malloc((size_t)(arr_len + 1) * sizeof(uint32_t));
    int ok = (data != NULL && offsets != NULL);

    GGUFBlockReader reader;
    reader.f = f;
    reader.at = reader.have = 0;
    for (uint64_t j = 0; ok && j < arr_len; j++) {
        uint64_t len;
        if (!block_reader_take(&reader, (char*)&len, sizeof(uint64_t))
            || len > 0x7FFFFFFF || used + len + 1 > 0xFFFFFFFFu) {
            ok = 0;
            break;
        }
        if (used + len + 1 > capacity) {
            capacity = capacity * 2 + (size_t)len + 1;
            char* grown = (char*)realloc(data, capacity);
            if (!grown) {
                ok = 0;
                break;
            }
            data = grown;
        }
        if (!block_reader_take(&reader, data + used, len)) {
            ok = 0;
            break;
        }
        data[used + len] = '\0';
        offsets[j] = (uint32_t)used;
        used += strlen(data + used) + 1;
    }
    if (ok && !block_reader_close(&reader)) ok = 0;

    if (!ok) {
        free(data);
        free(offsets);
        return 0;
    }

    offsets[arr_len] = (uint32_t)used;
    char* shrunk = (char*)realloc(data, used > 0 ? used : 1);
    gguf->vocab_data = shrunk ? shrunk : data;
    gguf->vocab_offsets = offsets;
    gguf->vocab_size = arr_len;
    return 1;
}

// Read a GGUF value based on type
int read_gguf_value(FILE* f, enum gguf_type type, GGUFKeyValue* kv) {
    kv->type = type;
    switch (type) {
        case GGUF_TYPE_UINT8:
            return fread(&kv->value.u8, sizeof(uint8_t), 1, f) == 1;
        case GGUF_TYPE_INT8:
            return fread(&kv->value.i8, sizeof(int8_t), 1, f) == 1;
        case GGUF_TYPE_UINT16:
            return fread(&kv->value.u16, sizeof(uint16_t), 1, f) == 1;
        case GGUF_TYPE_INT16:
            return fread(&kv->value.i16, sizeof(int16_t), 1, f) == 1;
        case GGUF_TYPE_UINT32:
            return fread(&kv->value.u32, sizeof(uint32_t), 1, f) == 1;
        case GGUF_TYPE_INT32:
            return fread(&kv->value.i32, sizeof(int32_t), 1, f) == 1;
        case GGUF_TYPE_UINT64:
            return fread(&kv->value.u64, sizeof(uint64_t), 1, f) == 1;
        case GGUF_TYPE_INT64:
            return fread(&kv->value.i64, sizeof(int64_t), 1, f) == 1;
        case GGUF_TYPE_FLOAT32:
            return fread(&kv->value.f32, sizeof(float), 1, f) == 1;
        case GGUF_TYPE_FLOAT64:
            return fread(&kv->value.f64, sizeof(double), 1, f) == 1;
        case GGUF_TYPE_BOOL:
            return fread(&kv->value.b, sizeof(bool), 1, f) == 1;
        case GGUF_TYPE_STRING:
            kv->value.str = read_gguf_string(f);
            return kv->value.str != NULL;
        case GGUF_TYPE_ARRAY:
            // Arrays are skipped (the tokenizer vocabulary is read by read_gguf_vocab)
            {
                uint32_t arr_type;
                uint64_t arr_len;
                if (fread(&arr_type, sizeof(uint32_t), 1, f) != 1) return 0;
                if (fread(&arr_len, sizeof(uint64_t), 1, f) != 1) return 0;
                return skip_gguf_array(f, arr_type, arr_len);
            }
        default:
            return 0;
    }
}

// Find a key-value pair by key
GGUFKeyValue* find_gguf_kv(GGUFFile* gguf, const char* key) {
    for (uint64_t i = 0; i < gguf->n_kv; i++) {
        if (gguf->kv[i].key && strcmp(gguf->kv[i].key, key) == 0) {
            return &gguf->kv[i];
        }
    }
    return NULL;
}

// Find a tensor by name
GGUFTensor* find_gguf_tensor(GGUFFile* gguf, const char* name) {
    for (uint64_t i = 0; i < gguf->n_tensors; i++) {
        if (gguf->tensors[i].name && strcmp(gguf->tensors[i].name, name) == 0) {
            return &gguf->tensors[i];
        }
    }
    return NULL;
}

// Get integer value from key-value
int64_t get_gguf_int(GGUFFile* gguf, const char* key, int64_t default_val) {
    GGUFKeyValue* kv = find_gguf_kv(gguf, key);
    if (!kv) return default_val;

    switch (kv->type) {
        case GGUF_TYPE_UINT8:  return kv->value.u8;
        case GGUF_TYPE_INT8:   return kv->value.i8;
        case GGUF_TYPE_UINT16: return kv->value.u16;
        case GGUF_TYPE_INT16:  return kv->value.i16;
        case GGUF_TYPE_UINT32: return kv->value.u32;
        case GGUF_TYPE_INT32:  return kv->value.i32;
        case GGUF_TYPE_UINT64: return kv->value.u64;
        case GGUF_TYPE_INT64:  return kv->value.i64;
        default: return default_val;
    }
}

// Get float value from key-value
float get_gguf_float(GGUFFile* gguf, const char* key, float default_val) {
    GGUFKeyValue* kv = find_gguf_kv(gguf, key);
    if (!kv) return default_val;

    switch (kv->type) {
        case GGUF_TYPE_FLOAT32: return kv->value.f32;
        case GGUF_TYPE_FLOAT64: return (float)kv->value.f64;
        default: return default_val;
    }
}

// Get string value from key-value
const char* get_gguf_string(GGUFFile* gguf, const char* key) {
    GGUFKeyValue* kv = find_gguf_kv(gguf, key);
    if (!kv || kv->type != GGUF_TYPE_STRING) return NULL;
    return kv->value.str;
}

void free_gguf_file(GGUFFile* gguf);

// Parse GGUF file header and metadata
GGUFFile* parse_gguf_file(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open file: %s\n", filename);
        return NULL;
    }

    // Read magic number
    uint32_t magic;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1) {
        fprintf(stderr, "Failed to read magic number\n");
        fclose(f);
        return NULL;
    }

    if (magic != GGUF_MAGIC) {
        fprintf(stderr, "Invalid GGUF magic: expected 0x%X, got 0x%X\n", GGUF_MAGIC, magic);
        fclose(f);
        return NULL;
    }

    GGUFFile* gguf = calloc(1, sizeof(GGUFFile));
    if (!gguf) {
        fclose(f);
        return NULL;
    }

    // Read version
    if (fread(&gguf->version, sizeof(uint32_t), 1, f) != 1) {
        free(gguf);
        fclose(f);
        return NULL;
    }

    if (gguf->version < 2 || gguf->version > 3) {
        fprintf(stderr, "Unsupported GGUF version: %d\n", gguf->version);
        free(gguf);
        fclose(f);
        return NULL;
    }

    // Read tensor count and kv count
    if (fread(&gguf->n_tensors, sizeof(uint64_t), 1, f) != 1) {
        free(gguf);
        fclose(f);
        return NULL;
    }
    if (fread(&gguf->n_kv, sizeof(uint64_t), 1, f) != 1) {
        free(gguf);
        fclose(f);
        return NULL;
    }

    if (debug_mode) {
        printf("GGUF version: %d, tensors: %llu, kv pairs: %llu\n",
               gguf->version, (unsigned long long)gguf->n_tensors, (unsigned long long)gguf->n_kv);
    }

    // Allocate and read key-value pairs
    gguf->kv = calloc(gguf->n_kv, sizeof(GGUFKeyValue));
    if (!gguf->kv && gguf->n_kv > 0) goto fail;
    for (uint64_t i = 0; i < gguf->n_kv; i++) {
        gguf->kv[i].key = read_gguf_string(f);
        if (!gguf->kv[i].key) {
            fprintf(stderr, "Failed to read key %llu\n", (unsigned long long)i);
            goto fail;
        }

        uint32_t type;
        if (fread(&type, sizeof(uint32_t), 1, f) != 1) {
            fprintf(stderr, "Failed to read type for key: %s\n", gguf->kv[i].key);
            goto fail;
        }

        int value_ok;
        if (type == GGUF_TYPE_ARRAY && strcmp(gguf->kv[i].key, "tokenizer.ggml.tokens") == 0) {
            // Tokenizer vocabulary: the only array that is kept
            gguf->kv[i].type = GGUF_TYPE_ARRAY;
            value_ok = read_gguf_vocab(f, gguf);
        } else {
            value_ok = read_gguf_value(f, type, &gguf->kv[i]);
        }
        if (!value_ok) {
            fprintf(stderr, "Failed to read value for key: %s\n", gguf->kv[i].key);
            goto fail;
        }
    }

    // Allocate and read tensor info
    gguf->tensors = calloc(gguf->n_tensors, sizeof(GGUFTensor));
    if (!gguf->tensors && gguf->n_tensors > 0) goto fail;
    for (uint64_t i = 0; i < gguf->n_tensors; i++) {
        gguf->tensors[i].name = read_gguf_string(f);
        if (!gguf->tensors[i].name) {
            fprintf(stderr, "Failed to read tensor name %llu\n", (unsigned long long)i);
            goto fail;
        }

        if (fread(&gguf->tensors[i].n_dims, sizeof(uint32_t), 1, f) != 1) {
            goto fail;
        }

        for (uint32_t j = 0; j < gguf->tensors[i].n_dims; j++) {
            if (fread(&gguf->tensors[i].ne[j], sizeof(uint64_t), 1, f) != 1) {
                goto fail;
            }
        }

        uint32_t type;
        if (fread(&type, sizeof(uint32_t), 1, f) != 1) {
            goto fail;
        }
        gguf->tensors[i].type = type;

        if (fread(&gguf->tensors[i].offset, sizeof(uint64_t), 1, f) != 1) {
            goto fail;
        }
    }

    // Calculate alignment and tensor data start
    int64_t header_end = ftell(f);
    uint64_t alignment = get_gguf_int(gguf, "general.alignment", 32);
    int64_t tensor_data_offset = ((header_end + alignment - 1) / alignment) * alignment;

    fclose(f);
    f = NULL;

    // Memory map the file for tensor data access
#if defined _WIN32
    {
        HANDLE hFile = CreateFileA(filename, GENERIC_READ, FILE_SHARE_READ, NULL,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "Failed to open file for mmap\n");
            goto fail;
        }
        LARGE_INTEGER file_size_li;
        if (!GetFileSizeEx(hFile, &file_size_li)) {
            fprintf(stderr, "Failed to get file size\n");
            CloseHandle(hFile);
            goto fail;
        }
        size_t file_size = (size_t)file_size_li.QuadPart;
        HANDLE hMapping = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        CloseHandle(hFile);
        if (!hMapping) {
            fprintf(stderr, "Failed to create file mapping\n");
            goto fail;
        }
        mapped_data = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hMapping);
        mapped_size = file_size;
        if (!mapped_data) {
            fprintf(stderr, "Failed to map view of file\n");
            goto fail;
        }
    }
#else
    {
        int fd = open(filename, O_RDONLY);
        if (fd == -1) {
            fprintf(stderr, "Failed to open file for mmap\n");
            goto fail;
        }
        off_t file_size = lseek(fd, 0, SEEK_END);
        lseek(fd, 0, SEEK_SET);
        mapped_data = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        mapped_size = file_size;
        close(fd);
        if (mapped_data == MAP_FAILED) {
            fprintf(stderr, "Failed to mmap file\n");
            mapped_data = NULL;
            goto fail;
        }
    }
#endif

    gguf->tensor_data_start = (char*)mapped_data + tensor_data_offset;

    // Set data pointers for all tensors
    for (uint64_t i = 0; i < gguf->n_tensors; i++) {
        gguf->tensors[i].data = (char*)gguf->tensor_data_start + gguf->tensors[i].offset;
    }

    return gguf;

fail:
    // Release everything that was read before the error
    if (f) fclose(f);
    free_gguf_file(gguf);
    return NULL;
}

void free_gguf_file(GGUFFile* gguf) {
    if (!gguf) return;

    // kv / tensors are NULL when the header could not be read that far
    if (gguf->kv) {
        for (uint64_t i = 0; i < gguf->n_kv; i++) {
            free(gguf->kv[i].key);
            if (gguf->kv[i].type == GGUF_TYPE_STRING) {
                free(gguf->kv[i].value.str);
            }
        }
        free(gguf->kv);
    }

    if (gguf->tensors) {
        for (uint64_t i = 0; i < gguf->n_tensors; i++) {
            free(gguf->tensors[i].name);
        }
        free(gguf->tensors);
    }

    // Free vocabulary if it was not handed over to the tokenizer
    free(gguf->vocab_data);
    free(gguf->vocab_offsets);

    free(gguf);
}

// ----------------------------------------------------------------------------
// Load weights from GGUF into TransformerWeights

void track_allocation(float* ptr) {
    float** new_allocations = realloc(weight_allocations, (num_weight_allocations + 1) * sizeof(float*));
    if (!new_allocations) {
        fprintf(stderr, "Failed to allocate memory for weight tracking (allocation #%d)\n", num_weight_allocations + 1);
        free(ptr);
        exit(1);
    }
    weight_allocations = new_allocations;
    weight_allocations[num_weight_allocations++] = ptr;
}

void free_tracked_allocation(float* ptr) {
    if (!ptr) return;
    for (int i = num_weight_allocations - 1; i >= 0; i--) {
        if (weight_allocations[i] == ptr) {
            weight_allocations[i] = NULL;
            break;
        }
    }
    free(ptr);
}

// Load tensor as dequantized float (for small tensors like norms and embeddings)
float* load_tensor_float(GGUFFile* gguf, const char* name, int expected_elements) {
    GGUFTensor* tensor = find_gguf_tensor(gguf, name);
    if (!tensor) {
        fprintf(stderr, "Warning: tensor not found: %s\n", name);
        return NULL;
    }

    // Calculate total elements
    uint64_t n_elements = 1;
    for (uint32_t i = 0; i < tensor->n_dims; i++) {
        n_elements *= tensor->ne[i];
    }

    if (expected_elements > 0 && n_elements != (uint64_t)expected_elements) {
        fprintf(stderr, "Warning: tensor %s has %llu elements, expected %d\n",
                name, (unsigned long long)n_elements, expected_elements);
    }

    // Dequantize if needed
    float* data;
    if (tensor->type == GGML_TYPE_F32) {
        // Already float32, just copy
        data = malloc(n_elements * sizeof(float));
        if (data) {
            memcpy(data, tensor->data, n_elements * sizeof(float));
            track_allocation(data);
        }
    } else {
        data = dequantize_tensor(tensor->data, n_elements, tensor->type);
        if (data) track_allocation(data);
    }

    return data;
}

// Load tensor keeping it in quantized form (for large weight matrices)
// Returns 1 on success, 0 on failure
int load_tensor_quantized(GGUFFile* gguf, const char* name, QuantizedTensor* qt, int rows, int cols) {
    GGUFTensor* tensor = find_gguf_tensor(gguf, name);
    if (!tensor) {
        fprintf(stderr, "Warning: tensor not found: %s\n", name);
        qt->data = NULL;
        return 0;
    }

    // Calculate total elements
    uint64_t n_elements = 1;
    for (uint32_t i = 0; i < tensor->n_dims; i++) {
        n_elements *= tensor->ne[i];
    }

    // Verify dimensions match GGUF tensor (GGUF: ne[0]=cols, ne[1]=rows)
    if (debug_mode && tensor->n_dims >= 2) {
        int gguf_cols = (int)tensor->ne[0];
        int gguf_rows = (int)tensor->ne[1];
        if (gguf_rows != rows || gguf_cols != cols) {
            printf("[DEBUG] Tensor %s: expected (%d, %d), GGUF has (%d, %d)\n",
                   name, rows, cols, gguf_rows, gguf_cols);
        }
    }

    // Store quantized data directly - points into mmap'd file!
    qt->data = tensor->data;
    qt->type = tensor->type;
    qt->n_elements = (int)n_elements;
    qt->rows = rows;
    qt->cols = cols;
    // Cache per-tensor dispatch values to avoid re-lookup in matmul
    qt->row_size = get_row_size(cols, tensor->type);
    qt->q8_func = get_vec_dot_q8_func(tensor->type);
    qt->dot_func = get_vec_dot_func(tensor->type);
    qt->deq_func = get_deq_row_func(tensor->type);
    qt->rows4_func = get_rows4_func(tensor->type, cols);

    return 1;
}

// Load layer-specific tensor as dequantized float
float* load_layer_tensor_float(GGUFFile* gguf, int layer, const char* suffix, int expected_elements) {
    char name[256];
    snprintf(name, sizeof(name), "blk.%d.%s", layer, suffix);
    return load_tensor_float(gguf, name, expected_elements);
}

// Load layer-specific tensor keeping it quantized
int load_layer_tensor_quantized(GGUFFile* gguf, int layer, const char* suffix, QuantizedTensor* qt, int rows, int cols) {
    char name[256];
    snprintf(name, sizeof(name), "blk.%d.%s", layer, suffix);
    return load_tensor_quantized(gguf, name, qt, rows, cols);
}

int init_weights_from_gguf(GGUFFile* gguf, Config* p, TransformerWeights* w) {
    // Use explicit head_dim for Gemma3, computed for others
    int head_size = p->head_dim > 0 ? p->head_dim : p->dim / p->n_heads;
    int kv_dim = p->n_kv_heads * head_size;
    int q_dim = p->n_heads * head_size;  // total Q dimension
    int n_layers = p->n_layers;

    // Token embeddings - keep quantized, dequantize on-demand per token
    GGUFTensor* emb_tensor = find_gguf_tensor(gguf, "token_embd.weight");
    if (!emb_tensor) {
        fprintf(stderr, "Failed to load token embeddings\n");
        return 0;
    }
    w->token_embedding_data = emb_tensor->data;
    w->token_embedding_type = emb_tensor->type;
    w->token_embedding_row_size = get_row_size(p->dim, emb_tensor->type);

    // RMS norm weights - small, keep as float
    w->rms_att_weight = malloc(n_layers * p->dim * sizeof(float));
    w->rms_ffn_weight = malloc(n_layers * p->dim * sizeof(float));

    if (!w->rms_att_weight || !w->rms_ffn_weight) {
        fprintf(stderr, "Failed to allocate norm weight arrays\n");
        return 0;
    }

    // Allocate arrays of QuantizedTensor for each layer's weights
    // These are MUCH smaller than before - just pointers + metadata, not dequantized data!
    w->wq = calloc(n_layers, sizeof(QuantizedTensor));
    w->wk = calloc(n_layers, sizeof(QuantizedTensor));
    w->wv = calloc(n_layers, sizeof(QuantizedTensor));
    w->wo = calloc(n_layers, sizeof(QuantizedTensor));
    w->w1 = calloc(n_layers, sizeof(QuantizedTensor));
    w->w2 = calloc(n_layers, sizeof(QuantizedTensor));
    w->w3 = calloc(n_layers, sizeof(QuantizedTensor));

    if (!w->wq || !w->wk || !w->wv || !w->wo || !w->w1 || !w->w2 || !w->w3) {
        fprintf(stderr, "Failed to allocate quantized weight arrays\n");
        return 0;
    }

    // Initialize Gemma3-specific weight pointers to NULL
    w->attn_q_norm = NULL;
    w->attn_k_norm = NULL;
    w->attn_post_norm = NULL;
    w->ffn_post_norm = NULL;

    // Allocate Gemma3-specific weight arrays if needed (small, keep as float)
    if (p->is_gemma3) {
        w->attn_q_norm = malloc(n_layers * head_size * sizeof(float));
        w->attn_k_norm = malloc(n_layers * head_size * sizeof(float));
        w->attn_post_norm = malloc(n_layers * p->dim * sizeof(float));
        w->ffn_post_norm = malloc(n_layers * p->dim * sizeof(float));

        if (!w->attn_q_norm || !w->attn_k_norm || !w->attn_post_norm || !w->ffn_post_norm) {
            fprintf(stderr, "Failed to allocate Gemma3-specific weight arrays\n");
            return 0;
        }
    }

    // Load per-layer weights
    for (int l = 0; l < n_layers; l++) {
        // Attention norm - small, dequantize
        float* attn_norm = load_layer_tensor_float(gguf, l, "attn_norm.weight", p->dim);
        if (attn_norm) {
            memcpy(w->rms_att_weight + l * p->dim, attn_norm, p->dim * sizeof(float));
            free_tracked_allocation(attn_norm);
        }

        // FFN norm - small, dequantize
        float* ffn_norm = load_layer_tensor_float(gguf, l, "ffn_norm.weight", p->dim);
        if (ffn_norm) {
            memcpy(w->rms_ffn_weight + l * p->dim, ffn_norm, p->dim * sizeof(float));
            free_tracked_allocation(ffn_norm);
        }

        // Q, K, V, O projections - KEEP QUANTIZED!
        // Weight matrices are (out_dim, in_dim) = (rows, cols)
        load_layer_tensor_quantized(gguf, l, "attn_q.weight", &w->wq[l], q_dim, p->dim);
        load_layer_tensor_quantized(gguf, l, "attn_k.weight", &w->wk[l], kv_dim, p->dim);
        load_layer_tensor_quantized(gguf, l, "attn_v.weight", &w->wv[l], kv_dim, p->dim);
        load_layer_tensor_quantized(gguf, l, "attn_output.weight", &w->wo[l], p->dim, q_dim);

        // FFN weights - KEEP QUANTIZED!
        load_layer_tensor_quantized(gguf, l, "ffn_gate.weight", &w->w1[l], p->hidden_dim, p->dim);
        load_layer_tensor_quantized(gguf, l, "ffn_down.weight", &w->w2[l], p->dim, p->hidden_dim);
        load_layer_tensor_quantized(gguf, l, "ffn_up.weight", &w->w3[l], p->hidden_dim, p->dim);

        // Load Gemma3-specific per-layer weights (small, dequantize)
        if (p->is_gemma3) {
            float* q_norm = load_layer_tensor_float(gguf, l, "attn_q_norm.weight", head_size);
            float* k_norm = load_layer_tensor_float(gguf, l, "attn_k_norm.weight", head_size);

            if (q_norm) {
                memcpy(w->attn_q_norm + l * head_size, q_norm, head_size * sizeof(float));
                free_tracked_allocation(q_norm);
            }
            if (k_norm) {
                memcpy(w->attn_k_norm + l * head_size, k_norm, head_size * sizeof(float));
                free_tracked_allocation(k_norm);
            }

            float* post_attn_norm = load_layer_tensor_float(gguf, l, "post_attention_norm.weight", p->dim);
            if (post_attn_norm) {
                memcpy(w->attn_post_norm + l * p->dim, post_attn_norm, p->dim * sizeof(float));
                free_tracked_allocation(post_attn_norm);
            }

            float* post_ffn_norm = load_layer_tensor_float(gguf, l, "post_ffw_norm.weight", p->dim);
            if (post_ffn_norm) {
                memcpy(w->ffn_post_norm + l * p->dim, post_ffn_norm, p->dim * sizeof(float));
                free_tracked_allocation(post_ffn_norm);
            }
        }
    }

    // Final norm - small, dequantize
    w->rms_final_weight = load_tensor_float(gguf, "output_norm.weight", p->dim);
    if (find_gguf_tensor(gguf, "rope_freqs.weight")) {
        w->rope_factors = load_tensor_float(gguf, "rope_freqs.weight", head_size / 2);
    }

    // Output projection (may be tied to embeddings)
    GGUFTensor* output_tensor = find_gguf_tensor(gguf, "output.weight");
    if (output_tensor) {
        // Load as quantized tensor
        load_tensor_quantized(gguf, "output.weight", &w->wcls, p->vocab_size, p->dim);


    } else {
        // Use tied embeddings - reference the same quantized embedding data
        if (debug_mode) {
            printf("Using tied embeddings for output projection\n");
        }
        w->wcls.data = w->token_embedding_data;
        w->wcls.type = w->token_embedding_type;
        w->wcls.n_elements = p->vocab_size * p->dim;
        w->wcls.rows = p->vocab_size;
        w->wcls.cols = p->dim;
        w->wcls.row_size = get_row_size(p->dim, w->token_embedding_type);
        w->wcls.q8_func = get_vec_dot_q8_func(w->token_embedding_type);
        w->wcls.dot_func = get_vec_dot_func(w->token_embedding_type);
        w->wcls.deq_func = get_deq_row_func(w->token_embedding_type);
        w->wcls.rows4_func = get_rows4_func(w->token_embedding_type, p->dim);
    }

    return 1;
}

// ----------------------------------------------------------------------------
// Fast math approximations (from JS engine)

// Fast tanh using Padé [3,3] rational approximation
// ±1 beyond 4.97 (where it gets to 1)
static inline float fast_tanhf(float x) {
    if (x < -4.97f) return -1.0f;
    if (x > 4.97f) return 1.0f;
    float x2 = x * x;
    return (x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)))) /
           (135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2)));
}

// ----------------------------------------------------------------------------
// neural net blocks

void accum(float *a, float *b, int size) {
    for (int i = 0; i < size; i++) {
        a[i] += b[i];
    }
}

void rmsnorm(float* o, float* x, float* weight, int size, float inv_size, float eps) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss = 1.0f / sqrtf(ss * inv_size + eps);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

// Fused embedding scale + RMS norm for Gemma first layer
// Scales x in-place and computes rmsnorm in 2 passes instead of 3
void rmsnorm_fused_scale(float* o, float* x, float* weight, int size, float inv_size, float eps, float scale) {
    // Pass 1: scale x in-place and accumulate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        float xv = x[j] * scale;
        x[j] = xv;
        ss += xv * xv;
    }
    // Pass 2: normalize
    ss = 1.0f / sqrtf(ss * inv_size + eps);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

// Apply RMS norm per head (for Gemma3 Q/K normalization)
// input: (n_heads, head_size), weight: (head_size,)
// NOTE: The GGUF conversion script already adds +1 to Gemma norm weights
void rmsnorm_per_head(float* o, float* x, float* weight, int n_heads, int head_size, float inv_head_size, float eps) {
    for (int h = 0; h < n_heads; h++) {
        float* head_x = x + h * head_size;
        float* head_o = o + h * head_size;

        float ss = 0.0f;
        for (int j = 0; j < head_size; j++) {
            ss += head_x[j] * head_x[j];
        }
        ss = 1.0f / sqrtf(ss * inv_head_size + eps);

        for (int j = 0; j < head_size; j++) {
            head_o[j] = weight[j] * (ss * head_x[j]);
        }
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize using reciprocal multiplication (faster than division)
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

// Transformer forward pass with GQA support and Gemma3 extensions
// compute_logits: 1 = compute logits (for sampling), 0 = skip (prompt prefill)
void HOT_KERNEL transformer(int token, int pos, Config* p, RunState* s, TransformerWeights* w, int compute_logits) {
    float *x = s->x;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    // Use cached values from RunState
    int head_size = s->head_size;
    int kv_dim = s->kv_dim;
    int q_dim = s->q_dim;
    float eps = p->rms_norm_eps > 0 ? p->rms_norm_eps : 1e-5f;
    float inv_dim = s->inv_dim;
    float inv_head_size = s->inv_head_size;

    if (pos >= s->rope_filled) rope_fill(s, pos + 1);

    // Embedding (scaling fused into first rmsnorm)
    // dequantize the token embedding into x (on-demand, saves memory)
    // GGUF stores embeddings with ne=[dim, vocab_size], meaning shape (vocab_size, dim) in row-major
    // Each token's embedding is contiguous in quantized form
    const char* emb_row = (const char*)w->token_embedding_data + token * w->token_embedding_row_size;
    dequantize_row(x, emb_row, dim, w->token_embedding_type);

    // forward all the layers
    for (int l = 0; l < p->n_layers; l++) {
        // attention rmsnorm
        if (p->is_gemma3 && l == 0) {
            // First layer: fused embed scale + rmsnorm (3 passes -> 2)
            rmsnorm_fused_scale(s->xb, x, w->rms_att_weight, dim, inv_dim, eps, s->embed_scale);
        } else {
            rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim, inv_dim, eps);
        }

        // qkv matmuls for this position - using quantized weights
        // Quantize input once and reuse for Q, K, V (avoids 2 redundant quantizations)
        if (w->wq[l].q8_func && q8_buf && !w->wq[l].deq_func) {
            quantize_row_q8_0(s->xb, q8_buf, w->wq[l].cols);
            matmul_quantized_preq8(s->q, &w->wq[l]);
            matmul_quantized_preq8(s->k, &w->wk[l]);
            matmul_quantized_preq8(s->v, &w->wv[l]);
        } else {
            matmul_quantized(s->q, s->xb, &w->wq[l]);
            matmul_quantized(s->k, s->xb, &w->wk[l]);
            matmul_quantized(s->v, s->xb, &w->wv[l]);
        }

        // Gemma3: Apply per-head Q and K normalization after projection
        if (p->is_gemma3 && w->attn_q_norm && w->attn_k_norm) {
            rmsnorm_per_head(s->q, s->q, w->attn_q_norm + l * head_size, p->n_heads, head_size, inv_head_size, eps);
            rmsnorm_per_head(s->k, s->k, w->attn_k_norm + l * head_size, p->n_kv_heads, head_size, inv_head_size, eps);
        }

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        // Gemma3 uses NEOX mode: pairs (i, i+half) instead of consecutive (i, i+1)
        // Use pre-computed frequencies and cache sin/cos per position
        //
        // For Gemma3 with SWA: different layers use different RoPE frequencies
        // SWA layers (most layers): use rope_freqs_swa (theta=10000)
        // Dense layers (every swa_pattern-th): use rope_freqs (theta=1000000)
        // Pattern 6: layers 0,1,2,3,4 are SWA, layer 5 is dense, 6,7,8,9,10 are SWA, layer 11 is dense, etc.
        int is_swa_layer = (p->swa_pattern > 0) && (l % p->swa_pattern < p->swa_pattern - 1);
        int half = head_size / 2;

        // Use pre-computed per-layer RoPE table pointers (avoids modulo check per layer)
        int rope_base = pos * half;
        float* rope_cos = s->rope_cos_layer[l] + rope_base;
        float* rope_sin = s->rope_sin_layer[l] + rope_base;

        if (p->is_gemma3) {
            // Fused RoPE + Q attention scaling
            float attn_scale_fused = s->attn_scale;
            for (int h = 0; h < p->n_heads; h++) {
                float* q_head = s->q + h * head_size;
                for (int i = 0; i < half; i++) {
                    float fcr = rope_cos[i];
                    float fci = rope_sin[i];
                    float v0 = q_head[i];
                    float v1 = q_head[i + half];
                    q_head[i]        = (v0 * fcr - v1 * fci) * attn_scale_fused;
                    q_head[i + half] = (v0 * fci + v1 * fcr) * attn_scale_fused;
                }
            }
            for (int h = 0; h < p->n_kv_heads; h++) {
                float* k_head = s->k + h * head_size;
                for (int i = 0; i < half; i++) {
                    float fcr = rope_cos[i];
                    float fci = rope_sin[i];
                    float v0 = k_head[i];
                    float v1 = k_head[i + half];
                    k_head[i]        = v0 * fcr - v1 * fci;
                    k_head[i + half] = v0 * fci + v1 * fcr;
                }
            }
        } else {
            // RoPE with fused attnScale on Q (#18)
            float attn_scale_fused = s->attn_scale;
            for (int i = 0; i < q_dim; i += 2) {
                int head_dim_idx = (i % head_size) / 2;  // index into rope_freqs
                float fcr = rope_cos[head_dim_idx];
                float fci = rope_sin[head_dim_idx];
                float v0 = s->q[i];
                float v1 = s->q[i + 1];
                s->q[i]     = (v0 * fcr - v1 * fci) * attn_scale_fused;
                s->q[i + 1] = (v0 * fci + v1 * fcr) * attn_scale_fused;
                if (i < kv_dim) {
                    float k0 = s->k[i];
                    float k1 = s->k[i + 1];
                    s->k[i]     = k0 * fcr - k1 * fci;
                    s->k[i + 1] = k0 * fci + k1 * fcr;
                }
            }
        }

        // save key,value at this time step (pos) to our kv cache (Q8_0 quantized)
        // Per-head layout: [layer][kv_head][position][head_data]
        int head_q8_bytes = s->head_q8_bytes;
        int kv_pos_bytes = s->kv_pos_bytes;
        size_t head_seq_bytes = s->head_seq_bytes;
        size_t loff = (size_t)l * s->kv_cache_layer_size;
        for (int kh = 0; kh < p->n_kv_heads; kh++) {
            size_t cache_offset = loff + kh * head_seq_bytes + (size_t)pos * kv_pos_bytes;
            quantize_to_q8_0_cache(s->k + kh * head_size, s->key_cache + cache_offset, head_size);
            quantize_to_q8_0_cache(s->v + kh * head_size, s->value_cache + cache_offset, head_size);
        }

        // Quantize all Q heads to Q8_0 in one batch call (#15)
        int q_dim = p->n_heads * head_size;
        quantize_to_q8_0_cache(s->q, s->qQ8, q_dim);

        memset(s->xb, 0, q_dim * sizeof(float));

        // SWA: limit attention to sliding window for SWA layers (Gemma3)
        int start_t = 0;
        if (p->is_gemma3 && is_swa_layer && p->swa_window > 0) {
            start_t = pos - p->swa_window + 1;
            if (start_t < 0) start_t = 0;
        }
        int att_size = pos - start_t + 1;
        int kv_mul = s->kv_mul;

        // GQA-batched attention (#16) with Q8 scoring (#15)
        // Loop reordered: position-first for K/V cache locality (#1)
        int kvH;
        #pragma omp parallel for private(kvH)
        for (kvH = 0; kvH < p->n_kv_heads; kvH++) {
            size_t kBase = loff + kvH * head_seq_bytes;

            // Score all Q heads in this GQA group against all K positions
            for (int t = start_t; t <= pos; t++) {
                size_t kOff = kBase + (size_t)t * kv_pos_bytes;
                const uint8_t* kQ8 = s->key_cache + kOff;
                const int8_t* kI8 = (const int8_t*)kQ8;
                for (int mh = 0; mh < kv_mul; mh++) {
                    int h = kvH * kv_mul + mh;
                    int qOff = h * head_q8_bytes;
                    s->att[s->head_att_offsets[h] + t - start_t] =
                        dot_q8_0_q8_0_cache(s->qQ8 + qOff, s->qQ8i8 + qOff,
                            kQ8, kI8, head_size);
                }
            }

            // Softmax + value accumulation per Q head
            for (int mh = 0; mh < kv_mul; mh++) {
                int h = kvH * kv_mul + mh;
                float* att = s->att + s->head_att_offsets[h];
                softmax(att, att_size);

                // Value accumulation - position-first for V cache locality
                float* xb = s->xb + s->head_q_offsets[h];
                for (int t = start_t; t <= pos; t++) {
                    size_t vOff = kBase + (size_t)t * kv_pos_bytes;
                    accum_q8_0_cache(xb, s->value_cache + vOff, att[t - start_t], head_size);
                }
            }
        }

        // final matmul to get the output of the attention - using quantized weights
        matmul_quantized(s->xb2, s->xb, &w->wo[l]);

        // Gemma3: Apply post-attention normalization
        if (p->is_gemma3 && w->attn_post_norm) {
            rmsnorm(s->xb2, s->xb2, w->attn_post_norm + l * dim, dim, inv_dim, eps);
        }

        // residual connection back into x
        accum(x, s->xb2, dim);

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim, inv_dim, eps);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x) - using quantized weights
        // Quantize input once and reuse for gate and up (avoids 1 redundant quantization)
        if (w->w1[l].q8_func && q8_buf && !w->w1[l].deq_func) {
            quantize_row_q8_0(s->xb, q8_buf, w->w1[l].cols);
            matmul_quantized_preq8(s->hb, &w->w1[l]);
            matmul_quantized_preq8(s->hb2, &w->w3[l]);
        } else {
            matmul_quantized(s->hb, s->xb, &w->w1[l]);
            matmul_quantized(s->hb2, s->xb, &w->w3[l]);
        }

        // Gemma3 uses GeGLU activation: gelu(gate) * up
        // hb = w1(x) = ffn_gate(x) = gate
        // hb2 = w3(x) = ffn_up(x) = up
        // Formula: gelu(gate) * up = gelu(hb) * hb2
        if (p->is_gemma3) {
            // GeGLU: gelu(hb) * hb2 = gelu(gate) * up
            // GELU formula: 0.5*x*(1 + tanh(sqrt(2/pi)*x*(1 + 0.044715*x^2)))
            for (int i = 0; i < hidden_dim; i++) {
                float x = s->hb[i];  // gate value
                float gelu_val = 0.5f * x * (1.0f + fast_tanhf(x * (0.7978845608f + 0.035677408137f * x * x)));
                s->hb[i] = gelu_val * s->hb2[i];  // gelu(gate) * up
            }
        } else {
            // SwiGLU: silu(hb) * hb2 = silu(w1(x)) * w3(x)
            for (int i = 0; i < hidden_dim; i++) {
                float val = s->hb[i];
                val = 0.5f * val * (1.0f + fast_tanhf(0.5f * val));
                s->hb[i] = val * s->hb2[i];
            }
        }

        // final matmul to get the output of the ffn - using quantized weights
        matmul_quantized(s->xb, s->hb, &w->w2[l]);

        // Gemma3: Apply post-FFN normalization
        if (p->is_gemma3 && w->ffn_post_norm) {
            rmsnorm(s->xb, s->xb, w->ffn_post_norm + l * dim, dim, inv_dim, eps);
        }

        // residual connection
        accum(x, s->xb, dim);
    }

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim, inv_dim, eps);

    // classifier into logits - skip during prompt prefill for speed
    if (compute_logits) {
        matmul_quantized(s->logits, x, &w->wcls);

        // Gemma3: Apply final logit softcapping if enabled
        if (p->is_gemma3 && p->final_logit_softcapping > 0.0f) {
            float cap = p->final_logit_softcapping;
            for (int i = 0; i < p->vocab_size; i++) {
                s->logits[i] = cap * fast_tanhf(s->logits[i] / cap);
            }
        }
    }
}

// Batched prefill transformer: processes multiple prompt tokens per layer pass,
// reading weight data once and reusing across all batch elements.
// last_logits: this batch ends the prompt, so its last token also goes through
// the last layer, the final norm and the output projection, and its logits are
// left in s->logits (inside the scratch block, in a region the batch no longer
// needs): the prompt's last token does not need a separate pass over the weights.
void HOT_KERNEL transformer_prefill(int* tokens, int start_pos, int batch_size,
                         Config* p, RunState* s, TransformerWeights* w, int last_logits) {
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size = s->head_size;
    int kv_dim = s->kv_dim;
    int q_dim = s->q_dim;
    float eps = p->rms_norm_eps > 0 ? p->rms_norm_eps : 1e-5f;
    float inv_dim = s->inv_dim;
    float inv_head_size = s->inv_head_size;
    int max_dim = s->max_dim;
    int half = head_size / 2;
    int kv_mul = s->kv_mul;
    int head_q8_bytes = s->head_q8_bytes;
    int kv_pos_bytes = s->kv_pos_bytes;
    size_t head_seq_bytes = s->head_seq_bytes;
    float attn_scale = s->attn_scale;

    float* bx  = s->batch_x;
    float* bxb = s->batch_xb;
    float* bxb2 = s->batch_xb2;
    float* bq  = s->batch_q;
    float* bk  = s->batch_k;
    float* bv  = s->batch_v;
    float* bhb = s->batch_hb;
    float* bhb2 = s->batch_hb2;
    block_q8_0* bq8 = s->batch_q8;
    int q8_stride = s->batch_q8_stride;

    rope_fill(s, start_pos + batch_size);

    // Embed all tokens in batch
    for (int b = 0; b < batch_size; b++) {
        int tok = tokens[start_pos + b];
        const char* emb_row = (const char*)w->token_embedding_data + tok * w->token_embedding_row_size;
        dequantize_row(bx + b * dim, emb_row, dim, w->token_embedding_type);
    }

    // Forward all layers
    for (int l = 0; l < p->n_layers; l++) {
        // Prefill tokens only feed later positions through the KV cache, so the
        // last layer needs nothing beyond K and V: Q, attention, wo and the FFN
        // would only produce a hidden state that nobody reads (unless the
        // logits of the last token are wanted).
        int kv_only = (l == p->n_layers - 1) && !last_logits;

        // Batch rmsnorm
        if (p->is_gemma3 && l == 0) {
            for (int b = 0; b < batch_size; b++) {
                rmsnorm_fused_scale(bxb + b * max_dim, bx + b * dim,
                    w->rms_att_weight, dim, inv_dim, eps, s->embed_scale);
            }
        } else {
            for (int b = 0; b < batch_size; b++) {
                rmsnorm(bxb + b * max_dim, bx + b * dim,
                    w->rms_att_weight + l * dim, dim, inv_dim, eps);
            }
        }

        // Batch QKV matmuls - read weights once, compute for all batch elements
        if (!kv_only) {
            matmul_quantized_batch(bq, bxb, &w->wq[l], batch_size, max_dim, q_dim, bq8, q8_stride);
        }
        matmul_quantized_batch(bk, bxb, &w->wk[l], batch_size, max_dim, kv_dim, bq8, q8_stride);
        matmul_quantized_batch(bv, bxb, &w->wv[l], batch_size, max_dim, kv_dim, bq8, q8_stride);

        if (last_logits) {
            // transformer() quantizes xb once and multiplies Q, K and V with the
            // integer kernels whenever wq is a block-32 format, a Q8_0 wk/wv
            // included; the batch dispatches every matrix on its own type. The
            // last token takes that path for the matrices that differ, so its KV
            // entries and its logits match transformer()'s bit for bit.
            int bl = batch_size - 1;
            if (w->wq[l].q8_func && q8_buf && !w->wq[l].deq_func) {
                int q8_k = get_unpack_b32_func(w->wk[l].type, &(int){0}) == NULL;
                int q8_v = get_unpack_b32_func(w->wv[l].type, &(int){0}) == NULL;
                if (q8_k || q8_v) {
                    quantize_row_q8_0(bxb + bl * max_dim, q8_buf, w->wq[l].cols);
                    if (q8_k) matmul_quantized_preq8(bk + bl * kv_dim, &w->wk[l]);
                    if (q8_v) matmul_quantized_preq8(bv + bl * kv_dim, &w->wv[l]);
                }
            }
        }

        // Per-token: QK norms, RoPE, KV cache write, attention
        int is_swa_layer = (p->swa_pattern > 0) && (l % p->swa_pattern < p->swa_pattern - 1);
        size_t loff = (size_t)l * s->kv_cache_layer_size;

        for (int b = 0; b < batch_size; b++) {
            int pos = start_pos + b;
            float* q_arr = bq + b * q_dim;
            float* k_arr = bk + b * kv_dim;
            float* v_arr = bv + b * kv_dim;
            float* xb_arr = bxb + b * max_dim;

            // Gemma3: per-head Q/K normalization
            if (p->is_gemma3 && w->attn_q_norm && w->attn_k_norm) {
                if (!kv_only) {
                    rmsnorm_per_head(q_arr, q_arr, w->attn_q_norm + l * head_size,
                        p->n_heads, head_size, inv_head_size, eps);
                }
                rmsnorm_per_head(k_arr, k_arr, w->attn_k_norm + l * head_size,
                    p->n_kv_heads, head_size, inv_head_size, eps);
            }

            // RoPE with fused attnScale on Q
            int rope_base = pos * half;
            float* rope_cos = s->rope_cos_layer[l] + rope_base;
            float* rope_sin = s->rope_sin_layer[l] + rope_base;

            if (p->is_gemma3) {
                // Gemma NEOX RoPE: pairs (i, i+half)
                for (int h = 0; h < (kv_only ? 0 : p->n_heads); h++) {
                    float* q_head = q_arr + h * head_size;
                    for (int i = 0; i < half; i++) {
                        float fcr = rope_cos[i];
                        float fci = rope_sin[i];
                        float v0 = q_head[i];
                        float v1 = q_head[i + half];
                        q_head[i]        = (v0 * fcr - v1 * fci) * attn_scale;
                        q_head[i + half] = (v0 * fci + v1 * fcr) * attn_scale;
                    }
                }
                for (int h = 0; h < p->n_kv_heads; h++) {
                    float* k_head = k_arr + h * head_size;
                    for (int i = 0; i < half; i++) {
                        float fcr = rope_cos[i];
                        float fci = rope_sin[i];
                        float v0 = k_head[i];
                        float v1 = k_head[i + half];
                        k_head[i]        = v0 * fcr - v1 * fci;
                        k_head[i + half] = v0 * fci + v1 * fcr;
                    }
                }
            } else {
                // Llama RoPE: consecutive pairs (i, i+1)
                for (int i = 0; i < q_dim; i += 2) {
                    int head_dim_idx = (i % head_size) / 2;
                    float fcr = rope_cos[head_dim_idx];
                    float fci = rope_sin[head_dim_idx];
                    float v0 = q_arr[i];
                    float v1 = q_arr[i + 1];
                    q_arr[i]     = (v0 * fcr - v1 * fci) * attn_scale;
                    q_arr[i + 1] = (v0 * fci + v1 * fcr) * attn_scale;
                    if (i < kv_dim) {
                        float k0 = k_arr[i];
                        float k1 = k_arr[i + 1];
                        k_arr[i]     = k0 * fcr - k1 * fci;
                        k_arr[i + 1] = k0 * fci + k1 * fcr;
                    }
                }
            }

            // Per-head KV cache write
            for (int kh = 0; kh < p->n_kv_heads; kh++) {
                size_t cache_offset = loff + kh * head_seq_bytes + (size_t)pos * kv_pos_bytes;
                quantize_to_q8_0_cache(k_arr + kh * head_size, s->key_cache + cache_offset, head_size);
                quantize_to_q8_0_cache(v_arr + kh * head_size, s->value_cache + cache_offset, head_size);
            }

            if (kv_only) {
                continue;
            }

            // Quantize all Q heads to Q8_0
            quantize_to_q8_0_cache(q_arr, s->qQ8, q_dim);

            memset(xb_arr, 0, q_dim * sizeof(float));

            // SWA start position
            int start_t = 0;
            if (p->is_gemma3 && is_swa_layer && p->swa_window > 0) {
                start_t = pos - p->swa_window + 1;
                if (start_t < 0) start_t = 0;
            }
            int att_size = pos - start_t + 1;

            // GQA-batched attention with Q8 scoring
            for (int kvH = 0; kvH < p->n_kv_heads; kvH++) {
                size_t kBase = loff + kvH * head_seq_bytes;

                // Score all Q heads in this GQA group against all K positions
                for (int t = start_t; t <= pos; t++) {
                    size_t kOff = kBase + (size_t)t * kv_pos_bytes;
                    const uint8_t* kQ8 = s->key_cache + kOff;
                    const int8_t* kI8 = (const int8_t*)kQ8;
                    for (int mh = 0; mh < kv_mul; mh++) {
                        int h = kvH * kv_mul + mh;
                        int qOff = h * head_q8_bytes;
                        s->att[s->head_att_offsets[h] + t - start_t] =
                            dot_q8_0_q8_0_cache(s->qQ8 + qOff, s->qQ8i8 + qOff,
                                kQ8, kI8, head_size);
                    }
                }

                // Softmax + value accumulation per Q head
                for (int mh = 0; mh < kv_mul; mh++) {
                    int h = kvH * kv_mul + mh;
                    float* att = s->att + s->head_att_offsets[h];
                    softmax(att, att_size);

                    float* xb = xb_arr + s->head_q_offsets[h];
                    for (int t = start_t; t <= pos; t++) {
                        size_t vOff = kBase + (size_t)t * kv_pos_bytes;
                        accum_q8_0_cache(xb, s->value_cache + vOff, att[t - start_t], head_size);
                    }
                }
            }
        }

        if (kv_only) {
            break;
        }

        // Batch wo matmul
        matmul_quantized_batch(bxb2, bxb, &w->wo[l], batch_size, max_dim, dim, bq8, q8_stride);

        // Gemma3: post-attention norm
        if (p->is_gemma3 && w->attn_post_norm) {
            for (int b = 0; b < batch_size; b++) {
                rmsnorm(bxb2 + b * dim, bxb2 + b * dim, w->attn_post_norm + l * dim, dim, inv_dim, eps);
            }
        }

        // Batch residual add
        for (int b = 0; b < batch_size; b++) {
            accum(bx + b * dim, bxb2 + b * dim, dim);
        }

        // Batch FFN rmsnorm
        for (int b = 0; b < batch_size; b++) {
            rmsnorm(bxb + b * max_dim, bx + b * dim, w->rms_ffn_weight + l * dim, dim, inv_dim, eps);
        }

        // Batch FFN gate and up matmuls
        matmul_quantized_batch(bhb, bxb, &w->w1[l], batch_size, max_dim, hidden_dim, bq8, q8_stride);
        matmul_quantized_batch(bhb2, bxb, &w->w3[l], batch_size, max_dim, hidden_dim, bq8, q8_stride);

        if (last_logits && w->w1[l].q8_func && q8_buf && !w->w1[l].deq_func
            && get_unpack_b32_func(w->w3[l].type, &(int){0}) == NULL) {
            // Same for w3 when w1 is block-32 and w3 is not (see the QKV note)
            int bl = batch_size - 1;
            quantize_row_q8_0(bxb + bl * max_dim, q8_buf, w->w1[l].cols);
            matmul_quantized_preq8(bhb2 + bl * hidden_dim, &w->w3[l]);
        }

        // Per-token activation
        if (p->is_gemma3) {
            // GeGLU: gelu(gate) * up
            for (int b = 0; b < batch_size; b++) {
                float* hb = bhb + b * hidden_dim;
                float* hb2 = bhb2 + b * hidden_dim;
                for (int i = 0; i < hidden_dim; i++) {
                    float x = hb[i];
                    float gelu_val = 0.5f * x * (1.0f + fast_tanhf(x * (0.7978845608f + 0.035677408137f * x * x)));
                    hb[i] = gelu_val * hb2[i];
                }
            }
        } else {
            // SwiGLU: silu(gate) * up
            for (int b = 0; b < batch_size; b++) {
                float* hb = bhb + b * hidden_dim;
                float* hb2 = bhb2 + b * hidden_dim;
                for (int i = 0; i < hidden_dim; i++) {
                    float val = hb[i];
                    val = 0.5f * val * (1.0f + fast_tanhf(0.5f * val));
                    hb[i] = val * hb2[i];
                }
            }
        }

        // Batch FFN down matmul
        matmul_quantized_batch(bxb, bhb, &w->w2[l], batch_size, hidden_dim, max_dim, bq8, q8_stride);

        // Gemma3: post-FFN norm
        if (p->is_gemma3 && w->ffn_post_norm) {
            for (int b = 0; b < batch_size; b++) {
                rmsnorm(bxb + b * max_dim, bxb + b * max_dim, w->ffn_post_norm + l * dim, dim, inv_dim, eps);
            }
        }

        // Batch FFN residual add
        for (int b = 0; b < batch_size; b++) {
            accum(bx + b * dim, bxb + b * max_dim, dim);
        }
    }
    if (!last_logits) {
        return;  // prefill only fills the KV cache
    }

    // Logits of the last token: final norm and output projection. They go to
    // the part of the scratch block past the batch buffers when it is big
    // enough (the tokenizer's tables used it, nothing does now), else to the
    // hb/hb2 buffers, whose contents are dead by now; main() picked which.
    int bl = batch_size - 1;
    float* x_last = bx + bl * dim;
    float* xb_last = bxb + bl * max_dim;
    rmsnorm(xb_last, x_last, w->rms_final_weight, dim, inv_dim, eps);
    matmul_quantized(s->logits, xb_last, &w->wcls);
    if (p->is_gemma3 && p->final_logit_softcapping > 0.0f) {
        float cap = p->final_logit_softcapping;
        for (int i = 0; i < p->vocab_size; i++) {
            s->logits[i] = cap * fast_tanhf(s->logits[i] / cap);
        }
    }
}

// ----------------------------------------------------------------------------
// Tokenizer for GGUF models (tiktoken-compatible)

// Special token IDs
#define LLAMA3_BOS_TOKEN 128000        // <|begin_of_text|>
#define LLAMA3_EOS_TOKEN 128001        // <|end_of_text|>
#define LLAMA3_START_HEADER 128006     // <|start_header_id|>
#define LLAMA3_END_HEADER 128007       // <|end_header_id|>
#define LLAMA3_EOT 128009              // <|eot_id|>

typedef struct {
    char* vocab_data;          // token strings back to back, each NUL-terminated
    uint32_t* vocab_offsets;   // (vocab_size + 1) start of every token in vocab_data
    int vocab_size;
    int bos_token;
    int eos_token;
    // Special tokens
    int start_header_token;
    int end_header_token;
    int eot_token;
    int end_tokens[2];  // other tokens that end a reply, or -1
    // Capacity of the prompt token buffer: tokens past it are counted, not
    // stored (the count tells main() that the prompt does not fit the context)
    int prompt_capacity;
} Tokenizer;

Tokenizer tokenizer;

// Token string / byte length by id
static inline const char* vocab_token(int id) {
    return tokenizer.vocab_data + tokenizer.vocab_offsets[id];
}

static inline int vocab_token_len(int id) {
    return (int)(tokenizer.vocab_offsets[id + 1] - tokenizer.vocab_offsets[id]) - 1;
}

// Decode token string to printable text
// Handles both tiktoken (BPE) and SentencePiece formats:
// Decodes token strings to printable text
// - tiktoken (Llama): uses OpenAI's bytes_to_unicode() mapping
// - SentencePiece (Gemma): ▁ (U+2581) -> space, rest is already UTF-8
// Returns a newly allocated string that must be freed by caller

// Build the tiktoken unicode-to-byte mapping table
// This is the inverse of OpenAI's bytes_to_unicode() function
static int tiktoken_initialized = 0;
static int tiktoken_map[512];  // Maps unicode codepoint -> byte value (-1 if not mapped)

void init_tiktoken_decode_map(void) {
    if (tiktoken_initialized) return;

    for (int i = 0; i < 512; i++) tiktoken_map[i] = -1;

    // OpenAI's bytes_to_unicode() mapping:
    // - Bytes 33-126 (! to ~) map to themselves
    // - Bytes 161-172 (¡ to ¬) map to themselves
    // - Bytes 174-255 (® to ÿ) map to themselves
    // - All other bytes (0-32, 127-160, 173) map to 256, 257, 258, ...
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            tiktoken_map[b] = b;
        } else {
            tiktoken_map[256 + n] = b;
            n++;
        }
    }

    tiktoken_initialized = 1;
}

// Forward declaration
extern int use_sentencepiece;

// Decode SentencePiece token: just replace ▁ with space
char* decode_sentencepiece(const char* str) {
    if (!str) return NULL;

    size_t len = strlen(str);
    char* result = malloc(len + 1);
    if (!result) return NULL;

    // Byte tokens (<0xNN>): the byte itself, a character is several of them
    if (len == 6 && strncmp(str, "<0x", 3) == 0) {
        result[0] = (char)strtol(str + 3, NULL, 16);
        result[1] = '\0';
        return result;
    }

    int out_idx = 0;
    const unsigned char* ptr = (const unsigned char*)str;

    while (*ptr) {
        // Check for ▁ (U+2581) which is 0xE2 0x96 0x81 in UTF-8
        if (ptr[0] == 0xE2 && ptr[1] == 0x96 && ptr[2] == 0x81) {
            result[out_idx++] = ' ';
            ptr += 3;
        } else {
            result[out_idx++] = *ptr;
            ptr++;
        }
    }

    result[out_idx] = '\0';
    return result;
}

// Decode tiktoken token: convert OpenAI's byte-to-unicode mapping back to bytes
char* decode_tiktoken_internal(const char* tiktoken_str) {
    if (!tiktoken_str) return NULL;

    init_tiktoken_decode_map();

    size_t len = strlen(tiktoken_str);
    char* result = malloc(len * 4 + 1);  // Enough for UTF-8 expansion
    if (!result) return NULL;

    int out_idx = 0;
    const unsigned char* ptr = (const unsigned char*)tiktoken_str;

    while (*ptr) {
        int codepoint;
        int char_len;

        // Decode UTF-8 to get codepoint
        if ((*ptr & 0x80) == 0) {
            codepoint = *ptr;
            char_len = 1;
        } else if ((*ptr & 0xE0) == 0xC0 && (ptr[1] & 0xC0) == 0x80) {
            codepoint = (*ptr & 0x1F) << 6;
            codepoint |= (ptr[1] & 0x3F);
            char_len = 2;
        } else if ((*ptr & 0xF0) == 0xE0 && (ptr[1] & 0xC0) == 0x80 && (ptr[2] & 0xC0) == 0x80) {
            codepoint = (*ptr & 0x0F) << 12;
            codepoint |= (ptr[1] & 0x3F) << 6;
            codepoint |= (ptr[2] & 0x3F);
            char_len = 3;
        } else if ((*ptr & 0xF8) == 0xF0 && (ptr[1] & 0xC0) == 0x80 && (ptr[2] & 0xC0) == 0x80 && (ptr[3] & 0xC0) == 0x80) {
            codepoint = (*ptr & 0x07) << 18;
            codepoint |= (ptr[1] & 0x3F) << 12;
            codepoint |= (ptr[2] & 0x3F) << 6;
            codepoint |= (ptr[3] & 0x3F);
            char_len = 4;
        } else {
            // Invalid UTF-8, skip byte
            ptr++;
            continue;
        }

        // Look up in tiktoken map
        if (codepoint < 512 && tiktoken_map[codepoint] >= 0) {
            result[out_idx++] = (char)tiktoken_map[codepoint];
        } else {
            // Unknown codepoint - encode as UTF-8
            if (codepoint < 0x80) {
                result[out_idx++] = (char)codepoint;
            } else if (codepoint < 0x800) {
                result[out_idx++] = (char)(0xC0 | (codepoint >> 6));
                result[out_idx++] = (char)(0x80 | (codepoint & 0x3F));
            } else if (codepoint < 0x10000) {
                result[out_idx++] = (char)(0xE0 | (codepoint >> 12));
                result[out_idx++] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
                result[out_idx++] = (char)(0x80 | (codepoint & 0x3F));
            } else {
                result[out_idx++] = (char)(0xF0 | (codepoint >> 18));
                result[out_idx++] = (char)(0x80 | ((codepoint >> 12) & 0x3F));
                result[out_idx++] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
                result[out_idx++] = (char)(0x80 | (codepoint & 0x3F));
            }
        }

        ptr += char_len;
    }

    result[out_idx] = '\0';
    return result;
}

// Main decode function - dispatches based on tokenizer type
char* decode_tiktoken(const char* str) {
    if (use_sentencepiece) {
        return decode_sentencepiece(str);
    } else {
        return decode_tiktoken_internal(str);
    }
}

// Build tiktoken byte-to-unicode mapping (OpenAI's bytes_to_unicode)
static int tiktoken_encode_initialized = 0;
static int tiktoken_byte_to_unicode[256];  // Maps byte value -> unicode codepoint

void init_tiktoken_encode_map(void) {
    if (tiktoken_encode_initialized) return;

    // OpenAI's bytes_to_unicode() mapping:
    // - Bytes 33-126 (! to ~) map to themselves
    // - Bytes 161-172 (¡ to ¬) map to themselves
    // - Bytes 174-255 (® to ÿ) map to themselves
    // - All other bytes (0-32, 127-160, 173) map to 256, 257, 258, ...
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            tiktoken_byte_to_unicode[b] = b;
        } else {
            tiktoken_byte_to_unicode[b] = 256 + n;
            n++;
        }
    }

    tiktoken_encode_initialized = 1;
}

// Helper to write a unicode codepoint as UTF-8
static int write_utf8(char* out, int codepoint) {
    if (codepoint < 0x80) {
        out[0] = (char)codepoint;
        return 1;
    } else if (codepoint < 0x800) {
        out[0] = (char)(0xC0 | (codepoint >> 6));
        out[1] = (char)(0x80 | (codepoint & 0x3F));
        return 2;
    } else if (codepoint < 0x10000) {
        out[0] = (char)(0xE0 | (codepoint >> 12));
        out[1] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
        out[2] = (char)(0x80 | (codepoint & 0x3F));
        return 3;
    } else {
        out[0] = (char)(0xF0 | (codepoint >> 18));
        out[1] = (char)(0x80 | ((codepoint >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
        out[3] = (char)(0x80 | (codepoint & 0x3F));
        return 4;
    }
}

// Ranges of the letters and the digits in the Llama rule (\p{L} and \p{N}), the
// same ones as the JavaScript engine
static const uint16_t token_letters[][2] = {
    {0x0041, 0x005a}, {0x0061, 0x007a}, {0x00aa, 0x00aa}, {0x00b5, 0x00b5}, {0x00ba, 0x00ba},
    {0x00c0, 0x00d6}, {0x00d8, 0x00f6}, {0x00f8, 0x02c1}, {0x02c6, 0x02d1}, {0x02e0, 0x02e4},
    {0x02ec, 0x02ec}, {0x02ee, 0x02ee}, {0x0370, 0x0374}, {0x0376, 0x037d}, {0x037f, 0x037f},
    {0x0386, 0x0386}, {0x0388, 0x03f5}, {0x03f7, 0x0481}, {0x048a, 0x0559}, {0x0560, 0x0588},
    {0x05d0, 0x05f2}, {0x0620, 0x064a}, {0x066e, 0x066f}, {0x0671, 0x06d3}, {0x06d5, 0x06d5},
    {0x06e5, 0x06e6}, {0x06ee, 0x06ef}, {0x06fa, 0x06fc}, {0x06ff, 0x06ff}, {0x0710, 0x0710},
    {0x0712, 0x072f}, {0x074d, 0x07a5}, {0x07b1, 0x07b1}, {0x07ca, 0x07ea}, {0x07f4, 0x07f5},
    {0x07fa, 0x07fa}, {0x0800, 0x0815}, {0x081a, 0x081a}, {0x0824, 0x0824}, {0x0828, 0x0828},
    {0x0840, 0x0858}, {0x0860, 0x0887}, {0x0889, 0x088e}, {0x08a0, 0x08c9}, {0x0904, 0x0939},
    {0x093d, 0x093d}, {0x0950, 0x0950}, {0x0958, 0x0961}, {0x0971, 0x0980}, {0x0985, 0x09b9},
    {0x09bd, 0x09bd}, {0x09ce, 0x09ce}, {0x09dc, 0x09e1}, {0x09f0, 0x09f1}, {0x09fc, 0x09fc},
    {0x0a05, 0x0a39}, {0x0a59, 0x0a5e}, {0x0a72, 0x0a74}, {0x0a85, 0x0ab9}, {0x0abd, 0x0abd},
    {0x0ad0, 0x0ae1}, {0x0af9, 0x0af9}, {0x0b05, 0x0b39}, {0x0b3d, 0x0b3d}, {0x0b5c, 0x0b61},
    {0x0b71, 0x0b71}, {0x0b83, 0x0bb9}, {0x0bd0, 0x0bd0}, {0x0c05, 0x0c39}, {0x0c3d, 0x0c3d},
    {0x0c58, 0x0c61}, {0x0c80, 0x0c80}, {0x0c85, 0x0cb9}, {0x0cbd, 0x0cbd}, {0x0cdd, 0x0ce1},
    {0x0cf1, 0x0cf2}, {0x0d04, 0x0d3a}, {0x0d3d, 0x0d3d}, {0x0d4e, 0x0d4e}, {0x0d54, 0x0d56},
    {0x0d5f, 0x0d61}, {0x0d7a, 0x0d7f}, {0x0d85, 0x0dc6}, {0x0e01, 0x0e30}, {0x0e32, 0x0e33},
    {0x0e40, 0x0e46}, {0x0e81, 0x0eb0}, {0x0eb2, 0x0eb3}, {0x0ebd, 0x0ec6}, {0x0edc, 0x0f00},
    {0x0f40, 0x0f6c}, {0x0f88, 0x0f8c}, {0x1000, 0x102a}, {0x103f, 0x103f}, {0x1050, 0x1055},
    {0x105a, 0x105d}, {0x1061, 0x1061}, {0x1065, 0x1066}, {0x106e, 0x1070}, {0x1075, 0x1081},
    {0x108e, 0x108e}, {0x10a0, 0x10fa}, {0x10fc, 0x135a}, {0x1380, 0x138f}, {0x13a0, 0x13fd},
    {0x1401, 0x166c}, {0x166f, 0x167f}, {0x1681, 0x169a}, {0x16a0, 0x16ea}, {0x16f1, 0x1711},
    {0x171f, 0x1731}, {0x1740, 0x1751}, {0x1760, 0x1770}, {0x1780, 0x17b3}, {0x17d7, 0x17d7},
    {0x17dc, 0x17dc}, {0x1820, 0x1884}, {0x1887, 0x18a8}, {0x18aa, 0x191e}, {0x1950, 0x19c9},
    {0x1a00, 0x1a16}, {0x1a20, 0x1a54}, {0x1aa7, 0x1aa7}, {0x1b05, 0x1b33}, {0x1b45, 0x1b4c},
    {0x1b83, 0x1ba0}, {0x1bae, 0x1baf}, {0x1bba, 0x1be5}, {0x1c00, 0x1c23}, {0x1c4d, 0x1c4f},
    {0x1c5a, 0x1c7d}, {0x1c80, 0x1cbf}, {0x1ce9, 0x1cec}, {0x1cee, 0x1cf3}, {0x1cf5, 0x1cf6},
    {0x1cfa, 0x1dbf}, {0x1e00, 0x1fbc}, {0x1fbe, 0x1fbe}, {0x1fc2, 0x1fcc}, {0x1fd0, 0x1fdb},
    {0x1fe0, 0x1fec}, {0x1ff2, 0x1ffc}, {0x2071, 0x2071}, {0x207f, 0x207f}, {0x2090, 0x209c},
    {0x2102, 0x2102}, {0x2107, 0x2107}, {0x210a, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211d},
    {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212a, 0x212d}, {0x212f, 0x2139},
    {0x213c, 0x213f}, {0x2145, 0x2149}, {0x214e, 0x214e}, {0x2183, 0x2184}, {0x2c00, 0x2ce4},
    {0x2ceb, 0x2cee}, {0x2cf2, 0x2cf3}, {0x2d00, 0x2d6f}, {0x2d80, 0x2dde}, {0x2e2f, 0x2e2f},
    {0x3005, 0x3006}, {0x3031, 0x3035}, {0x303b, 0x303c}, {0x3041, 0x3096}, {0x309d, 0x309f},
    {0x30a1, 0x30fa}, {0x30fc, 0x318e}, {0x31a0, 0x31bf}, {0x31f0, 0x31ff}, {0x3400, 0x4dbf},
    {0x4e00, 0xa48c}, {0xa4d0, 0xa4fd}, {0xa500, 0xa60c}, {0xa610, 0xa61f}, {0xa62a, 0xa66e},
    {0xa67f, 0xa69d}, {0xa6a0, 0xa6e5}, {0xa717, 0xa71f}, {0xa722, 0xa788}, {0xa78b, 0xa801},
    {0xa803, 0xa805}, {0xa807, 0xa80a}, {0xa80c, 0xa822}, {0xa840, 0xa873}, {0xa882, 0xa8b3},
    {0xa8f2, 0xa8f7}, {0xa8fb, 0xa8fb}, {0xa8fd, 0xa8fe}, {0xa90a, 0xa925}, {0xa930, 0xa946},
    {0xa960, 0xa97c}, {0xa984, 0xa9b2}, {0xa9cf, 0xa9cf}, {0xa9e0, 0xa9e4}, {0xa9e6, 0xa9ef},
    {0xa9fa, 0xaa28}, {0xaa40, 0xaa42}, {0xaa44, 0xaa4b}, {0xaa60, 0xaa76}, {0xaa7a, 0xaa7a},
    {0xaa7e, 0xaaaf}, {0xaab1, 0xaab1}, {0xaab5, 0xaab6}, {0xaab9, 0xaabd}, {0xaac0, 0xaac0},
    {0xaac2, 0xaadd}, {0xaae0, 0xaaea}, {0xaaf2, 0xaaf4}, {0xab01, 0xab5a}, {0xab5c, 0xab69},
    {0xab70, 0xabe2}, {0xac00, 0xd7fb}, {0xf900, 0xfb1d}, {0xfb1f, 0xfb28}, {0xfb2a, 0xfbb1},
    {0xfbd3, 0xfd3d}, {0xfd50, 0xfdc7}, {0xfdf0, 0xfdfb}, {0xfe70, 0xfefc}, {0xff21, 0xff3a},
    {0xff41, 0xff5a}, {0xff66, 0xffdc}
};
static const uint16_t token_digits[][2] = {
    {0x0030, 0x0039}, {0x00b2, 0x00b3}, {0x00b9, 0x00b9}, {0x00bc, 0x00be}, {0x0660, 0x0669},
    {0x06f0, 0x06f9}, {0x07c0, 0x07c9}, {0x0966, 0x096f}, {0x09e6, 0x09ef}, {0x09f4, 0x09f9},
    {0x0a66, 0x0a6f}, {0x0ae6, 0x0aef}, {0x0b66, 0x0b6f}, {0x0b72, 0x0b77}, {0x0be6, 0x0bf2},
    {0x0c66, 0x0c6f}, {0x0c78, 0x0c7e}, {0x0ce6, 0x0cef}, {0x0d58, 0x0d5e}, {0x0d66, 0x0d78},
    {0x0de6, 0x0def}, {0x0e50, 0x0e59}, {0x0ed0, 0x0ed9}, {0x0f20, 0x0f33}, {0x1040, 0x1049},
    {0x1090, 0x1099}, {0x1369, 0x137c}, {0x16ee, 0x16f0}, {0x17e0, 0x17f9}, {0x1810, 0x1819},
    {0x1946, 0x194f}, {0x19d0, 0x19da}, {0x1a80, 0x1a99}, {0x1b50, 0x1b59}, {0x1bb0, 0x1bb9},
    {0x1c40, 0x1c49}, {0x1c50, 0x1c59}, {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089},
    {0x2150, 0x2182}, {0x2185, 0x2189}, {0x2460, 0x249b}, {0x24ea, 0x24ff}, {0x2776, 0x2793},
    {0x2cfd, 0x2cfd}, {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303a}, {0x3192, 0x3195},
    {0x3220, 0x3229}, {0x3248, 0x324f}, {0x3251, 0x325f}, {0x3280, 0x3289}, {0x32b1, 0x32bf},
    {0xa620, 0xa629}, {0xa6e6, 0xa6ef}, {0xa830, 0xa835}, {0xa8d0, 0xa8d9}, {0xa900, 0xa909},
    {0xa9d0, 0xa9d9}, {0xa9f0, 0xa9f9}, {0xaa50, 0xaa59}, {0xabf0, 0xabf9}, {0xff10, 0xff19}
};

// Whether c is in one of the n ranges (in order)
static int in_ranges(const uint16_t ranges[][2], int n, uint32_t c) {
    int from = 0;
    while (from < n) {
        int middle = (from + n) / 2;
        if (c > ranges[middle][1]) from = middle + 1;
        else if (c < ranges[middle][0]) n = middle;
        else return 1;
    }
    return 0;
}

enum { CHAR_END, CHAR_OTHER, CHAR_LETTER, CHAR_DIGIT, CHAR_SPACE };

// Kind of the UTF-8 character at s, and its length in bytes
static int char_kind(const unsigned char* s, int* len) {
    uint32_t c = s[0];
    int n = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
    if (n > 1) c &= 0x7f >> n;
    for (int k = 1; k < n; k++) {
        if ((s[k] & 0xc0) != 0x80) { n = k; break; }
        c = (c << 6) | (s[k] & 0x3f);
    }
    *len = n;
    if (c == 0) return CHAR_END;
    if (in_ranges(token_digits, sizeof(token_digits) / sizeof(token_digits[0]), c)) return CHAR_DIGIT;
    if (c == ' ' || (c >= 9 && c <= 13) || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
        c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000 || c == 0xfeff) return CHAR_SPACE;
    // The last ones are mathematical and Chinese letters
    if (in_ranges(token_letters, sizeof(token_letters) / sizeof(token_letters[0]), c) ||
        (c >= 0x1d400 && c <= 0x1d7ff) || (c >= 0x20000 && c <= 0x323ff)) return CHAR_LETTER;
    return CHAR_OTHER;
}

// Bytes of the run of characters of one kind at s (up to max characters)
static size_t char_run(const unsigned char* s, int kind, int max) {
    size_t n = 0;
    int len;
    while (max-- > 0 && char_kind(s + n, &len) == kind) n += len;
    return n;
}

// Remove the spaces and line breaks around a message, as the chat templates do
static void trim_text(char* s) {
    size_t n = strlen(s);
    size_t start = char_run((const unsigned char*)s, CHAR_SPACE, INT_MAX);
    int len;
    while (n > start) {
        size_t k = n - 1;
        while (k > start && ((unsigned char)s[k] & 0xc0) == 0x80) k--;
        if (char_kind((const unsigned char*)s + k, &len) != CHAR_SPACE) break;
        n = k;
    }
    if (s[n]) s[n] = '\0';
    if (start) memmove(s, s + start, n - start + 1);
}

// Bytes of the first word of s with the rule of Llama 3: contractions, letters
// with one character before them, up to 3 digits, symbols, spaces
static size_t llama_word(const unsigned char* s) {
    int len;
    int kind = char_kind(s, &len);
    if (s[0] == '\'' && s[1]) {
        int a = s[1] | 32, b = s[2] | 32;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    if (kind == CHAR_DIGIT) return char_run(s, CHAR_DIGIT, 3);
    size_t start = kind == CHAR_LETTER || s[0] == '\r' || s[0] == '\n' ? 0 : len;
    size_t n = char_run(s + start, CHAR_LETTER, INT_MAX);
    if (n > 0) return start + n;
    start = s[0] == ' ';
    n = char_run(s + start, CHAR_OTHER, INT_MAX);
    if (n > 0) {
        n += start;
        while (s[n] == '\r' || s[n] == '\n') n++;
        return n;
    }
    // Spaces: up to the last newline, else all but the one before the next word
    n = char_run(s, CHAR_SPACE, INT_MAX);
    for (size_t k = n; k > 0; k--) {
        if (s[k - 1] == '\r' || s[k - 1] == '\n') return k;
    }
    if (s[n] && n > (size_t)len) {
        do n--; while ((s[n] & 0xc0) == 0x80);
    }
    return n;
}

// Bytes of the Gemma token at s that is never split, or 0: a run of newlines,
// tabs or spaces, or one of these tags
static size_t gemma_whole(const unsigned char* s) {
    static const char* tags[] = {
        "table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "h1", "h2", "h3", "h4", "h5", "h6",
        "blockquote", "strong", "em", "b", "i", "u", "s", "sub", "sup", "code", "a", "html", "body", "img",
        "span", "bbox", "ul", "li", "div", "iframe", "footer"
    };
    if (s[0] == '\n' || s[0] == '\t' || (s[0] == ' ' && s[1] == ' ')) {
        size_t n = 1;
        while (n < 31 && s[n] == s[0]) n++;
        return n;
    }
    if (s[0] == '<') {
        size_t start = s[1] == '/' ? 2 : 1;
        for (size_t i = 0; i < sizeof(tags) / sizeof(tags[0]); i++) {
            size_t len = strlen(tags[i]);
            if (strncmp((const char*)s + start, tags[i], len) == 0 && s[start + len] == '>') return start + len + 1;
        }
    }
    return 0;
}

// Give the whole pages inside [from, to) back to the system while the program runs:
// they are replaced with untouched ones, so the block they belong to stays valid.
// Nothing in them can be read again. On Windows they are kept until the end
static void release_pages(void* from, void* to) {
#if defined _WIN32
    (void)from; (void)to;
#else
    uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t first = ((uintptr_t)from + page - 1) / page * page;
    uintptr_t last = (uintptr_t)to / page * page;
    if (first < last) {
        mmap((void*)first, last - first, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    }
#endif
}

// Release what no position from `pos` on reads: the RoPE rows of the positions before
// it and, in the sliding window layers, the K and V that left the window
static void release_past(RunState* s, Config* p, int pos) {
    size_t rope_used = (size_t)pos * (s->head_size / 2);
    release_pages(s->rope_cos_all, s->rope_cos_all + rope_used);
    release_pages(s->rope_sin_all, s->rope_sin_all + rope_used);
    if (!p->is_gemma3) return;
    release_pages(s->rope_cos_swa_all, s->rope_cos_swa_all + rope_used);
    release_pages(s->rope_sin_swa_all, s->rope_sin_swa_all + rope_used);
    int start_t = pos - p->swa_window + 1;
    if (p->swa_pattern <= 0 || p->swa_window <= 0 || start_t <= 0) return;
    for (int i = 0; i < p->n_layers * p->n_kv_heads; i++) {
        if (i / p->n_kv_heads % p->swa_pattern == p->swa_pattern - 1) continue;
        uint8_t* head = s->key_cache + i * s->head_seq_bytes;
        release_pages(head, head + (size_t)start_t * s->kv_pos_bytes);
    }
}

// Tokenizer lookup: chained hash table over the bytes of every non-empty token
// (head[hash & mask] = highest id of the chain, next[id] = the next lower one,
// -1 ends it). Built in the scratch block on the first bpe_append() and dropped
// by free_vocab_hash() once the prompt is tokenized.
static int32_t* vocab_hash_head = NULL;
static int32_t* vocab_hash_next = NULL;
static uint32_t vocab_hash_mask = 0;

// Bytes of the lookup table: a power-of-two bucket count with about 4 tokens per
// chain
static size_t vocab_hash_size(uint32_t* buckets_out) {
    uint32_t buckets = 256;
    while (buckets * 4 < (uint32_t)tokenizer.vocab_size) buckets <<= 1;
    if (buckets_out) *buckets_out = buckets;
    return ((size_t)buckets + tokenizer.vocab_size) * sizeof(int32_t);
}

static void build_vocab_hash(void) {
    if (vocab_hash_head) return;
    int vocab_size = tokenizer.vocab_size;
    uint32_t buckets;
    size_t size = vocab_hash_size(&buckets);
    if (!run_scratch || run_scratch_size < size) {
        fprintf(stderr, "Tokenizer lookup table does not fit the scratch block\n");
        exit(1);
    }

    int32_t* head = (int32_t*)run_scratch;
    int32_t* next = head + buckets;
    uint32_t mask = buckets - 1;
    for (uint32_t b = 0; b < buckets; b++) head[b] = -1;

    for (int i = 0; i < vocab_size; i++) {
        const unsigned char* s = (const unsigned char*)vocab_token(i);
        int len = vocab_token_len(i);
        if (len > 0) {
            uint32_t h = 0;
            for (int k = 0; k < len; k++) h = h * 31 + s[k];
            next[i] = head[h & mask];
            head[h & mask] = i;
        }
    }

    vocab_hash_head = head;
    vocab_hash_next = next;
    vocab_hash_mask = mask;
}

// The scratch block goes to the next phase
static void free_vocab_hash(void) {
    vocab_hash_head = NULL;
    vocab_hash_next = NULL;
    // From here on only the generated tokens are looked up, one per step: keep
    // the start of one token of every VOCAB_STRIDE (see generated_token())
    int n = (tokenizer.vocab_size + VOCAB_STRIDE - 1) / VOCAB_STRIDE;
    for (int i = 0; i < n; i++) tokenizer.vocab_offsets[i] = tokenizer.vocab_offsets[i * VOCAB_STRIDE];
    release_pages(tokenizer.vocab_offsets + n, tokenizer.vocab_offsets + tokenizer.vocab_size + 1);
}

// Token string by id once free_vocab_hash() has reduced the offsets
static const char* generated_token(int id) {
    const char* s = tokenizer.vocab_data + tokenizer.vocab_offsets[id / VOCAB_STRIDE];
    for (int i = id % VOCAB_STRIDE; i > 0; i--) s += strlen(s) + 1;
    return s;
}

// Token whose bytes are text[0 .. len), or -1
static int vocab_find(const unsigned char* text, int len) {
    uint32_t h = 0;
    for (int k = 0; k < len; k++) h = h * 31 + text[k];
    int32_t id = vocab_hash_head[h & vocab_hash_mask];
    while (id != -1 && (vocab_token_len(id) != len || memcmp(vocab_token(id), text, (size_t)len) != 0)) {
        id = vocab_hash_next[id];
    }
    return id;
}

// Global flag for tokenizer type (0 = tiktoken/BPE, 1 = SentencePiece)
int use_sentencepiece = 0;

int find_special_token(const char* token_str);

// Append a prompt token (only counted past tokenizer.prompt_capacity)
static void push_token(int *tokens, int *n_tokens, int id) {
    if (*n_tokens < tokenizer.prompt_capacity) tokens[*n_tokens] = id;
    (*n_tokens)++;
}

// Tokens of a word: starts with one symbol per character and joins the pair of
// neighbours whose token has the lowest id (both vocabularies are in the order of
// their merges) until no pair is a token. starts, pairs: scratch of len + 1 each
static void encode_word(const unsigned char* bytes, int len, int* starts, int* pairs, int* tokens, int* n_tokens) {
    int n = 0;
    for (int i = 0; i < len; i++) {
        if ((bytes[i] & 0xc0) != 0x80 || i == 0) starts[n++] = i;
    }
    starts[n] = len;
    // Token of symbols i and i + 1
    for (int i = 0; i + 1 < n; i++) pairs[i] = vocab_find(bytes + starts[i], starts[i + 2] - starts[i]);
    for (;;) {
        int best = -1;
        for (int i = 0; i + 1 < n; i++) {
            if (pairs[i] != -1 && (best == -1 || pairs[i] < pairs[best])) best = i;
        }
        if (best == -1) break;
        memmove(starts + best + 1, starts + best + 2, (size_t)(n - best - 1) * sizeof(int));
        memmove(pairs + best, pairs + best + 1, (size_t)(n - best - 2) * sizeof(int));
        n--;
        if (best > 0) pairs[best - 1] = vocab_find(bytes + starts[best - 1], starts[best + 1] - starts[best - 1]);
        if (best + 1 < n) pairs[best] = vocab_find(bytes + starts[best], starts[best + 2] - starts[best]);
    }
    for (int i = 0; i < n; i++) {
        int id = vocab_find(bytes + starts[i], starts[i + 1] - starts[i]);
        if (id != -1) {
            push_token(tokens, n_tokens, id);
        } else {
            // Character out of the Gemma vocabulary: one <0xNN> token per byte
            int byte_token = find_special_token("<0x00>");
            for (int k = starts[i]; k < starts[i + 1] && byte_token != -1; k++) {
                push_token(tokens, n_tokens, byte_token + bytes[k]);
            }
        }
    }
}

// Tokenize text and append its tokens to tokens[*n_tokens...]
void bpe_append(const char *text, int *tokens, int *n_tokens) {
    if (!text || !*text) return;

    // Build the vocabulary lookup table on first use
    build_vocab_hash();
    init_tiktoken_encode_map();

    // A byte of the text is up to 3 bytes in the vocabulary
    size_t max_len = strlen(text) * 3 + 1;
    int* starts = malloc(max_len * (2 * sizeof(int) + 1));
    if (!starts) return;
    int* pairs = starts + max_len;
    unsigned char* bytes = (unsigned char*)(pairs + max_len);

    const unsigned char* s = (const unsigned char*)text;
    while (*s) {
        size_t whole = use_sentencepiece ? gemma_whole(s) : 0;
        size_t n = whole;
        int len = 0;
        if (whole) {
            memcpy(bytes, s, n);
            len = (int)n;
        } else if (use_sentencepiece) {
            // A space and the characters up to the next one; ▁ is the space
            if (s[0] == ' ') {
                len = write_utf8((char*)bytes, 0x2581);
                n = 1;
            }
            while (s[n] && s[n] != ' ' && !gemma_whole(s + n)) bytes[len++] = s[n++];
        } else {
            n = llama_word(s);
            for (size_t k = 0; k < n; k++) len += write_utf8((char*)bytes + len, tiktoken_byte_to_unicode[s[k]]);
        }
        int id = whole || !use_sentencepiece ? vocab_find(bytes, len) : -1;
        if (id != -1) push_token(tokens, n_tokens, id);
        else encode_word(bytes, len, starts, pairs, tokens, n_tokens);
        s += n;
    }

    free(starts);
}

void bpe_encode(const char *text, int *tokens, int *n_tokens) {
    *n_tokens = 0;
    bpe_append(text, tokens, n_tokens);
}

// Initialize tokenizer from GGUF vocabulary
int init_tokenizer_from_gguf(GGUFFile* gguf, Config* p) {
    // Get special tokens from GGUF metadata
    int64_t bos = get_gguf_int(gguf, "tokenizer.ggml.bos_token_id", LLAMA3_BOS_TOKEN);
    int64_t eos = get_gguf_int(gguf, "tokenizer.ggml.eos_token_id", LLAMA3_EOS_TOKEN);
    tokenizer.bos_token = (int)bos;
    tokenizer.eos_token = (int)eos;

    // Set special tokens
    tokenizer.start_header_token = LLAMA3_START_HEADER;
    tokenizer.end_header_token = LLAMA3_END_HEADER;
    tokenizer.eot_token = LLAMA3_EOT;

    // Use vocabulary from GGUF file (taken over, not copied)
    if (gguf->vocab_data && gguf->vocab_size > 0) {
        if (debug_mode) {
            printf("Using vocabulary from GGUF file (%llu tokens)\n", (unsigned long long)gguf->vocab_size);
        }
        tokenizer.vocab_size = (int)gguf->vocab_size;
        tokenizer.vocab_data = gguf->vocab_data;
        tokenizer.vocab_offsets = gguf->vocab_offsets;
        gguf->vocab_data = NULL;
        gguf->vocab_offsets = NULL;

        // Update config vocab_size if GGUF has different size
        if (p->vocab_size != tokenizer.vocab_size) {
            printf("Note: Updating vocab_size from %d to %d based on GGUF\n", p->vocab_size, tokenizer.vocab_size);
            p->vocab_size = tokenizer.vocab_size;
        }

        return 1;
    }

    fprintf(stderr, "No vocabulary found in GGUF file\n");
    return 0;
}

void free_tokenizer(void) {
    free(tokenizer.vocab_data);
    free(tokenizer.vocab_offsets);
}

// ----------------------------------------------------------------------------
// utilities

long time_in_ms() {
#if defined _WIN32
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (long)(counter.QuadPart * 1000 / freq.QuadPart);
#else
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
#endif
}

unsigned long long rng_seed;
unsigned int random_u32() {
    rng_seed ^= rng_seed >> 12;
    rng_seed ^= rng_seed << 25;
    rng_seed ^= rng_seed >> 27;
    return (rng_seed * 0x2545F4914F6CDD1Dull) >> 32;
}

float random_f32() {
    return (random_u32() >> 8) / 16777216.0f;
}

int argmax(float* v, int n) {
    int max_i = 0;
    float max_p = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > max_p) {
            max_i = i;
            max_p = v[i];
        }
    }
    return max_i;
}

// ----------------------------------------------------------------------------
// Chat template encoding

// Gemma3 special token defaults
#define GEMMA3_BOS_TOKEN 2           // <bos>
#define GEMMA3_EOS_TOKEN 1           // <eos>
#define GEMMA3_START_TURN 106        // <start_of_turn>
#define GEMMA3_END_TURN 107          // <end_of_turn>

// Helper to find a special token in vocabulary by its string representation:
// a linear scan of the token strings (a handful of lookups per run).
int find_special_token(const char* token_str) {
    int len = (int)strlen(token_str);
    for (int i = 0; i < tokenizer.vocab_size; i++) {
        if (vocab_token_len(i) == len && memcmp(vocab_token(i), token_str, (size_t)len) == 0) {
            return i;
        }
    }
    return -1;
}

// ----------------------------------------------------------------------------
// Chat history support

typedef struct {
    char* role;
    char* content;
} ChatMessage;

// Parse a JSON-escaped string value starting after the opening quote.
// Handles escape sequences: \", \\, \n, \t, \r, \/, \b, \f
// Returns pointer to character after the closing quote, or NULL on error.
static const char* parse_json_string(const char* p, char** out) {
    int cap = (int)strlen(p) + 1;
    char* buf = (char*)malloc(cap);
    int len = 0;

    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            switch (*p) {
                case '"':  buf[len++] = '"'; break;
                case '\\': buf[len++] = '\\'; break;
                case 'n':  buf[len++] = '\n'; break;
                case 't':  buf[len++] = '\t'; break;
                case 'r':  buf[len++] = '\r'; break;
                case '/':  buf[len++] = '/'; break;
                case 'b':  buf[len++] = '\b'; break;
                case 'f':  buf[len++] = '\f'; break;
                default:   buf[len++] = *p; break;
            }
        } else {
            buf[len++] = *p;
        }
        p++;
    }
    if (*p != '"') { free(buf); return NULL; }
    buf[len] = '\0';
    *out = buf;
    return p + 1;
}

// Parse a JSON array of strings starting after the opening bracket and join
// them into a single string.
// Returns pointer to character after the closing bracket, or NULL on error.
static const char* parse_json_string_array(const char* p, char** out) {
    char* joined = (char*)malloc(1);
    size_t len = 0;
    joined[0] = '\0';

    for (;;) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++;
        if (*p == ']') break;
        if (*p != '"') { free(joined); return NULL; }

        char* item = NULL;
        p = parse_json_string(p + 1, &item);
        if (!p) { free(joined); return NULL; }

        size_t item_len = strlen(item);
        joined = (char*)realloc(joined, len + item_len + 1);
        memcpy(joined + len, item, item_len + 1);
        len += item_len;
        free(item);
    }

    *out = joined;
    return p + 1;
}

void free_chat_history(ChatMessage* messages, int count);

// Parse a JSON chat history string into an array of ChatMessage.
// Expected format: [{"type":"user","text":"Hello"},{"type":"model","response":["Hi"]}]
int parse_chat_history(const char* json, ChatMessage** messages, int* count) {
    *messages = NULL;
    *count = 0;

    int capacity = 16;
    ChatMessage* msgs = (ChatMessage*)malloc(capacity * sizeof(ChatMessage));
    int n = 0;

    const char* p = json;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '[') { free_chat_history(msgs, n); return 0; }
    p++;

    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { free_chat_history(msgs, n); return 0; }
        p++;

        char* role = NULL;
        char* content = NULL;

        for (;;) {
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            if (*p != '"') { if (role) free(role); if (content) free(content); free_chat_history(msgs, n); return 0; }
            p++;

            char* key = NULL;
            p = parse_json_string(p, &key);
            if (!p) { if (role) free(role); if (content) free(content); free_chat_history(msgs, n); return 0; }

            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (*p != ':') { free(key); if (role) free(role); if (content) free(content); free_chat_history(msgs, n); return 0; }
            p++;

            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (*p != '"' && *p != '[') { free(key); if (role) free(role); if (content) free(content); free_chat_history(msgs, n); return 0; }

            // The value is a string, or an array of strings in the "response" of a model message
            char* value = NULL;
            p = (*p == '[') ? parse_json_string_array(p + 1, &value) : parse_json_string(p + 1, &value);
            if (!p) { free(key); if (role) free(role); if (content) free(content); free_chat_history(msgs, n); return 0; }

            if (strcmp(key, "type") == 0) {
                if (role) free(role);
                role = value;
            } else if (strcmp(key, "text") == 0 || strcmp(key, "response") == 0) {
                if (content) free(content);
                content = value;
            } else {
                free(value);
            }
            free(key);
        }

        if (role && content) {
            if (n >= capacity) {
                capacity *= 2;
                msgs = (ChatMessage*)realloc(msgs, capacity * sizeof(ChatMessage));
            }
            msgs[n].role = role;
            msgs[n].content = content;
            n++;
        } else {
            if (role) free(role);
            if (content) free(content);
        }
    }

    *messages = msgs;
    *count = n;
    return 1;
}

void free_chat_history(ChatMessage* messages, int count) {
    for (int i = 0; i < count; i++) {
        free(messages[i].role);
        free(messages[i].content);
    }
    free(messages);
}

// Text of the system message of Llama, or NULL without one. When the chat template of
// the model has the date, it goes before the system prompt
extern GGUFFile* gguf_file;
static char* llama3_system_text(const char* sys_prompt) {
    const char* chat_template = get_gguf_string(gguf_file, "tokenizer.chat_template");
    char date[96] = "";
    if (chat_template && strstr(chat_template, "Cutting Knowledge Date")) {
        time_t now = time(NULL);
        strftime(date, sizeof(date), "Cutting Knowledge Date: December 2023\nToday Date: %d %b %Y\n\n", localtime(&now));
    }
    if (!sys_prompt) sys_prompt = "";
    if (!date[0] && !sys_prompt[0]) return NULL;
    char* text = malloc(strlen(date) + strlen(sys_prompt) + 3);
    sprintf(text, "\n\n%s%s", date, sys_prompt);
    return text;
}

// Encode chat history with Llama3 instruct format
void encode_llama3_chat_history(ChatMessage* messages, int msg_count, const char* sys_prompt, int* tokens, int* n_tokens) {
    *n_tokens = 0;

    int bos_token = find_special_token("<|begin_of_text|>");
    if (bos_token < 0) bos_token = LLAMA3_BOS_TOKEN;
    int start_header = find_special_token("<|start_header_id|>");
    if (start_header < 0) start_header = LLAMA3_START_HEADER;
    int end_header = find_special_token("<|end_header_id|>");
    if (end_header < 0) end_header = LLAMA3_END_HEADER;
    int eot_token = find_special_token("<|eot_id|>");
    if (eot_token < 0) eot_token = LLAMA3_EOT;

    push_token(tokens, n_tokens, bos_token);

    char* sys_text = llama3_system_text(sys_prompt);
    if (sys_text) {
        push_token(tokens, n_tokens, start_header);
        bpe_append("system", tokens, n_tokens);
        push_token(tokens, n_tokens, end_header);
        bpe_append(sys_text, tokens, n_tokens);
        free(sys_text);
        push_token(tokens, n_tokens, eot_token);
    }

    for (int m = 0; m < msg_count; m++) {
        // The system message is encoded above as the system prompt
        if (strcmp(messages[m].role, "system") == 0) continue;

        // Llama uses "assistant" instead of "model"
        const char* llama_role = (strcmp(messages[m].role, "model") == 0) ? "assistant" : messages[m].role;

        push_token(tokens, n_tokens, start_header);
        bpe_append(llama_role, tokens, n_tokens);
        push_token(tokens, n_tokens, end_header);

        char* msg_text = malloc(strlen(messages[m].content) + 4);
        sprintf(msg_text, "\n\n%s", messages[m].content);
        bpe_append(msg_text, tokens, n_tokens);
        free(msg_text);
        push_token(tokens, n_tokens, eot_token);
    }

    push_token(tokens, n_tokens, start_header);
    bpe_append("assistant", tokens, n_tokens);
    push_token(tokens, n_tokens, end_header);

    bpe_append("\n\n", tokens, n_tokens);
}

// Encode chat history with Gemma3 instruct format
void encode_gemma3_chat_history(ChatMessage* messages, int msg_count, const char* sys_prompt, int* tokens, int* n_tokens) {
    *n_tokens = 0;

    int bos_token = find_special_token("<bos>");
    if (bos_token < 0) bos_token = GEMMA3_BOS_TOKEN;
    int start_turn = find_special_token("<start_of_turn>");
    if (start_turn < 0) start_turn = GEMMA3_START_TURN;
    int end_turn = find_special_token("<end_of_turn>");
    if (end_turn < 0) end_turn = GEMMA3_END_TURN;

    push_token(tokens, n_tokens, bos_token);

    int system_used = 0;
    for (int m = 0; m < msg_count; m++) {
        const char* role = messages[m].role;
        const char* content = messages[m].content;

        // The system message is merged into the first user message
        if (strcmp(role, "system") == 0) continue;

        push_token(tokens, n_tokens, start_turn);

        char* role_text;
        if (!system_used && strcmp(role, "user") == 0 && sys_prompt && strlen(sys_prompt) > 0) {
            role_text = malloc(strlen(role) + strlen(sys_prompt) + strlen(content) + 8);
            sprintf(role_text, "%s\n%s\n\n%s", role, sys_prompt, content);
            system_used = 1;
        } else {
            role_text = malloc(strlen(role) + strlen(content) + 4);
            sprintf(role_text, "%s\n%s", role, content);
        }

        bpe_append(role_text, tokens, n_tokens);
        free(role_text);

        push_token(tokens, n_tokens, end_turn);

        bpe_append("\n", tokens, n_tokens);
    }

    push_token(tokens, n_tokens, start_turn);
    bpe_append("model\n", tokens, n_tokens);
}

// Encode a prompt with Gemma3 instruct format
// Format: <bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n
void encode_gemma3_chat(const char* prompt, const char* system_prompt, int* tokens, int* n_tokens) {
    *n_tokens = 0;

    // Look up special tokens in vocabulary (or use defaults)
    int bos_token = find_special_token("<bos>");
    if (bos_token < 0) bos_token = GEMMA3_BOS_TOKEN;

    int start_turn = find_special_token("<start_of_turn>");
    if (start_turn < 0) start_turn = GEMMA3_START_TURN;

    int end_turn = find_special_token("<end_of_turn>");
    if (end_turn < 0) end_turn = GEMMA3_END_TURN;

    // <bos>
    push_token(tokens, n_tokens, bos_token);

    // Optional system prompt (Gemma puts it in first user turn or as separate turn)
    // Gemma3 prefers system instructions in the user message
    char* full_prompt;
    if (system_prompt && strlen(system_prompt) > 0) {
        // Prepend system prompt to user message
        full_prompt = malloc(strlen(system_prompt) + strlen(prompt) + 16);
        sprintf(full_prompt, "%s\n\n%s", system_prompt, prompt);
    } else {
        full_prompt = strdup(prompt);
    }

    // <start_of_turn>
    push_token(tokens, n_tokens, start_turn);

    // "user\n" + prompt - encode via BPE
    char* user_text = malloc(strlen(full_prompt) + 8);
    sprintf(user_text, "user\n%s", full_prompt);
    bpe_append(user_text, tokens, n_tokens);
    free(user_text);

    // <end_of_turn>
    push_token(tokens, n_tokens, end_turn);

    // "\n" - encode via BPE
    bpe_append("\n", tokens, n_tokens);

    // <start_of_turn>
    push_token(tokens, n_tokens, start_turn);

    // "model\n" - encode via BPE
    bpe_append("model\n", tokens, n_tokens);

    free(full_prompt);
}

// Encode a prompt with instruct format
// Format: <|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
void encode_llama3_chat(const char* prompt, const char* system_prompt, int* tokens, int* n_tokens) {
    *n_tokens = 0;

    // Look up special tokens in vocabulary (or use defaults)
    int bos_token = find_special_token("<|begin_of_text|>");
    if (bos_token < 0) bos_token = LLAMA3_BOS_TOKEN;

    int start_header = find_special_token("<|start_header_id|>");
    if (start_header < 0) start_header = LLAMA3_START_HEADER;

    int end_header = find_special_token("<|end_header_id|>");
    if (end_header < 0) end_header = LLAMA3_END_HEADER;

    int eot_token = find_special_token("<|eot_id|>");
    if (eot_token < 0) eot_token = LLAMA3_EOT;

    // <|begin_of_text|>
    push_token(tokens, n_tokens, bos_token);

    // System message, if there is one
    char* sys_text = llama3_system_text(system_prompt);
    if (sys_text) {
        // <|start_header_id|>
        push_token(tokens, n_tokens, start_header);

        // "system" - encode via BPE
        bpe_append("system", tokens, n_tokens);

        // <|end_header_id|>
        push_token(tokens, n_tokens, end_header);

        bpe_append(sys_text, tokens, n_tokens);
        free(sys_text);

        // <|eot_id|>
        push_token(tokens, n_tokens, eot_token);
    }

    // <|start_header_id|>
    push_token(tokens, n_tokens, start_header);

    // "user" - encode via BPE
    bpe_append("user", tokens, n_tokens);

    // <|end_header_id|>
    push_token(tokens, n_tokens, end_header);

    // "\n\n" + prompt (encode via BPE)
    char* user_text = malloc(strlen(prompt) + 4);
    sprintf(user_text, "\n\n%s", prompt);
    bpe_append(user_text, tokens, n_tokens);
    free(user_text);

    // <|eot_id|>
    push_token(tokens, n_tokens, eot_token);

    // <|start_header_id|>
    push_token(tokens, n_tokens, start_header);

    // "assistant" - encode via BPE
    bpe_append("assistant", tokens, n_tokens);

    // <|end_header_id|>
    push_token(tokens, n_tokens, end_header);

    // "\n\n" (encode via BPE)
    bpe_append("\n\n", tokens, n_tokens);
}

// ----------------------------------------------------------------------------
// Global state

float temperature = 0.9f;
float top_p = 0.9f;
int top_k = 40;
int max_tokens = -1;
int context_size = 0;  // 0 means use model's default
char *system_prompt = "You are a helpful assistant.";
Config config;
TransformerWeights weights;
RunState state;
int *prompt_tokens = NULL;
int num_prompt_tokens = 0;
// Pre-allocated top-k sampling buffers (avoids repeated stack allocation per token)
int *top_k_idx_buf = NULL;
float *top_k_val_buf = NULL;
int next;
int token;
int pos = 0;
GGUFFile* gguf_file = NULL;
int use_chat_template = 1;  // Enable chat template by default

// Buffer newlines - only output if followed by non-end token
static int pending_newlines = 0;

// Tokens that end a reply: end of the turn, of the message or of the sequence
static int is_end_token(int id) {
    return id == tokenizer.eos_token || id == tokenizer.eot_token
        || id == tokenizer.end_tokens[0] || id == tokenizer.end_tokens[1];
}

// Track generated tokens for repeat detection
static int *generated_tokens = NULL;
static int generated_tokens_len = 0;
static int generated_tokens_cap = 0;
static int repetition_detected = 0;
static int step = 0;

// The prefill left the logits of the current position in state.logits
static int logits_ready = 0;

void generate_token(void) {
    // Skip logit computation during prompt prefill (major speedup)
    int need_logits = (pos >= num_prompt_tokens - 1) ? 1 : 0;
    if (logits_ready) {
        logits_ready = 0;
    } else {
        if (state.logits != (float*)run_scratch) {
            // First pass after the prefill: nothing else of the scratch block is needed
            use_logits_buffer(&state, &config);
            release_pages(state.logits + config.vocab_size, (char*)run_scratch + run_scratch_size);
        }
        if (pos % RELEASE_INTERVAL == 0) release_past(&state, &config, pos);
        transformer(token, pos, &config, &state, &weights, need_logits);
    }
    // Logits of position pos are ready

    // Debug: print first few logits to see if they make sense
    if (debug_mode && pos >= num_prompt_tokens - 1 && pos < num_prompt_tokens + 3) {
        printf("\n[DEBUG pos=%d] Top 5 logits: ", pos);
        // Find top 5 logits
        int top_ids[5] = {0, 1, 2, 3, 4};
        float top_vals[5];
        for (int i = 0; i < 5; i++) top_vals[i] = state.logits[i];
        for (int i = 5; i < config.vocab_size; i++) {
            for (int j = 0; j < 5; j++) {
                if (state.logits[i] > top_vals[j]) {
                    for (int k = 4; k > j; k--) {
                        top_ids[k] = top_ids[k-1];
                        top_vals[k] = top_vals[k-1];
                    }
                    top_ids[j] = i;
                    top_vals[j] = state.logits[i];
                    break;
                }
            }
        }
        for (int i = 0; i < 5; i++) {
            printf("%d(%.2f) ", top_ids[i], top_vals[i]);
        }
        printf("\n");
    }

    // During prompt phase: use the next prompt token
    // During generation phase: sample from logits
    // Note: pos is 0-indexed, and prompt_tokens[0] was used as initial token
    if (pos < num_prompt_tokens - 1) {
        next = prompt_tokens[pos + 1];
    } else {
        if (temperature == 0.0f) {
            next = argmax(state.logits, config.vocab_size);
        } else {
            int k = top_k;
            if (k > config.vocab_size) k = config.vocab_size;
            // Use pre-allocated sampling buffers
            int* top_k_idx = top_k_idx_buf;
            float* top_k_val = top_k_val_buf;

            // Initialize with first k logits
            for (int i = 0; i < k; i++) {
                top_k_idx[i] = i;
                top_k_val[i] = state.logits[i];
            }

            // Find current min in top-k
            int min_pos = 0;
            float min_val = top_k_val[0];
            for (int i = 1; i < k; i++) {
                if (top_k_val[i] < min_val) {
                    min_val = top_k_val[i];
                    min_pos = i;
                }
            }

            // Scan rest of vocab, replacing min when larger found
            for (int i = k; i < config.vocab_size; i++) {
                if (state.logits[i] > min_val) {
                    top_k_val[min_pos] = state.logits[i];
                    top_k_idx[min_pos] = i;
                    // Re-find min
                    min_val = top_k_val[0];
                    min_pos = 0;
                    for (int j = 1; j < k; j++) {
                        if (top_k_val[j] < min_val) {
                            min_val = top_k_val[j];
                            min_pos = j;
                        }
                    }
                }
            }

            // Most probable first (insertion sort: k is small, ~40)
            for (int i = 1; i < k; i++) {
                float key_val = top_k_val[i];
                int key_idx = top_k_idx[i];
                int j = i - 1;
                while (j >= 0 && top_k_val[j] < key_val) {
                    top_k_val[j + 1] = top_k_val[j];
                    top_k_idx[j + 1] = top_k_idx[j];
                    j--;
                }
                top_k_val[j + 1] = key_val;
                top_k_idx[j + 1] = key_idx;
            }

            // Top-P: keep the first tokens that together reach it, before the temperature
            float max_v = top_k_val[0];
            float sum = 0.0f;
            int n = k;
            if (top_p < 1.0f) {
                for (int i = 0; i < k; i++) sum += expf(top_k_val[i] - max_v);
                float rest = top_p * sum;
                n = 0;
                while (n < k && (n == 0 || rest > 0.0f)) rest -= expf(top_k_val[n++] - max_v);
            }

            // Temperature, over the tokens that are left
            sum = 0.0f;
            for (int i = 0; i < n; i++) {
                top_k_val[i] = expf((top_k_val[i] - max_v) / temperature);
                sum += top_k_val[i];
            }

            // Sample from the filtered distribution
            float r = random_f32() * sum;
            float cdf = 0.0f;
            int s = n - 1;
            for (int i = 0; i < n; i++) {
                cdf += top_k_val[i];
                if (r < cdf) {
                    s = i;
                    break;
                }
            }
            next = top_k_idx[s];
        }

        // Track generated tokens for repeat detection
        if (generated_tokens_len >= generated_tokens_cap) {
            generated_tokens_cap = generated_tokens_cap == 0 ? 256 : generated_tokens_cap * 2;
            generated_tokens = realloc(generated_tokens, generated_tokens_cap * sizeof(int));
        }
        generated_tokens[generated_tokens_len++] = next;
    }

    // Only print generated tokens (not prompt tokens) during generation
    // Skip special tokens like <|eot_id|>
    if (pos >= num_prompt_tokens - 1 && !is_end_token(next)) {
        // Decode tiktoken representation to normal text
        char* decoded = decode_tiktoken(generated_token(next));
        if (decoded) {
            // Buffer newlines - only output if followed by non-end token
            if (strcmp(decoded, "\n") == 0) {
                pending_newlines++;
            } else {
                for (; pending_newlines > 0; pending_newlines--) {
                    printf("\n");
                }
                printf("%s", decoded);
                fflush(stdout);

                // Stop if the model is stuck repeating tokens (check every 10 steps)
                int gtLen = generated_tokens_len;
                if (gtLen > 20 && step % 10 == 0) {
                    // Check if the last 10 tokens repeat as a pattern in history
                    int patLen = 10;
                    int repeats = 0;
                    int matched = 1;
                    for (int r = 1; r <= 10 && matched; r++) {
                        int off = gtLen - patLen - r * patLen;
                        if (off < 0) {
                            break;
                        }
                        matched = 1;
                        for (int p = 0; p < patLen; p++) {
                            if (generated_tokens[gtLen - patLen + p] != generated_tokens[off + p]) {
                                matched = 0;
                                break;
                            }
                        }
                        if (matched) {
                            repeats++;
                        }
                    }
                    if (repeats > 5) {
                        repetition_detected = 1;
                    }
                }
            }

            free(decoded);
        }
    }

    token = next;
    pos++;
    step++;
}

// Release everything the run allocated (safe to call on NULL - all globals are
// zero-initialized). main() calls it before returning; it is also registered
// with atexit(), so a fatal error that calls exit() in the middle of the run
// releases everything as well.
static void free_all(void) {
    static int done = 0;
    if (done) return;
    done = 1;

    free_run_state(&state);
    free(run_scratch);
    free(q8_buf);
    free(deq_buf);
    free_tokenizer();

    free(prompt_tokens);
    free(generated_tokens);
    free(top_k_idx_buf);
    free(top_k_val_buf);

    // Free float weight allocations (norms, etc. - embeddings point to mmap'd file)
    for (int i = 0; i < num_weight_allocations; i++) {
        free(weight_allocations[i]);
    }
    free(weight_allocations);

    // Free QuantizedTensor arrays (the arrays themselves, not the data - data is mmap'd)
    free(weights.wq);
    free(weights.wk);
    free(weights.wv);
    free(weights.wo);
    free(weights.w1);
    free(weights.w2);
    free(weights.w3);

    // Free Gemma3-specific arrays if allocated
    free(weights.attn_q_norm);
    free(weights.attn_k_norm);
    free(weights.attn_post_norm);
    free(weights.ffn_post_norm);

    // Free norm weight arrays
    free(weights.rms_att_weight);
    free(weights.rms_ffn_weight);

    if (mapped_data && mapped_data != MAP_FAILED) {
        munmap(mapped_data, mapped_size);
    }

    if (gguf_file) {
        free_gguf_file(gguf_file);
    }
}

int main(int argc, char *argv[]) {
    int exit_code = 0;
    char *checkpoint = NULL;
    char *prompt = NULL;
    char *chat_history_file = NULL;

    atexit(free_all);

    // Parse named arguments
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-model") == 0 && i + 1 < argc) {
            checkpoint = argv[++i];
        } else if (strcmp(argv[i], "-temperature") == 0 && i + 1 < argc) {
            temperature = atof(argv[++i]);
        } else if (strcmp(argv[i], "-max_tokens") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-context_size") == 0 && i + 1 < argc) {
            context_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "-chathistory") == 0 && i + 1 < argc) {
            chat_history_file = argv[++i];
        } else if (strcmp(argv[i], "-system_prompt") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (strcmp(argv[i], "-top_p") == 0 && i + 1 < argc) {
            top_p = atof(argv[++i]);
        } else if (strcmp(argv[i], "-top_k") == 0 && i + 1 < argc) {
            int k = atoi(argv[++i]);
            if (k > 0) top_k = k;
        } else if (strcmp(argv[i], "-debug") == 0) {
            debug_mode = 1;
        }
    }

    // Check required arguments
    if (checkpoint == NULL || (prompt == NULL && chat_history_file == NULL)) {
        printf("Usage: %s -model <model.gguf> -prompt <text> [options]\n", argv[0]);
        printf("       %s -model <model.gguf> -chathistory <file.txt> [options]\n", argv[0]);
        printf("\nRequired arguments:\n");
        printf("  -model         path to GGUF model file\n");
        printf("  -prompt        input prompt text\n");
        printf("  -chathistory   path to a .txt file with JSON chat history (alternative to -prompt)\n");
        printf("\nOptional arguments:\n");
        printf("  -system_prompt system prompt (default: \"You are a helpful assistant.\")\n");
        printf("  -temperature   sampling temperature (default: 0.9, use 0.0 for greedy)\n");
        printf("  -top_p         top-P nucleus sampling threshold (default: 0.9)\n");
        printf("  -top_k         top-K sampling count (default: 40)\n");
        printf("  -max_tokens    number of tokens to generate (default: 256)\n");
        printf("  -context_size  context size for the AI model (default: model's max)\n");
        printf("  -debug         show detailed model loading and performance logs\n");
        printf("\nExamples:\n");
        printf("  %s -model Llama3.gguf -prompt \"tell me what is microsoft\"\n", argv[0]);
        printf("  %s -model Llama3.gguf -chathistory history.txt\n", argv[0]);
        return 1;
    }

    rng_seed = (unsigned int)time(NULL);

    // Initialize FP16 lookup table for fast conversion
    init_fp16_table();

    // Load GGUF model
    if (debug_mode) {
        printf("Loading GGUF model: %s\n", checkpoint);
    }

    gguf_file = parse_gguf_file(checkpoint);
    if (!gguf_file) {
        fprintf(stderr, "Failed to parse GGUF file\n");
        exit_code = 1; goto cleanup;
    }

    // The tokenizer vocabulary was read with the rest of the header
    if (!gguf_file->vocab_data) {
        fprintf(stderr, "Failed to load vocabulary from GGUF\n");
        exit_code = 1; goto cleanup;
    }

    // Extract config from GGUF metadata
    const char* arch = get_gguf_string(gguf_file, "general.architecture");
    if (debug_mode && arch) {
        printf("Model architecture: %s\n", arch);
    }

    // Detect architecture type and set appropriate GGUF key prefix
    config.is_gemma3 = 0;
    const char* key_prefix = "llama";  // default to llama keys

    if (arch && (strcmp(arch, "gemma3") == 0 || strcmp(arch, "gemma2") == 0 || strcmp(arch, "gemma") == 0)) {
        config.is_gemma3 = 1;
        use_sentencepiece = 1;  // Gemma uses SentencePiece tokenizer
        key_prefix = "gemma3";
        // Try gemma3 keys first, fall back to gemma2, then gemma
        if (get_gguf_int(gguf_file, "gemma3.embedding_length", 0) == 0) {
            if (get_gguf_int(gguf_file, "gemma2.embedding_length", 0) != 0) {
                key_prefix = "gemma2";
            } else if (get_gguf_int(gguf_file, "gemma.embedding_length", 0) != 0) {
                key_prefix = "gemma";
            }
        }
        if (debug_mode) {
            printf("Detected Gemma architecture, using %s.* keys\n", key_prefix);
        }
    }

    // Build config key names dynamically based on architecture
    char key_dim[64], key_hidden[64], key_layers[64], key_heads[64];
    char key_kv_heads[64], key_vocab[64], key_ctx[64], key_rope[64];
    char key_head_dim[64], key_rms_eps[64], key_softcap[64];

    snprintf(key_dim, sizeof(key_dim), "%s.embedding_length", key_prefix);
    snprintf(key_hidden, sizeof(key_hidden), "%s.feed_forward_length", key_prefix);
    snprintf(key_layers, sizeof(key_layers), "%s.block_count", key_prefix);
    snprintf(key_heads, sizeof(key_heads), "%s.attention.head_count", key_prefix);
    snprintf(key_kv_heads, sizeof(key_kv_heads), "%s.attention.head_count_kv", key_prefix);
    snprintf(key_vocab, sizeof(key_vocab), "%s.vocab_size", key_prefix);
    snprintf(key_ctx, sizeof(key_ctx), "%s.context_length", key_prefix);
    snprintf(key_rope, sizeof(key_rope), "%s.rope.freq_base", key_prefix);
    snprintf(key_head_dim, sizeof(key_head_dim), "%s.attention.key_length", key_prefix);
    snprintf(key_rms_eps, sizeof(key_rms_eps), "%s.attention.layer_norm_rms_epsilon", key_prefix);
    snprintf(key_softcap, sizeof(key_softcap), "%s.final_logit_softcapping", key_prefix);

    // Read sliding window attention parameters
    char key_swa[64], key_rope_swa[64];
    snprintf(key_swa, sizeof(key_swa), "%s.attention.sliding_window", key_prefix);
    snprintf(key_rope_swa, sizeof(key_rope_swa), "%s.rope.freq_base_swa", key_prefix);

    config.swa_window = get_gguf_int(gguf_file, key_swa, 0);
    config.rope_theta_swa = get_gguf_float(gguf_file, key_rope_swa, 10000.0f);  // default 10000 for SWA
    config.swa_pattern = 6;  // Gemma3 uses pattern 6: layers 0-4 are SWA, layer 5 is dense, etc.

    if (debug_mode) {
        if (config.swa_window > 0) {
            printf("[DEBUG] Sliding window attention: %d\n", config.swa_window);
        }
        if (config.rope_theta_swa > 0) {
            printf("[DEBUG] SWA RoPE freq base: %.0f\n", config.rope_theta_swa);
        }
        // Check for rope dimension count
        char key_rope_dim[64];
        snprintf(key_rope_dim, sizeof(key_rope_dim), "%s.rope.dimension_count", key_prefix);
        int rope_dim = get_gguf_int(gguf_file, key_rope_dim, 0);
        if (rope_dim > 0) {
            printf("[DEBUG] RoPE dimension count: %d\n", rope_dim);
        }
    }

    config.dim = get_gguf_int(gguf_file, key_dim, 4096);
    config.hidden_dim = get_gguf_int(gguf_file, key_hidden, 11008);
    config.n_layers = get_gguf_int(gguf_file, key_layers, 32);
    config.n_heads = get_gguf_int(gguf_file, key_heads, 32);
    config.n_kv_heads = get_gguf_int(gguf_file, key_kv_heads, config.n_heads);
    config.vocab_size = get_gguf_int(gguf_file, key_vocab, 32000);
    config.seq_len = get_gguf_int(gguf_file, key_ctx, 2048);

    // For Gemma3, RoPE theta defaults to 1M
    float default_rope_theta = config.is_gemma3 ? 1000000.0f : 500000.0f;
    config.rope_theta = get_gguf_float(gguf_file, key_rope, default_rope_theta);

    // Linear scaling of the positions, unless its type is "none"
    char key_rope_scale[64], key_rope_type[64];
    snprintf(key_rope_scale, sizeof(key_rope_scale), "%s.rope.scaling.factor", key_prefix);
    snprintf(key_rope_type, sizeof(key_rope_type), "%s.rope.scaling.type", key_prefix);
    const char* rope_type = get_gguf_string(gguf_file, key_rope_type);
    config.rope_scale = get_gguf_float(gguf_file, key_rope_scale, 1.0f);
    if (config.rope_scale <= 0.0f || (rope_type && strcmp(rope_type, "none") == 0)) config.rope_scale = 1.0f;

    // Get head dimension (explicit for Gemma3, computed for others)
    config.head_dim = get_gguf_int(gguf_file, key_head_dim, config.dim / config.n_heads);

    // Gemma3-specific parameters
    config.rms_norm_eps = get_gguf_float(gguf_file, key_rms_eps, 1e-6f);
    config.final_logit_softcapping = get_gguf_float(gguf_file, key_softcap, 0.0f);  // 0 means disabled

    // Update vocab_size from GGUF vocabulary if available (before loading weights)
    // This is important because Gemma models may have larger vocab than metadata suggests
    if (gguf_file->vocab_size > 0 && (int64_t)config.vocab_size != gguf_file->vocab_size) {
        if (debug_mode) {
            printf("Note: Updating vocab_size from %d to %llu based on GGUF vocabulary\n",
                   config.vocab_size, (unsigned long long)gguf_file->vocab_size);
        }
        config.vocab_size = (int)gguf_file->vocab_size;
    }

    if (debug_mode) {
        printf("Config: dim=%d, hidden_dim=%d, n_layers=%d, n_heads=%d, n_kv_heads=%d, vocab_size=%d, seq_len=%d\n",
               config.dim, config.hidden_dim, config.n_layers, config.n_heads,
               config.n_kv_heads, config.vocab_size, config.seq_len);
        printf("RoPE theta: %.1f, head_dim: %d\n", config.rope_theta, config.head_dim);
        if (config.is_gemma3) {
            printf("Gemma3: rms_norm_eps=%.2e, final_logit_softcapping=%.1f\n",
                   config.rms_norm_eps, config.final_logit_softcapping);
        }
    }

    // Load weights (using updated vocab_size)
    if (!init_weights_from_gguf(gguf_file, &config, &weights)) {
        fprintf(stderr, "Failed to load weights from GGUF\n");
        exit_code = 1; goto cleanup;
    }

    // Initialize tokenizer
    if (!init_tokenizer_from_gguf(gguf_file, &config)) {
        fprintf(stderr, "Failed to initialize tokenizer\n");
        exit_code = 1; goto cleanup;
    }

    // Initial token will be set from prompt_tokens[0] if prompt provided
    token = tokenizer.bos_token;

    // Apply context_size override if specified (clamped to model's max)
    if (context_size > 0) {
        if (context_size < config.seq_len) {
            config.seq_len = context_size;
        }
    }

    if (max_tokens <= 0 || max_tokens > config.seq_len) {
        max_tokens = config.seq_len;
    }

    malloc_run_state(&state, &config, weights.rope_factors);

    // Scratch block for the tokenizer tables, then the prefill buffers, then the logits
    run_scratch_size = vocab_hash_size(NULL);
    if (prefill_buffers_size(&state, &config) > run_scratch_size) {
        run_scratch_size = prefill_buffers_size(&state, &config);
    }
    if ((size_t)config.vocab_size * sizeof(float) > run_scratch_size) {
        run_scratch_size = (size_t)config.vocab_size * sizeof(float);
    }
    run_scratch = calloc(run_scratch_size, 1);
    if (!run_scratch) {
        fprintf(stderr, "malloc failed!\n");
        exit(1);
    }

    // Allocate Q8_0 buffer for quantized input matmul optimization
    // Size: max input dimension (max of dim, q_dim, hidden_dim) in Q8_0 blocks
    {
        int head_size = config.head_dim > 0 ? config.head_dim : config.dim / config.n_heads;
        int q_dim = config.n_heads * head_size;
        int max_input = config.dim;
        if (q_dim > max_input) max_input = q_dim;
        if (config.hidden_dim > max_input) max_input = config.hidden_dim;
        int q8_buf_size = (max_input + QK8_0 - 1) / QK8_0;
        q8_buf = (block_q8_0*)calloc(q8_buf_size, sizeof(block_q8_0));

        // Per-thread dequantize buffer: 4 rows * max_cols floats per thread
        int num_threads = omp_get_max_threads();
        deq_buf_stride = 4 * max_input;
        deq_buf = (float*)calloc((size_t)num_threads * deq_buf_stride, sizeof(float));
    }

    // Pre-allocate top-k sampling buffers (avoids repeated stack allocation per token)
    {
        int k = top_k;
        if (k > config.vocab_size) k = config.vocab_size;
        top_k_idx_buf = (int*)calloc(k, sizeof(int));
        top_k_val_buf = (float*)calloc(k, sizeof(float));
    }

    // Set model-specific end token (looked up once at init time)
    if (config.is_gemma3) {
        int end_turn = find_special_token("<end_of_turn>");
        if (end_turn < 0) end_turn = GEMMA3_END_TURN;
        tokenizer.eot_token = end_turn;
        tokenizer.end_tokens[0] = find_special_token("<eos>");
        tokenizer.end_tokens[1] = -1;
    } else {
        int eot = find_special_token("<|eot_id|>");
        if (eot < 0) eot = LLAMA3_EOT;
        tokenizer.eot_token = eot;
        tokenizer.end_tokens[0] = find_special_token("<|end_of_text|>");
        tokenizer.end_tokens[1] = find_special_token("<|eom_id|>");
    }

    prompt_tokens = (int*)malloc(config.seq_len * sizeof(int));
    tokenizer.prompt_capacity = config.seq_len;

    // The Llama template also trims the system prompt
    if (!config.is_gemma3) trim_text(system_prompt);

    if (chat_history_file != NULL) {
        // Read chat history from file
        FILE* f = fopen(chat_history_file, "rb");
        if (!f) {
            fprintf(stderr, "Failed to open chat history file: %s\n", chat_history_file);
            exit_code = 1; goto cleanup;
        }
        fseek(f, 0, SEEK_END);
        int64_t fsize = ftell(f);
        fseek(f, 0, SEEK_SET);
        char* json = (char*)malloc(fsize + 1);
        fread(json, 1, fsize, f);
        fclose(f);
        json[fsize] = '\0';

        ChatMessage* messages = NULL;
        int msg_count = 0;
        if (!parse_chat_history(json, &messages, &msg_count) || msg_count == 0) {
            fprintf(stderr, "Failed to parse chat history from file: %s\n", chat_history_file);
            free_chat_history(messages, msg_count);
            free(json);
            exit_code = 1; goto cleanup;
        }
        free(json);

        // The system prompt is read from the "system" message of the chat history.
        // Without one, the -system_prompt argument is used
        const char* history_system_prompt = system_prompt;
        for (int m = 0; m < msg_count; m++) {
            int is_system = strcmp(messages[m].role, "system") == 0;
            // The Gemma template doesn't trim the system prompt
            if (!is_system || !config.is_gemma3) trim_text(messages[m].content);
            if (is_system) history_system_prompt = messages[m].content;
        }

        if (config.is_gemma3) {
            encode_gemma3_chat_history(messages, msg_count, history_system_prompt, prompt_tokens, &num_prompt_tokens);
        } else {
            encode_llama3_chat_history(messages, msg_count, history_system_prompt, prompt_tokens, &num_prompt_tokens);
        }
        free_chat_history(messages, msg_count);

        token = prompt_tokens[0];
    } else if (prompt != NULL) {
        // Use chat template for instruct models
        if (use_chat_template) {
            trim_text(prompt);
            if (config.is_gemma3) {
                // Use Gemma3 chat template
                encode_gemma3_chat(prompt, system_prompt, prompt_tokens, &num_prompt_tokens);
            } else {
                // Use Llama3 chat template
                encode_llama3_chat(prompt, system_prompt, prompt_tokens, &num_prompt_tokens);
            }
        } else {
            bpe_encode(prompt, prompt_tokens, &num_prompt_tokens);
        }

        // Use the first prompt token as the initial token
        token = prompt_tokens[0];
    }

    // The prompt is tokenized: the vocabulary lookup tables are not needed anymore
    free_vocab_hash();

    // A prompt that fills the context leaves no position to reply in: the reply
    // is the error and nothing is computed
    if (num_prompt_tokens >= max_tokens) {
        printf("Context length exceeded: the prompt has %d tokens and the limit is %d.\n",
               num_prompt_tokens, max_tokens);
        goto cleanup;
    }

    long start = 0;

    // Batched prefill: all prompt tokens in batches; the last batch also leaves
    // the logits of the last token, so generate_token() starts by sampling it
    // instead of running that token through the weights again
    if (num_prompt_tokens > 1) {
        use_prefill_buffers(&state, &config);
        size_t prefill_bytes = prefill_buffers_size(&state, &config);
        size_t logits_bytes = (size_t)config.vocab_size * sizeof(float);
        float* first_logits = NULL;
        if (prefill_bytes + logits_bytes <= run_scratch_size) {
            first_logits = (float*)((char*)run_scratch + prefill_bytes);
        } else if ((size_t)2 * PREFILL_BATCH_SIZE * config.hidden_dim * sizeof(float) >= logits_bytes) {
            first_logits = state.batch_hb;  // hb and hb2 are contiguous and dead by then
        }
        int prefill_end = first_logits ? num_prompt_tokens : num_prompt_tokens - 1;
        while (pos < prefill_end) {
            int bs = prefill_end - pos;
            if (bs > PREFILL_BATCH_SIZE) bs = PREFILL_BATCH_SIZE;
            int last = first_logits && pos + bs == prefill_end;
            if (last) state.logits = first_logits;
            if (pos % RELEASE_INTERVAL == 0) release_past(&state, &config, pos);
            transformer_prefill(prompt_tokens, pos, bs, &config, &state, &weights, last);
            pos += bs;
        }
        if (first_logits) {
            pos = num_prompt_tokens - 1;
            logits_ready = 1;
        }
        token = prompt_tokens[pos];
    }

    while (pos < max_tokens) {
        generate_token();
        if (start == 0) {
            start = time_in_ms();
        }

        // Only stop on EOS/EOT during generation (after prompt is consumed)
        if (pos >= num_prompt_tokens - 1) {
            if (is_end_token(token)) {
                break;
            }
            // Stop if the model is stuck repeating text
            if (repetition_detected) {
                break;
            }
        }
    }

    long end = time_in_ms();
    if (debug_mode && pos > 1) {
        printf("\nachieved tok/s: %f\n", (pos - 1) / (double)(end - start) * 1000);
    } else {
        printf("\n");  // Ensure newline after response
    }

cleanup:
    free_all();

    return exit_code;
}
