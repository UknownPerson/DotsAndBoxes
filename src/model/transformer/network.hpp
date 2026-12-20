#pragma once
// Single-threaded evaluator of the compact transformer in training/train.py
// (tokens: global, 60 edges, 25 boxes; pre-norm blocks; attention with a learned bias per relative board
// offset). Weights come from the generated transformer_weights.hpp; outputs match PyTorch up to float
// rounding.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "../early/evaluator.hpp"
#include "../../../weights/transformer_weights.hpp"

#pragma GCC push_options
#pragma GCC target("avx2,fma,tune=znver3")
namespace pencil_tf {

inline float sum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}
inline float max8(__m256 v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    a = _mm_max_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}
// Cephes-style exponential with independent polynomial terms.
// GELU clamps both ends, and softmax subtracts its maximum and clamps the low end.
inline __m256 exp8(__m256 x) {
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    const __m256 x2 = _mm256_mul_ps(x, x);
    const __m256 p0 =
        _mm256_fmadd_ps(_mm256_set1_ps(1.6666665459e-1f), x, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 p1 =
        _mm256_fmadd_ps(_mm256_set1_ps(8.3334519073e-3f), x, _mm256_set1_ps(4.1665795894e-2f));
    const __m256 p2 =
        _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), x, _mm256_set1_ps(1.3981999507e-3f));
    const __m256 y = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(p2, x2, p1), x2, p0), x2,
                                     _mm256_add_ps(x, _mm256_set1_ps(1.f)));
    const __m256i power =
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(power));
}

// Dense weights are packed by output tile, with contiguous SIMD lanes per input.
template <int In, int Out> struct Dense {
    static constexpr int Tile = 32;
    static_assert(Out % Tile == 0, "incomplete output tile");
    alignas(32) float w[Out * In];
    alignas(32) float b[Out];
    void load(const float *weight, const float *bias) {
        for (int o = 0; o < Out; o++) {
            const int block = o / Tile;
            for (int k = 0; k < In; k++)
                w[block * In * Tile + k * Tile + o % Tile] = weight[o * In + k];
            b[o] = bias ? bias[o] : 0.f;
        }
    }
};
template <int R, int In, int Out, int Tile>
__attribute__((always_inline)) inline void kernel(const float *x, const float *w, const float *b,
                                                  float *y) {
    __m256 accum[R][Tile / 8];
#pragma GCC unroll 4
    for (int r = 0; r < R; r++) {
#pragma GCC unroll 4
        for (int c = 0; c < Tile / 8; c++)
            accum[r][c] = _mm256_load_ps(b + 8 * c);
    }
    for (int k = 0; k < In; k++) {
#pragma GCC unroll 4
        for (int r = 0; r < R; r++) {
            const __m256 v = _mm256_broadcast_ss(x + r * In + k);
#pragma GCC unroll 4
            for (int c = 0; c < Tile / 8; c++)
                accum[r][c] = _mm256_fmadd_ps(v, _mm256_load_ps(w + k * Tile + 8 * c), accum[r][c]);
        }
    }
#pragma GCC unroll 4
    for (int r = 0; r < R; r++) {
#pragma GCC unroll 4
        for (int c = 0; c < Tile / 8; c++)
            _mm256_storeu_ps(y + r * Out + 8 * c, accum[r][c]);
    }
}
// Compute a range of full output tiles. The final Q projection has fewer rows than K/V.
template <int In, int Out>
void dense(const Dense<In, Out> &d, const float *x, float *y, int rows, int first = 0, int last = Out) {
    constexpr int Tile = Dense<In, Out>::Tile;
    for (int col = first; col < last; col += Tile) {
        const float *w = d.w + col * In;
        const float *b = d.b + col;
        float *out = y + col;
        int r = 0;
        for (; r + 3 <= rows; r += 3)
            kernel<3, In, Out, Tile>(x + r * In, w, b, out + r * Out);
        if (rows - r == 2)
            kernel<2, In, Out, Tile>(x + r * In, w, b, out + r * Out);
        if (rows - r == 1)
            kernel<1, In, Out, Tile>(x + r * In, w, b, out + r * Out);
    }
}

#ifndef PENCIL_FORCE_AVX2
// Only scalar/pointer types cross these target boundaries. Keep AVX-512 out of
// the constructor, shared evaluation code and runtime selector.
#define PENCIL_WIDE_TARGET __attribute__((target("avx512f,avx2,fma")))
#define PENCIL_WIDE_ENTRY PENCIL_WIDE_TARGET __attribute__((noinline, noclone))

template <int R, int In, int Out>
PENCIL_WIDE_TARGET __attribute__((always_inline)) inline void kernel512(const float *x, const float *w,
                                                                        const float *b, float *y) {
    constexpr int Tile = Dense<In, Out>::Tile;
    static_assert(Tile == 32, "AVX-512 uses two adjacent packed tiles");
    __m512 accum[R][4];
#pragma GCC unroll 6
    for (int r = 0; r < R; r++) {
#pragma GCC unroll 4
        for (int c = 0; c < 4; c++)
            accum[r][c] = _mm512_loadu_ps(b + 16 * c);
    }
    for (int k = 0; k < In; k++) {
#pragma GCC unroll 6
        for (int r = 0; r < R; r++) {
            const __m512 v = _mm512_set1_ps(x[r * In + k]);
#pragma GCC unroll 4
            for (int c = 0; c < 4; c++) {
                const float *packed = w + (c / 2) * In * Tile + k * Tile + (c % 2) * 16;
                accum[r][c] = _mm512_fmadd_ps(v, _mm512_loadu_ps(packed), accum[r][c]);
            }
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; r++) {
#pragma GCC unroll 4
        for (int c = 0; c < 4; c++)
            _mm512_storeu_ps(y + r * Out + 16 * c, accum[r][c]);
    }
}

template <int In, int Out, int First, int Last>
PENCIL_WIDE_ENTRY void dense512(const Dense<In, Out> &d, const float *x, float *y, int rows) {
    static_assert(First >= 0 && Last <= Out && First < Last && First % 64 == 0 && Last % 64 == 0,
                  "complete paired tiles");
    for (int col = First; col < Last; col += 64) {
        const float *w = d.w + col * In;
        const float *b = d.b + col;
        float *out = y + col;
        int r = 0;
        for (; r + 6 <= rows; r += 6)
            kernel512<6, In, Out>(x + r * In, w, b, out + r * Out);
        for (; r < rows; r++)
            kernel512<1, In, Out>(x + r * In, w, b, out + r * Out);
    }
}
#endif

template <bool Wide, int First = 0, int Last = -1, int In, int Out>
__attribute__((always_inline)) inline void project(const Dense<In, Out> &d, const float *x, float *y,
                                                   int rows) {
    constexpr int End = Last < 0 ? Out : Last;
#ifndef PENCIL_FORCE_AVX2
    if constexpr (Wide)
        dense512<In, Out, First, End>(d, x, y, rows);
    else
#endif
        dense(d, x, y, rows, First, End);
}
template <int N> struct Norm {
    alignas(32) float w[N], b[N];
    void load(const float *weight, const float *bias) {
        std::memcpy(w, weight, sizeof w);
        std::memcpy(b, bias, sizeof b);
    }
    __attribute__((always_inline)) inline void apply(const float *x, float *y, int rows) const {
        for (int t = 0; t < rows; t++) {
            const float *in = x + t * N;
            float *out = y + t * N;
            __m256 s = _mm256_setzero_ps();
            for (int i = 0; i < N; i += 8)
                s = _mm256_add_ps(s, _mm256_loadu_ps(in + i));
            const __m256 mean = _mm256_set1_ps(sum8(s) / N);
            __m256 v = _mm256_setzero_ps();
            for (int i = 0; i < N; i += 8) {
                const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(in + i), mean);
                v = _mm256_fmadd_ps(d, d, v);
            }
            const __m256 scale = _mm256_set1_ps(1.f / std::sqrt(sum8(v) / N + 1e-5f));
            for (int i = 0; i < N; i += 8) {
                const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(in + i), mean), scale);
                _mm256_storeu_ps(out + i,
                                 _mm256_fmadd_ps(d, _mm256_load_ps(w + i), _mm256_load_ps(b + i)));
            }
        }
    }
};

struct Output {
    float logit = 0, probability = .5f;
    std::array<float, 60> logits{};
};

class Network {
    static constexpr int W = weights::width, D = weights::depth, H = weights::heads, T = weights::tokens;
    static constexpr int HD = W / H, U = 2 * W, TP = (T + 15) / 16 * 16, V = (T + 7) / 8;
    static_assert(T == 86 && W % 16 == 0 && HD % 8 == 0 && HD * H == W, "box-token layout");
    struct Block {
        Norm<W> norm1, norm2;
        Dense<W, 3 * W> qkv;
        Dense<W, W> out;
        Dense<W, U> up;
        Dense<U, W> down;
        alignas(32) float bias[H][T][TP];
    };
    Dense<13, W> edge_in;
    Dense<10, W> box_in;
    Dense<67, W> global_in;
    Block blocks[D];
    Norm<W> norm;
    Dense<W, W> value0;
    alignas(32) float x[T * W], y[T * W], qkv[T * 3 * W], attended[T * W], hidden[T * U];
    static constexpr int QueryTile = 6;
    alignas(32) float keys[TP / 16][HD][16], values[T][HD], query[QueryTile][HD], scores[QueryTile][TP];
    float inverse_total[QueryTile];

    static void add(float *to, const float *from, int rows) {
        for (int i = 0; i < rows * W; i += 8)
            _mm256_storeu_ps(to + i, _mm256_add_ps(_mm256_loadu_ps(to + i), _mm256_loadu_ps(from + i)));
    }
    // Tanh-approximated GELU, written as v * sigmoid(2*t).
    static void gelu(float *z, int n) {
        const __m256 cubic = _mm256_set1_ps(.044715f), slope = _mm256_set1_ps(.7978845608028654f),
                     one = _mm256_set1_ps(1.f);
        const __m256 high = _mm256_set1_ps(20.f), low = _mm256_set1_ps(-20.f);
        for (int i = 0; i < n; i += 8) {
            const __m256 v = _mm256_loadu_ps(z + i);
            __m256 t =
                _mm256_mul_ps(slope, _mm256_fmadd_ps(_mm256_mul_ps(cubic, v), _mm256_mul_ps(v, v), v));
            t = _mm256_max_ps(_mm256_min_ps(t, high), low);
            const __m256 e = exp8(_mm256_add_ps(t, t));
            const __m256 denom = _mm256_add_ps(e, one);
            const __m256 approx = _mm256_rcp_ps(denom);
            // Refine the hardware estimate to FP32 accuracy before using it.
            const __m256 inv = _mm256_fmadd_ps(approx, _mm256_fnmadd_ps(denom, approx, one), approx);
            _mm256_storeu_ps(z + i, _mm256_mul_ps(v, _mm256_mul_ps(e, inv)));
        }
    }
    // Work on several query rows at once so the same K and V loads feed multiple FMAs.
    template <int Rows>
    __attribute__((always_inline)) inline void attention_scores(int tile, int row, const Block &block,
                                                                int head, const int *query_tokens) {
        __m256 lo[Rows], hi[Rows];
#pragma GCC unroll 6
        for (int r = 0; r < Rows; r++) {
            const float *bias = block.bias[head][query_tokens[row + r]] + tile * 16;
            lo[r] = _mm256_load_ps(bias);
            hi[r] = _mm256_load_ps(bias + 8);
        }
        for (int d = 0; d < HD; d++) {
            const __m256 k0 = _mm256_load_ps(keys[tile][d]), k1 = _mm256_load_ps(keys[tile][d] + 8);
#pragma GCC unroll 6
            for (int r = 0; r < Rows; r++) {
                const __m256 q = _mm256_broadcast_ss(query[r] + d);
                lo[r] = _mm256_fmadd_ps(q, k0, lo[r]);
                hi[r] = _mm256_fmadd_ps(q, k1, hi[r]);
            }
        }
#pragma GCC unroll 6
        for (int r = 0; r < Rows; r++) {
            _mm256_store_ps(scores[r] + tile * 16, lo[r]);
            _mm256_store_ps(scores[r] + tile * 16 + 8, hi[r]);
        }
    }
    template <int Rows> __attribute__((always_inline)) inline void attention_values(int head, int row) {
        __m256 a[Rows][HD / 8];
#pragma GCC unroll 6
        for (int r = 0; r < Rows; r++)
            for (int d = 0; d < HD / 8; d++)
                a[r][d] = _mm256_setzero_ps();
        for (int j = 0; j < T; j++) {
#pragma GCC unroll 6
            for (int r = 0; r < Rows; r++) {
                const __m256 weight = _mm256_broadcast_ss(scores[r] + j);
#pragma GCC unroll 4
                for (int d = 0; d < HD / 8; d++)
                    a[r][d] = _mm256_fmadd_ps(weight, _mm256_load_ps(values[j] + 8 * d), a[r][d]);
            }
        }
#pragma GCC unroll 6
        for (int r = 0; r < Rows; r++) {
            const __m256 inv = _mm256_broadcast_ss(inverse_total + r);
            for (int d = 0; d < HD / 8; d++)
                _mm256_store_ps(attended + (row + r) * W + head * HD + 8 * d,
                                _mm256_mul_ps(a[r][d], inv));
        }
    }
#ifndef PENCIL_FORCE_AVX2
    template <int Rows>
    PENCIL_WIDE_ENTRY void attention_scores512(int row, const Block &block, int head,
                                               const int *query_tokens) {
        for (int tile = 0; tile < TP / 16; tile++) {
            __m512 accum[Rows];
#pragma GCC unroll 6
            for (int r = 0; r < Rows; r++) {
                const float *bias = block.bias[head][query_tokens[row + r]] + tile * 16;
                accum[r] = _mm512_loadu_ps(bias);
            }
            for (int d = 0; d < HD; d++) {
                const __m512 key = _mm512_loadu_ps(keys[tile][d]);
#pragma GCC unroll 6
                for (int r = 0; r < Rows; r++) {
                    const __m512 q = _mm512_set1_ps(query[r][d]);
                    accum[r] = _mm512_fmadd_ps(q, key, accum[r]);
                }
            }
#pragma GCC unroll 6
            for (int r = 0; r < Rows; r++)
                _mm512_storeu_ps(scores[r] + tile * 16, accum[r]);
        }
    }

    template <int Rows> PENCIL_WIDE_ENTRY void attention_values512(int head, int row) {
        static_assert(HD % 16 == 0, "complete AVX-512 value vectors");
        __m512 accum[Rows][HD / 16];
#pragma GCC unroll 6
        for (int r = 0; r < Rows; r++)
            for (int d = 0; d < HD / 16; d++)
                accum[r][d] = _mm512_setzero_ps();
        for (int j = 0; j < T; j++) {
#pragma GCC unroll 6
            for (int r = 0; r < Rows; r++) {
                const __m512 weight = _mm512_set1_ps(scores[r][j]);
#pragma GCC unroll 4
                for (int d = 0; d < HD / 16; d++)
                    accum[r][d] =
                        _mm512_fmadd_ps(weight, _mm512_loadu_ps(values[j] + 16 * d), accum[r][d]);
            }
        }
#pragma GCC unroll 6
        for (int r = 0; r < Rows; r++) {
            const __m512 inv = _mm512_set1_ps(inverse_total[r]);
            for (int d = 0; d < HD / 16; d++)
                _mm512_storeu_ps(attended + (row + r) * W + head * HD + 16 * d,
                                 _mm512_mul_ps(accum[r][d], inv));
        }
    }
#endif

    template <int Rows, bool Wide>
    inline void attend_rows(const Block &block, int head, int first, const int *query_tokens) {
        const __m256 scale = _mm256_set1_ps(1.f / std::sqrt(float(HD)));
        for (int i = 0; i < Rows; i++) {
            const float *token = qkv + (first + i) * 3 * W + head * HD;
            for (int d = 0; d < HD; d += 8)
                _mm256_store_ps(query[i] + d, _mm256_mul_ps(_mm256_load_ps(token + d), scale));
        }
#ifndef PENCIL_FORCE_AVX2
        if constexpr (Wide)
            attention_scores512<Rows>(first, block, head, query_tokens);
        else
#endif
            for (int tile = 0; tile < TP / 16; tile++)
                attention_scores<Rows>(tile, first, block, head, query_tokens);
        for (int i = 0; i < Rows; i++) {
            auto *row = scores[i];
            __m256 top = _mm256_load_ps(row);
            for (int v = 1; v < V; v++)
                top = _mm256_max_ps(top, _mm256_load_ps(row + 8 * v));
            const __m256 peak = _mm256_set1_ps(max8(top));
            __m256 total = _mm256_setzero_ps();
            for (int v = 0; v < V; v++) {
                const __m256 e = exp8(_mm256_max_ps(_mm256_sub_ps(_mm256_load_ps(row + 8 * v), peak),
                                                    _mm256_set1_ps(-87.3f)));
                total = _mm256_add_ps(total, e);
                _mm256_store_ps(row + 8 * v, e);
            }
            // The same normalizer applies to every output lane of the weighted sum.
            inverse_total[i] = 1.f / sum8(total);
        }
#ifndef PENCIL_FORCE_AVX2
        if constexpr (Wide)
            attention_values512<Rows>(head, first);
        else
#endif
            attention_values<Rows>(head, first);
    }
    template <bool Wide, bool ReferenceLayout>
    void attention(const Block &block, int queries, const int *query_tokens) {
        for (int h = 0; h < H; h++) {
            int j = 0;
            if constexpr (!ReferenceLayout) {
                // Transpose eight consecutive keys with register shuffles. As in the
                // scalar tail, write only real tokens and leave the zero padding intact.
                static_assert(HD == 16 && W % 8 == 0, "complete key and value vectors");
                for (; j + 8 <= T; j += 8) {
                    __m256 key[8];
#pragma GCC unroll 8
                    for (int r = 0; r < 8; r++) {
                        const float *token = qkv + (j + r) * 3 * W + h * HD;
                        _mm256_store_ps(values[j + r], _mm256_load_ps(token + 2 * W));
                        _mm256_store_ps(values[j + r] + 8, _mm256_load_ps(token + 2 * W + 8));
                    }
                    for (int d = 0; d < HD; d += 8) {
#pragma GCC unroll 8
                        for (int r = 0; r < 8; r++)
                            key[r] = _mm256_load_ps(qkv + (j + r) * 3 * W + h * HD + W + d);
                        __m256 pairs[8], quads[8];
#pragma GCC unroll 4
                        for (int r = 0; r < 8; r += 2) {
                            pairs[r] = _mm256_unpacklo_ps(key[r], key[r + 1]);
                            pairs[r + 1] = _mm256_unpackhi_ps(key[r], key[r + 1]);
                        }
#pragma GCC unroll 2
                        for (int r = 0; r < 8; r += 4) {
                            quads[r] = _mm256_shuffle_ps(pairs[r], pairs[r + 2], 0x44);
                            quads[r + 1] = _mm256_shuffle_ps(pairs[r], pairs[r + 2], 0xee);
                            quads[r + 2] = _mm256_shuffle_ps(pairs[r + 1], pairs[r + 3], 0x44);
                            quads[r + 3] = _mm256_shuffle_ps(pairs[r + 1], pairs[r + 3], 0xee);
                        }
#pragma GCC unroll 4
                        for (int c = 0; c < 4; c++) {
                            _mm256_store_ps(keys[j / 16][d + c] + j % 16,
                                            _mm256_permute2f128_ps(quads[c], quads[c + 4], 0x20));
                            _mm256_store_ps(keys[j / 16][d + c + 4] + j % 16,
                                            _mm256_permute2f128_ps(quads[c], quads[c + 4], 0x31));
                        }
                    }
                }
            }
            for (; j < T; j++) {
                const float *token = qkv + j * 3 * W + h * HD;
                for (int d = 0; d < HD; d++)
                    keys[j / 16][d][j % 16] = token[W + d];
                for (int d = 0; d < HD; d += 8)
                    _mm256_store_ps(values[j] + d, _mm256_load_ps(token + 2 * W + d));
            }
            int i = 0;
            for (; i + QueryTile <= queries; i += QueryTile)
                attend_rows<QueryTile, Wide>(block, h, i, query_tokens);
            for (; i < queries; i++)
                attend_rows<1, Wide>(block, h, i, query_tokens);
        }
    }
    template <bool Wide>
    void embed(const pencil::EarlyDescriptor &d, pencil::Mask mask, int own, int other) {
        const int drawn = __builtin_popcountll(mask);
        own = std::max(0, std::min(12, own));
        other = std::max(0, std::min(12, other));
        // Chains of two-sided boxes that close into a loop.
        uint32_t two = 0, seen = 0, loops = 0;
        for (int b = 0; b < 25; b++)
            if (d.degree[b] == 2)
                two |= 1u << b;
        for (int start = 0; start < 25; start++) {
            if (!(two >> start & 1) || (seen >> start & 1))
                continue;
            uint32_t group = 1u << start, frontier = group;
            while (frontier) {
                const int a = __builtin_ctz(frontier);
                frontier &= frontier - 1;
                const uint32_t next = uint32_t(d.neighbours[a]) & two & ~group;
                group |= next;
                frontier |= next;
            }
            seen |= group;
            bool closed = true;
            for (uint32_t g = group; g; g &= g - 1)
                closed &= __builtin_popcount(uint32_t(d.neighbours[__builtin_ctz(g)]) & two) == 2;
            if (closed)
                loops |= group;
        }
        float score[67] = {};
        score[0] = own / 13.f;
        score[1] = other / 13.f;
        score[2] = (own - other) / 13.f;
        score[3] = drawn / 60.f;
        score[4] = (60 - drawn) / 60.f;
        score[5 + own] = 1;
        score[18 + other] = 1;
        for (int i = 0; i < 32; i++)
            score[31 + i] = (d.x[i] - weights::state_mean[i]) / weights::state_scale[i];
        score[63 + ((60 - drawn) & 3)] = 1;
        float edge[60][13] = {};
        for (int e = 0; e < 60; e++) {
            const int a = weights::edge_boxes[2 * e], b = weights::edge_boxes[2 * e + 1];
            int low = 9, high = -1;
            for (int box : {a, b})
                if (box < 25) {
                    const int sides = 4 - d.degree[box];
                    low = std::min(low, sides);
                    high = std::max(high, sides);
                }
            edge[e][0] = float(mask >> e & 1);
            edge[e][1] = weights::horizontal[e];
            edge[e][2] = float(b >= 25);
            edge[e][3 + low] = 1;
            edge[e][8 + high] = 1;
        }
        float box[25][10] = {};
        for (int b = 0; b < 25; b++) {
            const int size = d.degree[b] == 2 ? d.sizes[b] : 0;
            box[b][4 - d.degree[b]] = 1;
            box[b][5] = size / 10.f;
            box[b][6] = float(loops >> b & 1);
            box[b][7] = float(size == 1);
            box[b][8] = float(size == 2);
            box[b][9] = float(size >= 3);
        }
        project<Wide>(global_in, score, x, 1);
        project<Wide>(edge_in, &edge[0][0], x + W, 60);
        project<Wide>(box_in, &box[0][0], x + 61 * W, 25);
        add(x, weights::position, T);
    }

  public:
    Network() {
        edge_in.load(weights::edge_w, weights::edge_b);
        box_in.load(weights::box_w, weights::box_b);
        global_in.load(weights::global_w, weights::global_b);
        for (int l = 0; l < D; l++) {
            Block &k = blocks[l];
            k.norm1.load(weights::norm1_w[l], weights::norm1_b[l]);
            k.norm2.load(weights::norm2_w[l], weights::norm2_b[l]);
            k.qkv.load(weights::qkv_w[l], nullptr);
            k.out.load(weights::out_w[l], nullptr);
            k.up.load(weights::up_w[l], weights::up_b[l]);
            k.down.load(weights::down_w[l], weights::down_b[l]);
            for (int h = 0; h < H; h++)
                for (int i = 0; i < T; i++)
                    for (int j = 0; j < TP; j++)
                        k.bias[h][i][j] =
                            j < T ? weights::bias[l][weights::rel[i * T + j] * H + h] : -1e30f;
        }
        norm.load(weights::norm_w, weights::norm_b);
        value0.load(weights::value0_w, weights::value0_b);
        std::memset(keys, 0, sizeof keys);
    }
    // Wide is selected only by HybridNetwork after detection and the startup check.
    template <bool Wide = false, bool ReferenceLayout = false>
    Output evaluate(const pencil::EarlyDescriptor &d, pencil::Mask mask, int own, int other) {
        embed<Wide>(d, mask, own, other);
        int query_tokens[T];
        for (int t = 0; t < T; t++)
            query_tokens[t] = t;
        int rows = T;
        for (int l = 0; l < D; l++) {
            const Block &b = blocks[l];
            b.norm1.apply(x, y, T);
            if (l == D - 1) {
                // Only the global value and legal edge logits are read out. All tokens still supply K/V.
                project<Wide, W, 3 * W>(b.qkv, y, qkv, T);
                rows = 1;
                for (int e = 0; e < 60; e++)
                    if (!(mask >> e & 1)) {
                        query_tokens[rows] = e + 1;
                        if (rows != e + 1) {
                            std::memcpy(x + rows * W, x + (e + 1) * W, W * sizeof(float));
                            std::memcpy(y + rows * W, y + (e + 1) * W, W * sizeof(float));
                        }
                        rows++;
                    }
                project<Wide, 0, W>(b.qkv, y, qkv, rows);
            } else
                project<Wide>(b.qkv, y, qkv, T);
            attention<Wide, ReferenceLayout>(b, rows, query_tokens);
            project<Wide>(b.out, attended, y, rows);
            add(x, y, rows);
            b.norm2.apply(x, y, rows);
            project<Wide>(b.up, y, hidden, rows);
            gelu(hidden, rows * U);
            project<Wide>(b.down, hidden, y, rows);
            add(x, y, rows);
        }
        norm.apply(x, y, rows);
        alignas(32) float h[W];
        project<Wide>(value0, y, h, 1);
        float z = weights::value1_b[0];
        for (int i = 0; i < W; i++)
            z += h[i] / (1.f + std::exp(-h[i])) * weights::value1_w[i];
        Output out;
        out.logit = z;
        out.probability = 1.f / (1.f + std::exp(-(weights::platt_a * z + weights::platt_b)));
        for (int t = 1; t < rows; t++) {
            const float *row = y + t * W;
            __m256 sum = _mm256_setzero_ps();
            for (int i = 0; i < W; i += 8)
                sum = _mm256_fmadd_ps(_mm256_load_ps(row + i), _mm256_loadu_ps(weights::policy_w + i),
                                      sum);
            out.logits[query_tokens[t] - 1] = weights::policy_b[0] + sum8(sum);
        }
        return out;
    }
};
#ifndef PENCIL_FORCE_AVX2
#undef PENCIL_WIDE_ENTRY
#undef PENCIL_WIDE_TARGET
#endif
} // namespace pencil_tf
#pragma GCC pop_options
