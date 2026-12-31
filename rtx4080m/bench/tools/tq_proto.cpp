// Prototype TQK6/TQK7 AVX2 row kernels vs the engine's (bit-exact check + timing). One pinned core.
#include "strata/kernels/cpu/tq_cpu.hpp"
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace strata::kernels::cpu;
using tq_detail::TqAct;

static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
static inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

template <int KB> struct Sh {   // per sub-block k: byte base, pshufb mask, shift vector for states 8k..8k+7
    int base[4]; __m256i mask[4], shift[4];
    Sh() {
        for (int k = 0; k < 4; ++k) {
            int bmin = 1 << 30;
            for (int i = 0; i < 8; ++i) { int t = 8 * k + i, off = (31 - t) * KB; bmin = std::min(bmin, off >> 3); }
            base[k] = bmin;
            alignas(32) int8_t m[32]; alignas(32) int32_t s[8];
            for (int i = 0; i < 8; ++i) {
                int t = 8 * k + i, off = (31 - t) * KB, b = (off >> 3) - bmin;
                for (int j = 0; j < 4; ++j) m[4 * i + j] = (int8_t) (b + j);   // lane-local: both lanes hold the same 16 bytes
                s[i] = off & 7;
            }
            mask[k] = _mm256_load_si256((const __m256i*) m); shift[k] = _mm256_load_si256((const __m256i*) s);
        }
    }
};

template <int KB> static inline __m256i states8(const uint8_t* tmp, const Sh<KB>& S, int k) {
    const __m256i v = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (tmp + S.base[k])));
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_shuffle_epi8(v, S.mask[k]), S.shift[k]), _mm256_set1_epi32(0x7fff));
}

template <bool VNNI>
static inline void tokens(const __m256i* wv, const TqAct* const* a, int nt, int i, float dxs, __m128* acc) {
    const __m128 dx = _mm_set1_ps(dxs);
    for (int t = 0; t < nt; ++t) {
        const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
        __m256i p0, p1, p2, p3;
        if constexpr (VNNI) {
            p0 = _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(wv[0], _mm256_load_si256(q + 0)), wv[1], _mm256_load_si256(q + 1));
            p1 = _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(wv[2], _mm256_load_si256(q + 2)), wv[3], _mm256_load_si256(q + 3));
            p2 = _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(wv[4], _mm256_load_si256(q + 4)), wv[5], _mm256_load_si256(q + 5));
            p3 = _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(wv[6], _mm256_load_si256(q + 6)), wv[7], _mm256_load_si256(q + 7));
        } else {
            p0 = _mm256_add_epi32(_mm256_madd_epi16(wv[0], _mm256_load_si256(q + 0)), _mm256_madd_epi16(wv[1], _mm256_load_si256(q + 1)));
            p1 = _mm256_add_epi32(_mm256_madd_epi16(wv[2], _mm256_load_si256(q + 2)), _mm256_madd_epi16(wv[3], _mm256_load_si256(q + 3)));
            p2 = _mm256_add_epi32(_mm256_madd_epi16(wv[4], _mm256_load_si256(q + 4)), _mm256_madd_epi16(wv[5], _mm256_load_si256(q + 5)));
            p3 = _mm256_add_epi32(_mm256_madd_epi16(wv[6], _mm256_load_si256(q + 6)), _mm256_madd_epi16(wv[7], _mm256_load_si256(q + 7)));
        }
        const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
        const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i)), acc[t]);
    }
}

// MODE 3: shuffle states + vpgatherdq from the 256 KiB table; MODE 4: hash + 8 KiB codebook + vpgatherdd
template <int KB, int MODE, bool VNNI>
void rows(const int16_t* tab, const int32_t* cb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0, int r1) {
    static const Sh<KB> S;
    constexpr int NB = 4 * KB; constexpr size_t bsz = 2 + NB;
    const int nb = n / 128;
    alignas(32) uint8_t tmp[64] = {};
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[8];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz; const uint8_t* qs = blk + 2;
            std::memcpy(tmp, qs, NB); std::memcpy(tmp + NB, qs, 8);   // circular view: windows past the end read the start
            __m256i wv[8];
            for (int k = 0; k < 4; ++k) {
                const __m256i st = states8<KB>(tmp, S, k);
                if constexpr (MODE == 3) {
                    wv[2 * k] = _mm256_i32gather_epi64((const long long*) tab, _mm256_castsi256_si128(st), 8);
                    wv[2 * k + 1] = _mm256_i32gather_epi64((const long long*) tab, _mm256_extracti128_si256(st, 1), 8);
                } else {
                    const __m256i h = _mm256_mullo_epi32(st, _mm256_set1_epi32((int) 0x9e3779b1u));
                    const __m256i g0 = _mm256_i32gather_epi32(cb, _mm256_srli_epi32(h, 21), 4);
                    const __m256i g1 = _mm256_i32gather_epi32(cb, _mm256_and_si256(_mm256_srli_epi32(h, 10), _mm256_set1_epi32(2047)), 4);
                    const __m256i lo = _mm256_unpacklo_epi32(g0, g1), hi = _mm256_unpackhi_epi32(g0, g1);
                    wv[2 * k] = _mm256_permute2x128_si256(lo, hi, 0x20);
                    wv[2 * k + 1] = _mm256_permute2x128_si256(lo, hi, 0x31);
                }
            }
            uint16_t d; std::memcpy(&d, blk, 2);
            tokens<VNNI>(wv, a, nt, i, h2f(d), acc);
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4]; _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

// MODE 5: scalar states, scalar hash, 8 KiB codebook (L1) -> 64-bit rows through a small stack buffer
template <int KB>
void rows5(const int32_t* cb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0, int r1) {
    constexpr int NB = 4 * KB; constexpr size_t bsz = 2 + NB;
    const int nb = n / 128;
    alignas(32) uint8_t tmp[64] = {};
    alignas(32) uint64_t qv[32];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[8];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz; const uint8_t* qs = blk + 2;
            std::memcpy(tmp, qs, NB); std::memcpy(tmp + NB, qs, 8);
#pragma GCC unroll 32
            for (int t = 0; t < 32; ++t) {
                const int off = (31 - t) * KB;
                const uint32_t st = (ld32(tmp + (off >> 3)) >> (off & 7)) & 0x7fffu;
                const uint32_t h = st * 0x9e3779b1u;
                qv[t] = (uint64_t) (uint32_t) cb[h >> 21] | ((uint64_t) (uint32_t) cb[(h >> 10) & 2047u] << 32);
            }
            __m256i wv[8];
            for (int m = 0; m < 8; ++m) wv[m] = _mm256_load_si256((const __m256i*) (qv + 4 * m));
            uint16_t d; std::memcpy(&d, blk, 2);
            tokens<false>(wv, a, nt, i, h2f(d), acc);
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4]; _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

int main(int argc, char** argv) {
    const int n = 2048, rows_n = 1024;
    std::mt19937 rng(7);
    const int16_t* tab = tq_state_table();
    alignas(64) static int32_t cb[2048]; std::vector<int> seen(2048, 0);
    for (uint32_t s = 0; s < 32768; ++s) {
        const uint32_t xh = s * 0x9e3779b1u, p[2] = {xh >> 21, (xh >> 10) & 2047u};
        for (int h = 0; h < 2; ++h) { int32_t v; std::memcpy(&v, tab + 4 * s + 2 * h, 4); if (seen[p[h]] && cb[p[h]] != v) { std::printf("codebook mismatch\n"); return 1; } cb[p[h]] = v; seen[p[h]] = 1; }
    }
    int miss = 0; for (int v : seen) miss += !v; std::printf("codebook points covered: %d of 2048\n", 2048 - miss);
    for (int type : {145, 146}) {
        const int KB = type == 145 ? 6 : 7; const size_t bb = tq_block_bytes(type), row_bytes = bb * (n / 128);
        std::vector<uint8_t> w(row_bytes * rows_n + 64);
        for (auto& b : w) b = (uint8_t) rng();
        for (int r = 0; r < rows_n; ++r) for (int i = 0; i < n / 128; ++i) { uint16_t d = 0x2c00 + (rng() & 0x3ff); std::memcpy(&w[r * row_bytes + i * bb], &d, 2); }
        for (int nt : {1, 2}) {
            std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>((n / 32) * 34)); std::vector<const void*> ap(nt);
            std::vector<TqAct*> ua(nt);
            for (int t = 0; t < nt; ++t) {
                for (int b = 0; b < n / 32; ++b) { uint16_t d = 0x2000 + (rng() & 0x3ff); std::memcpy(&act[t][b * 34], &d, 2);
                    for (int j = 0; j < 32; ++j) act[t][b * 34 + 2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127); }
                ap[t] = act[t].data(); ua[t] = (TqAct*) std::aligned_alloc(64, sizeof(TqAct)); tq_detail::unpack_act(ap[t], n, *ua[t]);
            }
            std::vector<std::vector<float>> ref(nt, std::vector<float>(rows_n)), got(nt, std::vector<float>(rows_n));
            std::vector<float*> rp(nt), gp(nt); for (int t = 0; t < nt; ++t) { rp[t] = ref[t].data(); gp[t] = got[t].data(); }
            auto time = [&](auto fn) { fn(); double best = 1e30; for (int rep = 0; rep < 7; ++rep) { auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < 20; ++k) fn(); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20); }
                return best / ((double) rows_n * (n / 128)) * 1e9; };
            const double t_ref = time([&] { tq_rows(TqIsa::avx2, type, w.data(), row_bytes, n, ap.data(), nt, rp.data(), 0, rows_n); });
            auto check = [&]() { return std::memcmp(ref[0].data(), got[0].data(), rows_n * 4) == 0 && (nt < 2 || std::memcmp(ref[1].data(), got[1].data(), rows_n * 4) == 0); };
            const TqAct* const* A = ua.data();
            double tv[4]; bool ok[4];
            tv[0] = time([&] { (KB == 6 ? rows<6, 3, false> : rows<7, 3, false>)(tab, cb, w.data(), row_bytes, n, A, nt, gp.data(), 0, rows_n); }); ok[0] = check();
            tv[1] = time([&] { (KB == 6 ? rows<6, 3, true> : rows<7, 3, true>)(tab, cb, w.data(), row_bytes, n, A, nt, gp.data(), 0, rows_n); }); ok[1] = check();
            tv[2] = time([&] { (KB == 6 ? rows<6, 4, false> : rows<7, 4, false>)(tab, cb, w.data(), row_bytes, n, A, nt, gp.data(), 0, rows_n); }); ok[2] = check();
            tv[3] = time([&] { (KB == 6 ? rows<6, 4, true> : rows<7, 4, true>)(tab, cb, w.data(), row_bytes, n, A, nt, gp.data(), 0, rows_n); }); ok[3] = check();
            const double t5 = time([&] { (KB == 6 ? rows5<6> : rows5<7>)(cb, w.data(), row_bytes, n, A, nt, gp.data(), 0, rows_n); }); const bool ok5 = check();
            if (std::getenv("ONLY5")) { std::printf("TQK%d nt=%d ns/block: engine %.1f | V5 codebook-L1 scalar %.1f%s\n", KB, nt, t_ref, t5, ok5 ? "" : " MISMATCH"); continue; }
            std::printf("TQK%d nt=%d ns/block: V5 %.1f%s | engine %.1f | V3 shuffle+gatherdq %.1f%s | V3+VNNI %.1f%s | V4 codebook %.1f%s | V4+VNNI %.1f%s\n", KB, nt, t5, ok5 ? "" : " MISMATCH", t_ref,
                        tv[0], ok[0] ? "" : " MISMATCH", tv[1], ok[1] ? "" : " MISMATCH", tv[2], ok[2] ? "" : " MISMATCH", tv[3], ok[3] ? "" : " MISMATCH");
        }
    }
    return 0;
}
