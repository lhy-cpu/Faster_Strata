// Micro-benchmark of the engine's CPU trellis rows (TQK6 / TQK7 = Gyro-S experts) on one pinned core.
#include "strata/kernels/cpu/tq_cpu.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace strata::kernels::cpu;
int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 2048, rows = argc > 2 ? std::atoi(argv[2]) : 1024;
    std::mt19937 rng(7);
    for (int type : {145, 146}) {
        const size_t bb = tq_block_bytes(type), row_bytes = bb * (n / 128);
        std::vector<uint8_t> w(row_bytes * rows);
        for (auto& b : w) b = (uint8_t) rng();
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < n / 128; ++i) { uint16_t d = 0x2c00 + (rng() & 0x3ff); std::memcpy(&w[r * row_bytes + i * bb], &d, 2); }
        for (int nt : {1, 2, 4}) {
            std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>((n / 32) * 34));
            std::vector<const void*> ap(nt);
            std::vector<std::vector<float>> o(nt, std::vector<float>(rows));
            std::vector<float*> op(nt);
            for (int t = 0; t < nt; ++t) {
                for (int b = 0; b < n / 32; ++b) {
                    uint16_t d = 0x2000 + (rng() & 0x3ff); std::memcpy(&act[t][b * 34], &d, 2);
                    for (int j = 0; j < 32; ++j) act[t][b * 34 + 2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
                }
                ap[t] = act[t].data(); op[t] = o[t].data();
            }
            for (TqIsa isa : {TqIsa::avx2}) {
                tq_rows(isa, type, w.data(), row_bytes, n, ap.data(), nt, op.data(), 0, rows);   // warm
                int iters = 0; double best = 1e30;
                for (int rep = 0; rep < 7; ++rep) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int k = 0; k < 20; ++k) tq_rows(isa, type, w.data(), row_bytes, n, ap.data(), nt, op.data(), 0, rows);
                    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20;
                    best = std::min(best, s); ++iters;
                }
                const double blocks = (double) rows * (n / 128);
                std::printf("type %d (%s) nt=%d %s: %.1f ns/block (%.1f ns per block-token), %.2f GB/s of weights\n", type,
                            type == 145 ? "TQK6" : "TQK7", nt, tq_isa_name(isa), best / blocks * 1e9, best / blocks / nt * 1e9,
                            (double) w.size() / best / 1e9);
            }
        }
    }
    float chk = 0; (void) chk;
    return 0;
}
