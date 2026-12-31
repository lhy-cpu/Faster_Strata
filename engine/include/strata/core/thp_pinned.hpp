// strata/core/thp_pinned.hpp - pinned host memory on 2 MiB transparent huge pages (Linux CUDA), for the buffers the GPU reads in bulk.
//
// RTX4080M-32G fork.  On a box whose IOMMU translates DMA (Intel VT-d on, the distro default on many laptops: /sys/class/iommu/dmar0), every
// host page the GPU reads costs an IOTLB entry, and with 4 KB pages the link carries about half of what it can.  Measured on an RTX 4080
// Laptop GPU (PCIe 4.0 x16, i9-13900HX, Ubuntu 24.04, driver 595), 256 MiB host->device copies:
//   cudaMallocHost / cudaHostAlloc (4 KB pages)                          12.7 GB/s
//   mmap 2 MiB-aligned + MADV_HUGEPAGE + cudaHostRegister (THP backed)   23.9 GB/s
// The expert arena already takes the second form (pinned.cu); the KV host copy and the PCIe probe took the first.  These helpers give
// them the second.  An allocation from here lives as long as the process (the KV copy) or is freed with thp_pinned_free.
//
//   STRATA_THP_PINNED=0   every caller takes its earlier allocation (cudaHostAlloc / cudaMallocHost)
#pragma once

#if !defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#define STRATA_HAVE_THP_PINNED 1
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

inline bool thp_pinned_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_THP_PINNED");
        if (v != nullptr && v[0] == '0') return false;
        char line[128] = {0};
        std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
        if (f == nullptr) return false;
        const bool got = std::fgets(line, sizeof line, f) != nullptr;
        std::fclose(f);
        return got && std::strstr(line, "[never]") == nullptr;
    }();
    return on;
}

/// bytes in free blocks of 2 MiB or more (/proc/buddyinfo, order >= 9): what MADV_HUGEPAGE gets without compaction (pinned.cu's #2126 rule)
inline uint64_t thp_free_huge_bytes() {
    uint64_t total = 0;
    if (std::FILE* f = std::fopen("/proc/buddyinfo", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            const char* q = std::strstr(line, "zone");
            if (q == nullptr) continue;
            q += 4;
            while (*q == ' ') ++q;
            while (*q != '\0' && *q != ' ') ++q;
            for (int o = 0; o < 11; ++o) {
                char* e = nullptr;
                const unsigned long long v = std::strtoull(q, &e, 10);
                if (e == q) break;
                if (o >= 9) total += v * (4096ull << o);
                q = e;
            }
        }
        std::fclose(f);
    }
    return total;
}

/// The share of [p, p + bytes) that transparent huge pages back now (/proc/self/smaps, AnonHugePages of the mapping that holds p).
inline double thp_backed_share(const void* p, uint64_t bytes) {
    std::FILE* f = std::fopen("/proc/self/smaps", "r");
    if (f == nullptr || bytes == 0) {
        if (f) std::fclose(f);
        return 0.0;
    }
    char line[512];
    bool in = false;
    unsigned long long huge_kb = 0;
    const uintptr_t a = (uintptr_t) p;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long long lo = 0, hi = 0;
        if (std::sscanf(line, "%llx-%llx ", &lo, &hi) == 2 && std::strchr(line, '-') != nullptr && line[0] != ' ') {
            if (in) break;
            in = a >= lo && a < hi;
            continue;
        }
        if (in && std::strncmp(line, "AnonHugePages:", 14) == 0) huge_kb = std::strtoull(line + 14, nullptr, 10);
    }
    std::fclose(f);
    return (double) (huge_kb << 10) / (double) bytes;
}

/// A 2 MiB-aligned anonymous mapping with MADV_HUGEPAGE, registered with `register_flags` (cudaHostRegister*).  nullptr when THP is off,
/// when less than the mapping is free in 2 MiB blocks (the request would compact on every fault), or when CUDA refuses the registration.
inline void* thp_pinned_alloc(uint64_t bytes, unsigned register_flags) {
    if (bytes == 0 || !thp_pinned_enabled()) return nullptr;
    constexpr uint64_t kAlign = 2ull << 20;
    const uint64_t size = (bytes + kAlign - 1) & ~(kAlign - 1);
    if (thp_free_huge_bytes() < size) return nullptr;
    const uint64_t padded = size + kAlign;
    void* raw = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t start = (uintptr_t) raw;
    const uintptr_t aligned = (start + kAlign - 1) & ~(uintptr_t) (kAlign - 1);
    if (aligned > start) munmap(raw, aligned - start);
    const uintptr_t end = aligned + size, raw_end = start + padded;
    if (raw_end > end) munmap((void*) end, raw_end - end);
    void* p = (void*) aligned;
    (void) madvise(p, size, MADV_HUGEPAGE);
    std::memset(p, 0, size);   // fault every page in now, as huge pages (cudaHostRegister would fault them one 4 KB page at a time)
    if (cudaHostRegister(p, size, register_flags) != cudaSuccess) {
        (void) cudaGetLastError();
        munmap(p, size);
        return nullptr;
    }
    return p;
}

inline void thp_pinned_free(void* p, uint64_t bytes) {
    if (p == nullptr) return;
    constexpr uint64_t kAlign = 2ull << 20;
    (void) cudaHostUnregister(p);
    munmap(p, (bytes + kAlign - 1) & ~(kAlign - 1));
}

}  // namespace strata::core
#endif
