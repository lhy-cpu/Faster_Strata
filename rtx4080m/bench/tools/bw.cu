// H2D bandwidth: pinned (cudaMallocHost), registered (cudaHostRegister of malloc'd/huge pages), sizes 2..256 MiB, 1 and 2 streams.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
static double run(void* h, void* d, size_t sz, int reps, int nstreams) {
    cudaStream_t s[4]; for (int i = 0; i < nstreams; i++) cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    size_t part = sz / nstreams;
    cudaMemcpyAsync(d, h, sz, cudaMemcpyHostToDevice, s[0]); cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) for (int i = 0; i < nstreams; i++)
        cudaMemcpyAsync((char*)d + i * part, (char*)h + i * part, part, cudaMemcpyHostToDevice, s[i]);
    for (int i = 0; i < nstreams; i++) cudaStreamSynchronize(s[i]);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return (double)sz * reps / (ms / 1e3) / 1e9;
}
int main() {
    size_t max = 256ull << 20; void* d; cudaMalloc(&d, max);
    void* p; cudaMallocHost(&p, max); memset(p, 1, max);
    void* m = mmap(nullptr, max, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(m, max, MADV_HUGEPAGE); memset(m, 1, max); cudaHostRegister(m, max, cudaHostRegisterPortable);
    for (size_t sz : {2ull << 20, 8ull << 20, 32ull << 20, 128ull << 20, 256ull << 20}) {
        int reps = (int)((2ull << 30) / sz);
        printf("%4zu MiB  mallocHost %5.1f GB/s  2str %5.1f | registered(THP) %5.1f GB/s  2str %5.1f\n", sz >> 20,
               run(p, d, sz, reps, 1), run(p, d, sz, reps, 2), run(m, d, sz, reps, 1), run(m, d, sz, reps, 2));
    }
    return 0;
}
