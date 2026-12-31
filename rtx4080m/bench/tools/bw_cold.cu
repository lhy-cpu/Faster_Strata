// The engine's probe, as it is (cudaMallocHost 256 MiB, one warm-up copy, 4 timed bursts), then 12 more bursts: how long the link takes to come up.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
int main() {
    const size_t n = 256ull << 20; void *h, *d;
    cudaMallocHost(&h, n); cudaMalloc(&d, n); memset(h, 0, n);
    cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice);
    cudaEvent_t ev[17]; for (auto& e : ev) cudaEventCreate(&e);
    cudaEventRecord(ev[0]);
    for (int b = 0; b < 16; b++) { cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice); cudaEventRecord(ev[b + 1]); }
    cudaEventSynchronize(ev[16]);
    for (int b = 0; b < 16; b++) { float ms; cudaEventElapsedTime(&ms, ev[b], ev[b + 1]); printf("%.1f ", n / (ms * 1e-3) / 1e9); }
    printf("GB/s\n");
}
