#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
static double t(void* d, void* h, size_t n, cudaStream_t s) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, s); cudaEventRecord(a, s);
    for (int i = 0; i < 8; i++) cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, s);
    cudaEventRecord(b, s); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
    return 8.0 * n / (ms * 1e-3) / 1e9;
}
int main(int argc, char** argv) {
    const size_t n = 256ull << 20; void *h, *d;
    cudaMallocHost(&h, n); cudaMalloc(&d, n);
    if (argc > 1) { void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (argv[1][0] == 'h') madvise(m, n, MADV_HUGEPAGE);
        memset(m, 1, n); printf("register: %d\n", (int)cudaHostRegister(m, n, cudaHostRegisterPortable));
        if (argv[1][1] == 'r') { void* d2; cudaMalloc(&d2, n); printf("registered buf itself: %.1f\n", t(d2, m, n, 0)); } }
    cudaStream_t nb; cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking);
    memset(h, 0, n); printf("zeros:   legacy %.1f  nonblocking %.1f\n", t(d, h, n, 0), t(d, h, n, nb));
    memset(h, 1, n); printf("ones:    legacy %.1f  nonblocking %.1f\n", t(d, h, n, 0), t(d, h, n, nb));
    for (size_t i = 0; i < n; i++) ((unsigned char*)h)[i] = (unsigned char)(i * 2654435761u >> 13);
    printf("random:  legacy %.1f  nonblocking %.1f\n", t(d, h, n, 0), t(d, h, n, nb));
    memset(h, 0, n); printf("zeros:   legacy %.1f  nonblocking %.1f\n", t(d, h, n, 0), t(d, h, n, nb));
}
