// A one-kernel program to check that Nsight Compute can read the GPU's performance counters (no model involved).
#include <cuda_runtime.h>
#include <cstdio>
__global__ void copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = a[i];
}
int main() {
    const size_t n = (256ull << 20) / sizeof(float4);
    float4 *a, *b;
    cudaMalloc(&a, n * sizeof(float4)); cudaMalloc(&b, n * sizeof(float4));
    copy<<<58 * 8, 256>>>(a, b, n);
    cudaError_t e = cudaDeviceSynchronize();
    std::printf("copy kernel: %s\n", cudaGetErrorString(e));
    return e != cudaSuccess;
}
