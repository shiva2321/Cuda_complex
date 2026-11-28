#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

__global__ void write_42_kernel(int* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = 42;
    }
}

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

int main() {
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    int* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(int)));
    write_42_kernel<<<1, 1>>>(d_out);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    int h_out = 0;
    CHECK_CUDA(cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_out));

    if (h_out != 42) {
        std::fprintf(stderr, "Expected 42, got %d\n", h_out);
        return 1;
    }

    std::printf("%s %d.%d\nOK\n", prop.name, prop.major, prop.minor);
    return 0;
}
