#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <utility>

#define CPLX_CUDA_CHECK(expr)                                                  \
    do {                                                                       \
        cudaError_t cplx_err__ = (expr);                                       \
        if (cplx_err__ != cudaSuccess) {                                       \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",             \
                         __FILE__, __LINE__, #expr,                            \
                         cudaGetErrorString(cplx_err__));                      \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

namespace cplx_test {

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            CPLX_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
        }
    }

    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void upload(const T* host_src, std::size_t n) {
        if (n > count_) {
            std::fprintf(stderr, "DeviceBuffer::upload out of bounds (%zu > %zu)\n", n, count_);
            std::abort();
        }
        if (n > 0) {
            CPLX_CUDA_CHECK(cudaMemcpy(ptr_, host_src, n * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void download(T* host_dst, std::size_t n) const {
        if (n > count_) {
            std::fprintf(stderr, "DeviceBuffer::download out of bounds (%zu > %zu)\n", n, count_);
            std::abort();
        }
        if (n > 0) {
            CPLX_CUDA_CHECK(cudaMemcpy(host_dst, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

}  // namespace cplx_test
