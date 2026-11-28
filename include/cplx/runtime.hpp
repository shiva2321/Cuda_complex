#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace cplx {

class cuda_error : public std::runtime_error {
public:
    cuda_error(cudaError_t code, const char* expr, const char* file, int line)
        : std::runtime_error(
              std::string(file) + ":" + std::to_string(line) + ": `" + expr +
              "` failed: " + cudaGetErrorString(code) + " (" + std::to_string(static_cast<int>(code)) + ")")
        , code_(code) {}

    [[nodiscard]] cudaError_t code() const noexcept { return code_; }

private:
    cudaError_t code_;
};

#define CPLX_CUDA_CHECK(expr)                                                \
    do {                                                                     \
        const cudaError_t _cplx_err = (expr);                                \
        if (_cplx_err != cudaSuccess) {                                      \
            throw ::cplx::cuda_error(_cplx_err, #expr, __FILE__, __LINE__);  \
        }                                                                    \
    } while (false)

class cuda_stream {
public:
    cuda_stream() = default;

    explicit cuda_stream(unsigned int flags, int priority = 0) {
        if (priority != 0) {
            CPLX_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, flags, priority));
        } else {
            CPLX_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
        }
        owned_ = true;
    }

    static cuda_stream wrap(cudaStream_t raw) noexcept {
        cuda_stream s;
        s.stream_ = raw;
        s.owned_ = false;
        return s;
    }

    ~cuda_stream() { reset(); }

    cuda_stream(const cuda_stream&) = delete;
    cuda_stream& operator=(const cuda_stream&) = delete;

    cuda_stream(cuda_stream&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr))
        , owned_(std::exchange(other.owned_, false)) {}

    cuda_stream& operator=(cuda_stream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
            owned_ = std::exchange(other.owned_, false);
        }
        return *this;
    }

    void reset() noexcept {
        if (owned_ && stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
        stream_ = nullptr;
        owned_ = false;
    }

    void synchronize() const { CPLX_CUDA_CHECK(cudaStreamSynchronize(stream_)); }
    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
    bool owned_ = false;
};

class cuda_event {
public:
    explicit cuda_event(unsigned int flags = cudaEventDefault) {
        CPLX_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }

    ~cuda_event() {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
        }
    }

    cuda_event(const cuda_event&) = delete;
    cuda_event& operator=(const cuda_event&) = delete;

    cuda_event(cuda_event&& other) noexcept
        : event_(std::exchange(other.event_, nullptr)) {}

    cuda_event& operator=(cuda_event&& other) noexcept {
        if (this != &other) {
            if (event_ != nullptr) {
                cudaEventDestroy(event_);
            }
            event_ = std::exchange(other.event_, nullptr);
        }
        return *this;
    }

    void record(cudaStream_t stream = nullptr) const {
        CPLX_CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void synchronize() const { CPLX_CUDA_CHECK(cudaEventSynchronize(event_)); }

    [[nodiscard]] float elapsed_ms(const cuda_event& end) const {
        float ms = 0.0f;
        CPLX_CUDA_CHECK(cudaEventElapsedTime(&ms, event_, end.event_));
        return ms;
    }

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

template <typename T>
class device_buffer {
public:
    device_buffer() = default;

    explicit device_buffer(std::size_t count) { allocate(count); }

    ~device_buffer() { reset(); }

    device_buffer(const device_buffer&) = delete;
    device_buffer& operator=(const device_buffer&) = delete;

    device_buffer(device_buffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr))
        , size_(std::exchange(other.size_, 0)) {}

    device_buffer& operator=(device_buffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void allocate(std::size_t count) {
        reset();
        if (count == 0) {
            return;
        }
        T* p = nullptr;
        CPLX_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        ptr_ = p;
        size_ = count;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
        ptr_ = nullptr;
        size_ = 0;
    }

    void copy_from_host(const T* host_src, std::size_t count, cudaStream_t stream = nullptr) {
        if (count > size_) {
            throw std::out_of_range("device_buffer::copy_from_host exceeds allocation size");
        }
        if (count == 0) {
            return;
        }
        if (stream == nullptr) {
            CPLX_CUDA_CHECK(cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
        } else {
            CPLX_CUDA_CHECK(cudaMemcpyAsync(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        }
    }

    void copy_to_host(T* host_dst, std::size_t count, cudaStream_t stream = nullptr) const {
        if (count > size_) {
            throw std::out_of_range("device_buffer::copy_to_host exceeds allocation size");
        }
        if (count == 0) {
            return;
        }
        if (stream == nullptr) {
            CPLX_CUDA_CHECK(cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        } else {
            CPLX_CUDA_CHECK(cudaMemcpyAsync(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        }
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace cplx
