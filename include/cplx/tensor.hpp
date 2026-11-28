#pragma once

#include <cplx/c_api.h>
#include <cplx/type.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cplx {

template <typename T>
struct dtype_traits;

template <>
struct dtype_traits<__half> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_F16;
};
template <>
struct dtype_traits<__nv_bfloat16> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_BF16;
};
template <>
struct dtype_traits<float> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_F32;
};
template <>
struct dtype_traits<double> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_F64;
};
template <>
struct dtype_traits<chalf> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_CHALF;
};
template <>
struct dtype_traits<cbf16> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_CBF16;
};
template <>
struct dtype_traits<cfloat> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_CFLOAT;
};
template <>
struct dtype_traits<cdouble> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_CDOUBLE;
};
template <>
struct dtype_traits<int32_t> {
    static constexpr cplx_dtype_t value = CPLX_DTYPE_I32;
};

template <typename T>
inline constexpr int32_t k_max_tensor_rank = 8;

template <typename T>
struct tensor_view {
    using element_type = T;
    static constexpr int32_t max_rank = k_max_tensor_rank<T>;

    T* data = nullptr;
    int32_t ndim = 0;
    int64_t shape[8] = {};
    int64_t strides[8] = {};
    int32_t device_id = 0;

    static tensor_view contiguous_1d(T* ptr, int64_t n, int32_t dev = 0) noexcept {
        tensor_view v;
        v.data = ptr;
        v.ndim = 1;
        v.shape[0] = n;
        v.strides[0] = 1;
        v.device_id = dev;
        return v;
    }

    static tensor_view contiguous_2d(T* ptr, int64_t r, int64_t c, int32_t dev = 0) noexcept {
        tensor_view v;
        v.data = ptr;
        v.ndim = 2;
        v.shape[0] = r;
        v.shape[1] = c;
        v.strides[0] = c;
        v.strides[1] = 1;
        v.device_id = dev;
        return v;
    }

    static tensor_view contiguous_3d(T* ptr, int64_t d0, int64_t d1, int64_t d2, int32_t dev = 0) noexcept {
        tensor_view v;
        v.data = ptr;
        v.ndim = 3;
        v.shape[0] = d0;
        v.shape[1] = d1;
        v.shape[2] = d2;
        v.strides[0] = d1 * d2;
        v.strides[1] = d2;
        v.strides[2] = 1;
        v.device_id = dev;
        return v;
    }

    [[nodiscard]] int64_t numel() const {
        if (ndim == 0) {
            return data == nullptr ? 0 : 1;
        }
        int64_t total = 1;
        for (int32_t i = 0; i < ndim; ++i) {
            if (shape[i] < 0) {
                throw std::invalid_argument("tensor_view: negative shape dimension");
            }
            if (shape[i] == 0) {
                return 0;
            }
            if (total > std::numeric_limits<int64_t>::max() / shape[i]) {
                throw std::overflow_error("tensor_view::numel int64 overflow");
            }
            total *= shape[i];
        }
        return total;
    }

    [[nodiscard]] bool is_contiguous() const noexcept {
        if (ndim <= 0) {
            return true;
        }
        for (int32_t i = 0; i < ndim; ++i) {
            if (shape[i] == 0) {
                return true;
            }
        }
        int64_t expected = 1;
        for (int32_t i = ndim - 1; i >= 0; --i) {
            if (shape[i] != 1 && strides[i] != expected) {
                return false;
            }
            expected *= shape[i];
        }
        return true;
    }

    [[nodiscard]] bool is_aligned(std::size_t alignment) const noexcept {
        return (reinterpret_cast<std::uintptr_t>(data) % alignment) == 0;
    }

    [[nodiscard]] cplx_tensor_desc_t to_desc() const noexcept {
        cplx_tensor_desc_t d{};
        d.data = const_cast<std::remove_const_t<T>*>(data);
        d.ndim = ndim;
        d.dtype = static_cast<int32_t>(dtype_traits<std::remove_const_t<T>>::value);
        d.shape = shape;
        d.strides = strides;
        d.device_id = device_id;
        return d;
    }
};

template <typename T>
struct planar_view {
    tensor_view<T> re;
    tensor_view<T> im;
};

}  // namespace cplx
