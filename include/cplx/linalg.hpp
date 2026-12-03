#pragma once

/**
 * Optional header-only runtime loader for cuBLAS and cuFFT (zero compile-time
 * dependency on cublas.lib / cufft.lib). Designed to wrap existing NVIDIA
 * libraries in pure C++ with RAII handle lifetime and explicit aliasing checks
 * (e.g., cuFFT work area).
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace cplx::linalg {

namespace detail {

#if defined(_WIN32)
using lib_handle_t = HMODULE;
inline lib_handle_t open_shared(const char* name) noexcept {
    // Prefer explicit CUDA_PATH locations over unqualified search to prevent CWD DLL planting.
    const char* cuda_path = std::getenv("CUDA_PATH");
    if (cuda_path && cuda_path[0] != '\0') {
        const std::string base(cuda_path);
        const std::string p1 = base + "\\bin\\x64\\" + name;
        if (HMODULE h = LoadLibraryExA(p1.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) {
            return h;
        }
        const std::string p2 = base + "\\bin\\" + name;
        if (HMODULE h = LoadLibraryExA(p2.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) {
            return h;
        }
    }
    // Search trusted default directories (application dir, System32, added DLL dirs) without CWD first.
    if (HMODULE h = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
        return h;
    }
    // Fallback for environments where CUDA lives only on PATH (e.g., conda/venv torch\lib).
    return LoadLibraryA(name);
}
inline void* sym_shared(lib_handle_t h, const char* sym) noexcept {
    return reinterpret_cast<void*>(GetProcAddress(h, sym));
}
inline void close_shared(void* raw) noexcept {
    if (raw) {
        FreeLibrary(reinterpret_cast<HMODULE>(raw));
    }
}
#else
using lib_handle_t = void*;
inline lib_handle_t open_shared(const char* name) noexcept {
    if (void* h = dlopen(name, RTLD_LAZY)) {
        return h;
    }
    const char* cuda_path = std::getenv("CUDA_PATH");
    if (cuda_path && cuda_path[0] != '\0') {
        const std::string base(cuda_path);
        const std::string p1 = base + "/lib64/" + name;
        if (void* h = dlopen(p1.c_str(), RTLD_LAZY)) {
            return h;
        }
        const std::string p2 = base + "/targets/x86_64-linux/lib/" + name;
        if (void* h = dlopen(p2.c_str(), RTLD_LAZY)) {
            return h;
        }
    }
    return nullptr;
}
inline void* sym_shared(lib_handle_t h, const char* sym) noexcept { return dlsym(h, sym); }
inline void close_shared(void* raw) noexcept {
    if (raw) {
        dlclose(raw);
    }
}
#endif

template <std::size_t N>
inline std::shared_ptr<void> open_first_raii(const char* const (&candidates)[N]) noexcept {
    for (const char* name : candidates) {
        if (auto h = open_shared(name)) {
            return std::shared_ptr<void>(reinterpret_cast<void*>(h), &close_shared);
        }
    }
    return {};
}

inline bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return (a0 < b0) ? ((b0 - a0) < a_bytes) : ((a0 - b0) < b_bytes);
}

}  // namespace detail

// Minimal cuBLAS C ABI constants (stable across CUDA 11/12/13)
struct cublas_api {
    using handle_t = void*;
    using status_t = int32_t;

    enum {
        CUBLAS_OP_N = 0,
        CUBLAS_OP_T = 1,
        CUBLAS_OP_C = 2,
        CUDA_R_16F = 2,
        CUDA_R_16BF = 14,
        CUDA_R_32F = 0,
        CUDA_C_32F = 4,
        CUDA_R_64F = 1,
        CUDA_C_64F = 5,
        CUBLAS_COMPUTE_16F = 64,
        CUBLAS_COMPUTE_32F = 68,
        CUBLAS_COMPUTE_32F_FAST_16F = 74,
        CUBLAS_COMPUTE_32F_FAST_16BF = 75,
        CUBLAS_COMPUTE_32F_FAST_TF32 = 77,
        CUBLAS_GEMM_DEFAULT = -1,
    };

    using create_fn = status_t (*)(handle_t*);
    using destroy_fn = status_t (*)(handle_t);
    using set_stream_fn = status_t (*)(handle_t, cudaStream_t);
    using gemm_ex_fn = status_t (*)(handle_t, int, int, int, int, int,
                                   const void*, const void*, int, int,
                                   const void*, int, int,
                                   const void*, void*, int, int,
                                   int, int);

    std::shared_ptr<void> lib;
    create_fn create = nullptr;
    destroy_fn destroy = nullptr;
    set_stream_fn set_stream = nullptr;
    gemm_ex_fn gemm_ex = nullptr;

    static cublas_api try_load() noexcept {
        cublas_api api{};
#if defined(_WIN32)
        static constexpr const char* kNames[] = {
            "cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"};
#else
        static constexpr const char* kNames[] = {
            "libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"};
#endif
        api.lib = detail::open_first_raii(kNames);
        if (!api.lib) return api;
        auto h = reinterpret_cast<detail::lib_handle_t>(api.lib.get());
        api.create = reinterpret_cast<create_fn>(detail::sym_shared(h, "cublasCreate_v2"));
        api.destroy = reinterpret_cast<destroy_fn>(detail::sym_shared(h, "cublasDestroy_v2"));
        api.set_stream = reinterpret_cast<set_stream_fn>(detail::sym_shared(h, "cublasSetStream_v2"));
        api.gemm_ex = reinterpret_cast<gemm_ex_fn>(detail::sym_shared(h, "cublasGemmEx"));
        return api;
    }

    [[nodiscard]] bool available() const noexcept {
        return static_cast<bool>(lib) && create && destroy && set_stream && gemm_ex;
    }
};

// Minimal cuFFT C ABI wrapper with work-area aliasing check (CUDA 13.5 bug mitigation)
struct cufft_api {
    using handle_t = int;
    using result_t = int;

    enum {
        CUFFT_C2C = 0x29,
        CUFFT_Z2Z = 0x69,
        CUFFT_FORWARD = -1,
        CUFFT_INVERSE = 1,
    };

    using plan1d_fn = result_t (*)(handle_t*, int, int, int);
    using plan_many_fn = result_t (*)(handle_t*, int, int*, int*, int, int, int*, int, int, int, int);
    using set_stream_fn = result_t (*)(handle_t, cudaStream_t);
    using set_work_area_fn = result_t (*)(handle_t, void*);
    using exec_c2c_fn = result_t (*)(handle_t, void*, void*, int);
    using exec_z2z_fn = result_t (*)(handle_t, void*, void*, int);
    using destroy_fn = result_t (*)(handle_t);

    std::shared_ptr<void> lib;
    plan1d_fn plan1d = nullptr;
    plan_many_fn plan_many = nullptr;
    set_stream_fn set_stream = nullptr;
    set_work_area_fn set_work_area = nullptr;
    exec_c2c_fn exec_c2c = nullptr;
    exec_z2z_fn exec_z2z = nullptr;
    destroy_fn destroy = nullptr;

    static cufft_api try_load() noexcept {
        cufft_api api{};
#if defined(_WIN32)
        static constexpr const char* kNames[] = {
            "cufft64_13.dll", "cufft64_12.dll", "cufft64_11.dll", "cufft64_10.dll"};
#else
        static constexpr const char* kNames[] = {
            "libcufft.so.13", "libcufft.so.12", "libcufft.so.11", "libcufft.so"};
#endif
        api.lib = detail::open_first_raii(kNames);
        if (!api.lib) return api;
        auto h = reinterpret_cast<detail::lib_handle_t>(api.lib.get());
        api.plan1d = reinterpret_cast<plan1d_fn>(detail::sym_shared(h, "cufftPlan1d"));
        api.plan_many = reinterpret_cast<plan_many_fn>(detail::sym_shared(h, "cufftPlanMany"));
        api.set_stream = reinterpret_cast<set_stream_fn>(detail::sym_shared(h, "cufftSetStream"));
        api.set_work_area = reinterpret_cast<set_work_area_fn>(detail::sym_shared(h, "cufftSetWorkArea"));
        api.exec_c2c = reinterpret_cast<exec_c2c_fn>(detail::sym_shared(h, "cufftExecC2C"));
        api.exec_z2z = reinterpret_cast<exec_z2z_fn>(detail::sym_shared(h, "cufftExecZ2Z"));
        api.destroy = reinterpret_cast<destroy_fn>(detail::sym_shared(h, "cufftDestroy"));
        return api;
    }

    [[nodiscard]] bool available() const noexcept {
        return static_cast<bool>(lib) && plan1d && plan_many && set_stream && exec_c2c && destroy;
    }

    result_t exec_checked(handle_t plan, void* in, void* out, void* work_area, int dir) const {
        if (work_area != nullptr && (work_area == in || work_area == out)) {
            throw std::invalid_argument(
                "cufft_api: work_area must not alias input or output buffers (known cuFFT corruption hazard)");
        }
        if (work_area != nullptr && set_work_area) {
            const result_t wr = set_work_area(plan, work_area);
            if (wr != 0) return wr;
        }
        return exec_c2c(plan, in, out, dir);
    }

    result_t exec_checked_bytes(
        handle_t plan,
        void* in, std::size_t in_bytes,
        void* out, std::size_t out_bytes,
        void* work_area, std::size_t work_bytes,
        int dir) const {
        if (work_area != nullptr &&
            (detail::ranges_overlap(work_area, work_bytes, in, in_bytes) ||
             detail::ranges_overlap(work_area, work_bytes, out, out_bytes))) {
            throw std::invalid_argument(
                "cufft_api: work_area byte range overlaps input or output buffer");
        }
        return exec_checked(plan, in, out, work_area, dir);
    }
};

}  // namespace cplx::linalg
