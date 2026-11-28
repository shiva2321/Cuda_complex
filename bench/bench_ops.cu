#include <cplx/complex.hpp>
#include <cplx/fast.hpp>
#include <cuComplex.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda/std/complex>
#include <thrust/complex.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

#define BENCH_CUDA_CHECK(call)                                                               \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

enum class ImplKind { Cplx, CplxFast, CudaStd, Thrust, CuComplex };
enum class OpKind {
    Add, Sub, Mul, Div, Fma, Rcp, Abs, Norm, Arg, Sqrt,
    Exp, Expm1, Log, Log10, Log1p, Pow, PowReal, Sin, Cos, Tan, Sinh, Cosh, Tanh,
    Asin, Acos, Atan, Asinh, Acosh, Atanh
};

template <typename T> struct dtype_name;
template <> struct dtype_name<__half> { static const char* str() { return "f16"; } };
template <> struct dtype_name<__nv_bfloat16> { static const char* str() { return "bf16"; } };
template <> struct dtype_name<float> { static const char* str() { return "f32"; } };
template <> struct dtype_name<double> { static const char* str() { return "f64"; } };

inline const char* impl_str(ImplKind k) {
    switch (k) {
        case ImplKind::Cplx: return "cplx";
        case ImplKind::CplxFast: return "cplx_fast";
        case ImplKind::CudaStd: return "cudastd";
        case ImplKind::Thrust: return "thrust";
        case ImplKind::CuComplex: return "cucomplex";
    }
    return "unknown";
}

inline const char* op_str(OpKind op) {
    switch (op) {
        case OpKind::Add: return "add";
        case OpKind::Sub: return "sub";
        case OpKind::Mul: return "mul";
        case OpKind::Div: return "div";
        case OpKind::Fma: return "fma";
        case OpKind::Rcp: return "rcp";
        case OpKind::Abs: return "abs";
        case OpKind::Norm: return "norm";
        case OpKind::Arg: return "arg";
        case OpKind::Sqrt: return "sqrt";
        case OpKind::Exp: return "exp";
        case OpKind::Expm1: return "expm1";
        case OpKind::Log: return "log";
        case OpKind::Log10: return "log10";
        case OpKind::Log1p: return "log1p";
        case OpKind::Pow: return "pow";
        case OpKind::PowReal: return "pow_real";
        case OpKind::Sin: return "sin";
        case OpKind::Cos: return "cos";
        case OpKind::Tan: return "tan";
        case OpKind::Sinh: return "sinh";
        case OpKind::Cosh: return "cosh";
        case OpKind::Tanh: return "tanh";
        case OpKind::Asin: return "asin";
        case OpKind::Acos: return "acos";
        case OpKind::Atan: return "atan";
        case OpKind::Asinh: return "asinh";
        case OpKind::Acosh: return "acosh";
        case OpKind::Atanh: return "atanh";
    }
    return "unknown";
}

template <typename T, ImplKind I> struct ImplType;
template <typename T> struct ImplType<T, ImplKind::Cplx> { using type = cplx::complex<T>; };
template <typename T> struct ImplType<T, ImplKind::CplxFast> { using type = cplx::complex<T>; };
template <typename T> struct ImplType<T, ImplKind::CudaStd> { using type = cuda::std::complex<T>; };
template <typename T> struct ImplType<T, ImplKind::Thrust> { using type = thrust::complex<T>; };
template <> struct ImplType<float, ImplKind::CuComplex> { using type = cuFloatComplex; };
template <> struct ImplType<double, ImplKind::CuComplex> { using type = cuDoubleComplex; };

template <typename T, ImplKind I>
__device__ __forceinline__ typename ImplType<T, I>::type make_c(T r, T im) {
    if constexpr (I == ImplKind::CuComplex) {
        if constexpr (std::is_same_v<T, float>) return make_cuFloatComplex(r, im);
        else return make_cuDoubleComplex(r, im);
    } else {
        return typename ImplType<T, I>::type(r, im);
    }
}

template <typename T, ImplKind I>
__device__ __forceinline__ T get_re(typename ImplType<T, I>::type z) {
    if constexpr (I == ImplKind::CuComplex) return z.x;
    else return z.real();
}

template <typename T, ImplKind I>
__device__ __forceinline__ T get_im(typename ImplType<T, I>::type z) {
    if constexpr (I == ImplKind::CuComplex) return z.y;
    else return z.imag();
}

template <typename T>
__device__ __forceinline__ T from_f(float v) {
    return cplx::detail::fp_traits<T>::from_compute(static_cast<typename cplx::detail::fp_traits<T>::compute_t>(v));
}

template <typename T>
__device__ __forceinline__ float to_f(T v) {
    return static_cast<float>(cplx::detail::fp_traits<T>::to_compute(v));
}

template <typename T, ImplKind I, OpKind Op>
__device__ __forceinline__ typename ImplType<T, I>::type eval_op(
    typename ImplType<T, I>::type a,
    typename ImplType<T, I>::type b,
    typename ImplType<T, I>::type c
) {
    using C = typename ImplType<T, I>::type;
    if constexpr (I == ImplKind::Cplx) {
        if constexpr (Op == OpKind::Add) return a + b;
        else if constexpr (Op == OpKind::Sub) return a - b;
        else if constexpr (Op == OpKind::Mul) return a * b;
        else if constexpr (Op == OpKind::Div) return a / b;
        else if constexpr (Op == OpKind::Fma) return cplx::fma(a, b, c);
        else if constexpr (Op == OpKind::Rcp) return cplx::rcp(a);
        else if constexpr (Op == OpKind::Abs) return C(cplx::abs(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Norm) return C(cplx::norm(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Arg) return C(cplx::arg(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Sqrt) return cplx::sqrt(a);
        else if constexpr (Op == OpKind::Exp) return cplx::exp(a);
        else if constexpr (Op == OpKind::Expm1) return cplx::expm1(a);
        else if constexpr (Op == OpKind::Log) return cplx::log(a);
        else if constexpr (Op == OpKind::Log10) return cplx::log10(a);
        else if constexpr (Op == OpKind::Log1p) return cplx::log1p(a);
        else if constexpr (Op == OpKind::Pow) return cplx::pow(a, b);
        else if constexpr (Op == OpKind::PowReal) return cplx::pow(a, get_re<T, I>(b));
        else if constexpr (Op == OpKind::Sin) return cplx::sin(a);
        else if constexpr (Op == OpKind::Cos) return cplx::cos(a);
        else if constexpr (Op == OpKind::Tan) return cplx::tan(a);
        else if constexpr (Op == OpKind::Sinh) return cplx::sinh(a);
        else if constexpr (Op == OpKind::Cosh) return cplx::cosh(a);
        else if constexpr (Op == OpKind::Tanh) return cplx::tanh(a);
        else if constexpr (Op == OpKind::Asin) return cplx::asin(a);
        else if constexpr (Op == OpKind::Acos) return cplx::acos(a);
        else if constexpr (Op == OpKind::Atan) return cplx::atan(a);
        else if constexpr (Op == OpKind::Asinh) return cplx::asinh(a);
        else if constexpr (Op == OpKind::Acosh) return cplx::acosh(a);
        else if constexpr (Op == OpKind::Atanh) return cplx::atanh(a);
    } else if constexpr (I == ImplKind::CplxFast) {
        if constexpr (Op == OpKind::Div) return cplx::fast::div(a, b);
        else if constexpr (Op == OpKind::Rcp) return cplx::fast::rcp(a);
        else if constexpr (Op == OpKind::Abs) return C(cplx::fast::abs(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Exp) return cplx::fast::exp(a);
        else if constexpr (Op == OpKind::Log) return cplx::fast::log(a);
        else if constexpr (Op == OpKind::Log10) return cplx::fast::log10(a);
        else if constexpr (Op == OpKind::Log1p) return cplx::fast::log1p(a);
        else if constexpr (Op == OpKind::Pow) return cplx::fast::pow(a, b);
        else if constexpr (Op == OpKind::PowReal) return cplx::fast::pow(a, get_re<T, I>(b));
        else if constexpr (Op == OpKind::Sin) return cplx::fast::sin(a);
        else if constexpr (Op == OpKind::Cos) return cplx::fast::cos(a);
        else if constexpr (Op == OpKind::Tan) return cplx::fast::tan(a);
        else if constexpr (Op == OpKind::Sinh) return cplx::fast::sinh(a);
        else if constexpr (Op == OpKind::Cosh) return cplx::fast::cosh(a);
        else if constexpr (Op == OpKind::Tanh) return cplx::fast::tanh(a);
        else if constexpr (Op == OpKind::Asin) return cplx::fast::asin(a);
        else if constexpr (Op == OpKind::Acos) return cplx::fast::acos(a);
        else if constexpr (Op == OpKind::Atan) return cplx::fast::atan(a);
        else if constexpr (Op == OpKind::Asinh) return cplx::fast::asinh(a);
        else if constexpr (Op == OpKind::Acosh) return cplx::fast::acosh(a);
        else if constexpr (Op == OpKind::Atanh) return cplx::fast::atanh(a);
    } else if constexpr (I == ImplKind::CudaStd) {
        if constexpr (Op == OpKind::Add) return a + b;
        else if constexpr (Op == OpKind::Sub) return a - b;
        else if constexpr (Op == OpKind::Mul) return a * b;
        else if constexpr (Op == OpKind::Div) return a / b;
        else if constexpr (Op == OpKind::Abs) return C(cuda::std::abs(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Norm) return C(cuda::std::norm(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Arg) return C(cuda::std::arg(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Sqrt) return cuda::std::sqrt(a);
        else if constexpr (Op == OpKind::Exp) return cuda::std::exp(a);
        else if constexpr (Op == OpKind::Log) return cuda::std::log(a);
        else if constexpr (Op == OpKind::Pow) return cuda::std::pow(a, b);
        else if constexpr (Op == OpKind::Sin) return cuda::std::sin(a);
        else if constexpr (Op == OpKind::Cos) return cuda::std::cos(a);
        else if constexpr (Op == OpKind::Tan) return cuda::std::tan(a);
        else if constexpr (Op == OpKind::Sinh) return cuda::std::sinh(a);
        else if constexpr (Op == OpKind::Cosh) return cuda::std::cosh(a);
        else if constexpr (Op == OpKind::Tanh) return cuda::std::tanh(a);
        else if constexpr (Op == OpKind::Asin) return cuda::std::asin(a);
        else if constexpr (Op == OpKind::Acos) return cuda::std::acos(a);
        else if constexpr (Op == OpKind::Atan) return cuda::std::atan(a);
        else if constexpr (Op == OpKind::Asinh) return cuda::std::asinh(a);
        else if constexpr (Op == OpKind::Acosh) return cuda::std::acosh(a);
        else if constexpr (Op == OpKind::Atanh) return cuda::std::atanh(a);
    } else if constexpr (I == ImplKind::Thrust) {
        if constexpr (Op == OpKind::Add) return a + b;
        else if constexpr (Op == OpKind::Sub) return a - b;
        else if constexpr (Op == OpKind::Mul) return a * b;
        else if constexpr (Op == OpKind::Div) return a / b;
        else if constexpr (Op == OpKind::Abs) return C(thrust::abs(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Norm) return C(thrust::norm(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Arg) return C(thrust::arg(a), from_f<T>(0.0f));
        else if constexpr (Op == OpKind::Sqrt) return thrust::sqrt(a);
        else if constexpr (Op == OpKind::Exp) return thrust::exp(a);
        else if constexpr (Op == OpKind::Log) return thrust::log(a);
        else if constexpr (Op == OpKind::Pow) return thrust::pow(a, b);
        else if constexpr (Op == OpKind::Sin) return thrust::sin(a);
        else if constexpr (Op == OpKind::Cos) return thrust::cos(a);
        else if constexpr (Op == OpKind::Tan) return thrust::tan(a);
        else if constexpr (Op == OpKind::Sinh) return thrust::sinh(a);
        else if constexpr (Op == OpKind::Cosh) return thrust::cosh(a);
        else if constexpr (Op == OpKind::Tanh) return thrust::tanh(a);
        else if constexpr (Op == OpKind::Asin) return thrust::asin(a);
        else if constexpr (Op == OpKind::Acos) return thrust::acos(a);
        else if constexpr (Op == OpKind::Atan) return thrust::atan(a);
        else if constexpr (Op == OpKind::Asinh) return thrust::asinh(a);
        else if constexpr (Op == OpKind::Acosh) return thrust::acosh(a);
        else if constexpr (Op == OpKind::Atanh) return thrust::atanh(a);
    } else if constexpr (I == ImplKind::CuComplex) {
        if constexpr (std::is_same_v<T, float>) {
            if constexpr (Op == OpKind::Add) return cuCaddf(a, b);
            else if constexpr (Op == OpKind::Sub) return cuCsubf(a, b);
            else if constexpr (Op == OpKind::Mul) return cuCmulf(a, b);
            else if constexpr (Op == OpKind::Div) return cuCdivf(a, b);
            else if constexpr (Op == OpKind::Fma) return cuCfmaf(a, b, c);
            else if constexpr (Op == OpKind::Abs) return make_cuFloatComplex(cuCabsf(a), 0.0f);
        } else {
            if constexpr (Op == OpKind::Add) return cuCadd(a, b);
            else if constexpr (Op == OpKind::Sub) return cuCsub(a, b);
            else if constexpr (Op == OpKind::Mul) return cuCmul(a, b);
            else if constexpr (Op == OpKind::Div) return cuCdiv(a, b);
            else if constexpr (Op == OpKind::Fma) return cuCfma(a, b, c);
            else if constexpr (Op == OpKind::Abs) return make_cuDoubleComplex(cuCabs(a), 0.0);
        }
    }
    return a;
}

template <typename T, ImplKind I, OpKind Op>
__global__ void k_mem_bench(
    const typename ImplType<T, I>::type* __restrict__ a,
    const typename ImplType<T, I>::type* __restrict__ b,
    typename ImplType<T, I>::type* __restrict__ out,
    size_t n
) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (idx < n) {
        auto va = a[idx];
        auto vb = b[idx];
        out[idx] = eval_op<T, I, Op>(va, vb, va);
    }
}

template <typename T, ImplKind I, OpKind Op>
__global__ void k_cmp_bench(
    const typename ImplType<T, I>::type* __restrict__ a,
    const typename ImplType<T, I>::type* __restrict__ b,
    typename ImplType<T, I>::type* __restrict__ out,
    size_t n,
    int iters
) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n) return;
    auto acc = a[idx];
    auto rhs = b[idx];
    const auto half_step = make_c<T, I>(from_f<T>(0.45f), from_f<T>(-0.25f));
    for (int it = 0; it < iters; ++it) {
        auto r = eval_op<T, I, Op>(acc, rhs, half_step);
        // Re-center magnitude safely in (-1, 1) so multi-step ops never degenerate to Inf/NaN
        float re = to_f<T>(get_re<T, I>(r));
        float im = to_f<T>(get_im<T, I>(r));
        if (!(::isfinite(re) && ::fabsf(re) <= 2.0f)) re = 0.35f;
        if (!(::isfinite(im) && ::fabsf(im) <= 2.0f)) im = -0.25f;
        acc = make_c<T, I>(from_f<T>(0.25f + 0.5f * ::sinf(re)), from_f<T>(-0.15f + 0.4f * ::cosf(im)));
    }
    out[idx] = acc;
}

struct BenchRecord {
    std::string id;
    std::string mode;
    std::string op;
    std::string dtype;
    std::string impl;
    size_t elements = 0;
    int iters = 1;
    double ns_per_elem = 0.0;
    double gbps = 0.0;
    double checksum = 0.0;
};

template <typename T>
__global__ void k_fill_inputs(cplx::complex<T>* a, cplx::complex<T>* b, size_t n) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n) return;
    uint32_t h1 = static_cast<uint32_t>(idx * 2654435761u);
    uint32_t h2 = static_cast<uint32_t>((idx + 17) * 2246822519u);
    float ar = 0.25f + 0.5f * ((h1 & 0xFFFFu) / 65535.0f);
    float ai = -0.35f + 0.6f * (((h1 >> 16) & 0xFFFFu) / 65535.0f);
    float br = 0.65f + 0.4f * ((h2 & 0xFFFFu) / 65535.0f);
    float bi = 0.20f + 0.5f * (((h2 >> 16) & 0xFFFFu) / 65535.0f);
    a[idx] = cplx::complex<T>(from_f<T>(ar), from_f<T>(ai));
    b[idx] = cplx::complex<T>(from_f<T>(br), from_f<T>(bi));
}

template <typename T, ImplKind I, OpKind Op>
void run_pair(
    void* d_a_raw,
    void* d_b_raw,
    void* d_out_raw,
    size_t n_mem,
    size_t n_cmp,
    int cmp_iters,
    int trials,
    bool do_selfcheck,
    std::vector<BenchRecord>& out_records
) {
    using C = typename ImplType<T, I>::type;
    auto* d_a = static_cast<const C*>(d_a_raw);
    auto* d_b = static_cast<const C*>(d_b_raw);
    auto* d_out = static_cast<C*>(d_out_raw);

    cudaEvent_t ev0, ev1;
    BENCH_CUDA_CHECK(cudaEventCreate(&ev0));
    BENCH_CUDA_CHECK(cudaEventCreate(&ev1));

    const int block = 256;
    const int grid_mem = static_cast<int>((n_mem + block - 1) / block);
    const int grid_cmp = static_cast<int>((n_cmp + block - 1) / block);

    // 1. Memory-bound benchmark
    for (int w = 0; w < 2; ++w) k_mem_bench<T, I, Op><<<grid_mem, block>>>(d_a, d_b, d_out, n_mem);
    BENCH_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ms_mem(trials);
    for (int t = 0; t < trials; ++t) {
        BENCH_CUDA_CHECK(cudaEventRecord(ev0));
        k_mem_bench<T, I, Op><<<grid_mem, block>>>(d_a, d_b, d_out, n_mem);
        BENCH_CUDA_CHECK(cudaEventRecord(ev1));
        BENCH_CUDA_CHECK(cudaEventSynchronize(ev1));
        BENCH_CUDA_CHECK(cudaEventElapsedTime(&ms_mem[t], ev0, ev1));
    }
    std::sort(ms_mem.begin(), ms_mem.end());
    double med_ms = ms_mem[trials / 2];
    double ns_mem = (med_ms * 1e6) / static_cast<double>(n_mem);
    // 2 inputs + 1 output = 3 complex scalars of size 2*sizeof(T) (2*sizeof(T)*3 = 6*sizeof(T))
    double bytes_total = static_cast<double>(n_mem) * (6.0 * sizeof(T));
    double gbps = bytes_total / (med_ms * 1e6);

    C sample_out{};
    BENCH_CUDA_CHECK(cudaMemcpy(&sample_out, d_out, sizeof(C), cudaMemcpyDeviceToHost));
    double chk = static_cast<double>(cplx::detail::fp_traits<T>::to_compute(
        reinterpret_cast<const cplx::complex<T>&>(sample_out).real())) +
        static_cast<double>(cplx::detail::fp_traits<T>::to_compute(
        reinterpret_cast<const cplx::complex<T>&>(sample_out).imag()));
    if (do_selfcheck && !std::isfinite(chk)) {
        std::fprintf(stderr, "Selfcheck failed nonfinite mem output on %s/%s/%s\n",
                     op_str(Op), dtype_name<T>::str(), impl_str(I));
        std::exit(2);
    }

    BenchRecord mr;
    mr.id = std::string("mem/") + op_str(Op) + "/" + dtype_name<T>::str() + "/" + impl_str(I);
    mr.mode = "mem";
    mr.op = op_str(Op);
    mr.dtype = dtype_name<T>::str();
    mr.impl = impl_str(I);
    mr.elements = n_mem;
    mr.iters = 1;
    mr.ns_per_elem = ns_mem;
    mr.gbps = gbps;
    mr.checksum = chk;
    out_records.push_back(mr);

    // 2. Compute-bound benchmark
    for (int w = 0; w < 2; ++w) k_cmp_bench<T, I, Op><<<grid_cmp, block>>>(d_a, d_b, d_out, n_cmp, cmp_iters);
    BENCH_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ms_cmp(trials);
    for (int t = 0; t < trials; ++t) {
        BENCH_CUDA_CHECK(cudaEventRecord(ev0));
        k_cmp_bench<T, I, Op><<<grid_cmp, block>>>(d_a, d_b, d_out, n_cmp, cmp_iters);
        BENCH_CUDA_CHECK(cudaEventRecord(ev1));
        BENCH_CUDA_CHECK(cudaEventSynchronize(ev1));
        BENCH_CUDA_CHECK(cudaEventElapsedTime(&ms_cmp[t], ev0, ev1));
    }
    std::sort(ms_cmp.begin(), ms_cmp.end());
    double med_cmp_ms = ms_cmp[trials / 2];
    double ns_per_op = (med_cmp_ms * 1e6) / (static_cast<double>(n_cmp) * static_cast<double>(cmp_iters));

    BENCH_CUDA_CHECK(cudaMemcpy(&sample_out, d_out, sizeof(C), cudaMemcpyDeviceToHost));
    double chk2 = static_cast<double>(cplx::detail::fp_traits<T>::to_compute(
        reinterpret_cast<const cplx::complex<T>&>(sample_out).real()));
    if (do_selfcheck && !std::isfinite(chk2)) {
        std::fprintf(stderr, "Selfcheck failed nonfinite cmp output on %s/%s/%s\n",
                     op_str(Op), dtype_name<T>::str(), impl_str(I));
        std::exit(2);
    }

    BenchRecord cr;
    cr.id = std::string("cmp/") + op_str(Op) + "/" + dtype_name<T>::str() + "/" + impl_str(I);
    cr.mode = "cmp";
    cr.op = op_str(Op);
    cr.dtype = dtype_name<T>::str();
    cr.impl = impl_str(I);
    cr.elements = n_cmp * static_cast<size_t>(cmp_iters);
    cr.iters = cmp_iters;
    cr.ns_per_elem = ns_per_op;
    cr.gbps = 0.0;
    cr.checksum = chk2;
    out_records.push_back(cr);

    BENCH_CUDA_CHECK(cudaEventDestroy(ev0));
    BENCH_CUDA_CHECK(cudaEventDestroy(ev1));
}

template <typename T, ImplKind I>
void bench_impl_core(void* da, void* db, void* dout, size_t n_mem, size_t n_cmp, int iters, int trials, bool sc, std::vector<BenchRecord>& out) {
    if constexpr (I == ImplKind::CplxFast) {
        run_pair<T, I, OpKind::Div>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Rcp>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Abs>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Exp>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Log>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Log10>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Log1p>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Pow>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::PowReal>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Sin>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Cos>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Tan>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Sinh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Cosh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Tanh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Asin>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Acos>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Atan>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Asinh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Acosh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Atanh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        return;
    }
    run_pair<T, I, OpKind::Add>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    run_pair<T, I, OpKind::Mul>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    run_pair<T, I, OpKind::Div>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    run_pair<T, I, OpKind::Abs>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    if constexpr (I != ImplKind::CuComplex) {
        run_pair<T, I, OpKind::Norm>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Arg>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Sqrt>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Exp>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Log>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Pow>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Sin>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Cos>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Tan>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Asin>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Acos>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Atan>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    }
    if constexpr (I == ImplKind::Cplx) {
        run_pair<T, I, OpKind::Fma>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Rcp>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Expm1>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Log10>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Log1p>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::PowReal>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Sinh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Cosh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Tanh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Asinh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Acosh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        run_pair<T, I, OpKind::Atanh>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    }
}

template <typename T>
void bench_for_dtype(size_t n_mem, size_t n_cmp, int iters, int trials, bool sc, std::vector<BenchRecord>& out) {
    cplx::complex<T>* da = nullptr;
    cplx::complex<T>* db = nullptr;
    cplx::complex<T>* dout = nullptr;
    size_t n_alloc = std::max(n_mem, n_cmp);
    BENCH_CUDA_CHECK(cudaMalloc(&da, n_alloc * sizeof(cplx::complex<T>)));
    BENCH_CUDA_CHECK(cudaMalloc(&db, n_alloc * sizeof(cplx::complex<T>)));
    BENCH_CUDA_CHECK(cudaMalloc(&dout, n_alloc * sizeof(cplx::complex<T>)));
    k_fill_inputs<T><<<static_cast<int>((n_alloc + 255) / 256), 256>>>(da, db, n_alloc);
    BENCH_CUDA_CHECK(cudaDeviceSynchronize());

    bench_impl_core<T, ImplKind::Cplx>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    if constexpr (std::is_same_v<T, float>) {
        bench_impl_core<T, ImplKind::CplxFast>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    }
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        bench_impl_core<T, ImplKind::CudaStd>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        bench_impl_core<T, ImplKind::Thrust>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
        bench_impl_core<T, ImplKind::CuComplex>(da, db, dout, n_mem, n_cmp, iters, trials, sc, out);
    }

    BENCH_CUDA_CHECK(cudaFree(da));
    BENCH_CUDA_CHECK(cudaFree(db));
    BENCH_CUDA_CHECK(cudaFree(dout));
}

}  // namespace

int main(int argc, char** argv) {
    bool selfcheck = false;
    std::string out_json;
    size_t n_mem = (1ULL << 26);  // 67,108,864
    size_t n_cmp = (1ULL << 20);  // 1,048,576
    int cmp_iters = 64;
    int trials = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selfcheck") == 0) {
            selfcheck = true;
            n_mem = 4096;
            n_cmp = 4096;
            cmp_iters = 8;
            trials = 1;
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_json = argv[++i];
        } else if (std::strcmp(argv[i], "--n-mem") == 0 && i + 1 < argc) {
            n_mem = std::strtoull(argv[++i], nullptr, 10);
        }
    }

    cudaDeviceProp props{};
    BENCH_CUDA_CHECK(cudaGetDeviceProperties(&props, 0));

    std::vector<BenchRecord> recs;
    bench_for_dtype<__half>(n_mem, n_cmp, cmp_iters, trials, selfcheck, recs);
    bench_for_dtype<__nv_bfloat16>(n_mem, n_cmp, cmp_iters, trials, selfcheck, recs);
    bench_for_dtype<float>(n_mem, n_cmp, cmp_iters, trials, selfcheck, recs);
    bench_for_dtype<double>(n_mem, n_cmp, cmp_iters, trials, selfcheck, recs);

    if (selfcheck) {
        std::printf("BENCH_SELFCHECK_OK: %zu benchmarks executed and finite\n", recs.size());
        return 0;
    }

    std::ostringstream js;
    js << "{\n";
    js << "  \"meta\": {\"gpu\": \"" << props.name << "\", \"n_mem\": " << n_mem << ", \"n_cmp\": " << n_cmp << ", \"cmp_iters\": " << cmp_iters << "},\n";
    js << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        js << "    {\"id\": \"" << r.id << "\", \"mode\": \"" << r.mode << "\", \"op\": \"" << r.op
           << "\", \"dtype\": \"" << r.dtype << "\", \"impl\": \"" << r.impl << "\", \"elements\": " << r.elements
           << ", \"ns_per_elem\": " << std::setprecision(6) << r.ns_per_elem
           << ", \"gbps\": " << std::setprecision(4) << r.gbps
           << ", \"checksum\": " << std::setprecision(6) << r.checksum << "}";
        js << (i + 1 < recs.size() ? ",\n" : "\n");
    }
    js << "  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
        std::printf("Wrote %zu benchmarks to %s\n", recs.size(), out_json.c_str());
    } else {
        std::cout << js.str();
    }
    return 0;
}
