#include <cplx/complex.hpp>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define CPLX_PROBE_UNARY(NAME, TYPE, EXPR)                                              \
    __global__ void probe_##NAME(const cplx::complex<TYPE>* a, cplx::complex<TYPE>* o) { \
        int i = threadIdx.x + blockIdx.x * blockDim.x;                                  \
        cplx::complex<TYPE> z = a[i];                                                   \
        o[i] = (EXPR);                                                                  \
    }

#define CPLX_PROBE_BINARY(NAME, TYPE, EXPR)                                             \
    __global__ void probe_##NAME(const cplx::complex<TYPE>* a, const cplx::complex<TYPE>* b, cplx::complex<TYPE>* o) { \
        int i = threadIdx.x + blockIdx.x * blockDim.x;                                  \
        cplx::complex<TYPE> x = a[i];                                                   \
        cplx::complex<TYPE> y = b[i];                                                   \
        o[i] = (EXPR);                                                                  \
    }

#define CPLX_PROBE_REAL(NAME, TYPE, EXPR)                                               \
    __global__ void probe_##NAME(const cplx::complex<TYPE>* a, TYPE* o) {               \
        int i = threadIdx.x + blockIdx.x * blockDim.x;                                  \
        cplx::complex<TYPE> z = a[i];                                                   \
        o[i] = (EXPR);                                                                  \
    }

CPLX_PROBE_BINARY(add_f32, float, x + y)
CPLX_PROBE_BINARY(mul_f32, float, x * y)
CPLX_PROBE_BINARY(div_f32, float, x / y)
CPLX_PROBE_BINARY(fma_f32, float, cplx::fma(x, y, x))
CPLX_PROBE_REAL(abs_f32, float, cplx::abs(z))
CPLX_PROBE_REAL(arg_f32, float, cplx::arg(z))
CPLX_PROBE_UNARY(sqrt_f32, float, cplx::sqrt(z))
CPLX_PROBE_UNARY(exp_f32, float, cplx::exp(z))
CPLX_PROBE_UNARY(log_f32, float, cplx::log(z))
CPLX_PROBE_UNARY(log1p_f32, float, cplx::log1p(z))
CPLX_PROBE_BINARY(pow_f32, float, cplx::pow(x, y))
CPLX_PROBE_UNARY(sin_f32, float, cplx::sin(z))
CPLX_PROBE_UNARY(cos_f32, float, cplx::cos(z))
CPLX_PROBE_UNARY(tan_f32, float, cplx::tan(z))
CPLX_PROBE_UNARY(asin_f32, float, cplx::asin(z))
CPLX_PROBE_UNARY(acos_f32, float, cplx::acos(z))
CPLX_PROBE_UNARY(atan_f32, float, cplx::atan(z))

CPLX_PROBE_BINARY(add_f64, double, x + y)
CPLX_PROBE_BINARY(mul_f64, double, x * y)
CPLX_PROBE_BINARY(div_f64, double, x / y)
CPLX_PROBE_BINARY(fma_f64, double, cplx::fma(x, y, x))
CPLX_PROBE_REAL(abs_f64, double, cplx::abs(z))
CPLX_PROBE_UNARY(sqrt_f64, double, cplx::sqrt(z))
CPLX_PROBE_UNARY(exp_f64, double, cplx::exp(z))
CPLX_PROBE_UNARY(log_f64, double, cplx::log(z))
CPLX_PROBE_BINARY(pow_f64, double, cplx::pow(x, y))
CPLX_PROBE_UNARY(sin_f64, double, cplx::sin(z))
CPLX_PROBE_UNARY(cos_f64, double, cplx::cos(z))
CPLX_PROBE_UNARY(tan_f64, double, cplx::tan(z))
CPLX_PROBE_UNARY(asin_f64, double, cplx::asin(z))
CPLX_PROBE_UNARY(acos_f64, double, cplx::acos(z))
CPLX_PROBE_UNARY(atan_f64, double, cplx::atan(z))

CPLX_PROBE_BINARY(mul_f16, __half, x * y)
CPLX_PROBE_UNARY(exp_f16, __half, cplx::exp(z))
CPLX_PROBE_UNARY(sin_f16, __half, cplx::sin(z))
CPLX_PROBE_BINARY(mul_bf16, __nv_bfloat16, x * y)
CPLX_PROBE_UNARY(exp_bf16, __nv_bfloat16, cplx::exp(z))
CPLX_PROBE_UNARY(sin_bf16, __nv_bfloat16, cplx::sin(z))

int main() { return 0; }
