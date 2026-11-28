#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cplx/complex.hpp>
#include <cplx/fast.hpp>
#include <cplx/interop.hpp>
#include "generated/special_values.inc"

#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <string_view>

namespace {

template <typename T>
bool check_scalar_expect(T actual, const ScalarExpect& exp) {
    switch (exp.kind) {
        case ScalarKind::Any:
            return true;
        case ScalarKind::AnyNan:
            return std::isnan(actual);
        case ScalarKind::Inf:
            return std::isinf(actual) && ((std::signbit(actual) ? -1 : 1) == exp.sign);
        case ScalarKind::AnyInf:
            return std::isinf(actual);
        case ScalarKind::Zero:
            return actual == T(0);
        case ScalarKind::Exact: {
            if (exp.value == 0.0) {
                return actual == T(0) && ((std::signbit(actual) ? -1 : 1) == exp.sign);
            }
            const double diff = std::abs(static_cast<double>(actual) - exp.value);
            const double scale = std::max(1.0, std::abs(exp.value));
            const double tol = std::is_same_v<T, float> ? (1e-5 * scale) : (1e-12 * scale);
            return diff <= tol;
        }
    }
    return false;
}

template <typename T>
void eval_unary_special(std::string_view fn, cplx::complex<T> z, cplx::complex<T>& out, T& scalar_out) {
    if (fn == "conj") { out = cplx::conj(z); }
    else if (fn == "neg") { out = -z; }
    else if (fn == "proj") { out = cplx::proj(z); }
    else if (fn == "rcp") { out = cplx::rcp(z); }
    else if (fn == "sgn") { out = cplx::sgn(z); }
    else if (fn == "abs") { scalar_out = cplx::abs(z); }
    else if (fn == "norm") { scalar_out = cplx::norm(z); }
    else if (fn == "arg") { scalar_out = cplx::arg(z); }
    else if (fn == "cis") { out = cplx::cis(z.real()); }
    else if (fn == "sqrt") { out = cplx::sqrt(z); }
    else if (fn == "exp") { out = cplx::exp(z); }
    else if (fn == "expm1") { out = cplx::expm1(z); }
    else if (fn == "log") { out = cplx::log(z); }
    else if (fn == "log10") { out = cplx::log10(z); }
    else if (fn == "log1p") { out = cplx::log1p(z); }
    else if (fn == "sin") { out = cplx::sin(z); }
    else if (fn == "cos") { out = cplx::cos(z); }
    else if (fn == "tan") { out = cplx::tan(z); }
    else if (fn == "sinh") { out = cplx::sinh(z); }
    else if (fn == "cosh") { out = cplx::cosh(z); }
    else if (fn == "tanh") { out = cplx::tanh(z); }
    else if (fn == "asin") { out = cplx::asin(z); }
    else if (fn == "acos") { out = cplx::acos(z); }
    else if (fn == "atan") { out = cplx::atan(z); }
    else if (fn == "asinh") { out = cplx::asinh(z); }
    else if (fn == "acosh") { out = cplx::acosh(z); }
    else if (fn == "atanh") { out = cplx::atanh(z); }
    else { FAIL("Unhandled special function: ", fn); }
}

template <typename T>
void run_special_suite() {
    for (const auto& row : kSpecialCases) {
        CAPTURE(row.func);
        CAPTURE(row.in_re);
        CAPTURE(row.in_im);
        cplx::complex<T> z(static_cast<T>(row.in_re), static_cast<T>(row.in_im));
        cplx::complex<T> out{};
        T scalar_out{};
        eval_unary_special<T>(row.func, z, out, scalar_out);
        if (row.real_valued) {
            CHECK(check_scalar_expect(scalar_out, row.exp_re));
        } else {
            CHECK(check_scalar_expect(out.real(), row.exp_re));
            CHECK(check_scalar_expect(out.imag(), row.exp_im));
        }
    }
}

}  // namespace

TEST_CASE("Pure host types, constexpr, and std::complex interop") {
    constexpr cplx::cfloat a(1.5f, -2.25f);
    constexpr cplx::cdouble b = a;
    static_assert(b.real() == 1.5 && b.imag() == -2.25);

    std::complex<double> s(3.0, -4.0);
    cplx::cdouble c = cplx::from_std(s);
    CHECK(cplx::to_std(c) == s);
    CHECK(cplx::abs(c) == doctest::Approx(5.0));

    cplx::cfloat p = cplx::fast::pow(cplx::cfloat(1.2f, 0.4f), cplx::cfloat(0.8f, -0.3f));
    auto std_p = std::pow(std::complex<double>(1.2, 0.4), std::complex<double>(0.8, -0.3));
    CHECK(p.real() == doctest::Approx(std_p.real()).epsilon(1e-5));
    CHECK(p.imag() == doctest::Approx(std_p.imag()).epsilon(1e-5));
}

TEST_CASE("Pure host Annex G special-value suite (f64 and f32)") {
    run_special_suite<double>();
    run_special_suite<float>();
}
