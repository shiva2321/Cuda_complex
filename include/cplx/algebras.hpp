#pragma once

/**
 * Header-only host+device hypercomplex and geometric algebras:
 *   - split_complex<T> (j^2 = +1, Minkowski / Lorentz boosts in R^{1,1})
 *   - dual<T> and dual_complex<T> (eps^2 = 0, forward-mode holomorphic AD)
 *   - quaternion<T> (Hamilton 3D rotations, SLERP, rotation matrix conversion)
 *   - dual_quaternion<T> (SE(3) rigid-body transforms and screw motions)
 */

#include <cplx/complex.hpp>
#include <cplx/detail/config.hpp>
#include <cmath>

namespace cplx {

// =========================================================================
// 1. Split-complex / Hyperbolic numbers: z = x + j y, j^2 = +1
// =========================================================================

template <typename T>
struct alignas(2 * sizeof(T)) split_complex {
    using value_type = T;
    T x;
    T y;

    split_complex() = default;
    constexpr CPLX_HD split_complex(T re, T j_im = T(0)) noexcept : x(re), y(j_im) {}

    [[nodiscard]] constexpr CPLX_FI split_complex conj() const noexcept {
        return split_complex(x, -y);
    }

    // Minkowski quadratic form z * conj(z) = x^2 - y^2 (can be negative or zero!)
    [[nodiscard]] constexpr CPLX_FI T norm2() const noexcept {
        return x * x - y * y;
    }

    [[nodiscard]] constexpr CPLX_FI split_complex operator+() const noexcept { return *this; }
    [[nodiscard]] constexpr CPLX_FI split_complex operator-() const noexcept {
        return split_complex(-x, -y);
    }

    [[nodiscard]] constexpr CPLX_FI split_complex operator+(const split_complex& b) const noexcept {
        return split_complex(x + b.x, y + b.y);
    }
    [[nodiscard]] constexpr CPLX_FI split_complex operator-(const split_complex& b) const noexcept {
        return split_complex(x - b.x, y - b.y);
    }
    [[nodiscard]] constexpr CPLX_FI split_complex operator*(const split_complex& b) const noexcept {
        return split_complex(x * b.x + y * b.y, x * b.y + y * b.x);
    }
    [[nodiscard]] constexpr CPLX_FI split_complex operator*(T s) const noexcept {
        return split_complex(x * s, y * s);
    }
    [[nodiscard]] constexpr CPLX_FI split_complex operator/(const split_complex& b) const noexcept {
        const T d = b.norm2();
        return split_complex((x * b.x - y * b.y) / d, (y * b.x - x * b.y) / d);
    }
};

template <typename T>
[[nodiscard]] inline CPLX_HD split_complex<T> exp(const split_complex<T>& z) noexcept {
    // exp(x + j y) = exp(x) * (cosh(y) + j sinh(y))
    const T ex = ::exp(z.x);
    return split_complex<T>(ex * ::cosh(z.y), ex * ::sinh(z.y));
}

template <>
[[nodiscard]] inline CPLX_HD split_complex<float> exp(const split_complex<float>& z) noexcept {
    const float ex = ::expf(z.x);
    return split_complex<float>(ex * ::coshf(z.y), ex * ::sinhf(z.y));
}

template <typename T>
[[nodiscard]] inline CPLX_HD split_complex<T> boost_rotor(T rapidity) noexcept {
    if constexpr (sizeof(T) == 4) {
        return split_complex<T>(::coshf(rapidity), ::sinhf(rapidity));
    } else {
        return split_complex<T>(::cosh(rapidity), ::sinh(rapidity));
    }
}

// =========================================================================
// 2. Dual numbers & Dual-complex numbers (eps^2 = 0): exact tangent/AD
// =========================================================================

template <typename T>
struct alignas(2 * sizeof(T)) dual {
    T val;
    T eps;

    dual() = default;
    constexpr CPLX_HD dual(T v, T d = T(0)) noexcept : val(v), eps(d) {}

    [[nodiscard]] constexpr CPLX_FI dual operator+(const dual& b) const noexcept {
        return dual(val + b.val, eps + b.eps);
    }
    [[nodiscard]] constexpr CPLX_FI dual operator-(const dual& b) const noexcept {
        return dual(val - b.val, eps - b.eps);
    }
    [[nodiscard]] constexpr CPLX_FI dual operator*(const dual& b) const noexcept {
        return dual(val * b.val, val * b.eps + eps * b.val);
    }
    [[nodiscard]] constexpr CPLX_FI dual operator/(const dual& b) const noexcept {
        const T inv = T(1) / b.val;
        return dual(val * inv, (eps * b.val - val * b.eps) * inv * inv);
    }
};

template <real_scalar T>
struct alignas(4 * sizeof(T)) dual_complex {
    using complex_t = complex<T>;
    complex_t val;
    complex_t eps;

    dual_complex() = default;
    constexpr CPLX_HD dual_complex(complex_t v, complex_t d = complex_t(T(0), T(0))) noexcept
        : val(v), eps(d) {}

    [[nodiscard]] CPLX_FI dual_complex operator+(const dual_complex& b) const noexcept {
        return dual_complex(val + b.val, eps + b.eps);
    }
    [[nodiscard]] CPLX_FI dual_complex operator-(const dual_complex& b) const noexcept {
        return dual_complex(val - b.val, eps - b.eps);
    }
    [[nodiscard]] CPLX_FI dual_complex operator*(const dual_complex& b) const noexcept {
        return dual_complex(val * b.val, val * b.eps + eps * b.val);
    }
    [[nodiscard]] CPLX_FI dual_complex operator/(const dual_complex& b) const noexcept {
        const complex_t q = val / b.val;
        // (val/b.val)' = (eps - q * b.eps) / b.val avoids computing b.val^2 overflow!
        return dual_complex(q, (eps - q * b.eps) / b.val);
    }
};

template <real_scalar T>
[[nodiscard]] inline CPLX_HD dual_complex<T> exp(const dual_complex<T>& z) noexcept {
    const complex<T> e = cplx::exp(z.val);
    return dual_complex<T>(e, e * z.eps);
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD dual_complex<T> log(const dual_complex<T>& z) noexcept {
    return dual_complex<T>(cplx::log(z.val), z.eps / z.val);
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD dual_complex<T> sin(const dual_complex<T>& z) noexcept {
    return dual_complex<T>(cplx::sin(z.val), cplx::cos(z.val) * z.eps);
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD dual_complex<T> cos(const dual_complex<T>& z) noexcept {
    return dual_complex<T>(cplx::cos(z.val), -cplx::sin(z.val) * z.eps);
}

template <real_scalar T>
[[nodiscard]] inline CPLX_HD dual_complex<T> sqrt(const dual_complex<T>& z) noexcept {
    const complex<T> s = cplx::sqrt(z.val);
    const complex<T> two(T(2), T(0));
    return dual_complex<T>(s, z.eps / (two * s));
}

// =========================================================================
// 3. Quaternions H: q = w + x i + y j + z k
// =========================================================================

template <typename T>
struct alignas(4 * sizeof(T)) quaternion {
    using value_type = T;
    T w, x, y, z;

    quaternion() = default;
    constexpr CPLX_HD quaternion(T w_, T x_, T y_, T z_) noexcept
        : w(w_), x(x_), y(y_), z(z_) {}

    [[nodiscard]] static constexpr CPLX_HD quaternion identity() noexcept {
        return quaternion(T(1), T(0), T(0), T(0));
    }

    [[nodiscard]] constexpr CPLX_FI quaternion conj() const noexcept {
        return quaternion(w, -x, -y, -z);
    }

    [[nodiscard]] constexpr CPLX_FI T norm2() const noexcept {
        return w * w + x * x + y * y + z * z;
    }

    [[nodiscard]] CPLX_FI T norm() const noexcept {
        if constexpr (sizeof(T) == 4) {
            return ::sqrtf(norm2());
        } else {
            return ::sqrt(norm2());
        }
    }

    [[nodiscard]] CPLX_FI quaternion normalized(T eps = T(1e-12)) const noexcept {
        const T inv = T(1) / (norm() + eps);
        return quaternion(w * inv, x * inv, y * inv, z * inv);
    }

    [[nodiscard]] constexpr CPLX_FI quaternion operator+(const quaternion& b) const noexcept {
        return quaternion(w + b.w, x + b.x, y + b.y, z + b.z);
    }
    [[nodiscard]] constexpr CPLX_FI quaternion operator-(const quaternion& b) const noexcept {
        return quaternion(w - b.w, x - b.x, y - b.y, z - b.z);
    }
    [[nodiscard]] constexpr CPLX_FI quaternion operator-() const noexcept {
        return quaternion(-w, -x, -y, -z);
    }
    [[nodiscard]] constexpr CPLX_FI quaternion operator*(T s) const noexcept {
        return quaternion(w * s, x * s, y * s, z * s);
    }
    [[nodiscard]] constexpr CPLX_FI quaternion operator*(const quaternion& b) const noexcept {
        return quaternion(
            w * b.w - x * b.x - y * b.y - z * b.z,
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w);
    }

    [[nodiscard]] constexpr CPLX_FI quaternion inverse(T eps = T(1e-12)) const noexcept {
        const T inv_n2 = T(1) / (norm2() + eps);
        return quaternion(w * inv_n2, -x * inv_n2, -y * inv_n2, -z * inv_n2);
    }

    // Fast Rodrigues quaternion sandwich rotation v' = q * (0, v) * q^{-1} assuming unit q
    CPLX_FI void rotate_vec3(T vx, T vy, T vz, T& ox, T& oy, T& oz) const noexcept {
        // t = 2 * cross(q.xyz, v)
        const T tx = T(2) * (y * vz - z * vy);
        const T ty = T(2) * (z * vx - x * vz);
        const T tz = T(2) * (x * vy - y * vx);
        // v' = v + w * t + cross(q.xyz, t)
        ox = vx + w * tx + (y * tz - z * ty);
        oy = vy + w * ty + (z * tx - x * tz);
        oz = vz + w * tz + (x * ty - y * tx);
    }
};

template <typename T>
[[nodiscard]] inline CPLX_HD quaternion<T> slerp(
    const quaternion<T>& q0, quaternion<T> q1, T t) noexcept {
    T dot = q0.w * q1.w + q0.x * q1.x + q0.y * q1.y + q0.z * q1.z;
    if (dot < T(0)) {
        q1 = -q1;
        dot = -dot;
    }
    if (dot > T(0.9995)) {
        return (q0 + (q1 - q0) * t).normalized();
    }
    const T theta0 = (sizeof(T) == 4) ? ::acosf(dot) : ::acos(dot);
    const T sin_t0 = (sizeof(T) == 4) ? ::sinf(theta0) : ::sin(theta0);
    const T theta = theta0 * t;
    const T sin_t = (sizeof(T) == 4) ? ::sinf(theta) : ::sin(theta);
    const T cos_t = (sizeof(T) == 4) ? ::cosf(theta) : ::cos(theta);
    const T s0 = cos_t - dot * sin_t / sin_t0;
    const T s1 = sin_t / sin_t0;
    return quaternion<T>(
        s0 * q0.w + s1 * q1.w,
        s0 * q0.x + s1 * q1.x,
        s0 * q0.y + s1 * q1.y,
        s0 * q0.z + s1 * q1.z);
}

// =========================================================================
// 4. Dual-Quaternions (SE(3) rigid-body transformations)
// =========================================================================

template <typename T>
struct alignas(4 * sizeof(T)) dual_quaternion {
    quaternion<T> real;
    quaternion<T> dual;

    dual_quaternion() = default;
    constexpr CPLX_HD dual_quaternion(const quaternion<T>& r, const quaternion<T>& d) noexcept
        : real(r), dual(d) {}

    [[nodiscard]] static CPLX_HD dual_quaternion from_rotation_translation(
        const quaternion<T>& q, T tx, T ty, T tz) noexcept {
        const quaternion<T> tq(T(0), tx, ty, tz);
        return dual_quaternion(q, (tq * q) * T(0.5));
    }

    [[nodiscard]] constexpr CPLX_FI dual_quaternion operator*(const dual_quaternion& b) const noexcept {
        return dual_quaternion(real * b.real, real * b.dual + dual * b.real);
    }

    CPLX_FI void transform_point(T px, T py, T pz, T& ox, T& oy, T& oz) const noexcept {
        T rx, ry, rz;
        real.rotate_vec3(px, py, pz, rx, ry, rz);
        const quaternion<T> t_half = dual * real.conj();
        ox = rx + T(2) * t_half.x;
        oy = ry + T(2) * t_half.y;
        oz = rz + T(2) * t_half.z;
    }
};

}  // namespace cplx
