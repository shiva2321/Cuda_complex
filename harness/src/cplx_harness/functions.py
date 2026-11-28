from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FuncSpec:
    name: str
    arity: int
    real_valued: bool
    exprs: dict[str, str]


FUNCS: dict[str, FuncSpec] = {
    "conj": FuncSpec(
        name="conj",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::conj(a)",
            "cudastd": "cuda::std::conj(a)",
            "thrust": "thrust::conj(a)",
            "cucomplex": "cu_conj(a)",
            "naive": "naive_conj(a)",
        },
    ),
    "neg": FuncSpec(
        name="neg",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "-a",
            "cudastd": "-a",
            "thrust": "-a",
        },
    ),
    "add": FuncSpec(
        name="add",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "a + b",
            "cudastd": "a + b",
            "thrust": "a + b",
            "cucomplex": "cu_add(a, b)",
            "naive": "naive_add(a, b)",
        },
    ),
    "sub": FuncSpec(
        name="sub",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "a - b",
            "cudastd": "a - b",
            "thrust": "a - b",
            "cucomplex": "cu_sub(a, b)",
            "naive": "naive_sub(a, b)",
        },
    ),
    "mul": FuncSpec(
        name="mul",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "a * b",
            "cudastd": "a * b",
            "thrust": "a * b",
            "cucomplex": "cu_mul(a, b)",
            "naive": "naive_mul(a, b)",
        },
    ),
    "div": FuncSpec(
        name="div",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "a / b",
            "cudastd": "a / b",
            "thrust": "a / b",
            "cucomplex": "cu_div(a, b)",
            "naive": "naive_div(a, b)",
        },
    ),
    "fma": FuncSpec(
        name="fma",
        arity=3,
        real_valued=False,
        exprs={"cplx": "cplx::fma(a, b, c)"},
    ),
    "rcp": FuncSpec(
        name="rcp",
        arity=1,
        real_valued=False,
        exprs={"cplx": "cplx::rcp(a)"},
    ),
    "proj": FuncSpec(
        name="proj",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::proj(a)",
            "cudastd": "cuda::std::proj(a)",
            "thrust": "thrust::proj(a)",
        },
    ),
    "abs": FuncSpec(
        name="abs",
        arity=1,
        real_valued=True,
        exprs={
            "cplx": "cplx::abs(a)",
            "cudastd": "cuda::std::abs(a)",
            "thrust": "thrust::abs(a)",
            "cucomplex": "cu_abs(a)",
            "naive": "naive_abs(a)",
        },
    ),
    "arg": FuncSpec(
        name="arg",
        arity=1,
        real_valued=True,
        exprs={
            "cplx": "cplx::arg(a)",
            "cudastd": "cuda::std::arg(a)",
            "thrust": "thrust::arg(a)",
        },
    ),
    "norm": FuncSpec(
        name="norm",
        arity=1,
        real_valued=True,
        exprs={
            "cplx": "cplx::norm(a)",
            "cudastd": "cuda::std::norm(a)",
            "thrust": "thrust::norm(a)",
        },
    ),
    "polar": FuncSpec(
        name="polar",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "cplx::polar(a.real(), b.real())",
            "cudastd": "cuda::std::polar(a.real(), b.real())",
            "thrust": "thrust::polar(a.real(), b.real())",
        },
    ),
    "cis": FuncSpec(
        name="cis",
        arity=1,
        real_valued=False,
        exprs={"cplx": "cplx::cis(a.real())"},
    ),
    "sgn": FuncSpec(
        name="sgn",
        arity=1,
        real_valued=False,
        exprs={"cplx": "cplx::sgn(a)"},
    ),
    "exp": FuncSpec(
        name="exp",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::exp(a)",
            "cudastd": "cuda::std::exp(a)",
            "thrust": "thrust::exp(a)",
        },
    ),
    "expm1": FuncSpec(
        name="expm1",
        arity=1,
        real_valued=False,
        exprs={"cplx": "cplx::expm1(a)"},
    ),
    "log": FuncSpec(
        name="log",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::log(a)",
            "cudastd": "cuda::std::log(a)",
            "thrust": "thrust::log(a)",
        },
    ),
    "log10": FuncSpec(
        name="log10",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::log10(a)",
            "cudastd": "cuda::std::log10(a)",
            "thrust": "thrust::log10(a)",
        },
    ),
    "log1p": FuncSpec(
        name="log1p",
        arity=1,
        real_valued=False,
        exprs={"cplx": "cplx::log1p(a)"},
    ),
    "pow": FuncSpec(
        name="pow",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "cplx::pow(a, b)",
            "cudastd": "cuda::std::pow(a, b)",
            "thrust": "thrust::pow(a, b)",
        },
    ),
    "pow_real": FuncSpec(
        name="pow_real",
        arity=2,
        real_valued=False,
        exprs={
            "cplx": "cplx::pow(a, b.real())",
            "cudastd": "cuda::std::pow(a, b.real())",
            "thrust": "thrust::pow(a, b.real())",
        },
    ),
    "sqrt": FuncSpec(
        name="sqrt",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::sqrt(a)",
            "cudastd": "cuda::std::sqrt(a)",
            "thrust": "thrust::sqrt(a)",
        },
    ),
    "sin": FuncSpec(
        name="sin",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::sin(a)",
            "cudastd": "cuda::std::sin(a)",
            "thrust": "thrust::sin(a)",
        },
    ),
    "cos": FuncSpec(
        name="cos",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::cos(a)",
            "cudastd": "cuda::std::cos(a)",
            "thrust": "thrust::cos(a)",
        },
    ),
    "tan": FuncSpec(
        name="tan",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::tan(a)",
            "cudastd": "cuda::std::tan(a)",
            "thrust": "thrust::tan(a)",
        },
    ),
    "sinh": FuncSpec(
        name="sinh",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::sinh(a)",
            "cudastd": "cuda::std::sinh(a)",
            "thrust": "thrust::sinh(a)",
        },
    ),
    "cosh": FuncSpec(
        name="cosh",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::cosh(a)",
            "cudastd": "cuda::std::cosh(a)",
            "thrust": "thrust::cosh(a)",
        },
    ),
    "tanh": FuncSpec(
        name="tanh",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::tanh(a)",
            "cudastd": "cuda::std::tanh(a)",
            "thrust": "thrust::tanh(a)",
        },
    ),
    "asin": FuncSpec(
        name="asin",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::asin(a)",
            "cudastd": "cuda::std::asin(a)",
            "thrust": "thrust::asin(a)",
        },
    ),
    "acos": FuncSpec(
        name="acos",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::acos(a)",
            "cudastd": "cuda::std::acos(a)",
            "thrust": "thrust::acos(a)",
        },
    ),
    "atan": FuncSpec(
        name="atan",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::atan(a)",
            "cudastd": "cuda::std::atan(a)",
            "thrust": "thrust::atan(a)",
        },
    ),
    "asinh": FuncSpec(
        name="asinh",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::asinh(a)",
            "cudastd": "cuda::std::asinh(a)",
            "thrust": "thrust::asinh(a)",
        },
    ),
    "acosh": FuncSpec(
        name="acosh",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::acosh(a)",
            "cudastd": "cuda::std::acosh(a)",
            "thrust": "thrust::acosh(a)",
        },
    ),
    "atanh": FuncSpec(
        name="atanh",
        arity=1,
        real_valued=False,
        exprs={
            "cplx": "cplx::atanh(a)",
            "cudastd": "cuda::std::atanh(a)",
            "thrust": "thrust::atanh(a)",
        },
    ),
}
