from __future__ import annotations

from functools import lru_cache
import math
from typing import TYPE_CHECKING, Sequence

import cupy as cp
import numpy as np

from cplx_harness.codec import decode, decode_real
from cplx_harness.devref import (
    DEVREF_CUDA_CORE,
    HIST_BINS,
    _FORMAT_CONSTS,
    _FUNC_DISPATCH,
    dtype_load_helpers,
    hist_quantile,
)
from cplx_harness.functions import FUNCS
from cplx_harness.metrics import normwise_error_u, pow_conditioned_error_u
from cplx_harness.oracle import reference, round_to
from cplx_harness.regions import REGIONS, sample
from cplx_harness.runtime import REPO_ROOT, UnsupportedImpl, _find_cuda_include_dirs
from cplx_harness.special_values import _matches_scalar, expected, run_special_matrix

if TYPE_CHECKING:
    from cplx_harness.runner import RegionResult


_CHUNK_ELEMS_UNARY = 1 << 24  # 16,777,216 elements per chunk -> 256 chunks cover full 2^32
_BINARY_TABLE_N = 4096        # 4096 x 4096 = 16,777,216 binary pairs


def _impl_preamble(impl: str, dtype: str) -> tuple[str, str, str, str]:
    scalar_t = "__half" if dtype == "f16" else "__nv_bfloat16"
    if impl == "cplx":
        inc = "#include <cplx/complex.hpp>\n"
        t_alias = f"using ImplC = cplx::complex<{scalar_t}>;\n"
        make_c = (
            f"__device__ __forceinline__ ImplC make_impl_c(unsigned short r, unsigned short i) {{ "
            f"{scalar_t}_raw rx{{r}}, ix{{i}}; return ImplC({scalar_t}(rx), {scalar_t}(ix)); }}"
        )
        extract = (
            "__device__ __forceinline__ DevC impl_to_dev(ImplC z) { "
            + (
                "return DevC{static_cast<double>(__half2float(z.real())), static_cast<double>(__half2float(z.imag()))}; }"
                if dtype == "f16"
                else "return DevC{static_cast<double>(__bfloat162float(z.real())), static_cast<double>(__bfloat162float(z.imag()))}; }"
            )
        )
        return inc, t_alias, make_c, extract
    if impl == "cudastd":
        inc = "#include <cuda/std/complex>\n"
        t_alias = f"using ImplC = cuda::std::complex<{scalar_t}>;\n"
        make_c = (
            f"__device__ __forceinline__ ImplC make_impl_c(unsigned short r, unsigned short i) {{ "
            f"{scalar_t}_raw rx{{r}}, ix{{i}}; return ImplC({scalar_t}(rx), {scalar_t}(ix)); }}"
        )
        extract = (
            "__device__ __forceinline__ DevC impl_to_dev(ImplC z) { "
            + (
                "return DevC{static_cast<double>(__half2float(z.real())), static_cast<double>(__half2float(z.imag()))}; }"
                if dtype == "f16"
                else "return DevC{static_cast<double>(__bfloat162float(z.real())), static_cast<double>(__bfloat162float(z.imag()))}; }"
            )
        )
        return inc, t_alias, make_c, extract
    raise UnsupportedImpl(f"exhaustive 16-bit does not support impl={impl!r}")


@lru_cache(maxsize=64)
def _compile_exhaustive_module(impl: str, func: str, dtype: str, flags: tuple[str, ...]) -> tuple[cp.cuda.Function, cp.cuda.Function, int, bool, cp.cuda.Module]:
    if dtype not in ("f16", "bf16"):
        raise ValueError(f"Exhaustive 16-bit requires f16 or bf16, got {dtype!r}")
    spec = FUNCS[func]
    if impl not in spec.exprs:
        raise UnsupportedImpl(f"{impl} does not implement {func}")
    expr = spec.exprs[impl]
    _, real_valued, dev_call = _FUNC_DISPATCH[func]
    _, load_helper, dtype_tag = dtype_load_helpers(dtype)
    inc, t_alias, make_c, extract = _impl_preamble(impl, dtype)
    scalar_to_d = "__half2float(r)" if dtype == "f16" else "__bfloat162float(r)"

    comp_expr = (
        f"{{ auto r = ({expr}); comp = DevC{{static_cast<double>({scalar_to_d}), 0.0}}; }}"
        if real_valued
        else f"{{ ImplC r = ({expr}); comp = impl_to_dev(r); }}"
    )
    if func in ("pow", "pow_real"):
        is_re = "true" if func == "pow_real" else "false"
        err_stmt = f"double eu = dev_pow_cond_u<{dtype_tag}>(comp, da, db, {is_re}, ex, u, sub_min, min_norm);"
    else:
        err_stmt = f"double eu = dev_normwise_u<{dtype_tag}>(comp, ex, u, sub_min);"

    if spec.arity == 1:
        kernel_src = f"""
extern "C" __global__ void k_exhaustive_unary(
    unsigned long long chunk_base,
    unsigned long long chunk_count,
    double u,
    double sub_min,
    double min_norm,
    double cand_thresh,
    unsigned long long* d_best_packed,
    double* d_sum_err,
    unsigned long long* d_hist,
    unsigned long long* d_cand_count,
    unsigned long long* d_cand_bits,
    unsigned int max_cands,
    unsigned long long* d_nonfin_count
) {{
    unsigned long long local_tid = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_count) return;
    unsigned long long g = chunk_base + local_tid;
    unsigned short ax = static_cast<unsigned short>((g >> 16) & 0xFFFFULL);
    unsigned short ay = static_cast<unsigned short>(g & 0xFFFFULL);
    ImplC a = make_impl_c(ax, ay);
    DevC da{{load_d(ax), load_d(ay)}};
    DevC db{{0.0, 0.0}}, dc{{0.0, 0.0}};
    DevC comp;
    {comp_expr}
    DevC ex = {dev_call};
    {err_stmt}
    if (!d_isfin(eu)) {{
        atomicAdd(d_nonfin_count, 1ULL);
        atomicAdd(&d_hist[4095], 1ULL);
        unsigned long long slot = atomicAdd(d_cand_count, 1ULL);
        if (slot < max_cands) d_cand_bits[slot] = g;
        return;
    }}
    dev_record_best(d_best_packed, static_cast<float>(eu), static_cast<unsigned int>(local_tid));
    atomicAdd(d_sum_err, eu);
    atomicAdd(&d_hist[dev_hist_bin(eu)], 1ULL);
    if (eu >= cand_thresh) {{
        unsigned long long slot = atomicAdd(d_cand_count, 1ULL);
        if (slot < max_cands) d_cand_bits[slot] = g;
    }}
}}
"""
    else:
        kernel_src = f"""
extern "C" __global__ void k_exhaustive_binary(
    const unsigned short* tbl,
    unsigned int tbl_n,
    double u,
    double sub_min,
    double min_norm,
    double cand_thresh,
    unsigned long long* d_best_packed,
    double* d_sum_err,
    unsigned long long* d_hist,
    unsigned long long* d_cand_count,
    unsigned long long* d_cand_bits,
    unsigned int max_cands,
    unsigned long long* d_nonfin_count
) {{
    unsigned long long g = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long total = static_cast<unsigned long long>(tbl_n) * tbl_n;
    if (g >= total) return;
    unsigned int ia = static_cast<unsigned int>(g / tbl_n);
    unsigned int ib = static_cast<unsigned int>(g % tbl_n);
    unsigned int ic = (ia * 131u + ib * 977u) % tbl_n;
    unsigned short ax = tbl[2 * ia], ay = tbl[2 * ia + 1];
    unsigned short bx = tbl[2 * ib], by = tbl[2 * ib + 1];
    unsigned short cx = tbl[2 * ic], cy = tbl[2 * ic + 1];
    ImplC a = make_impl_c(ax, ay);
    ImplC b = make_impl_c(bx, by);
    ImplC c = make_impl_c(cx, cy);
    DevC da{{load_d(ax), load_d(ay)}};
    DevC db{{load_d(bx), load_d(by)}};
    DevC dc{{load_d(cx), load_d(cy)}};
    DevC comp;
    {comp_expr}
    DevC ex = {dev_call};
    {err_stmt}
    if (!d_isfin(eu)) {{
        atomicAdd(d_nonfin_count, 1ULL);
        atomicAdd(&d_hist[4095], 1ULL);
        unsigned long long slot = atomicAdd(d_cand_count, 1ULL);
        if (slot < max_cands) d_cand_bits[slot] = g;
        return;
    }}
    dev_record_best(d_best_packed, static_cast<float>(eu), static_cast<unsigned int>(g));
    atomicAdd(d_sum_err, eu);
    atomicAdd(&d_hist[dev_hist_bin(eu)], 1ULL);
    if (eu >= cand_thresh) {{
        unsigned long long slot = atomicAdd(d_cand_count, 1ULL);
        if (slot < max_cands) d_cand_bits[slot] = g;
    }}
}}
"""

    code = (
        DEVREF_CUDA_CORE
        + load_helper
        + inc
        + t_alias
        + make_c
        + extract
        + kernel_src
    )

    opts = ["-std=c++20", f"-I{REPO_ROOT / 'include'}"]
    for inc in _find_cuda_include_dirs():
        opts.append(f"-I{inc}")
    opts.extend(flags)
    cc_major, cc_minor = cp.cuda.Device().compute_capability
    arch = int(f"{cc_major}{cc_minor}")
    cubin, _ = cp.cuda.compiler.compile_using_nvrtc(code, options=tuple(opts), arch=arch)
    mod = cp.cuda.Module()
    mod.load(cubin)
    if spec.arity == 1:
        return (mod.get_function("k_exhaustive_unary"), None, spec.arity, real_valued, mod)
    return (None, mod.get_function("k_exhaustive_binary"), spec.arity, real_valued, mod)


def _decode_pair(dtype: str, bx: int, by: int) -> complex:
    arr = decode(dtype, np.array([[bx, by]], dtype=np.uint16))
    return complex(arr[0])


def _eval_pair_mp(impl: str, func: str, dtype: str, flags: tuple[str, ...], args: list[complex]) -> float:
    from cplx_harness.codec import encode
    from cplx_harness.runtime import build

    fn = build(impl, func, dtype, flags=flags)
    enc = [encode(dtype, np.array([z], dtype=np.complex128)) for z in args]
    raw_out = fn(*enc)
    spec = FUNCS[func]
    comp_v = float(decode_real(dtype, raw_out)[0]) if spec.real_valued else complex(decode(dtype, raw_out)[0])
    if any(not (math.isfinite(z.real) and math.isfinite(z.imag)) for z in args):
        exp = expected(func, *args)
        if exp is not None:
            if spec.real_valued:
                ok = exp.re is None or _matches_scalar(exp.re, float(comp_v), dtype)
            else:
                zv = complex(comp_v)
                ok = (exp.re is None or _matches_scalar(exp.re, zv.real, dtype)) and (
                    exp.im is None or _matches_scalar(exp.im, zv.imag, dtype)
                )
            return 0.0 if ok else float("inf")
    try:
        ex = reference(func, *args)
    except (ValueError, ZeroDivisionError):
        return 0.0
    if func in ("pow", "pow_real"):
        return pow_conditioned_error_u(dtype, comp_v, args[0], args[1], ex, is_real_exp=(func == "pow_real"))
    rnd = round_to(dtype, ex)
    if ex == 0:
        c_comp = complex(comp_v)
        return 0.0 if c_comp == 0 else normwise_error_u(dtype, c_comp, ex)
    c_comp = complex(comp_v)
    c_rnd = complex(rnd)
    if c_comp == c_rnd and math.isfinite(c_comp.real) and math.isfinite(c_comp.imag):
        return 0.0
    return normwise_error_u(dtype, comp_v, rnd)


def _binary_16bit_table(dtype: str) -> np.ndarray:
    from cplx_harness.codec import encode

    special_vals = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, math.inf, -math.inf, math.nan]
    pairs: list[complex] = [complex(x, y) for x in special_vals[:8] for y in special_vals[:8]]
    pairs.extend(complex(x, y) for x in special_vals[8:] for y in special_vals[:4])
    table_list = [encode(dtype, np.array(pairs, dtype=np.complex128))]

    per_reg = (_BINARY_TABLE_N - len(pairs)) // len(REGIONS) + 1
    for i, reg in enumerate(REGIONS):
        arr = sample(reg, dtype, per_reg, seed=20261129 + i * 97)
        table_list.append(encode(dtype, arr))
    merged = np.concatenate(table_list, axis=0)[:_BINARY_TABLE_N]
    return np.ascontiguousarray(merged, dtype=np.uint16)


def run_exhaustive_16bit(
    impl: str,
    func: str,
    dtype: str,
    flags: Sequence[str] = (),
    check_specials: bool = True,
    special_mismatches_override: int | None = None,
) -> RegionResult:
    from cplx_harness.runner import RegionResult

    flag_tup = tuple(flags)
    k_unary, k_binary, arity, _, _ = _compile_exhaustive_module(impl, func, dtype, flag_tup)
    u, sub_min, min_norm = _FORMAT_CONSTS[dtype]
    max_cands = 256
    cand_thresh = 2.0

    d_sum_err = cp.zeros(1, dtype=cp.float64)
    d_hist = cp.zeros(HIST_BINS, dtype=cp.uint64)
    d_cand_count = cp.zeros(1, dtype=cp.uint64)
    d_cand_bits = cp.zeros(max_cands, dtype=cp.uint64)
    d_nonfin_count = cp.zeros(1, dtype=cp.uint64)

    if arity == 1:
        region_name = "exhaustive_2p32"
        total_n = 1 << 32
        n_chunks = total_n // _CHUNK_ELEMS_UNARY
        d_chunk_best = cp.zeros(n_chunks, dtype=cp.uint64)
        block = 256
        grid = (_CHUNK_ELEMS_UNARY + block - 1) // block
        for cid in range(n_chunks):
            base = cid * _CHUNK_ELEMS_UNARY
            k_unary(
                (grid,),
                (block,),
                (
                    np.uint64(base),
                    np.uint64(_CHUNK_ELEMS_UNARY),
                    np.float64(u),
                    np.float64(sub_min),
                    np.float64(min_norm),
                    np.float64(cand_thresh),
                    d_chunk_best[cid : cid + 1],
                    d_sum_err,
                    d_hist,
                    d_cand_count,
                    d_cand_bits,
                    np.uint32(max_cands),
                    d_nonfin_count,
                ),
            )
        cp.cuda.get_current_stream().synchronize()

        h_best = cp.asnumpy(d_chunk_best)
        best_cid = int(np.argmax(h_best >> np.uint64(32)))
        best_packed = int(h_best[best_cid])
        best_local = best_packed & 0xFFFFFFFF
        best_g = best_cid * _CHUNK_ELEMS_UNARY + best_local
        gpu_best_err = float(np.frombuffer(np.uint32(best_packed >> 32).tobytes(), dtype=np.float32)[0])

        cand_list = [best_g]
        cand_n = min(max_cands, int(cp.asnumpy(d_cand_count)[0]))
        if cand_n > 0:
            cand_list.extend(int(v) for v in cp.asnumpy(d_cand_bits[:cand_n]))

        max_mp_err = -1.0
        worst_input: list[list[float]] = []
        for g in set(cand_list):
            ax = (g >> 16) & 0xFFFF
            ay = g & 0xFFFF
            z = _decode_pair(dtype, ax, ay)
            e_mp = _eval_pair_mp(impl, func, dtype, flag_tup, [z])
            if not math.isfinite(e_mp):
                max_mp_err = float("inf")
                worst_input = [[float(z.real), float(z.imag)]]
            elif math.isfinite(max_mp_err) and e_mp >= max_mp_err:
                max_mp_err = e_mp
                worst_input = [[float(z.real), float(z.imag)]]
        max_err = max_mp_err if max_mp_err >= 0.0 else gpu_best_err
    else:
        region_name = "exhaustive_binary_16m"
        tbl = _binary_16bit_table(dtype)
        tbl_n = len(tbl)
        total_n = tbl_n * tbl_n
        d_tbl = cp.asarray(tbl.reshape(-1))
        d_best_packed = cp.zeros(1, dtype=cp.uint64)
        block = 256
        grid = (total_n + block - 1) // block
        k_binary(
            (grid,),
            (block,),
            (
                d_tbl,
                np.uint32(tbl_n),
                np.float64(u),
                np.float64(sub_min),
                np.float64(min_norm),
                np.float64(cand_thresh),
                d_best_packed,
                d_sum_err,
                d_hist,
                d_cand_count,
                d_cand_bits,
                np.uint32(max_cands),
                d_nonfin_count,
            ),
        )
        cp.cuda.get_current_stream().synchronize()

        best_packed = int(cp.asnumpy(d_best_packed)[0])
        best_g = best_packed & 0xFFFFFFFF
        gpu_best_err = float(np.frombuffer(np.uint32(best_packed >> 32).tobytes(), dtype=np.float32)[0])

        cand_list = [best_g]
        cand_n = min(max_cands, int(cp.asnumpy(d_cand_count)[0]))
        if cand_n > 0:
            cand_list.extend(int(v) for v in cp.asnumpy(d_cand_bits[:cand_n]))

        max_mp_err = -1.0
        worst_input = []
        for g in set(cand_list):
            ia = g // tbl_n
            ib = g % tbl_n
            ic = (ia * 131 + ib * 977) % tbl_n
            za = _decode_pair(dtype, int(tbl[ia, 0]), int(tbl[ia, 1]))
            zb = _decode_pair(dtype, int(tbl[ib, 0]), int(tbl[ib, 1]))
            args = [za, zb] if arity == 2 else [za, zb, _decode_pair(dtype, int(tbl[ic, 0]), int(tbl[ic, 1]))]
            e_mp = _eval_pair_mp(impl, func, dtype, flag_tup, args)
            if not math.isfinite(e_mp):
                max_mp_err = float("inf")
                worst_input = [[float(z.real), float(z.imag)] for z in args]
            elif math.isfinite(max_mp_err) and e_mp >= max_mp_err:
                max_mp_err = e_mp
                worst_input = [[float(z.real), float(z.imag)] for z in args]
        max_err = max_mp_err if max_mp_err >= 0.0 else gpu_best_err

    hist = cp.asnumpy(d_hist)
    nonfin_cnt = int(cp.asnumpy(d_nonfin_count)[0])
    sum_err = float(cp.asnumpy(d_sum_err)[0])

    if not math.isfinite(max_err) or (nonfin_cnt > max_cands):
        max_err = float("inf")
        p999_err = float("inf")
        mean_err = float("inf")
    else:
        p999_err = hist_quantile(hist, 0.999)
        mean_err = sum_err / max(1, total_n)

    if special_mismatches_override is not None:
        spec_mism = special_mismatches_override
    else:
        spec_mism = len(run_special_matrix(impl, func, dtype, flags=flag_tup)) if check_specials else 0

    return RegionResult(
        func=func,
        impl=impl,
        dtype=dtype,
        region=region_name,
        n=total_n,
        max_err_u=max_err,
        p999_err_u=p999_err,
        mean_err_u=mean_err,
        worst_input=worst_input,
        special_mismatches=spec_mism,
    )
