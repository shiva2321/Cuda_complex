"""Hardware capability discovery and cross-GPU dispatch helpers for cplx_torch."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch

from ._loader import is_native_available


@lru_cache(maxsize=16)
def _device_capability_cached(dev_index: int) -> tuple[int, int]:
    return tuple(int(x) for x in torch.cuda.get_device_capability(dev_index))


def supports_bf16_tensor_cores(device: torch.device | int | str | None = None) -> bool:
    """Return True iff the target CUDA device has hardware BF16 Tensor Cores (sm_80+)."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        d = torch.device(device)
        if d.type != "cuda":
            return False
        idx = torch.cuda.current_device() if d.index is None else d.index
    major, _ = _device_capability_cached(idx)
    return major >= 8


def supports_wmma_flash_attention(device: torch.device | int | str | None = None) -> bool:
    """Return True iff the target CUDA device supports TF32 WMMA Flash Modulus Attention (sm_80+)."""
    return supports_bf16_tensor_cores(device)


def use_cuda_native(t: torch.Tensor) -> bool:
    """Return True if `t` is a CUDA tensor and the compiled cplx_ops native bridge is loaded."""
    return bool(t.is_cuda and is_native_available())


def gpu_info(device: int | torch.device | str | None = None) -> dict[str, Any]:
    """Return structured hardware capability and recommended precision metadata."""
    native_ok = is_native_available()
    cuda_ok = torch.cuda.is_available()
    if not cuda_ok or (device is not None and isinstance(device, (str, torch.device)) and torch.device(device).type == "cpu"):
        return {
            "cuda_available": cuda_ok,
            "native_available": native_ok,
            "device": "cpu",
            "device_name": "CPU",
            "compute_capability": None,
            "sm_arch": "cpu",
            "supports_fp16_tc": False,
            "supports_bf16_tc": False,
            "supports_tf32_tc": False,
            "supports_fp8_tc": False,
            "supports_wmma_flash_attn": False,
            "recommended_linear_precision": "native",
            "total_memory_gb": None,
        }

    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        d = torch.device(device)
        idx = torch.cuda.current_device() if d.index is None else d.index

    props = torch.cuda.get_device_properties(idx)
    cc = (int(props.major), int(props.minor))
    fp16_tc = cc >= (7, 0)
    bf16_tc = cc >= (8, 0)
    tf32_tc = cc >= (8, 0)
    fp8_tc = cc >= (8, 9)
    rec = "3m_bf16" if bf16_tc else ("3m_fp16" if fp16_tc else "native")
    return {
        "cuda_available": True,
        "native_available": native_ok,
        "device": f"cuda:{idx}",
        "device_name": str(props.name),
        "compute_capability": cc,
        "sm_arch": f"sm_{cc[0]}{cc[1]}",
        "supports_fp16_tc": fp16_tc,
        "supports_bf16_tc": bf16_tc,
        "supports_tf32_tc": tf32_tc,
        "supports_fp8_tc": fp8_tc,
        "supports_wmma_flash_attn": bf16_tc,
        "recommended_linear_precision": rec,
        "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
    }
