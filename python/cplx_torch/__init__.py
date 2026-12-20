"""cplx_torch: High-speed complex neural-network layers and GPU wave/VSA/geometry ops."""

from __future__ import annotations

import importlib.util

from . import cupy_api as cupy_api
from ._loader import is_native_available, load_native

__version__ = "0.5.0"

__all__ = ["__version__", "is_native_available", "load_native", "cupy_api"]

if importlib.util.find_spec("torch") is not None:
    from . import audio as audio
    from . import comms as comms
    from . import device as device
    from . import functional as functional
    from . import geometry as geometry
    from . import gnn as gnn
    from . import init as init
    from . import linalg as linalg
    from . import losses as losses
    from . import mri as mri
    from . import nn as nn
    from . import optim as optim
    from . import quant as quant
    from . import quantum as quantum
    from . import radar as radar
    from . import spectral as spectral
    from . import special as special
    from . import vsa as vsa
    from . import wave as wave
    from ._custom_ops import register_custom_ops
    from .device import gpu_info, supports_bf16_tensor_cores, supports_wmma_flash_attention
    from .linalg import hermitian_eigh, unitary_polar_project
    from .mri import (
        EsNufft2d,
        EsNufft2dAdjoint,
        EsNufft3d,
        EsNufft3dAdjoint,
        KbNufft2d,
        KbNufft2dAdjoint,
        KbNufft3d,
        KbNufft3dAdjoint,
        NufftPlan2d,
        NufftPlan3d,
    )
    from .quant import ComplexPolarQuantLinear, polar_dequantize, polar_quantize
    from .functional import (
        cardioid,
        cayley_unitary,
        combine_3m,
        combine_4m,
        complex_adaptive_avg_pool2d,
        complex_avg_pool2d,
        complex_batch_norm,
        complex_conv1d,
        complex_conv2d,
        complex_conv_transpose2d,
        complex_diag_scan,
        complex_dropout,
        complex_dropout2d,
        complex_group_norm,
        complex_instance_norm,
        complex_layernorm,
        complex_linear,
        complex_rmsnorm,
        complex_softmax,
        crelu,
        mod_max_pool2d,
        mod_silu,
        mod_swiglu,
        mod_tanh,
        modrelu,
        ozaki_fp64_matmul,
        rotary,
        selective_complex_scan,
        split_3m,
        split_gelu,
        split_to_planar,
        zrelu,
    )
    from .nn import (
        ComplexAdaptiveAvgPool2d,
        ComplexAvgPool2d,
        ComplexBatchNorm1d,
        ComplexBatchNorm2d,
        ComplexCReLU,
        ComplexCardioid,
        ComplexCayleyLinear,
        ComplexConv1d,
        ComplexConv2d,
        ComplexConvTranspose2d,
        ComplexDepthwiseConv2d,
        ComplexDropout,
        ComplexDropout2d,
        ComplexGELU,
        ComplexGroupNorm,
        ComplexInstanceNorm2d,
        ComplexLRUBlock,
        ComplexLayerNorm,
        ComplexLinear,
        ComplexModMaxPool2d,
        ComplexModReLU,
        ComplexModTanh,
        ComplexRMSNorm,
        ComplexRotary,
        ComplexSiLU,
        ComplexSoftmax,
        ComplexSwiGLU,
        ComplexTransformerBlock,
        ComplexZReLU,
    )
    from .optim import ComplexAdamW
    from .spectral import (
        ComplexAttention,
        ComplexSpectralConv1d,
        ComplexSpectralConv2d,
        ComplexSpectralFilter1d,
        complex_attention,
        spectral_filter_1d,
    )
    from .wave import AngularSpectrumLayer, angular_spectrum_propagate, cis, helmholtz_greens_3d

    register_custom_ops()

    __all__ += [
        "device",
        "gpu_info",
        "supports_bf16_tensor_cores",
        "supports_wmma_flash_attention",
        "register_custom_ops",
        "linalg",
        "quant",
        "hermitian_eigh",
        "unitary_polar_project",
        "polar_quantize",
        "polar_dequantize",
        "ComplexPolarQuantLinear",
        "KbNufft2d",
        "KbNufft2dAdjoint",
        "KbNufft3d",
        "KbNufft3dAdjoint",
        "EsNufft2d",
        "EsNufft2dAdjoint",
        "EsNufft3d",
        "EsNufft3dAdjoint",
        "NufftPlan2d",
        "NufftPlan3d",
        "ozaki_fp64_matmul",
        "spectral_filter_1d",
        "ComplexSpectralFilter1d",
        "functional",
        "nn",
        "init",
        "losses",
        "optim",
        "spectral",
        "wave",
        "vsa",
        "geometry",
        "gnn",
        "mri",
        "radar",
        "comms",
        "quantum",
        "audio",
        "modrelu",
        "cardioid",
        "zrelu",
        "crelu",
        "split_gelu",
        "mod_silu",
        "mod_tanh",
        "mod_swiglu",
        "complex_dropout",
        "complex_dropout2d",
        "complex_softmax",
        "mod_max_pool2d",
        "complex_avg_pool2d",
        "complex_adaptive_avg_pool2d",
        "complex_batch_norm",
        "complex_group_norm",
        "complex_instance_norm",
        "complex_conv1d",
        "complex_conv2d",
        "complex_conv_transpose2d",
        "cayley_unitary",
        "rotary",
        "complex_layernorm",
        "complex_rmsnorm",
        "complex_diag_scan",
        "selective_complex_scan",
        "complex_linear",
        "split_to_planar",
        "combine_4m",
        "split_3m",
        "combine_3m",
        "ComplexAdamW",
        "ComplexModReLU",
        "ComplexCardioid",
        "ComplexZReLU",
        "ComplexCReLU",
        "ComplexGELU",
        "ComplexSiLU",
        "ComplexModTanh",
        "ComplexDropout",
        "ComplexDropout2d",
        "ComplexSoftmax",
        "ComplexModMaxPool2d",
        "ComplexAvgPool2d",
        "ComplexAdaptiveAvgPool2d",
        "ComplexBatchNorm1d",
        "ComplexBatchNorm2d",
        "ComplexGroupNorm",
        "ComplexInstanceNorm2d",
        "ComplexConv1d",
        "ComplexConv2d",
        "ComplexConvTranspose2d",
        "ComplexDepthwiseConv2d",
        "ComplexCayleyLinear",
        "ComplexSwiGLU",
        "ComplexTransformerBlock",
        "ComplexLRUBlock",
        "ComplexRotary",
        "ComplexLayerNorm",
        "ComplexRMSNorm",
        "ComplexLinear",
        "ComplexAttention",
        "ComplexSpectralConv1d",
        "ComplexSpectralConv2d",
        "complex_attention",
        "AngularSpectrumLayer",
        "angular_spectrum_propagate",
        "cis",
        "helmholtz_greens_3d",
    ]
