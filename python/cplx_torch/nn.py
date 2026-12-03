"""PyTorch nn.Module layers built on fused CUDA 13.5 cplx_ops kernels."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from . import functional as CF


class ComplexModReLU(nn.Module):
    def __init__(
        self,
        num_features: int | None = None,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        shape = (num_features,) if num_features is not None else (1,)
        self.bias = nn.Parameter(torch.zeros(shape, dtype=dtype))
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.modrelu(z, self.bias, eps=self.eps)


class ComplexCardioid(nn.Module):
    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.cardioid(z, eps=self.eps)


class ComplexZReLU(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.zrelu(z)


class ComplexCReLU(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.crelu(z)


class ComplexRotary(nn.Module):
    def forward(self, z: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
        return CF.rotary(z, cos_t, sin_t)


class ComplexLayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if elementwise_affine:
            init_g = torch.zeros((self.normalized_shape, 3), dtype=torch.float32)
            # Symmetric 2x2 whitening scale initialized to I / sqrt(2) -> covariance eigenvalues 1 => unit norm
            init_g[:, 0] = 1.0
            init_g[:, 1] = 1.0
            self.gamma = nn.Parameter(init_g)
            if dtype == torch.bfloat16:
                self.beta = nn.Parameter(torch.zeros((self.normalized_shape, 2), dtype=torch.bfloat16))
            else:
                self.beta = nn.Parameter(torch.zeros(self.normalized_shape, dtype=dtype))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_layernorm(x, self.gamma, self.beta, eps=self.eps)


class ComplexRMSNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        complex_weight: bool = False,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        if elementwise_affine:
            if complex_weight:
                if dtype == torch.bfloat16:
                    w = torch.zeros((self.normalized_shape, 2), dtype=torch.bfloat16)
                    w[:, 0] = 1.0
                    self.gamma = nn.Parameter(w)
                else:
                    self.gamma = nn.Parameter(torch.ones(self.normalized_shape, dtype=dtype))
            else:
                self.gamma = nn.Parameter(torch.ones(self.normalized_shape, dtype=torch.float32))
        else:
            self.register_parameter("gamma", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_rmsnorm(x, self.gamma, eps=self.eps)


class ComplexLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        precision: str = "auto",
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.precision = precision

        scale = 1.0 / math.sqrt(2.0 * self.in_features)
        wr = torch.randn((self.out_features, self.in_features), dtype=torch.float32) * scale
        wi = torch.randn((self.out_features, self.in_features), dtype=torch.float32) * scale
        if dtype == torch.bfloat16:
            w = torch.stack((wr, wi), dim=-1).to(torch.bfloat16)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros((self.out_features, 2), dtype=torch.bfloat16)) if bias else None
        else:
            w = torch.complex(wr, wi).to(dtype)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.precision == "native" and x.dtype in (torch.complex64, torch.complex128):
            return torch.nn.functional.linear(x, self.weight, self.bias)
        return CF.complex_linear(x, self.weight, self.bias, precision=self.precision)


class ComplexGELU(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.split_gelu(z)


class ComplexSiLU(nn.Module):
    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.mod_silu(z, eps=self.eps)


class ComplexModTanh(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.mod_tanh(z)


class ComplexDropout(nn.Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.complex_dropout(z, p=self.p, training=self.training)


class ComplexDropout2d(nn.Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.complex_dropout2d(z, p=self.p, training=self.training)


class ComplexSoftmax(nn.Module):
    def __init__(self, dim: int = -1, tau: float = 1.0, phase_preserve: bool = True, eps: float = 1e-12) -> None:
        super().__init__()
        self.dim = int(dim)
        self.tau = float(tau)
        self.phase_preserve = bool(phase_preserve)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return CF.complex_softmax(z, dim=self.dim, tau=self.tau, phase_preserve=self.phase_preserve, eps=self.eps)


class ComplexModMaxPool2d(nn.Module):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.mod_max_pool2d(x, self.kernel_size, stride=self.stride, padding=self.padding)


class ComplexAvgPool2d(nn.Module):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        count_include_pad: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.count_include_pad = bool(count_include_pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_avg_pool2d(
            x, self.kernel_size, stride=self.stride, padding=self.padding, count_include_pad=self.count_include_pad
        )


class ComplexAdaptiveAvgPool2d(nn.Module):
    def __init__(self, output_size: int | tuple[int, int]) -> None:
        super().__init__()
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_adaptive_avg_pool2d(x, self.output_size)


class _ComplexBatchNormBase(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        if affine:
            init_g = torch.zeros((self.num_features, 3), dtype=torch.float32)
            init_g[:, 0] = 1.0
            init_g[:, 1] = 1.0
            self.weight = nn.Parameter(init_g)
            if dtype == torch.bfloat16:
                self.bias = nn.Parameter(torch.zeros((self.num_features, 2), dtype=torch.bfloat16))
            else:
                self.bias = nn.Parameter(torch.zeros(self.num_features, dtype=dtype))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        if track_running_stats:
            self.register_buffer("running_mean", torch.zeros(self.num_features, dtype=torch.complex64))
            rc = torch.zeros((self.num_features, 3), dtype=torch.float32)
            rc[:, 0] = 1.0
            rc[:, 1] = 1.0
            self.register_buffer("running_cov", rc)
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_cov", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_batch_norm(
            x,
            self.running_mean,
            self.running_cov,
            self.weight,
            self.bias,
            training=self.training or (not self.track_running_stats),
            momentum=self.momentum,
            eps=self.eps,
        )


class ComplexBatchNorm1d(_ComplexBatchNormBase):
    pass


class ComplexBatchNorm2d(_ComplexBatchNormBase):
    pass


class ComplexGroupNorm(nn.Module):
    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError("num_channels must be divisible by num_groups")
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        if affine:
            init_g = torch.zeros((self.num_channels, 3), dtype=torch.float32)
            init_g[:, 0] = 1.0
            init_g[:, 1] = 1.0
            self.weight = nn.Parameter(init_g)
            if dtype == torch.bfloat16:
                self.bias = nn.Parameter(torch.zeros((self.num_channels, 2), dtype=torch.bfloat16))
            else:
                self.bias = nn.Parameter(torch.zeros(self.num_channels, dtype=dtype))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_group_norm(x, self.num_groups, self.weight, self.bias, eps=self.eps)


class ComplexInstanceNorm2d(ComplexGroupNorm):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__(num_features, num_features, eps=eps, affine=affine, dtype=dtype)


class ComplexConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        precision: str = "auto",
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        from .init import complex_kaiming_normal_
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.precision = precision
        w_shape = (out_channels, in_channels // groups, kernel_size)
        if dtype == torch.bfloat16:
            w = torch.empty((*w_shape, 2), dtype=torch.bfloat16)
            complex_kaiming_normal_(w)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros((out_channels, 2), dtype=torch.bfloat16)) if bias else None
        else:
            w = torch.empty(w_shape, dtype=dtype)
            complex_kaiming_normal_(w)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_conv1d(
            x, self.weight, self.bias,
            stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups,
            precision=self.precision,
        )


class ComplexConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        precision: str = "auto",
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        from .init import complex_kaiming_normal_
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.precision = precision
        w_shape = (out_channels, in_channels // groups, kh, kw)
        if dtype == torch.bfloat16:
            w = torch.empty((*w_shape, 2), dtype=torch.bfloat16)
            complex_kaiming_normal_(w)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros((out_channels, 2), dtype=torch.bfloat16)) if bias else None
        else:
            w = torch.empty(w_shape, dtype=dtype)
            complex_kaiming_normal_(w)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_conv2d(
            x, self.weight, self.bias,
            stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups,
            precision=self.precision,
        )


class ComplexDepthwiseConv2d(ComplexConv2d):
    def __init__(
        self,
        channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = True,
        precision: str = "auto",
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__(
            channels, channels, kernel_size, stride=stride, padding=padding, dilation=dilation,
            groups=channels, bias=bias, precision=precision, dtype=dtype,
        )


class ComplexConvTranspose2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        output_padding: int | tuple[int, int] = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int = 1,
        precision: str = "auto",
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        from .init import complex_kaiming_normal_
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.dilation = dilation
        self.precision = precision
        w_shape = (in_channels, out_channels // groups, kh, kw)
        if dtype == torch.bfloat16:
            w = torch.empty((*w_shape, 2), dtype=torch.bfloat16)
            complex_kaiming_normal_(w)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros((out_channels, 2), dtype=torch.bfloat16)) if bias else None
        else:
            w = torch.empty(w_shape, dtype=dtype)
            complex_kaiming_normal_(w)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(torch.zeros(out_channels, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CF.complex_conv_transpose2d(
            x, self.weight, self.bias,
            stride=self.stride, padding=self.padding, output_padding=self.output_padding,
            groups=self.groups, dilation=self.dilation, precision=self.precision,
        )


class ComplexCayleyLinear(nn.Module):
    """Exact unitary linear transform W = (I - A)(I + A)^{-1} for norm-preserving stability."""

    def __init__(self, features: int, bias: bool = False, dtype: torch.dtype = torch.complex64) -> None:
        super().__init__()
        self.features = int(features)
        self.skew_param = nn.Parameter(torch.zeros((self.features, self.features), dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(self.features, dtype=dtype)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        U = CF.cayley_unitary(self.skew_param)
        out = torch.matmul(x, U.t())
        return out + self.bias if self.bias is not None else out


class ComplexSwiGLU(nn.Module):
    """Complex Gated FFN using a fused gate+value projection and CUDA mod_silu(gate) * value."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int | None = None,
        bias: bool = True,
        precision: str = "auto",
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        h = (d_model * 8) // 3 if hidden_dim is None else int(hidden_dim)
        self.hidden_dim = h
        self.w_gate_val = ComplexLinear(d_model, 2 * h, bias=bias, precision=precision, dtype=dtype)
        self.w_out = ComplexLinear(h, d_model, bias=bias, precision=precision, dtype=dtype)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        # Backward compatibility with pre-v0.5.0 checkpoints storing separate w_gate / w_val
        gw_k, vw_k = prefix + "w_gate.weight", prefix + "w_val.weight"
        gb_k, vb_k = prefix + "w_gate.bias", prefix + "w_val.bias"
        if gw_k in state_dict and vw_k in state_dict and (prefix + "w_gate_val.weight") not in state_dict:
            state_dict[prefix + "w_gate_val.weight"] = torch.cat((state_dict.pop(gw_k), state_dict.pop(vw_k)), dim=0)
            if gb_k in state_dict and vb_k in state_dict:
                state_dict[prefix + "w_gate_val.bias"] = torch.cat((state_dict.pop(gb_k), state_dict.pop(vb_k)), dim=0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gv = self.w_gate_val(x)
        split_dim = -2 if CF.is_cbf16(gv) else -1
        gate, val = gv.chunk(2, dim=split_dim)
        return self.w_out(CF.mod_swiglu(gate, val))


class ComplexTransformerBlock(nn.Module):
    """Pre-norm Complex Transformer block: RMSNorm + Hermitian Attention + ComplexSwiGLU."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int | None = None,
        score_mode: str = "real",
        dropout: float = 0.0,
        precision: str = "auto",
    ) -> None:
        super().__init__()
        from .spectral import complex_attention
        self._attn_fn = complex_attention
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.score_mode = score_mode
        self.norm1 = ComplexRMSNorm(d_model)
        self.q_proj = ComplexLinear(d_model, d_model, precision=precision)
        self.k_proj = ComplexLinear(d_model, d_model, precision=precision)
        self.v_proj = ComplexLinear(d_model, d_model, precision=precision)
        self.o_proj = ComplexLinear(d_model, d_model, precision=precision)
        self.drop1 = ComplexDropout(dropout)
        self.norm2 = ComplexRMSNorm(d_model)
        self.ffn = ComplexSwiGLU(d_model, hidden_dim=ffn_dim, precision=precision)
        self.drop2 = ComplexDropout(dropout)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        attn = self._attn_fn(q, k, v, score_mode=self.score_mode, causal=causal)
        x = x + self.drop1(self.o_proj(attn.transpose(1, 2).reshape(B, S, self.d_model)))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class ComplexLRUBlock(nn.Module):
    """Linear Recurrent Unit (Orvieto et al. 2023) backed by parallel CUDA complex_diag_scan."""

    def __init__(
        self,
        d_model: int,
        state_dim: int | None = None,
        r_min: float = 0.0,
        r_max: float = 0.999,
        max_phase: float = 6.283185307179586,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.state_dim = self.d_model if state_dim is None else int(state_dim)
        u1 = torch.rand(self.state_dim)
        # Uniform disk ring init between r_min and r_max
        r = torch.sqrt(u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2).clamp(1e-4, 0.9999)
        self.nu_log = nn.Parameter(torch.log(-torch.log(r)))
        self.theta_log = nn.Parameter(torch.log(torch.rand(self.state_dim) * max_phase + 1e-4))
        self.norm = ComplexRMSNorm(self.d_model)
        self.in_proj = ComplexLinear(self.d_model, self.state_dim)
        self.out_proj = ComplexLinear(self.state_dim, self.d_model)
        self.skip = nn.Parameter(torch.ones(self.d_model, dtype=torch.complex64))
        self.drop = ComplexDropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d_model] complex."""
        B, T, _ = x.shape
        h_in = self.norm(x)
        mag = torch.exp(-torch.exp(self.nu_log))
        theta = torch.exp(self.theta_log)
        lam = torch.complex(mag * torch.cos(theta), mag * torch.sin(theta))
        gamma_norm = torch.sqrt((1.0 - mag * mag).clamp_min(1e-6))
        u = self.in_proj(h_in) * gamma_norm
        a = lam.view(1, 1, self.state_dim).expand(B, T, self.state_dim).contiguous()
        states = CF.complex_diag_scan(a, u)
        y = self.drop(self.out_proj(states)) + x * self.skip
        return y

