"""Archived initial FP16 / packed-INT4 kernel for controlled performance comparisons.

Consumes quantization.packing.PackedGroupwiseInt4 directly. Only activation
tiles, packed bytes, scales, and optional bias are read from global memory;
decoded weight tiles stay inside the kernel. No full unpacked/decoded weight
matrix is allocated. This fixed-tile implementation has not been tuned.

Normal execution requires CUDA. TRITON_INTERPRET=1, set before importing this
module, explicitly enables Triton's CPU interpreter for correctness checks.
Interpreter results are not GPU execution or performance measurements.
"""

import math
import os

import torch
import triton
import triton.language as tl
from torch import Tensor

from quantization.packing import PackedGroupwiseInt4


@triton.jit
def _packed_int4_linear(
    X, W, S, BIAS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    GROUP_SIZE: tl.constexpr, HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    bytes_per_row = tl.cdiv(K, 2)
    groups_per_row = tl.cdiv(K, GROUP_SIZE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + k_offsets
        x = tl.load(
            X + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < K), other=0,
        )
        # W is [N, ceil(K/2)], but the decoded tile is [BLOCK_K, BLOCK_N]
        # so tl.dot computes X @ W.T. Each k selects its low or high nibble.
        packed = tl.load(
            W + cols[None, :] * bytes_per_row + k[:, None] // 2,
            mask=(cols[None, :] < N) & (k[:, None] < K), other=0,
        ).to(tl.int32)
        code = (packed >> ((k[:, None] % 2) * 4)) & 15
        code = tl.where(code >= 8, code - 16, code)
        scale = tl.load(
            S + cols[None, :] * groups_per_row + k[:, None] // GROUP_SIZE,
            mask=(cols[None, :] < N) & (k[:, None] < K), other=0,
        )
        # Match the Python reference: FP32 rescale followed by FP16 rounding.
        weight = (code.to(tl.float32) * scale).to(tl.float16)
        acc = tl.dot(x, weight, acc)

    if HAS_BIAS:
        bias = tl.load(BIAS + cols, mask=cols < N, other=0).to(tl.float32)
        acc += bias[None, :]
    tl.store(
        Y + rows[:, None] * N + cols[None, :], acc.to(tl.float16),
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


@torch.no_grad()
def linear(inputs: Tensor, packed: PackedGroupwiseInt4, bias: Tensor | None = None) -> Tensor:
    """Compute (..., K) @ packed_weights.T + bias, returning FP16 (..., N).

    Inputs must be FP16; scales must be contiguous FP32 and bytes contiguous
    uint8 in the project's documented packing layout. Weights can originate
    from any dtype supported by the custom quantizer. Bias is converted to
    FP16 (as in the reference). Noncontiguous activations are copied to a
    contiguous buffer; packed weights are never unpacked in this wrapper.

    Accumulation and bias addition use FP32, followed by one FP16 output cast.
    Different reduction orders can differ from PyTorch within rounding error.
    The function is inference-only. CPU execution requires TRITON_INTERPRET=1.
    """
    if inputs.dtype != torch.float16:
        raise TypeError("Triton linear currently requires FP16 activations")
    if not isinstance(packed, PackedGroupwiseInt4):
        raise TypeError("packed must be a PackedGroupwiseInt4; use pack_groupwise first")
    for name, value in (("in_features", packed.in_features), ("group_size", packed.group_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"packed.{name} must be a positive integer")
    if inputs.ndim == 0 or inputs.shape[-1] != packed.in_features:
        raise ValueError("inputs' last dimension must match packed.in_features")
    if packed.qweight.dtype != torch.uint8 or packed.scales.dtype != torch.float32:
        raise TypeError("packed weights must be uint8 and scales must be float32")
    if packed.qweight.ndim != 2 or packed.qweight.shape[0] == 0:
        raise ValueError("packed weights must be a nonempty matrix")
    n = packed.qweight.shape[0]
    k = packed.in_features
    if packed.qweight.shape[1] != triton.cdiv(k, 2):
        raise ValueError("packed row width must be ceil(in_features / 2)")
    if packed.scales.shape != (n, triton.cdiv(k, packed.group_size)):
        raise ValueError("scales shape must be [out_features, ceil(in_features / group_size)]")
    if not packed.qweight.is_contiguous() or not packed.scales.is_contiguous():
        raise ValueError("packed weights and scales must be contiguous")
    if inputs.device != packed.qweight.device or inputs.device != packed.scales.device:
        raise ValueError("inputs, packed weights, and scales must be on the same device")
    if bias is not None:
        if bias.shape != (n,):
            raise ValueError("bias must have shape [out_features]")
        if bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("bias must use float16, bfloat16, or float32")
        if bias.device != inputs.device:
            raise ValueError("bias and inputs must be on the same device")
        bias = bias.to(dtype=torch.float16).contiguous()

    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    if inputs.device.type != "cuda" and not (interpreting and inputs.device.type == "cpu"):
        raise ValueError("CUDA tensors required; set TRITON_INTERPRET=1 before import for CPU simulation")
    m = math.prod(inputs.shape[:-1])
    output = torch.empty((*inputs.shape[:-1], n), device=inputs.device, dtype=torch.float16)
    if m == 0:
        return output
    x = inputs.contiguous().view(m, k)
    grid = (triton.cdiv(m, 16), triton.cdiv(n, 32))
    args = (x, packed.qweight, packed.scales, bias if bias is not None else x, output)
    options = dict(M=m, N=n, K=k, GROUP_SIZE=packed.group_size, HAS_BIAS=bias is not None,
                   BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, num_warps=4, num_stages=2)
    if inputs.device.type == "cuda":
        with torch.cuda.device(inputs.device):
            _packed_int4_linear[grid](*args, **options)
    else:
        _packed_int4_linear[grid](*args, **options)
    return output
