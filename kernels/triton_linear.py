"""Fused FP16/BF16-activation / packed-INT4-weight linear kernels.

Consumes quantization.packing.PackedGroupwiseInt4 directly. Only activation
tiles, packed bytes, scales, and optional bias are read from global memory;
decoded weight tiles stay inside the kernel. No full unpacked/decoded weight
matrix is allocated. The initial kernel is archived in triton_baseline.py.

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
def _packed_int4_gemv(
    X, W, S, BIAS, Y,
    N: tl.constexpr, K: tl.constexpr, GROUP_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PACKED_STRIDE: tl.constexpr = 0,
):
    """One CTA reduces a few entire weight rows for one input vector.

    Loads are contiguous along K. Unlike a tensor-core tile, this avoids
    computing 16 padded activation rows for very small batches.
    """
    batch = tl.program_id(1)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    byte_k = tl.arange(0, BLOCK_K // 2)
    k = tl.arange(0, BLOCK_K)
    stride = PACKED_STRIDE if PACKED_STRIDE else tl.cdiv(K, 2)
    packed = tl.load(W + n[:, None] * stride + byte_k[None, :],
                     mask=(n[:, None] < N) & (byte_k[None, :] < tl.cdiv(K, 2)), other=0).to(tl.int32)
    code = tl.interleave(((packed & 15) ^ 8) - 8, ((packed >> 4) ^ 8) - 8)
    scale = tl.load(S + n[:, None] * tl.cdiv(K, GROUP_SIZE) + k[None, :] // GROUP_SIZE,
                    mask=(n[:, None] < N) & (k[None, :] < K), other=0)
    weight = (code.to(tl.float32) * scale.to(tl.float32)).to(X.dtype.element_ty).to(tl.float32)
    x = tl.load(X + batch * K + k, mask=k < K, other=0).to(tl.float32)
    result = tl.sum(weight * x[None, :], axis=1)
    if HAS_BIAS:
        result += tl.load(BIAS + n, mask=n < N, other=0).to(tl.float32)
    tl.store(Y + batch * N + n, result, mask=n < N)


@triton.jit
def _packed_int4_linear(
    X, W, S, BIAS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    GROUP_SIZE: tl.constexpr, HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr = 1,
    PACKED_STRIDE: tl.constexpr = 0,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    bytes_per_row = tl.cdiv(K, 2)
    stride = PACKED_STRIDE if PACKED_STRIDE else bytes_per_row
    groups_per_row = tl.cdiv(K, GROUP_SIZE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for step in range(tl.cdiv(K, BLOCK_K * SPLIT_K)):
        block = step * SPLIT_K + tl.program_id(2)
        k = block * BLOCK_K + k_offsets
        x = tl.load(
            X + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < K), other=0,
        )
        # Read each packed byte once along the contiguous input dimension.
        # Interleave decoded pairs in [N, K] order, then transpose for tl.dot.
        byte_k = block * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
        packed = tl.load(
            W + cols[:, None] * stride + byte_k[None, :],
            mask=(cols[:, None] < N) & (byte_k[None, :] < bytes_per_row), other=0,
        ).to(tl.int32)
        low = ((packed & 15) ^ 8) - 8
        high = ((packed >> 4) ^ 8) - 8
        code = tl.interleave(low, high)
        if GROUP_SIZE >= BLOCK_K and GROUP_SIZE % BLOCK_K == 0:
            scale = tl.load(S + cols * groups_per_row + block * BLOCK_K // GROUP_SIZE,
                            mask=(cols < N) & (block * BLOCK_K < K), other=0)[:, None]
        else:
            scale = tl.load(
                S + cols[:, None] * groups_per_row + k[None, :] // GROUP_SIZE,
                mask=(cols[:, None] < N) & (k[None, :] < K), other=0,
            )
        # Round the decoded tile to the activation dtype after FP32 rescaling.
        weight = tl.where(
            k[None, :] < K, code.to(tl.float32) * scale.to(tl.float32), 0
        ).to(X.dtype.element_ty)
        acc = tl.dot(x, tl.trans(weight), acc)

    if HAS_BIAS and SPLIT_K == 1:
        bias = tl.load(BIAS + cols, mask=cols < N, other=0).to(tl.float32)
        acc += bias[None, :]
    if SPLIT_K == 1:
        tl.store(Y + rows[:, None] * N + cols[None, :], acc,
                 mask=(rows[:, None] < M) & (cols[None, :] < N))
    else:
        tl.store(Y + tl.program_id(2) * M * N + rows[:, None] * N + cols[None, :], acc,
                 mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _reduce_split_k(PARTIAL, BIAS, Y, M: tl.constexpr, N: tl.constexpr,
                    SPLIT_K: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    parts = tl.arange(0, SPLIT_K)
    partial = tl.load(PARTIAL + parts[:, None] * M * N + offsets[None, :],
                      mask=offsets[None, :] < M * N, other=0)
    value = tl.sum(partial, axis=0)
    if HAS_BIAS:
        value += tl.load(BIAS + offsets % N, mask=offsets < M * N, other=0).to(tl.float32)
    tl.store(Y + offsets, value, mask=offsets < M * N)


def _select_config(m: int, n: int, k: int) -> tuple[int, int, int, int]:
    """Conservative choices from the recorded RTX 4060 candidate sweeps.

    Returns (batch tile, output tile, reduction tile, split count). This is
    a fixed heuristic, not runtime autotuning or a claim of portability.
    """
    bm = 32 if m >= 32 else 16
    bk = 64 if 512 < k <= 1024 and m <= 4 else 128
    split = 2 if k >= 2048 and m <= 16 else 1
    return bm, 32, bk, split


@torch.no_grad()
def linear(inputs: Tensor, packed: PackedGroupwiseInt4, bias: Tensor | None = None) -> Tensor:
    """Compute (..., K) @ packed_weights.T + bias in the activation dtype.

    Inputs may be FP16 or BF16, with contiguous FP16 or FP32 scales and contiguous
    uint8 in the project's documented packing layout. Weights can originate
    from any dtype supported by the custom quantizer. Bias is converted to
    the activation dtype. Noncontiguous activations are copied to a
    contiguous buffer; packed weights are never unpacked in this wrapper.

    Accumulation and bias addition use FP32, followed by one output cast.
    Long reductions at small batch sizes use two programs per output tile and
    a second kernel to sum FP32 partial outputs. The temporary size is
    SPLIT_K * flattened_batch * out_features * 4 bytes, not a weight matrix.
    Different reduction orders can differ from PyTorch within rounding error.
    The function is inference-only. CPU execution requires TRITON_INTERPRET=1.
    """
    if inputs.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Triton linear requires FP16 or BF16 activations")
    if not isinstance(packed, PackedGroupwiseInt4):
        raise TypeError("packed must be a PackedGroupwiseInt4; use pack_groupwise first")
    for name, value in (("in_features", packed.in_features), ("group_size", packed.group_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"packed.{name} must be a positive integer")
    if inputs.ndim == 0 or inputs.shape[-1] != packed.in_features:
        raise ValueError("inputs' last dimension must match packed.in_features")
    if packed.qweight.dtype != torch.uint8 or packed.scales.dtype not in (torch.float16, torch.float32):
        raise TypeError("packed weights must be uint8 and scales must use float16 or float32")
    if packed.qweight.ndim != 2 or packed.qweight.shape[0] == 0:
        raise ValueError("packed weights must be a nonempty matrix")
    n = packed.qweight.shape[0]
    k = packed.in_features
    groups = triton.cdiv(k, packed.group_size)
    stride = packed.qweight.shape[1]
    if stride not in (triton.cdiv(k, 2), triton.cdiv(groups * packed.group_size, 2)):
        raise ValueError("packed row width must match the input width or pad it to whole groups")
    if packed.scales.shape != (n, groups):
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
        bias = bias.to(dtype=inputs.dtype).contiguous()

    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    if inputs.device.type != "cuda" and not (interpreting and inputs.device.type == "cpu"):
        raise ValueError("CUDA tensors required; set TRITON_INTERPRET=1 before import for CPU simulation")
    m = math.prod(inputs.shape[:-1])
    output = torch.empty((*inputs.shape[:-1], n), device=inputs.device, dtype=inputs.dtype)
    if m == 0:
        return output
    x = inputs.contiguous().view(m, k)
    def launch():
        bias_ptr = bias if bias is not None else x
        if m == 1 and k <= 512:
            _packed_int4_gemv[(triton.cdiv(n, 4), m)](
                x, packed.qweight, packed.scales, bias_ptr, output,
                N=n, K=k, GROUP_SIZE=packed.group_size, PACKED_STRIDE=stride, HAS_BIAS=bias is not None,
                BLOCK_N=4, BLOCK_K=max(2, triton.next_power_of_2(k)), num_warps=8)
            return
        bm, bn, bk, split = _select_config(m, n, k)
        partial = torch.empty((split, m, n), dtype=torch.float32, device=x.device) if split > 1 else output
        _packed_int4_linear[(triton.cdiv(m, bm), triton.cdiv(n, bn), split)](
            x, packed.qweight, packed.scales, bias_ptr, partial,
            M=m, N=n, K=k, GROUP_SIZE=packed.group_size, PACKED_STRIDE=stride, HAS_BIAS=bias is not None,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split, num_warps=4, num_stages=2)
        if split > 1:
            _reduce_split_k[(triton.cdiv(m * n, 256),)](
                partial, bias_ptr, output, M=m, N=n, SPLIT_K=split,
                HAS_BIAS=bias is not None, BLOCK=256)
    if inputs.device.type == "cuda":
        with torch.cuda.device(inputs.device):
            launch()
    else:
        launch()
    return output
