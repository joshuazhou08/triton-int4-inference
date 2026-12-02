"""Lossless signed INT4 storage, shared by Python checks and the future kernel.

Each row is packed independently. Column 2*j occupies the low four bits of
byte j, and column 2*j+1 the high four bits. Codes use four-bit two's complement
(-8 -> 0x8, -1 -> 0xF). An odd final column leaves the high bits zero.
This module changes storage only; it does not choose scales or quantize floats.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from quantization.custom_symmetric import GroupwiseInt4


@torch.no_grad()
def pack_int4(codes: Tensor) -> Tensor:
    """Pack an int8 [rows, columns] matrix with codes in [-8, 7] into uint8.

    Returns a contiguous [rows, ceil(columns / 2)] tensor on the same device.
    Supports noncontiguous inputs. The caller must retain the original width.
    """
    if codes.dtype != torch.int8:
        raise TypeError("codes must have dtype torch.int8")
    if codes.ndim != 2 or any(size == 0 for size in codes.shape):
        raise ValueError("codes must be a nonempty [rows, columns] matrix")
    if ((codes < -8) | (codes > 7)).any().item():
        raise ValueError("INT4 codes must be in [-8, 7]")

    # Mask before converting so the sign is represented in just four bits.
    nibbles = (codes & 0xF).to(torch.uint8)
    packed = nibbles[:, 0::2].clone(memory_format=torch.contiguous_format)
    pairs = codes.shape[1] // 2
    packed[:, :pairs] |= nibbles[:, 1::2] << 4
    return packed


@torch.no_grad()
def unpack_int4(packed: Tensor, in_features: int) -> Tensor:
    """Decode packed bytes into signed int8 codes, dropping the padding nibble.

    in_features must match the row width used during packing. Padding bits in
    an odd final byte are ignored. The result is contiguous on the same device.
    """
    if packed.dtype != torch.uint8:
        raise TypeError("packed must have dtype torch.uint8")
    if packed.ndim != 2 or any(size == 0 for size in packed.shape):
        raise ValueError("packed must be a nonempty [rows, bytes_per_row] matrix")
    if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features <= 0:
        raise ValueError("in_features must be a positive integer")
    if packed.shape[1] != (in_features + 1) // 2:
        raise ValueError("packed row width must equal ceil(in_features / 2)")

    low = (packed & 0xF).to(torch.int8)
    high = (packed >> 4).to(torch.int8)
    # Sign-extend four-bit two's complement without int8 overflow.
    low = (low ^ 8) - 8
    high = (high ^ 8) - 8
    codes = torch.empty(
        (packed.shape[0], in_features), dtype=torch.int8, device=packed.device,
    )
    codes[:, 0::2] = low
    codes[:, 1::2] = high[:, :in_features // 2]
    return codes


@dataclass(frozen=True)
class PackedGroupwiseInt4:
    """Packed custom weights plus FP32 scales and decoding metadata.

    qweight: contiguous uint8 [out_features, ceil(in_features / 2)].
    scales: contiguous float32 [out_features, ceil(in_features / group_size)].
    For original column k, the scale is scales[row, k // group_size], even
    when a packed byte crosses a group boundary. No unpacked codes are retained.
    """

    qweight: Tensor
    scales: Tensor
    group_size: int
    in_features: int
    dtype: torch.dtype

    @property
    def storage_nbytes(self) -> int:
        """Tensor payload bytes, including padding and scales.

        Excludes Python metadata, allocator overhead, bias, and temporary
        tensors allocated during quantization or unpacking.
        """
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
        )


@torch.no_grad()
def pack_groupwise(quantized: GroupwiseInt4) -> PackedGroupwiseInt4:
    """Pack the custom quantizer's output without changing codes or scales.

    Scales are copied so the packed representation owns its tensor payload.
    The caller can discard the original quantized object after this conversion.
    """
    return PackedGroupwiseInt4(
        qweight=pack_int4(quantized.qweight),
        scales=quantized.scales.detach().clone(memory_format=torch.contiguous_format),
        group_size=quantized.group_size,
        in_features=quantized.qweight.shape[1],
        dtype=quantized.dtype,
    )


@torch.no_grad()
def unpack_groupwise(packed: PackedGroupwiseInt4) -> GroupwiseInt4:
    """Restore custom reference input for correctness checks (shares scales).

    This allocates an unpacked int8 matrix. The future Triton kernel will read
    PackedGroupwiseInt4 directly instead of calling this function.
    """
    return GroupwiseInt4(
        qweight=unpack_int4(packed.qweight, packed.in_features),
        scales=packed.scales,
        group_size=packed.group_size,
        dtype=packed.dtype,
    )
