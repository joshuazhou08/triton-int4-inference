"""Check custom quantization error, lossless INT4 packing, and storage size."""

import argparse

import torch
from torch.nn import functional as F

from quantization.custom_symmetric import dequantize_groupwise, linear, quantize_groupwise
from quantization.packing import pack_groupwise, unpack_groupwise


def report_error(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    delta = actual.float() - expected.float()
    relative = delta.norm() / expected.float().norm().clamp_min(1e-12)
    print(
        f"{name}: MSE={delta.square().mean().item():.6g}, "
        f"max_abs={delta.abs().max().item():.6g}, relative_L2={relative.item():.4%}"
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", default="float16", choices=("float16", "float32", "bfloat16"))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--in-features", type=int, default=512)
    parser.add_argument("--out-features", type=int, default=256)
    args = parser.parse_args()
    if min(args.group_size, args.in_features, args.out_features) <= 0:
        parser.error("group size and feature dimensions must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    torch.manual_seed(221)
    dtype = getattr(torch, args.dtype)
    weight = torch.randn(args.out_features, args.in_features, device=args.device, dtype=dtype)
    weight = weight / (args.in_features**0.5)
    inputs = torch.randn(4, args.in_features, device=args.device, dtype=dtype)
    bias = torch.randn(args.out_features, device=args.device, dtype=dtype)

    quantized = quantize_groupwise(weight, args.group_size)
    packed = pack_groupwise(quantized)
    restored = unpack_groupwise(packed)
    torch.testing.assert_close(restored.qweight, quantized.qweight, rtol=0, atol=0)
    torch.testing.assert_close(restored.scales, quantized.scales, rtol=0, atol=0)
    reconstructed = dequantize_groupwise(restored)
    torch.testing.assert_close(
        reconstructed, dequantize_groupwise(quantized), rtol=0, atol=0,
    )
    actual = linear(inputs, restored, bias)
    torch.testing.assert_close(actual, linear(inputs, quantized, bias), rtol=0, atol=0)
    expected = F.linear(inputs, weight, bias)
    print(f"Device={args.device}, dtype={args.dtype}, group_size={args.group_size}")
    report_error("Weights", reconstructed, weight)
    report_error("Linear output", actual, expected)
    print("Packing round trip: codes, scales, decoded weights, and outputs match exactly.")
    original_bytes = weight.numel() * weight.element_size()
    unpacked_bytes = quantized.qweight.numel() + quantized.scales.numel() * 4
    code_bytes = packed.qweight.numel() * packed.qweight.element_size()
    scale_bytes = packed.scales.numel() * packed.scales.element_size()
    print(f"Original {args.dtype} weights: {original_bytes:,} bytes")
    print(f"Unpacked int8 codes + FP32 scales: {unpacked_bytes:,} bytes")
    print(
        f"Packed INT4: {code_bytes:,} code bytes (including row padding) "
        f"+ {scale_bytes:,} scale bytes = {packed.storage_nbytes:,} bytes"
    )
    print(f"Original / packed payload: {original_bytes / packed.storage_nbytes:.3f}x")
    print("Sizes describe each representation separately, excluding bias and allocator overhead.")
    print("The demo keeps all representations for checks; these are not peak-memory measurements.")
    print("Linear evaluation still unpacks and reconstructs full weights; no fused kernel yet.")


if __name__ == "__main__":
    main()
