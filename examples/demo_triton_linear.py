"""Check the fused packed-weight kernel against the same quantized weights."""

import argparse
import os

import torch
import triton

from examples.demo_custom_quantization import report_error
from kernels.triton_linear import linear
from quantization import custom_symmetric
from quantization.packing import pack_groupwise


@torch.no_grad()
def main():
    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu" if interpreting else "cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--in-features", type=int, default=512)
    parser.add_argument("--out-features", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()
    if min(args.batch, args.in_features, args.out_features, args.group_size) <= 0:
        parser.error("batch, feature dimensions, and group size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use TRITON_INTERPRET=1 for an explicit CPU simulation")
    if args.device == "cpu" and not interpreting:
        parser.error("CPU simulation requires TRITON_INTERPRET=1 before starting Python")
    torch.manual_seed(221)
    weight = torch.randn(args.out_features, args.in_features, device=args.device, dtype=torch.float16)
    weight /= args.in_features**0.5
    x = torch.randn(args.batch, args.in_features, device=args.device, dtype=torch.float16)
    bias = torch.randn(args.out_features, device=args.device, dtype=torch.float16)
    quantized = custom_symmetric.quantize_groupwise(weight, args.group_size)
    packed = pack_groupwise(quantized)
    reference = custom_symmetric.linear(x, quantized, bias)
    actual = linear(x, packed, bias)
    torch.testing.assert_close(actual, reference, atol=2e-3, rtol=2e-3)
    print(f"Mode: {'CPU INTERPRETER (not GPU execution)' if interpreting else 'GPU execution'}")
    print(f"torch={torch.__version__}, triton={triton.__version__}, device={args.device}")
    print(f"B={args.batch}, K={args.in_features}, N={args.out_features}, G={args.group_size}")
    report_error("Kernel vs same-weights Python reference", actual, reference)
    report_error("Kernel vs original FP16 layer", actual, torch.nn.functional.linear(x, weight, bias))
    print(f"Packed weight/scale payload: {packed.storage_nbytes:,} bytes")
    print("Kernel reads packed bytes directly; no full weight reconstruction in the launch path.")
    print("This demo checks correctness; it does not measure inference speed.")


if __name__ == "__main__":
    main()
