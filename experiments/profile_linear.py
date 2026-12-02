"""Small deterministic target for Nsight Compute/Systems kernel profiling."""

import argparse

import torch

from kernels import triton_baseline, triton_linear
from quantization.custom_symmetric import quantize_groupwise
from quantization.packing import pack_groupwise


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("baseline", "current"), default="baseline")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--features", type=int, default=4096)
    args = parser.parse_args()
    torch.manual_seed(221)
    w = torch.randn(args.features, args.features, device="cuda", dtype=torch.float16) / args.features**0.5
    x = torch.randn(args.batch, args.features, device="cuda", dtype=torch.float16)
    packed = pack_groupwise(quantize_groupwise(w, 128))
    fn = triton_baseline.linear if args.implementation == "baseline" else triton_linear.linear
    for _ in range(5):
        fn(x, packed)
    torch.cuda.synchronize()
    print(f"Profile target: {args.implementation}, B={args.batch}, K=N={args.features}")


if __name__ == "__main__":
    main()
