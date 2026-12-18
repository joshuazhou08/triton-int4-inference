"""Compile representative kernel variants to NVIDIA PTX without running a GPU.

This validates compilation only. It cannot establish GPU correctness or speed.
"""

import argparse
import os

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from kernels.triton_linear import _packed_int4_linear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, default=80, help="NVIDIA compute capability, e.g. 80")
    args = parser.parse_args()
    if os.environ.get("TRITON_INTERPRET") == "1":
        parser.error("unset TRITON_INTERPRET for offline compilation")
    signature = {"X": "*fp16", "W": "*u8", "S": "*fp32", "BIAS": "*fp16", "Y": "*fp16"}
    for m, n, k, group, bias in ((4, 256, 512, 128, True), (17, 35, 65, 3, False), (1, 1, 1, 1, True)):
        constants = dict(M=m, N=n, K=k, GROUP_SIZE=group, HAS_BIAS=bias,
                         BLOCK_M=16, BLOCK_N=32, BLOCK_K=128, SPLIT_K=1, PACKED_STRIDE=0)
        source = ASTSource(_packed_int4_linear, signature=signature, constexprs=constants)
        result = triton.compile(source, target=GPUTarget("cuda", args.arch, 32),
                                options={"num_warps": 4, "num_stages": 2})
        assert result.asm["ptx"] and result.asm["cubin"]
        print(f"Compiled sm_{args.arch}: M={m}, N={n}, K={k}, G={group}, bias={bias}")
    print("Compilation only: no GPU execution or timing was performed.")


if __name__ == "__main__":
    main()
