"""Measure split-K reduction candidates after the layout/tile sweep."""

import json
import hashlib
import random
from pathlib import Path

import torch
import triton
from triton.testing import do_bench_cudagraph
from kernels.triton_linear import _packed_int4_linear, _reduce_split_k
from quantization.custom_symmetric import quantize_groupwise, dequantize_groupwise
from quantization.packing import pack_groupwise


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    records = []
    rng = random.Random(221)
    for n, k in ((256, 512), (1024, 1024), (4096, 4096)):
        torch.manual_seed(221)
        weight = torch.randn(n, k, device="cuda", dtype=torch.float16) / k**0.5
        q = quantize_groupwise(weight)
        packed = pack_groupwise(q)
        bias = torch.randn(n, device="cuda", dtype=torch.float16)
        for m in (1, 4, 16, 64):
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            y = torch.empty(m, n, device="cuda", dtype=torch.float16)
            expected = torch.nn.functional.linear(x, dequantize_groupwise(q), bias)
            candidates = [(s, bn) for s in (1, 2, 4, 8, 16) for bn in (32, 64)]
            rng.shuffle(candidates)
            for split, bn in candidates:
                bm = 32 if m >= 32 else 16
                tmp = torch.empty(split, m, n, device="cuda", dtype=torch.float32) if split > 1 else y
                def call():
                    compiled = _packed_int4_linear[(triton.cdiv(m,bm), triton.cdiv(n,bn), split)](
                        x, packed.qweight, packed.scales, bias, tmp,
                        M=m, N=n, K=k, GROUP_SIZE=128, HAS_BIAS=True,
                        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, SPLIT_K=split,
                        num_warps=4, num_stages=2)
                    if split > 1:
                        _reduce_split_k[(triton.cdiv(m*n,256),)](tmp,bias,y,M=m,N=n,SPLIT_K=split,HAS_BIAS=True,BLOCK=256)
                    return compiled
                compiled = call()
                torch.testing.assert_close(y, expected, atol=2e-3, rtol=2e-3)
                us = 1000 * do_bench_cudagraph(call, rep=10, return_mode="median")
                records.append(dict(batch=m,out_features=n,in_features=k,split_k=split,
                                    block_m=bm,block_n=bn,block_k=128,median_us=us,
                                    registers=compiled.n_regs,spills=compiled.n_spills))
            best = min((r for r in records if (r['batch'],r['out_features'])==(m,n)),key=lambda r:r['median_us'])
            print(best,flush=True)
            Path('report/data/tuning_split_k.json').write_text(json.dumps({
                "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"triton":triton.__version__,
                "source_sha256":hashlib.sha256(Path('kernels/triton_linear.py').read_bytes()).hexdigest(),
                "method":"Single tuning sweep. Median graph replay-average latency, rep=10ms. Every candidate passed atol=rtol=2e-3. Two-launch candidates include the reduction kernel but exclude scratch allocation.",
                "records":records},indent=2)+'\n')


if __name__ == "__main__":
    main()
