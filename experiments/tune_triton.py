"""Compare coalesced GEMM tiles and vector-reduction candidates on the GPU.

Each candidate must pass the same-weight numerical check before timing.
Records compiler register/spill diagnostics; no hardware-counter claims.
"""

import hashlib
import json
import random
from pathlib import Path

import torch
import triton
from triton.testing import do_bench_cudagraph

from kernels.triton_linear import _packed_int4_gemv, _packed_int4_linear
from quantization.custom_symmetric import quantize_groupwise, dequantize_groupwise
from quantization.packing import pack_groupwise


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    output_path = Path("report/data/tuning.json")
    rng = random.Random(221)
    records = []
    configs = [(16, 32, 64, 4), (16, 32, 128, 4), (16, 64, 128, 4),
               (16, 32, 256, 4), (16, 64, 256, 4), (32, 32, 128, 4),
               (32, 64, 128, 4), (32, 64, 256, 4)]
    for n, k in ((256, 512), (1024, 1024), (4096, 4096)):
        torch.manual_seed(221)
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) / k**0.5
        q = quantize_groupwise(w)
        packed = pack_groupwise(q)
        decoded = dequantize_groupwise(q)
        bias = torch.randn(n, device="cuda", dtype=torch.float16)
        for m in (1, 4, 16, 64):
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            y = torch.empty(m, n, device="cuda", dtype=torch.float16)
            expected = torch.nn.functional.linear(x, decoded, bias)
            candidates = [("gemm", c) for c in configs]
            if m <= 4:
                candidates += [("gemv", (bn, nw)) for bn in (1, 2, 4, 8) for nw in (4, 8)]
            rng.shuffle(candidates)
            for kind, config in candidates:
                if kind == "gemm":
                    bm, bn, bk, nw = config
                    def call():
                        return _packed_int4_linear[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                            x, packed.qweight, packed.scales, bias, y,
                            M=m, N=n, K=k, GROUP_SIZE=128, HAS_BIAS=True,
                            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=3)
                else:
                    bn, nw = config
                    def call():
                        return _packed_int4_gemv[(triton.cdiv(n, bn), m)](
                            x, packed.qweight, packed.scales, bias, y,
                            N=n, K=k, GROUP_SIZE=128, HAS_BIAS=True,
                            BLOCK_N=bn, BLOCK_K=max(2, triton.next_power_of_2(k)), num_warps=nw)
                try:
                    compiled = call()
                except triton.runtime.errors.OutOfResources as exc:
                    records.append(dict(batch=m, out_features=n, in_features=k, kind=kind,
                                        config=config, rejected=str(exc)))
                    continue
                torch.testing.assert_close(y, expected, atol=2e-3, rtol=2e-3)
                us = 1000 * do_bench_cudagraph(call, rep=10, return_mode="median")
                records.append(dict(batch=m, out_features=n, in_features=k, kind=kind,
                                    config=config, median_us=us, registers=compiled.n_regs,
                                    spills=compiled.n_spills))
            best = min((r for r in records if 'median_us' in r and (r['batch'],r['out_features'],r['in_features']) == (m,n,k)), key=lambda r:r['median_us'])
            print(best, flush=True)
            output_path.write_text(json.dumps({
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
                "source_sha256": hashlib.sha256(Path('kernels/triton_linear.py').read_bytes()).hexdigest(),
                "method": "Single tuning sweep; median of 10 CUDA graph replay-average samples, rep=10ms. All timed candidates passed atol=rtol=2e-3; resource-limit rejections are recorded without timing. Selection on these cases is not independent validation.",
                "records": records}, indent=2)+"\n")


if __name__ == "__main__":
    main()
