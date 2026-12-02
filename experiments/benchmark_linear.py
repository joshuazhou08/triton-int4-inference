"""Benchmark FP16, reference dequantization, and packed Triton linear on CUDA.

Saves individual CUDA-event samples, numerical checks, environment details,
and source hashes. Never runs in interpreter mode. Compilation, quantization,
packing, and host-to-device transfers are outside the timing regions.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton
from triton.testing import do_bench, do_bench_cudagraph

from kernels.triton_linear import linear as packed_linear, _select_config
from kernels.triton_baseline import linear as baseline_linear
from quantization import custom_symmetric
from quantization.packing import pack_groupwise


ROOT = Path(__file__).resolve().parents[1]
SHAPES = [(256, 512), (1024, 1024), (4096, 4096), (11008, 4096)]  # N, K


def gpu_status():
    query = "name,driver_version,memory.total,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem"
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()


def summarize(samples):
    ordered = sorted(samples)
    def quantile(q):
        index = (len(ordered) - 1) * q
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
    return {"median_us": statistics.median(samples), "p20_us": quantile(0.2),
            "p80_us": quantile(0.8), "samples_us": samples}


def error(actual, expected):
    delta = actual.float() - expected.float()
    return {"max_abs": delta.abs().max().item(),
            "relative_l2": (delta.norm() / expected.float().norm().clamp_min(1e-12)).item()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "report/data/benchmark_latest.json")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--rep-ms", type=int, default=30)
    parser.add_argument("--warmup-ms", type=int, default=15)
    parser.add_argument("--quick", action="store_true", help="Smoke run: smallest and 1024-square layers, batches 1 and 4")
    parser.add_argument("--include-baseline", action="store_true", help="Also time the archived initial Triton kernel in the same run")
    args = parser.parse_args()
    if os.environ.get("TRITON_INTERPRET") == "1":
        parser.error("unset TRITON_INTERPRET; benchmark requires real GPU execution")
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable; ensure this process can access NVIDIA device files")
    if min(args.rounds, args.rep_ms, args.warmup_ms) <= 0:
        parser.error("rounds, rep-ms, and warmup-ms must be positive")
    torch.set_num_threads(1)
    # Match the kernel's FP32 accumulation rather than allowing reduced-precision
    # intermediate reductions in the FP16 library baseline.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    source_files = [ROOT / name for name in (
        "experiments/benchmark_linear.py", "kernels/triton_linear.py", "kernels/triton_baseline.py",
        "quantization/custom_symmetric.py", "quantization/packing.py",
    )]
    payload = {
        "metadata": {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "torch": torch.__version__,
            "triton": triton.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": props.name, "compute_capability": list(torch.cuda.get_device_capability()),
            "total_memory_bytes": props.total_memory,
            "multiprocessors": props.multi_processor_count,
            "l2_cache_bytes": getattr(props, "L2_cache_size", None),
            "gpu_status_before": gpu_status(),
            "dtype": "float16", "group_size": 128, "seed": 221,
            "allow_fp16_reduced_precision_reduction": False,
            "rounds": args.rounds, "rep_ms": args.rep_ms, "warmup_ms": args.warmup_ms,
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        },
        "methodology": {
            "cuda_graph": "Triton do_bench_cudagraph; repeated calls on the same tensors, no cache flush; each sample is per-call GPU time averaged within a graph replay. Python launch/validation costs are not included.",
            "cache_flushed_eager": "Triton do_bench; L2 cache cleared before each event-timed call, outside the event interval. Includes gaps between launches for multi-operation paths and possible host dispatch gaps; not pure isolated kernel time or end-to-end wall latency.",
            "order": "Cases and method/mode combinations randomized with fixed Python RNG seed; three rounds by default.",
            "excluded": "One-time compilation, initial quantization/packing, input generation, data transfers, and correctness checks.",
            "reference": "python_reference starts with unpacked int8 codes and reconstructs FP16 weights on every call. fp16_predecoded reuses a previously reconstructed FP16 matrix. Neither is optimized TorchAO INT4 inference.",
            "hardware_conditions": "Laptop GPU also drives desktop applications; clocks and power settings are not locked. Consult the separately recorded sanitizer/test logs for validation status.",
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = [(m, n, k) for n, k in (SHAPES[:2] if args.quick else SHAPES)
             for m in ((1, 4) if args.quick else (1, 4, 16, 64))]
    rng = random.Random(221)
    rng.shuffle(cases)
    for m, n, k in cases:
        torch.manual_seed(221)
        weight = torch.randn(n, k, device="cuda", dtype=torch.float16) / k**0.5
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        bias = torch.randn(n, device="cuda", dtype=torch.float16)
        quantized = custom_symmetric.quantize_groupwise(weight, 128)
        packed = pack_groupwise(quantized)
        decoded = custom_symmetric.dequantize_groupwise(quantized)
        methods = {
            "fp16_original": lambda: torch.nn.functional.linear(x, weight, bias),
            "fp16_predecoded": lambda: torch.nn.functional.linear(x, decoded, bias),
            "python_reference": lambda: custom_symmetric.linear(x, quantized, bias),
            "triton_packed": lambda: packed_linear(x, packed, bias),
        }
        if args.include_baseline:
            methods["triton_baseline"] = lambda: baseline_linear(x, packed, bias)
        reference = methods["fp16_predecoded"]()
        actual = methods["triton_packed"]()  # compile outside all timed regions
        torch.testing.assert_close(actual, reference, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(methods["python_reference"](), reference, atol=0, rtol=0)
        if args.include_baseline:
            torch.testing.assert_close(methods["triton_baseline"](), reference, atol=2e-3, rtol=2e-3)
        correctness = {"kernel_vs_same_weights": error(actual, reference),
                       "kernel_vs_original_fp16": error(actual, methods["fp16_original"]()),
                       "tolerance": {"atol": 2e-3, "rtol": 2e-3}}
        del reference, actual
        # Warm all paths before measuring; standard helper warmup is also used.
        for fn in methods.values():
            for _ in range(10):
                fn()
        torch.cuda.synchronize()
        samples = {mode: {method: [] for method in methods}
                   for mode in ("cuda_graph", "cache_flushed_eager")}
        for round_index in range(args.rounds):
            order = [(mode, method) for mode in samples for method in methods]
            rng.shuffle(order)
            for mode, method in order:
                if mode == "cuda_graph":
                    times = do_bench_cudagraph(methods[method], rep=args.rep_ms, return_mode="all")
                else:
                    times = do_bench(methods[method], warmup=args.warmup_ms, rep=args.rep_ms, return_mode="all")
                samples[mode][method].append({"round": round_index, "samples_us": [1000*t for t in times]})
        measurements = {}
        for mode, by_method in samples.items():
            measurements[mode] = {}
            for method, rounds in by_method.items():
                measurements[mode][method] = summarize([t for r in rounds for t in r["samples_us"]])
                measurements[mode][method]["rounds"] = rounds
        bm, bn, bk, split = _select_config(m, n, k)
        vector_path = m == 1 and k <= 512
        case = {"batch": m, "out_features": n, "in_features": k,
                "fp16_weight_bytes": weight.numel() * weight.element_size(),
                "packed_weight_bytes": packed.storage_nbytes,
                "kernel_path": "gemv" if vector_path else "split_k" if split > 1 else "gemm",
                "kernel_config": None if vector_path else [bm, bn, bk, split],
                "kernel_temporary_bytes": 0 if vector_path or split == 1 else split * m * n * 4,
                "correctness": correctness, "timings": measurements}
        payload["cases"].append(case)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        for mode in measurements:
            t = measurements[mode]
            speedup = t["fp16_original"]["median_us"] / t["triton_packed"]["median_us"]
            print(f"B={m:2} N={n:5} K={k:4} {mode:20} "
                  f"FP16={t['fp16_original']['median_us']:8.2f} us "
                  f"Triton={t['triton_packed']['median_us']:8.2f} us "
                  f"speedup={speedup:.3f}x", flush=True)
        del methods, quantized, packed, decoded, weight, x, bias
        torch.cuda.empty_cache()
    payload["metadata"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    payload["metadata"]["gpu_status_after"] = gpu_status()
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {len(cases)} cases to {args.output}", flush=True)


if __name__ == "__main__":
    main()
