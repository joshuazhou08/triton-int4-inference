"""Run CPU experiments and tests, saving the report's raw evidence as JSON."""

import hashlib
import io
import json
import platform
import subprocess
import unittest
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchao
from torch.nn import functional as F

from quantization import custom_symmetric as custom
from quantization import torchao_reference as official
from quantization.packing import pack_groupwise, unpack_groupwise


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report" / "data"


def errors(actual, expected):
    delta = actual.float() - expected.float()
    return {
        "mse": delta.square().mean().item(),
        "max_abs": delta.abs().max().item(),
        "relative_l2": (delta.norm() / expected.float().norm().clamp_min(1e-12)).item(),
    }


@torch.no_grad()
def measure(seed, group_size, columns=512):
    # Match the existing demos' generation order and FP16 arithmetic.
    torch.manual_seed(seed)
    weight = torch.randn(256, columns, dtype=torch.float16) / columns**0.5
    inputs = torch.randn(4, columns, dtype=torch.float16)
    bias = torch.randn(256, dtype=torch.float16)
    original_output = F.linear(inputs, weight, bias)
    quantized = custom.quantize_groupwise(weight, group_size)
    reference = official.quantize_groupwise(weight, group_size)
    packed = pack_groupwise(quantized)
    restored = unpack_groupwise(packed)
    custom_weight = custom.dequantize_groupwise(quantized)
    official_weight = official.dequantize_groupwise(reference)
    custom_output = custom.linear(inputs, quantized, bias)
    official_output = official.linear(inputs, reference, bias)
    checks = {
        "codes": torch.equal(restored.qweight, quantized.qweight),
        "scales": torch.equal(restored.scales, quantized.scales),
        "decoded_weights": torch.equal(custom.dequantize_groupwise(restored), custom_weight),
        "outputs": torch.equal(custom.linear(inputs, restored, bias), custom_output),
    }
    assert all(checks.values()), "Packing must introduce zero additional error"
    assert packed.storage_nbytes == (
        packed.qweight.untyped_storage().nbytes() + packed.scales.untyped_storage().nbytes()
    )
    return {
        "seed": seed, "group_size": group_size, "rows": 256, "columns": columns, "batch": 4,
        "custom_weight_error": errors(custom_weight, weight),
        "official_weight_error": errors(official_weight, weight),
        "custom_output_error": errors(custom_output, original_output),
        "official_output_error": errors(official_output, original_output),
        "custom_output_without_bias_error": errors(F.linear(inputs, custom_weight), F.linear(inputs, weight)),
        "custom_vs_official_weight_error": errors(custom_weight, official_weight),
        "custom_vs_official_output_error": errors(custom_output, official_output),
        "code_mismatches": (quantized.qweight != reference.qweight[:, :columns]).sum().item(),
        "packing_exact": checks,
        "original_bytes": weight.numel() * weight.element_size(),
        "unpacked_bytes": quantized.qweight.numel() + quantized.scales.numel() * 4,
        "packed_code_bytes": packed.qweight.numel(),
        "scale_bytes": packed.scales.numel() * packed.scales.element_size(),
        "packed_bytes": packed.storage_nbytes,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    sweep = [measure(seed, group) for seed in range(221, 226) for group in (32, 64, 128, 256)]
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (OUTPUT / "tests.txt").write_text(log.getvalue())
    source_files = sorted(
        path for directory in ("quantization", "examples", "tests", "experiments")
        for path in (ROOT / directory).glob("*.py")
    )
    payload = {
        "metadata": {
            "run_time_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torchao": torchao.__version__, "device": "cpu", "dtype": "float16",
            "threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(),
            "platform": platform.platform(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "source_sha256": {
                str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in source_files
            },
        },
        "baseline": next(row for row in sweep if row["seed"] == 221 and row["group_size"] == 128),
        "odd_width": measure(221, 127, columns=513),
        "sweep": sweep,
        "tests": {
            "run": result.testsRun, "passed": result.testsRun - len(result.skipped) - len(result.failures) - len(result.errors),
            "skipped": len(result.skipped), "failures": len(result.failures), "errors": len(result.errors),
            "skip_reasons": [reason for _, reason in result.skipped],
        },
    }
    (OUTPUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(log.getvalue())
    print(f"Saved {len(sweep)} sweep runs, baseline, and odd-width check to {OUTPUT}")
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
