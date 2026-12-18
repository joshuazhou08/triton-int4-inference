"""Benchmark the same token stream and immutable INT4 artifacts on either GPU."""

import argparse
import gc
import importlib
import json
import platform
from pathlib import Path

from experiments.matched_protocol import PROTOCOL, case_id, quality, read_bundle, time_generation, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mlx", "cuda"), required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--models", nargs="+", help="run a subset of bundle models")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_bundle(args.bundle)
    models = args.models or list(manifest["models"])
    if not models or set(models) - set(manifest["models"]):
        parser.error("select models present in the bundle")
    backend = importlib.import_module(f"experiments.matched_{args.backend}")
    report = {
        "schema": 1, "backend": args.backend, "system": platform.platform(),
        "device": backend.device_metadata(), "protocol": PROTOCOL, "results": [],
    }
    for name in dict.fromkeys(models):
        case = manifest["models"][name]
        for recipe, variant in {"bf16": None, **case["variants"]}.items():
            engine = backend.Engine(case, variant, args.bundle)
            timing = {
                length: time_generation(engine, engine.ids(case["tokens"][:length]), PROTOCOL)
                for length in PROTOCOL["prompt_lengths"]
            }
            metrics = quality(engine, case["tokens"], PROTOCOL["quality_chunk"])
            result = {
                "model": name, "checkpoint": case["checkpoint"], "revision": case["revision"],
                "case_id": case_id(PROTOCOL, case), "recipe": recipe,
                "artifact_sha256": None if variant is None else variant["sha256"],
                "weight_payload_bytes": engine.payload_bytes, "quality": metrics, "timing": timing,
            }
            report["results"].append(result)
            write_json(args.output, report)
            print(json.dumps(result), flush=True)
            del engine
            gc.collect()


if __name__ == "__main__":
    main()
