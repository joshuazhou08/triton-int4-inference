"""Export immutable packed projection weights and token IDs once for both GPUs."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load

from experiments.matched_protocol import MODELS, PROTOCOL, sha256, write_json
from quantization.calibrated_int4 import calibrate_qwen
from quantization.metal_symmetric import MetalSymmetricLinear


def export_variant(directory, name, recipe, model, original):
    tensors = {}
    projections = {}
    for path, layer in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(layer, MetalSymmetricLinear):
            projections[path] = {
                "group_size": layer.group_size,
                "in_features": layer.in_features,
                "out_features": layer.out_features,
                "scale_dtype": "float16" if layer.scales.dtype == mx.float16 else "float32",
            }
            tensors[f"{path}.weight"] = layer.weight
            tensors[f"{path}.scales"] = layer.scales
    if not projections:
        raise RuntimeError("no transformer projections were exported")
    overrides = []
    for key, value in tree_flatten(model.parameters()):
        if key in tensors:
            continue
        before = original[key]
        if value is not before and not mx.array_equal(value, before).item():
            tensors[key] = value
            overrides.append(key)
    destination = directory / f"{name}-{recipe}.safetensors"
    temporary = destination.with_suffix(".tmp.safetensors")
    mx.eval(tensors)
    mx.save_safetensors(str(temporary), tensors)
    temporary.replace(destination)
    return {
        "file": destination.name, "sha256": sha256(destination),
        "projections": projections, "overrides": sorted(overrides),
        "packed_convention": "uint32 little endian, low nibble first, signed code plus eight",
    }


def prepare_model(checkpoint, revision):
    model, tokenizer = load(checkpoint, revision=revision)
    model.eval()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=tuple(MODELS))
    parser.add_argument("--calibration-text", type=Path, required=True)
    parser.add_argument("--test-text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train, test = args.calibration_text.read_text(), args.test_text.read_text()
    if train == test:
        parser.error("use different calibration and test excerpts")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema": 1, "protocol": PROTOCOL, "models": {},
    }
    if manifest["protocol"] != PROTOCOL:
        parser.error("existing bundle has a different measurement protocol")
    for name in dict.fromkeys(args.models):
        checkpoint, revision = MODELS[name]
        model, tokenizer = prepare_model(checkpoint, revision)
        tokens = tokenizer.encode(test, add_special_tokens=False)[:PROTOCOL["quality_targets"] + 1]
        if len(tokens) != PROTOCOL["quality_targets"] + 1:
            parser.error("test text does not provide the required token count")
        original = dict(tree_flatten(model.parameters()))
        linears = [
            (path, layer)
            for path, layer in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
            if path.startswith("model.layers.") and isinstance(layer, nn.Linear)
        ]
        model.update_modules(tree_unflatten([
            (path, MetalSymmetricLinear(layer, 128)) for path, layer in linears
        ]))
        variants = {"symmetric-int4-g128": export_variant(
            args.output, name, "symmetric-int4-g128", model, original
        )}
        del model, original, linears
        mx.clear_cache()
        print(f"{name}: symmetric packed weights exported", flush=True)
        if name == "qwen":
            model, _ = prepare_model(checkpoint, revision)
            original = dict(tree_flatten(model.parameters()))
            calibrate_qwen(
                model, tokenizer.encode(train, add_special_tokens=False), 32,
                sequences=8, scale_grid=7, rounding_steps=12, output_fit=True,
                compact_scales=True, oriented=True, propagate_quantized=True,
            )
            variant = export_variant(args.output, name, "calibrated-int4-g32", model, original)
            variant["calibration_text_sha256"] = hashlib.sha256(train.encode()).hexdigest()
            variants["calibrated-int4-g32"] = variant
            del model, original
            mx.clear_cache()
            print(f"{name}: calibrated packed weights exported", flush=True)
        manifest["models"][name] = {
            "checkpoint": checkpoint, "revision": revision,
            "test_text_sha256": hashlib.sha256(test.encode()).hexdigest(),
            "tokens": tokens, "variants": variants,
        }
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
