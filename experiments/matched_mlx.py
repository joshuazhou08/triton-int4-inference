"""Apple GPU adapter for the matched checkpoint benchmark."""

from importlib.metadata import version

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from quantization.metal_symmetric import MetalSymmetricLinear


def device_metadata():
    if not mx.is_available(mx.gpu):
        raise RuntimeError("MLX needs access to the Apple GPU")
    mx.set_default_device(mx.gpu)
    info = mx.device_info()
    return {
        "gpu": info["device_name"], "architecture": info.get("architecture"),
        "memory_bytes": info.get("memory_size"), "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
    }


class Engine:
    def __init__(self, case, variant, directory):
        self.model, _ = load(case["checkpoint"], revision=case["revision"])
        self.model.eval()
        self.model.set_dtype(mx.bfloat16)
        if variant is not None:
            self.install(variant, directory)
        mx.eval(self.model.parameters())
        self.payload_bytes = sum(x.nbytes for _, x in tree_flatten(self.model.parameters()))

    def install(self, variant, directory):
        arrays = mx.load(str(directory / variant["file"]))
        linears = {
            name: layer for name, layer
            in tree_flatten(self.model.leaf_modules(), is_leaf=nn.Module.is_module)
            if name.startswith("model.layers.") and isinstance(layer, nn.Linear)
        }
        if set(linears) != set(variant["projections"]):
            raise ValueError("bundle and MLX projection sets differ")
        if variant["overrides"]:
            self.model.load_weights([(name, arrays[name]) for name in variant["overrides"]], strict=False)
        replacements = []
        for name, spec in variant["projections"].items():
            scale_dtype = mx.float16 if spec["scale_dtype"] == "float16" else mx.float32
            group = spec["group_size"]
            rows, cols = spec["out_features"], spec["in_features"]
            groups = (cols + group - 1) // group
            packed, scales = arrays[f"{name}.weight"], arrays[f"{name}.scales"]
            if (tuple(linears[name].weight.shape) != (rows, cols)
                or packed.dtype != mx.uint32 or tuple(packed.shape) != (rows, groups * group // 8)
                or scales.dtype != scale_dtype or tuple(scales.shape) != (rows, groups)
            ):
                raise ValueError(f"unexpected MLX packed shape or dtype for {name}")
            replacements.append((name, MetalSymmetricLinear(
                linears[name], group, packed=(packed, scales), decode_features=2,
                prefill_dtype="native",
            )))
        self.model.update_modules(tree_unflatten(replacements))

    def cache(self):
        return make_prompt_cache(self.model)

    def ids(self, tokens):
        ids = mx.array(tokens, dtype=mx.int32)
        mx.eval(ids)
        return ids

    def synchronize(self):
        mx.synchronize()

    def prefill(self, ids, cache):
        hidden = self.model.model(ids[None, :], cache=cache)
        mx.eval(hidden, [layer.state for layer in cache])

    def next_token(self, ids, cache):
        token = mx.argmax(self.model(ids[None, :], cache=cache)[0, -1], axis=-1)
        token = token.reshape(1)
        mx.eval(token)
        return token

    def nll(self, input_ids, target_ids, cache):
        logits = self.model(self.ids(input_ids)[None, :], cache=cache).astype(mx.float32)
        return nn.losses.cross_entropy(
            logits, self.ids(target_ids)[None, :], reduction="sum",
        ).item()
