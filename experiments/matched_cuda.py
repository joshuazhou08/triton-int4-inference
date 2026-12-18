"""NVIDIA CUDA/Triton adapter for the same exported projection weights."""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModelForCausalLM

from quantization.packing import PackedGroupwiseInt4


def device_metadata():
    import triton

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("a CUDA GPU with hardware BF16 support is required")
    properties = torch.cuda.get_device_properties(0)
    return {
        "gpu": properties.name, "architecture": f"SM{properties.major}{properties.minor}",
        "memory_bytes": properties.total_memory, "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "triton": triton.__version__,
    }


def triton_bytes(packed_words):
    """Convert offset nibbles to two's complement without unpacking weights."""
    return packed_words.contiguous().view(torch.uint8).bitwise_xor(0x88)


class PackedLinear(nn.Module):
    def __init__(self, layer, weights, scales, group):
        super().__init__()
        self.columns = layer.in_features
        self.group = group
        self.register_buffer("packed", weights)
        self.register_buffer("scales", scales)
        self.register_parameter("bias", layer.bias)

    def forward(self, x):
        from kernels.triton_linear import linear

        packed = PackedGroupwiseInt4(self.packed, self.scales, self.group, self.columns, x.dtype)
        return linear(x, packed, self.bias)


class Engine:
    def __init__(self, case, variant, directory):
        self.model = AutoModelForCausalLM.from_pretrained(
            case["checkpoint"], revision=case["revision"], torch_dtype=torch.bfloat16,
            trust_remote_code=False, attn_implementation="sdpa",
        ).eval().requires_grad_(False)
        self.packed_modules = []
        if variant is not None:
            self.install(variant, directory)
        self.model.to("cuda")
        tensors = list(self.model.parameters())
        for layer in self.packed_modules:
            tensors.extend((layer.packed, layer.scales))
        self.payload_bytes = sum(
            {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors}.values()
        )

    @torch.no_grad()
    def install(self, variant, directory):
        arrays = load_file(directory / variant["file"])
        linears = {
            name: layer for name, layer in self.model.named_modules()
            if name.startswith("model.layers.") and isinstance(layer, nn.Linear)
        }
        if set(linears) != set(variant["projections"]):
            raise ValueError("bundle and Transformers projection sets differ")
        for name in variant["overrides"]:
            param = self.model.get_parameter(name)
            if param.shape != arrays[name].shape or param.dtype != arrays[name].dtype:
                raise ValueError(f"unexpected override shape or dtype for {name}")
            param.copy_(arrays[name])
        for name, spec in variant["projections"].items():
            source = linears[name]
            rows, cols = spec["out_features"], spec["in_features"]
            group = spec["group_size"]
            groups = (cols + group - 1) // group
            words, scales = arrays[f"{name}.weight"], arrays[f"{name}.scales"]
            scale_dtype = torch.float16 if spec["scale_dtype"] == "float16" else torch.float32
            if (source.weight.shape != (rows, cols)
                or words.dtype != torch.uint32 or words.shape != (rows, groups * group // 8)
                or scales.dtype != scale_dtype or scales.shape != (rows, groups)
            ):
                raise ValueError(f"unexpected CUDA packed shape or dtype for {name}")
            replacement = PackedLinear(source, triton_bytes(words), scales, group)
            self.model.set_submodule(name, replacement)
            self.packed_modules.append(replacement)

    def cache(self):
        from transformers import DynamicCache

        return [DynamicCache()]

    def ids(self, tokens):
        return torch.tensor(tokens, dtype=torch.long, device="cuda")

    def synchronize(self):
        torch.cuda.synchronize()

    @torch.inference_mode()
    def prefill(self, ids, cache):
        output = self.model.model(input_ids=ids[None, :], past_key_values=cache[0], use_cache=True)
        cache[0] = output.past_key_values
        self.synchronize()

    @torch.inference_mode()
    def next_token(self, ids, cache):
        output = self.model(
            input_ids=ids[None, :], past_key_values=cache[0], use_cache=True, logits_to_keep=1,
        )
        cache[0] = output.past_key_values
        token = output.logits[0, -1].argmax().reshape(1)
        self.synchronize()
        return token

    @torch.inference_mode()
    def nll(self, input_ids, target_ids, cache):
        output = self.model(input_ids=self.ids(input_ids)[None, :], past_key_values=cache[0], use_cache=True)
        cache[0] = output.past_key_values
        return F.cross_entropy(output.logits[0].float(), self.ids(target_ids), reduction="sum").item()
