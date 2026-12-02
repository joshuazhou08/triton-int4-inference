"""Inference-only nn.Linear replacement using the project's packed format."""

import torch
from torch import nn

from quantization.custom_symmetric import quantize_groupwise, dequantize_groupwise
from quantization.packing import PackedGroupwiseInt4, pack_groupwise


class PackedLinear(nn.Module):
    """Own only packed codes, FP32 scales, and optional FP16 bias.

    Move devices with .to(device). Floating dtype conversion is unsupported:
    the kernel requires FP16 activations and FP32 scales. Model checkpoints
    need a matching replaced module structure before loading the state dict.
    """

    def __init__(self, packed: PackedGroupwiseInt4, bias=None):
        super().__init__()
        self.in_features = packed.in_features
        self.out_features = packed.qweight.shape[0]
        self.group_size = packed.group_size
        self.register_buffer("qweight", packed.qweight)
        self.register_buffer("scales", packed.scales)
        self.register_buffer("bias", None if bias is None else bias.detach().half().clone())

    @classmethod
    @torch.no_grad()
    def from_linear(cls, module: nn.Linear, group_size=128):
        if module.weight.dtype != torch.float16:
            raise TypeError("Convert the model to FP16 before replacing linear layers")
        return cls(pack_groupwise(quantize_groupwise(module.weight, group_size)), module.bias)

    def forward(self, inputs):
        from kernels.triton_linear import linear
        packed = PackedGroupwiseInt4(self.qweight, self.scales, self.group_size,
                                    self.in_features, torch.float16)
        return linear(inputs, packed, self.bias)


@torch.no_grad()
def replace_transformer_linears(model, mode, group_size=128):
    """Replace nn.Linear only beneath model.model.layers (Llama architecture).

    `decoded` retains FP16 reconstructed weights in nn.Linear to isolate the
    quantization effect. `triton` releases each original weight after packing.
    Embeddings, norms, attention, and the output head retain their usual paths.
    """
    if mode not in ("decoded", "triton"):
        raise ValueError("mode must be decoded or triton")
    targets = [(name, mod) for name, mod in model.named_modules()
               if name.startswith("model.layers.") and isinstance(mod, nn.Linear)]
    if not targets:
        raise ValueError("No nn.Linear modules found beneath model.layers")
    records = []
    for name, mod in targets:
        if mode == "triton":
            replacement = PackedLinear.from_linear(mod, group_size).eval()
            stored_bytes = replacement.qweight.numel() + replacement.scales.numel() * 4
        else:
            quantized = quantize_groupwise(mod.weight, group_size)
            replacement = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None,
                                    device=mod.weight.device, dtype=torch.float16).eval()
            replacement.weight.copy_(dequantize_groupwise(quantized))
            if mod.bias is not None:
                replacement.bias.copy_(mod.bias)
            replacement.requires_grad_(False)
            stored_bytes = replacement.weight.numel() * 2
        parent_name, child_name = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, replacement)
        records.append({"name": name, "shape": list(mod.weight.shape),
                        "original_weight_bytes": mod.weight.numel() * 2,
                        "stored_weight_bytes": stored_bytes})
    return records
