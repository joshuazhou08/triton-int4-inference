"""Offline activation-aware calibration for the packed Metal INT4 format."""

from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.quant.awq import AWQ_MODEL_CONFIGS, scale_block

from quantization.metal_symmetric import (
    MetalSymmetricLinear,
    PREFILL_DTYPES,
    group_weights,
    symmetric_codes,
    symmetric_scales,
)


@mx.compile
def weighted_error(weights, scales, energy, code_min):
    codes = mx.clip(mx.round(weights / scales[..., None]), code_min, 7)
    residual = weights - codes * scales[..., None]
    return mx.sum(residual * residual * energy, axis=-1)


@mx.compile
def update_codes(codes, gradient, gram, diagonal, code_min):
    # The exact change in quadratic error for a +/-1 move is
    # diagonal - 2 * abs(gradient). Make one improving move per row/group.
    direction = mx.sign(gradient)
    candidate = codes + direction
    can_move = (candidate >= code_min) & (candidate <= 7)
    gains = mx.where(can_move, 2 * mx.abs(gradient) - diagonal[:, None, :], -mx.inf)
    coordinate = mx.argmax(gains, axis=-1)
    best_gain = mx.take_along_axis(gains, coordinate[..., None], axis=-1)
    delta = mx.take_along_axis(direction, coordinate[..., None], axis=-1)
    delta = mx.where(best_gain > 0, delta, 0)
    codes = codes + (mx.arange(codes.shape[-1]) == coordinate[..., None]) * delta
    gram_row = gram[mx.arange(gram.shape[0])[:, None], coordinate]
    return codes, gradient - delta * gram_row


@mx.compile
def ridge_step(matrix, solution, residual, direction, squared):
    product = matrix @ direction
    step = squared / mx.maximum(mx.sum(direction * product, axis=-2, keepdims=True), 1e-20)
    solution = solution + step * direction
    residual = residual - step * product
    next_squared = mx.sum(mx.square(residual), axis=-2, keepdims=True)
    direction = residual + next_squared / mx.maximum(squared, 1e-20) * direction
    return solution, residual, direction, next_squared


def fit_output_scales(groups, codes, scales, features):
    """Fit all group scales jointly to reconstruct each linear output."""
    stride = (features.shape[1] + 1023) // 1024
    features = features[:, ::stride]
    sample_count = features.shape[1]
    flat_inputs = features.transpose(1, 0, 2).reshape(sample_count, -1)
    targets = flat_inputs @ groups.reshape(groups.shape[0], -1).T
    fitted = []
    for start in range(0, groups.shape[0], 256):
        end = start + 256
        design = (features @ codes[start:end].transpose(1, 2, 0)).transpose(2, 1, 0)
        design = design * scales[start:end, None, :]
        error = targets[:, start:end].T - mx.sum(design, axis=-1)
        # Solve for a small relative scale correction. Normalize each
        # predictor to make the ridge penalty comparable across groups.
        norm = mx.sqrt(mx.sum(mx.square(design), axis=1, keepdims=True) + 1e-12)
        regressors = design / norm
        gram = regressors.transpose(0, 2, 1) @ regressors + 0.05 * mx.eye(groups.shape[1])
        rhs = regressors.transpose(0, 2, 1) @ error[..., None]
        solution, residual, direction = mx.zeros_like(rhs), rhs, rhs
        squared = mx.sum(mx.square(rhs), axis=-2, keepdims=True)
        for _ in range(8):
            solution, residual, direction, squared = ridge_step(
                gram, solution, residual, direction, squared
            )
        multiplier = 1 + mx.clip(solution[..., 0] / norm[:, 0, :], -0.20, 0.20)
        fitted.append(scales[start:end] * multiplier)
        mx.eval(fitted[-1])
    return mx.concatenate(fitted, axis=0)


def fit_codes(weight, inputs, group_size, rounding_steps, *, output_fit=False, oriented=False):
    """Fit group scales and signed codes using only that layer's calibration inputs."""
    groups = group_weights(weight, group_size)
    features = inputs.reshape(-1, inputs.shape[-1]).astype(mx.float32)
    padding = groups.shape[1] * group_size - features.shape[1]
    if padding:
        features = mx.pad(features, [(0, 0), (0, padding)])
    features = features.reshape(-1, groups.shape[1], group_size).transpose(1, 0, 2)
    energy = mx.mean(mx.square(features), axis=1)
    damping = 0.01 * mx.mean(energy, axis=-1, keepdims=True) + 1e-12
    energy = energy + damping

    code_min = -8 if oriented else -7
    best_scale = symmetric_scales(groups)
    best_error = weighted_error(groups, best_scale, energy, code_min)
    ranges = (best_scale,)
    if oriented:
        # One scale sign decides which side gets the extra integer level.
        # The packed q+8 codes and decode formula are identical in both cases.
        high = mx.maximum(mx.max(groups, axis=-1), 0)
        low = mx.maximum(-mx.min(groups, axis=-1), 0)
        lower_bound = float.fromhex("0x1p-126")
        positive = mx.maximum(mx.maximum(high / 7, low / 8), lower_bound)
        negative = -mx.maximum(mx.maximum(high / 8, low / 7), lower_bound)
        ranges = (positive, negative)
    for full_range in ranges:
        for ratio in (1, 0.975, 0.95, 0.925, 0.90, 0.85, 0.80, 0.75):
            scale = full_range * ratio
            error = weighted_error(groups, scale, energy, code_min)
            best_scale = mx.where(error < best_error, scale, best_scale)
            best_error = mx.minimum(best_error, error)
            mx.eval(best_scale, best_error)

    codes = mx.clip(mx.round(groups / best_scale[..., None]), code_min, 7)
    if rounding_steps:
        gram = (features.transpose(0, 2, 1) @ features) / features.shape[1]
        gram = gram + damping[..., None] * mx.eye(group_size)
        residual = (groups / best_scale[..., None] - codes).transpose(1, 0, 2)
        gradient = residual @ gram
        diagonal = mx.diagonal(gram, axis1=-2, axis2=-1)
        codes = codes.transpose(1, 0, 2)
        for _ in range(rounding_steps):
            codes, gradient = update_codes(codes, gradient, gram, diagonal, code_min)
            mx.eval(codes, gradient)
        # Refit the scale along the new code vector using the same quadratic.
        curvature = mx.sum((codes @ gram) * codes, axis=-1)
        slope = mx.sum(gradient * codes, axis=-1)
        multiplier = mx.where(curvature > 0, 1 + slope / mx.maximum(curvature, 1e-12), 1)
        best_scale = best_scale * mx.clip(multiplier.T, 0.75, 1.25)
        codes = codes.transpose(1, 0, 2)
    if output_fit:
        best_scale = fit_output_scales(groups, codes, best_scale, features)
    return codes, best_scale


class CaptureInput(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def __call__(self, x):
        self.linear.input_feat = x
        return self.linear(x)


def calibrate_qwen(
    model: nn.Module, tokens: Sequence[int], group_size: int, *,
    sequences: int = 4, sequence_length: int = 256, scale_grid: int = 5,
    rounding_steps: int = 6, output_fit: bool = False, attention_group_size: int | None = None,
    compact_scales: bool = False, oriented: bool = False, propagate_quantized: bool = False,
    decode_features: int = 1, prefill_dtype: str = "native",
) -> int:
    """Replace Qwen2 projections with calibrated, packed Metal INT4 layers."""
    if model.model_type != "qwen2":
        raise ValueError("this channel-folding calibration is configured for Qwen2")
    if sequences < 1 or sequence_length < 1 or len(tokens) < sequences * sequence_length:
        raise ValueError("calibration text is too short for the requested sequences")
    if scale_grid < 0 or rounding_steps < 0:
        raise ValueError("calibration search counts must be nonnegative")
    if prefill_dtype not in PREFILL_DTYPES:
        raise ValueError("prefill_dtype must be float32, native, or float16")

    last = len(tokens) - sequence_length
    starts = [last * i // max(1, sequences - 1) for i in range(sequences)]
    batch = mx.array([tokens[i:i + sequence_length] for i in starts])
    hidden = model.model.embed_tokens(batch)
    mask = create_attention_mask(hidden)
    configs = AWQ_MODEL_CONFIGS["qwen2"].scale_configs
    total = 0

    def reconstruct(weight, size):
        groups = group_weights(weight, size)
        scales = symmetric_scales(groups)
        decoded = symmetric_codes(groups, scales) * scales[..., None]
        return decoded.reshape(weight.shape[0], -1)[:, :weight.shape[1]].astype(weight.dtype)

    for block in model.model.layers:
        linears = [
            (path, layer)
            for path, layer in tree_flatten(block.leaf_modules(), is_leaf=nn.Module.is_module)
            if isinstance(layer, nn.Linear)
        ]
        block.update_modules(tree_unflatten([
            (path, CaptureInput(layer)) for path, layer in linears
        ]))
        teacher_hidden = block(hidden, mask=mask)
        mx.eval(teacher_hidden, [layer.input_feat for _, layer in linears])
        block.update_modules(tree_unflatten(linears))
        if scale_grid:
            for config in configs:
                size = (attention_group_size or group_size) if config.block == "self_attn" else group_size
                scale_block(
                    block, [config], lambda weight: reconstruct(weight, size),
                    {"mask": mask}, scale_grid,
                )

        packed = []
        for path, layer in linears:
            size = (attention_group_size or group_size) if path.startswith("self_attn.") else group_size
            calibrated = fit_codes(
                layer.weight, layer.input_feat, size, rounding_steps,
                output_fit=output_fit, oriented=oriented,
            )
            replacement = MetalSymmetricLinear(
                layer, size, calibrated=calibrated, compact_scales=compact_scales,
                decode_features=decode_features,
            )
            mx.eval(replacement.parameters())
            del layer.input_feat
            packed.append((path, replacement))
        block.update_modules(tree_unflatten(packed))
        hidden = block(hidden, mask=mask) if propagate_quantized else teacher_hidden
        mx.eval(hidden)
        # Apply the runtime setting after propagating the fixed FP32
        # calibration forward. This keeps the packed model independent of it.
        for _, layer in packed:
            layer.prefill_dtype = prefill_dtype
        total += len(packed)
        mx.clear_cache()
    return total
