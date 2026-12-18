"""Packed signed INT4 linear layers for low-batch Apple GPU inference."""

import mlx.core as mx
import mlx.nn as nn


_FLOAT32_TINY = float.fromhex("0x1p-126")
PREFILL_DTYPES = ("float32", "native", "float16")


def group_weights(weight, group_size):
    rows, columns = weight.shape
    padding = (-columns) % group_size
    return mx.pad(weight.astype(mx.float32), [(0, 0), (0, padding)]).reshape(
        rows, -1, group_size
    )


def symmetric_scales(groups):
    absmax = mx.max(mx.abs(groups), axis=-1)
    return mx.where(absmax == 0, 1.0, mx.maximum(absmax / 7, _FLOAT32_TINY))


def symmetric_codes(groups, scales):
    return mx.clip(mx.round(groups / scales[..., None]), -7, 7)


# Each SIMD group computes R output features and shares the activation loads.
# Each lane processes eight adjacent weights per word and accumulates in FP32.
_SOURCE = """
    uint feature = (thread_position_in_grid.x / 32) * uint(R);
    uint batch_row = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    if (feature >= uint(N)) return;

    const uint words_per_group = uint(G) / 8;
    float total[R] = {};
    for (uint word = lane; word < uint(W); word += 32) {
        uint codes[R];
        float dots[R] = {};
        #pragma unroll
        for (uint r = 0; r < uint(R); ++r) {
            uint f = feature + r;
            codes[r] = f < uint(N) ? packed[f * uint(W) + word] : 0u;
        }

        uint start = word * 8;
        #pragma unroll
        for (uint index = 0; index < 8; ++index) {
            uint column = start + index;
            if (uint(K) == uint(W) * 8 || column < uint(K)) {
                float input = float(x[batch_row * uint(K) + column]);
                #pragma unroll
                for (uint r = 0; r < uint(R); ++r) {
                    int code = int((codes[r] >> (4 * index)) & 15u) - 8;
                    dots[r] = fma(input, float(code), dots[r]);
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < uint(R); ++r) {
            uint f = feature + r;
            if (f < uint(N)) {
                float scale = float(scales[f * (uint(W) / words_per_group)
                                           + word / words_per_group]);
                total[r] = fma(dots[r], scale, total[r]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < uint(R); ++r) {
        float sum = simd_sum(total[r]);
        if (lane == 0 && feature + r < uint(N)) {
            output[batch_row * uint(N) + feature + r] = T(sum);
        }
    }
"""


_decode = mx.fast.metal_kernel(
    name="symmetric_int4_decode",
    input_names=["x", "packed", "scales"],
    output_names=["output"],
    source=_SOURCE,
)


class MetalSymmetricLinear(nn.Module):
    """Convert a linear layer into packed weights and FP32 or FP16 scales."""

    def __init__(
        self, linear: nn.Linear, group_size: int = 128, *,
        calibrated=None, compact_scales: bool = False, decode_features: int = 1,
        prefill_dtype: str = "float32", packed=None,
    ):
        super().__init__()
        if group_size not in (32, 64, 128):
            raise ValueError("group_size must be 32, 64, or 128")
        if decode_features not in (1, 2, 4):
            raise ValueError("decode_features must be 1, 2, or 4")
        self.decode_features = decode_features
        if prefill_dtype not in PREFILL_DTYPES:
            raise ValueError("prefill_dtype must be float32, native, or float16")
        self.prefill_dtype = prefill_dtype
        self.group_size = group_size
        self.out_features, self.in_features = linear.weight.shape
        if packed is not None:
            self.weight, self.scales = packed
            if "bias" in linear:
                self.bias = linear.bias
            self.freeze()
            return
        if calibrated is None:
            groups = group_weights(linear.weight, group_size)
            self.scales = symmetric_scales(groups)
            codes = symmetric_codes(groups, self.scales)
        else:
            codes, self.scales = calibrated
        if compact_scales:
            half_scales = self.scales.astype(mx.float16)
            if mx.all(mx.isfinite(half_scales) & (half_scales != 0)).item():
                self.scales = half_scales
        # The unsigned on-wire code is q + 8. This also lets MLX's affine
        # matmul consume the same payload with per-group offset -8 * scale.
        nibbles = (codes + 8).astype(mx.uint32).reshape(self.out_features, -1, 8)
        shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
        self.weight = mx.sum(nibbles << shifts, axis=-1)
        if "bias" in linear:
            self.bias = linear.bias
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError("input's last dimension must match in_features")
        flat = x.reshape(-1, self.in_features)
        rows = flat.shape[0]
        output_shape = (*x.shape[:-1], self.out_features)
        if rows == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if rows <= 4 and mx.default_device() == mx.gpu:
            simd_groups = (self.out_features + self.decode_features - 1) // self.decode_features
            simd_groups = (simd_groups + 3) // 4 * 4
            y = _decode(
                inputs=[flat, self.weight, self.scales],
                template=[
                    ("T", x.dtype),
                    ("N", self.out_features),
                    ("K", self.in_features),
                    ("W", self.weight.shape[1]),
                    ("G", self.group_size),
                    ("R", self.decode_features),
                ],
                grid=(simd_groups * 32, rows, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(rows, self.out_features)],
                output_dtypes=[x.dtype],
            )[0]
        else:
            # Use MLX's tiled affine kernel for prefill. Keep the same codes
            # and scales and pad only the input when the final group is short.
            padding = self.weight.shape[1] * 8 - self.in_features
            if padding:
                flat = mx.pad(flat, [(0, 0), (0, padding)])
            dtype = {
                "float32": mx.float32, "native": x.dtype, "float16": mx.float16,
            }[self.prefill_dtype]
            scales = self.scales.astype(dtype)
            y = mx.quantized_matmul(
                flat.astype(dtype), self.weight, scales, -8 * scales,
                transpose=True, group_size=self.group_size, bits=4, mode="affine",
            ).astype(x.dtype)
        y = y.reshape(output_shape)
        return y + self.bias if "bias" in self else y
