"""Run kernel tests on CUDA, or explicitly with TRITON_INTERPRET=1 on CPU."""

import importlib.util
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from quantization import custom_symmetric
from quantization.packing import PackedGroupwiseInt4, pack_groupwise, pack_int4

HAS_TRITON = importlib.util.find_spec("triton") is not None
INTERPRETING = os.environ.get("TRITON_INTERPRET") == "1"
CAN_EXECUTE = HAS_TRITON and (INTERPRETING or torch.cuda.is_available())
DEVICE = "cpu" if INTERPRETING else "cuda"
if HAS_TRITON:
    from kernels.triton_linear import linear


@unittest.skipUnless(HAS_TRITON, "Install requirements-kernel.txt for Triton tests")
class TritonLinearTests(unittest.TestCase):
    @unittest.skipUnless(CAN_EXECUTE, "Requires CUDA or explicit TRITON_INTERPRET=1 CPU simulation")
    def test_matches_reference_across_tiles_and_groups(self):
        torch.manual_seed(221)
        for m, n, k, group in (
            (1, 1, 1, 1), (1, 17, 511, 127), (4, 33, 65, 3),
            (17, 35, 129, 127), (33, 64, 64, 128),
            (4, 35, 2049, 127), (16, 33, 2048, 128), (64, 33, 513, 3),
        ):
            with self.subTest(m=m, n=n, k=k, group=group):
                weight = torch.randn(n, k, device=DEVICE, dtype=torch.float16) / k**0.5
                weight[0] = 0
                x = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
                quantized = custom_symmetric.quantize_groupwise(weight, group)
                packed = pack_groupwise(quantized)
                for bias in (None, torch.randn(n, device=DEVICE, dtype=torch.float32)):
                    expected = custom_symmetric.linear(x, quantized, bias)
                    actual = linear(x, packed, bias)
                    self.assertEqual(actual.dtype, torch.float16)
                    self.assertEqual(actual.device, x.device)
                    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)

    @unittest.skipUnless(CAN_EXECUTE, "Requires CUDA or explicit TRITON_INTERPRET=1 CPU simulation")
    def test_every_signed_code_and_odd_tail(self):
        codes = torch.arange(-8, 8, device=DEVICE, dtype=torch.int8).reshape(1, 16)
        # Include an odd final column, and make the unused high nibble nonzero
        # to catch accidental use of row padding during the K reduction.
        codes = torch.cat((codes, codes[:, :1]), dim=1)
        packed_bytes = pack_int4(codes)
        packed_bytes[:, -1] |= 0x70
        packed = PackedGroupwiseInt4(packed_bytes, torch.ones(1, 1, device=DEVICE), 32, 17, torch.float16)
        x = torch.eye(17, device=DEVICE, dtype=torch.float16)
        torch.testing.assert_close(linear(x, packed), codes.T.half(), rtol=0, atol=0)
        # Exercise the single-vector path with each code in isolation too.
        for i in range(17):
            torch.testing.assert_close(linear(x[i], packed), codes[:, i].half(), rtol=0, atol=0)

    @unittest.skipUnless(
        HAS_TRITON and torch.cuda.is_available() and not INTERPRETING
        and torch.cuda.is_bf16_supported(including_emulation=False),
        "Requires CUDA with hardware BF16 support",
    )
    def test_bf16_with_padded_rows_and_signed_fp16_scales(self):
        generator = torch.Generator().manual_seed(221)
        rows, cols, group = 19, 65, 32
        codes = torch.randint(-8, 8, (rows, 3 * group), generator=generator, dtype=torch.int8)
        scales = torch.randn(rows, 3, generator=generator).half() / 16
        packed = PackedGroupwiseInt4(
            pack_int4(codes).cuda(), scales.cuda(), group, cols, torch.bfloat16,
        )
        weight = (codes * scales.float().repeat_interleave(group, dim=1))[:, :cols].bfloat16().cuda()
        bias = torch.randn(rows, generator=generator).bfloat16().cuda()
        for m in (1, 3):
            with self.subTest(m=m):
                x = torch.randn(m, cols, generator=generator).bfloat16().cuda()
                torch.testing.assert_close(
                    linear(x, packed, bias), torch.nn.functional.linear(x, weight, bias),
                    atol=0.015, rtol=0.02,
                )

    @unittest.skipUnless(CAN_EXECUTE, "Requires CUDA or explicit TRITON_INTERPRET=1 CPU simulation")
    def test_shapes_noncontiguous_and_empty_batches(self):
        weight = torch.randn(5, 7, device=DEVICE, dtype=torch.float16)
        quantized = custom_symmetric.quantize_groupwise(weight, 3)
        packed = pack_groupwise(quantized)
        for x in (torch.randn(7, device=DEVICE, dtype=torch.float16),
                  torch.randn(2, 3, 7, device=DEVICE, dtype=torch.float16),
                  torch.randn(7, 3, device=DEVICE, dtype=torch.float16).T,
                  torch.empty(2, 0, 7, device=DEVICE, dtype=torch.float16)):
            with self.subTest(shape=x.shape):
                torch.testing.assert_close(linear(x, packed), custom_symmetric.linear(x, quantized),
                                           rtol=2e-3, atol=2e-3)

    @unittest.skipUnless(CAN_EXECUTE, "Requires CUDA or explicit TRITON_INTERPRET=1 CPU simulation")
    def test_launch_never_calls_full_weight_reconstruction(self):
        weight = torch.ones(3, 7, device=DEVICE, dtype=torch.float16)
        packed = pack_groupwise(custom_symmetric.quantize_groupwise(weight, 3))
        x = torch.ones(2, 7, device=DEVICE, dtype=torch.float16, requires_grad=True)
        with patch("quantization.custom_symmetric.dequantize_groupwise", side_effect=AssertionError), \
             patch("quantization.packing.unpack_int4", side_effect=AssertionError), \
             patch("quantization.packing.unpack_groupwise", side_effect=AssertionError):
            actual = linear(x, packed)
        self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(actual, torch.full_like(actual, 7), rtol=0, atol=0)

    def test_rejects_malformed_inputs_before_launch(self):
        packed = pack_groupwise(custom_symmetric.quantize_groupwise(torch.ones(3, 7), 3))
        x = torch.ones(2, 7, dtype=torch.float16)
        for invalid in (replace(packed, group_size=0), replace(packed, in_features=True),
                        replace(packed, scales=torch.ones(3, 2)),
                        replace(packed, qweight=packed.qweight[:, :2]),
                        replace(packed, scales=torch.ones(3, 3).T)):
            with self.assertRaises(ValueError):
                linear(x, invalid)
        with self.assertRaises(TypeError):
            linear(x.float(), packed)
        with self.assertRaises(TypeError):
            linear(x, replace(packed, qweight=packed.qweight.to(torch.int8)))
        with self.assertRaises(TypeError):
            linear(x, replace(packed, scales=packed.scales.short()))
        with self.assertRaises(ValueError):
            linear(x[:, :2], packed)
        with self.assertRaises(ValueError):
            linear(x, packed, torch.ones(4))
        if not INTERPRETING:
            with self.assertRaisesRegex(ValueError, "CUDA tensors required"):
                linear(x, packed)


if __name__ == "__main__":
    unittest.main()
