import unittest

import torch

from quantization import custom_symmetric
from quantization.packing import pack_groupwise, pack_int4, unpack_groupwise, unpack_int4


class PackingTests(unittest.TestCase):
    def test_known_byte_layout_and_signed_codes(self):
        codes = torch.tensor([[-8, 7, -1, 0, 1], [7, -8, 0, -1, -7]], dtype=torch.int8)
        expected = torch.tensor([[0x78, 0x0F, 0x01], [0x87, 0xF0, 0x09]], dtype=torch.uint8)
        torch.testing.assert_close(pack_int4(codes), expected, rtol=0, atol=0)
        torch.testing.assert_close(unpack_int4(expected, 5), codes, rtol=0, atol=0)

    def test_all_256_byte_patterns(self):
        # Every possible combination of two signed INT4 codes, independently
        # derived from byte values rather than from the pack implementation.
        values = list(range(256))
        packed = torch.tensor(values, dtype=torch.uint8).reshape(-1, 1)
        signed = lambda nibble: nibble if nibble < 8 else nibble - 16
        expected = torch.tensor(
            [[signed(value % 16), signed(value // 16)] for value in values],
            dtype=torch.int8,
        )
        torch.testing.assert_close(unpack_int4(packed, 2), expected, rtol=0, atol=0)
        torch.testing.assert_close(pack_int4(expected), packed, rtol=0, atol=0)

    def test_noncontiguous_inputs_and_single_column(self):
        codes = torch.tensor([[-8, 1, 7], [-1, 0, 2]], dtype=torch.int8).T
        self.assertFalse(codes.is_contiguous())
        packed = pack_int4(codes)
        self.assertTrue(packed.is_contiguous())
        torch.testing.assert_close(unpack_int4(packed, 2), codes, rtol=0, atol=0)
        noncontiguous = torch.tensor([[0x78, 0x0F], [0x87, 0xF0]], dtype=torch.uint8).T
        torch.testing.assert_close(
            pack_int4(unpack_int4(noncontiguous, 4)), noncontiguous, rtol=0, atol=0,
        )
        single = torch.arange(-8, 8, dtype=torch.int8).reshape(-1, 1)
        torch.testing.assert_close(unpack_int4(pack_int4(single), 1), single, rtol=0, atol=0)
        # The unused high nibble of an odd row is ignored on decoding.
        torch.testing.assert_close(
            unpack_int4(torch.tensor([[0xF9]], dtype=torch.uint8), 1),
            torch.tensor([[-7]], dtype=torch.int8), rtol=0, atol=0,
        )

    def check_groupwise_round_trip(self, device):
        torch.manual_seed(221)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for columns, group_size in ((1, 1), (7, 3), (8, 4), (13, 32)):
                with self.subTest(device=device, dtype=dtype, columns=columns, group=group_size):
                    weight = torch.randn(3, columns, dtype=dtype, device=device)
                    weight[0] = 0
                    original = custom_symmetric.quantize_groupwise(weight, group_size)
                    packed = pack_groupwise(original)
                    restored = unpack_groupwise(packed)
                    self.assertEqual(packed.qweight.dtype, torch.uint8)
                    self.assertEqual(packed.qweight.device, weight.device)
                    self.assertEqual(packed.dtype, dtype)
                    self.assertEqual(packed.qweight.shape, (3, (columns + 1) // 2))
                    self.assertNotEqual(packed.scales.data_ptr(), original.scales.data_ptr())
                    expected_size = 3 * ((columns + 1) // 2) + 4 * 3 * ((columns + group_size - 1) // group_size)
                    self.assertEqual(packed.storage_nbytes, expected_size)
                    self.assertEqual(
                        packed.storage_nbytes,
                        packed.qweight.untyped_storage().nbytes() + packed.scales.untyped_storage().nbytes(),
                    )
                    torch.testing.assert_close(restored.qweight, original.qweight, rtol=0, atol=0)
                    torch.testing.assert_close(restored.scales, original.scales, rtol=0, atol=0)
                    torch.testing.assert_close(
                        custom_symmetric.dequantize_groupwise(restored),
                        custom_symmetric.dequantize_groupwise(original), rtol=0, atol=0,
                    )
                    x = torch.randn(2, columns, dtype=dtype, device=device)
                    bias = torch.randn(3, dtype=dtype, device=device)
                    torch.testing.assert_close(
                        custom_symmetric.linear(x, restored, bias),
                        custom_symmetric.linear(x, original, bias), rtol=0, atol=0,
                    )

    def test_groupwise_cpu(self):
        self.check_groupwise_round_trip("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_groupwise_cuda(self):
        self.check_groupwise_round_trip("cuda")

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(TypeError):
            pack_int4(torch.ones(2, 2))
        for codes in (torch.ones(3, dtype=torch.int8), torch.empty(0, 2, dtype=torch.int8),
                      torch.tensor([[-9]], dtype=torch.int8), torch.tensor([[8]], dtype=torch.int8)):
            with self.assertRaises(ValueError):
                pack_int4(codes)
        with self.assertRaises(TypeError):
            unpack_int4(torch.ones(2, 2, dtype=torch.int8), 4)
        for width in (0, -1, True, 2.5, 1, 5):
            with self.assertRaises(ValueError):
                unpack_int4(torch.ones(2, 2, dtype=torch.uint8), width)
        for packed in (torch.ones(2, dtype=torch.uint8), torch.empty(0, 1, dtype=torch.uint8)):
            with self.assertRaises(ValueError):
                unpack_int4(packed, 2)


if __name__ == "__main__":
    unittest.main()
