"""Model integration checks with tiny synthetic modules; no downloads needed."""

import io
import unittest

import torch
from torch import nn

from experiments.evaluate_model import score_windows, tensor_payload
from quantization.custom_symmetric import quantize_groupwise, dequantize_groupwise
from quantization.linear_module import PackedLinear, replace_transformer_linears
from quantization.packing import unpack_int4


class ModelIntegrationTests(unittest.TestCase):
    def make_model(self):
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([nn.Sequential(nn.Linear(7, 5), nn.Linear(5, 7))])
        model.lm_head = nn.Linear(7, 11)
        return model.half().eval()

    def test_each_target_scored_once_with_context_and_tail(self):
        for length in (2, 7, 8, 9, 17, 21):
            for stride in (1, 3, 7):
                targets = []
                for begin, end, first in score_windows(length, 8, stride):
                    self.assertLessEqual(end-begin, 8)
                    self.assertGreater(first, begin)
                    self.assertLess(first, end)
                    targets.extend(range(first, end))
                self.assertEqual(targets, list(range(1, length)))
        with self.assertRaises(ValueError):
            list(score_windows(10, 8, 8))

    def test_replacement_scope_packed_state_and_round_trip(self):
        model = self.make_model()
        head = model.lm_head
        before = tensor_payload(model)
        expected = quantize_groupwise(model.model.layers[0][0].weight, 3)
        bias = model.model.layers[0][0].bias.clone()
        records = replace_transformer_linears(model, "triton", 3)
        self.assertEqual(len(records), 2)
        self.assertIs(model.lm_head, head)
        module = model.model.layers[0][0]
        self.assertIsInstance(module, PackedLinear)
        self.assertFalse(hasattr(module, "weight"))
        torch.testing.assert_close(unpack_int4(module.qweight, 7), expected.qweight, atol=0, rtol=0)
        torch.testing.assert_close(module.scales, expected.scales, atol=0, rtol=0)
        torch.testing.assert_close(module.bias, bias, atol=0, rtol=0)
        # Tiny groups can cost more than FP16 because scales dominate.
        expected_bytes = before + sum(r["stored_weight_bytes"]-r["original_weight_bytes"] for r in records)
        self.assertEqual(tensor_payload(model), expected_bytes)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        other = self.make_model()
        replace_transformer_linears(other, "triton", 3)
        other.load_state_dict(torch.load(stream, weights_only=True))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, other.state_dict()[name], atol=0, rtol=0)

    def test_decoded_path_uses_same_quantizer_and_preserves_bias(self):
        model = self.make_model()
        source = model.model.layers[0][0]
        expected_weight = dequantize_groupwise(quantize_groupwise(source.weight, 3))
        bias = source.bias.clone()
        replace_transformer_linears(model, "decoded", 3)
        actual = model.model.layers[0][0]
        torch.testing.assert_close(actual.weight, expected_weight, atol=0, rtol=0)
        torch.testing.assert_close(actual.bias, bias, atol=0, rtol=0)

    def test_tied_storage_is_counted_once(self):
        model = nn.Module()
        model.first = nn.Linear(4, 3, bias=False)
        model.second = nn.Linear(4, 3, bias=False)
        model.second.weight = model.first.weight
        self.assertEqual(tensor_payload(model), 4*3*4)


if __name__ == "__main__":
    unittest.main()
