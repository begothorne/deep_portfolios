import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from architectures import AttentionMLP, TimeSeriesAttentionMLP


class AttentionArchitectureTests(unittest.TestCase):
    def test_attention_model_supports_different_time_and_asset_dimensions(self) -> None:
        model = AttentionMLP(seq_length=7, n_features=3, y_dim=3)
        inputs = torch.randn(2, 7, 3)

        outputs = model(inputs)

        self.assertEqual(outputs.shape, (2, 3))
        self.assertTrue(torch.isfinite(outputs).all())
        torch.testing.assert_close(outputs.sum(dim=-1), torch.ones(2))

    def test_time_series_attention_supports_different_time_and_asset_dimensions(self) -> None:
        model = TimeSeriesAttentionMLP(seq_length=7, n_features=3, y_dim=4)
        inputs = torch.randn(2, 7, 3)

        outputs = model(inputs)

        self.assertEqual(outputs.shape, (2, 4))
        self.assertTrue(torch.isfinite(outputs).all())

    def test_prediction_does_not_depend_on_other_batch_samples(self) -> None:
        torch.manual_seed(7)
        model = AttentionMLP(seq_length=5, n_features=3, y_dim=3).eval()
        inputs = torch.randn(4, 5, 3)

        with torch.no_grad():
            single_prediction = model(inputs[:1])
            batched_prediction = model(inputs)

        torch.testing.assert_close(single_prediction, batched_prediction[:1])

    def test_gradients_flow_through_temporal_and_asset_attention(self) -> None:
        model = AttentionMLP(seq_length=5, n_features=3, y_dim=3)
        inputs = torch.randn(2, 5, 3)

        model(inputs)[:, 0].sum().backward()

        for attention in (model.temporal_attention, model.asset_attention):
            gradient = attention.in_proj_weight.grad
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(torch.count_nonzero(gradient).item(), 0)


if __name__ == "__main__":
    unittest.main()
