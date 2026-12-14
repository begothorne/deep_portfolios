import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from ss_loss_functions import ARLoss, ReturnLoss, SharpeLoss, VolLoss
from u_loss_functions import ARLossU, ReturnLossU, SharpeLossU, VolLossU
from training import get_loss


EPS = 1e-8


def expected_portfolio_returns(weights: torch.Tensor, asset_returns: torch.Tensor) -> torch.Tensor:
    return (weights * asset_returns).sum(dim=-1)


def stable_std(values: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.var(values, correction=0) + EPS**2)


class UnsupervisedLossTests(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = torch.full((3, 2), 0.5)
        self.asset_returns = torch.tensor(
            [
                [0.10, 0.00],
                [0.00, 0.10],
                [0.20, -0.02],
            ]
        )
        self.portfolio_returns = expected_portfolio_returns(self.weights, self.asset_returns)

    def test_cumulative_and_average_return_losses_use_distinct_reductions(self) -> None:
        cumulative = -self.portfolio_returns.sum()
        average = -self.portfolio_returns.mean()
        self.assertTrue(torch.allclose(ReturnLossU()(self.weights, self.asset_returns), cumulative))
        self.assertTrue(torch.allclose(ARLossU()(self.weights, self.asset_returns), average))
        self.assertFalse(torch.allclose(cumulative, average))

    def test_volatility_uses_portfolio_returns(self) -> None:
        expected = stable_std(self.portfolio_returns)
        self.assertTrue(torch.allclose(VolLossU()(self.weights, self.asset_returns), expected))

    def test_sharpe_uses_portfolio_returns_and_is_finite(self) -> None:
        expected = -self.portfolio_returns.mean() / stable_std(self.portfolio_returns)
        actual = SharpeLossU()(self.weights, self.asset_returns)
        self.assertTrue(torch.isfinite(actual))
        self.assertTrue(torch.allclose(actual, expected))

    def test_single_sample_sharpe_is_finite(self) -> None:
        actual = SharpeLossU()(
            torch.tensor([[0.5, 0.5]]),
            torch.tensor([[0.02, 0.01]]),
        )
        self.assertTrue(torch.isfinite(actual))

    def test_constant_returns_have_finite_gradients(self) -> None:
        weights = torch.full((3, 2), 0.5, requires_grad=True)
        asset_returns = torch.full((3, 2), 0.02)
        loss = SharpeLossU()(weights, asset_returns) + VolLossU()(weights, asset_returns)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_mismatched_shapes_raise(self) -> None:
        with self.assertRaises(ValueError):
            ReturnLossU()(torch.ones((2, 2)), torch.ones((2, 3)))


class BenchmarkLossTests(unittest.TestCase):
    def setUp(self) -> None:
        self.asset_returns = torch.tensor(
            [
                [0.04, 0.00],
                [0.02, 0.00],
                [0.01, 0.00],
                [0.03, 0.00],
            ]
        )
        self.weights = torch.full((4, 2), 0.5, requires_grad=True)
        self.benchmark_weights = torch.full_like(self.weights, 0.5)
        self.benchmark_returns = expected_portfolio_returns(
            self.benchmark_weights, self.asset_returns
        )

    def test_cumulative_return_hinge_uses_cumulative_excess(self) -> None:
        margin_fraction = 0.05
        loss = ReturnLoss(margin_fraction=margin_fraction)(
            self.weights, self.asset_returns
        )
        expected_margin = margin_fraction * stable_std(self.benchmark_returns)
        self.assertTrue(torch.allclose(loss, expected_margin))
        loss.backward()
        self.assertLess(self.weights.grad[:, 0].mean(), self.weights.grad[:, 1].mean())

    def test_cumulative_and_average_hinges_have_distinct_thresholds(self) -> None:
        weights = torch.tensor([[0.505, 0.495]] * 4)
        cumulative_loss = ReturnLoss()(weights, self.asset_returns)
        average_loss = ARLoss()(weights, self.asset_returns)
        self.assertEqual(cumulative_loss.item(), 0.0)
        self.assertGreater(average_loss.item(), 0.0)

    def test_average_return_hinge_uses_average_units(self) -> None:
        margin_fraction = 0.05
        loss = ARLoss(margin_fraction=margin_fraction)(
            self.weights, self.asset_returns
        )
        expected_margin = margin_fraction * stable_std(self.benchmark_returns)
        self.assertTrue(torch.allclose(loss, expected_margin))

    def test_hinge_has_zero_loss_after_beating_benchmark_by_margin(self) -> None:
        weights = torch.tensor([[1.0, 0.0]] * 4, requires_grad=True)
        loss = ReturnLoss()(weights, self.asset_returns)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(weights.grad, torch.zeros_like(weights)))

    def test_sharpe_hinge_margin_at_benchmark(self) -> None:
        margin_fraction = 0.05
        loss = SharpeLoss(margin_fraction)(
            self.benchmark_weights, self.asset_returns
        )
        self.assertTrue(torch.allclose(loss, torch.tensor(margin_fraction)))

    def test_volatility_hinge_margin_at_benchmark(self) -> None:
        margin_fraction = 0.05
        loss = VolLoss(margin_fraction)(
            self.benchmark_weights, self.asset_returns
        )
        expected_margin = margin_fraction * stable_std(self.benchmark_returns)
        self.assertTrue(torch.allclose(loss, expected_margin))

    def test_volatility_hinge_rewards_lower_volatility(self) -> None:
        asset_returns = torch.tensor(
            [
                [0.02, -0.05],
                [0.02, 0.05],
                [0.02, -0.05],
                [0.02, 0.05],
            ]
        )
        weights = torch.tensor([[1.0, 0.0]] * 4, requires_grad=True)
        loss = VolLoss()(weights, asset_returns)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(weights.grad, torch.zeros_like(weights)))

    def test_all_benchmark_losses_return_finite_scalars(self) -> None:
        for loss in (SharpeLoss(), ReturnLoss(), VolLoss(), ARLoss()):
            result = loss(self.weights, self.asset_returns)
            self.assertEqual(result.ndim, 0)
            self.assertTrue(torch.isfinite(result))

    def test_negative_margin_fraction_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ReturnLoss(margin_fraction=-0.1)

    def test_training_factory_passes_configured_margin(self) -> None:
        loss = get_loss("creturn", benchmark_margin_fraction=0.2)
        self.assertEqual(loss.margin_fraction, 0.2)


if __name__ == "__main__":
    unittest.main()
