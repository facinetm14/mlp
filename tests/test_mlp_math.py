import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mlp.mlp import MLP

try:
    from test_utils import silence_output
except ModuleNotFoundError:
    from tests.test_utils import silence_output


class TestMLPMath(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self) -> None:
        np.random.seed(0)
        with silence_output():
            model = MLP([30, 16, 8, 2], seed=42)
        X = np.random.randn(10, 30)
        proba, _ = model.forward_propagation(X)
        row_sums = proba.sum(axis=1)
        self.assertTrue(np.allclose(row_sums, np.ones_like(row_sums), atol=1e-7))

    def test_backprop_gradient_shapes(self) -> None:
        np.random.seed(0)
        with silence_output():
            model = MLP([30, 16, 8, 2], seed=42)
        X = np.random.randn(12, 30)
        y = np.random.randint(0, 2, size=(12,))
        model.forward_propagation(X)
        grads = model.backward_propagation(y)

        self.assertEqual(grads["dW1"].shape, model.weights[1].shape)
        self.assertEqual(grads["dW2"].shape, model.weights[2].shape)
        self.assertEqual(grads["dW3"].shape, model.weights[3].shape)
        self.assertEqual(grads["db1"].shape, model.biases[1].shape)
        self.assertEqual(grads["db2"].shape, model.biases[2].shape)
        self.assertEqual(grads["db3"].shape, model.biases[3].shape)

    def test_train_step_reduces_loss(self) -> None:
        np.random.seed(0)
        with silence_output():
            model = MLP([30, 16, 8, 2], seed=42)
        X = np.random.randn(32, 30)
        y = np.random.randint(0, 2, size=(32,))

        p0, _ = model.forward_propagation(X)
        loss0 = model.compute_loss(p0, y)
        for _ in range(30):
            model.train_step(X, y, learning_rate=0.05)
        p1, _ = model.forward_propagation(X)
        loss1 = model.compute_loss(p1, y)

        self.assertLess(loss1, loss0)


if __name__ == "__main__":
    unittest.main()
