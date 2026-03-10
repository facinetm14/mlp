import csv
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.preprocessor import Preprocessor
from predictor import predict
from trainer.trainer import train_model

try:
    from test_utils import silence_output
except ModuleNotFoundError:
    from tests.test_utils import silence_output


class TestPredictor(unittest.TestCase):
    def _train_tmp_model(self, tmp: Path):
        out_data = tmp / "output" / "data"
        out_model = tmp / "output" / "model"
        out_viz = tmp / "output" / "visualization"

        preprocessor = Preprocessor(seed=42)
        with silence_output():
            result = preprocessor.preprocess(str(ROOT / "dataset" / "data.csv"), val_split=0.2)
            preprocessor.save_preprocessed_data(result, output_dir=str(out_data))

        with open(ROOT / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["training"]["epochs"] = 2
        cfg["training"]["print_every"] = 1
        cfg["training"]["early_stopping_patience"] = 0

        train_args = Namespace(
            config=str(ROOT / "config.json"),
            config_data=cfg,
            train_data=str(out_data / "train_data.npz"),
            val_data=str(out_data / "val_data.npz"),
            model_dir=str(out_model),
            viz_dir=str(out_viz),
            seed=42,
            verbose=False,
        )
        with silence_output():
            train_model(train_args)
        return out_data, out_model

    def _run_predict(self, out_data: Path, out_model: Path, rows):
        input_csv = out_data / "predict_input.csv"
        with open(input_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        output_csv = out_data / "predictions.csv"
        predict_args = Namespace(
            model_dir=str(out_model),
            input_path=str(input_csv),
            output_path=str(output_csv),
        )
        with silence_output():
            return predict(predict_args), output_csv

    def _assert_prediction_result(self, result_pred, expected_rows: int, output_csv: Path) -> None:
        class_ids = result_pred["class_ids"]
        probabilities = result_pred["probabilities"]
        self.assertEqual(probabilities.shape, (expected_rows, 2))
        self.assertTrue(np.logical_or(class_ids == 0, class_ids == 1).all())
        self.assertTrue((probabilities >= 0).all())
        self.assertTrue((probabilities <= 1).all())
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-7))
        self.assertTrue(output_csv.exists())

    def test_predict_outputs_valid_probs_and_classes_30_cols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data, out_model = self._train_tmp_model(tmp)

            val_data = np.load(out_data / "val_data.npz")
            X_val = val_data["X"][:10]
            rows = X_val.tolist()
            result_pred, output_csv = self._run_predict(out_data, out_model, rows)
            self._assert_prediction_result(result_pred, 10, output_csv)

    def test_predict_supports_31_cols_with_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data, out_model = self._train_tmp_model(tmp)

            val_data = np.load(out_data / "val_data.npz")
            X_val = val_data["X"][:10]
            rows = [[1000 + i] + row.tolist() for i, row in enumerate(X_val)]
            result_pred, output_csv = self._run_predict(out_data, out_model, rows)
            self._assert_prediction_result(result_pred, 10, output_csv)

    def test_predict_rejects_32_cols_with_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data, out_model = self._train_tmp_model(tmp)

            val_data = np.load(out_data / "val_data.npz")
            X_val = val_data["X"][:10]
            y_val = val_data["y"][:10]
            rows = [
                [1000 + i, "M" if int(y) == 1 else "B"] + row.tolist()
                for i, (row, y) in enumerate(zip(X_val, y_val))
            ]
            input_csv = out_data / "predict_input_32.csv"
            with open(input_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(rows)

            args = Namespace(
                model_dir=str(out_model),
                input_path=str(input_csv),
                output_path=str(out_data / "predictions_32.csv"),
            )
            with self.assertRaisesRegex(ValueError, "30 feature columns, or 31 columns"):
                with silence_output():
                    predict(args)

    def test_predict_skips_header_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data, out_model = self._train_tmp_model(tmp)

            val_data = np.load(out_data / "val_data.npz")
            X_val = val_data["X"][:10]
            header = [f"f{i}" for i in range(30)]
            rows = [header] + X_val.tolist()
            result_pred, output_csv = self._run_predict(out_data, out_model, rows)
            self._assert_prediction_result(result_pred, 10, output_csv)

    def test_predict_rejects_malformed_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data, out_model = self._train_tmp_model(tmp)

            val_data = np.load(out_data / "val_data.npz")
            X_val = val_data["X"][:5]
            rows = X_val.tolist()
            rows.append(["bad", "row"])  # malformed

            input_csv = out_data / "predict_bad.csv"
            with open(input_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(rows)

            args = Namespace(
                model_dir=str(out_model),
                input_path=str(input_csv),
                output_path=str(out_data / "predictions_bad.csv"),
            )
            with self.assertRaisesRegex(ValueError, "row"):
                with silence_output():
                    predict(args)


if __name__ == "__main__":
    unittest.main()
