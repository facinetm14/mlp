import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestCLIIntegration(unittest.TestCase):
    def test_cli_preprocess_train_predict_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data = tmp / "output" / "data"
            out_model = tmp / "output" / "model"
            out_viz = tmp / "output" / "visualization"
            pred_input = out_data / "predict_input.csv"
            pred_output = out_data / "predictions.csv"

            python_cmd = [sys.executable, str(ROOT / "src" / "main.py")]

            preprocess_cmd = [
                *python_cmd,
                "preprocess",
                "--config",
                str(ROOT / "config.json"),
                "--dataset",
                str(ROOT / "dataset" / "data.csv"),
                "--train-data",
                str(out_data / "train_data.npz"),
                "--val-data",
                str(out_data / "val_data.npz"),
                "--model-dir",
                str(out_model),
                "--viz-dir",
                str(out_viz),
                "--seed",
                "42",
            ]
            p1 = subprocess.run(preprocess_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, msg=p1.stderr or p1.stdout)

            self.assertTrue((out_data / "train_data.npz").exists())
            self.assertTrue((out_data / "val_data.npz").exists())
            self.assertTrue((out_data / "normalization_stats.json").exists())

            train_cmd = [
                *python_cmd,
                "train",
                "--config",
                str(ROOT / "config.json"),
                "--train-data",
                str(out_data / "train_data.npz"),
                "--val-data",
                str(out_data / "val_data.npz"),
                "--model-dir",
                str(out_model),
                "--viz-dir",
                str(out_viz),
                "--epochs",
                "2",
                "--batch-size",
                "8",
                "--learning-rate",
                "0.003",
                "--optimizer",
                "adam",
                "--adam-beta1",
                "0.9",
                "--adam-beta2",
                "0.999",
                "--adam-epsilon",
                "1e-8",
            ]
            p2 = subprocess.run(train_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p2.returncode, 0, msg=p2.stderr or p2.stdout)

            self.assertTrue((out_model / "model_weights.npz").exists())
            self.assertTrue((out_model / "model_meta.json").exists())
            self.assertTrue((out_model / "training_history.json").exists())

            # Build a tiny normalized input CSV from val data for predict mode.
            import numpy as np

            val_npz = np.load(out_data / "val_data.npz")
            X_val = val_npz["X"][:5]
            with open(pred_input, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(X_val.tolist())

            predict_cmd = [
                *python_cmd,
                "predict",
                "--config",
                str(ROOT / "config.json"),
                "--model-dir",
                str(out_model),
                "--input-path",
                str(pred_input),
                "--output-path",
                str(pred_output),
            ]
            p3 = subprocess.run(predict_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p3.returncode, 0, msg=p3.stderr or p3.stdout)
            self.assertTrue(pred_output.exists())

    def test_cli_train_fails_when_dataset_paths_missing(self) -> None:
        python_cmd = [sys.executable, str(ROOT / "src" / "main.py")]
        train_cmd = [
            *python_cmd,
            "train",
            "--config",
            str(ROOT / "config.json"),
            "--train-data",
            str(ROOT / "output" / "data" / "missing_train_data.npz"),
            "--val-data",
            str(ROOT / "output" / "data" / "missing_val_data.npz"),
        ]
        proc = subprocess.run(train_cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Training dataset file not found", proc.stderr)

    def test_cli_train_fails_when_optimizer_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data = tmp / "output" / "data"
            out_model = tmp / "output" / "model"
            out_viz = tmp / "output" / "visualization"
            python_cmd = [sys.executable, str(ROOT / "src" / "main.py")]

            preprocess_cmd = [
                *python_cmd,
                "preprocess",
                "--config",
                str(ROOT / "config.json"),
                "--dataset",
                str(ROOT / "dataset" / "data.csv"),
                "--train-data",
                str(out_data / "train_data.npz"),
                "--val-data",
                str(out_data / "val_data.npz"),
                "--model-dir",
                str(out_model),
                "--viz-dir",
                str(out_viz),
            ]
            p1 = subprocess.run(preprocess_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, msg=p1.stderr or p1.stdout)

            train_cmd = [
                *python_cmd,
                "train",
                "--config",
                str(ROOT / "config.json"),
                "--train-data",
                str(out_data / "train_data.npz"),
                "--val-data",
                str(out_data / "val_data.npz"),
                "--model-dir",
                str(out_model),
                "--viz-dir",
                str(out_viz),
                "--optimizer",
                "invalid_opt",
            ]
            proc = subprocess.run(train_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Unsupported optimizer", proc.stderr)

    def test_cli_preprocess_fails_when_dataset_missing(self) -> None:
        python_cmd = [sys.executable, str(ROOT / "src" / "main.py")]
        preprocess_cmd = [
            *python_cmd,
            "preprocess",
            "--config",
            str(ROOT / "config.json"),
            "--dataset",
            str(ROOT / "dataset" / "missing_data.csv"),
        ]
        proc = subprocess.run(preprocess_cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Dataset file not found", proc.stderr)

    def test_cli_predict_fails_when_input_missing(self) -> None:
        python_cmd = [sys.executable, str(ROOT / "src" / "main.py")]
        predict_cmd = [
            *python_cmd,
            "predict",
            "--config",
            str(ROOT / "config.json"),
            "--model-dir",
            str(ROOT / "output" / "model"),
            "--input-path",
            str(ROOT / "output" / "data" / "missing_predict_input.csv"),
        ]
        proc = subprocess.run(predict_cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Prediction input file not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
