import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.preprocessor import Preprocessor
from trainer.trainer import train_model

try:
    from test_utils import silence_output
except ModuleNotFoundError:
    from tests.test_utils import silence_output


class TestTrainerSmoke(unittest.TestCase):
    def test_train_smoke_creates_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data = tmp / "output" / "data"
            out_model = tmp / "output" / "model"
            out_viz = tmp / "output" / "visualization"

            preprocessor = Preprocessor(seed=42)
            with silence_output():
                result = preprocessor.preprocess(str(ROOT / "dataset" / "data.csv"), val_split=0.2)
                preprocessor.save_preprocessed_data(result, output_dir=str(out_data))

            with open(ROOT / "config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["training"]["epochs"] = 3
            cfg["training"]["print_every"] = 1
            cfg["training"]["early_stopping_patience"] = 0

            args = Namespace(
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
                result_train = train_model(args)
            self.assertEqual(len(result_train["history"]["train_loss"]), 3)

            self.assertTrue((out_model / "model_weights.npz").exists())
            self.assertTrue((out_model / "model_meta.json").exists())
            self.assertTrue((out_model / "training_history.json").exists())
            self.assertTrue((out_viz / "loss_curve.png").exists())
            self.assertTrue((out_viz / "accuracy_curve.png").exists())

    def test_train_smoke_with_adam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_data = tmp / "output" / "data"
            out_model = tmp / "output" / "model"
            out_viz = tmp / "output" / "visualization"

            preprocessor = Preprocessor(seed=42)
            with silence_output():
                result = preprocessor.preprocess(str(ROOT / "dataset" / "data.csv"), val_split=0.2)
                preprocessor.save_preprocessed_data(result, output_dir=str(out_data))

            with open(ROOT / "config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["training"]["optimizer"] = "adam"
            cfg["training"]["epochs"] = 2
            cfg["training"]["print_every"] = 1
            cfg["training"]["early_stopping_patience"] = 0

            args = Namespace(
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
                result_train = train_model(args)
            self.assertEqual(len(result_train["history"]["train_loss"]), 2)
            self.assertTrue((out_model / "model_weights.npz").exists())


if __name__ == "__main__":
    unittest.main()
