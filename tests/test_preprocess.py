import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.preprocessor import Preprocessor
from data.data_utils import load_csv

try:
    from test_utils import silence_output
except ModuleNotFoundError:
    from tests.test_utils import silence_output


class TestPreprocess(unittest.TestCase):
    def test_loader_does_not_drop_first_row(self) -> None:
        data, _ = load_csv(str(ROOT / "dataset" / "data.csv"))
        self.assertEqual(data.shape, (569, 32))
        self.assertEqual(data[0, 0], "842302")
        self.assertEqual(data[0, 1], "M")

    def test_preprocess_shapes_and_mapping(self) -> None:
        preprocessor = Preprocessor(seed=42)
        with silence_output():
            result = preprocessor.preprocess(str(ROOT / "dataset" / "data.csv"), val_split=0.2)

        self.assertEqual(result["X_train"].shape, (455, 30))
        self.assertEqual(result["X_val"].shape, (114, 30))
        self.assertEqual(result["y_train"].shape, (455,))
        self.assertEqual(result["y_val"].shape, (114,))

        self.assertEqual(result["n_features"], 30)
        self.assertEqual(result["n_classes"], 2)
        self.assertEqual(result["label_mapping"], {"B": 0, "M": 1})
        self.assertTrue((result["feature_std"] > 0).all())


if __name__ == "__main__":
    unittest.main()
