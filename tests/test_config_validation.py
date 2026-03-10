import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import ConfigError, validate_config


class TestConfigValidation(unittest.TestCase):
    def _base_config(self) -> dict:
        with open(ROOT / "config.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def test_optimizer_and_adam_params_valid(self) -> None:
        cfg = self._base_config()
        cfg["training"]["optimizer"] = "adam"
        cfg["training"]["adam_beta1"] = 0.9
        cfg["training"]["adam_beta2"] = 0.999
        cfg["training"]["adam_epsilon"] = 1e-8
        validate_config(cfg)

    def test_optimizer_defaults_to_sgd_when_missing(self) -> None:
        cfg = self._base_config()
        cfg_no_opt = deepcopy(cfg)
        cfg_no_opt["training"].pop("optimizer", None)
        validate_config(cfg_no_opt)

    def test_rejects_invalid_optimizer(self) -> None:
        cfg = self._base_config()
        cfg["training"]["optimizer"] = "rmsprop"
        with self.assertRaisesRegex(ConfigError, "training.optimizer"):
            validate_config(cfg)

    def test_rejects_invalid_adam_hyperparameters(self) -> None:
        cfg = self._base_config()
        cfg["training"]["optimizer"] = "adam"

        cfg_bad_beta1 = deepcopy(cfg)
        cfg_bad_beta1["training"]["adam_beta1"] = 1.0
        with self.assertRaisesRegex(ConfigError, "adam_beta1"):
            validate_config(cfg_bad_beta1)

        cfg_bad_beta2 = deepcopy(cfg)
        cfg_bad_beta2["training"]["adam_beta2"] = 0.0
        with self.assertRaisesRegex(ConfigError, "adam_beta2"):
            validate_config(cfg_bad_beta2)

        cfg_bad_eps = deepcopy(cfg)
        cfg_bad_eps["training"]["adam_epsilon"] = 0.0
        with self.assertRaisesRegex(ConfigError, "adam_epsilon"):
            validate_config(cfg_bad_eps)


if __name__ == "__main__":
    unittest.main()
