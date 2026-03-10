import json
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when config content is missing or invalid."""


def _ensure_keys(obj: dict[str, Any], keys: list[str], where: str) -> None:
    missing = [key for key in keys if key not in obj]
    if missing:
        raise ConfigError(f"Missing key(s) in {where}: {', '.join(missing)}")


def _require_type(value: Any, expected_type: Any, path: str) -> None:
    if not isinstance(value, expected_type):
        exp = (
            ", ".join(t.__name__ for t in expected_type)
            if isinstance(expected_type, tuple)
            else expected_type.__name__
        )
        raise ConfigError(f"'{path}' must be of type {exp}")


def validate_config(config: dict[str, Any]) -> None:
    _require_type(config, dict, "root")
    _ensure_keys(config, ["model", "training", "data"], "root")

    model = config["model"]
    training = config["training"]
    data = config["data"]

    _require_type(model, dict, "model")
    _require_type(training, dict, "training")
    _require_type(data, dict, "data")

    _ensure_keys(model, ["layer_dims"], "model")
    _ensure_keys(
        training,
        [
            "epochs",
            "learning_rate",
            "batch_size",
            "loss",
            "shuffle",
            "print_every",
            "early_stopping_patience",
            "min_delta",
        ],
        "training",
    )
    _ensure_keys(data, ["val_split"], "data")

    layer_dims = model["layer_dims"]
    _require_type(layer_dims, list, "model.layer_dims")
    if len(layer_dims) < 4:
        raise ConfigError("model.layer_dims must include input, 2 hidden layers, and output")
    if not all(isinstance(dim, int) for dim in layer_dims):
        raise ConfigError("model.layer_dims must contain only integers")
    if not all(dim > 0 for dim in layer_dims):
        raise ConfigError("model.layer_dims must contain only positive integers")

    epochs = training["epochs"]
    learning_rate = training["learning_rate"]
    batch_size = training["batch_size"]
    loss = training["loss"]
    shuffle = training["shuffle"]
    print_every = training["print_every"]
    early_stopping_patience = training["early_stopping_patience"]
    min_delta = training["min_delta"]
    optimizer = training.get("optimizer", "sgd")
    adam_beta1 = training.get("adam_beta1", 0.9)
    adam_beta2 = training.get("adam_beta2", 0.999)
    adam_epsilon = training.get("adam_epsilon", 1e-8)

    _require_type(epochs, int, "training.epochs")
    _require_type(learning_rate, (int, float), "training.learning_rate")
    _require_type(batch_size, int, "training.batch_size")
    _require_type(loss, str, "training.loss")
    _require_type(shuffle, bool, "training.shuffle")
    _require_type(print_every, int, "training.print_every")
    _require_type(early_stopping_patience, int, "training.early_stopping_patience")
    _require_type(min_delta, (int, float), "training.min_delta")
    _require_type(optimizer, str, "training.optimizer")
    _require_type(adam_beta1, (int, float), "training.adam_beta1")
    _require_type(adam_beta2, (int, float), "training.adam_beta2")
    _require_type(adam_epsilon, (int, float), "training.adam_epsilon")

    if epochs <= 0:
        raise ConfigError("training.epochs must be > 0")
    if learning_rate <= 0:
        raise ConfigError("training.learning_rate must be > 0")
    if batch_size <= 0:
        raise ConfigError("training.batch_size must be > 0")
    normalized_loss = loss.strip().lower().replace("-", "_")
    if normalized_loss not in {"categorical_crossentropy", "categoricalcrossentropy", "cce"}:
        raise ConfigError(
            "training.loss must be categorical_crossentropy (aliases: categoricalcrossentropy, cce)"
        )
    if print_every <= 0:
        raise ConfigError("training.print_every must be > 0")
    if early_stopping_patience < 0:
        raise ConfigError("training.early_stopping_patience must be >= 0")
    if min_delta < 0:
        raise ConfigError("training.min_delta must be >= 0")
    normalized_optimizer = optimizer.strip().lower().replace("-", "_")
    if normalized_optimizer not in {"sgd", "adam"}:
        raise ConfigError("training.optimizer must be one of: sgd, adam")
    if not (0 < float(adam_beta1) < 1):
        raise ConfigError("training.adam_beta1 must satisfy 0 < adam_beta1 < 1")
    if not (0 < float(adam_beta2) < 1):
        raise ConfigError("training.adam_beta2 must satisfy 0 < adam_beta2 < 1")
    if float(adam_epsilon) <= 0:
        raise ConfigError("training.adam_epsilon must be > 0")

    val_split = data["val_split"]
    _require_type(val_split, (int, float), "data.val_split")
    if not (0 < val_split < 1):
        raise ConfigError("data.val_split must be between 0 and 1 (exclusive)")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config file '{config_path}': {exc}") from exc

    validate_config(config)
    return config
