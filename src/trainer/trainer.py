"""
Training loop utilities for the MLP classifier.
"""

from pathlib import Path
from typing import Dict, Iterator, Protocol, TypedDict, cast, Tuple

import numpy as np

try:
    from mlp.mlp import MLP
    from mlp.io import save_model, save_training_history
    from trainer.visualization import save_training_curves
except ImportError:  # Allows direct package import style: from src.trainer import train_model
    from src.mlp.mlp import MLP
    from src.mlp.io import save_model, save_training_history
    from src.trainer.visualization import save_training_curves


class TrainingHistory(TypedDict):
    train_loss: list[float]
    val_loss: list[float]
    train_accuracy: list[float]
    val_accuracy: list[float]


class TrainResult(TypedDict):
    model: MLP
    history: TrainingHistory
    best_epoch: int
    best_val_loss: float
    curve_paths: Dict[str, str]


class ConfigData(TypedDict):
    model: Dict[str, object]
    training: Dict[str, object]
    data: Dict[str, object]


class TrainArgs(Protocol):
    config: str
    config_data: ConfigData
    train_data: str
    val_data: str
    model_dir: str
    viz_dir: str
    seed: int
    verbose: bool


def _load_npz_dataset(path: str) -> Tuple[np.ndarray, np.ndarray]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    data = np.load(dataset_path)
    if "X" not in data or "y" not in data:
        raise ValueError(f"Dataset '{dataset_path}' must contain 'X' and 'y' arrays")

    X = data["X"]
    y = data["y"].astype(int)
    return X, y


def _iter_minibatches(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    n_samples = X.shape[0]
    indices = np.arange(n_samples)

    if shuffle:
        rng.shuffle(indices)

    for start in range(0, n_samples, batch_size):
        end = start + batch_size
        batch_idx = indices[start:end]
        yield X[batch_idx], y[batch_idx]


def _evaluate(model: MLP, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    predictions = model.predict_proba(X)
    metrics = model.compute_metrics(predictions, y)
    return {
        "loss": float(metrics["loss"]),
        "accuracy": float(metrics["accuracy"]),
    }


def _save_checkpoint(
    model: MLP,
    model_dir: Path,
    args: TrainArgs,
    history: TrainingHistory,
    best_epoch: int,
    best_val_loss: float,
) -> None:
    stats_path = Path(args.train_data).with_name("normalization_stats.json")
    metadata = {
        "layer_dims": model.layer_dims,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "optimizer": str(args.config_data["training"].get("optimizer", "sgd")),
        "train_data_path": args.train_data,
        "val_data_path": args.val_data,
        "config_path": args.config,
        "normalization_stats_path": str(stats_path) if stats_path.exists() else None,
    }
    save_model(model, metadata, model_dir)
    save_training_history(history, model_dir)


def train_model(args: TrainArgs) -> TrainResult:
    """
    Train the MLP model from preprocessed NPZ datasets.
    """
    cfg = args.config_data
    model_cfg = cast(Dict[str, object], cfg["model"])
    train_cfg = cast(Dict[str, object], cfg["training"])

    X_train, y_train = _load_npz_dataset(args.train_data)
    X_val, y_val = _load_npz_dataset(args.val_data)

    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError("X arrays must be 2D")
    if y_train.ndim != 1 or y_val.ndim != 1:
        raise ValueError("y arrays must be 1D")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training feature/label counts do not match")
    if X_val.shape[0] != y_val.shape[0]:
        raise ValueError("Validation feature/label counts do not match")

    layer_dims = cast(list[int], model_cfg["layer_dims"])
    n_features = X_train.shape[1]
    n_classes = int(max(np.max(y_train), np.max(y_val)) + 1)

    if layer_dims[0] != n_features:
        raise ValueError(
            f"Config input dimension mismatch: layer_dims[0]={layer_dims[0]} but data has {n_features} features"
        )
    if layer_dims[-1] != n_classes:
        raise ValueError(
            f"Config output dimension mismatch: layer_dims[-1]={layer_dims[-1]} but labels imply {n_classes} classes"
        )

    model = MLP(layer_dims=layer_dims, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    epochs = int(train_cfg["epochs"])
    learning_rate = float(train_cfg["learning_rate"])
    batch_size = int(train_cfg["batch_size"])
    loss_name = str(train_cfg["loss"]).strip().lower().replace("-", "_")
    optimizer_name = str(train_cfg.get("optimizer", "sgd")).strip().lower().replace("-", "_")
    adam_beta1 = float(train_cfg.get("adam_beta1", 0.9))
    adam_beta2 = float(train_cfg.get("adam_beta2", 0.999))
    adam_epsilon = float(train_cfg.get("adam_epsilon", 1e-8))
    shuffle = bool(train_cfg["shuffle"])
    print_every = int(train_cfg["print_every"])
    early_stopping_patience = int(train_cfg["early_stopping_patience"])
    min_delta = float(train_cfg["min_delta"])

    if loss_name not in {"categorical_crossentropy", "categoricalcrossentropy", "cce"}:
        raise ValueError(
            f"Unsupported training loss '{train_cfg['loss']}'. Only categorical_crossentropy is implemented."
        )
    if optimizer_name not in {"sgd", "adam"}:
        raise ValueError(
            f"Unsupported optimizer '{train_cfg.get('optimizer')}'. Supported: sgd, adam."
        )

    history: TrainingHistory = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        for X_batch, y_batch in _iter_minibatches(X_train, y_train, batch_size, shuffle, rng):
            model.train_step(
                X_batch,
                y_batch,
                learning_rate,
                optimizer=optimizer_name,
                adam_beta1=adam_beta1,
                adam_beta2=adam_beta2,
                adam_epsilon=adam_epsilon,
            )

        train_metrics = _evaluate(model, X_train, y_train)
        val_metrics = _evaluate(model, X_val, y_val)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        if args.verbose or epoch == 1 or epoch % print_every == 0:
            print(
                f"Epoch {epoch:04d}/{epochs} | "
                f"train_loss={train_metrics['loss']:.6f} val_loss={val_metrics['loss']:.6f} | "
                f"train_acc={train_metrics['accuracy']:.2f}% val_acc={val_metrics['accuracy']:.2f}% | "
                f"optimizer={optimizer_name}"
            )

        if val_metrics["loss"] < (best_val_loss - min_delta):
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(model, Path(args.model_dir), args, history, best_epoch, best_val_loss)
        else:
            epochs_without_improvement += 1

        if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
            print(
                f"[EARLY STOP] No validation loss improvement for {early_stopping_patience} epochs "
                f"(best at epoch {best_epoch})"
            )
            break

    if best_epoch == 0:
        best_epoch = len(history["val_loss"])
        best_val_loss = history["val_loss"][-1]
        _save_checkpoint(model, Path(args.model_dir), args, history, best_epoch, best_val_loss)

    percent = 100.0
    best_train_loss = history["train_loss"][best_epoch - 1]
    best_train_accuracy = history["train_accuracy"][best_epoch - 1] / percent
    best_val_accuracy = history["val_accuracy"][best_epoch - 1] / percent

    print(
        f"[TRAIN COMPLETE] best_epoch={best_epoch}, "
        f"best_train_loss={best_train_loss:.6f}, best_train_acc={best_train_accuracy:.6f}, "
        f"best_val_loss={best_val_loss:.6f}, best_val_acc={best_val_accuracy:.6f}, "
        f"artifacts={Path(args.model_dir)}"
    )

    curve_paths = save_training_curves(history, args.viz_dir)
    print(
        f"[PLOTS SAVED] loss={curve_paths['loss_curve']} | "
        f"accuracy={curve_paths['accuracy_curve']}"
    )

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "curve_paths": curve_paths,
    }
