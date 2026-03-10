
from pathlib import Path
import json
from typing import Any, Dict, Tuple

try:
    from mlp.mlp import MLP
except ImportError:  # Allows direct package import style: from src.mlp.io import ...
    from src.mlp.mlp import MLP


def save_model(model: MLP, metadata: Dict[str, Any], model_dir: str | Path) -> Dict[str, str]:
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = out_dir / "model_weights.npz"
    meta_path = out_dir / "model_meta.json"

    params = model.get_parameters_dict()
    if not params:
        raise ValueError("Model has no parameters to save")

    import numpy as np

    np.savez_compressed(weights_path, **params)
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {
        "weights_path": str(weights_path),
        "meta_path": str(meta_path),
    }


def load_model(model_dir: str | Path) -> Tuple[MLP, Dict[str, Any]]:
    in_dir = Path(model_dir)
    weights_path = in_dir / "model_weights.npz"
    meta_path = in_dir / "model_meta.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    with open(meta_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if "layer_dims" not in metadata:
        raise ValueError("Metadata missing required key: layer_dims")

    model = MLP(layer_dims=metadata["layer_dims"], seed=int(metadata.get("seed", 42)))

    import numpy as np

    params_data = np.load(weights_path)
    params = {key: params_data[key] for key in params_data.files}
    model.set_parameters_dict(params)

    return model, metadata


def save_training_history(history: Dict[str, list[float]], model_dir: str | Path) -> str:
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "training_history.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    return str(history_path)


def load_training_history(model_dir: str | Path) -> Dict[str, list[float]]:
    history_path = Path(model_dir) / "training_history.json"
    if not history_path.exists():
        raise FileNotFoundError(f"Training history file not found: {history_path}")

    with open(history_path, "r", encoding="utf-8") as file:
        return json.load(file)
