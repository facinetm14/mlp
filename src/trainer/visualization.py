"""
Training curve visualization utilities.
"""

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt


def _save_line_plot(
    train_values: list[float],
    val_values: list[float],
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    epochs = range(1, len(train_values) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train_values, label=f"Train {ylabel}", linewidth=2)
    plt.plot(epochs, val_values, label=f"Validation {ylabel}", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_training_curves(history: Dict[str, list[float]], output_dir: str) -> Dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    loss_curve_path = output_path / "loss_curve.png"
    accuracy_curve_path = output_path / "accuracy_curve.png"

    _save_line_plot(
        train_values=history["train_loss"],
        val_values=history["val_loss"],
        ylabel="Loss",
        title="Training vs Validation Loss",
        output_path=loss_curve_path,
    )

    _save_line_plot(
        train_values=history["train_accuracy"],
        val_values=history["val_accuracy"],
        ylabel="Accuracy (%)",
        title="Training vs Validation Accuracy",
        output_path=accuracy_curve_path,
    )

    return {
        "loss_curve": str(loss_curve_path),
        "accuracy_curve": str(accuracy_curve_path),
    }
