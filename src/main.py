#!/usr/bin/env python3
"""
Main entry point for MLP classification project.
Supports three modes: preprocess, train, and predict.
"""

import argparse
from pathlib import Path
from config import ConfigError, load_config, validate_config


def create_parser() -> argparse.ArgumentParser:
    """Create and return the argument parser."""
    parser = argparse.ArgumentParser(
        description="MLP Neural Network for Breast Cancer Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "mode",
        choices=["preprocess", "train", "predict"],
        help="Mode of operation",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to configuration file (default: config.json)",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset/data.csv",
        help="Path to raw dataset CSV file (default: dataset/data.csv)",
    )

    parser.add_argument(
        "--train-data",
        type=str,
        default="output/data/train_data.npz",
        help="Path to preprocessed training dataset (default: output/data/train_data.npz)",
    )

    parser.add_argument(
        "--val-data",
        type=str,
        default="output/data/val_data.npz",
        help="Path to preprocessed validation dataset (default: output/data/val_data.npz)",
    )

    parser.add_argument(
        "--model-dir",
        type=str,
        default="output/model",
        help="Directory to save/load model files (default: output/model)",
    )

    parser.add_argument(
        "--viz-dir",
        type=str,
        default="output/visualization",
        help="Directory to save visualization plots (default: output/visualization)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--input-path",
        type=str,
        dest="input_path",
        help="Path to input data for prediction mode",
    )

    parser.add_argument(
        "--output-path",
        type=str,
        dest="output_path",
        help="Path to save prediction output",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    parser.add_argument(
        "--layer",
        "--layers",
        dest="layers",
        nargs="+",
        type=int,
        help="Hidden layer sizes override for train mode (example: --layer 24 24 12)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Epoch count override for train mode",
    )
    parser.add_argument(
        "--batch-size",
        "--basch_size",
        dest="batch_size",
        type=int,
        help="Batch size override for train mode",
    )
    parser.add_argument(
        "--learning-rate",
        dest="learning_rate",
        type=float,
        help="Learning rate override for train mode",
    )
    parser.add_argument(
        "--loss",
        type=str,
        help="Loss override for train mode (categorical_crossentropy)",
    )
    parser.add_argument(
        "--lossCategoricalCrossentropy",
        dest="loss_cce_flag",
        action="store_true",
        help="Shortcut for --loss categorical_crossentropy",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        help="Optimizer override for train mode (sgd or adam)",
    )
    parser.add_argument(
        "--adam-beta1",
        dest="adam_beta1",
        type=float,
        help="Adam beta1 override for train mode",
    )
    parser.add_argument(
        "--adam-beta2",
        dest="adam_beta2",
        type=float,
        help="Adam beta2 override for train mode",
    )
    parser.add_argument(
        "--adam-epsilon",
        dest="adam_epsilon",
        type=float,
        help="Adam epsilon override for train mode",
    )

    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate mode-specific required arguments."""
    if args.mode == "predict" and not args.input_path:
        parser.error("--input-path is required when mode is 'predict'")

    if args.mode == "preprocess" and not Path(args.dataset).exists():
        parser.error(f"Dataset file not found: {args.dataset}")

    if args.mode == "train":
        if not Path(args.train_data).exists():
            parser.error(f"Training dataset file not found: {args.train_data}")
        if not Path(args.val_data).exists():
            parser.error(f"Validation dataset file not found: {args.val_data}")

    if args.mode == "predict" and args.input_path and not Path(args.input_path).exists():
        parser.error(f"Prediction input file not found: {args.input_path}")


def _normalize_loss_name(loss_value: str) -> str:
    normalized = loss_value.strip().lower().replace("-", "_")
    alias_map = {
        "categoricalcrossentropy": "categorical_crossentropy",
        "categorical_crossentropy": "categorical_crossentropy",
        "cce": "categorical_crossentropy",
    }
    if normalized not in alias_map:
        raise ConfigError(
            f"Unsupported loss '{loss_value}'. Supported: categorical_crossentropy"
        )
    return alias_map[normalized]


def _normalize_optimizer_name(optimizer_value: str) -> str:
    normalized = optimizer_value.strip().lower().replace("-", "_")
    alias_map = {
        "sgd": "sgd",
        "adam": "adam",
    }
    if normalized not in alias_map:
        raise ConfigError(
            f"Unsupported optimizer '{optimizer_value}'. Supported: sgd, adam"
        )
    return alias_map[normalized]


def apply_train_overrides(args: argparse.Namespace) -> None:
    if args.mode != "train":
        return

    train_cfg = args.config_data["training"]
    model_cfg = args.config_data["model"]

    if args.layers is not None:
        if any(layer <= 0 for layer in args.layers):
            raise ConfigError("--layer values must be positive integers")
        
        input_dim = model_cfg["layer_dims"][0]
        output_dim = model_cfg["layer_dims"][-1]
        model_cfg["layer_dims"] = [input_dim, *args.layers, output_dim]

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        train_cfg["learning_rate"] = args.learning_rate

    if args.loss_cce_flag:
        train_cfg["loss"] = "categorical_crossentropy"
    if args.loss is not None:
        train_cfg["loss"] = _normalize_loss_name(args.loss)
    if args.optimizer is not None:
        train_cfg["optimizer"] = _normalize_optimizer_name(args.optimizer)
    if args.adam_beta1 is not None:
        train_cfg["adam_beta1"] = args.adam_beta1
    if args.adam_beta2 is not None:
        train_cfg["adam_beta2"] = args.adam_beta2
    if args.adam_epsilon is not None:
        train_cfg["adam_epsilon"] = args.adam_epsilon


def main() -> None:
    parser = create_parser()
    args = parser.parse_args()
    validate_args(args, parser)

    try:
        args.config_data = load_config(args.config)
        apply_train_overrides(args)
        validate_config(args.config_data)
    except ConfigError as exc:
        parser.error(str(exc))

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.viz_dir).mkdir(parents=True, exist_ok=True)
    Path(args.train_data).parent.mkdir(parents=True, exist_ok=True)
    Path(args.val_data).parent.mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print(f"Mode: {args.mode}")
        print(f"Config: {args.config}")
        print(f"Dataset: {args.dataset}")
        print(f"Train data: {args.train_data}")
        print(f"Validation data: {args.val_data}")
        print(f"Model directory: {args.model_dir}")
        print(f"Visualization directory: {args.viz_dir}")
        print(f"Seed: {args.seed}")

    if args.mode == "preprocess":
        from data.preprocessor import preprocess_pipeline
        preprocess_pipeline(args)
        
    elif args.mode == "train":
        try:
            from trainer.trainer import train_model
        except ImportError as exc:
            raise RuntimeError(
                "Train mode is wired, but trainer module is missing. "
                "Implement src/trainer/trainer.py with train_model(args)."
            ) from exc
        train_model(args)
        
    elif args.mode == "predict":
        try:
            from predictor import predict
        except ImportError as exc:
            raise RuntimeError(
                "Predict mode is wired, but predictor module is missing. "
                "Implement src/predictor.py with predict(args)."
            ) from exc
        print("--------ARGS-----------")
        print(args)
        predict(args)


if __name__ == "__main__":
    main()
