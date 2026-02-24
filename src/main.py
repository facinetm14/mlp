#!/usr/bin/env python3
"""
Main entry point for MLP classification project.
Supports three modes: preprocess, train, and predict.
"""

import argparse
import sys
from pathlib import Path


def create_parser():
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
        default="data/train.csv",
        help="Path to preprocessed training dataset (default: data/train.csv)",
    )

    parser.add_argument(
        "--val-data",
        type=str,
        default="data/validation.csv",
        help="Path to preprocessed validation dataset (default: data/validation.csv)",
    )

    parser.add_argument(
        "--model-dir",
        type=str,
        default="model",
        help="Directory to save/load model files (default: model)",
    )

    parser.add_argument(
        "--viz-dir",
        type=str,
        default="visualization",
        help="Directory to save visualization plots (default: visualization)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Path to input data for prediction mode",
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Path to save prediction output",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    return parser


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Create necessary directories if they don't exist
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.viz_dir).mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print(f"Mode: {args.mode}")
        print(f"Config: {args.config}")
        print(f"Dataset: {args.dataset}")
        print(f"Train data: {args.train_data}")
        print(f"Validation data: {args.val_data}")
        print(f"Model directory: {args.model_dir}")
        print(f"Visualization directory: {args.viz_dir}")
        print(f"Seed: {args.seed}")

    # Mode routing
    if args.mode == "preprocess":
        from data.preprocessor import preprocess_pipeline
        preprocess_pipeline(args)
        
    elif args.mode == "train":
        print("[TRAIN MODE] Functionality coming in Phase 4")
        # from trainer import train_model
        # train_model(args)
        
    elif args.mode == "predict":
        print("[PREDICT MODE] Functionality coming in Phase 7")
        # from predictor import predict
        # predict(args)


if __name__ == "__main__":
    main()
