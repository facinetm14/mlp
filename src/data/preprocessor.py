"""
Preprocessing pipeline for MLP breast cancer dataset.
Handles normalization, label encoding, and train/validation split.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Dict, TypedDict, Optional, Protocol, cast
import json
from .data_utils import load_csv, examine_dataset

# X stands for features, y stands for labels
class SplittedDataSet(TypedDict):
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


class PreprocessResult(TypedDict):
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    label_mapping: Dict[str, int]
    label_inv_mapping: Dict[int, str]
    n_features: int
    n_classes: int


class ConfigData(TypedDict):
    model: Dict[str, object]
    training: Dict[str, object]
    data: Dict[str, object]


class PreprocessArgs(Protocol):
    dataset: str
    seed: int
    config_data: ConfigData
    train_data: str
    val_data: str


class Preprocessor:
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
        
        self.feature_mean = None
        self.feature_std = None
        self.label_mapping = None
        self.label_inv_mapping = None
    
    def encode_labels(self, unique_labels: list[str], labels: np.ndarray) -> np.ndarray:
        """
        Encode categorical labels (M/B) to numeric values (0/1).
        """
        
        self.label_mapping = {label: idx for idx, label in enumerate(sorted(unique_labels))}
        self.label_inv_mapping = {idx: label for label, idx in self.label_mapping.items()}
        
        encoded = np.array([self.label_mapping[label] for label in labels])
        
        return encoded
    
    def normalize_features(self, features: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize features using standardization (z-score normalization).
        Formula: X_normalized = (x - mean) / std
        """
        if fit:
            self.feature_mean = np.mean(features, axis=0)
            self.feature_std = np.std(features, axis=0)

            # Avoid division by zero
            self.feature_std[self.feature_std == 0] = 1.0
        
        normalized = (features - self.feature_mean) / self.feature_std
        return normalized
    
    def split_data_into_train_and_validation(self, features: np.ndarray, labels: np.ndarray, 
                       val_split: float = 0.2) -> SplittedDataSet:
        n_samples = features.shape[0]
        n_train = int(n_samples * (1 - val_split))
        
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        X_train, X_val = features[train_indices], features[val_indices]
        y_train, y_val = labels[train_indices], labels[val_indices]
        
        print(f"[INFO] Train/Val split: {len(train_indices)} train, {len(val_indices)} val")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'y_train': y_train,
            'y_val': y_val
        }
    
    def preprocess(self, dataset_path: str, val_split: float = 0.2) -> PreprocessResult:
        """
        Full preprocessing pipeline: load → encode → normalize → split.
        """
        print("\n" + "="*60)
        print("PREPROCESSING PIPELINE")
        print("="*60)
        
        print("\n[STEP 1] Loading data...")
        data, header = load_csv(dataset_path)
        
        print("\n[STEP 2] Examining dataset...")
        metadata = examine_dataset(data, header, verbose=True)
        
        print("\n[STEP 3] Extracting features and labels...")
        features = metadata['features']
        labels = metadata['labels']
        unique_labels = metadata['unique_labels']
        
        print("\n[STEP 4] Encoding labels...")
        encoded_labels = self.encode_labels(unique_labels, labels)
        
        print("\n[STEP 5] Normalizing features...")
        normalized_features = self.normalize_features(features, fit=True)
        
        print("\n[STEP 6] Splitting into train/validation sets...")
        split_result = self.split_data_into_train_and_validation(
            normalized_features, encoded_labels, val_split=val_split
        )
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60 + "\n")
        
        result: PreprocessResult = {
            'X_train': split_result['X_train'],
            'X_val': split_result['X_val'],
            'y_train': split_result['y_train'],
            'y_val': split_result['y_val'],
            'feature_mean': self.feature_mean,
            'feature_std': self.feature_std,
            'label_mapping': self.label_mapping,
            'label_inv_mapping': self.label_inv_mapping,
            'n_features': split_result['X_train'].shape[1],
            'n_classes': len(unique_labels),
        }
        
        return result
    
    def save_preprocessed_data(
        self,
        result: PreprocessResult,
        output_dir: str = ".",
        train_path: Optional[str] = None,
        val_path: Optional[str] = None,
        stats_path: Optional[str] = None,
    ) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        train_file = Path(train_path) if train_path else output_dir / "train_data.npz"
        val_file = Path(val_path) if val_path else output_dir / "val_data.npz"
        stats_file = Path(stats_path) if stats_path else output_dir / "normalization_stats.json"

        train_file.parent.mkdir(parents=True, exist_ok=True)
        val_file.parent.mkdir(parents=True, exist_ok=True)
        stats_file.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            train_file,
            X=result['X_train'],
            y=result['y_train']
        )
        print(f"[INFO] Saved training data to {train_file}")
        
        np.savez_compressed(
            val_file,
            X=result['X_val'],
            y=result['y_val']
        )
        print(f"[INFO] Saved validation data to {val_file}")
        
        norm_stats = {
            'feature_mean': result['feature_mean'].tolist(),
            'feature_std': result['feature_std'].tolist(),
            'label_mapping': result['label_mapping'],
            'label_inv_mapping': {str(k): v for k, v in result['label_inv_mapping'].items()},
            'n_features': result['n_features'],
            'n_classes': result['n_classes'],
        }
        
        with open(stats_file, 'w') as f:
            json.dump(norm_stats, f, indent=2)
        print(f"[INFO] Saved normalization stats to {stats_file}")
    
    def load_preprocessed_data(
        self,
        train_path: str,
        val_path: str,
        stats_path: str,
    ) -> PreprocessResult:
        train_data = np.load(train_path)
        X_train, y_train = train_data['X'], train_data['y']
        
        val_data = np.load(val_path)
        X_val, y_val = val_data['X'], val_data['y']
        
        with open(stats_path, 'r') as f:
            stats = json.load(f)
        
        label_inv_mapping = {int(k): v for k, v in stats['label_inv_mapping'].items()}
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'y_train': y_train,
            'y_val': y_val,
            'feature_mean': np.array(stats['feature_mean']),
            'feature_std': np.array(stats['feature_std']),
            'label_mapping': stats['label_mapping'],
            'label_inv_mapping': label_inv_mapping,
            'n_features': stats['n_features'],
            'n_classes': stats['n_classes'],
        }


def preprocess_pipeline(args: PreprocessArgs) -> None:
    preprocessor = Preprocessor(seed=args.seed)
    
    data_cfg = cast(Dict[str, object], args.config_data["data"])
    val_split = float(data_cfg["val_split"])
    result = preprocessor.preprocess(args.dataset, val_split=val_split)
    
    output_dir = str(Path(args.train_data).parent)
    preprocessor.save_preprocessed_data(
        result,
        output_dir=output_dir,
        train_path=args.train_data,
        val_path=args.val_data,
        stats_path=str(Path(args.train_data).with_name("normalization_stats.json")),
    )
    
    print("\n✓ Preprocessing complete! Data ready for training.")
    print(f"  - Training samples: {result['X_train'].shape[0]}")
    print(f"  - Validation samples: {result['X_val'].shape[0]}")
    print(f"  - Features: {result['n_features']}")
    print(f"  - Classes: {result['n_classes']}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/data.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    preprocessor = Preprocessor(seed=args.seed)
    result = preprocessor.preprocess(args.dataset)
    preprocessor.save_preprocessed_data(result, output_dir="output/data")
