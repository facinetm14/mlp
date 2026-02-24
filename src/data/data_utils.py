"""
Data loading and examination utilities for the MLP project.
"""

import numpy as np
import csv
from pathlib import Path
from typing import Tuple, Optional
from typing import TypedDict

class DatasetMetadata(TypedDict):
    id_col_idx: int
    label_col_idx: int
    feature_col_indices: list
    samples: np.ndarray
    columns: list
    unique_labels: list
    labels: np.ndarray
    features: np.ndarray
    
def load_csv(filepath: str) -> Tuple[np.ndarray, list]:
    """
    Load CSV file and return data as numpy array and header.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        Tuple of (data array, header list)
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = list(reader)
    
    data_array = np.array(data, dtype=str)
    return data_array, header


def examine_dataset(data: np.ndarray, header: list, verbose: bool = True) -> DatasetMetadata:
    #According to dataset description:
    # ID number is in first column (index 0)
    # Label (Diagnosis) is in second column (index 1)
    
    id_col_idx = 0 
    label_col_idx = 1 
    n_samples, n_cols = np.shape(data)
    feature_indices = [i for i in range(n_cols) if i not in (id_col_idx, label_col_idx)]    

    metadata: DatasetMetadata = {
        'id_col_idx': id_col_idx,
        'label_col_idx': label_col_idx,
        'feature_col_indices': feature_indices,
        'samples': data,
        'columns': header,
        'unique_labels': np.unique(data[:, label_col_idx]),
        'features': data[:, feature_indices].astype(float),
        'labels': data[:, label_col_idx].astype(str)
    }

    
    if verbose:
        print("*"*60)
        print(" Dataset Examination Report")
        print("*"*60)
        print(f"Shape: {n_samples} samples × {n_cols} columns")
        print(f"Columns: {header}")
        print(f"ID column index: {id_col_idx} ({header[id_col_idx]})")
        print(f"Label column index: {label_col_idx} ({header[label_col_idx]})")
        print(f"Unique labels: {metadata['unique_labels']}")
        print(f"Number of features: {len(metadata['feature_col_indices'])}")
        print("*"*60 + "\n")
    
    return metadata


def extract_features_and_labels(data: np.ndarray, metadata: dict) -> Tuple[np.ndarray, np.ndarray]:
    feature_indices = metadata['feature_col_indices']
    label_idx = metadata['label_col_idx']
    
    features = data[:, feature_indices].astype(float)
    labels = data[:, label_idx]
    
    return features, labels


def save_data(filepath: str, data: np.ndarray, header: Optional[list] = None) -> None:
    """
    Save numpy array to CSV file.
    
    Args:
        filepath: Output file path
        data: Numpy array to save
        header: Optional header row
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        writer.writerows(data)
    
    print(f"[INFO] Saved data to {filepath}")


if __name__ == "__main__":
    dataset_path = "dataset/data.csv"
    data, header = load_csv(dataset_path)
    metadata = examine_dataset(data, header, verbose=True)
