# MLP From Scratch

For a short code review, start with the [numerical tests](tests/test_mlp_math.py), then follow [preprocessing](tests/test_preprocess.py) and the [CLI integration test](tests/test_cli_integration.py). Together they cover three distinct failure modes: incorrect model math, inconsistent inputs, and a broken training or prediction command.

## Overview
Multilayer Perceptron (MLP) classifier for breast cancer diagnosis (`B`/`M`) built from scratch with NumPy.

Main features:
- Data preprocessing (encode, normalize, split)
- MLP feedforward + backpropagation + gradient descent
- Optional Adam optimizer
- Training with validation metrics and early stopping
- Model save/load
- Prediction from CSV
- Loss/accuracy curves

## Project Structure
- `src/data/` data loading + preprocessing
- `src/mlp/` model + model I/O
- `src/trainer/` training loop + visualization
- `src/main.py` CLI entrypoint
- `config.json` default config
- `output/` generated artifacts
  - `output/data/`
  - `output/model/`
  - `output/visualization/`

## Setup
```bash
make install
```

## Run
Preprocess:
```bash
make preprocess
```

Train:
```bash
make train
```

Predict:
```bash
make predict INPUT_PATH=path/to/input.csv OUTPUT_PATH=path/to/preds.csv
```

## Optional Train Overrides
```bash
make train TRAIN_ARGS="--layer 24 24 12 --epochs 84 --loss CategoricalCrossentropy --basch_size 8 --learning-rate 0.00314"
make train TRAIN_ARGS="--optimizer adam"
make train TRAIN_ARGS="--optimizer adam --adam-beta1 0.9 --adam-beta2 0.999 --adam-epsilon 1e-8"
```
Notes:
- all overrides are optional
- if omitted, `config.json` values are used
- `--batch-size` and `--basch_size` are both accepted

## Tests
```bash
make test
```

## Notes
- `make preprocess`, `make train`, `make predict` require a valid config file (`CONFIG=config.json` by default).
- Preprocess input is expected to be **headerless** (`id,label,30 features` per row).
- Predict input CSV supports:
  - `30` columns: features only
  - `31` columns: `id + 30 features`
