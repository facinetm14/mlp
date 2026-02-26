.PHONY: help preprocess train predict clean test install pipeline

PYTHON := ./venv/bin/python3
SYSTEM_PYTHON := python3

# Project directories
DATASET := dataset/data.csv
CONFIG := config.json
TRAIN_DATA := output/data/train_data.npz
VAL_DATA := output/data/val_data.npz
MODEL_DIR := output/model
VIZ_DIR := output/visualization
SEED := 42

VERBOSE ?= 1
ARGS ?=
PREPROCESS_ARGS ?=
TRAIN_ARGS ?=
PREDICT_ARGS ?=
INPUT ?=
OUTPUT ?=

ifeq ($(VERBOSE),1)
VERBOSE_FLAG := --verbose
else
VERBOSE_FLAG :=
endif

COMMON_ARGS := \
	--config $(CONFIG) \
	--train-data $(TRAIN_DATA) \
	--val-data $(VAL_DATA) \
	--model-dir $(MODEL_DIR) \
	--viz-dir $(VIZ_DIR) \
	--seed $(SEED) \
	$(VERBOSE_FLAG)

PREDICT_IO_ARGS := \
	$(if $(INPUT),--input $(INPUT),) \
	$(if $(OUTPUT),--output $(OUTPUT),)

help:
	@echo "MLP Neural Network Project - Available Commands"
	@echo "================================================"
	@echo ""
	@echo "Setup & Prevention:"
	@echo "  make install      - Install required dependencies"
	@echo "  make clean        - Remove generated files and directories"
	@echo ""
	@echo "Main Workflow:"
	@echo "  make preprocess   - Preprocess dataset (normalize, split, encode)"
	@echo "  make train        - Train the MLP model"
	@echo "  make predict      - Run predictions (requires trained model)"
	@echo ""
	@echo "Utility:"
	@echo "  make help         - Display this help message"
	@echo ""
	@echo "Example Usage:"
	@echo "  make preprocess"
	@echo "  make train"
	@echo "  make predict INPUT=data/test_sample.csv OUTPUT=predictions.csv"
	@echo "  make train ARGS='--seed 7 --verbose'"
	@echo "  make preprocess PREPROCESS_ARGS='--dataset dataset/data.csv'"
	@echo "  make predict PREDICT_ARGS='--input data/test.csv --output preds.csv'"
	@echo ""

install:
	@echo "Creating virtual environment..."
	$(SYSTEM_PYTHON) -m venv venv
	@echo "Installing dependencies..."
	./venv/bin/pip install -r requirements.txt
	@echo "✓ Installation complete!"

# Preprocess the dataset
preprocess:
	@echo "Starting preprocessing phase..."
	$(PYTHON) src/main.py preprocess \
		--dataset $(DATASET) \
		$(COMMON_ARGS) \
		$(ARGS) \
		$(PREPROCESS_ARGS)

train:
	@echo "Starting training phase..."
	$(PYTHON) src/main.py train \
		$(COMMON_ARGS) \
		$(ARGS) \
		$(TRAIN_ARGS)

predict:
	@echo "Starting prediction phase..."
	$(PYTHON) src/main.py predict \
		$(COMMON_ARGS) \
		$(PREDICT_IO_ARGS) \
		$(ARGS) \
		$(PREDICT_ARGS)

clean:
	@echo "Cleaning up generated files..."
	rm -rf $(MODEL_DIR)/*.npz $(MODEL_DIR)/*.json
	rm -rf $(VIZ_DIR)/*.png
	rm -rf $(TRAIN_DATA) $(VAL_DATA)
	rm -rf output/data/normalization_stats.json
	rm -rf __pycache__ src/__pycache__
	@echo "Clean complete!"

pipeline: preprocess train
	@echo "Pipeline complete: preprocessing and training finished!"

test:
	@echo "Running tests..."
	@echo "Test suite coming in future phases"
