.PHONY: help preprocess train predict clean test install

PYTHON := ./venv/bin/python3
SYSTEM_PYTHON := python3

# Project directories
DATASET := dataset/data.csv
CONFIG := config.json
TRAIN_DATA := data/train.csv
VAL_DATA := data/validation.csv
MODEL_DIR := model
VIZ_DIR := visualization
SEED := 42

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
		--config $(CONFIG) \
		--train-data $(TRAIN_DATA) \
		--val-data $(VAL_DATA) \
		--model-dir $(MODEL_DIR) \
		--viz-dir $(VIZ_DIR) \
		--seed $(SEED) \
		--verbose

train:
	@echo "Starting training phase..."
	$(PYTHON) src/main.py train \
		--config $(CONFIG) \
		--train-data $(TRAIN_DATA) \
		--val-data $(VAL_DATA) \
		--model-dir $(MODEL_DIR) \
		--viz-dir $(VIZ_DIR) \
		--seed $(SEED) \
		--verbose

predict:
	@echo "Starting prediction phase..."
	@if [ -z "$(INPUT)" ]; then \
		echo "Error: INPUT variable is required"; \
		echo "Usage: make predict INPUT=<input_file> [OUTPUT=<output_file>]"; \
		exit 1; \
	fi
	$(PYTHON) src/main.py predict \
		--config $(CONFIG) \
		--model-dir $(MODEL_DIR) \
		--input $(INPUT) \
		$(if $(OUTPUT),--output $(OUTPUT),) \
		--verbose

clean:
	@echo "Cleaning up generated files..."
	rm -rf $(MODEL_DIR)/*.npz $(MODEL_DIR)/*.json
	rm -rf $(VIZ_DIR)/*.png
	rm -rf $(TRAIN_DATA) $(VAL_DATA)
	rm -rf __pycache__ src/__pycache__
	@echo "Clean complete!"

# Full pipeline: preprocess -> train
pipeline: preprocess train
	@echo "Pipeline complete: preprocessing and training finished!"

# Run tests (placeholder for Phase 8+)
test:
	@echo "Running tests..."
	@echo "Test suite coming in future phases"
