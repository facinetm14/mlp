"""
Core MLP (Multilayer Perceptron) implementation with feedforward and backpropagation.
"""

import numpy as np
from typing import List, Dict, Tuple


class MLP:
    """
    Feedforward Multilayer Perceptron neural network.
    
    Architecture:
    - Fully connected layers
    - ReLU activation for hidden layers
    - Softmax activation for output layer
    """
    
    def __init__(self, layer_dims: List[int], seed: int = 42):
        """
        Initialize the neural network.
        
        Args:
            layer_dims: List of dimensions for each layer
                       Example: [30, 16, 8, 2] means:
                       - Input: 30 features
                       - Hidden layer 1: 16 neurons
                       - Hidden layer 2: 8 neurons
                       - Output: 2 neurons (binary classification)
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        
        self.layer_dims = layer_dims
        self.n_layers = len(layer_dims)
        self.seed = seed
        
        if self.n_layers < 2:
            raise ValueError("Network must have at least input and output layers")
        
        print(f"[MLP] Initializing network with architecture: {layer_dims}")
        
        self.weights = {}
        self.biases = {}   
        self.params = {}
        
        self.cache = {}
        
        self._initialize_parameters()
    
    def _initialize_parameters(self) -> None:
        """
        Initialize weights using Xavier(Glorot) initialization and biases to zeros.
        Xavier Initialization (also called Glorot):
            W ~ Uniform[-sqrt(6/(n_in + n_out)), sqrt(6/(n_in + n_out))]
        This helps prevent vanishing/exploding gradients at initialization.
        """
        for layer_idx in range(1, self.n_layers):
            in_features = self.layer_dims[layer_idx - 1]
            out_features = self.layer_dims[layer_idx]
            
            limit = np.sqrt(6.0 / (in_features + out_features))
            W = np.random.uniform(-limit, limit, size=(in_features, out_features))
            
            b = np.zeros((1, out_features))
            
            self.weights[layer_idx] = W
            self.biases[layer_idx] = b
            
            print(f"[MLP] Layer {layer_idx}: W shape {W.shape}, b shape {b.shape}")
    
    def get_parameters_dict(self) -> Dict:
        """
        Return parameters as a dictionary for saving/loading.
        
        Returns:
            Dictionary with all weights and biases
        """
        params = {}
        for layer_idx in self.weights:
            params[f'W{layer_idx}'] = self.weights[layer_idx]
            params[f'b{layer_idx}'] = self.biases[layer_idx]
        return params
    
    def set_parameters_dict(self, params: Dict) -> None:
        """
        Set parameters from a dictionary (for loading saved models).
        
        Args:
            params: Dictionary with W and b arrays
        """
        for layer_idx in self.weights:
            params_key_w = f'W{layer_idx}'
            params_key_b = f'b{layer_idx}'
            
            if params_key_w in params and params_key_b in params:
                self.weights[layer_idx] = params[params_key_w]
                self.biases[layer_idx] = params[params_key_b]
    
    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Forward propagation through the network.
        
        Computes activations layer by layer:
        - For each layer l: 
            Z[l] = A[l-1] @ W[l] + b[l]
            A[l] = activation(Z[l])
        
        - Hidden layers use ReLU: max(0, Z)
        - Output layer uses Softmax: exp(Z) / sum(exp(Z))
        
        Args:
            X: Input data, shape (n_samples, n_features)
            
        Returns:
            Tuple of (output, cache)
            - output: Predicted probabilities, shape (n_samples, n_classes)
            - cache: Activations and pre-activations for backprop
        """
        cache = {'A0': X}  # Store input as first activation
        A = X
        
        # Forward pass through all layers
        for layer_idx in range(1, self.n_layers):
            Z = A @ self.weights[layer_idx] + self.biases[layer_idx]
            cache[f'Z{layer_idx}'] = Z
            
            # Activation function
            if layer_idx < self.n_layers - 1:
                # Hidden layer: ReLU
                A = np.maximum(0, Z)
                cache[f'A{layer_idx}'] = A
            else:
                # Output layer: Softmax
                A = self._softmax(Z)
                cache[f'A{layer_idx}'] = A
        
        self.cache = cache
        return A, cache
    
    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        """
        Softmax activation.
        
        Formula: softmax(Z) = exp(Z) / sum(exp(Z))
        
        Numerically stable version using log-sum-exp trick:
            softmax(Z) = exp(Z - max(Z)) / sum(exp(Z - max(Z)))
        
        Args:
            Z: Pre-activation values, shape (n_samples, n_classes)
            
        Returns:
            Probabilities, shape (n_samples, n_classes), sum to 1 per sample
        """
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        softmax = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        return softmax
    
    @staticmethod
    def _relu_derivative(Z: np.ndarray) -> np.ndarray:
        """
        Derivative of ReLU activation.
        
        Formula: d/dZ ReLU(Z) = 1 if Z > 0, else 0
        
        Args:
            Z: Pre-activation values
            
        Returns:
            Gradient w.r.t. Z
        """
        return (Z > 0).astype(float)
    
    def compute_loss(self, predictions: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute binary cross-entropy loss.
        
        Formula for two-class output:
            L = -(y*log(p) + (1-y)*log(1-p))
        
        Where:
            - y: true label (0 or 1)
            - p: predicted probability for class 1
        
        For numerical stability, we use the formula differently:
            L = -sum(y * log(y_pred[:, 1]) + (1-y) * log(y_pred[:, 0])) / n_samples
        
        Args:
            predictions: Shape (n_samples, 2), softmax probabilities
            y_true: Shape (n_samples,), binary labels (0 or 1)
            
        Returns:
            Average cross-entropy loss (scalar)
        """
        n_samples = y_true.shape[0]
        
        # Extract probabilities for each class
        # predictions[:, 0] = P(class 0 = Benign)
        # predictions[:, 1] = P(class 1 = Malignant)
        
        # Clip predictions to avoid log(0)
        epsilon = 1e-7
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        
        # Binary cross-entropy for multi-class output
        # For each sample: -[true_label * log(pred_for_that_label)]
        loss = -np.sum(np.eye(2)[y_true.astype(int)] * np.log(predictions)) / n_samples
        
        return loss
    
    def compute_accuracy(self, predictions: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute classification accuracy.
        
        Accuracy = (# correct predictions) / (# total predictions)
        
        Args:
            predictions: Shape (n_samples, 2), softmax probabilities
            y_true: Shape (n_samples,), binary labels (0 or 1)
            
        Returns:
            Accuracy as percentage (0-100)
        """
        # Get predicted class: argmax of softmax output
        y_pred = np.argmax(predictions, axis=1)
        
        # Compare with true labels
        correct = np.sum(y_pred == y_true)
        total = y_true.shape[0]
        
        accuracy = (correct / total) * 100
        return accuracy
    
    def compute_metrics(self, predictions: np.ndarray, y_true: np.ndarray) -> Dict:
        """
        Compute all metrics for evaluation.
        
        Args:
            predictions: Shape (n_samples, 2), softmax probabilities
            y_true: Shape (n_samples,), binary labels
            
        Returns:
            Dictionary with 'loss' and 'accuracy'
        """
        loss = self.compute_loss(predictions, y_true)
        accuracy = self.compute_accuracy(predictions, y_true)
        
        return {
            'loss': loss,
            'accuracy': accuracy
        }
    
    def __repr__(self) -> str:
        """String representation of the network."""
        return f"MLP(layers={self.layer_dims}, n_params={sum(w.size + b.size for w, b in zip(self.weights.values(), self.biases.values()))})"


if __name__ == "__main__":
    # Example usage: Create and test MLP with loss computation
    mlp = MLP(layer_dims=[30, 16, 8, 2], seed=42)
    print(f"\n{mlp}\n")
    
    # Test forward pass with random data
    X_test = np.random.randn(5, 30)  # 5 samples, 30 features
    y_test = np.array([0, 1, 0, 1, 1])  # 5 labels
    
    output, cache = mlp.forward(X_test)
    
    print("="*60)
    print("FORWARD PASS TEST")
    print("="*60)
    print(f"Input shape: {X_test.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output probabilities (first sample): {output[0]}")
    print(f"Sum of probabilities: {output[0].sum():.4f} (should be ~1.0)")
    
    # Test loss computation
    print("\n" + "="*60)
    print("LOSS COMPUTATION TEST")
    print("="*60)
    loss = mlp.compute_loss(output, y_test)
    print(f"Binary Cross-Entropy Loss: {loss:.4f}")
    print(f"Loss is positive: {loss > 0} ✓")
    print(f"Loss is finite: {np.isfinite(loss)} ✓")
    
    # Test accuracy computation
    print("\n" + "="*60)
    print("ACCURACY COMPUTATION TEST")
    print("="*60)
    accuracy = mlp.compute_accuracy(output, y_test)
    print(f"Accuracy: {accuracy:.2f}%")
    
    # Test metrics together
    print("\n" + "="*60)
    print("COMBINED METRICS TEST")
    print("="*60)
    metrics = mlp.compute_metrics(output, y_test)
    print(f"Metrics: {metrics}")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.2f}%")
