"""
Core MLP (Multilayer Perceptron) implementation with feedforward and backpropagation.
    Architecture:
    - Fully connected layers
    - ReLU activation for hidden layers
    - Softmax activation for output layer
"""

import numpy as np
from typing import List, Dict, Tuple


class MLP: 
    def __init__(self, layer_dims: List[int], seed: int = 42):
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
        self.gradients = {}
        self.adam_m_w = {}
        self.adam_v_w = {}
        self.adam_m_b = {}
        self.adam_v_b = {}
        self.adam_t = 0
        
        self._initialize_parameters()
    
    def _initialize_parameters(self) -> None:
        """
        Initialize weights using Xavier(Glorot) initialization and biases to zeros.
        Xavier Initialization (also called Glorot): W ~ Uniform[-sqrt(6/(n_in + n_out)), sqrt(6/(n_in + n_out))]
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
        params = {}
        for layer_idx in self.weights:
            params[f'W{layer_idx}'] = self.weights[layer_idx]
            params[f'b{layer_idx}'] = self.biases[layer_idx]
        return params
    
    def set_parameters_dict(self, params: Dict) -> None:
        for layer_idx in self.weights:
            params_key_w = f'W{layer_idx}'
            params_key_b = f'b{layer_idx}'
            
            if params_key_w in params and params_key_b in params:
                self.weights[layer_idx] = params[params_key_w]
                self.biases[layer_idx] = params[params_key_b]
    
    def forward_propagation(self, X: np.ndarray) -> Tuple[np.ndarray, Dict]:
        cache = {'A0': X}
        A = X
        
        for layer_idx in range(1, self.n_layers):
            Z = A @ self.weights[layer_idx] + self.biases[layer_idx]
            cache[f'Z{layer_idx}'] = Z
            
            if layer_idx < self.n_layers - 1:
                A = np.maximum(0, Z)
                cache[f'A{layer_idx}'] = A
            else:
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
        """
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        softmax = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        return softmax
    
    @staticmethod
    def _relu_derivative(Z: np.ndarray) -> np.ndarray:
        return (Z > 0).astype(float)
    
    def compute_loss(self, predictions: np.ndarray, y_true: np.ndarray) -> float:
        """
        Compute binary cross-entropy loss.
        For numerical stability, we use the formula differently:
            L = -sum(y * log(y_pred[:, 1]) + (1-y) * log(y_pred[:, 0])) / n_samples
        
        Args:
            predictions: Shape (n_samples, 2), softmax probabilities
            y_true: Shape (n_samples,), binary labels (0 or 1)
            
        Returns:
            Average cross-entropy loss (scalar)
        """
        n_samples = y_true.shape[0]
        
        epsilon = 1e-7
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        
        n_classes = predictions.shape[1]
        y_one_hot = np.eye(n_classes)[y_true.astype(int)]
        loss = -np.sum(y_one_hot * np.log(predictions)) / n_samples
        
        return loss
    
    def compute_accuracy(self, predictions: np.ndarray, y_true: np.ndarray) -> float:
        """
        Formula: (correct predictions) / (total predictions)
        """
        y_pred = np.argmax(predictions, axis=1)
        
        correct = np.sum(y_pred == y_true)
        total = y_true.shape[0]
        
        accuracy = (correct / total) * 100
        return accuracy
    
    def compute_metrics(self, predictions: np.ndarray, y_true: np.ndarray) -> Dict:
        loss = self.compute_loss(predictions, y_true)
        accuracy = self.compute_accuracy(predictions, y_true)
        
        return {
            'loss': loss,
            'accuracy': accuracy
        }

    def backward_propagation(self, y_true: np.ndarray) -> Dict:
        """Compute gradients via backpropa.

        Formulas (m = batch size):
        - Output (softmax + cross-entropy): dZ_L = (A_L - Y) / m
        - Weights: dW_l = A_{l-1}^T @ dZ_l
        - Biases: db_l = sum(dZ_l, axis=0)
        - Hidden ReLU: dZ_{l-1} = (dZ_l @ W_l^T) * ReLU'(Z_{l-1})
        """
        
        if "A0" not in self.cache or f"A{self.n_layers - 1}" not in self.cache:
            raise ValueError("No forward cache found. Call forward_propagation(X) first.")

        n_samples = y_true.shape[0]
        if y_true.ndim != 1:
            raise ValueError("y_true must be a 1D array of class ids.")

        output = self.cache[f"A{self.n_layers - 1}"]
        if output.shape[0] != n_samples:
            raise ValueError("y_true length must match the number of forward samples.")

        n_classes = output.shape[1]
        if np.any(y_true < 0) or np.any(y_true >= n_classes):
            raise ValueError(
                f"y_true contains invalid class ids. Expected range [0, {n_classes - 1}]."
            )

        y_one_hot = np.eye(n_classes)[y_true.astype(int)]
        gradients = {}

        dZ = (output - y_one_hot) / n_samples

        for layer_idx in range(self.n_layers - 1, 0, -1):
            A_prev = self.cache[f"A{layer_idx - 1}"]
            gradients[f"dW{layer_idx}"] = A_prev.T @ dZ
            gradients[f"db{layer_idx}"] = np.sum(dZ, axis=0, keepdims=True)

            if layer_idx > 1:
                dA_prev = dZ @ self.weights[layer_idx].T
                Z_prev = self.cache[f"Z{layer_idx - 1}"]
                dZ = dA_prev * self._relu_derivative(Z_prev)

        self.gradients = gradients
        return gradients

    def update_parameters(self, gradients: Dict, learning_rate: float) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")

        for layer_idx in range(1, self.n_layers):
            dW_key = f"dW{layer_idx}"
            db_key = f"db{layer_idx}"
            if dW_key not in gradients or db_key not in gradients:
                raise ValueError(f"Missing gradients for layer {layer_idx}")

            self.weights[layer_idx] -= learning_rate * gradients[dW_key]
            self.biases[layer_idx] -= learning_rate * gradients[db_key]

    def update_parameters_adam(
        self,
        gradients: Dict,
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not (0 < beta1 < 1):
            raise ValueError("beta1 must satisfy 0 < beta1 < 1")
        if not (0 < beta2 < 1):
            raise ValueError("beta2 must satisfy 0 < beta2 < 1")
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")

        self.adam_t += 1
        for layer_idx in range(1, self.n_layers):
            weight_grad_key = f"dW{layer_idx}"
            bias_grad_key = f"db{layer_idx}"
            if weight_grad_key not in gradients or bias_grad_key not in gradients:
                raise ValueError(f"Missing gradients for layer {layer_idx}")

            if layer_idx not in self.adam_m_w:
                self.adam_m_w[layer_idx] = np.zeros_like(self.weights[layer_idx])
                self.adam_v_w[layer_idx] = np.zeros_like(self.weights[layer_idx])
                self.adam_m_b[layer_idx] = np.zeros_like(self.biases[layer_idx])
                self.adam_v_b[layer_idx] = np.zeros_like(self.biases[layer_idx])

            weight_grad = gradients[weight_grad_key]
            bias_grad = gradients[bias_grad_key]

            m_w = beta1 * self.adam_m_w[layer_idx] + (1 - beta1) * weight_grad
            v_w = beta2 * self.adam_v_w[layer_idx] + (1 - beta2) * (weight_grad ** 2)
            m_b = beta1 * self.adam_m_b[layer_idx] + (1 - beta1) * bias_grad
            v_b = beta2 * self.adam_v_b[layer_idx] + (1 - beta2) * (bias_grad ** 2)

            self.adam_m_w[layer_idx] = m_w
            self.adam_v_w[layer_idx] = v_w
            self.adam_m_b[layer_idx] = m_b
            self.adam_v_b[layer_idx] = v_b

            m_hat_w = m_w / (1 - beta1 ** self.adam_t)
            v_hat_w = v_w / (1 - beta2 ** self.adam_t)
            m_hat_b = m_b / (1 - beta1 ** self.adam_t)
            v_hat_b = v_b / (1 - beta2 ** self.adam_t)

            self.weights[layer_idx] -= learning_rate * m_hat_w / (np.sqrt(v_hat_w) + epsilon)
            self.biases[layer_idx] -= learning_rate * m_hat_b / (np.sqrt(v_hat_b) + epsilon)

    def train_step(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        learning_rate: float,
        optimizer: str = "sgd",
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_epsilon: float = 1e-8,
    ) -> Dict:
        predictions, _ = self.forward_propagation(X)
        metrics = self.compute_metrics(predictions, y_true)
        gradients = self.backward_propagation(y_true)
        normalized_optimizer = optimizer.strip().lower().replace("-", "_")
        if normalized_optimizer == "sgd":
            self.update_parameters(gradients, learning_rate)
        elif normalized_optimizer == "adam":
            self.update_parameters_adam(
                gradients=gradients,
                learning_rate=learning_rate,
                beta1=adam_beta1,
                beta2=adam_beta2,
                epsilon=adam_epsilon,
            )
        else:
            raise ValueError(f"Unsupported optimizer '{optimizer}'. Expected one of: sgd, adam")
        return metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        predictions, _ = self.forward_propagation(X)
        return predictions

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
    
    def __repr__(self) -> str:
        return f"MLP(layers={self.layer_dims}, n_params={sum(w.size + b.size for w, b in zip(self.weights.values(), self.biases.values()))})"


if __name__ == "__main__":
    mlp = MLP(layer_dims=[30, 16, 8, 2], seed=42)
    print(f"\n{mlp}\n")
    
    X_test = np.random.randn(5, 30)
    y_test = np.array([0, 1, 0, 1, 1])
    
    output, cache = mlp.forward_propagation(X_test)
    
    print("="*60)
    print("FORWARD PASS TEST")
    print("="*60)
    print(f"Input shape: {X_test.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output probabilities (first sample): {output[0]}")
    print(f"Sum of probabilities: {output[0].sum():.4f} (should be ~1.0)")
    
    print("\n" + "="*60)
    print("LOSS COMPUTATION TEST")
    print("="*60)
    loss = mlp.compute_loss(output, y_test)
    print(f"Binary Cross-Entropy Loss: {loss:.4f}")
    print(f"Loss is positive: {loss > 0} ✓")
    print(f"Loss is finite: {np.isfinite(loss)} ✓")
    
    print("\n" + "="*60)
    print("ACCURACY COMPUTATION TEST")
    print("="*60)
    accuracy = mlp.compute_accuracy(output, y_test)
    print(f"Accuracy: {accuracy:.2f}%")
    
    print("\n" + "="*60)
    print("COMBINED METRICS TEST")
    print("="*60)
    metrics = mlp.compute_metrics(output, y_test)
    print(f"Metrics: {metrics}")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.2f}%")
