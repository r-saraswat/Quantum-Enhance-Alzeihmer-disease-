"""
VQC Classifier - Variational Quantum Circuit for Alzheimer's Disease Classification
Fuses MRI and cognitive features using quantum computing.
Based on the CQ-CNN paper's hybrid classical-quantum architecture.
"""
import numpy as np
from typing import Tuple, Optional, List, Callable
import logging

logger = logging.getLogger(__name__)


class VQCClassifier:
    """
    Variational Quantum Circuit Classifier for AD detection.
    
    Combines features from MRI and cognitive models using quantum processing.
    Uses Qiskit for quantum circuit simulation.
    """
    
    def __init__(
        self,
        num_qubits: int = 4,
        feature_map_reps: int = 2,
        ansatz_reps: int = 3,
        random_seed: int = 42
    ):
        """
        Initialize VQC Classifier.
        
        Args:
            num_qubits: Number of qubits (should match input feature dimension)
            feature_map_reps: Number of repetitions in feature map
            ansatz_reps: Number of repetitions in ansatz
            random_seed: Random seed for reproducibility
        """
        self.num_qubits = num_qubits
        self.feature_map_reps = feature_map_reps
        self.ansatz_reps = ansatz_reps
        self.random_seed = random_seed
        
        self.circuit = None
        self.feature_map = None
        self.ansatz = None
        self.optimal_params = None
        self.training_history = []
        self._quantum_runtime_available = True
        self._quantum_warning_emitted = False
        
        self._check_qiskit()
    
    def _check_qiskit(self):
        """Check if Qiskit is available."""
        try:
            from qiskit import QuantumCircuit
            from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
            self.qiskit_available = True
        except ImportError:
            logger.warning("Qiskit not installed. Install with: pip install qiskit qiskit-machine-learning")
            self.qiskit_available = False
            self._quantum_runtime_available = False
    
    def build(self):
        """Build the quantum circuit."""
        if not self.qiskit_available:
            logger.warning("Qiskit not installed. Using classical simulation fallback.")
            # Initialize random parameters for classical fallback
            np.random.seed(self.random_seed)
            num_params = self.num_qubits * (1 + 2 * self.ansatz_reps)  # Approximate
            self.optimal_params = np.random.uniform(0, 2 * np.pi, num_params)
            return self
        
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        
        # Feature Map: ZZ feature map for encoding classical features
        self.feature_map = ZZFeatureMap(
            feature_dimension=self.num_qubits,
            reps=self.feature_map_reps,
            entanglement='linear'
        )
        
        # Ansatz: RealAmplitudes for parameterized rotation gates
        self.ansatz = RealAmplitudes(
            num_qubits=self.num_qubits,
            reps=self.ansatz_reps,
            entanglement='full'
        )
        
        # Combine into full circuit
        self.circuit = QuantumCircuit(self.num_qubits)
        self.circuit.compose(self.feature_map, inplace=True)
        self.circuit.compose(self.ansatz, inplace=True)
        
        # Initialize random parameters
        np.random.seed(self.random_seed)
        self.optimal_params = np.random.uniform(
            0, 2 * np.pi,
            self.ansatz.num_parameters
        )
        
        return self
    
    def _create_qnn(self):
        """Create Qiskit Machine Learning QNN."""
        if not self.qiskit_available:
            raise ImportError("Qiskit required")
        
        try:
            from qiskit_machine_learning.neural_networks import SamplerQNN
            try:
                from qiskit.primitives import Sampler  # Qiskit < 2.x
                sampler = Sampler()
            except ImportError:
                from qiskit.primitives import StatevectorSampler  # Qiskit 2.x
                sampler = StatevectorSampler()
            
            # Create circuit with measurements
            full_circuit = self.circuit.copy()
            full_circuit.measure_all()
            
            # Define output interpretation
            def parity(x):
                return "{:b}".format(x).count("1") % 2
            
            qnn = SamplerQNN(
                circuit=self.circuit,
                input_params=self.feature_map.parameters,
                weight_params=self.ansatz.parameters,
                interpret=parity,
                output_shape=2,
                sampler=sampler
            )
            
            return qnn
        except Exception as e:
            logger.warning(f"Could not create SamplerQNN: {e}")
            return None
    
    def combine_features(
        self,
        mri_features: np.ndarray,
        cognitive_features: np.ndarray,
        method: str = 'concatenate'
    ) -> np.ndarray:
        """
        Combine MRI and cognitive features for VQC input.
        
        Args:
            mri_features: Features from MRI model (N, 8)
            cognitive_features: Features from cognitive model (N, 8)
            method: 'concatenate', 'add', or 'multiply'
            
        Returns:
            Combined features (N, num_qubits)
        """
        if method == 'concatenate':
            # Take first 4 from each if num_qubits is 4
            half_qubits = self.num_qubits // 2
            combined = np.concatenate([
                mri_features[:, :half_qubits],
                cognitive_features[:, :half_qubits]
            ], axis=1)
        elif method == 'add':
            combined = mri_features[:, :self.num_qubits] + cognitive_features[:, :self.num_qubits]
        elif method == 'multiply':
            combined = mri_features[:, :self.num_qubits] * cognitive_features[:, :self.num_qubits]
        else:
            combined = mri_features[:, :self.num_qubits]
        
        # Normalize to [0, 2π] for angle encoding
        combined = self._normalize_for_encoding(combined)
        
        return combined
    
    def _normalize_for_encoding(self, features: np.ndarray) -> np.ndarray:
        """Normalize features to [0, 2π] range for quantum encoding."""
        # Normalize to [0, 1]
        min_val = features.min(axis=1, keepdims=True)
        max_val = features.max(axis=1, keepdims=True)
        normalized = (features - min_val) / (max_val - min_val + 1e-8)
        # Scale to [0, 2π]
        return normalized * 2 * np.pi
    
    def forward(self, features: np.ndarray, params: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass through VQC.
        
        Args:
            features: Input features (N, num_qubits)
            params: Circuit parameters (if None, uses optimal_params)
            
        Returns:
            Probability predictions (N, 2)
        """
        if not self.qiskit_available or not self._quantum_runtime_available:
            # Fallback: classical sigmoid approximation
            return self._classical_forward(features, params)
        
        if self.circuit is None:
            self.build()
        
        params = params if params is not None else self.optimal_params
        
        try:
            from qiskit.quantum_info import Statevector
            
            predictions = []
            
            for feature in features:
                # Bind parameters to circuit
                param_dict = {}
                for i, p in enumerate(self.feature_map.parameters):
                    param_dict[p] = feature[i % len(feature)]
                for i, p in enumerate(self.ansatz.parameters):
                    param_dict[p] = params[i]
                
                bound_circuit = self.circuit.assign_parameters(param_dict)
                state = Statevector.from_instruction(bound_circuit)
                probs_dict = state.probabilities_dict()
                
                # Convert to binary classification probability
                prob_0 = 0.0
                for bitstring, prob in probs_dict.items():
                    if bitstring.count('1') % 2 == 0:
                        prob_0 += float(prob)
                prob_1 = 1 - prob_0
                predictions.append([prob_0, prob_1])
            
            return np.array(predictions)
            
        except Exception as e:
            self._quantum_runtime_available = False
            if not self._quantum_warning_emitted:
                logger.warning(f"Quantum simulation failed: {e}. Using classical fallback.")
                self._quantum_warning_emitted = True
            return self._classical_forward(features, params)
    
    def _classical_forward(self, features: np.ndarray, params: Optional[np.ndarray] = None) -> np.ndarray:
        """Classical approximation of VQC for testing."""
        params = params if params is not None else self.optimal_params
        if params is None:
            params = np.random.uniform(0, 2*np.pi, 20)
        
        # Simplified classical approximation
        # Uses trigonometric functions to mimic quantum interference
        hidden = np.zeros((len(features), self.num_qubits))
        
        for i in range(self.num_qubits):
            hidden[:, i] = np.cos(features[:, i] * params[i % len(params)])
        
        # Entanglement simulation
        for i in range(self.num_qubits - 1):
            hidden[:, i] *= np.sin(hidden[:, i+1] * params[(i + self.num_qubits) % len(params)])
        
        # Output
        output = np.sum(hidden, axis=1)
        prob_1 = 1 / (1 + np.exp(-output))  # Sigmoid
        prob_0 = 1 - prob_1
        
        return np.column_stack([prob_0, prob_1])
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 50,
        learning_rate: float = 0.1,
        optimizer: str = 'COBYLA'
    ):
        """
        Train VQC classifier.
        
        Args:
            X_train: Training features (already combined)
            y_train: Training labels
            epochs: Maximum iterations for optimizer
            learning_rate: Learning rate (for gradient-based optimizers)
            optimizer: 'COBYLA', 'SPSA', or 'ADAM'
        """
        if self.circuit is None:
            self.build()
        
        def cost_function(params):
            predictions = self.forward(X_train, params)
            # Binary cross-entropy loss
            y_onehot = np.eye(2)[y_train.astype(int)]
            loss = -np.mean(y_onehot * np.log(predictions + 1e-10))
            return loss
        
        if optimizer == 'COBYLA':
            from scipy.optimize import minimize
            result = minimize(
                cost_function,
                self.optimal_params,
                method='COBYLA',
                options={'maxiter': epochs, 'rhobeg': 0.5}
            )
            self.optimal_params = result.x
            self.training_history.append({'loss': result.fun, 'epochs': epochs})
            
        elif optimizer == 'SPSA':
            # Simplified SPSA
            params = self.optimal_params.copy()
            for i in range(epochs):
                delta = np.random.choice([-1, 1], size=len(params))
                c = 0.1 / (i + 1) ** 0.2
                a = learning_rate / (i + 1) ** 0.6
                
                loss_plus = cost_function(params + c * delta)
                loss_minus = cost_function(params - c * delta)
                
                gradient = (loss_plus - loss_minus) / (2 * c * delta + 1e-10)
                params -= a * gradient
                
                if i % 10 == 0:
                    logger.info(f"Epoch {i}: Loss = {cost_function(params):.4f}")
            
            self.optimal_params = params
        
        else:  # Gradient descent
            params = self.optimal_params.copy()
            for i in range(epochs):
                # Numerical gradient
                grad = np.zeros_like(params)
                eps = 0.01
                for j in range(len(params)):
                    params_plus = params.copy()
                    params_plus[j] += eps
                    params_minus = params.copy()
                    params_minus[j] -= eps
                    grad[j] = (cost_function(params_plus) - cost_function(params_minus)) / (2 * eps)
                
                params -= learning_rate * grad
                
                if i % 10 == 0:
                    logger.info(f"Epoch {i}: Loss = {cost_function(params):.4f}")
            
            self.optimal_params = params
        
        return self
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            features: Input features (N, num_qubits)
            
        Returns:
            Predicted classes (N,)
        """
        probs = self.forward(features)
        return np.argmax(probs, axis=1)
    
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        return self.forward(features)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test data.
        
        Returns:
            Dictionary with accuracy, loss, and other metrics
        """
        predictions = self.predict(X_test)
        probs = self.predict_proba(X_test)
        
        accuracy = np.mean(predictions == y_test)
        
        # Binary cross-entropy
        y_onehot = np.eye(2)[y_test.astype(int)]
        loss = -np.mean(y_onehot * np.log(probs + 1e-10))
        
        # Confusion matrix
        tp = np.sum((predictions == 1) & (y_test == 1))
        tn = np.sum((predictions == 0) & (y_test == 0))
        fp = np.sum((predictions == 1) & (y_test == 0))
        fn = np.sum((predictions == 0) & (y_test == 1))
        
        sensitivity = tp / (tp + fn + 1e-10)
        specificity = tn / (tn + fp + 1e-10)
        
        return {
            'accuracy': accuracy,
            'loss': loss,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'confusion_matrix': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}
        }
    
    def save(self, filepath: str):
        """Save model parameters."""
        np.savez(
            filepath,
            optimal_params=self.optimal_params,
            num_qubits=self.num_qubits,
            feature_map_reps=self.feature_map_reps,
            ansatz_reps=self.ansatz_reps
        )
    
    def load(self, filepath: str):
        """Load model parameters."""
        data = np.load(filepath)
        self.optimal_params = data['optimal_params']
        self.num_qubits = int(data['num_qubits'])
        self.feature_map_reps = int(data['feature_map_reps'])
        self.ansatz_reps = int(data['ansatz_reps'])
        self.build()
        return self
    
    def get_circuit_diagram(self) -> str:
        """Get text representation of the quantum circuit."""
        if self.circuit is None:
            self.build()
        
        if self.qiskit_available:
            return str(self.circuit.draw('text'))
        return "Circuit diagram requires Qiskit"
    
    def get_parameter_count(self) -> int:
        """Get number of trainable parameters."""
        if self.ansatz is None:
            self.build()
        return len(self.optimal_params) if self.optimal_params is not None else self.ansatz.num_parameters
