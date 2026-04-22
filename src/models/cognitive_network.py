"""
Cognitive Network - Dense Neural Network for Cognitive Test Analysis
Processes cognitive test scores for Alzheimer's Disease prediction.
"""
import numpy as np
from typing import Tuple, Optional, List


def create_cognitive_network(
    input_features: int = 8,
    num_output_features: int = 8
):
    """
    Create dense neural network for cognitive test feature extraction.
    
    Args:
        input_features: Number of input cognitive test features
        num_output_features: Number of output features for VQC
        
    Returns:
        Keras model
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Model
    except ImportError:
        raise ImportError("TensorFlow required")
    
    inputs = layers.Input(shape=(input_features,))
    
    # Dense layers with dropout for regularization
    x = layers.Dense(64, activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(32, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(16, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    # Output: Feature vector for VQC (matching MRI model output)
    features = layers.Dense(num_output_features, activation='linear', name='features')(x)
    
    model = Model(inputs=inputs, outputs=features)
    
    return model


def create_cognitive_classifier(
    input_features: int = 8,
    num_output_features: int = 8,
    num_classes: int = 2
):
    """
    Create cognitive classifier with both feature extraction and classification.
    
    Args:
        input_features: Number of input features
        num_output_features: Number of features for VQC
        num_classes: Number of output classes
        
    Returns:
        Keras model with two outputs
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Model
    except ImportError:
        raise ImportError("TensorFlow required")
    
    inputs = layers.Input(shape=(input_features,))
    
    x = layers.Dense(64, activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(32, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(16, activation='relu')(x)
    
    # Feature output for VQC
    features = layers.Dense(num_output_features, activation='linear', name='features')(x)
    
    # Classification output
    classification = layers.Dense(num_classes, activation='softmax', name='classification')(x)
    
    model = Model(inputs=[inputs], outputs={'features': features, 'classification': classification})
    
    return model


class CognitiveNetwork:
    """
    Cognitive Network class wrapper for easy model management.
    """
    
    # Default cognitive test features
    DEFAULT_FEATURES = [
        'mmse', 'moca', 'cdr', 'cdr_sob',
        'digit_span_forward', 'digit_span_backward',
        'trail_a', 'clock_drawing'
    ]
    
    def __init__(
        self,
        input_features: int = 8,
        num_output_features: int = 8,
        feature_names: Optional[List[str]] = None
    ):
        self.input_features = input_features
        self.num_output_features = num_output_features
        self.feature_names = feature_names or self.DEFAULT_FEATURES[:input_features]
        self.model = None
        self._train_model = None
    
    def build(self, learning_rate: float = 1e-3):
        """Build and compile the model."""
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, Model
        except ImportError:
            raise ImportError("TensorFlow required")
        
        self.model = create_cognitive_network(
            self.input_features,
            self.num_output_features
        )
        
        # Add classification head for training
        classification = layers.Dense(2, activation='softmax')(self.model.output)
        self._train_model = Model(inputs=self.model.input, outputs=classification)
        self._train_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32
    ):
        """
        Train cognitive network.
        """
        if self._train_model is None:
            self.build()
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Early stopping
        try:
            from tensorflow.keras.callbacks import EarlyStopping
            early_stopping = EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=10,
                restore_best_weights=True
            )
            callbacks = [early_stopping]
        except:
            callbacks = []
        
        history = self._train_model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def extract_features(self, data: np.ndarray) -> np.ndarray:
        """
        Extract feature vectors for VQC input.
        
        Args:
            data: Cognitive test data (N, input_features)
            
        Returns:
            Feature vectors (N, num_output_features)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call build() first.")
        
        features = self.model.predict(data)
        if isinstance(features, list):
            return features[0]
        return features
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """Make classification predictions."""
        if self._train_model is None:
            raise ValueError("Model not trained.")
        return self._train_model.predict(data)
    
    def get_feature_importance(self) -> dict:
        """
        Get pseudo-importance based on first layer weights.
        Note: For proper importance, use SHAP explainer.
        """
        if self.model is None:
            return {}
        
        first_layer_weights = self.model.layers[1].get_weights()[0]  # Skip Input layer
        importance = np.mean(np.abs(first_layer_weights), axis=1)
        importance = importance / importance.sum()
        
        return dict(zip(self.feature_names, importance))
    
    def save(self, filepath: str):
        """Save model weights."""
        if self.model is not None:
            self.model.save_weights(filepath)
    
    def load(self, filepath: str):
        """Load model weights."""
        if self.model is None:
            self.build()
        self.model.load_weights(filepath)
        return self
    
    def summary(self):
        """Print model summary."""
        if self.model is not None:
            self.model.summary()
