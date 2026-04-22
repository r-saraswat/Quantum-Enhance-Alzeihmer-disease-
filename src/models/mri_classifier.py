"""
MRI Classifier - Lightweight CNN for Alzheimer's Disease Classification
Extracts features from segmented brain MRI images.
Based on the β8 architecture from the CQ-CNN paper (~13K parameters).
"""
import numpy as np
from typing import Tuple, Optional


def create_mri_classifier(
    input_shape: Tuple[int, int, int] = (128, 128, 1),
    num_output_features: int = 8
):
    """
    Create lightweight CNN for MRI feature extraction.
    
    Architecture inspired by β8 model from CQ-CNN paper:
    - Minimal parameter count (~13K)
    - Outputs feature vector for VQC input
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_output_features: Number of output features for VQC
        
    Returns:
        Keras model
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Model
    except ImportError:
        raise ImportError("TensorFlow required. Install with: pip install tensorflow-macos tensorflow-metal")
    
    inputs = layers.Input(shape=input_shape)
    
    # Convolutional Block 1: 128x128 -> 64x64
    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Convolutional Block 2: 64x64 -> 32x32
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Convolutional Block 3: 32x32 -> 16x16
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Convolutional Block 4: 16x16 -> 8x8
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense layer for feature extraction
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Output: Feature vector for VQC
    features = layers.Dense(num_output_features, activation='linear', name='features')(x)
    
    model = Model(inputs=inputs, outputs=features)
    
    return model


def create_mri_classifier_with_head(
    input_shape: Tuple[int, int, int] = (128, 128, 1),
    num_output_features: int = 8,
    num_classes: int = 2
):
    """
    Create MRI classifier with both feature extraction and classification heads.
    
    Args:
        input_shape: Input image shape
        num_output_features: Number of features for VQC
        num_classes: Number of output classes
        
    Returns:
        Keras model with two outputs: features and classification
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Model
    except ImportError:
        raise ImportError("TensorFlow required")
    
    inputs = layers.Input(shape=input_shape)
    
    # Shared backbone
    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Feature output for VQC
    features = layers.Dense(num_output_features, activation='linear', name='features')(x)
    
    # Classification output (for standalone use)
    classification = layers.Dense(num_classes, activation='softmax', name='classification')(x)
    
    model = Model(inputs=[inputs], outputs={'features': features, 'classification': classification})
    
    return model


class MRIClassifier:
    """
    MRI Classifier class wrapper for easy model management.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 1),
        num_output_features: int = 8,
        include_classification_head: bool = False
    ):
        self.input_shape = input_shape
        self.num_output_features = num_output_features
        self.include_classification_head = include_classification_head
        self.model = None
        self.feature_extractor = None
    
    def build(self, learning_rate: float = 1e-4):
        """Build and compile the model."""
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow required")
        
        if self.include_classification_head:
            self.model = create_mri_classifier_with_head(
                self.input_shape,
                self.num_output_features
            )
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss={
                    'features': 'mse',
                    'classification': 'sparse_categorical_crossentropy'
                },
                loss_weights={'features': 0.1, 'classification': 1.0},
                metrics={'classification': 'accuracy'}
            )
        else:
            self.model = create_mri_classifier(
                self.input_shape,
                self.num_output_features
            )
            # For standalone feature extraction, we need a classification head
            # Add temporary classification layer for training
            from tensorflow.keras import layers, Model
            classification = layers.Dense(2, activation='softmax')(self.model.output)
            train_model = Model(inputs=self.model.input, outputs=classification)
            train_model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            self._train_model = train_model
        
        return self
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32
    ):
        """
        Train MRI classifier.
        """
        if self.model is None:
            self.build()
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        model_to_train = getattr(self, '_train_model', self.model)
        
        history = model_to_train.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        return history
    
    def extract_features(self, images: np.ndarray) -> np.ndarray:
        """
        Extract feature vectors for VQC input.
        
        Args:
            images: MRI images (N, H, W, C)
            
        Returns:
            Feature vectors (N, num_output_features)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call build() first.")
        
        features = self.model.predict(images)
        if isinstance(features, list):
            return features[0]
        return features
    
    def predict(self, images: np.ndarray) -> np.ndarray:
        """Make classification predictions."""
        if hasattr(self, '_train_model'):
            return self._train_model.predict(images)
        if self.include_classification_head:
            outputs = self.model.predict(images)
            return outputs['classification']
        raise ValueError("Classification head not available")
    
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
            # Count parameters
            total_params = self.model.count_params()
            print(f"\nTotal parameters: {total_params:,}")
            print(f"Model size: ~{total_params * 4 / 1024:.2f} KB")
