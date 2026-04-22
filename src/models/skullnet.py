"""
SkullNet - U-Net based Brain Tissue Segmentation Model
Extracts brain tissue by removing skull and surrounding areas from MRI images.
Based on the CQ-CNN paper architecture for AD detection.
"""
import numpy as np
from typing import Tuple, Optional


def create_skullnet_model(input_shape: Tuple[int, int, int] = (128, 128, 1)):
    """
    Create SkullNet segmentation model using TensorFlow/Keras.
    
    Architecture based on U-Net with:
    - Encoder: 5 convolutional blocks (C1-C5)
    - Bottleneck: 8x8x512 features
    - Decoder: Transposed convolutions with skip connections
    - Output: 128x128x1 segmentation mask
    
    Args:
        input_shape: Input image shape (height, width, channels)
        
    Returns:
        Compiled Keras model
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, Model
    except ImportError:
        raise ImportError("TensorFlow required. Install with: pip install tensorflow-macos tensorflow-metal")
    
    inputs = layers.Input(shape=input_shape)
    
    # ===== ENCODER =====
    # Block C1: 128x128 -> 64x64, 32 filters
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    
    # Block C2: 64x64 -> 32x32, 64 filters
    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    
    # Block C3: 32x32 -> 16x16, 128 filters
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    # Block C4: 16x16 -> 8x8, 256 filters
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)
    
    # ===== BOTTLENECK =====
    # 8x8x512
    c5 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c5)
    
    # ===== DECODER =====
    # Block C6: 8x8 -> 16x16, 256 filters
    u6 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])  # Skip connection
    c6 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c6)
    
    # Block C7: 16x16 -> 32x32, 128 filters
    u7 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])  # Skip connection
    c7 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c7)
    
    # Block C8: 32x32 -> 64x64, 64 filters
    u8 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])  # Skip connection
    c8 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c8)
    
    # Block C9: 64x64 -> 128x128, 32 filters
    u9 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])  # Skip connection
    c9 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c9)
    
    # Output layer: 1x1 conv for binary segmentation
    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c9)
    
    model = Model(inputs=[inputs], outputs=[outputs])
    
    return model


def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Dice coefficient for segmentation evaluation.
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    """
    try:
        import tensorflow as tf
    except ImportError:
        # NumPy fallback
        y_true_f = y_true.flatten()
        y_pred_f = y_pred.flatten()
        intersection = np.sum(y_true_f * y_pred_f)
        return (2. * intersection + smooth) / (np.sum(y_true_f) + np.sum(y_pred_f) + smooth)
    
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred):
    """Dice loss = 1 - Dice coefficient."""
    return 1 - dice_coefficient(y_true, y_pred)


def iou_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Intersection over Union (IoU) coefficient.
    
    IoU = |A ∩ B| / |A ∪ B|
    """
    try:
        import tensorflow as tf
    except ImportError:
        y_true_f = y_true.flatten()
        y_pred_f = y_pred.flatten()
        intersection = np.sum(y_true_f * y_pred_f)
        union = np.sum(y_true_f) + np.sum(y_pred_f) - intersection
        return (intersection + smooth) / (union + smooth)
    
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


def compile_skullnet(model, learning_rate: float = 1e-4):
    """
    Compile SkullNet with appropriate loss and metrics.
    
    Args:
        model: SkullNet Keras model
        learning_rate: Learning rate for Adam optimizer
        
    Returns:
        Compiled model
    """
    try:
        import tensorflow as tf
    except ImportError:
        raise ImportError("TensorFlow required")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=[dice_coefficient, iou_coefficient]
    )
    
    return model


class SkullNet:
    """
    SkullNet class wrapper for easy model management.
    """
    
    def __init__(self, input_shape: Tuple[int, int, int] = (128, 128, 1)):
        self.input_shape = input_shape
        self.model = None
    
    def build(self):
        """Build and compile the model."""
        self.model = create_skullnet_model(self.input_shape)
        self.model = compile_skullnet(self.model)
        return self
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 30,
        batch_size: int = 16
    ):
        """
        Train SkullNet model.
        
        Args:
            X_train: Training images
            y_train: Training masks
            X_val: Validation images
            y_val: Validation masks
            epochs: Number of training epochs
            batch_size: Batch size
        """
        if self.model is None:
            self.build()
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        return history
    
    def predict(self, images: np.ndarray) -> np.ndarray:
        """Segment brain tissue from MRI images."""
        if self.model is None:
            raise ValueError("Model not trained. Call build() or load().")
        return self.model.predict(images)
    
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
