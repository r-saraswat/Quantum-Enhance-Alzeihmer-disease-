"""
Data Preprocessing Utilities
Common preprocessing functions for MRI and cognitive data
"""
import numpy as np
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    Data preprocessing utilities for Alzheimer's detection pipeline.
    """
    
    @staticmethod
    def normalize_0_1(data: np.ndarray) -> np.ndarray:
        """Normalize data to 0-1 range."""
        min_val = data.min()
        max_val = data.max()
        if max_val - min_val > 0:
            return (data - min_val) / (max_val - min_val)
        return data
    
    @staticmethod
    def normalize_minus1_1(data: np.ndarray) -> np.ndarray:
        """Normalize data to -1 to 1 range (suitable for quantum encoding)."""
        data_01 = Preprocessor.normalize_0_1(data)
        return 2 * data_01 - 1
    
    @staticmethod
    def apply_data_augmentation(
        images: np.ndarray,
        labels: np.ndarray,
        augment_factor: int = 2
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply data augmentation for MRI images.
        
        Args:
            images: Input images (N, H, W) or (N, H, W, C)
            labels: Corresponding labels
            augment_factor: How many augmented copies per original
            
        Returns:
            Augmented images and labels
        """
        augmented_images = [images]
        augmented_labels = [labels]
        
        for _ in range(augment_factor - 1):
            # Random horizontal flip
            flipped = np.flip(images, axis=-1 if images.ndim == 3 else -2)
            augmented_images.append(flipped)
            augmented_labels.append(labels)
            
            # Add small rotation (simulate slight variations)
            # Using simple noise addition as rotation requires scipy
            noisy = images + np.random.normal(0, 0.02, images.shape)
            noisy = np.clip(noisy, 0, 1)
            augmented_images.append(noisy)
            augmented_labels.append(labels)
        
        return np.concatenate(augmented_images[:augment_factor]), np.concatenate(augmented_labels[:augment_factor])
    
    @staticmethod
    def create_train_val_test_split(
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Features
            y: Labels
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            random_state: Random seed for reproducibility
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        # First split: train vs (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(val_ratio + test_ratio), 
            random_state=random_state, stratify=y
        )
        
        # Second split: val vs test
        val_test_ratio = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - val_test_ratio),
            random_state=random_state, stratify=y_temp
        )
        
        logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    @staticmethod
    def add_channel_dimension(images: np.ndarray) -> np.ndarray:
        """Add channel dimension for CNN input (grayscale)."""
        if images.ndim == 3:
            return np.expand_dims(images, axis=-1)
        return images
    
    @staticmethod
    def encode_for_vqc(features: np.ndarray, encoding: str = 'angle') -> np.ndarray:
        """
        Encode features for quantum circuit input.
        
        Args:
            features: Input features
            encoding: 'angle' for angle encoding (features become rotation angles)
            
        Returns:
            Encoded features suitable for quantum circuit
        """
        if encoding == 'angle':
            # Normalize to [0, 2π] for rotation gates
            normalized = Preprocessor.normalize_0_1(features)
            return normalized * 2 * np.pi
        else:
            return features
    
    @staticmethod
    def balance_classes(
        X: np.ndarray,
        y: np.ndarray,
        strategy: str = 'oversample'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance imbalanced classes.
        
        Args:
            X: Features
            y: Labels
            strategy: 'oversample' minority class or 'undersample' majority
            
        Returns:
            Balanced X, y
        """
        from collections import Counter
        
        class_counts = Counter(y)
        majority_class = max(class_counts, key=class_counts.get)
        minority_class = min(class_counts, key=class_counts.get)
        
        majority_count = class_counts[majority_class]
        minority_count = class_counts[minority_class]
        
        if strategy == 'oversample':
            # Oversample minority class
            minority_mask = y == minority_class
            X_minority = X[minority_mask]
            y_minority = y[minority_mask]
            
            # Repeat minority samples
            repeat_times = majority_count // minority_count
            remainder = majority_count % minority_count
            
            X_oversampled = np.concatenate([
                X[~minority_mask],
                np.tile(X_minority, (repeat_times, *([1] * (X.ndim - 1)))),
                X_minority[:remainder]
            ])
            y_oversampled = np.concatenate([
                y[~minority_mask],
                np.tile(y_minority, repeat_times),
                y_minority[:remainder]
            ])
            
            # Shuffle
            perm = np.random.permutation(len(X_oversampled))
            return X_oversampled[perm], y_oversampled[perm]
        
        elif strategy == 'undersample':
            # Undersample majority class
            majority_mask = y == majority_class
            minority_mask = ~majority_mask
            
            X_majority = X[majority_mask]
            y_majority = y[majority_mask]
            
            # Random sample from majority
            indices = np.random.choice(len(X_majority), minority_count, replace=False)
            
            X_balanced = np.concatenate([X_majority[indices], X[minority_mask]])
            y_balanced = np.concatenate([y_majority[indices], y[minority_mask]])
            
            # Shuffle
            perm = np.random.permutation(len(X_balanced))
            return X_balanced[perm], y_balanced[perm]
        
        return X, y
