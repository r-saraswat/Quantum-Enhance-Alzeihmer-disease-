"""
Cognitive Test Data Loader for Alzheimer's Disease Detection
Handles loading and processing of cognitive assessment results
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


class CognitiveLoader:
    """
    Loads and processes cognitive test results for AD prediction.
    Supports various standard cognitive assessments.
    """
    
    # Standard cognitive tests and their score ranges
    COGNITIVE_TESTS = {
        'mmse': {'min': 0, 'max': 30, 'description': 'Mini-Mental State Examination'},
        'moca': {'min': 0, 'max': 30, 'description': 'Montreal Cognitive Assessment'},
        'cdr': {'min': 0, 'max': 3, 'description': 'Clinical Dementia Rating'},
        'cdr_sob': {'min': 0, 'max': 18, 'description': 'CDR Sum of Boxes'},
        'adas_cog': {'min': 0, 'max': 70, 'description': 'AD Assessment Scale-Cognitive'},
        'digit_span_forward': {'min': 0, 'max': 14, 'description': 'Digit Span Forward'},
        'digit_span_backward': {'min': 0, 'max': 14, 'description': 'Digit Span Backward'},
        'trail_a': {'min': 0, 'max': 300, 'description': 'Trail Making Test A (seconds)'},
        'trail_b': {'min': 0, 'max': 300, 'description': 'Trail Making Test B (seconds)'},
        'boston_naming': {'min': 0, 'max': 60, 'description': 'Boston Naming Test'},
        'verbal_fluency_animals': {'min': 0, 'max': 50, 'description': 'Category Fluency - Animals'},
        'verbal_fluency_letters': {'min': 0, 'max': 50, 'description': 'Phonemic Fluency'},
        'clock_drawing': {'min': 0, 'max': 10, 'description': 'Clock Drawing Test'},
        'rey_immediate': {'min': 0, 'max': 36, 'description': 'Rey Figure Immediate Recall'},
        'rey_delayed': {'min': 0, 'max': 36, 'description': 'Rey Figure Delayed Recall'},
    }
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize Cognitive Test Loader.
        
        Args:
            data_dir: Path to cognitive test data directory
        """
        self.data_dir = Path(data_dir) if data_dir else None
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def load_csv(self, filepath: str, label_column: str = 'diagnosis') -> Tuple[np.ndarray, np.ndarray]:
        """
        Load cognitive test data from CSV file.
        
        Args:
            filepath: Path to CSV file
            label_column: Name of the diagnosis/label column
            
        Returns:
            Tuple of (features, labels)
        """
        df = pd.read_csv(filepath)
        
        # Get label column
        if label_column in df.columns:
            labels = df[label_column].values
            df = df.drop(columns=[label_column])
        else:
            logger.warning(f"Label column '{label_column}' not found. Using dummy labels.")
            labels = np.zeros(len(df))
        
        # Store feature names
        self.feature_names = df.columns.tolist()
        
        # Convert to numpy
        features = df.values.astype(np.float32)
        
        # Handle missing values
        features = np.nan_to_num(features, nan=0.0)
        
        return features, labels
    
    def normalize_scores(self, features: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize cognitive test scores using StandardScaler.
        
        Args:
            features: Raw cognitive test scores
            fit: Whether to fit the scaler (True for training, False for inference)
            
        Returns:
            Normalized features
        """
        if fit:
            return self.scaler.fit_transform(features)
        else:
            return self.scaler.transform(features)
    
    def validate_scores(self, features: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """
        Validate and clip cognitive test scores to their valid ranges.
        
        Args:
            features: Raw cognitive test scores
            feature_names: Names of the features/tests
            
        Returns:
            Validated features
        """
        validated = features.copy()
        
        for i, name in enumerate(feature_names):
            name_lower = name.lower().replace(' ', '_')
            if name_lower in self.COGNITIVE_TESTS:
                test_info = self.COGNITIVE_TESTS[name_lower]
                validated[:, i] = np.clip(validated[:, i], test_info['min'], test_info['max'])
        
        return validated
    
    def create_synthetic_data(self, n_samples: int = 100) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Create synthetic cognitive test data for testing pipeline.
        Simulates realistic cognitive profiles for AD vs non-AD patients.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Tuple of (features, labels, feature_names)
        """
        np.random.seed(42)
        
        # Define features to simulate
        feature_names = ['mmse', 'moca', 'cdr', 'cdr_sob', 'digit_span_forward', 
                        'digit_span_backward', 'trail_a', 'clock_drawing']
        
        features = []
        labels = []
        
        for i in range(n_samples):
            label = i % 2  # Alternating labels
            
            if label == 0:  # Non-demented
                sample = {
                    'mmse': np.random.normal(28, 1.5),
                    'moca': np.random.normal(26, 2),
                    'cdr': 0,
                    'cdr_sob': np.random.uniform(0, 0.5),
                    'digit_span_forward': np.random.normal(10, 1.5),
                    'digit_span_backward': np.random.normal(7, 1.5),
                    'trail_a': np.random.normal(35, 10),
                    'clock_drawing': np.random.normal(9, 0.5),
                }
            else:  # Moderate dementia
                sample = {
                    'mmse': np.random.normal(18, 3),
                    'moca': np.random.normal(16, 3),
                    'cdr': np.random.choice([1, 2], p=[0.6, 0.4]),
                    'cdr_sob': np.random.uniform(4, 12),
                    'digit_span_forward': np.random.normal(6, 1.5),
                    'digit_span_backward': np.random.normal(4, 1.5),
                    'trail_a': np.random.normal(90, 30),
                    'clock_drawing': np.random.normal(5, 2),
                }
            
            # Clip to valid ranges and create feature vector
            feature_vector = []
            for name in feature_names:
                value = sample[name]
                test_info = self.COGNITIVE_TESTS[name]
                value = np.clip(value, test_info['min'], test_info['max'])
                feature_vector.append(value)
            
            features.append(feature_vector)
            labels.append(label)
        
        self.feature_names = feature_names
        return np.array(features), np.array(labels), feature_names
    
    def extract_features_for_vqc(self, features: np.ndarray, n_output: int = 8) -> np.ndarray:
        """
        Reduce feature dimensionality to match VQC input requirements.
        Uses PCA or simple aggregation.
        
        Args:
            features: Normalized cognitive test features
            n_output: Number of output features for VQC
            
        Returns:
            Reduced feature vector
        """
        n_features = features.shape[1]
        
        if n_features <= n_output:
            # Pad with zeros if fewer features
            padded = np.zeros((features.shape[0], n_output))
            padded[:, :n_features] = features
            return padded
        
        elif n_features > n_output:
            # Use PCA for dimensionality reduction
            try:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=n_output)
                return pca.fit_transform(features)
            except ImportError:
                # Fallback: take first n_output features
                return features[:, :n_output]
        
        return features
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Get descriptions of loaded features."""
        descriptions = {}
        for name in self.feature_names:
            name_lower = name.lower().replace(' ', '_')
            if name_lower in self.COGNITIVE_TESTS:
                descriptions[name] = self.COGNITIVE_TESTS[name_lower]['description']
            else:
                descriptions[name] = name
        return descriptions
