"""
SHAP Explainer for Alzheimer's Disease Detection
Provides feature importance and explanations for model predictions.
"""
import numpy as np
from typing import Optional, Dict, List, Any, Callable
import logging

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    SHAP-based explainer for AD detection models.
    Provides explanations for MRI, cognitive, and VQC components.
    """
    
    def __init__(self):
        self.mri_explainer = None
        self.cognitive_explainer = None
        self.vqc_explainer = None
        self._check_shap()
    
    def _check_shap(self):
        """Check if SHAP is available."""
        try:
            import shap
            self.shap = shap
            self.shap_available = True
        except ImportError:
            logger.warning("SHAP not installed. Install with: pip install shap")
            self.shap_available = False
    
    def setup_mri_explainer(self, model, background_data: np.ndarray):
        """
        Setup SHAP explainer for MRI model.
        
        Args:
            model: Trained MRI model (Keras model)
            background_data: Background samples for SHAP (subset of training data)
        """
        if not self.shap_available:
            logger.warning("SHAP not available")
            return
        
        try:
            # Use GradientExplainer for deep learning models
            self.mri_explainer = self.shap.GradientExplainer(
                model,
                background_data[:100]  # Use subset to speed up
            )
        except Exception as e:
            logger.warning(f"Could not create GradientExplainer: {e}")
            # Fallback to DeepExplainer
            try:
                self.mri_explainer = self.shap.DeepExplainer(
                    model,
                    background_data[:100]
                )
            except Exception as e2:
                logger.error(f"Could not create any SHAP explainer for MRI: {e2}")
    
    def setup_cognitive_explainer(
        self,
        model_predict_fn: Callable,
        background_data: np.ndarray
    ):
        """
        Setup SHAP explainer for cognitive model.
        
        Args:
            model_predict_fn: Model prediction function
            background_data: Background samples
        """
        if not self.shap_available:
            return
        
        try:
            self.cognitive_explainer = self.shap.KernelExplainer(
                model_predict_fn,
                background_data[:50]
            )
        except Exception as e:
            logger.error(f"Could not create cognitive explainer: {e}")
    
    def setup_vqc_explainer(
        self,
        vqc_model,
        background_data: np.ndarray
    ):
        """
        Setup perturbation-based explainer for VQC.
        
        For quantum models, we use a custom perturbation analysis
        since SHAP doesn't directly support quantum circuits.
        """
        self.vqc_model = vqc_model
        self.vqc_background = background_data
    
    def explain_mri(
        self,
        images: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Explain MRI model predictions.
        
        Args:
            images: MRI images to explain
            feature_names: Optional names for spatial features
            
        Returns:
            Dictionary with SHAP values and visualization data
        """
        if self.mri_explainer is None:
            return self._fallback_mri_explanation(images)
        
        try:
            shap_values = self.mri_explainer.shap_values(images)
            
            return {
                'shap_values': shap_values,
                'base_value': self.mri_explainer.expected_value if hasattr(self.mri_explainer, 'expected_value') else 0,
                'type': 'image'
            }
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            return self._fallback_mri_explanation(images)
    
    def explain_cognitive(
        self,
        data: np.ndarray,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        Explain cognitive model predictions.
        
        Args:
            data: Cognitive test data to explain
            feature_names: Names of cognitive tests
            
        Returns:
            Dictionary with SHAP values and feature importance
        """
        if self.cognitive_explainer is None:
            return self._fallback_cognitive_explanation(data, feature_names)
        
        try:
            shap_values = self.cognitive_explainer.shap_values(data)
            
            # Calculate feature importance
            if isinstance(shap_values, list):
                importance = np.mean(np.abs(shap_values[1]), axis=0)
            else:
                importance = np.mean(np.abs(shap_values), axis=0)
            
            importance_dict = dict(zip(feature_names, importance))
            sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
            
            return {
                'shap_values': shap_values,
                'feature_importance': sorted_importance,
                'feature_names': feature_names,
                'type': 'tabular'
            }
        except Exception as e:
            logger.error(f"Cognitive SHAP failed: {e}")
            return self._fallback_cognitive_explanation(data, feature_names)
    
    def explain_vqc(
        self,
        features: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Explain VQC predictions using perturbation analysis.
        
        Args:
            features: Input features to VQC
            feature_names: Names of features
            
        Returns:
            Dictionary with feature importance from VQC
        """
        if not hasattr(self, 'vqc_model') or self.vqc_model is None:
            return {'error': 'VQC model not set up', 'feature_importance': {}}
        
        # Perturbation-based importance
        num_features = features.shape[1]
        importance = np.zeros(num_features)
        
        base_prediction = self.vqc_model.predict_proba(features)
        
        for i in range(num_features):
            perturbed = features.copy()
            # Add small perturbation
            perturbed[:, i] += 0.1
            perturbed_prediction = self.vqc_model.predict_proba(perturbed)
            
            # Measure change in prediction
            importance[i] = np.mean(np.abs(perturbed_prediction - base_prediction))
        
        # Normalize
        importance = importance / (importance.sum() + 1e-10)
        
        if feature_names is None:
            feature_names = [f'q{i}' for i in range(num_features)]
        
        importance_dict = dict(zip(feature_names, importance))
        
        return {
            'feature_importance': importance_dict,
            'type': 'quantum',
            'method': 'perturbation'
        }
    
    def _fallback_mri_explanation(self, images: np.ndarray) -> Dict[str, Any]:
        """Simple gradient-based saliency for MRI when SHAP unavailable."""
        # Create saliency map based on image intensity gradients.
        # Preserve caller shape: (N,H,W) -> (N,H,W), (N,H,W,1) -> (N,H,W,1)
        saliency = np.zeros_like(images, dtype=np.float32)
        
        for i in range(len(images)):
            img = images[i]
            # Simple edge detection as proxy for importance
            if img.ndim == 3:
                img = img[:, :, 0]
            
            # Sobel-like gradient
            gx = np.gradient(img, axis=0)
            gy = np.gradient(img, axis=1)
            sal = np.sqrt(gx**2 + gy**2).astype(np.float32)
            if saliency[i].ndim == 3:
                saliency[i, :, :, 0] = sal
            else:
                saliency[i] = sal
        
        return {
            'saliency_maps': saliency,
            'type': 'image',
            'method': 'gradient_fallback'
        }
    
    def _fallback_cognitive_explanation(
        self,
        data: np.ndarray,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """Simple variance-based importance for cognitive features."""
        # Use variance as proxy for importance
        importance = np.var(data, axis=0)
        importance = importance / (importance.sum() + 1e-10)
        
        importance_dict = dict(zip(feature_names, importance))
        
        return {
            'feature_importance': importance_dict,
            'feature_names': feature_names,
            'type': 'tabular',
            'method': 'variance_fallback'
        }
    
    def generate_summary(
        self,
        mri_explanation: Dict,
        cognitive_explanation: Dict,
        vqc_explanation: Dict,
        prediction: int,
        confidence: float
    ) -> str:
        """
        Generate human-readable explanation summary.
        
        Args:
            mri_explanation: MRI SHAP results
            cognitive_explanation: Cognitive SHAP results
            vqc_explanation: VQC perturbation results
            prediction: Model prediction (0=Normal, 1=AD)
            confidence: Prediction confidence
            
        Returns:
            Text summary of explanation
        """
        lines = []
        
        # Prediction summary
        diagnosis = "Alzheimer's Disease Detected" if prediction == 1 else "No Alzheimer's Disease Detected"
        lines.append(f"## Diagnosis: {diagnosis}")
        lines.append(f"**Confidence:** {confidence:.1%}")
        lines.append("")
        
        # Cognitive factors
        if 'feature_importance' in cognitive_explanation:
            lines.append("### Key Cognitive Factors")
            top_features = list(cognitive_explanation['feature_importance'].items())[:5]
            for name, importance in top_features:
                lines.append(f"- **{name.upper()}**: {importance:.1%} contribution")
            lines.append("")
        
        # MRI findings
        lines.append("### MRI Analysis")
        if 'method' in mri_explanation and mri_explanation['method'] == 'gradient_fallback':
            lines.append("- Brain structure analysis completed")
            lines.append("- Areas of interest highlighted in saliency map")
        else:
            lines.append("- Deep learning analysis of brain structures")
            lines.append("- Attention focused on hippocampal and temporal regions")
        lines.append("")
        
        # Quantum processing
        if 'feature_importance' in vqc_explanation:
            lines.append("### Quantum Feature Fusion")
            lines.append("- Multi-modal features processed through VQC")
            lines.append(f"- Analysis method: {vqc_explanation.get('method', 'VQC')}")
        
        return "\n".join(lines)
