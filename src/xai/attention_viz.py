"""
Attention Visualization for Alzheimer's Disease Detection
Creates visual explanations of what the model focuses on in MRI images.
"""
import numpy as np
from typing import Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


class AttentionVisualizer:
    """
    Visualizes model attention and important regions in brain MRI.
    """
    
    # Brain regions of interest for AD
    AD_REGIONS = {
        'hippocampus': 'Memory formation',
        'entorhinal_cortex': 'Memory and navigation',
        'temporal_lobe': 'Language and memory',
        'parietal_lobe': 'Spatial awareness',
        'frontal_lobe': 'Executive function'
    }
    
    def __init__(self):
        self._check_dependencies()
    
    def _check_dependencies(self):
        """Check visualization dependencies."""
        try:
            import matplotlib.pyplot as plt
            self.plt = plt
            self.matplotlib_available = True
        except ImportError:
            logger.warning("matplotlib not available")
            self.matplotlib_available = False
    
    def create_attention_map(
        self,
        image: np.ndarray,
        saliency: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Create attention map overlay on MRI image.
        
        Args:
            image: Original MRI image (H, W) or (H, W, 1)
            saliency: Saliency/attention values (H, W)
            normalize: Whether to normalize saliency
            
        Returns:
            Attention map (H, W)
        """
        if image.ndim == 3:
            image = image[:, :, 0]
        
        if normalize:
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-10)
        
        return saliency
    
    def create_heatmap_overlay(
        self,
        image: np.ndarray,
        attention: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Create heatmap overlay on MRI image.
        
        Args:
            image: Original grayscale MRI (H, W)
            attention: Attention map (H, W)
            alpha: Transparency of overlay
            
        Returns:
            RGB overlay image (H, W, 3)
        """
        if image.ndim == 3:
            image = image[:, :, 0]
        
        # Normalize image to 0-1
        image_norm = (image - image.min()) / (image.max() - image.min() + 1e-10)
        
        # Normalize attention
        attention_norm = (attention - attention.min()) / (attention.max() - attention.min() + 1e-10)
        
        # Create RGB heatmap (red-yellow colormap)
        heatmap = np.zeros((*attention.shape, 3))
        heatmap[:, :, 0] = attention_norm  # Red channel
        heatmap[:, :, 1] = attention_norm * 0.5  # Green channel (for yellow)
        
        # Create grayscale RGB
        image_rgb = np.stack([image_norm, image_norm, image_norm], axis=-1)
        
        # Blend
        overlay = image_rgb * (1 - alpha * attention_norm[:, :, np.newaxis]) + heatmap * alpha
        overlay = np.clip(overlay, 0, 1)
        
        return overlay
    
    def extract_grad_cam(
        self,
        model,
        image: np.ndarray,
        layer_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Extract Grad-CAM attention from CNN model.
        
        Args:
            model: Keras CNN model
            image: Input image (H, W, 1)
            layer_name: Name of target layer for Grad-CAM
            
        Returns:
            Grad-CAM attention map (H, W)
        """
        try:
            import tensorflow as tf
        except ImportError:
            return self._simple_gradient_saliency(image)
        
        # Find last conv layer if not specified
        if layer_name is None:
            for layer in reversed(model.layers):
                if 'conv' in layer.name.lower():
                    layer_name = layer.name
                    break
        
        if layer_name is None:
            return self._simple_gradient_saliency(image)
        
        try:
            # Create gradient model
            grad_model = tf.keras.models.Model(
                [model.inputs],
                [model.get_layer(layer_name).output, model.output]
            )
            
            # Compute gradients
            with tf.GradientTape() as tape:
                conv_output, predictions = grad_model(image[np.newaxis, ...])
                class_idx = tf.argmax(predictions[0])
                loss = predictions[:, class_idx]
            
            grads = tape.gradient(loss, conv_output)
            
            # Global average pooling of gradients
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Weight feature maps
            conv_output = conv_output[0]
            heatmap = conv_output @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            
            # ReLU and normalize
            heatmap = tf.maximum(heatmap, 0)
            heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
            
            # Resize to original image size
            heatmap = tf.image.resize(
                heatmap[..., tf.newaxis],
                (image.shape[0], image.shape[1])
            )
            
            return heatmap.numpy()[:, :, 0]
            
        except Exception as e:
            logger.warning(f"Grad-CAM failed: {e}")
            return self._simple_gradient_saliency(image)
    
    def _simple_gradient_saliency(self, image: np.ndarray) -> np.ndarray:
        """Fallback: simple gradient-based saliency."""
        if image.ndim == 3:
            image = image[:, :, 0]
        
        gx = np.gradient(image, axis=0)
        gy = np.gradient(image, axis=1)
        
        return np.sqrt(gx**2 + gy**2)
    
    def highlight_brain_regions(
        self,
        attention_map: np.ndarray,
        threshold: float = 0.5
    ) -> List[dict]:
        """
        Identify and describe highlighted brain regions.
        
        This is a simplified version - in practice would use atlas-based
        registration for accurate region identification.
        
        Args:
            attention_map: Attention/saliency map
            threshold: Threshold for significant attention
            
        Returns:
            List of identified regions with descriptions
        """
        regions = []
        
        h, w = attention_map.shape
        
        # Divide into brain quadrants (simplified)
        quadrants = {
            'frontal': (0, h//3, 0, w),
            'temporal_left': (h//3, 2*h//3, 0, w//2),
            'temporal_right': (h//3, 2*h//3, w//2, w),
            'posterior': (2*h//3, h, 0, w),
        }
        
        for region_name, (y1, y2, x1, x2) in quadrants.items():
            region_attention = attention_map[y1:y2, x1:x2]
            mean_attention = np.mean(region_attention)
            max_attention = np.max(region_attention)
            
            if mean_attention > threshold * 0.5 or max_attention > threshold:
                regions.append({
                    'region': region_name,
                    'mean_attention': float(mean_attention),
                    'max_attention': float(max_attention),
                    'significance': 'high' if max_attention > threshold else 'moderate'
                })
        
        return sorted(regions, key=lambda x: x['max_attention'], reverse=True)
    
    def plot_attention(
        self,
        image: np.ndarray,
        attention: np.ndarray,
        save_path: Optional[str] = None,
        title: str = "Brain MRI Attention Map"
    ):
        """
        Plot attention visualization.
        
        Args:
            image: Original MRI image
            attention: Attention map
            save_path: Optional path to save figure
            title: Plot title
        """
        if not self.matplotlib_available:
            logger.warning("matplotlib not available for plotting")
            return
        
        fig, axes = self.plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        img_display = image[:, :, 0] if image.ndim == 3 else image
        axes[0].imshow(img_display, cmap='gray')
        axes[0].set_title('Original MRI')
        axes[0].axis('off')
        
        # Attention map
        axes[1].imshow(attention, cmap='hot')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        
        # Overlay
        overlay = self.create_heatmap_overlay(image, attention)
        axes[2].imshow(overlay)
        axes[2].set_title('Attention Overlay')
        axes[2].axis('off')
        
        self.plt.suptitle(title)
        self.plt.tight_layout()
        
        if save_path:
            self.plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved attention visualization to {save_path}")
        
        return fig
    
    def plot_batch_attention(
        self,
        images: np.ndarray,
        attentions: np.ndarray,
        predictions: np.ndarray,
        max_samples: int = 8,
        save_path: Optional[str] = None
    ):
        """
        Plot attention maps for multiple samples.
        """
        if not self.matplotlib_available:
            return
        
        n_samples = min(len(images), max_samples)
        fig, axes = self.plt.subplots(2, n_samples, figsize=(3*n_samples, 6))
        
        for i in range(n_samples):
            img = images[i, :, :, 0] if images[i].ndim == 3 else images[i]
            att = attentions[i] if attentions[i].ndim == 2 else attentions[i, :, :, 0]
            pred = predictions[i]
            
            # Original
            axes[0, i].imshow(img, cmap='gray')
            axes[0, i].axis('off')
            
            # Overlay
            overlay = self.create_heatmap_overlay(img, att)
            axes[1, i].imshow(overlay)
            axes[1, i].set_title(f"{'AD' if pred else 'Normal'}", fontsize=10)
            axes[1, i].axis('off')
        
        if n_samples > 1:
            axes[0, 0].set_ylabel('Original', fontsize=12)
            axes[1, 0].set_ylabel('Attention', fontsize=12)
        
        self.plt.tight_layout()
        
        if save_path:
            self.plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
