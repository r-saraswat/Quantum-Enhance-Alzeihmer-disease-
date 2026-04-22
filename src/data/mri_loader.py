"""
MRI Data Loader for Alzheimer's Disease Detection
Handles loading and processing of NIfTI/DICOM MRI brain scans
"""
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)


class MRILoader:
    """
    Loads and processes MRI brain scan data from various formats.
    Supports OASIS-2, ADNI, and custom datasets.
    """
    
    def __init__(self, data_dir: str, image_size: Tuple[int, int] = (128, 128)):
        """
        Initialize MRI Loader.
        
        Args:
            data_dir: Path to the MRI data directory
            image_size: Target image size (height, width) for resizing
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self._check_dependencies()
    
    def _check_dependencies(self):
        """Check if required neuroimaging libraries are available."""
        try:
            import nibabel as nib
            self.nib = nib
        except ImportError:
            logger.warning("nibabel not installed. Install with: pip install nibabel")
            self.nib = None
    
    def load_nifti_volume(self, filepath: str) -> np.ndarray:
        """
        Load a 3D NIfTI volume.
        
        Args:
            filepath: Path to .nii or .nii.gz file
            
        Returns:
            3D numpy array of the MRI volume
        """
        if self.nib is None:
            raise ImportError("nibabel is required for loading NIfTI files")
        
        img = self.nib.load(filepath)
        data = img.get_fdata()
        logger.info(f"Loaded volume with shape: {data.shape}")
        return data
    
    def convert_3d_to_2d(
        self, 
        volume: np.ndarray,
        plane: str = 'axial',
        num_slices: int = 15,
        k1: int = 10,
        k2: int = 18
    ) -> List[np.ndarray]:
        """
        Convert 3D MRI volume to 2D slices using the paper's method.
        
        Implementation of Equation 2 from CQ-CNN paper:
        n_slices = ceil(m/i) - (k1 + k2)
        
        Args:
            volume: 3D numpy array
            plane: 'axial', 'coronal', or 'sagittal'
            num_slices: Target number of slices to extract
            k1: Slices to exclude from beginning
            k2: Slices to exclude from end
            
        Returns:
            List of 2D numpy arrays
        """
        # Get total slices based on plane
        if plane == 'axial':
            m = volume.shape[2]
            axis = 2
        elif plane == 'coronal':
            m = volume.shape[1]
            axis = 1
        else:  # sagittal
            m = volume.shape[0]
            axis = 0
        
        # Calculate interval (Equation 1)
        i = m // num_slices
        
        # Calculate valid slice indices
        start_idx = k1
        end_idx = m - k2
        
        # Extract slices at regular intervals
        slice_indices = np.linspace(start_idx, end_idx, num_slices, dtype=int)
        
        slices = []
        for idx in slice_indices:
            if plane == 'axial':
                slice_2d = volume[:, :, idx]
            elif plane == 'coronal':
                slice_2d = volume[:, idx, :]
            else:
                slice_2d = volume[idx, :, :]
            
            # Resize to target size
            slice_2d = self._resize_image(slice_2d)
            slices.append(slice_2d)
        
        return slices
    
    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize 2D image to target size."""
        try:
            from PIL import Image
            img = Image.fromarray(image.astype(np.float32))
            img = img.resize(self.image_size, Image.BILINEAR)
            return np.array(img)
        except ImportError:
            # Fallback to simple resize
            return image
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to 0-1 range."""
        min_val = image.min()
        max_val = image.max()
        if max_val - min_val > 0:
            return (image - min_val) / (max_val - min_val)
        return image
    
    def load_dataset(
        self, 
        subset: str = 'all',
        planes: List[str] = ['axial', 'coronal', 'sagittal']
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load complete dataset for training/testing.
        
        Args:
            subset: 'train', 'test', or 'all'
            planes: List of planes to extract
            
        Returns:
            Tuple of (images, labels)
        """
        images = []
        labels = []
        
        # Look for non-demented and demented directories
        for label, class_name in enumerate(['non_demented', 'moderate_demented']):
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                logger.warning(f"Directory not found: {class_dir}")
                continue
            
            for file_path in class_dir.glob('*.nii*'):
                try:
                    volume = self.load_nifti_volume(str(file_path))
                    for plane in planes:
                        slices = self.convert_3d_to_2d(volume, plane=plane)
                        for slice_2d in slices:
                            normalized = self.normalize(slice_2d)
                            images.append(normalized)
                            labels.append(label)
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        return np.array(images), np.array(labels)
    
    def create_synthetic_samples(self, n_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create synthetic MRI-like samples for testing pipeline.
        Useful when actual MRI data is not available.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Tuple of (images, labels)
        """
        np.random.seed(42)
        images = []
        labels = []
        
        for i in range(n_samples):
            # Create base brain-like structure
            img = np.zeros(self.image_size)
            
            # Add elliptical "brain" shape
            center_x, center_y = self.image_size[0] // 2, self.image_size[1] // 2
            for x in range(self.image_size[0]):
                for y in range(self.image_size[1]):
                    # Brain boundary
                    dist = ((x - center_x) / 50) ** 2 + ((y - center_y) / 40) ** 2
                    if dist < 1:
                        # Add intensity based on position (simulating tissue)
                        img[x, y] = 0.5 + 0.3 * np.exp(-dist * 2)
                        
            # Add random noise
            img += np.random.normal(0, 0.05, self.image_size)
            
            # For "demented" samples, add atrophy simulation
            label = i % 2  # Alternating labels
            if label == 1:  # Demented
                # Simulate hippocampal atrophy
                atrophy_center = (center_x + 20, center_y - 10)
                for x in range(self.image_size[0]):
                    for y in range(self.image_size[1]):
                        dist = ((x - atrophy_center[0]) / 15) ** 2 + ((y - atrophy_center[1]) / 10) ** 2
                        if dist < 1:
                            img[x, y] *= 0.5  # Reduce intensity
            
            img = np.clip(img, 0, 1)
            images.append(img)
            labels.append(label)
        
        return np.array(images), np.array(labels)
