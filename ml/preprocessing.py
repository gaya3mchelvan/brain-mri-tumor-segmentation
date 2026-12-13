"""
Image Preprocessing pipeline for Brain MRI Slices.
Provides resizing, intensity normalization (Min-Max and Z-Score), and tensor formatting.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    Resize 2D slice to target dimensions (width, height) using bilinear interpolation.
    """
    if image.shape[:2] == (target_size[1], target_size[0]):
        return image.copy()
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)


def normalize_minmax(image: np.ndarray) -> np.ndarray:
    """
    Linear Min-Max normalization mapping pixel intensities to [0.0, 1.0].
    
    Formula: X_norm = (X - X_min) / (X_max - X_min)
    """
    img_float = image.astype(np.float32)
    min_val = np.min(img_float)
    max_val = np.max(img_float)
    
    if max_val - min_val > 1e-6:
        return (img_float - min_val) / (max_val - min_val)
    return np.zeros_like(img_float)


def normalize_zscore(image: np.ndarray) -> np.ndarray:
    """
    Z-Score Standardization (zero mean, unit variance) computed over brain tissue voxels.
    
    Formula: X_std = (X - mu) / sigma
    Maps back to [0.0, 1.0] via sigmoid/clipping for visual consistency.
    """
    img_float = image.astype(np.float32)
    # Consider voxels with positive intensity (brain tissue excluding background)
    brain_voxels = img_float[img_float > 0.05 * np.max(img_float)]
    
    if len(brain_voxels) > 10:
        mean = np.mean(brain_voxels)
        std = np.std(brain_voxels)
        if std > 1e-6:
            standardized = (img_float - mean) / std
            # Clip between -3 and +3 standard deviations and scale to [0, 1]
            clipped = np.clip(standardized, -3.0, 3.0)
            return (clipped + 3.0) / 6.0
            
    return normalize_minmax(img_float)


def preprocess_mri_slice(
    image: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    norm_method: str = "minmax"
) -> np.ndarray:
    """
    Executes complete 2D preprocessing: resizing followed by intensity normalization.
    
    Args:
        image: 2D or 3D input numpy array.
        target_size: (width, height) tuple, e.g. (128, 128) or (256, 256).
        norm_method: 'minmax' or 'zscore'.
        
    Returns:
        Preprocessed 2D numpy array [0.0, 1.0] of shape (height, width).
    """
    # Ensure 2D
    if image.ndim == 3:
        if image.shape[2] in (3, 4):
            image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            image = image[:, :, 0]
            
    # Resize
    resized = resize_image(image, target_size)
    
    # Normalize
    if norm_method == "zscore":
        normalized = normalize_zscore(resized)
    else:
        normalized = normalize_minmax(resized)
        
    return normalized
