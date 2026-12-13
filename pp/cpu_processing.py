"""
CPU-based Image Processing operations for Brain MRI Slices.
Provides sequential and vectorized pixel-wise normalization benchmarks.
"""

import time
import numpy as np
from typing import Tuple


def cpu_pixel_normalize_sequential(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Explicit sequential pixel-wise normalization simulating single-threaded CPU processing.
    Iterates through each pixel (x, y) to scale intensities to [0.0, 1.0].
    
    Returns:
        (normalized_image, execution_time_ms)
    """
    img = image.astype(np.float32)
    h, w = img.shape[:2]
    out = np.zeros((h, w), dtype=np.float32)
    
    start_time = time.perf_counter()
    
    # 1. Sequential min/max reduction
    min_val = float(img[0, 0])
    max_val = float(img[0, 0])
    for i in range(h):
        for j in range(w):
            val = float(img[i, j])
            if val < min_val:
                min_val = val
            if val > max_val:
                max_val = val
                
    # 2. Sequential pixel mapping
    diff = max_val - min_val
    if diff > 1e-7:
        for i in range(h):
            for j in range(w):
                out[i, j] = (float(img[i, j]) - min_val) / diff
    else:
        out.fill(0.0)
        
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000.0
    return out, latency_ms


def cpu_pixel_normalize_vectorized(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Vectorized NumPy CPU normalization using SIMD instructions.
    
    Returns:
        (normalized_image, execution_time_ms)
    """
    img = image.astype(np.float32)
    
    start_time = time.perf_counter()
    min_val = np.min(img)
    max_val = np.max(img)
    diff = max_val - min_val
    if diff > 1e-7:
        out = (img - min_val) / diff
    else:
        out = np.zeros_like(img)
        
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000.0
    return out, latency_ms
