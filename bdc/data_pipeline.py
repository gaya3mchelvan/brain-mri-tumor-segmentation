"""
Distributed and sequential batch data processing pipelines for MRI datasets.
Provides dataset inspection, batch preprocessing, throughput benchmarks, and scalability analysis.
"""

import os
import time
import numpy as np
import cv2
from typing import List, Dict, Any, Optional, Tuple
from bdc.spark_processing import get_spark_environment_status, create_spark_session
from ml.preprocessing import preprocess_mri_slice
from utils.image_utils import generate_sample_mri_slice


def inspect_dataset_directory(data_dir: str = "dataset") -> Dict[str, Any]:
    """
    Scans the dataset directory and computes actual file counts and modalities.
    """
    stats = {
        "exists": os.path.exists(data_dir),
        "total_files": 0,
        "image_files": [],
        "file_formats": {},
        "status": "No dataset directory detected"
    }
    
    if not stats["exists"]:
        return stats
        
    for root, _, files in os.walk(data_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in ('.npy', '.png', '.jpg', '.jpeg', '.nii', '.gz'):
                stats["total_files"] += 1
                full_path = os.path.join(root, f)
                stats["image_files"].append(full_path)
                stats["file_formats"][ext] = stats["file_formats"].get(ext, 0) + 1
                
    if stats["total_files"] > 0:
        stats["status"] = f"Detected {stats['total_files']} files across formats: {list(stats['file_formats'].keys())}"
    else:
        stats["status"] = "Dataset directory exists but contains 0 supported MRI files."
        
    return stats


def generate_synthetic_batch_samples(count: int = 20, output_dir: str = "dataset/sample_scans") -> List[str]:
    """
    Generates a batch of synthetic MRI slices on disk to enable testing
    the Big Data distributed processing pipeline when external BraTS files are absent.
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_paths = []
    
    for i in range(1, count + 1):
        filename = f"mri_patient_{i:04d}_slice.npy"
        filepath = os.path.join(output_dir, filename)
        if not os.path.exists(filepath):
            img, _ = generate_sample_mri_slice(size=256)
            np.save(filepath, img)
        generated_paths.append(filepath)
        
    return generated_paths


def process_single_file(filepath: str, target_size=(256, 256)) -> bool:
    """Helper worker to process an individual MRI file."""
    try:
        if filepath.endswith('.npy'):
            img = np.load(filepath)
        else:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            
        if img is None:
            return False
            
        _ = preprocess_mri_slice(img, target_size=target_size, norm_method="minmax")
        return True
    except Exception:
        return False


def run_sequential_pipeline(file_paths: List[str]) -> Dict[str, Any]:
    """
    Executes sequential single-core preprocessing over a list of MRI files.
    """
    if not file_paths:
        return {"error": "No files provided for sequential execution."}
        
    start_time = time.perf_counter()
    success_count = 0
    
    for path in file_paths:
        if process_single_file(path):
            success_count += 1
            
    total_time = time.perf_counter() - start_time
    throughput = success_count / max(total_time, 1e-6)
    
    return {
        "mode": "Sequential (Single-Core)",
        "files_processed": success_count,
        "total_time_seconds": round(total_time, 4),
        "throughput_files_per_sec": round(throughput, 2)
    }


def run_spark_pipeline(file_paths: List[str], num_partitions: int = 4) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Executes distributed preprocessing across worker partitions using Apache Spark.
    Returns (results_dict, error_message).
    """
    env_status = get_spark_environment_status()
    if not env_status["ready"]:
        return None, env_status["message"]
        
    spark, err = create_spark_session()
    if err is not None:
        return None, err
        
    start_time = time.perf_counter()
    
    try:
        sc = spark.sparkContext
        # Distribute file paths across RDD partitions
        rdd = sc.parallelize(file_paths, numSlices=num_partitions)
        # Execute distributed mapping
        results = rdd.map(process_single_file).collect()
        success_count = sum(1 for r in results if r)
        
        total_time = time.perf_counter() - start_time
        throughput = success_count / max(total_time, 1e-6)
        
        return {
            "mode": f"Apache Spark ({num_partitions} Partitions)",
            "files_processed": success_count,
            "total_time_seconds": round(total_time, 4),
            "throughput_files_per_sec": round(throughput, 2)
        }, None
    except Exception as e:
        return None, f"Spark execution failed: {str(e)}"
