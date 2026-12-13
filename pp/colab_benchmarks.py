"""
Loader and validator for Google Colab Parallel Programming benchmark results (pp/PP_Results/)
and optional JSON records. Strictly reads recorded experimental files without fabricating numbers.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PP_RESULTS_DIR = os.path.join(PROJECT_ROOT, "pp", "PP_Results")
COLAB_BENCHMARK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colab_benchmarks.json")

COLAB_ENV_CONTEXT: Dict[str, Any] = {
    "platform": "Google Colab",
    "cpu_model": "Intel Xeon CPU @ 2.00 GHz",
    "cpu_cores_physical": 1,
    "cpu_cores_logical": 2,
    "gpu_model": "NVIDIA Tesla T4",
    "gpu_vram_gb": 14.56,
}

EXPECTED_CSV_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "consolidated": {
        "filename": "consolidated_performance_analysis.csv",
        "required_cols": [
            "Experiment Category",
            "Workload Parameter",
            "Baseline Metric Time (ms)",
            "Optimized Metric Time (ms)",
            "Computed Speedup Factor (x)",
            "Additional Parameter Info",
        ],
        "numeric_cols": [
            "Baseline Metric Time (ms)",
            "Optimized Metric Time (ms)",
            "Computed Speedup Factor (x)",
        ],
    },
    "cpu_opt": {
        "filename": "cpu_optimization_results.csv",
        "required_cols": [
            "Matrix Size",
            "C++ Scalar (ms)",
            "AVX2 SIMD (ms)",
            "SIMD Speedup (x)",
            "SIMD Improvement (%)",
            "OpenMP 1T (ms)",
            "OpenMP 2T (ms)",
            "OpenMP Speedup (x)",
            "OpenMP Efficiency (%)",
            "OpenMP Improvement (%)",
        ],
        "numeric_cols": [
            "C++ Scalar (ms)",
            "AVX2 SIMD (ms)",
            "SIMD Speedup (x)",
            "SIMD Improvement (%)",
            "OpenMP 1T (ms)",
            "OpenMP 2T (ms)",
            "OpenMP Speedup (x)",
            "OpenMP Efficiency (%)",
            "OpenMP Improvement (%)",
        ],
    },
    "gpu_opt": {
        "filename": "gpu_optimization_results.csv",
        "required_cols": [
            "Matrix Size",
            "Basic CUDA (ms)",
            "Shared CUDA (ms)",
            "Shared Speedup (x)",
            "Shared Improvement (%)",
        ],
        "numeric_cols": [
            "Basic CUDA (ms)",
            "Shared CUDA (ms)",
            "Shared Speedup (x)",
            "Shared Improvement (%)",
        ],
    },
    "vector_add": {
        "filename": "vector_addition_results.csv",
        "required_cols": [
            "Vector Size",
            "CPU Seq (ms)",
            "GPU Kernel (ms)",
            "GPU Pipeline (ms)",
            "Kernel Speedup (x)",
            "Pipeline Speedup (x)",
            "Kernel Imp (%)",
            "Pipeline Imp (%)",
        ],
        "numeric_cols": [
            "CPU Seq (ms)",
            "GPU Kernel (ms)",
            "GPU Pipeline (ms)",
            "Kernel Speedup (x)",
            "Pipeline Speedup (x)",
            "Kernel Imp (%)",
            "Pipeline Imp (%)",
        ],
    },
}

EXPECTED_PNG_FILES: Dict[str, str] = {
    "simd": "simd_comparison.png",
    "openmp": "openmp_scalability.png",
    "cuda": "cuda_comparison.png",
    "vector_add": "vector_addition_comparison.png",
    "speedup": "speedup_comparison.png",
    "combined": "pp_combined_performance_analysis.png",
}


def load_pp_results_bundle(results_dir: str = PP_RESULTS_DIR) -> Dict[str, Any]:
    """
    Loads and validates all CSV datasets and PNG visualizations from pp/PP_Results/.
    Never fabricates missing files or rows; reports explicit validation errors/warnings.
    """
    bundle: Dict[str, Any] = {
        "results_dir": results_dir,
        "environment": COLAB_ENV_CONTEXT.copy(),
        "dataframes": {},
        "images": {},
        "errors": [],
        "warnings": [],
        "ready": False,
    }

    if not os.path.exists(results_dir):
        bundle["errors"].append(f"PP results directory not found: '{os.path.relpath(results_dir, PROJECT_ROOT)}'.")
        return bundle

    # Load and validate each CSV
    for key, spec in EXPECTED_CSV_SCHEMAS.items():
        fname = spec["filename"]
        fpath = os.path.join(results_dir, fname)
        if not os.path.exists(fpath):
            bundle["errors"].append(f"Missing expected CSV file: '{fname}'.")
            continue

        try:
            df = pd.read_csv(fpath)
        except Exception as e:
            bundle["errors"].append(f"Failed to read '{fname}': {e}")
            continue

        if df.empty:
            bundle["errors"].append(f"CSV file '{fname}' is empty (0 rows).")
            continue

        missing_cols = [c for c in spec["required_cols"] if c not in df.columns]
        if missing_cols:
            bundle["errors"].append(f"CSV '{fname}' is missing expected columns: {missing_cols}")
            continue

        invalid_num = False
        for ncol in spec["numeric_cols"]:
            coerced = pd.to_numeric(df[ncol], errors="coerce")
            if coerced.isna().any() or not np.isfinite(coerced.to_numpy(dtype=float)).all():
                bundle["errors"].append(f"CSV '{fname}' contains invalid or non-finite values in column '{ncol}'.")
                invalid_num = True
                break
            df[ncol] = coerced

        if not invalid_num:
            bundle["dataframes"][key] = df

    # Validate expected PNG visualizations
    for img_key, img_name in EXPECTED_PNG_FILES.items():
        ipath = os.path.join(results_dir, img_name)
        if os.path.exists(ipath) and os.path.getsize(ipath) > 0:
            bundle["images"][img_key] = ipath
        else:
            bundle["warnings"].append(f"Supporting visualization missing or empty: '{img_name}'.")

    bundle["ready"] = len(bundle["dataframes"]) == len(EXPECTED_CSV_SCHEMAS) and len(bundle["errors"]) == 0
    return bundle


def load_colab_benchmarks(filepath: str = COLAB_BENCHMARK_PATH) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Loads recorded Google Colab Tesla T4 JSON benchmark metadata from disk (legacy/optional helper).
    """
    default_payload: Dict[str, Any] = {
        "environment": {
            "platform": "Google Colab",
            "gpu_model": "NVIDIA Tesla T4",
            "vram_gb": 14.56,
            "notes": "External recorded benchmarks executed on Google Colab."
        },
        "status": "awaiting_recorded_data",
        "parts": []
    }

    if not os.path.exists(filepath):
        return default_payload, None

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default_payload, "Invalid Colab benchmark JSON structure: expected a JSON object."
        data.setdefault("environment", default_payload["environment"])
        data.setdefault("parts", [])
        return data, None
    except Exception as e:
        return default_payload, f"Failed to load Colab benchmark file: {str(e)}"


def save_colab_benchmarks(payload: Dict[str, Any], filepath: str = COLAB_BENCHMARK_PATH) -> Tuple[bool, str]:
    """Validates and saves recorded Google Colab benchmark results to JSON."""
    if not isinstance(payload, dict) or not isinstance(payload.get("parts"), list):
        return False, "Payload must be a JSON object containing a 'parts' list."
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return True, f"Saved {len(payload['parts'])} recorded benchmark part(s) to {os.path.basename(filepath)}."
    except Exception as e:
        return False, f"Failed to save benchmark JSON: {str(e)}"
