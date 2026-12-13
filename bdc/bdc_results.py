"""
Loader and validator for completed Big Data Computing (BDC) experimental results
stored under bdc/BDC_Results/. Reads actual CSV and PNG files without fabricating
or rerunning experiments.
"""

import os
from typing import Any, Dict, List
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BDC_RESULTS_DIR = os.path.join(PROJECT_ROOT, "bdc", "BDC_Results")

BDC_ENV_CONTEXT: Dict[str, Any] = {
    "platform": "Google Colab",
    "spark_master": "local[*]",
    "cluster_note": (
        "Executed using PySpark DataFrames in Spark local[*] single-machine mode "
        "(all local virtual CPU cores on one host), NOT a multi-node distributed cluster."
    ),
    "source_path": "/content/drive/MyDrive/BraTS-Africa",
}

EXPECTED_CSV_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "dataset_overview": {
        "filename": "bdc_dataset_overview.csv",
        "required_cols": ["Metric", "Value"],
        "numeric_cols": ["Value"],
    },
    "performance_summary": {
        "filename": "bdc_performance_summary.csv",
        "required_cols": ["Metric / Metric Parameter", "Value"],
        "numeric_cols": [],
    },
    "results_summary": {
        "filename": "bdc_results_summary.csv",
        "required_cols": ["Category", "Metric", "Value", "Observations"],
        "numeric_cols": ["Value"],
    },
    "performance_comparison": {
        "filename": "performance_comparison.csv",
        "required_cols": ["metric", "value"],
        "numeric_cols": ["value"],
    },
    "sequential_summary": {
        "filename": "sequential_processing_summary.csv",
        "required_cols": ["metric", "value"],
        "numeric_cols": ["value"],
    },
    "sequential_matched": {
        "filename": "sequential_matched_summary.csv",
        "required_cols": ["metric", "value"],
        "numeric_cols": ["value"],
    },
    "spark_summary": {
        "filename": "spark_processing_summary.csv",
        "required_cols": ["metric", "value"],
        "numeric_cols": ["value"],
    },
    "seq_extensions": {
        "filename": "sequential_extension_analysis.csv",
        "required_cols": ["extension", "file_count", "total_size_mb"],
        "numeric_cols": ["file_count", "total_size_mb"],
    },
    "spark_extensions": {
        "filename": "spark_extension_analysis.csv",
        "required_cols": ["extension", "file_count", "total_size_mb"],
        "numeric_cols": ["file_count", "total_size_mb"],
    },
    "seq_folders": {
        "filename": "sequential_folder_analysis.csv",
        "required_cols": ["folder_id", "file_count", "total_size_mb"],
        "numeric_cols": ["file_count", "total_size_mb"],
    },
    "spark_folders": {
        "filename": "spark_folder_analysis.csv",
        "required_cols": ["folder_id", "file_count", "total_size_mb"],
        "numeric_cols": ["file_count", "total_size_mb"],
    },
    "spark_partition": {
        "filename": "spark_partition_analysis.csv",
        "required_cols": [
            "default_partition_count",
            "tested_partition_count",
            "execution_time_seconds",
            "throughput_files_per_second",
        ],
        "numeric_cols": [
            "default_partition_count",
            "tested_partition_count",
            "execution_time_seconds",
            "throughput_files_per_second",
        ],
    },
    "partition_scalability": {
        "filename": "partition_scalability_analysis.csv",
        "required_cols": [
            "partition_count",
            "execution_time_seconds",
            "throughput_files_per_second",
        ],
        "numeric_cols": [
            "partition_count",
            "execution_time_seconds",
            "throughput_files_per_second",
        ],
    },
    "scalability": {
        "filename": "scalability_analysis.csv",
        "required_cols": [
            "workload_size",
            "sequential_execution_time_seconds",
            "spark_execution_time_seconds",
            "sequential_throughput_files_per_second",
            "spark_throughput_files_per_second",
            "spark_speedup_ratio",
        ],
        "numeric_cols": [
            "workload_size",
            "sequential_execution_time_seconds",
            "spark_execution_time_seconds",
            "sequential_throughput_files_per_second",
            "spark_throughput_files_per_second",
            "spark_speedup_ratio",
        ],
    },
    "metadata_inventory": {
        "filename": "metadata_inventory.csv",
        "required_cols": [
            "folder_id",
            "file_name",
            "extension",
            "file_path",
            "size_bytes",
            "size_mb",
        ],
        "numeric_cols": ["size_bytes", "size_mb"],
    },
}

EXPECTED_PNG_FILES: Dict[str, Dict[str, str]] = {
    "sequential_spark_comparison": {
        "filename": "bdc_sequential_spark_comparison.png",
        "title": "Sequential Pandas vs Spark (local[*]) Execution Overview",
    },
    "performance_comparison": {
        "filename": "performance_comparison.png",
        "title": "Execution Time Comparison (Pandas vs Spark local[*])",
    },
    "throughput_comparison": {
        "filename": "throughput_comparison.png",
        "title": "Processing Throughput Comparison (Files / Second)",
    },
    "speedup_analysis": {
        "filename": "speedup_analysis.png",
        "title": "Spark Speedup Ratio Analysis",
    },
    "extension_visualization": {
        "filename": "bdc_extension_visualization.png",
        "title": "Dataset File Extension Distribution & Storage Breakdown",
    },
    "folder_visualization": {
        "filename": "bdc_folder_visualization.png",
        "title": "Cohort Folder Distribution & Storage Breakdown",
    },
    "partition_comparison": {
        "filename": "bdc_partition_comparison.png",
        "title": "Spark Partition Configuration Comparison",
    },
    "partition_scalability": {
        "filename": "partition_scalability.png",
        "title": "Spark Partition Count vs Throughput Scalability",
    },
    "scalability_execution_time": {
        "filename": "scalability_execution_time.png",
        "title": "Workload Size vs Execution Time (100–730 Records)",
    },
    "scalability_throughput": {
        "filename": "scalability_throughput.png",
        "title": "Workload Size vs Throughput (100–730 Records)",
    },
    "scalability_speedup": {
        "filename": "scalability_speedup.png",
        "title": "Workload Size vs Spark Speedup Factor",
    },
    "scalability_overview": {
        "filename": "bdc_scalability_overview.png",
        "title": "Combined BDC Scalability Overview",
    },
}


def _kv_df_to_dict(df: pd.DataFrame, key_col: str, val_col: str) -> Dict[str, Any]:
    """Converts a two-column metric/value DataFrame into a lookup dictionary."""
    out: Dict[str, Any] = {}
    for _, row in df.iterrows():
        out[str(row[key_col]).strip()] = row[val_col]
    return out


def load_bdc_results_bundle(results_dir: str = BDC_RESULTS_DIR) -> Dict[str, Any]:
    """
    Loads and validates all recorded BDC CSV datasets and PNG visualizations
    from bdc/BDC_Results/. Returns dataframes, parsed lookup summaries, verified
    image paths, and explicit validation errors/warnings.
    """
    bundle: Dict[str, Any] = {
        "results_dir": results_dir,
        "environment": BDC_ENV_CONTEXT,
        "dataframes": {},
        "summaries": {},
        "images": {},
        "errors": [],
        "warnings": [],
    }

    if not os.path.isdir(results_dir):
        bundle["errors"].append(
            f"BDC results directory not found at '{os.path.relpath(results_dir, PROJECT_ROOT)}'."
        )
        return bundle

    for key, spec in EXPECTED_CSV_SCHEMAS.items():
        fpath = os.path.join(results_dir, spec["filename"])
        if not os.path.exists(fpath):
            bundle["errors"].append(f"Missing CSV result file: {spec['filename']}")
            continue

        try:
            df = pd.read_csv(fpath)
        except Exception as exc:
            bundle["errors"].append(f"Failed to read '{spec['filename']}': {exc}")
            continue

        if df.empty:
            bundle["errors"].append(f"CSV file '{spec['filename']}' contains no rows.")
            continue

        missing_cols = [c for c in spec["required_cols"] if c not in df.columns]
        if missing_cols:
            bundle["errors"].append(
                f"CSV file '{spec['filename']}' is missing required columns: {missing_cols}"
            )
            continue

        for num_col in spec["numeric_cols"]:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
            if df[num_col].isna().any():
                bundle["warnings"].append(
                    f"Non-numeric or empty values coerced to NaN in '{spec['filename']}' column '{num_col}'."
                )

        bundle["dataframes"][key] = df

    # Build quick lookup summaries from parsed CSVs
    kv_mappings = {
        "dataset_overview": ("Metric", "Value"),
        "performance_summary": ("Metric / Metric Parameter", "Value"),
        "performance_comparison": ("metric", "value"),
        "sequential_summary": ("metric", "value"),
        "sequential_matched": ("metric", "value"),
        "spark_summary": ("metric", "value"),
    }
    for key, (kcol, vcol) in kv_mappings.items():
        if key in bundle["dataframes"]:
            bundle["summaries"][key] = _kv_df_to_dict(bundle["dataframes"][key], kcol, vcol)

    # Validate PNG experimental figures
    for key, spec in EXPECTED_PNG_FILES.items():
        fpath = os.path.join(results_dir, spec["filename"])
        if not os.path.exists(fpath):
            bundle["warnings"].append(f"Missing visualization image: {spec['filename']}")
        elif os.path.getsize(fpath) == 0:
            bundle["warnings"].append(f"Visualization image is empty: {spec['filename']}")
        else:
            bundle["images"][key] = {
                "path": fpath,
                "filename": spec["filename"],
                "title": spec["title"],
            }

    return bundle
