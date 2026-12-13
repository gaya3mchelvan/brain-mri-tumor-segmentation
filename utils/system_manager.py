"""
System Capabilities & Global Execution Mode Manager.
Manages Automatic, Real Execution, and Simulation modes across ML, PP, and BDC pillars.
Enforces scientific honesty and graceful degradation on machines lacking CUDA, Spark, or model weights.
"""

import os
import sys
import platform
import psutil
from typing import Dict, Any, Tuple, Optional

# Supported Execution Modes
MODE_AUTO = "auto"
MODE_REAL = "real"
MODE_SIM = "simulated"

# Cached PyTorch import failure so repeated Streamlit reruns do not re-trigger
# "torch can only be initialized once per process" and lose the root DLL error.
_TORCH_IMPORT_ERROR: Optional[str] = None


def _format_torch_import_error(exc: BaseException) -> str:
    """Formats a clear user-facing diagnostic for PyTorch initialization failures."""
    msg = str(exc)
    winerr = getattr(exc, "winerror", None)
    if winerr == 4551 or "4551" in msg or "Application Control" in msg or "torch_cpu.dll" in msg:
        return (
            "PyTorch runtime blocked by Windows Code Integrity / Application Control "
            "(WinError 4551 on torch_cpu.dll). Real U-Net inference and PyTorch CUDA "
            "operations are disabled; simulated predictions will not be substituted. "
            "Non-ML sections (Home, BDC, Colab PP results, and CPU/SIMD benchmarks) "
            f"remain operational.\n\nDetails: {msg}"
        )
    if "initialized once per process" in msg:
        return (
            "PyTorch initialization previously failed in this Python process (likely "
            "blocked by Windows Application Control / DLL loading) and cannot be retried "
            "without restarting the process. Non-ML dashboard sections remain operational."
            f"\n\nDetails: {msg}"
        )
    return (
        "PyTorch failed to initialize in this environment. Real U-Net inference is "
        f"unavailable without simulation fallback.\n\nDetails: {type(exc).__name__}: {msg}"
    )


def get_torch_loaded_module() -> Optional[Any]:
    """Returns the already-loaded torch module without triggering an import."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "Tensor"):
        return torch_mod
    return None


def get_torch_cached_error() -> Optional[str]:
    """Returns the cached PyTorch import failure message, if any."""
    return _TORCH_IMPORT_ERROR


def try_import_torch() -> Tuple[Optional[Any], Optional[str]]:
    """
    Lazily imports PyTorch only when explicitly requested by an ML or GPU CUDA
    operation. Caches any initialization failure cleanly so subsequent Streamlit
    reruns surface the original DLL/Code Integrity diagnostic rather than
    re-triggering 'torch can only be initialized once per process'.
    """
    global _TORCH_IMPORT_ERROR

    torch_mod = get_torch_loaded_module()
    if torch_mod is not None:
        return torch_mod, None

    if _TORCH_IMPORT_ERROR is not None:
        return None, _TORCH_IMPORT_ERROR

    if getattr(sys, "_torch_import_started", False):
        _TORCH_IMPORT_ERROR = _format_torch_import_error(
            ImportError(
                "`torch` initialization already failed earlier in this process."
            )
        )
        return None, _TORCH_IMPORT_ERROR

    try:
        import torch  # noqa: PLC0415
        if not hasattr(torch, "Tensor"):
            raise ImportError("Imported 'torch' module is incomplete.")
        return torch, None
    except BaseException as exc:
        _TORCH_IMPORT_ERROR = _format_torch_import_error(exc)
        return None, _TORCH_IMPORT_ERROR


def get_system_capabilities() -> Dict[str, Any]:
    """
    Probes host hardware, operating system, deep learning accelerators,
    distributed frameworks, and model checkpoint availability.
    Does NOT eagerly import PyTorch so non-ML pages can launch safely.
    """
    # 1. PyTorch & Model Checkpoint (passive check unless torch is already loaded)
    default_weights_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models",
        "best_unet_checkpoint.pth"
    )
    has_weights = os.path.exists(default_weights_path) and os.path.getsize(default_weights_path) > 1024

    # 2. CUDA Hardware & Compiler (inspect torch only if already imported)
    torch_mod = get_torch_loaded_module()
    if torch_mod is not None:
        cuda_avail = torch_mod.cuda.is_available()
        cuda_name = torch_mod.cuda.get_device_name(0) if cuda_avail and torch_mod.cuda.device_count() > 0 else None
    else:
        cuda_avail = False
        cuda_name = None
    
    # Check nvcc compiler
    from pp.cuda_runner import is_nvcc_available
    nvcc_ok, nvcc_ver = is_nvcc_available()
    
    # 3. Apache Spark & Java
    from bdc.spark_processing import get_spark_environment_status
    spark_env = get_spark_environment_status()
    
    # 4. Nibabel library (for NIfTI .nii/.nii.gz support)
    try:
        import nibabel
        has_nibabel = True
    except ImportError:
        has_nibabel = False

    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cpu_count_physical": psutil.cpu_count(logical=False) or 1,
        "cpu_count_logical": psutil.cpu_count(logical=True) or 1,
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "weights_present": has_weights,
        "weights_path": default_weights_path,
        "cuda_available": cuda_avail,
        "cuda_device_name": cuda_name,
        "nvcc_available": nvcc_ok,
        "nvcc_version": nvcc_ver,
        "spark_ready": spark_env["ready"],
        "spark_installed": spark_env["pyspark_installed"],
        "spark_version": spark_env["pyspark_version"],
        "java_installed": spark_env["java_installed"],
        "java_version": spark_env["java_version"],
        "nibabel_installed": has_nibabel,
        "torch_loaded": torch_mod is not None,
        "torch_error": get_torch_cached_error(),
    }


def resolve_effective_modes(global_mode: str = "real", caps: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Evaluates hardware and resource readiness for real execution across all three academic pillars.
    Strictly Real Execution only. Missing hardware or models are reported as Unavailable (N/A).
    """
    if caps is None:
        caps = get_system_capabilities()
        
    modes = {}
    
    # -------------------------------------------------------------------------
    # Pillar 1: Machine Learning (ML) - U-Net Model Checkpoint & PyTorch Runtime
    # -------------------------------------------------------------------------
    if caps.get("torch_error"):
        is_ci_block = "4551" in caps["torch_error"]
        modes["ml"] = {
            "mode": "unavailable",
            "status": "blocked",
            "label": "N/A — PYTORCH BLOCKED",
            "badge_class": "badge-unavailable",
            "detail": (
                "Windows Application Control blocked torch_cpu.dll (WinError 4551)"
                if is_ci_block
                else "PyTorch runtime failed to initialize"
            ),
            "is_fallback": False
        }
    elif caps["weights_present"]:
        modes["ml"] = {
            "mode": "real",
            "status": "ready",
            "label": "REAL EXECUTION",
            "badge_class": "badge-ready",
            "detail": "Colab U-Net checkpoint ready (31.04M params)",
            "is_fallback": False
        }
    else:
        modes["ml"] = {
            "mode": "unavailable",
            "status": "missing",
            "label": "N/A — CHECKPOINT MISSING",
            "badge_class": "badge-unavailable",
            "detail": "models/best_unet_checkpoint.pth not found on disk",
            "is_fallback": False
        }

    # -------------------------------------------------------------------------
    # Pillar 2: Parallel Programming (PP) - NVIDIA CUDA GPU
    # -------------------------------------------------------------------------
    if caps["cuda_available"]:
        modes["pp"] = {
            "mode": "real",
            "status": "ready",
            "label": "REAL CUDA ACCELERATED",
            "badge_class": "badge-ready",
            "detail": f"CUDA active: {caps['cuda_device_name']}",
            "is_fallback": False
        }
    else:
        modes["pp"] = {
            "mode": "unavailable",
            "status": "unavailable",
            "label": "N/A — NO CUDA GPU",
            "badge_class": "badge-unavailable",
            "detail": "NVIDIA CUDA GPU not detected on this system",
            "is_fallback": False
        }

    # -------------------------------------------------------------------------
    # Pillar 3: Big Data Computing (BDC) - Apache Spark & Java
    # -------------------------------------------------------------------------
    if caps["spark_ready"]:
        modes["bdc"] = {
            "mode": "real",
            "status": "ready",
            "label": "REAL SPARK CLUSTER",
            "badge_class": "badge-ready",
            "detail": f"Apache Spark v{caps['spark_version']} configured",
            "is_fallback": False
        }
    else:
        detail_msg = "Apache Spark / Java not configured"
        if not caps["java_installed"]:
            detail_msg = "Java runtime (JDK 17/21 for Spark 4.x) not found"
        elif not caps["spark_installed"]:
            detail_msg = "pyspark package not installed"
        modes["bdc"] = {
            "mode": "unavailable",
            "status": "unavailable",
            "label": "N/A — SPARK NOT CONFIGURED",
            "badge_class": "badge-unavailable",
            "detail": detail_msg,
            "is_fallback": False
        }

    return modes


def render_execution_badge(pillar_mode: Dict[str, Any]) -> str:
    """Returns styled HTML badge for an individual pillar mode."""
    css_class = pillar_mode.get("badge_class", "badge-unavailable")
    label = pillar_mode.get("label", "N/A")
    return f"<span class='{css_class}'>{label}</span>"


def reset_demo_state(session_state_dict) -> None:
    """
    Clears all cached predictions, benchmark results, and batch states
    to restore a pristine demo environment.
    """
    keys_to_clear = [
        "last_seg_result",
        "last_prediction",
        "ml_pred_result",
        "exp_a_results",
        "exp_a_error",
        "exp_b_results",
        "bdc_seq_res",
        "bdc_spk_res",
        "scale_data",
        "selected_demo_case",
        "full_demo_step"
    ]
    for k in keys_to_clear:
        if k in session_state_dict:
            del session_state_dict[k]
