"""
CUDA Kernel Compilation and Execution Runner.
Compiles and invokes custom CUDA C++ kernel (pp/cuda_kernel.cu) via ctypes.
Enables execution in Google Colab and NVIDIA CUDA environments.
"""

import os
import sys
import shutil
import subprocess
import ctypes
import numpy as np
from typing import Tuple, Optional, Dict, Any
from utils.system_manager import try_import_torch


CUDA_SRC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_kernel.cu")


def is_nvcc_available() -> Tuple[bool, Optional[str]]:
    """Checks if NVIDIA CUDA Compiler (nvcc) is installed and available in PATH."""
    nvcc_path = shutil.which("nvcc")
    if nvcc_path:
        try:
            res = subprocess.run([nvcc_path, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
            version_line = [l for l in res.stdout.splitlines() if "release" in l.lower()]
            ver = version_line[0] if version_line else "nvcc installed"
            return True, ver
        except Exception:
            return True, nvcc_path
    return False, None


def get_shared_library_path() -> str:
    """Returns the target shared library path depending on OS."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if sys.platform.startswith("win"):
        return os.path.join(base_dir, "cuda_kernel.dll")
    else:
        return os.path.join(base_dir, "libcuda_kernel.so")


def compile_cuda_kernel() -> Tuple[bool, str]:
    """
    Compiles pp/cuda_kernel.cu into a shared library (.so on Linux/Colab, .dll on Windows)
    using the nvcc compiler.
    """
    nvcc_ok, nvcc_info = is_nvcc_available()
    if not nvcc_ok:
        return False, "NVIDIA CUDA compiler (nvcc) was not found in PATH."

    torch, torch_err = try_import_torch()
    if torch is None:
        return False, torch_err

    if not torch.cuda.is_available():
        return False, "PyTorch reports no active CUDA GPU device."

    out_lib = get_shared_library_path()
    
    # Build nvcc command
    if sys.platform.startswith("win"):
        cmd = ["nvcc", "-O3", "--shared", CUDA_SRC_PATH, "-o", out_lib]
    else:
        cmd = ["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", CUDA_SRC_PATH, "-o", out_lib]

    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
        if res.returncode == 0 and os.path.exists(out_lib):
            return True, f"Successfully compiled {os.path.basename(out_lib)} using {nvcc_info}"
        else:
            return False, f"Compilation failed: {res.stderr}"
    except Exception as e:
        return False, f"Compilation exception: {str(e)}"


def execute_custom_cuda_kernel(image: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]], Optional[str]]:
    """
    Executes the custom CUDA normalization kernel on the given 2D image array.
    Measures H2D, pure Kernel, and D2H times separately.
    
    Returns:
        (normalized_image, timing_dict, error_message)
    """
    torch, torch_err = try_import_torch()
    if torch is None:
        return None, None, torch_err

    if not torch.cuda.is_available():
        return None, None, "CUDA GPU is not available on this machine."

    out_lib = get_shared_library_path()
    if not os.path.exists(out_lib):
        compiled, msg = compile_cuda_kernel()
        if not compiled:
            return None, None, f"Custom CUDA kernel is not compiled: {msg}"

    try:
        cuda_lib = ctypes.CDLL(out_lib)
        
        # Function signature:
        # extern "C" cudaError_t launchCudaNormalization(
        #     const float* h_input, float* h_output, int width, int height,
        #     float min_val, float max_val, float* h2d_ms, float* kernel_ms, float* d2h_ms
        # )
        func = cuda_lib.launchCudaNormalization
        func.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float)
        ]
        func.restype = ctypes.c_int

        img_float = np.ascontiguousarray(image.astype(np.float32))
        h, w = img_float.shape[:2]
        output = np.zeros((h, w), dtype=np.float32)

        min_val = float(np.min(img_float))
        max_val = float(np.max(img_float))

        h_in_ptr = img_float.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        h_out_ptr = output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        h2d_ms = ctypes.c_float(0.0)
        kernel_ms = ctypes.c_float(0.0)
        d2h_ms = ctypes.c_float(0.0)

        err_code = func(
            h_in_ptr,
            h_out_ptr,
            w,
            h,
            min_val,
            max_val,
            ctypes.byref(h2d_ms),
            ctypes.byref(kernel_ms),
            ctypes.byref(d2h_ms)
        )

        if err_code != 0:
            return None, None, f"CUDA execution failed with runtime error code {err_code}."

        timing = {
            "h2d_ms": float(h2d_ms.value),
            "kernel_ms": float(kernel_ms.value),
            "d2h_ms": float(d2h_ms.value),
            "total_gpu_ms": float(h2d_ms.value + kernel_ms.value + d2h_ms.value)
        }
        return output, timing, None
    except Exception as e:
        return None, None, f"Error executing custom CUDA kernel: {str(e)}"
