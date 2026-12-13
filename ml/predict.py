"""
U-Net Inference Engine for Brain MRI Tumor Segmentation.
Loads model weights, manages CPU/GPU device placement, and computes segmentation masks.
Does NOT fabricate predictions if model weights are unavailable.
"""

import os
import time
import numpy as np
from typing import Tuple, Optional, Dict, Any
from ml.preprocessing import preprocess_mri_slice
from utils.system_manager import try_import_torch


DEFAULT_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "best_unet_checkpoint.pth"
)
DEFAULT_BASE_FEATURES = 64


def get_available_device() -> Optional[Any]:
    """Returns CUDA device if available, otherwise CPU, or None if PyTorch is blocked."""
    torch, _ = try_import_torch()
    if torch is None:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def is_model_available(weights_path: str = DEFAULT_WEIGHTS_PATH) -> bool:
    """Checks whether the trained PyTorch checkpoint file exists."""
    return os.path.exists(weights_path) and os.path.getsize(weights_path) > 0


def load_checkpoint_metadata(weights_path: str = DEFAULT_WEIGHTS_PATH) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Safely loads checkpoint training metadata (epoch, best_val_loss, history)
    without modifying or overwriting any files.
    """
    if not os.path.exists(weights_path):
        return None, f"Checkpoint file not found at '{os.path.normpath(weights_path)}'."
    torch, torch_err = try_import_torch()
    if torch is None:
        return None, torch_err
    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            return None, "Checkpoint is not a dictionary."
        return {
            "epoch": checkpoint.get("epoch"),
            "best_val_loss": checkpoint.get("best_val_loss"),
            "history": checkpoint.get("history", {}),
            "has_model_state_dict": "model_state_dict" in checkpoint,
        }, None
    except Exception as e:
        return None, f"Failed to load checkpoint metadata: {str(e)}"


def load_unet_model(
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    device: Optional[Any] = None,
    base_features: int = DEFAULT_BASE_FEATURES
) -> Tuple[Optional[Any], Optional[str]]:
    """
    Loads U-Net model (base_features=64) and restores trained model_state_dict with strict=True.

    Returns:
        (model, error_message): model is None if weights are absent, PyTorch is blocked, or load fails.
    """
    torch, torch_err = try_import_torch()
    if torch is None:
        return None, torch_err

    if device is None:
        device = get_available_device()

    if not os.path.exists(weights_path):
        return None, (
            f"Trained model weights file not found at '{os.path.normpath(weights_path)}'.\n"
            "Ensure the final trained checkpoint (best_unet_checkpoint.pth) is present in 'models/'."
        )

    try:
        from ml.unet import UNet

        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            return None, (
                f"Invalid checkpoint format in '{os.path.basename(weights_path)}': "
                "expected dictionary containing 'model_state_dict'."
            )

        state_dict = checkpoint["model_state_dict"]
        first_weight = state_dict.get("inc.double_conv.0.weight")
        if first_weight is not None and first_weight.shape[0] != base_features:
            return None, (
                f"Checkpoint architecture mismatch in '{os.path.basename(weights_path)}': "
                f"expected base_features={base_features}, found {first_weight.shape[0]}."
            )

        model = UNet(in_channels=1, out_channels=1, bilinear=False, base_features=base_features)
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        return model, None
    except Exception as e:
        return None, f"Failed to load model weights: {str(e)}"


def run_unet_inference(
    image: np.ndarray,
    model: Optional[Any] = None,
    weights_path: str = DEFAULT_WEIGHTS_PATH,
    device_name: str = "auto",
    target_size: Tuple[int, int] = (256, 256),
    threshold: float = 0.5,
    norm_method: str = "minmax",
    is_preprocessed: bool = False,
    *args,
    **kwargs
) -> Tuple[Optional[np.ndarray], float, Optional[str]]:
    """
    Executes real U-Net CNN forward pass for brain MRI tumor segmentation.
    Strictly Real Execution only. No simulation fallback.

    Args:
        image: 2D numpy array (raw or already preprocessed).
        model: Optional pre-loaded UNet instance.
        weights_path: Path to .pth checkpoint file if model is None.
        device_name: 'cpu', 'cuda', or 'auto'.
        target_size: (width, height) for inference.
        threshold: Sigmoid probability threshold for binary mask.
        norm_method: 'minmax' or 'zscore' when is_preprocessed is False.
        is_preprocessed: Set True if caller already ran preprocess_mri_slice to avoid double normalization.

    Returns:
        (binary_mask, execution_time_ms, error_message)
    """
    # 1. Check Weights Availability
    weights_present = is_model_available(weights_path) if model is None else True
    if not weights_present:
        return None, 0.0, (
            f"Trained model checkpoint not found at '{os.path.normpath(weights_path)}'.\n\n"
            "Real Execution Mode requires the trained checkpoint (`models/best_unet_checkpoint.pth`)."
        )

    # 2. Ensure PyTorch runtime is available
    torch, torch_err = try_import_torch()
    if torch is None:
        return None, 0.0, torch_err

    # 3. Configure Device
    if device_name == "cuda":
        if not torch.cuda.is_available():
            return None, 0.0, "CUDA device was requested but is not available on this system."
        device = torch.device("cuda")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        device = get_available_device()
        if device is None:
            return None, 0.0, "Unable to initialize PyTorch compute device."

    # 3. Load model if not provided
    if model is None:
        loaded_model, err = load_unet_model(weights_path, device=device, base_features=DEFAULT_BASE_FEATURES)
        if err is not None:
            return None, 0.0, err
        model = loaded_model
    else:
        model.to(device)
        model.eval()

    # 4. Prepare input slice without double-preprocessing
    if is_preprocessed:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.shape[:2] != (target_size[1], target_size[0]):
            import cv2
            arr = cv2.resize(arr, target_size, interpolation=cv2.INTER_LINEAR)
        preprocessed = arr
    else:
        preprocessed = preprocess_mri_slice(image, target_size=target_size, norm_method=norm_method)

    # 5. Convert to Tensor (Batch=1, Channels=1, H, W)
    tensor = torch.from_numpy(preprocessed).float().unsqueeze(0).unsqueeze(0).to(device)

    # 6. Warm-up synchronization if CUDA
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)
        mask_tensor = (probs > threshold).float()

    if device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000.0

    mask_np = mask_tensor.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)
    return mask_np, latency_ms, None
