"""
Evaluation metrics and loss functions for Brain MRI Tumor Segmentation.
Includes Dice Similarity Coefficient (DSC), Intersection over Union (IoU/Jaccard),
and PyTorch Dice Loss.
"""

import numpy as np
from typing import Optional, Tuple, Union


def dice_coefficient(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Computes the Dice Similarity Coefficient (DSC) between prediction and ground-truth masks.
    
    DSC = (2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)
    
    Args:
        y_pred: Predicted mask (probabilities or binary).
        y_true: Ground truth binary mask.
        threshold: Binarization cutoff for probabilities.
        smooth: Laplace smoothing term to prevent division by zero.
        
    Returns:
        float: Dice score in range [0.0, 1.0].
    """
    if y_pred is None or y_true is None:
        raise ValueError("Both predicted mask and ground-truth mask are required to calculate Dice.")
        
    pred_bin = (y_pred > threshold).astype(np.float32)
    true_bin = (y_true > threshold).astype(np.float32)
    
    # Flatten arrays
    pred_flat = pred_bin.flatten()
    true_flat = true_bin.flatten()
    
    intersection = np.sum(pred_flat * true_flat)
    cardinality = np.sum(pred_flat) + np.sum(true_flat)
    
    dice = (2.0 * intersection + smooth) / (cardinality + smooth)
    return float(np.clip(dice, 0.0, 1.0))


def iou_score(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> float:
    """
    Computes the Intersection over Union (IoU / Jaccard Index).
    
    IoU = (|X ∩ Y| + smooth) / (|X ∪ Y| + smooth)
    
    Args:
        y_pred: Predicted mask.
        y_true: Ground truth mask.
        threshold: Binarization threshold.
        smooth: Smoothing term.
        
    Returns:
        float: IoU score in range [0.0, 1.0].
    """
    if y_pred is None or y_true is None:
        raise ValueError("Both predicted mask and ground-truth mask are required to calculate IoU.")
        
    pred_bin = (y_pred > threshold).astype(np.float32)
    true_bin = (y_true > threshold).astype(np.float32)
    
    pred_flat = pred_bin.flatten()
    true_flat = true_bin.flatten()
    
    intersection = np.sum(pred_flat * true_flat)
    union = np.sum(pred_flat) + np.sum(true_flat) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return float(np.clip(iou, 0.0, 1.0))


def evaluate_segmentation(
    predicted_mask: np.ndarray,
    ground_truth_mask: Optional[np.ndarray],
    threshold: float = 0.5
) -> Optional[dict]:
    """
    Computes all standard segmentation metrics if ground-truth is available.
    Returns None if ground-truth mask is absent.
    """
    if ground_truth_mask is None:
        return None

    if predicted_mask.shape[:2] != ground_truth_mask.shape[:2]:
        raise ValueError(
            f"Mask dimension mismatch during evaluation: predicted {predicted_mask.shape[:2]} "
            f"vs ground truth {ground_truth_mask.shape[:2]}."
        )

    dsc = dice_coefficient(predicted_mask, ground_truth_mask, threshold)
    iou = iou_score(predicted_mask, ground_truth_mask, threshold)

    pred_bin = (predicted_mask > threshold).astype(np.float32)
    true_bin = (ground_truth_mask > threshold).astype(np.float32)
    intersection = int(np.sum(pred_bin * true_bin))
    union = int(np.sum(pred_bin) + np.sum(true_bin) - intersection)

    gt_pixels = int(np.sum(true_bin))
    pred_pixels = int(np.sum(pred_bin))
    tp_pixels = intersection
    fp_pixels = int(max(0, pred_pixels - tp_pixels))
    fn_pixels = int(max(0, gt_pixels - tp_pixels))
    total_pixels = int(pred_bin.size)

    is_healthy = (gt_pixels == 0)
    is_true_negative = is_healthy and (pred_pixels == 0)

    if is_true_negative:
        status = "True Negative (Healthy Normal)"
    elif is_healthy:
        status = "False Positive (False Alarm)"
    elif pred_pixels == 0:
        status = "False Negative (Missed Tumor)"
    else:
        status = "Pathology Segmented"

    return {
        "dice": dsc,
        "iou": iou,
        "dice_percent": dsc * 100.0,
        "iou_percent": iou * 100.0,
        "intersection": intersection,
        "union": union,
        "tp_pixels": tp_pixels,
        "fp_pixels": fp_pixels,
        "fn_pixels": fn_pixels,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "total_pixels": total_pixels,
        "gt_area_percent": (gt_pixels / max(total_pixels, 1)) * 100.0,
        "pred_area_percent": (pred_pixels / max(total_pixels, 1)) * 100.0,
        "is_healthy_ground_truth": is_healthy,
        "is_true_negative": is_true_negative,
        "classification_status": status
    }
