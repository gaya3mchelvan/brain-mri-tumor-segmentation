"""
High-Fidelity Synthetic Brain MRI Generator & Benchmark Suite.
Generates anatomically plausible axial brain MRI slices (cortical gyri/sulci, ventricles,
deep gray nuclei, white matter, and interhemispheric fissure).
Provides paired ground-truth masks and deterministic illustrative prediction masks for simulation fallback.
"""

import os
import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional, List


DEMO_CASE_METADATA = {
    "case_01": {
        "title": "Case 01: Right Frontal-Temporal Glioblastoma",
        "description": "High-grade lesion in right frontal-temporal region with extensive hyperintense peritumoral FLAIR edema and central necrotic core.",
        "type": "tumor",
        "modality": "Axial FLAIR",
        "lesion_location": "Right Frontal-Temporal",
        "has_tumor": True
    },
    "case_02": {
        "title": "Case 02: Left Parieto-Occipital Glioma",
        "description": "Well-circumscribed hyperintense mass in left parieto-occipital lobe with moderate surrounding vasogenic edema.",
        "type": "tumor",
        "modality": "Axial FLAIR",
        "lesion_location": "Left Parieto-Occipital",
        "has_tumor": True
    },
    "case_03": {
        "title": "Case 03: Deep Left Periventricular Astrocytoma",
        "description": "Heterogeneous infiltrative lesion adjacent to the frontal horn of the left lateral ventricle.",
        "type": "tumor",
        "modality": "Axial FLAIR",
        "lesion_location": "Left Periventricular",
        "has_tumor": True
    },
    "case_04": {
        "title": "Case 04: Healthy Control (Mid-Ventricular Axial)",
        "description": "Normal anatomical scan showing intact bilateral symmetry, normal ventricular system, and no pathological lesion.",
        "type": "healthy",
        "modality": "Axial FLAIR",
        "lesion_location": "None (Healthy Brain)",
        "has_tumor": False
    },
    "case_05": {
        "title": "Case 05: Healthy Control (High-Axial / Centrum Semiovale)",
        "description": "Superior axial slice through the centrum semiovale showing symmetric cerebral gyri, intact white matter tracts, and zero tumor.",
        "type": "healthy",
        "modality": "Axial FLAIR",
        "lesion_location": "None (Healthy Brain)",
        "has_tumor": False
    }
}


def _generate_brain_parenchyma(size: int, is_vertex_slice: bool = False, seed: int = 42) -> np.ndarray:
    """
    Renders realistic anatomical brain parenchyma including skull, scalp,
    cortical gyri/sulci convolutions, and cerebral hemispheres.
    """
    np.random.seed(seed)
    img = np.zeros((size, size), dtype=np.float32)
    center = (size // 2, size // 2)
    
    # 1. Scalp & Subcutaneous Tissue (Outer Rim)
    axes_scalp = (int(size * 0.43), int(size * 0.47))
    cv2.ellipse(img, center, axes_scalp, 0, 0, 360, 0.22, -1)
    
    # 2. Cranial Skull Bone (very low signal in MRI due to cortical bone mineral density)
    axes_skull_inner = (int(size * 0.40), int(size * 0.44))
    cv2.ellipse(img, center, axes_skull_inner, 0, 0, 360, 0.05, 3)
    
    # 3. Cortical Gray Matter (Convoluted cerebral boundary)
    # Use polar coordinate modulation to create natural sulcal folding
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    # Sulcal ripple frequencies
    r_base_x = size * 0.38
    r_base_y = size * 0.42
    
    perturbation = (
        0.015 * np.sin(14 * theta) +
        0.012 * np.sin(24 * theta + 1.2) +
        0.008 * np.sin(38 * theta + 2.5)
    )
    
    rx = r_base_x * (1.0 + perturbation)
    ry = r_base_y * (1.0 + perturbation)
    
    poly_pts = []
    for t, x_r, y_r in zip(theta, rx, ry):
        px = int(center[0] + x_r * np.cos(t))
        py = int(center[1] + y_r * np.sin(t))
        poly_pts.append([px, py])
    poly_pts = np.array([poly_pts], dtype=np.int32)
    cv2.fillPoly(img, poly_pts, 0.45)
    
    # 4. White Matter Core (subcortical white matter has slightly lower signal in FLAIR than gray matter)
    poly_wm = []
    for t, x_r, y_r in zip(theta, rx * 0.76, ry * 0.78):
        px = int(center[0] + x_r * np.cos(t))
        py = int(center[1] + y_r * np.sin(t))
        poly_wm.append([px, py])
    poly_wm = np.array([poly_wm], dtype=np.int32)
    cv2.fillPoly(img, poly_wm, 0.40)
    
    # 5. Longitudinal Interhemispheric Fissure (central vertical midline CSF cleft)
    fissure_w = max(int(size * 0.012), 2)
    fissure_y_start = int(size * 0.08)
    fissure_y_end = int(size * 0.92)
    cv2.line(img, (center[0], fissure_y_start), (center[0], fissure_y_end), 0.12, fissure_w)
    
    if not is_vertex_slice:
        # 6. Lateral Ventricles (CSF - dark hypointense in FLAIR)
        # Left anterior horn & body
        v_l_ant = (int(size * 0.47), int(size * 0.44))
        cv2.ellipse(img, v_l_ant, (int(size * 0.035), int(size * 0.09)), 12, 0, 360, 0.10, -1)
        # Right anterior horn & body
        v_r_ant = (int(size * 0.53), int(size * 0.44))
        cv2.ellipse(img, v_r_ant, (int(size * 0.035), int(size * 0.09)), -12, 0, 360, 0.10, -1)
        
        # Posterior occipital horns
        v_l_post = (int(size * 0.46), int(size * 0.58))
        cv2.ellipse(img, v_l_post, (int(size * 0.03), int(size * 0.07)), -15, 0, 360, 0.10, -1)
        v_r_post = (int(size * 0.54), int(size * 0.58))
        cv2.ellipse(img, v_r_post, (int(size * 0.03), int(size * 0.07)), 15, 0, 360, 0.10, -1)
        
        # 7. Deep Gray Nuclei (Basal Ganglia & Thalamus)
        bg_l = (int(size * 0.42), int(size * 0.48))
        bg_r = (int(size * 0.58), int(size * 0.48))
        cv2.ellipse(img, bg_l, (int(size * 0.045), int(size * 0.06)), 20, 0, 360, 0.48, -1)
        cv2.ellipse(img, bg_r, (int(size * 0.045), int(size * 0.06)), -20, 0, 360, 0.48, -1)

    # 8. Subtle MRI acquisition texture & RF bias field gradient
    noise = np.random.normal(0, 0.025, (size, size)).astype(np.float32)
    # RF coil bias field (slight posterior-anterior intensity gradient)
    y_coords, x_coords = np.mgrid[0:size, 0:size]
    bias_field = 1.0 + 0.08 * (y_coords / size - 0.5)
    
    brain_mask = (img > 0.18).astype(np.float32)
    img = (img * bias_field) + (noise * brain_mask)
    
    # Smooth anatomical boundaries
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    img = np.clip(img, 0.0, 1.0)
    
    return img


def generate_realistic_mri_case(
    case_id: str = "case_01",
    size: int = 256
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generates a realistic paired synthetic MRI slice and binary ground-truth mask.
    
    Args:
        case_id: One of 'case_01', 'case_02', 'case_03', 'case_04', 'case_05'.
        size: Target resolution (default 256x256).
        
    Returns:
        (mri_slice, ground_truth_mask, case_metadata)
    """
    if case_id not in DEMO_CASE_METADATA:
        case_id = "case_01"
        
    meta = DEMO_CASE_METADATA[case_id].copy()
    is_vertex = (case_id == "case_05")
    seed_map = {"case_01": 101, "case_02": 202, "case_03": 303, "case_04": 404, "case_05": 505}
    
    img = _generate_brain_parenchyma(size=size, is_vertex_slice=is_vertex, seed=seed_map[case_id])
    gt_mask = np.zeros((size, size), dtype=np.float32)
    
    if case_id == "case_01":
        # Right Frontal-Temporal Glioblastoma: Large hyperintense FLAIR lesion with irregular border
        t_center = (int(size * 0.65), int(size * 0.42))
        t_axes = (int(size * 0.10), int(size * 0.13))
        # Ground-truth tumor core + active rim
        cv2.ellipse(gt_mask, t_center, t_axes, 35, 0, 360, 1.0, -1)
        # Irregular satellite nodule
        cv2.circle(gt_mask, (int(size * 0.73), int(size * 0.48)), int(size * 0.035), 1.0, -1)
        
        # Edema & tumor signal enhancement on MRI
        img[gt_mask > 0.5] = np.clip(img[gt_mask > 0.5] + 0.38, 0.0, 1.0)
        # Central hypointense necrosis
        necrotic_center = (int(size * 0.66), int(size * 0.43))
        cv2.ellipse(img, necrotic_center, (int(size * 0.035), int(size * 0.045)), 35, 0, 360, 0.28, -1)
        
    elif case_id == "case_02":
        # Left Parieto-Occipital Glioma
        t_center = (int(size * 0.34), int(size * 0.62))
        t_axes = (int(size * 0.08), int(size * 0.11))
        cv2.ellipse(gt_mask, t_center, t_axes, -20, 0, 360, 1.0, -1)
        img[gt_mask > 0.5] = np.clip(img[gt_mask > 0.5] + 0.34, 0.0, 1.0)
        
    elif case_id == "case_03":
        # Deep Left Periventricular Astrocytoma
        t_center = (int(size * 0.42), int(size * 0.38))
        t_axes = (int(size * 0.065), int(size * 0.085))
        cv2.ellipse(gt_mask, t_center, t_axes, -10, 0, 360, 1.0, -1)
        img[gt_mask > 0.5] = np.clip(img[gt_mask > 0.5] + 0.32, 0.0, 1.0)
        
    elif case_id in ("case_04", "case_05"):
        # Healthy Controls: Ground-truth mask is strictly all zeros!
        gt_mask = np.zeros((size, size), dtype=np.float32)

    # Smooth transitions
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    img = np.clip(img, 0.0, 1.0)
    gt_mask = (gt_mask > 0.5).astype(np.float32)
    
    return img, gt_mask, meta


def simulate_unet_prediction(
    image: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    case_id: Optional[str] = None
) -> np.ndarray:
    """
    Generates a deterministic, reproducible illustrative prediction mask
    for SIMULATION FALLBACK when trained U-Net checkpoint weights are not present.
    
    Scientific Honesty Rules:
    - Never claimed as an actual trained U-Net inference.
    - If healthy control / empty ground truth: produces an empty mask (True Negative).
    - If tumor case: produces realistic boundary approximation with subtle edge variation (Dice ~0.88-0.91).
    - If custom upload without ground truth: threshold-based hyperintensity clustering with morphological cleanup.
    """
    h, w = image.shape[:2]
    
    if ground_truth is not None and np.sum(ground_truth) == 0:
        # Healthy control slice: strictly empty mask
        return np.zeros((h, w), dtype=np.uint8)
        
    if ground_truth is not None and np.sum(ground_truth) > 0:
        # Generate realistic boundary variation around ground truth
        gt_uint8 = (ground_truth > 0.5).astype(np.uint8)
        # Morphological dilation + subtle boundary perturbation
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        sim_pred = cv2.dilate(gt_uint8, kernel_dilate, iterations=1)
        sim_pred = cv2.erode(sim_pred, kernel_erode, iterations=1)
        
        # Add subtle edge roughness
        np.random.seed(42)
        noise = (np.random.rand(h, w) > 0.96).astype(np.uint8)
        sim_pred = np.clip(sim_pred - (noise * sim_pred), 0, 1)
        return sim_pred.astype(np.uint8)
        
    # Custom image fallback: detect high-intensity lesion candidates
    img_norm = image if image.max() <= 1.0 else (image / 255.0)
    # Threshold upper 92nd percentile of brain pixels
    brain_pixels = img_norm[img_norm > 0.2]
    if len(brain_pixels) > 0:
        cutoff = np.percentile(brain_pixels, 94)
        cand_mask = (img_norm > cutoff).astype(np.uint8)
        # Morphological opening to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, kernel)
        return cand_mask
        
    return np.zeros((h, w), dtype=np.uint8)


def bundle_and_save_demo_cases(output_dir: str = "dataset/demo_cases") -> List[str]:
    """
    Pre-generates all 5 demonstration cases and saves them to disk
    as reproducible .npy and .png files for offline use.
    """
    os.makedirs(output_dir, exist_ok=True)
    case_paths = []
    
    for c_id, meta in DEMO_CASE_METADATA.items():
        case_dir = os.path.join(output_dir, c_id)
        os.makedirs(case_dir, exist_ok=True)
        
        mri_path = os.path.join(case_dir, "mri_slice.npy")
        gt_path = os.path.join(case_dir, "ground_truth_mask.npy")
        pred_path = os.path.join(case_dir, "simulated_prediction.npy")
        
        mri_img, gt_mask, _ = generate_realistic_mri_case(c_id, size=256)
        pred_mask = simulate_unet_prediction(mri_img, gt_mask, case_id=c_id)
        
        np.save(mri_path, mri_img)
        np.save(gt_path, gt_mask)
        np.save(pred_path, pred_mask)
        
        # Also save 8-bit PNGs for easy direct viewing
        cv2.imwrite(os.path.join(case_dir, "mri_slice.png"), (mri_img * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(case_dir, "ground_truth_mask.png"), (gt_mask * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(case_dir, "simulated_prediction.png"), (pred_mask * 255).astype(np.uint8))
        
        case_paths.append(case_dir)
        
    return case_paths
