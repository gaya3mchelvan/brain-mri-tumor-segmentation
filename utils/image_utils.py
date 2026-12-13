"""
Image utility functions for Brain MRI Tumor Segmentation.
Supports loading, conversion, validation, NIfTI 3D volume slicing, and realistic MRI generation.
"""

import io
import os
import re
import tempfile
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Union, Dict, Any, List
from utils.mri_generator import generate_realistic_mri_case, DEMO_CASE_METADATA


BRATS_LABEL_DESCRIPTIONS = {
    0: "Background / Non-Tumor",
    1: "Necrotic / Non-Enhancing Core (NCR)",
    2: "Peritumoral Edema (ED)",
    3: "Enhancing Tumor (ET - BraTS-Africa / BraTS 2023+)",
    4: "Enhancing Tumor (ET - Legacy BraTS)",
    255: "Binary Foreground (255)"
}


def parse_brats_filename(filename: str) -> Dict[str, Optional[str]]:
    """
    Extracts BraTS patient ID and modality tag from filenames such as:
    'BraTS-SSA-00002-000-t2f.nii.gz' or 'BraTS-SSA-00002-000-seg.nii.gz'.
    """
    base = os.path.basename(filename).strip()
    match = re.match(
        r"^(.+?)[-_](t1n|t1c|t1ce|t1|t2w|t2f|t2|flair|seg)\.(nii\.gz|nii|npy|png|jpg|jpeg)$",
        base,
        flags=re.IGNORECASE
    )
    if match:
        return {
            "patient_id": match.group(1),
            "modality": match.group(2).lower(),
            "extension": match.group(3).lower()
        }
    return {"patient_id": None, "modality": None, "extension": os.path.splitext(base)[1].lower().lstrip(".")}


def load_volume_or_slice_from_bytes(
    file_bytes: bytes,
    file_name: str,
    is_mask: bool = False
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """
    Loads a 2D image, NPY array, or 3D/4D NIfTI volume (.nii / .nii.gz) from raw bytes,
    preserving NIfTI affine/orientation/spacing metadata and raw integer segmentation labels.

    Returns:
        (record_dict, error_message, info_message)
    """
    if not file_bytes:
        return None, f"Uploaded file '{file_name}' is empty.", None

    lower_name = file_name.lower()
    brats_info = parse_brats_filename(file_name)

    try:
        if lower_name.endswith(('.png', '.jpg', '.jpeg')):
            nparr = np.frombuffer(file_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if img is None:
                return None, f"Failed to decode image file: {file_name}", None

            if img.ndim == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)

            img_2d = to_grayscale_2d(img)
            record = {
                "name": file_name,
                "patient_id": brats_info["patient_id"],
                "modality": brats_info["modality"],
                "is_mask": is_mask,
                "is_nifti": False,
                "volume": img_2d,
                "ndim": 2,
                "shape": img_2d.shape,
                "num_slices": 1,
                "affine": None,
                "axcodes": None,
                "zooms": None,
                "dtype": str(img_2d.dtype)
            }
            return record, None, f"Loaded 2D image slice ({img_2d.shape[0]}×{img_2d.shape[1]})."

        elif lower_name.endswith('.npy'):
            buffer = io.BytesIO(file_bytes)
            arr = np.load(buffer, allow_pickle=False)
            if arr.ndim not in (2, 3):
                return None, f"Invalid NPY array shape: {arr.shape}. Expected 2D or 3D array.", None

            is_vol_3d = (arr.ndim == 3 and arr.shape[0] not in (1, 3, 4) and arr.shape[2] not in (1, 3, 4))
            if arr.ndim == 3 and not is_vol_3d:
                arr = to_grayscale_2d(arr)

            num_slices = arr.shape[2] if arr.ndim == 3 else 1
            record = {
                "name": file_name,
                "patient_id": brats_info["patient_id"],
                "modality": brats_info["modality"],
                "is_mask": is_mask,
                "is_nifti": False,
                "volume": arr,
                "ndim": arr.ndim,
                "shape": arr.shape,
                "num_slices": num_slices,
                "affine": None,
                "axcodes": None,
                "zooms": None,
                "dtype": str(arr.dtype)
            }
            return record, None, f"Loaded NPY array (shape: {arr.shape}, dtype: {arr.dtype})."

        elif lower_name.endswith(('.nii', '.nii.gz')):
            try:
                import nibabel as nib
            except ImportError:
                return None, (
                    "NIfTI format (.nii / .nii.gz) requires the 'nibabel' library.\n"
                    "Please install via: pip install nibabel"
                ), None

            suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            try:
                nii_obj = nib.load(tmp_path)
                # Preserve exact integer labels for segmentation masks
                if is_mask:
                    data = np.asanyarray(nii_obj.dataobj)
                else:
                    data = nii_obj.get_fdata(dtype=np.float32)

                if data.ndim not in (2, 3, 4):
                    return None, f"Unsupported NIfTI dimension: {data.ndim}D.", None

                affine = np.array(nii_obj.affine, dtype=np.float64)
                axcodes = tuple(nib.aff2axcodes(affine))
                zooms = tuple(float(z) for z in nii_obj.header.get_zooms()[:min(3, data.ndim)])
                num_slices = int(data.shape[2]) if data.ndim >= 3 else 1

                record = {
                    "name": file_name,
                    "patient_id": brats_info["patient_id"],
                    "modality": brats_info["modality"],
                    "is_mask": is_mask,
                    "is_nifti": True,
                    "volume": data,
                    "ndim": data.ndim,
                    "shape": tuple(int(s) for s in data.shape),
                    "num_slices": num_slices,
                    "affine": affine,
                    "axcodes": axcodes,
                    "zooms": zooms,
                    "dtype": str(data.dtype)
                }
                msg = (
                    f"Loaded NIfTI volume {record['shape']} | Orientation: {''.join(axcodes)} | "
                    f"Spacing: ({', '.join(f'{z:.2f}' for z in zooms)}) mm"
                )
                return record, None, msg
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        else:
            return None, f"Unsupported file format: '{file_name}'. Allowed: PNG, JPG, JPEG, NPY, NIfTI (.nii, .nii.gz).", None

    except Exception as e:
        return None, f"Error reading file '{file_name}': {str(e)}", None


def extract_axial_slice(
    record: Dict[str, Any],
    slice_idx: Optional[int] = None,
    channel_idx: int = 0
) -> Tuple[np.ndarray, int]:
    """
    Extracts the specified 2D axial slice consistently from an MRI or segmentation record.
    """
    vol = record["volume"]
    if vol.ndim == 2:
        return vol.copy(), 0

    num_slices = vol.shape[2]
    if slice_idx is None:
        z = num_slices // 2
    else:
        z = int(np.clip(slice_idx, 0, num_slices - 1))

    if vol.ndim == 3:
        slice_2d = vol[:, :, z]
    elif vol.ndim == 4:
        ch = int(np.clip(channel_idx, 0, vol.shape[3] - 1))
        slice_2d = vol[:, :, z, ch]
    else:
        raise ValueError(f"Unsupported volume dimensionality: {vol.ndim}D")

    if record.get("is_nifti", False):
        slice_2d = np.rot90(slice_2d)

    return slice_2d, z


def verify_mri_mask_alignment(
    mri_record: Dict[str, Any],
    mask_record: Dict[str, Any]
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Verifies patient consistency, spatial dimensions, voxel spacing, orientation, and affine alignment
    between an uploaded MRI record and a ground-truth segmentation record.
    """
    errors: List[str] = []
    details: Dict[str, Any] = {
        "mri_shape": mri_record["shape"],
        "mask_shape": mask_record["shape"],
        "mri_axcodes": mri_record.get("axcodes"),
        "mask_axcodes": mask_record.get("axcodes"),
        "mri_patient": mri_record.get("patient_id"),
        "mask_patient": mask_record.get("patient_id"),
        "affine_max_diff": None,
        "spacing_max_diff": None
    }

    # 1. Patient ID association check
    p_mri = mri_record.get("patient_id")
    p_mask = mask_record.get("patient_id")
    if p_mri and p_mask and p_mri != p_mask:
        errors.append(
            f"Patient ID mismatch: MRI belongs to '{p_mri}' while segmentation mask belongs to '{p_mask}'."
        )

    # Check if user accidentally loaded an MRI modality into mask slot or seg into MRI slot
    if mask_record.get("modality") in ("t1", "t1n", "t1c", "t1ce", "t2", "t2w", "t2f", "flair"):
        errors.append(
            f"Invalid segmentation file: '{mask_record['name']}' appears to be an MRI modality "
            f"({mask_record['modality'].upper()}), not a segmentation mask."
        )

    # 2. Spatial shape check (X, Y, Z)
    mri_spatial = mri_record["shape"][:3] if mri_record["ndim"] >= 3 else mri_record["shape"][:2]
    mask_spatial = mask_record["shape"][:3] if mask_record["ndim"] >= 3 else mask_record["shape"][:2]
    if len(mri_spatial) != len(mask_spatial):
        errors.append(
            f"Dimensionality mismatch: MRI is {mri_record['ndim']}D {mri_record['shape']} "
            f"while mask is {mask_record['ndim']}D {mask_record['shape']}."
        )
    elif mri_spatial != mask_spatial:
        errors.append(
            f"Spatial dimension mismatch: MRI spatial shape {mri_spatial} does not match mask shape {mask_spatial}."
        )

    # 3. Orientation, Affine, and Voxel Spacing check for NIfTI volumes
    if mri_record.get("is_nifti") and mask_record.get("is_nifti"):
        if mri_record["axcodes"] != mask_record["axcodes"]:
            errors.append(
                f"Orientation mismatch: MRI orientation is {mri_record['axcodes']} "
                f"whereas mask orientation is {mask_record['axcodes']}."
            )

        aff_diff = float(np.max(np.abs(mri_record["affine"] - mask_record["affine"])))
        details["affine_max_diff"] = aff_diff
        if not np.allclose(mri_record["affine"], mask_record["affine"], atol=1e-3):
            errors.append(
                f"Affine matrix mismatch (max absolute difference: {aff_diff:.4f}). Volumes are not co-registered."
            )

        if mri_record["zooms"] and mask_record["zooms"]:
            sp_diff = float(np.max(np.abs(np.array(mri_record["zooms"]) - np.array(mask_record["zooms"]))))
            details["spacing_max_diff"] = sp_diff
            if not np.allclose(mri_record["zooms"], mask_record["zooms"], atol=1e-3):
                errors.append(
                    f"Voxel spacing mismatch: MRI {mri_record['zooms']} mm vs mask {mask_record['zooms']} mm."
                )

    return len(errors) == 0, errors, details


def inspect_segmentation_labels(mask_array: np.ndarray) -> Dict[str, Any]:
    """
    Inspects actual unique label values and pixel counts in a segmentation slice or volume
    before binarizing tumor labels.
    """
    arr = np.asarray(mask_array)
    if np.issubdtype(arr.dtype, np.floating):
        unique_raw = np.unique(arr)
        is_integer_like = bool(np.allclose(unique_raw, np.rint(unique_raw), atol=1e-5))
        vals_for_count = np.rint(arr).astype(np.int64) if is_integer_like else arr
    else:
        is_integer_like = True
        vals_for_count = arr.astype(np.int64)

    uniq, counts = np.unique(vals_for_count, return_counts=True)
    label_summary = []
    non_zero_labels = []
    for u, c in zip(uniq, counts):
        key = int(u) if is_integer_like else float(u)
        if key != 0:
            non_zero_labels.append(key)
        label_summary.append({
            "label": key,
            "pixels": int(c),
            "meaning": BRATS_LABEL_DESCRIPTIONS.get(key, "Custom / Unknown Label")
        })

    return {
        "dtype": str(arr.dtype),
        "is_integer_like": is_integer_like,
        "unique_labels": [item["label"] for item in label_summary],
        "non_zero_labels": non_zero_labels,
        "label_summary": label_summary
    }


def map_tumor_labels_to_binary(
    mask_slice: np.ndarray,
    selected_labels: List[Union[int, float]],
    target_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Preserves original discrete segmentation labels, optionally resizes using
    nearest-neighbor interpolation ONLY (cv2.INTER_NEAREST), and maps verified
    tumor label IDs to a binary float32 mask (1.0 = tumor, 0.0 = background).
    """
    arr = np.asarray(mask_slice)
    if target_size is not None and arr.shape[:2] != (target_size[1], target_size[0]):
        arr = cv2.resize(arr.astype(np.float32), target_size, interpolation=cv2.INTER_NEAREST)

    if not selected_labels:
        return np.zeros(arr.shape[:2], dtype=np.float32)

    discrete = np.rint(arr).astype(np.int64)
    selected_ints = [int(round(v)) for v in selected_labels]
    binary_mask = np.isin(discrete, selected_ints).astype(np.float32)
    return binary_mask


def load_image_from_upload(uploaded_file) -> Tuple[Optional[np.ndarray], Optional[str], Optional[str]]:
    """
    Safely loads and validates an MRI image from a Streamlit UploadedFile object.
    Supports PNG, JPG, JPEG, NPY, and NIfTI (.nii, .nii.gz).
    
    Returns:
        tuple: (numpy_array, error_message, info_message)
               numpy_array is float32 normalized [0.0, 1.0] or uint8 [0..255]
    """
    if uploaded_file is None:
        return None, "No file provided.", None
        
    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()
    
    try:
        # Standard 2D Image Formats
        if file_name.endswith(('.png', '.jpg', '.jpeg')):
            nparr = np.frombuffer(file_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if img is None:
                return None, f"Failed to decode image file: {uploaded_file.name}", None
            
            # If 3-channel RGB/BGR, convert to RGB
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            elif len(img.shape) == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
                
            return img, None, f"Loaded 2D MRI slice ({img.shape[0]}×{img.shape[1]}). Note: Standard 2D image; not a 3D volume."
            
        # NumPy Array Format (.npy)
        elif file_name.endswith('.npy'):
            buffer = io.BytesIO(file_bytes)
            arr = np.load(buffer)
            if arr.ndim not in (2, 3):
                return None, f"Invalid NPY array shape: {arr.shape}. Expected 2D or 3D array.", None
            if arr.ndim == 3 and arr.shape[0] not in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
                # 3D volumetric array: extract middle axial slice
                mid_idx = arr.shape[2] // 2
                slice_arr = arr[:, :, mid_idx]
                return slice_arr, None, f"Extracted middle 2D axial slice {mid_idx}/{arr.shape[2]} from 3D NPY volume."
            return arr, None, f"Loaded NPY array (shape: {arr.shape})."
            
        # NIfTI Medical Imaging Format (.nii, .nii.gz)
        elif file_name.endswith(('.nii', '.nii.gz')):
            try:
                import nibabel as nib
            except ImportError:
                return None, (
                    "NIfTI format (.nii / .nii.gz) requires the 'nibabel' library.\n"
                    "Please install via: pip install nibabel\n"
                    "Standard 2D PNG, JPG, and NPY files are fully supported out-of-the-box."
                ), None
                
            import tempfile
            # Save bytes to temporary file for nibabel reading
            suffix = ".nii.gz" if file_name.endswith(".nii.gz") else ".nii"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
                
            try:
                nii_obj = nib.load(tmp_path)
                data = nii_obj.get_fdata(dtype=np.float32)
                
                if data.ndim == 3:
                    # Extract middle axial slice
                    mid_idx = data.shape[2] // 2
                    slice_2d = data[:, :, mid_idx]
                    # Rotate 90 deg clockwise to standard radiological view if needed
                    slice_2d = np.rot90(slice_2d)
                    return slice_2d, None, f"Extracted middle 2D axial slice {mid_idx}/{data.shape[2]} from 3D NIfTI volume ({data.shape})."
                elif data.ndim == 4:
                    # 4D multi-modal or time-series: take first channel and middle slice
                    mid_idx = data.shape[2] // 2
                    slice_2d = data[:, :, mid_idx, 0]
                    return slice_2d, None, f"Extracted channel 0 middle axial slice {mid_idx}/{data.shape[2]} from 4D volume."
                elif data.ndim == 2:
                    return data, None, f"Loaded 2D NIfTI slice ({data.shape})."
                else:
                    return None, f"Unsupported NIfTI dimension: {data.ndim}D.", None
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                    
        else:
            return None, f"Unsupported file format: '{uploaded_file.name}'. Allowed: PNG, JPG, JPEG, NPY, NIfTI (.nii, .nii.gz).", None
            
    except Exception as e:
        return None, f"Error reading file '{uploaded_file.name}': {str(e)}", None


def validate_mri_slice(img: np.ndarray) -> Tuple[bool, Optional[str]]:
    """
    Validates that a 2D MRI array contains valid non-empty numerical pixel data.
    """
    if img is None:
        return False, "Image array is None."
    if not isinstance(img, np.ndarray):
        return False, "Input must be a NumPy array."
    if img.size == 0:
        return False, "Image array is empty (0 pixels)."
    if np.isnan(img).any():
        return False, "Image contains NaN (Not-a-Number) values."
    if np.isinf(img).any():
        return False, "Image contains infinite values."
    return True, None


def to_grayscale_2d(img: np.ndarray) -> np.ndarray:
    """
    Ensure the image is a 2D single-channel slice (H, W).
    If RGB, converts to grayscale via luminance formula.
    """
    if img.ndim == 2:
        return img
    elif img.ndim == 3:
        if img.shape[2] in (3, 4):
            return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
        elif img.shape[0] in (1, 3):  # Channel first
            return img[0]
        else:
            return img[:, :, 0]
    return img


def generate_sample_mri_slice(size: int = 256, sample_type: str = "case_01") -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a realistic synthetic brain MRI slice and its corresponding ground-truth mask.
    Maps legacy names ('right_temporal', 'left_parietal', 'healthy') to realistic demo cases.
    """
    type_map = {
        "right_temporal": "case_01",
        "left_parietal": "case_02",
        "healthy": "case_04",
        "case_01": "case_01",
        "case_02": "case_02",
        "case_03": "case_03",
        "case_04": "case_04",
        "case_05": "case_05"
    }
    c_id = type_map.get(sample_type, "case_01")
    img, gt, _ = generate_realistic_mri_case(c_id, size=size)
    return img, gt
