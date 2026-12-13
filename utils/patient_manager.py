"""
Shared Patient & MRI Case Management Utility.
Synchronizes uploaded BraTS-Africa / custom NIfTI patient volumes, metadata,
paired segmentation volumes, modality selection, and axial slice selection
across Segmentation Demo and all Machine Learning dashboard sections without
duplicating large 3D arrays.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from utils.image_utils import load_volume_or_slice_from_bytes


MODALITY_DISPLAY_MAP = {
    "t1n": "T1 (t1n)",
    "t1": "T1 (t1)",
    "t1c": "T1ce (t1c)",
    "t1ce": "T1ce (t1ce)",
    "t2w": "T2 (t2w)",
    "t2": "T2 (t2)",
    "t2f": "FLAIR (t2f)",
    "flair": "FLAIR (flair)",
}

CANONICAL_MODALITY_GROUP = {
    "t1n": "T1",
    "t1": "T1",
    "t1c": "T1ce",
    "t1ce": "T1ce",
    "t2w": "T2",
    "t2": "T2",
    "t2f": "FLAIR",
    "flair": "FLAIR",
}


def get_modality_display(modality_tag: Optional[str], filename: str) -> str:
    """Returns a readable modality label for an uploaded MRI file."""
    if modality_tag and modality_tag.lower() in MODALITY_DISPLAY_MAP:
        return MODALITY_DISPLAY_MAP[modality_tag.lower()]
    return f"Single-Channel ({filename})"


def derive_patient_id(record: Dict[str, Any]) -> str:
    """Returns BraTS patient ID if parsed, otherwise a deterministic ID from the filename."""
    if record.get("patient_id"):
        return str(record["patient_id"])
    base = os.path.basename(record["name"])
    stem = base[:-7] if base.lower().endswith(".nii.gz") else os.path.splitext(base)[0]
    return f"Custom-{stem}"


def init_shared_patient_state(session_state) -> None:
    """Initializes shared session state containers for uploaded real patients and selections."""
    defaults = {
        "uploaded_mri_store": {},
        "uploaded_gt_store": {},
        "ingested_mri_ids": set(),
        "ingested_gt_ids": set(),
        "active_case_source": None,  # Set dynamically on first render or user choice
        "active_real_patient_id": None,
        "active_real_mri_file": None,
        "active_real_gt_file": "None (No Ground Truth)",
        "active_real_slice_idx": None,
        "active_real_4d_channel": 0,
        "active_prep_size": (256, 256),
        "active_prep_norm": "minmax",
        "active_threshold": 0.5,
        "active_tumor_labels": None,
        "active_labels_verified": False,
        "active_gt_signature": None,
    }
    for k, v in defaults.items():
        if k not in session_state:
            session_state[k] = v


def ingest_files_to_store(
    uploaded_list,
    store_key: str,
    id_set_key: str,
    is_mask: bool,
    session_state
) -> Tuple[List[str], List[str]]:
    """
    Appends newly uploaded files into persistent session_state stores without
    replacing existing selections or duplicating volumes.

    Returns:
        (warnings, errors)
    """
    warnings: List[str] = []
    errors: List[str] = []
    if not uploaded_list:
        return warnings, errors

    for uf in uploaded_list:
        token = getattr(uf, "file_id", None) or f"{uf.name}:{uf.size}"
        if token in session_state[id_set_key]:
            continue
        session_state[id_set_key].add(token)

        if uf.name in session_state[store_key]:
            warnings.append(
                f"'{uf.name}' is already in the selection list; kept the previously uploaded file."
            )
            continue

        file_bytes = uf.getvalue()
        record, err, info_msg = load_volume_or_slice_from_bytes(file_bytes, uf.name, is_mask=is_mask)
        if err:
            errors.append(err)
        elif record is not None:
            record["info_msg"] = info_msg
            record["derived_patient_id"] = derive_patient_id(record)
            session_state[store_key][uf.name] = record

            # Automatically switch shared mode to real patient cases on fresh real upload
            if not is_mask and session_state.get("active_case_source") is None:
                session_state["active_case_source"] = "Real Uploaded Patient Cases"

    return warnings, errors


def remove_uploaded_file(filename: str, is_mask: bool, session_state) -> None:
    """Removes a single uploaded MRI or ground-truth file without clearing other selections."""
    store_key = "uploaded_gt_store" if is_mask else "uploaded_mri_store"
    if filename in session_state.get(store_key, {}):
        del session_state[store_key][filename]

    if not is_mask and session_state.get("active_real_mri_file") == filename:
        session_state["active_real_mri_file"] = None
    if is_mask and session_state.get("active_real_gt_file") == filename:
        session_state["active_real_gt_file"] = "None (No Ground Truth)"

    for res_key in ("last_seg_result", "ml_pred_result"):
        res = session_state.get(res_key)
        if isinstance(res, dict) and (
            res.get("source_name") == filename or res.get("gt_name") == filename
        ):
            session_state[res_key] = None


def build_patient_registry(session_state) -> Dict[str, Dict[str, Any]]:
    """
    Constructs a lightweight registry grouping uploaded MRI and segmentation records
    by patient_id using references (zero array duplication).
    """
    mri_store = session_state.get("uploaded_mri_store", {})
    gt_store = session_state.get("uploaded_gt_store", {})
    registry: Dict[str, Dict[str, Any]] = {}

    for fname, rec in mri_store.items():
        pid = rec.get("derived_patient_id") or derive_patient_id(rec)
        if pid not in registry:
            registry[pid] = {
                "patient_id": pid,
                "dataset_source": "BraTS-Africa / Clinical NIfTI Upload" if rec.get("is_nifti") else "Uploaded MRI Image / NPY",
                "mri_files": {},
                "modalities_present": {"T1": False, "T1ce": False, "T2": False, "FLAIR": False},
                "gt_files": {},
            }
        registry[pid]["mri_files"][fname] = rec
        mod = (rec.get("modality") or "").lower()
        group = CANONICAL_MODALITY_GROUP.get(mod)
        if group:
            registry[pid]["modalities_present"][group] = True

    for gname, grec in gt_store.items():
        pid = grec.get("derived_patient_id") or derive_patient_id(grec)
        # If patient exists from MRI upload, attach GT there; otherwise track under its own ID
        if pid in registry:
            registry[pid]["gt_files"][gname] = grec

    return registry


def sync_active_patient_selection(session_state, registry: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Ensures active patient, modality/file, slice index, and paired GT remain valid and synchronized
    across dashboard pages. Returns a bundle for the currently active real patient or None.
    """
    if not registry:
        session_state["active_real_patient_id"] = None
        session_state["active_real_mri_file"] = None
        return None

    pids = list(registry.keys())
    cur_pid = session_state.get("active_real_patient_id")
    if cur_pid not in registry:
        cur_pid = pids[0]
        session_state["active_real_patient_id"] = cur_pid

    patient = registry[cur_pid]
    mri_files = list(patient["mri_files"].keys())
    if not mri_files:
        return None

    cur_mri_file = session_state.get("active_real_mri_file")
    if cur_mri_file not in patient["mri_files"]:
        cur_mri_file = mri_files[0]
        session_state["active_real_mri_file"] = cur_mri_file

    mri_rec = patient["mri_files"][cur_mri_file]
    gt_store = session_state.get("uploaded_gt_store", {})
    cur_gt = session_state.get("active_real_gt_file", "None (No Ground Truth)")

    # Auto-suggest matching GT only when none is explicitly paired or previous GT no longer exists
    if cur_gt != "None (No Ground Truth)" and cur_gt not in gt_store:
        cur_gt = "None (No Ground Truth)"
    if cur_gt == "None (No Ground Truth)" and patient["gt_files"]:
        cur_gt = list(patient["gt_files"].keys())[0]
    session_state["active_real_gt_file"] = cur_gt

    # Synchronize slice index within valid bounds
    num_slices = mri_rec["num_slices"]
    cur_z = session_state.get("active_real_slice_idx")
    if cur_z is None or not isinstance(cur_z, int) or cur_z < 0 or cur_z >= num_slices:
        cur_z = num_slices // 2 if num_slices > 1 else 0
        session_state["active_real_slice_idx"] = cur_z

    return {
        "patient": patient,
        "patient_id": cur_pid,
        "mri_file": cur_mri_file,
        "mri_record": mri_rec,
        "gt_file": cur_gt,
        "gt_record": gt_store.get(cur_gt) if cur_gt != "None (No Ground Truth)" else None,
        "slice_idx": cur_z,
    }


def to_display_float(arr: np.ndarray) -> np.ndarray:
    """Scales any 2D MRI array into [0.0, 1.0] for crisp visualization without modifying raw arrays."""
    a = np.asarray(arr, dtype=np.float32)
    mn, mx = float(a.min()), float(a.max())
    if mx - mn > 1e-6:
        return (a - mn) / (mx - mn)
    return np.zeros_like(a)
