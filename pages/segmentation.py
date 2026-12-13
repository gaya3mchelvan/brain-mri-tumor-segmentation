"""
Segmentation Demo Page: Interactive Brain MRI Preprocessing, Prediction, and Evaluation.
Demonstration-oriented interface showcasing U-Net tumor segmentation with real-time analytics
and scientific Real / Simulation fallback modes.
"""

import os
import streamlit as st
import numpy as np
import pandas as pd
import cv2
from utils.mri_generator import (
    generate_realistic_mri_case,
    DEMO_CASE_METADATA
)
from utils.image_utils import (
    extract_axial_slice,
    verify_mri_mask_alignment,
    inspect_segmentation_labels,
    map_tumor_labels_to_binary,
    validate_mri_slice
)
from utils.patient_manager import (
    init_shared_patient_state,
    ingest_files_to_store,
    remove_uploaded_file,
    build_patient_registry,
    sync_active_patient_selection,
    to_display_float
)
from utils.visualization import create_tumor_overlay, create_error_comparison_overlay
from ml.preprocessing import preprocess_mri_slice
from ml.predict import run_unet_inference, is_model_available, DEFAULT_WEIGHTS_PATH
from ml.evaluation import evaluate_segmentation


def _init_upload_stores():
    """Initializes persistent upload dictionaries via shared patient state."""
    init_shared_patient_state(st.session_state)


def _ingest_uploaded_files(uploaded_list, store_key: str, id_set_key: str, is_mask: bool = False):
    """Appends newly uploaded files into persistent session_state without replacing existing entries."""
    warnings, errors = ingest_files_to_store(
        uploaded_list, store_key, id_set_key, is_mask=is_mask, session_state=st.session_state
    )
    for w in warnings:
        st.warning(f"⚠️ {w}")
    for e in errors:
        st.error(f"❌ {e}")


def _to_display_float(arr: np.ndarray) -> np.ndarray:
    """Scales any 2D MRI array into [0.0, 1.0] for crisp st.image preview without mutating raw data."""
    return to_display_float(arr)


def render_segmentation_page():
    weights_ready = is_model_available(DEFAULT_WEIGHTS_PATH)

    st.markdown("""
    <div style="margin-bottom: 16px;">
        <h2 style="margin: 0; color: #f8fafc;">🩺 Interactive Segmentation Demonstration</h2>
        <p style="color: #94a3b8; font-size: 0.95rem; margin-top: 4px;">
            End-to-end clinical workflow: MRI slice ingestion, clinical intensity normalization, real U-Net CNN inference, and quantitative lesion overlap validation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Real Execution Status Banner
    if weights_ready:
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 8px; padding: 10px 16px; margin-bottom: 18px; color: #6ee7b7; font-size: 0.9rem;">
            🔬 <strong>Active Mode: REAL U-NET EXECUTION</strong> — Loaded final Colab checkpoint from <code>models/best_unet_checkpoint.pth</code> (31,036,481 parameters, base_features=64). Forward pass executes genuine deep convolution layers.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 8px; padding: 12px 16px; margin-bottom: 18px; color: #fca5a5; font-size: 0.88rem;">
            ⚠️ <strong>Model Checkpoint Unavailable:</strong> <code>models/best_unet_checkpoint.pth</code> not found.<br>
            Real execution requires the trained checkpoint in the <code>models/</code> directory.
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 1. MRI SCAN INPUT & BENCHMARK SELECTOR
    # -------------------------------------------------------------------------
    st.markdown("### 📥 1. MRI Scan Input")
    col_mode, col_loader = st.columns([1, 2], gap="medium")

    with col_mode:
        _init_upload_stores()
        has_real_uploads = len(st.session_state["uploaded_mri_store"]) > 0
        default_src_idx = 1 if (has_real_uploads and st.session_state.get("active_case_source") == "Real Uploaded Patient Cases") else 0
        input_source = st.radio(
            "Select MRI Source:",
            ["Realistic BraTS Benchmark Cases", "Upload Custom MRI File"],
            index=default_src_idx,
            help="Select an anatomically detailed benchmark case or upload your own 2D MRI slice / NIfTI volume."
        )
        if input_source == "Upload Custom MRI File" and has_real_uploads:
            st.session_state["active_case_source"] = "Real Uploaded Patient Cases"
        elif input_source == "Realistic BraTS Benchmark Cases":
            st.session_state["active_case_source"] = "Demo Cases (CASE_01–CASE_05)"

    raw_image = None
    ground_truth_mask = None
    source_name = ""
    active_case_id = None
    case_meta = None
    eval_valid = True
    eval_block_reason = None
    selected_slice_idx = None

    with col_loader:
        if input_source == "Realistic BraTS Benchmark Cases":
            # Map friendly display names
            case_keys = list(DEMO_CASE_METADATA.keys())
            case_labels = [f"{DEMO_CASE_METADATA[k]['title']} ({'Tumor' if DEMO_CASE_METADATA[k]['has_tumor'] else 'Healthy Control'})" for k in case_keys]
            
            # Sync with session state default
            default_case = st.session_state.get("selected_demo_case", "case_01")
            default_idx = case_keys.index(default_case) if default_case in case_keys else 0

            chosen_label = st.selectbox("Select Benchmark Case:", case_labels, index=default_idx)
            active_case_id = case_keys[case_labels.index(chosen_label)]
            st.session_state["selected_demo_case"] = active_case_id

            raw_image, ground_truth_mask, case_meta = generate_realistic_mri_case(active_case_id, size=256)
            source_name = f"{active_case_id}.npy"

            # Case info card
            case_type_badge = "<span class='badge-ready'>Healthy Brain (Zero Lesion)</span>" if not case_meta["has_tumor"] else "<span class='badge-pending'>Pathological Lesion</span>"
            st.markdown(f"""
            <div style="background: #141b2d; border-radius: 8px; padding: 10px 14px; margin-top: 6px; border: 1px solid rgba(255,255,255,0.06); font-size: 0.85rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <strong style="color: #f8fafc;">{case_meta['title']}</strong>
                    {case_type_badge}
                </div>
                <div style="color: #94a3b8;">{case_meta['description']}</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            _init_upload_stores()

            up_col1, up_col2 = st.columns(2, gap="medium")
            with up_col1:
                uploaded_mri_files = st.file_uploader(
                    "Upload Brain MRI Files (PNG, JPG, JPEG, NPY, .nii, .nii.gz):",
                    type=["png", "jpg", "jpeg", "npy", "nii", "gz"],
                    accept_multiple_files=True,
                    key="seg_multi_mri_uploader",
                    help="Select one or multiple MRI files. Previously selected files are preserved across selections."
                )
                _ingest_uploaded_files(uploaded_mri_files, "uploaded_mri_store", "ingested_mri_ids", is_mask=False)

            with up_col2:
                uploaded_gt_files = st.file_uploader(
                    "Upload Ground-Truth Segmentation Masks (PNG, JPG, NPY, .nii, .nii.gz):",
                    type=["png", "jpg", "jpeg", "npy", "nii", "gz"],
                    accept_multiple_files=True,
                    key="seg_multi_gt_uploader",
                    help="Accepts matching NIfTI segmentation volumes (e.g. BraTS-SSA-*-seg.nii.gz) or 2D masks."
                )
                _ingest_uploaded_files(uploaded_gt_files, "uploaded_gt_store", "ingested_gt_ids", is_mask=True)

            mri_store = st.session_state["uploaded_mri_store"]
            gt_store = st.session_state["uploaded_gt_store"]

            # Persistent Uploaded Files Manager (Individual Removal Supported)
            if mri_store or gt_store:
                mgr_col1, mgr_col2 = st.columns(2, gap="medium")
                with mgr_col1:
                    st.markdown(f"**Selected MRI Files ({len(mri_store)}):**")
                    for fname in list(mri_store.keys()):
                        rec = mri_store[fname]
                        tag = f"{rec['patient_id']} | {rec['modality'].upper()}" if rec.get("patient_id") and rec.get("modality") else f"{rec['shape']}"
                        row_a, row_b = st.columns([4, 1])
                        with row_a:
                            st.caption(f"📄 `{fname}` ({tag})")
                        with row_b:
                            if st.button("✕", key=f"rm_mri_{fname}", help=f"Remove {fname}"):
                                remove_uploaded_file(fname, is_mask=False, session_state=st.session_state)
                                st.rerun()

                with mgr_col2:
                    st.markdown(f"**Selected Ground-Truth Masks ({len(gt_store)}):**")
                    for gname in list(gt_store.keys()):
                        grec = gt_store[gname]
                        gtag = f"{grec['patient_id']} | SEG" if grec.get("patient_id") else f"{grec['shape']}"
                        row_a, row_b = st.columns([4, 1])
                        with row_a:
                            st.caption(f"🎯 `{gname}` ({gtag})")
                        with row_b:
                            if st.button("✕", key=f"rm_gt_{gname}", help=f"Remove {gname}"):
                                remove_uploaded_file(gname, is_mask=True, session_state=st.session_state)
                                st.rerun()

            # Single-Patient Active Pairing & Synchronized Slice Selection
            if mri_store:
                registry = build_patient_registry(st.session_state)
                mri_names = list(mri_store.keys())
                cur_mri = st.session_state.get("active_real_mri_file")
                mri_def_idx = mri_names.index(cur_mri) if cur_mri in mri_names else 0
                active_mri_name = st.selectbox(
                    "Active MRI Volume / Slice for Segmentation:",
                    mri_names,
                    index=mri_def_idx,
                    key="seg_active_mri_name"
                )
                mri_rec = mri_store[active_mri_name]
                source_name = active_mri_name
                st.session_state["active_case_source"] = "Real Uploaded Patient Cases"
                st.session_state["active_real_mri_file"] = active_mri_name
                st.session_state["active_real_patient_id"] = mri_rec.get("derived_patient_id")

                if mri_rec.get("info_msg"):
                    st.info(f"ℹ️ {mri_rec['info_msg']}")

                mod_tag = (mri_rec.get("modality") or "unknown").upper()
                st.warning(
                    f"⚠️ **Modality Check (`{mod_tag}`):** `models/best_unet_checkpoint.pth` expects 1 input channel "
                    "and does not store a modality label in its checkpoint metadata. Confirm this MRI volume matches "
                    "the exact modality used when training the checkpoint in Colab before interpreting Dice/IoU."
                )

                ch_idx = 0
                if mri_rec["ndim"] == 4:
                    ch_idx = st.selectbox("Select 4D Volume Channel:", list(range(mri_rec["shape"][3])), key="seg_4d_ch")
                st.session_state["active_real_4d_channel"] = ch_idx

                if mri_rec["num_slices"] > 1:
                    saved_z = st.session_state.get("active_real_slice_idx")
                    def_z = saved_z if (isinstance(saved_z, int) and 0 <= saved_z < mri_rec["num_slices"]) else (mri_rec["num_slices"] // 2)
                    chosen_z = st.slider(
                        "Axial Slice Index (Applied Identically to MRI & Ground Truth):",
                        min_value=0,
                        max_value=mri_rec["num_slices"] - 1,
                        value=def_z,
                        key="seg_axial_slice_idx"
                    )
                else:
                    chosen_z = 0

                raw_image, selected_slice_idx = extract_axial_slice(mri_rec, slice_idx=chosen_z, channel_idx=ch_idx)
                st.session_state["active_real_slice_idx"] = selected_slice_idx

                # Ground-Truth Pairing
                gt_options = ["None (No Ground Truth)"] + list(gt_store.keys())
                default_gt_idx = 0
                saved_gt = st.session_state.get("active_real_gt_file")
                if saved_gt in gt_options:
                    default_gt_idx = gt_options.index(saved_gt)
                elif mri_rec.get("patient_id"):
                    for idx, gname in enumerate(gt_store.keys(), start=1):
                        if gt_store[gname].get("patient_id") == mri_rec["patient_id"]:
                            default_gt_idx = idx
                            break

                active_gt_name = st.selectbox(
                    "Paired Ground-Truth Segmentation File:",
                    gt_options,
                    index=default_gt_idx,
                    key="seg_active_gt_name"
                )
                st.session_state["active_real_gt_file"] = active_gt_name

                gt_sig = f"{active_mri_name}::{active_gt_name}"
                if st.session_state.get("active_gt_signature") != gt_sig:
                    st.session_state["active_gt_signature"] = gt_sig
                    st.session_state["active_labels_verified"] = False
                    st.session_state["active_tumor_labels"] = None

                if active_gt_name != "None (No Ground Truth)":
                    gt_rec = gt_store[active_gt_name]
                    aligned_ok, align_errors, align_details = verify_mri_mask_alignment(mri_rec, gt_rec)

                    if not aligned_ok:
                        eval_valid = False
                        eval_block_reason = " | ".join(align_errors)
                        st.error("❌ **Spatial / Patient Alignment Error (Evaluation Blocked):**\n- " + "\n- ".join(align_errors))
                    else:
                        gt_slice_raw, gt_used_z = extract_axial_slice(gt_rec, slice_idx=selected_slice_idx)
                        st.success(
                            f"✅ **Volumes Aligned:** MRI `{mri_rec['shape']}` == Mask `{gt_rec['shape']}` | "
                            f"Slice `{selected_slice_idx}/{mri_rec['num_slices'] - 1}`"
                            + (f" | Orientation: `{''.join(mri_rec['axcodes'])}` | Affine max diff: `{align_details['affine_max_diff']:.2e}`"
                               if mri_rec.get("is_nifti") else "")
                        )

                        # Inspect original preserved labels before mapping
                        slice_lbl_info = inspect_segmentation_labels(gt_slice_raw)
                        vol_lbl_info = inspect_segmentation_labels(gt_rec["volume"])
                        with st.expander("🔍 Ground-Truth Label Inspection & Tumor Mapping", expanded=True):
                            st.caption(
                                f"Raw mask dtype: `{vol_lbl_info['dtype']}` | "
                                f"Volume unique labels: `{vol_lbl_info['unique_labels']}` | "
                                f"Slice {selected_slice_idx} unique labels: `{slice_lbl_info['unique_labels']}`"
                            )
                            st.dataframe(pd.DataFrame(slice_lbl_info["label_summary"]), use_container_width=True, hide_index=True)

                            avail_nonzero = vol_lbl_info["non_zero_labels"] or slice_lbl_info["non_zero_labels"]
                            if avail_nonzero:
                                saved_lbls = st.session_state.get("active_tumor_labels")
                                def_lbls = [l for l in saved_lbls if l in avail_nonzero] if saved_lbls is not None else avail_nonzero
                                chosen_labels = st.multiselect(
                                    "Select Tumor Label Values to Include in Binary Target Mask:",
                                    options=avail_nonzero,
                                    default=def_lbls,
                                    key="seg_tumor_labels_sel"
                                )
                            else:
                                chosen_labels = []
                                st.info("ℹ️ Selected mask contains only label `0` (no tumor pixels present in volume).")
                            st.session_state["active_tumor_labels"] = chosen_labels

                            labels_verified = st.checkbox(
                                "Confirm tumor label mapping and spatial alignment for Dice/IoU evaluation",
                                value=bool(st.session_state.get("active_labels_verified", False)),
                                key="seg_labels_verified_chk"
                            )
                            st.session_state["active_labels_verified"] = labels_verified

                        if labels_verified:
                            ground_truth_mask = map_tumor_labels_to_binary(gt_slice_raw, chosen_labels, target_size=None)
                            eval_valid = True
                        else:
                            # Keep unverified raw slice only for visual inspection; block Dice/IoU until confirmed
                            ground_truth_mask = None
                            eval_valid = False
                            eval_block_reason = "Tumor label mapping has not been verified yet. Confirm the checkbox under 'Ground-Truth Label Inspection' to enable Dice/IoU."
                else:
                    eval_valid = False
                    eval_block_reason = "Ground-truth unavailable. Quantitative evaluation cannot be performed."
                sync_active_patient_selection(st.session_state, registry)

    if raw_image is None:
        st.warning("⚠️ No MRI image currently loaded. Please select a benchmark case or upload a file above.")
        return

    # Validation check
    val_ok, val_err = validate_mri_slice(raw_image)
    if not val_ok:
        st.error(f"❌ Invalid MRI Image Data: {val_err}")
        return

    # -------------------------------------------------------------------------
    # 2. CLINICAL IMAGE PREPROCESSING CONTROLS & PREVIEW
    # -------------------------------------------------------------------------
    st.markdown("### ⚙️ 2. Clinical Image Preprocessing")

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        target_res = st.selectbox(
            "Target Resolution:",
            [(256, 256), (128, 128), (512, 512)],
            index=0,
            format_func=lambda x: f"{x[0]} × {x[1]} px",
            key="seg_target_res"
        )
    with col_ctrl2:
        norm_type = st.selectbox(
            "Intensity Normalization:",
            ["minmax", "zscore"],
            index=0,
            format_func=lambda x: "Min-Max Normalization [0.0, 1.0]" if x == "minmax" else "Brain Z-Score (Zero-Mean, Unit-Variance)",
            key="seg_norm_type"
        )
    with col_ctrl3:
        threshold_val = st.slider(
            "Segmentation Decision Threshold:",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="Sigmoid probability cutoff for declaring a pixel tumorous.",
            key="seg_threshold"
        )
    st.session_state["active_prep_size"] = target_res
    st.session_state["active_prep_norm"] = norm_type
    st.session_state["active_threshold"] = threshold_val

    # Perform actual preprocessing on slice
    preprocessed_img = preprocess_mri_slice(raw_image, target_size=target_res, norm_method=norm_type)

    # Preprocessing Inspection Metrics Card
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric("Original Dimensions", f"{raw_image.shape[0]} × {raw_image.shape[1]}")
    with col_stat2:
        st.metric("Target Input Shape", f"{preprocessed_img.shape[0]} × {preprocessed_img.shape[1]}")
    with col_stat3:
        st.metric("Raw Intensity Range", f"[{raw_image.min():.2f}, {raw_image.max():.2f}]")
    with col_stat4:
        st.metric("Normalized Range", f"[{preprocessed_img.min():.2f}, {preprocessed_img.max():.2f}]")

    # Side-by-Side Preview of Original and Preprocessed
    col_pv1, col_pv2 = st.columns(2)
    with col_pv1:
        st.markdown(f"**Original Scan Slice** (`{source_name}`)")
        st.image(_to_display_float(raw_image), clamp=True, use_container_width=True)
    with col_pv2:
        st.markdown(f"**Preprocessed Input to U-Net** ({target_res[0]}×{target_res[1]}, {norm_type})")
        st.image(preprocessed_img, clamp=True, use_container_width=True)

    # -------------------------------------------------------------------------
    # 3. TUMOR SEGMENTATION EXECUTION
    # -------------------------------------------------------------------------
    st.markdown("### 🔮 3. Tumor Segmentation Execution")

    col_dev, col_btn = st.columns([1, 2])
    with col_dev:
        device_opt = st.selectbox(
            "Target Device Placement:",
            ["auto", "cpu", "cuda"],
            format_func=lambda d: "Automatic (Detect Best)" if d == "auto" else d.upper(),
            key="seg_device"
        )

    with col_btn:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_btn = st.button("🚀 Run Real U-Net Segmentation", use_container_width=True, key="seg_run_btn")

    if "last_seg_result" not in st.session_state:
        st.session_state["last_seg_result"] = None

    if run_btn:
        with st.spinner("Executing forward pass through U-Net CNN architecture..."):
            pred_mask, latency_ms, error_msg = run_unet_inference(
                image=preprocessed_img,
                device_name=device_opt,
                target_size=target_res,
                threshold=threshold_val,
                norm_method=norm_type,
                is_preprocessed=True
            )

            if error_msg is not None:
                st.session_state["last_seg_result"] = None
                st.error(f"❌ **Segmentation Notice:**\n\n{error_msg}")
            else:
                st.session_state["last_seg_result"] = {
                    "mask": pred_mask,
                    "latency_ms": latency_ms,
                    "raw_image": raw_image,
                    "preprocessed_img": preprocessed_img,
                    "ground_truth": ground_truth_mask,
                    "eval_valid": eval_valid,
                    "eval_block_reason": eval_block_reason,
                    "source_name": source_name,
                    "gt_name": st.session_state.get("seg_active_gt_name") if input_source != "Realistic BraTS Benchmark Cases" else None,
                    "slice_idx": selected_slice_idx,
                    "device": device_opt,
                    "threshold": threshold_val,
                    "case_meta": case_meta
                }
                st.success(f"✅ [REAL U-NET FORWARD PASS] Completed in **{latency_ms:.2f} ms**.")

    # -------------------------------------------------------------------------
    # 4. RESULTS & VISUAL DEMONSTRATION PANELS
    # -------------------------------------------------------------------------
    seg_res = st.session_state["last_seg_result"]

    if seg_res is not None:
        st.markdown("### 📊 4. Segmentation Results & Clinical Visualizations")

        p_mask = seg_res["mask"]
        p_raw = seg_res.get("raw_image")
        p_img = seg_res["preprocessed_img"]
        p_gt = seg_res["ground_truth"]
        p_latency = seg_res["latency_ms"]
        p_eval_valid = seg_res.get("eval_valid", p_gt is not None)
        p_eval_block = seg_res.get("eval_block_reason")
        bin_disp = (p_mask > 0).astype(np.uint8) * 255

        # Resize GT mask to match target resolution using nearest-neighbor ONLY
        resized_gt = None
        if p_eval_valid and p_gt is not None:
            if p_gt.shape != p_mask.shape:
                resized_gt = cv2.resize(p_gt.astype(np.float32), (p_mask.shape[1], p_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                resized_gt = (resized_gt > 0.5).astype(np.float32)
            else:
                resized_gt = (p_gt > 0.5).astype(np.float32)

        # Quantitative Metrics Row
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Inference Latency", f"{p_latency:.2f} ms")

        metrics = None
        if resized_gt is not None and p_eval_valid:
            metrics = evaluate_segmentation(p_mask, resized_gt)
            
            with col_m2:
                if metrics["is_healthy_ground_truth"] and metrics["is_true_negative"]:
                    st.metric("Dice Score", "1.0000", "True Negative (100%)")
                elif metrics["is_healthy_ground_truth"]:
                    st.metric("Dice Score", "0.0000", f"False Positive ({metrics['pred_pixels']} px)")
                else:
                    st.metric("Dice Score", f"{metrics['dice']:.4f}", f"{metrics['dice_percent']:.1f}%")
            with col_m3:
                if metrics["is_healthy_ground_truth"] and metrics["is_true_negative"]:
                    st.metric("IoU Score", "1.0000", "True Negative (100%)")
                elif metrics["is_healthy_ground_truth"]:
                    st.metric("IoU Score", "0.0000", f"False Positive ({metrics['pred_pixels']} px)")
                else:
                    st.metric("IoU Score", f"{metrics['iou']:.4f}", f"{metrics['iou_percent']:.1f}%")
            with col_m4:
                tumor_voxels = int(np.sum(p_mask > 0))
                total_voxels = p_mask.size
                st.metric("Tumor Area Ratio", f"{(tumor_voxels / total_voxels) * 100:.2f}%", f"{tumor_voxels} voxels")
        else:
            with col_m2:
                st.metric("Dice Score", "N/A")
            with col_m3:
                st.metric("IoU Score", "N/A")
            with col_m4:
                tumor_voxels = int(np.sum(p_mask > 0))
                st.metric("Predicted Tumor", f"{tumor_voxels} voxels", "GT Pending/Invalid")
            st.caption(f"ℹ️ {p_eval_block or 'Dice and IoU are omitted until aligned, verified ground truth is paired.'}")

        # Demonstration Tabs
        tab_three_panel, tab_comparison, tab_math = st.tabs([
            "🖼️ Three-Panel Inspection",
            "🔍 Ground-Truth Comparison & Error Map",
            "📐 Mathematical Formulations (Dice & IoU)"
        ])

        with tab_three_panel:
            overlay_img = create_tumor_overlay(p_img, p_mask)
            raw_disp = _to_display_float(p_raw) if p_raw is not None else p_img
            if resized_gt is not None:
                col_res1, col_res2, col_res3, col_res4 = st.columns(4)
                with col_res1:
                    st.markdown("**1. Original MRI Slice**")
                    st.image(raw_disp, clamp=True, use_container_width=True)
                with col_res2:
                    st.markdown("**2. Ground-Truth Mask**")
                    gt_disp_panel = (resized_gt > 0).astype(np.uint8) * 255
                    st.image(gt_disp_panel, clamp=True, use_container_width=True)
                with col_res3:
                    st.markdown("**3. Predicted Mask (0=Black, 255=White)**")
                    st.image(bin_disp, clamp=True, use_container_width=True)
                with col_res4:
                    st.markdown("**4. MRI + Prediction Overlay**")
                    st.image(overlay_img, clamp=True, use_container_width=True)
            else:
                col_res1, col_res2, col_res3 = st.columns(3)
                with col_res1:
                    st.markdown("**1. Original / Preprocessed Slice**")
                    st.image(raw_disp, clamp=True, use_container_width=True)
                with col_res2:
                    st.markdown("**2. Predicted Tumor Mask (Binary: 0=Black, 255=White)**")
                    st.image(bin_disp, clamp=True, use_container_width=True)
                with col_res3:
                    st.markdown("**3. Translucent Tumor Overlay**")
                    st.image(overlay_img, clamp=True, use_container_width=True)

        with tab_comparison:
            if resized_gt is not None:
                err_overlay = create_error_comparison_overlay(p_img, p_mask, resized_gt)

                col_cmp1, col_cmp2, col_cmp3 = st.columns(3)
                with col_cmp1:
                    st.markdown("**Ground-Truth Annotations**")
                    gt_disp = (resized_gt > 0).astype(np.uint8) * 255
                    st.image(gt_disp, clamp=True, use_container_width=True)
                with col_cmp2:
                    st.markdown("**U-Net Predicted Mask**")
                    st.image(bin_disp, clamp=True, use_container_width=True)
                with col_cmp3:
                    st.markdown("**Confusion Classification Map**")
                    st.image(err_overlay, clamp=True, use_container_width=True)

                st.markdown("""
                <div style="background: #1e293b; border-radius: 8px; padding: 12px; margin-top: 10px; border: 1px solid #334155; font-size: 0.85rem; color: #cbd5e1;">
                    <strong>Confusion Map Legend:</strong>
                    &nbsp;&nbsp;🟢 <span style="color: #34d399; font-weight: 600;">True Positive (TP)</span>: Accurate lesion overlap
                    &nbsp;&nbsp;|&nbsp;&nbsp;🔴 <span style="color: #f87171; font-weight: 600;">False Positive (FP)</span>: Over-segmented normal tissue
                    &nbsp;&nbsp;|&nbsp;&nbsp;🟡 <span style="color: #fbbf24; font-weight: 600;">False Negative (FN)</span>: Missed lesion voxels
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("ℹ️ Ground-truth comparison and confusion mapping require a paired ground-truth mask. Select a benchmark case or upload a mask.")

        with tab_math:
            st.markdown("#### Rigorous Mathematical Formulations for Evaluation")
            col_eq1, col_eq2 = st.columns(2)

            with col_eq1:
                st.markdown("##### Dice Similarity Coefficient (DSC)")
                st.latex(r"\text{DSC}(X, Y) = \frac{2 \cdot |X \cap Y| + \epsilon}{|X| + |Y| + \epsilon}")
                st.markdown(r"""
                - Measures harmonic agreement between predicted tumor set $X$ and ground-truth set $Y$.
                - $\epsilon = 10^{-6}$ prevents division by zero in empty slices.
                - Range: $[0.0, 1.0]$, where $1.0$ indicates perfect spatial overlap.
                """)

            with col_eq2:
                st.markdown("##### Intersection over Union (IoU / Jaccard)")
                st.latex(r"\text{IoU}(X, Y) = \frac{|X \cap Y| + \epsilon}{|X \cup Y| + \epsilon} = \frac{|X \cap Y| + \epsilon}{|X| + |Y| - |X \cap Y| + \epsilon}")
                st.markdown(r"""
                - Represents the ratio of overlapping lesion area to total combined union area.
                - Strictly more sensitive to false-positive boundary deviations than DSC.
                - Relationship: $\text{DSC} = \frac{2 \cdot \text{IoU}}{1 + \text{IoU}}$.
                """)

            if metrics is not None:
                st.markdown("---")
                st.markdown(f"**Calculated Score Breakdown for Active Slice:**")
                st.write(fr"- Intersection $|X \cap Y|$: `{metrics.get('intersection', 0)}` voxels")
                st.write(f"- Predicted Tumor $|X|$: `{metrics.get('pred_pixels', 0)}` voxels")
                st.write(f"- Ground-Truth Tumor $|Y|$: `{metrics.get('gt_pixels', 0)}` voxels")
                st.write(f"- Classification Outcome: `{metrics.get('classification_status', 'N/A')}`")
                st.write(f"- Calculated DSC: `{metrics['dice']:.5f}` ({metrics['dice_percent']:.2f}%)")
                st.write(f"- Calculated IoU: `{metrics['iou']:.5f}` ({metrics['iou_percent']:.2f}%)")

    else:
        st.markdown("""
        <div class="medical-card" style="text-align: center; color: #94a3b8; padding: 36px;">
            <div style="font-size: 2rem; margin-bottom: 8px;">🩺</div>
            <div style="font-weight: 600; font-size: 1.05rem; color: #cbd5e1;">Awaiting Segmentation Execution</div>
            <p style="font-size: 0.88rem; margin-top: 6px; max-width: 500px; margin-left: auto; margin-right: auto;">
                Select a benchmark MRI scan or upload your own slice above, adjust clinical parameters, and click <strong>Run U-Net Segmentation</strong> to view prediction panels and quantitative metrics.
            </p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    render_segmentation_page()
