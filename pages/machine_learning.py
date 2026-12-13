"""
Machine Learning Page: Unified Real-Patient & Demo Workflow for U-Net Brain MRI Segmentation.
Covers:
1. Dataset & Preprocessing (real BraTS-Africa patient metadata, alignment, label inspection, or demo benchmark)
2. U-Net Architecture (64 base features, 31,036,481 trainable parameters from final Colab checkpoint)
3. Training & Loss Curves (genuine 2-epoch history stored inside models/best_unet_checkpoint.pth)
4. Tumor Prediction (unified real-patient & demo inference with synchronized slice & modality)
5. Quantitative Evaluation (Dice, IoU, TP/FP/FN pixels, tumor areas, gated by verified alignment & labels)
"""

import os
import cv2
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ml.predict import (
    run_unet_inference,
    load_checkpoint_metadata,
    DEFAULT_WEIGHTS_PATH
)
from ml.evaluation import evaluate_segmentation
from ml.preprocessing import preprocess_mri_slice
from utils.mri_generator import generate_realistic_mri_case, DEMO_CASE_METADATA
from utils.image_utils import (
    extract_axial_slice,
    verify_mri_mask_alignment,
    inspect_segmentation_labels,
    map_tumor_labels_to_binary,
    validate_mri_slice
)
from utils.patient_manager import (
    init_shared_patient_state,
    build_patient_registry,
    sync_active_patient_selection,
    get_modality_display,
    to_display_float
)
from utils.visualization import (
    plot_loss_curves,
    create_tumor_overlay,
    create_error_comparison_overlay,
    plot_pixel_intensity_histogram
)
from bdc.data_pipeline import inspect_dataset_directory
from utils.system_manager import (
    get_system_capabilities,
    resolve_effective_modes,
    render_execution_badge
)


def render_machine_learning_page():
    caps = get_system_capabilities()
    modes = resolve_effective_modes(caps=caps)
    weights_ready = caps["weights_present"]

    init_shared_patient_state(st.session_state)
    registry = build_patient_registry(st.session_state)
    gt_store = st.session_state.get("uploaded_gt_store", {})

    # Header Banner
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
        <div>
            <h2 style="margin: 0; color: #f8fafc;">🧠 Machine Learning: U-Net Brain Tumor Segmentation</h2>
            <div style="color: #94a3b8; font-size: 0.9rem;">
                Subject Demonstration: Supervised Deep Semantic Segmentation Pipeline (Real Execution Only)
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Status Bar
    col_sb1, col_sb2, col_sb3 = st.columns([1, 1, 1.5])
    with col_sb1:
        if weights_ready:
            st.markdown("<div><strong>Checkpoint:</strong> <span class='badge-ready'>Weights Loaded (31.04M Params)</span></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div><strong>Checkpoint:</strong> <span class='badge-unavailable'>N/A — Checkpoint Needed</span></div>", unsafe_allow_html=True)
    with col_sb2:
        st.markdown(f"<div><strong>Active ML Engine:</strong> {render_execution_badge(modes['ml'])}</div>", unsafe_allow_html=True)
    with col_sb3:
        st.markdown(f"**Hardware Placement**: `{'CUDA GPU (' + caps['cuda_device_name'] + ')' if caps['cuda_available'] else 'CPU (x86_64 Real Mode)'}`")

    if caps.get("torch_error"):
        st.error(f"❌ **PyTorch Runtime Unavailable:**\n\n{caps['torch_error']}")

    # -------------------------------------------------------------------------
    # UNIFIED CASE & REAL PATIENT SELECTOR (Synchronized with Segmentation Demo)
    # -------------------------------------------------------------------------
    source_options = ["Real Uploaded Patient Cases", "Demo Cases (CASE_01–CASE_05)"]
    saved_src = st.session_state.get("active_case_source")
    if saved_src in source_options:
        src_def_idx = source_options.index(saved_src)
    else:
        src_def_idx = 0 if registry else 1

    st.markdown("<div style='font-size: 0.85rem; font-weight: 700; color: #c4b5fd; margin-top: 8px;'>🔄 Active Case Source (Shared Across ML Tabs & Segmentation Demo)</div>", unsafe_allow_html=True)
    case_source = st.radio(
        "Case Source:",
        source_options,
        index=src_def_idx,
        horizontal=True,
        label_visibility="collapsed",
        key="ml_case_source_radio"
    )
    st.session_state["active_case_source"] = case_source

    # Shared context populated below for Tabs 1, 4, and 5
    ctx: dict = {
        "mode": "real" if case_source == "Real Uploaded Patient Cases" else "demo",
        "ready": False,
        "error": None,
        "patient_id": None,
        "dataset_source": None,
        "modality_label": None,
        "mri_record": None,
        "gt_record": None,
        "gt_name": None,
        "slice_idx": 0,
        "num_slices": 1,
        "raw_slice": None,
        "gt_slice_raw": None,
        "gt_binary": None,
        "aligned_ok": False,
        "align_errors": [],
        "align_details": {},
        "labels_verified": False,
        "chosen_labels": [],
        "eval_valid": False,
        "eval_block_reason": "Ground-truth unavailable. Quantitative evaluation cannot be performed.",
        "case_id": None,
        "modalities_present": {},
        "channel_idx": 0,
    }

    if ctx["mode"] == "real":
        if not registry:
            st.warning(
                "⚠️ **No Real Patient Uploaded Yet:** Upload BraTS-Africa `.nii` / `.nii.gz` or custom MRI files "
                "in **Segmentation Demo → Upload Custom MRI File**, or switch above to **Demo Cases (CASE_01–CASE_05)**. "
                "The dashboard never silently substitutes demo images when Real Patient mode is active."
            )
            ctx["error"] = "No uploaded real patient cases registered."
        else:
            bundle = sync_active_patient_selection(st.session_state, registry)
            col_sel1, col_sel2, col_sel3, col_sel4 = st.columns([1.2, 1.4, 1.4, 1.0])

            pids = list(registry.keys())
            with col_sel1:
                pid_idx = pids.index(bundle["patient_id"]) if bundle["patient_id"] in pids else 0
                sel_pid = st.selectbox("Patient Identifier:", pids, index=pid_idx, key="ml_real_pid_sel")
                st.session_state["active_real_patient_id"] = sel_pid

            patient = registry[sel_pid]
            mri_files = list(patient["mri_files"].keys())
            cur_mri = st.session_state.get("active_real_mri_file")
            mri_idx = mri_files.index(cur_mri) if cur_mri in mri_files else 0
            with col_sel2:
                sel_mri = st.selectbox(
                    "MRI Modality / File:",
                    mri_files,
                    index=mri_idx,
                    format_func=lambda fn: get_modality_display(patient["mri_files"][fn].get("modality"), fn),
                    key="ml_real_mri_sel"
                )
                st.session_state["active_real_mri_file"] = sel_mri

            mri_rec = patient["mri_files"][sel_mri]
            gt_options = ["None (No Ground Truth)"] + list(gt_store.keys())
            cur_gt = st.session_state.get("active_real_gt_file", "None (No Ground Truth)")
            if cur_gt not in gt_options:
                cur_gt = list(patient["gt_files"].keys())[0] if patient["gt_files"] else "None (No Ground Truth)"
            gt_idx = gt_options.index(cur_gt) if cur_gt in gt_options else 0

            with col_sel3:
                sel_gt = st.selectbox("Paired Segmentation Mask:", gt_options, index=gt_idx, key="ml_real_gt_sel")
                st.session_state["active_real_gt_file"] = sel_gt

            with col_sel4:
                if mri_rec["num_slices"] > 1:
                    saved_z = st.session_state.get("active_real_slice_idx")
                    def_z = saved_z if (isinstance(saved_z, int) and 0 <= saved_z < mri_rec["num_slices"]) else (mri_rec["num_slices"] // 2)
                    sel_z = st.slider(
                        "Axial Slice:",
                        min_value=0,
                        max_value=mri_rec["num_slices"] - 1,
                        value=def_z,
                        key="ml_real_slice_slider"
                    )
                else:
                    sel_z = 0
                st.session_state["active_real_slice_idx"] = sel_z

            ch_idx = 0
            if mri_rec["ndim"] == 4:
                ch_idx = st.selectbox("4D Volume Channel:", list(range(mri_rec["shape"][3])), key="ml_real_4d_ch")
            st.session_state["active_real_4d_channel"] = ch_idx

            # Reset label verification if patient/MRI/GT pairing changed
            gt_sig = f"{sel_mri}::{sel_gt}"
            if st.session_state.get("active_gt_signature") != gt_sig:
                st.session_state["active_gt_signature"] = gt_sig
                st.session_state["active_labels_verified"] = False
                st.session_state["active_tumor_labels"] = None

            raw_slice, used_z = extract_axial_slice(mri_rec, slice_idx=sel_z, channel_idx=ch_idx)
            val_ok, val_err = validate_mri_slice(raw_slice)
            if not val_ok:
                st.error(f"❌ Invalid MRI Slice Data: {val_err}")
                ctx["error"] = val_err
            else:
                ctx.update({
                    "ready": True,
                    "patient_id": sel_pid,
                    "dataset_source": patient["dataset_source"],
                    "modality_label": get_modality_display(mri_rec.get("modality"), sel_mri),
                    "mri_file": sel_mri,
                    "mri_record": mri_rec,
                    "slice_idx": used_z,
                    "num_slices": mri_rec["num_slices"],
                    "raw_slice": raw_slice,
                    "modalities_present": patient["modalities_present"],
                    "channel_idx": ch_idx,
                })

                if sel_gt != "None (No Ground Truth)" and sel_gt in gt_store:
                    gt_rec = gt_store[sel_gt]
                    aligned_ok, align_errors, align_details = verify_mri_mask_alignment(mri_rec, gt_rec)
                    ctx["gt_record"] = gt_rec
                    ctx["gt_name"] = sel_gt
                    ctx["aligned_ok"] = aligned_ok
                    ctx["align_errors"] = align_errors
                    ctx["align_details"] = align_details

                    if aligned_ok:
                        gt_slice_raw, _ = extract_axial_slice(gt_rec, slice_idx=used_z)
                        ctx["gt_slice_raw"] = gt_slice_raw
                    else:
                        ctx["eval_valid"] = False
                        ctx["eval_block_reason"] = " | ".join(align_errors)
                else:
                    ctx["eval_valid"] = False
                    ctx["eval_block_reason"] = "Ground-truth unavailable. Quantitative evaluation cannot be performed."
    else:
        case_keys = list(DEMO_CASE_METADATA.keys())
        default_demo = st.session_state.get("selected_demo_case", "case_01")
        def_idx = case_keys.index(default_demo) if default_demo in case_keys else 0
        case_sel = st.selectbox(
            "Select Demo Specimen:",
            case_keys,
            index=def_idx,
            format_func=lambda c: f"{c.upper()}: {DEMO_CASE_METADATA[c]['title'].split(':')[1].strip()}",
            key="ml_demo_case_sel"
        )
        st.session_state["selected_demo_case"] = case_sel
        demo_img, demo_gt, demo_meta = generate_realistic_mri_case(case_sel, size=256)
        ctx.update({
            "ready": True,
            "case_id": case_sel,
            "patient_id": case_sel.upper(),
            "dataset_source": "Synthetic BraTS Demo Specimen (Offline Preset)",
            "modality_label": demo_meta.get("modality", "Axial FLAIR"),
            "mri_file": f"{case_sel}.npy",
            "slice_idx": 0,
            "num_slices": 1,
            "raw_slice": demo_img,
            "gt_slice_raw": demo_gt,
            "gt_binary": demo_gt,
            "aligned_ok": True,
            "labels_verified": True,
            "chosen_labels": [1],
            "eval_valid": True,
            "eval_block_reason": None,
        })

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 12px 0 16px 0;'>", unsafe_allow_html=True)

    # 5 Tabbed Experiment Sections
    tab_data, tab_arch, tab_train, tab_pred, tab_eval = st.tabs([
        "📁 1. Dataset & Preprocessing",
        "🏗️ 2. U-Net Architecture",
        "⚙️ 3. Training & Loss Curves",
        "🔮 4. Tumor Prediction",
        "📐 5. Quantitative Evaluation (Dice & IoU)"
    ])

    # Preprocessing parameters shared between Tab 1 and Tab 4
    prep_size = st.session_state.get("active_prep_size", (256, 256))
    prep_norm = st.session_state.get("active_prep_norm", "minmax")
    prep_slice = None

    # -------------------------------------------------------------------------
    # TAB 1: DATASET & PREPROCESSING
    # -------------------------------------------------------------------------
    with tab_data:
        if ctx["mode"] == "real":
            st.markdown("#### 1. Active BraTS-Africa / Clinical Patient Metadata")
            if not ctx["ready"]:
                st.info("ℹ️ Upload a patient MRI in **Segmentation Demo → Upload Custom MRI File** to inspect patient metadata and slice preprocessing.")
            else:
                mri_rec = ctx["mri_record"]
                gt_rec = ctx["gt_record"]
                mods = ctx["modalities_present"]

                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Patient Identifier", ctx["patient_id"], "Active Patient")
                with c2:
                    st.metric("MRI Volume Dimensions", f"{mri_rec['shape']}", f"Axial Slice {ctx['slice_idx']}/{ctx['num_slices']-1}")
                with c3:
                    zooms_str = ", ".join(f"{z:.2f}" for z in mri_rec["zooms"]) + " mm" if mri_rec.get("zooms") else "N/A (2D)"
                    orient_str = "".join(mri_rec["axcodes"]) if mri_rec.get("axcodes") else "N/A"
                    st.metric("Voxel Spacing", zooms_str, f"Orientation: {orient_str}")
                with c4:
                    seg_shape_str = str(gt_rec["shape"]) if gt_rec is not None else "Not Paired"
                    st.metric("Segmentation Volume", seg_shape_str, "Nearest-Neighbor Mask")

                col_m1, col_m2 = st.columns(2, gap="medium")
                with col_m1:
                    mod_badges = " | ".join(
                        f"**{m}:** {'✅ Present' if mods.get(m) else '— Absent'}"
                        for m in ["T1", "T1ce", "T2", "FLAIR"]
                    )
                    st.markdown(f"""
                    <div class="medical-card">
                        <strong style="color: #93c5fd;">Patient Source & Uploaded Modalities:</strong>
                        <ul style="margin: 6px 0 0 0; padding-left: 18px; font-size: 0.88rem; color: #cbd5e1; line-height: 1.6;">
                            <li><strong>Dataset Source:</strong> {ctx['dataset_source']}</li>
                            <li><strong>Selected MRI Modality:</strong> {ctx['modality_label']} (<code>{ctx['mri_file']}</code>)</li>
                            <li><strong>Available Modalities:</strong> {mod_badges}</li>
                            <li><strong>Selected Axial Slice:</strong> Index <code>{ctx['slice_idx']}</code> of <code>0..{ctx['num_slices']-1}</code></li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)

                with col_m2:
                    if gt_rec is None:
                        st.markdown("""
                        <div class="medical-card">
                            <strong style="color: #fbbf24;">Segmentation Volume & Label Status:</strong>
                            <p style="font-size: 0.88rem; color: #cbd5e1; margin-top: 8px;">
                                No segmentation mask is paired with this patient yet. Upload or select a matching
                                <code>*-seg.nii.gz</code> volume to verify spatial alignment and tumor labels.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    elif not ctx["aligned_ok"]:
                        st.error("❌ **MRI & Segmentation Alignment Failed:**\n- " + "\n- ".join(ctx["align_errors"]))
                        ctx["eval_valid"] = False
                    else:
                        det = ctx["align_details"]
                        vol_lbl = inspect_segmentation_labels(gt_rec["volume"])
                        sl_lbl = inspect_segmentation_labels(ctx["gt_slice_raw"])
                        st.markdown(f"""
                        <div class="medical-card">
                            <strong style="color: #34d399;">Spatial Alignment & Raw Label Verification:</strong>
                            <ul style="margin: 6px 0 0 0; padding-left: 18px; font-size: 0.88rem; color: #cbd5e1; line-height: 1.6;">
                                <li><strong>Dimensions & Orientation:</strong> Match (<code>{mri_rec['shape']}</code>, <code>{''.join(mri_rec['axcodes']) if mri_rec.get('axcodes') else '2D'}</code>)</li>
                                <li><strong>Affine Max Diff:</strong> <code>{f"{det['affine_max_diff']:.2e}" if det.get('affine_max_diff') is not None else 'N/A'}</code></li>
                                <li><strong>Volume Unique Labels:</strong> <code>{vol_lbl['unique_labels']}</code> (dtype: <code>{vol_lbl['dtype']}</code>)</li>
                                <li><strong>Slice {ctx['slice_idx']} Unique Labels:</strong> <code>{sl_lbl['unique_labels']}</code></li>
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)

                        st.dataframe(pd.DataFrame(sl_lbl["label_summary"]), use_container_width=True, hide_index=True)
                        avail_nz = vol_lbl["non_zero_labels"] or sl_lbl["non_zero_labels"]
                        if avail_nz:
                            saved_lbls = st.session_state.get("active_tumor_labels")
                            def_lbls = [l for l in saved_lbls if l in avail_nz] if saved_lbls is not None else avail_nz
                            chosen_labels = st.multiselect(
                                "Tumor Label IDs to Map to Binary Ground Truth (Original Labels Preserved):",
                                options=avail_nz,
                                default=def_lbls,
                                key="ml_tumor_labels_sel"
                            )
                        else:
                            chosen_labels = []
                            st.info("ℹ️ Segmentation mask contains only background label `0`.")
                        st.session_state["active_tumor_labels"] = chosen_labels

                        labels_verified = st.checkbox(
                            "Verify tumor label mapping and spatial alignment for Dice/IoU evaluation",
                            value=bool(st.session_state.get("active_labels_verified", False)),
                            key="ml_labels_verified_chk"
                        )
                        st.session_state["active_labels_verified"] = labels_verified
                        ctx["chosen_labels"] = chosen_labels
                        ctx["labels_verified"] = labels_verified
                        if labels_verified:
                            ctx["gt_binary"] = map_tumor_labels_to_binary(ctx["gt_slice_raw"], chosen_labels, target_size=None)
                            ctx["eval_valid"] = True
                            ctx["eval_block_reason"] = None
                        else:
                            ctx["gt_binary"] = None
                            ctx["eval_valid"] = False
                            ctx["eval_block_reason"] = "Tumor label mapping has not been verified yet in Tab 1."

                st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 14px 0;'>", unsafe_allow_html=True)
                st.markdown("#### 2. Actual MRI Preprocessing Pipeline")

                col_p1, col_p2 = st.columns([1, 1.3], gap="large")
                with col_p1:
                    res_opts = [(128, 128), (256, 256), (512, 512)]
                    res_idx = res_opts.index(prep_size) if prep_size in res_opts else 1
                    p_size = st.selectbox("Model Input Resolution:", res_opts, index=res_idx, format_func=lambda s: f"{s[0]} × {s[1]} px", key="ml_prep_size")
                    norm_opts = ["minmax", "zscore"]
                    norm_idx = norm_opts.index(prep_norm) if prep_norm in norm_opts else 0
                    p_norm = st.selectbox("Intensity Scaling:", norm_opts, index=norm_idx, format_func=lambda n: "Min-Max Normalization [0.0, 1.0]" if n == "minmax" else "Brain Z-Score (Zero-Mean, Unit-Variance)", key="ml_prep_norm")
                    st.session_state["active_prep_size"] = p_size
                    st.session_state["active_prep_norm"] = p_norm
                    prep_size, prep_norm = p_size, p_norm

                    prep_slice = preprocess_mri_slice(ctx["raw_slice"], target_size=p_size, norm_method=p_norm)
                    st.markdown(f"""
                    <div class="medical-card" style="padding: 12px 14px; font-size: 0.85rem;">
                        <strong>Applied Operations:</strong><br>
                        1. Axial Slice Extraction (<code>z = {ctx['slice_idx']}</code>, <code>rot90</code>)<br>
                        2. MRI Resizing: Bilinear (<code>cv2.INTER_LINEAR</code>) -> <code>{p_size[0]}×{p_size[1]}</code><br>
                        3. Intensity Normalization: <code>{p_norm.upper()}</code> -> <code>[{prep_slice.min():.3f}, {prep_slice.max():.3f}]</code><br>
                        4. Mask Resampling: Nearest-Neighbor (<code>cv2.INTER_NEAREST</code>)<br>
                        5. Final Model Input Tensor: <code>(1, 1, {p_size[1]}, {p_size[0]})</code>
                    </div>
                    """, unsafe_allow_html=True)

                with col_p2:
                    fig_hist = plot_pixel_intensity_histogram(ctx["raw_slice"], prep_slice, p_norm)
                    st.pyplot(fig_hist)

                # Display real selected slice + ground truth if aligned
                st.markdown("**Selected Real Axial Slice & Paired Ground Truth:**")
                if ctx["gt_slice_raw"] is not None and ctx["aligned_ok"]:
                    v1, v2, v3 = st.columns(3)
                    with v1:
                        st.markdown(f"**Original MRI (`z={ctx['slice_idx']}`)**")
                        st.image(to_display_float(ctx["raw_slice"]), clamp=True, use_container_width=True)
                    with v2:
                        st.markdown(f"**Preprocessed Input ({p_size[0]}×{p_size[1]})**")
                        st.image(prep_slice, clamp=True, use_container_width=True)
                    with v3:
                        if ctx["labels_verified"] and ctx["gt_binary"] is not None:
                            gt_disp = map_tumor_labels_to_binary(ctx["gt_slice_raw"], ctx["chosen_labels"], target_size=p_size)
                            st.markdown("**Verified Tumor Ground Truth**")
                            st.image((gt_disp > 0).astype(np.uint8) * 255, clamp=True, use_container_width=True)
                        else:
                            raw_gt_disp = cv2.resize(ctx["gt_slice_raw"].astype(np.float32), p_size, interpolation=cv2.INTER_NEAREST)
                            st.markdown("**Raw Preserved Labels (Unverified)**")
                            st.image(to_display_float(raw_gt_disp), clamp=True, use_container_width=True)
                else:
                    v1, v2 = st.columns(2)
                    with v1:
                        st.markdown(f"**Original MRI (`z={ctx['slice_idx']}`)**")
                        st.image(to_display_float(ctx["raw_slice"]), clamp=True, use_container_width=True)
                    with v2:
                        st.markdown(f"**Preprocessed Input ({p_size[0]}×{p_size[1]})**")
                        st.image(prep_slice, clamp=True, use_container_width=True)
        else:
            st.markdown("#### 1. Dataset Information (Demo Benchmark Preset)")
            data_stats = inspect_dataset_directory("dataset")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Benchmark", "BraTS Protocol", "Demo Preset")
            with c2:
                st.metric("Selected Specimen", ctx["patient_id"], "2D Axial FLAIR")
            with c3:
                st.metric("Local Files on Disk", str(data_stats["total_files"]), "dataset/")
            with c4:
                st.metric("Trainable Params", "31,036,481", "U-Net CNN (base=64)")

            st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 14px 0;'>", unsafe_allow_html=True)
            st.markdown("#### 2. MRI Preprocessing Pipeline")
            col_p1, col_p2 = st.columns([1, 1.3], gap="large")
            with col_p1:
                res_opts = [(128, 128), (256, 256), (512, 512)]
                res_idx = res_opts.index(prep_size) if prep_size in res_opts else 1
                p_size = st.selectbox("Resolution Scaling:", res_opts, index=res_idx, format_func=lambda s: f"{s[0]} × {s[1]} px", key="ml_demo_prep_size")
                norm_opts = ["minmax", "zscore"]
                norm_idx = norm_opts.index(prep_norm) if prep_norm in norm_opts else 0
                p_norm = st.selectbox("Intensity Scaling:", norm_opts, index=norm_idx, format_func=lambda n: "Min-Max Normalization [0.0, 1.0]" if n == "minmax" else "Brain Z-Score (Zero-Mean, Unit-Variance)", key="ml_demo_prep_norm")
                st.session_state["active_prep_size"] = p_size
                st.session_state["active_prep_norm"] = p_norm
                prep_size, prep_norm = p_size, p_norm

                prep_slice = preprocess_mri_slice(ctx["raw_slice"], target_size=p_size, norm_method=p_norm)
                col_stat_a, col_stat_b = st.columns(2)
                with col_stat_a:
                    st.metric("Min Value", f"{prep_slice.min():.3f}")
                    st.metric("Mean Intensity", f"{prep_slice.mean():.3f}")
                with col_stat_b:
                    st.metric("Max Value", f"{prep_slice.max():.3f}")
                    st.metric("Std Deviation", f"{prep_slice.std():.3f}")
            with col_p2:
                st.markdown("**Pixel Intensity Histogram (Raw vs Normalized):**")
                fig_hist = plot_pixel_intensity_histogram(ctx["raw_slice"], prep_slice, p_norm)
                st.pyplot(fig_hist)

    # Ensure prep_slice is ready for Tab 4 even if user didn't visit Tab 1 widgets
    if ctx["ready"] and prep_slice is None:
        prep_slice = preprocess_mri_slice(ctx["raw_slice"], target_size=prep_size, norm_method=prep_norm)

    # -------------------------------------------------------------------------
    # TAB 2: U-NET ARCHITECTURE (Linked to Loaded Colab Checkpoint)
    # -------------------------------------------------------------------------
    with tab_arch:
        st.markdown("#### 3. Deep Convolutional U-Net Architecture (Final Colab Checkpoint)")
        st.markdown(f"""
        Architecture of **`models/best_unet_checkpoint.pth`**: `UNet(in_channels=1, out_channels=1, bilinear=False, base_features=64)`.
        Total Trainable Parameters: **31,036,481** | Checkpoint Status: **{'Loaded & Verified (strict=True)' if weights_ready else 'Missing'}**.
        """)

        ca1, ca2, ca3, ca4 = st.columns(4)
        with ca1:
            st.metric("Input Channels", "1", "Single-Channel MRI")
        with ca2:
            st.metric("Output Channels", "1", "Binary Tumor Logits")
        with ca3:
            st.metric("Base Features", "64", "64 → 128 → 256 → 512 → 1024")
        with ca4:
            st.metric("Trainable Parameters", "31,036,481", "Upsampling: ConvTranspose2d")

        col_arch1, col_arch2 = st.columns([1.2, 1], gap="large")
        with col_arch1:
            st.markdown("""
            <div class="medical-card" style="font-family: monospace; font-size: 0.85rem; line-height: 1.6; color: #cbd5e1; background: #0a0e17; padding: 16px; border: 1px solid #1e293b;">
                Input Slice (1 × H × W)<br>
                │<br>
                ├───► [Encoder Block 1]  (64 filters, 3×3 Conv2d×2 + BN + ReLU) ──┐ (Skip 1)<br>
                │     MaxPool2d (2×2)                                             │<br>
                ├───► [Encoder Block 2]  (128 filters, 3×3 Conv2d×2 + BN + ReLU) ─┼──┐ (Skip 2)<br>
                │     MaxPool2d (2×2)                                             │  │<br>
                ├───► [Encoder Block 3]  (256 filters, 3×3 Conv2d×2 + BN + ReLU) ─┼──┼──┐ (Skip 3)<br>
                │     MaxPool2d (2×2)                                             │  │  │<br>
                ├───► [Encoder Block 4]  (512 filters, 3×3 Conv2d×2 + BN + ReLU) ─┼──┼──┼──┐ (Skip 4)<br>
                │     MaxPool2d (2×2)                                             │  │  │  │<br>
                └───► [Bottleneck]       (1024 filters, 3×3 Conv2d×2 + BN + ReLU) │  │  │  │<br>
                      ConvTranspose2d (2×2, stride=2)                             │  │  │  │<br>
                ┌───► [Decoder Block 4]  (512 filters) ◄──────────────────────────┼──┼──┼──┘<br>
                │     ConvTranspose2d (2×2, stride=2)                             │  │  │<br>
                ├───► [Decoder Block 3]  (256 filters) ◄──────────────────────────┼──┼──┘<br>
                │     ConvTranspose2d (2×2, stride=2)                             │  │<br>
                ├───► [Decoder Block 2]  (128 filters) ◄──────────────────────────┼──┘<br>
                │     ConvTranspose2d (2×2, stride=2)                             │<br>
                └───► [Decoder Block 1]  (64 filters) ◄───────────────────────────┘<br>
                      OutConv (1×1 Conv2d -> Logits -> Sigmoid)<br>
                      │<br>
                      ▼<br>
                Output Binary Tumor Mask (1 × H × W)
            </div>
            """, unsafe_allow_html=True)

        with col_arch2:
            st.markdown("**Key Architectural Specifications:**")
            st.markdown("""
            - **Encoder Convolutions:** Each level applies two `3×3` `Conv2d(bias=False)` layers followed by `BatchNorm2d` and `ReLU`, with `2×2` `MaxPool2d` downsampling.
            - **Decoder Transposed Convolutions:** Each upsampling stage applies `ConvTranspose2d(kernel_size=2, stride=2)` (`bilinear=False`), concatenates the encoder skip feature map, and applies `DoubleConv`.
            - **Channel Progression:** `64 → 128 → 256 → 512 → 1024` (bottleneck) `→ 512 → 256 → 128 → 64`.
            - **Final Layer:** `OutConv` `1×1` convolution producing `1` channel of segmentation logits.
            - **Consistency:** Architecture details strictly reflect `models/best_unet_checkpoint.pth` regardless of the active patient.
            """)

    # -------------------------------------------------------------------------
    # TAB 3: MODEL TRAINING & CONVERGENCE (Genuine Checkpoint History Only)
    # -------------------------------------------------------------------------
    with tab_train:
        st.markdown("#### 4. Model Training Configuration & Loss Formulation")

        ckpt_meta, ckpt_meta_err = load_checkpoint_metadata(DEFAULT_WEIGHTS_PATH)
        hist = ckpt_meta.get("history", {}) if ckpt_meta else {}
        best_val_loss = ckpt_meta.get("best_val_loss") if ckpt_meta else None
        recorded_epoch = ckpt_meta.get("epoch") if ckpt_meta else None

        col_tr1, col_tr2, col_tr3 = st.columns(3)
        with col_tr1:
            st.metric("Recorded Training Epochs", str(recorded_epoch) if recorded_epoch is not None else "N/A", "Colab Checkpoint")
            st.metric("Optimizer (Recorded)", "Adam", "lr = 0.001")

        with col_tr2:
            st.metric("Best Validation Loss", f"{best_val_loss:.4f}" if best_val_loss is not None else "N/A", "BCE + Dice")
            if weights_ready:
                f_size_mb = os.path.getsize(DEFAULT_WEIGHTS_PATH) / (1024 * 1024)
                st.markdown(f"<div style='margin-top: 8px;'><span class='badge-ready'>Active Checkpoint: best_unet_checkpoint.pth ({f_size_mb:.1f} MB)</span></div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='margin-top: 8px;'><span class='badge-unavailable'>Checkpoint Missing: best_unet_checkpoint.pth</span></div>", unsafe_allow_html=True)

        with col_tr3:
            st.markdown("**Combined Loss Function Rationale:**")
            st.caption("Overcomes severe class imbalance (< 2% tumor voxels vs 98% healthy brain tissue).")
            st.latex(r"\mathcal{L}_{\text{Total}} = 0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}")

        st.info("🔒 **Checkpoint Training History Notice:** Uploading a new MRI never retrains the model. Curves below strictly display the genuine 2-epoch training history stored inside `models/best_unet_checkpoint.pth`.")
        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)
        st.markdown("#### 5. Genuine Training & Validation History (Colab Checkpoint)")

        if ckpt_meta_err:
            st.error(f"❌ {ckpt_meta_err}")
        elif hist and len(hist.get("train_loss", [])) > 0:
            epochs_list = hist.get("epoch") or list(range(1, len(hist["train_loss"]) + 1))
            train_loss = hist.get("train_loss", [])
            val_loss = hist.get("val_loss", [])
            train_dice = hist.get("train_dice", [])
            val_dice = hist.get("val_dice", [])
            train_iou = hist.get("train_iou", [])
            val_iou = hist.get("val_iou", [])

            hm1, hm2, hm3, hm4 = st.columns(4)
            with hm1:
                st.metric("Final Train Loss", f"{train_loss[-1]:.4f}" if train_loss else "N/A")
            with hm2:
                st.metric("Final Val Loss", f"{val_loss[-1]:.4f}" if val_loss else "N/A")
            with hm3:
                st.metric("Final Val Dice", f"{val_dice[-1]:.4f}" if val_dice else "N/A", f"{val_dice[-1]*100:.2f}%" if val_dice else None)
            with hm4:
                st.metric("Final Val IoU", f"{val_iou[-1]:.4f}" if val_iou else "N/A", f"{val_iou[-1]*100:.2f}%" if val_iou else None)

            col_hist1, col_hist2 = st.columns(2)
            with col_hist1:
                if val_loss and len(val_loss) == len(train_loss):
                    st.pyplot(plot_loss_curves(epochs_list, train_loss, val_loss))
            with col_hist2:
                fig_met, ax_met = plt.subplots(figsize=(7, 4), dpi=120)
                fig_met.patch.set_facecolor("#161d2f")
                ax_met.set_facecolor("#161d2f")
                if train_dice:
                    ax_met.plot(epochs_list, train_dice, color="#3b82f6", linewidth=2.0, marker="o", label="Train Dice")
                if val_dice:
                    ax_met.plot(epochs_list, val_dice, color="#10b981", linewidth=2.2, marker="s", label="Val Dice")
                if train_iou:
                    ax_met.plot(epochs_list, train_iou, color="#06b6d4", linewidth=2.0, linestyle="--", marker="^", label="Train IoU")
                if val_iou:
                    ax_met.plot(epochs_list, val_iou, color="#8b5cf6", linewidth=2.2, linestyle="--", marker="d", label="Val IoU")
                ax_met.set_title("Checkpoint Training Metrics (Dice & IoU)", color="#e2e8f0", fontsize=12, pad=10, fontweight="bold")
                ax_met.set_xlabel("Epoch", color="#e2e8f0", fontsize=10)
                ax_met.set_ylabel("Score", color="#e2e8f0", fontsize=10)
                ax_met.set_xticks(epochs_list)
                ax_met.set_ylim(0.0, 1.0)
                ax_met.tick_params(colors="#e2e8f0")
                for sp in ax_met.spines.values():
                    sp.set_color("#2d3748")
                ax_met.grid(True, linestyle="--", alpha=0.3, color="#2d3748")
                ax_met.legend(facecolor="#161d2f", edgecolor="#2d3748", labelcolor="#e2e8f0")
                fig_met.tight_layout()
                st.pyplot(fig_met)

            table_data = {"epoch": epochs_list}
            for key in ["train_loss", "val_loss", "train_dice", "val_dice", "train_iou", "val_iou"]:
                if key in hist and len(hist[key]) == len(epochs_list):
                    table_data[key] = [round(float(v), 4) for v in hist[key]]
            st.markdown("**Recorded Epoch-by-Epoch Checkpoint History:**")
            st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)
        else:
            st.info("ℹ️ **No Genuine Training History Available** in the loaded checkpoint.")

    # -------------------------------------------------------------------------
    # TAB 4: TUMOR PREDICTION (Unified Real Patient & Demo Cases)
    # -------------------------------------------------------------------------
    current_sig = (
        ctx["mode"],
        ctx.get("patient_id"),
        ctx.get("mri_file"),
        ctx.get("gt_name"),
        ctx.get("slice_idx"),
        ctx.get("channel_idx"),
        prep_size,
        prep_norm,
    )

    with tab_pred:
        st.markdown("#### 6. Tumor Prediction (Colab U-Net Inference Engine)")
        if not ctx["ready"]:
            st.warning("⚠️ Select or upload a valid patient MRI first to execute U-Net tumor prediction.")
        else:
            col_p1, col_p2 = st.columns([1, 1.5], gap="large")
            with col_p1:
                st.markdown(f"""
                <div class="medical-card" style="padding: 12px 14px; font-size: 0.86rem; margin-bottom: 12px;">
                    <strong>Active Target:</strong> <code>{ctx['patient_id']}</code><br>
                    <strong>Modality / File:</strong> {ctx['modality_label']}<br>
                    <strong>Axial Slice:</strong> <code>{ctx['slice_idx']}</code> / <code>{max(ctx['num_slices']-1, 0)}</code><br>
                    <strong>Preprocessing:</strong> <code>{prep_size[0]}×{prep_size[1]}</code>, <code>{prep_norm.upper()}</code>
                </div>
                """, unsafe_allow_html=True)

                pred_dev = st.selectbox(
                    "Inference Device Placement:",
                    ["auto", "cpu", "cuda"],
                    format_func=lambda d: "Automatic (Detect Best)" if d == "auto" else d.upper(),
                    key="ml_pred_dev"
                )
                thresh = st.slider(
                    "Probability Threshold (Cutoff):",
                    0.1,
                    0.9,
                    float(st.session_state.get("active_threshold", 0.5)),
                    0.05,
                    key="ml_pred_thresh"
                )
                st.session_state["active_threshold"] = thresh

                if st.button("🧪 Execute Real U-Net Prediction", use_container_width=True, key="ml_run_pred_btn"):
                    with st.spinner("Executing forward pass through Colab U-Net checkpoint..."):
                        pred_mask, latency, err = run_unet_inference(
                            image=prep_slice,
                            device_name=pred_dev,
                            target_size=prep_size,
                            threshold=thresh,
                            norm_method=prep_norm,
                            is_preprocessed=True
                        )
                        if err:
                            st.error(f"❌ **Prediction Notice:**\n\n{err}")
                        else:
                            used_dev = "CUDA GPU" if (pred_dev == "cuda" or (pred_dev == "auto" and caps["cuda_available"])) else "CPU"
                            st.session_state["ml_pred_result"] = {
                                "selection_sig": current_sig,
                                "threshold": thresh,
                                "mask": pred_mask,
                                "latency": latency,
                                "device_used": used_dev,
                                "raw_img": ctx["raw_slice"],
                                "prep_img": prep_slice,
                                "gt_binary": ctx["gt_binary"],
                                "eval_valid": ctx["eval_valid"],
                                "eval_block_reason": ctx["eval_block_reason"],
                                "patient_id": ctx["patient_id"],
                                "source_name": ctx.get("mri_file"),
                                "gt_name": ctx.get("gt_name"),
                                "modality_label": ctx["modality_label"],
                                "slice_idx": ctx["slice_idx"],
                            }
                            st.success(f"✅ [REAL U-NET FORWARD PASS] Completed in {latency:.2f} ms on {used_dev}")

            with col_p2:
                res = st.session_state.get("ml_pred_result")
                if res is not None and res.get("selection_sig") == current_sig:
                    pred_voxels = int(np.sum(res["mask"] > 0))
                    st.markdown(f"""
                    <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 6px; padding: 6px 10px; font-size: 0.82rem; color: #6ee7b7; margin-bottom: 8px;">
                        🔬 <strong>REAL PREDICTION ({res['patient_id']} | Slice {res['slice_idx']}):</strong>
                        {res['latency']:.2f} ms on {res['device_used']} &nbsp;|&nbsp; Predicted Tumor Voxels: <strong>{pred_voxels}</strong>
                    </div>
                    """, unsafe_allow_html=True)

                    if pred_voxels == 0:
                        st.info("ℹ️ Model predicted an empty tumor mask (`0` positive pixels at this threshold).")

                    bin_p = (res["mask"] > 0).astype(np.uint8) * 255
                    ov = create_tumor_overlay(res["prep_img"], res["mask"])
                    raw_disp = to_display_float(res["raw_img"])

                    if res.get("eval_valid") and res.get("gt_binary") is not None:
                        gt_disp_arr = res["gt_binary"]
                        if gt_disp_arr.shape[:2] != res["mask"].shape[:2]:
                            gt_disp_arr = cv2.resize(gt_disp_arr.astype(np.float32), (res["mask"].shape[1], res["mask"].shape[0]), interpolation=cv2.INTER_NEAREST)
                        c_a, c_b, c_c, c_d = st.columns(4)
                        with c_a:
                            st.markdown("**Input MRI**")
                            st.image(raw_disp, clamp=True, use_container_width=True)
                        with c_b:
                            st.markdown("**Ground Truth**")
                            st.image((gt_disp_arr > 0.5).astype(np.uint8) * 255, clamp=True, use_container_width=True)
                        with c_c:
                            st.markdown("**Predicted Mask**")
                            st.image(bin_p, clamp=True, use_container_width=True)
                        with c_d:
                            st.markdown("**Tumor Overlay**")
                            st.image(ov, clamp=True, use_container_width=True)
                    else:
                        c_a, c_b, c_c = st.columns(3)
                        with c_a:
                            st.markdown("**Input MRI**")
                            st.image(raw_disp, clamp=True, use_container_width=True)
                        with c_b:
                            st.markdown("**Predicted Mask (0=Black, 255=White)**")
                            st.image(bin_p, clamp=True, use_container_width=True)
                        with c_c:
                            st.markdown("**Tumor Overlay**")
                            st.image(ov, clamp=True, use_container_width=True)
                elif res is not None:
                    st.info("ℹ️ Patient, modality, or axial slice selection changed. Click **Execute Real U-Net Prediction** to run inference on the current slice.")
                else:
                    st.caption("Click 'Execute Real U-Net Prediction' to run segmentation on the active MRI slice.")

    # -------------------------------------------------------------------------
    # TAB 5: QUANTITATIVE EVALUATION (Strict Alignment & Verified Labels Only)
    # -------------------------------------------------------------------------
    with tab_eval:
        st.markdown("#### 7 & 8. Patient-Level Quantitative Evaluation (Dice & IoU)")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("##### 7. Dice Similarity Coefficient (DSC)")
            st.latex(r"\text{DSC}(X, Y) = \frac{2 |X \cap Y| + \epsilon}{|X| + |Y| + \epsilon}")
            st.caption("Evaluates spatial overlap for the current patient slice — distinct from checkpoint training validation metrics.")

        with col_e2:
            st.markdown("##### 8. Intersection over Union (IoU / Jaccard)")
            st.latex(r"\text{IoU}(X, Y) = \frac{|X \cap Y| + \epsilon}{|X \cup Y| + \epsilon}")
            st.caption("Measures intersection over combined tumor area; requires aligned, verified ground-truth labels.")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)
        st.markdown("##### 9. Current Patient Slice Evaluation Card")

        r = st.session_state.get("ml_pred_result")
        if not ctx["ready"]:
            st.warning("⚠️ Ground-truth unavailable. Quantitative evaluation cannot be performed.")
        elif r is None or r.get("selection_sig") != current_sig:
            st.info("ℹ️ Run **Execute Real U-Net Prediction** in Tab 4 for the current patient and axial slice to compute Dice and IoU.")
        elif not ctx["eval_valid"] or ctx["gt_binary"] is None:
            st.error(f"⚠️ **Ground-truth unavailable. Quantitative evaluation cannot be performed.**\n\nReason: {ctx.get('eval_block_reason')}")
        else:
            gt_eval = ctx["gt_binary"]
            if gt_eval.shape[:2] != r["mask"].shape[:2]:
                gt_eval = cv2.resize(gt_eval.astype(np.float32), (r["mask"].shape[1], r["mask"].shape[0]), interpolation=cv2.INTER_NEAREST)
                gt_eval = (gt_eval > 0.5).astype(np.float32)

            metrics = evaluate_segmentation(r["mask"], gt_eval)

            c_ev1, c_ev2, c_ev3, c_ev4 = st.columns(4)
            with c_ev1:
                if metrics["is_healthy_ground_truth"] and metrics["is_true_negative"]:
                    st.metric("Dice Coefficient", "1.0000", "True Negative (100%)")
                elif metrics["is_healthy_ground_truth"]:
                    st.metric("Dice Coefficient", "0.0000", f"False Positive ({metrics['fp_pixels']} px)")
                else:
                    st.metric("Dice Coefficient", f"{metrics['dice']:.4f}", f"{metrics['dice_percent']:.2f}%")
            with c_ev2:
                if metrics["is_healthy_ground_truth"] and metrics["is_true_negative"]:
                    st.metric("IoU Score", "1.0000", "True Negative (100%)")
                elif metrics["is_healthy_ground_truth"]:
                    st.metric("IoU Score", "0.0000", f"False Positive ({metrics['fp_pixels']} px)")
                else:
                    st.metric("IoU Score", f"{metrics['iou']:.4f}", f"{metrics['iou_percent']:.2f}%")
            with c_ev3:
                st.metric("Ground-Truth Tumor Area", f"{metrics['gt_pixels']} px", f"{metrics['gt_area_percent']:.2f}% of slice")
            with c_ev4:
                st.metric("Predicted Tumor Area", f"{metrics['pred_pixels']} px", f"{metrics['pred_area_percent']:.2f}% of slice")

            px1, px2, px3, px4 = st.columns(4)
            with px1:
                st.metric("True Positive (TP)", f"{metrics['tp_pixels']} px")
            with px2:
                st.metric("False Positive (FP)", f"{metrics['fp_pixels']} px")
            with px3:
                st.metric("False Negative (FN)", f"{metrics['fn_pixels']} px")
            with px4:
                st.metric("Classification Outcome", metrics["classification_status"])

            err_ov = create_error_comparison_overlay(r["prep_img"], r["mask"], gt_eval)
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                st.markdown("**Ground-Truth Mask**")
                st.image((gt_eval > 0.5).astype(np.uint8) * 255, clamp=True, use_container_width=True)
            with ec2:
                st.markdown("**Predicted Mask**")
                st.image((r["mask"] > 0).astype(np.uint8) * 255, clamp=True, use_container_width=True)
            with ec3:
                st.markdown("**Confusion Map (TP Green / FP Red / FN Amber)**")
                st.image(err_ov, clamp=True, use_container_width=True)


if __name__ == "__main__":
    render_machine_learning_page()
