"""
Big Data Computing Page: Recorded BraTS-Africa BDC Experimental Results (bdc/BDC_Results/)
and Local Host Sequential / Apache Spark Preprocessing Runner.
"""

import streamlit as st
import matplotlib.pyplot as plt
from bdc.bdc_results import load_bdc_results_bundle
from bdc.spark_processing import get_spark_environment_status
from bdc.data_pipeline import (
    inspect_dataset_directory,
    generate_synthetic_batch_samples,
    run_sequential_pipeline,
    run_spark_pipeline
)
from utils.visualization import (
    plot_spark_batch_comparison,
    plot_spark_scalability
)
from utils.system_manager import (
    get_system_capabilities,
    resolve_effective_modes,
    render_execution_badge
)


def _render_image_card(images: dict, key: str, col=None) -> None:
    """Renders an experimental PNG image from bdc/BDC_Results/ or a clear warning."""
    target = col if col is not None else st
    info = images.get(key)
    if info is not None:
        target.image(info["path"], caption=f"{info['title']} (`{info['filename']}`)", use_container_width=True)
    else:
        target.warning(f"⚠️ Experimental figure `{key}` missing from `bdc/BDC_Results/`.")


def _render_bdc_overview_and_comparison(bdc_bundle: dict) -> None:
    """Renders Sections 1–4 & 7: Dataset Overview, Pandas vs Spark local[*], Extensions & Folders."""
    dfs = bdc_bundle["dataframes"]
    sums = bdc_bundle["summaries"]
    imgs = bdc_bundle["images"]
    env = bdc_bundle["environment"]

    st.markdown(f"""
    <div style="background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.35); border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; color: #bfdbfe; font-size: 0.88rem; line-height: 1.6;">
        ☁️ <strong>Recorded Experimental Environment ({env['platform']} | Spark <code>{env['spark_master']}</code>):</strong>
        {env['cluster_note']}<br>
        <span style="color: #93c5fd;">Source: <code>bdc/BDC_Results/</code> (15 CSV files &amp; 12 PNG figures from BraTS-Africa metadata workload at <code>{env['source_path']}</code>). Actual experimental values only.</span>
    </div>
    """, unsafe_allow_html=True)

    for err_msg in bdc_bundle["errors"]:
        st.error(f"❌ **Missing / Invalid BDC Result File:** {err_msg}")
    for warn_msg in bdc_bundle["warnings"]:
        st.warning(f"⚠️ {warn_msg}")

    # -------------------------------------------------------------------------
    # 1. DATASET OVERVIEW
    # -------------------------------------------------------------------------
    st.markdown("#### 1. Dataset Overview (BraTS-Africa Metadata Inventory)")
    ov = sums.get("dataset_overview", {})
    seq_full = sums.get("sequential_summary", {})
    seq_matched = sums.get("sequential_matched", {})
    spk_sum = sums.get("spark_summary", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        val = int(round(float(ov.get("Dataset Total Files (Filtered Cohorts)", 0))))
        full_val = int(round(float(seq_full.get("total_files_processed", val))))
        st.metric("Filtered Cohort Files", f"{val:,} scans", f"{full_val:,} total files scanned")
    with c2:
        mb = float(ov.get("Dataset Total Size (MB)", 0.0))
        gb = float(ov.get("Dataset Total Size (GB)", 0.0))
        st.metric("Filtered Cohort Volume", f"{mb:,.2f} MB", f"{gb:.4f} GB")
    with c3:
        folders = int(round(float(ov.get("Number of Unique Folders", 0))))
        st.metric("Target Cohort Folders", f"{folders} cohorts", "95_Glioma, 51_OtherNeoplasms")
    with c4:
        avg_mb = float(spk_sum.get("average_file_size_mb", 0.0))
        min_mb = float(spk_sum.get("minimum_file_size_mb", 0.0))
        max_mb = float(spk_sum.get("maximum_file_size_mb", 0.0))
        st.metric("Mean Scan Size (Filtered)", f"{avg_mb:.4f} MB", f"Min {min_mb:.4f} | Max {max_mb:.4f} MB")

    col_ov1, col_ov2 = st.columns(2, gap="medium")
    with col_ov1:
        if "sequential_matched" in dfs:
            st.caption("Sequential Matched Cohort Summary (`sequential_matched_summary.csv`, 730 records):")
            st.dataframe(dfs["sequential_matched"], use_container_width=True, hide_index=True)
        if "sequential_summary" in dfs:
            with st.expander("📄 Full Unfiltered Sequential Directory Summary (`sequential_processing_summary.csv`, 744 files)", expanded=False):
                st.dataframe(dfs["sequential_summary"], use_container_width=True, hide_index=True)
    with col_ov2:
        if "spark_summary" in dfs:
            st.caption("Apache Spark `local[*]` Cohort Summary (`spark_processing_summary.csv`, 730 records):")
            st.dataframe(dfs["spark_summary"], use_container_width=True, hide_index=True)
        if "metadata_inventory" in dfs:
            df_inv = dfs["metadata_inventory"]
            with st.expander(f"🗂️ Preview Metadata Inventory (`metadata_inventory.csv` — {len(df_inv):,} records)", expanded=False):
                st.dataframe(df_inv.head(50), use_container_width=True, hide_index=True)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 2 & 7. PANDAS VS APACHE SPARK (local[*]) COMPARISON & SPEEDUP
    # -------------------------------------------------------------------------
    st.markdown("#### 2. Sequential Pandas vs. Apache Spark (`local[*]`) Performance Comparison")
    perf = sums.get("performance_comparison", {})
    if perf:
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.metric(
                "Sequential Pandas Time",
                f"{float(perf.get('sequential_execution_time_seconds', 0.0)):.6f} s",
                f"{float(perf.get('sequential_throughput_files_per_second', 0.0)):,.2f} files/s",
            )
        with p2:
            st.metric(
                "Spark local[*] Cached Time",
                f"{float(perf.get('spark_cached_aggregation_time_seconds', 0.0)):.6f} s",
                f"{float(perf.get('spark_throughput_files_per_second', 0.0)):,.2f} files/s",
            )
        with p3:
            st.metric(
                "Spark Speedup Factor",
                f"{float(perf.get('speedup_ratio_spark_vs_sequential', 0.0)):.6f}x",
                f"Delta: +{float(perf.get('spark_minus_sequential_time_seconds', 0.0)):.4f} s overhead",
            )
        with p4:
            st.metric(
                "Pandas / Spark Speed Ratio",
                f"{float(perf.get('pandas_faster_ratio', 0.0)):.2f}x faster",
                f"{int(round(float(perf.get('total_records', 730))))} matched cohort records",
            )

        st.info(
            "ℹ️ **Experimental Observation (Spark `local[*]` vs. Multi-Node Cluster):** "
            "On 730 metadata records inside Google Colab's single-machine Spark `local[*]` session, "
            "single-threaded Pandas completed in **0.022973 s** (**31,776.89 files/s**) versus "
            "**3.116004 s** (**234.27 files/s**) for cached Spark DataFrame aggregations "
            "(**Pandas 135.64x faster**; Spark speedup **0.007372x**). This reflects expected JVM task "
            "dispatch, serialization, and Catalyst/shuffle overhead when running `local[*]` on a small "
            "in-memory table rather than a multi-terabyte multi-node cluster."
        )

    if "performance_summary" in dfs:
        st.dataframe(dfs["performance_summary"], use_container_width=True, hide_index=True)

    col_g1, col_g2 = st.columns(2, gap="medium")
    _render_image_card(imgs, "sequential_spark_comparison", col_g1)
    _render_image_card(imgs, "performance_comparison", col_g2)

    col_g3, col_g4 = st.columns(2, gap="medium")
    _render_image_card(imgs, "throughput_comparison", col_g3)
    _render_image_card(imgs, "speedup_analysis", col_g4)

    if "results_summary" in dfs:
        with st.expander("📋 Full Consolidated BDC Results Table (`bdc_results_summary.csv`)", expanded=False):
            st.dataframe(dfs["results_summary"], use_container_width=True, hide_index=True)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 3. FILE EXTENSION ANALYSIS
    # -------------------------------------------------------------------------
    st.markdown("#### 3. File Extension Analysis")
    col_ext_tbl, col_ext_img = st.columns([1, 1.15], gap="medium")
    with col_ext_tbl:
        if "seq_extensions" in dfs:
            st.caption("Full Scan Extension Breakdown (`sequential_extension_analysis.csv`, 744 files):")
            st.dataframe(dfs["seq_extensions"], use_container_width=True, hide_index=True)
        if "spark_extensions" in dfs:
            st.caption("Filtered Cohort Extension Breakdown (`spark_extension_analysis.csv`, Spark `local[*]`):")
            st.dataframe(dfs["spark_extensions"], use_container_width=True, hide_index=True)
    with col_ext_img:
        _render_image_card(imgs, "extension_visualization")

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 4. FOLDER / CATEGORY ANALYSIS
    # -------------------------------------------------------------------------
    st.markdown("#### 4. Folder / Cohort Category Analysis")
    col_fld_tbl, col_fld_img = st.columns([1, 1.15], gap="medium")
    with col_fld_tbl:
        if "seq_folders" in dfs:
            st.caption("Full Scan Folder Breakdown (`sequential_folder_analysis.csv`, 744 files):")
            st.dataframe(dfs["seq_folders"], use_container_width=True, hide_index=True)
        if "spark_folders" in dfs:
            st.caption("Filtered Cohort Folder Breakdown (`spark_folder_analysis.csv`, Spark `local[*]`):")
            st.dataframe(dfs["spark_folders"], use_container_width=True, hide_index=True)
    with col_fld_img:
        _render_image_card(imgs, "folder_visualization")


def _render_bdc_partitions_and_scalability(bdc_bundle: dict) -> None:
    """Renders Sections 5, 6, 7 & 8: Partition Performance, Scalability Curves & Experimental Graphs."""
    dfs = bdc_bundle["dataframes"]
    imgs = bdc_bundle["images"]

    # -------------------------------------------------------------------------
    # 5. PARTITION PERFORMANCE COMPARISON
    # -------------------------------------------------------------------------
    st.markdown("#### 5. Spark `local[*]` Partition Performance Comparison")
    st.caption(
        "Evaluated in Google Colab Spark `local[*]` single-machine mode (not a multi-node cluster) "
        "across P = 1, 2, and 4 partitions on the 730-record cohort metadata workload."
    )

    col_p_tbl1, col_p_tbl2 = st.columns(2, gap="medium")
    with col_p_tbl1:
        if "spark_partition" in dfs:
            st.caption("Repartition Test (`spark_partition_analysis.csv`, default partition count = 1):")
            st.dataframe(dfs["spark_partition"], use_container_width=True, hide_index=True)
    with col_p_tbl2:
        if "partition_scalability" in dfs:
            st.caption("Partition Scalability Sweep (`partition_scalability_analysis.csv`):")
            df_ps = dfs["partition_scalability"]
            st.dataframe(df_ps, use_container_width=True, hide_index=True)
            best_row = df_ps.loc[df_ps["throughput_files_per_second"].idxmax()]
            st.metric(
                f"Peak Partition Throughput (P={int(best_row['partition_count'])})",
                f"{best_row['throughput_files_per_second']:.2f} files/s",
                f"Exec Time: {best_row['execution_time_seconds']:.4f} s",
            )

    col_p_img1, col_p_img2 = st.columns(2, gap="medium")
    _render_image_card(imgs, "partition_comparison", col_p_img1)
    _render_image_card(imgs, "partition_scalability", col_p_img2)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 6 & 7. SCALABILITY ANALYSIS (100, 250, 500, 730 RECORDS)
    # -------------------------------------------------------------------------
    st.markdown("#### 6. Scalability Analysis Across Workload Sizes (100 – 730 Records)")
    if "scalability" in dfs:
        df_sc = dfs["scalability"]
        first_row = df_sc.iloc[0]
        last_row = df_sc.iloc[-1]

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.metric(
                f"Pandas @ {int(first_row['workload_size'])} vs {int(last_row['workload_size'])}",
                f"{last_row['sequential_execution_time_seconds']:.4f} s",
                f"From {first_row['sequential_execution_time_seconds']:.4f} s (@100)",
            )
        with s2:
            st.metric(
                f"Spark local[*] @ {int(last_row['workload_size'])} records",
                f"{last_row['spark_execution_time_seconds']:.4f} s",
                f"From {first_row['spark_execution_time_seconds']:.4f} s (@100)",
            )
        with s3:
            st.metric(
                "Spark Throughput Scaling",
                f"{last_row['spark_throughput_files_per_second']:.2f} files/s",
                f"From {first_row['spark_throughput_files_per_second']:.2f} files/s (@100)",
            )
        with s4:
            st.metric(
                "Spark Speedup Ratio (@730)",
                f"{last_row['spark_speedup_ratio']:.6f}x",
                f"Up from {first_row['spark_speedup_ratio']:.6f}x (@100)",
            )

        st.dataframe(df_sc, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # 8. EXISTING EXPERIMENTAL SCALABILITY GRAPHS
    # -------------------------------------------------------------------------
    st.markdown("#### 7. Recorded Scalability & Performance Graphs (`bdc/BDC_Results/`)")
    col_s1, col_s2 = st.columns(2, gap="medium")
    _render_image_card(imgs, "scalability_execution_time", col_s1)
    _render_image_card(imgs, "scalability_throughput", col_s2)

    col_s3, col_s4 = st.columns(2, gap="medium")
    _render_image_card(imgs, "scalability_speedup", col_s3)
    _render_image_card(imgs, "scalability_overview", col_s4)


def render_big_data_page():
    caps = get_system_capabilities()
    modes = resolve_effective_modes(caps=caps)
    spark_env = get_spark_environment_status()
    bdc_bundle = load_bdc_results_bundle()

    # Header Banner
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
        <div>
            <h2 style="margin: 0; color: #f8fafc;">🌐 Big Data Computing: MRI Metadata &amp; Distributed Processing</h2>
            <div style="color: #94a3b8; font-size: 0.9rem;">
                Recorded Colab Spark <code>local[*]</code> Experimental Results (<code>bdc/BDC_Results/</code>) &amp; Local Host Spark Runner
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Local Host Environment Status
    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    with col_e1:
        if spark_env["pyspark_installed"]:
            st.metric("PySpark Library", f"v{spark_env['pyspark_version']}", "Installed (Local Host)")
        else:
            st.metric("PySpark Library", "Not Installed", "Requires pip install")

    with col_e2:
        if spark_env["java_installed"]:
            st.metric("Java Runtime", "Detected", spark_env["java_version"])
        else:
            st.metric("Java Runtime", "Not Detected", "JRE/JDK Required")

    with col_e3:
        if spark_env["ready"]:
            st.metric("Local Spark Engine", "Ready", "local[*]")
        else:
            st.metric("Local Spark Engine", "Not Configured", "Colab Results Loaded")
    with col_e4:
        st.markdown(f"<div><strong>Local BDC Engine:</strong> {render_execution_badge(modes['bdc'])}</div>", unsafe_allow_html=True)

    if spark_env["ready"]:
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 8px; padding: 10px 16px; margin-bottom: 16px; color: #6ee7b7; font-size: 0.9rem;">
            🔬 <strong>Local Host Active:</strong> PySpark and Java Runtime detected for local <code>local[*]</code> RDD execution. Completed Colab experimental benchmarks are loaded in Tabs 1–2.
        </div>
        """, unsafe_allow_html=True)
    else:
        req_java = spark_env.get("required_java", "64-bit JDK 17 or JDK 21")
        java_home_val = spark_env.get("java_home") or "Not Set"
        st.markdown(f"""
        <div style="background: rgba(148, 163, 184, 0.1); border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px; padding: 10px 16px; margin-bottom: 10px; color: #cbd5e1; font-size: 0.88rem;">
            ℹ️ <strong>Local Windows Java Runtime Not Configured</strong> — live local Spark jobs require {req_java} (<code>JAVA_HOME</code>: <code>{java_home_val}</code>). Completed Colab <code>Spark local[*]</code> experimental CSVs and graphs from <code>bdc/BDC_Results/</code> are displayed in full below.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 10px 0 16px 0;'>", unsafe_allow_html=True)

    # 4 Tabbed Big Data Sections (Recorded BDC Results + Preserved Local Host Tools)
    tab_bdc_main, tab_bdc_scale, tab_local_batch, tab_local_scale = st.tabs([
        "☁️ 1. BDC Results: Overview, Pandas vs Spark & Breakdown",
        "📈 2. BDC Partitions, Scalability & Graphs",
        "💻 3. Local Host Dataset & Batch Runner",
        "⚙️ 4. Local Host Scalability Runner",
    ])

    with tab_bdc_main:
        _render_bdc_overview_and_comparison(bdc_bundle)

    with tab_bdc_scale:
        _render_bdc_partitions_and_scalability(bdc_bundle)

    # =========================================================================
    # TAB 3: PRESERVED LOCAL HOST DATASET OVERVIEW & BATCH RUNNER
    # =========================================================================
    with tab_local_batch:
        st.markdown("#### Local Host MRI Dataset Overview (`dataset/`)")
        data_stats = inspect_dataset_directory("dataset")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total MRI Scans Detected", str(data_stats["total_files"]), "Files on Disk")
        with c2:
            st.metric("Supported Formats", ", ".join(data_stats["file_formats"].keys()) if data_stats["file_formats"] else "None", "NPY, PNG, NIfTI")
        with c3:
            st.metric("Batch Status", "Populated" if data_stats["total_files"] > 0 else "Empty", "Directory Ready")
        with c4:
            st.metric("Modality Target", "Axial Slices", "BraTS Protocol")

        if data_stats["total_files"] == 0:
            st.warning("⚠️ No MRI scans found in `dataset/`. Generate a synthetic test batch below to run local benchmarks.")
            if st.button("📁 Generate 25 Synthetic Patient Scans in dataset/sample_scans"):
                with st.spinner("Generating test batch..."):
                    paths = generate_synthetic_batch_samples(count=25)
                    st.success(f"✅ Created {len(paths)} patient slices in `dataset/sample_scans/`.")
                    st.rerun()
        else:
            col_b1, col_b2 = st.columns([2, 1])
            with col_b1:
                st.caption(f"Active Files Location: `dataset/` ({data_stats['status']})")
            with col_b2:
                if st.button("➕ Generate +15 Extra Patient Scans", use_container_width=True):
                    generate_synthetic_batch_samples(count=max(data_stats["total_files"] + 15, 30))
                    st.rerun()

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)
        st.markdown("#### Local Host Batch Preprocessing (Sequential vs Spark `local[*]`)")

        col_cfg, col_math = st.columns([1, 1.2], gap="large")
        with col_cfg:
            max_avail = max(data_stats["total_files"], 20)
            batch_n = st.slider("Number of MRI Files to Process ($N$):", min_value=5, max_value=max_avail, value=min(15, max_avail))
            num_part = st.selectbox("Spark Worker Partitions:", [2, 4, 8], index=1)

            col_btn_seq, col_btn_spk = st.columns(2)
            with col_btn_seq:
                btn_seq = st.button("Run Sequential Batch", use_container_width=True)
            with col_btn_spk:
                btn_spk = st.button("Run Local Spark Job", use_container_width=True)

        with col_math:
            st.markdown("**Processing Metrics Formulations:**")
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                st.markdown("**Throughput (Scans / Sec):**")
                st.latex(r"\text{Throughput} = \frac{N_{\text{files}}}{T_{\text{seconds}}}")
            with col_f2:
                st.markdown("**Speedup ($S$):**")
                st.latex(r"S = \frac{T_{\text{Sequential}}}{T_{\text{Spark}}}")

        if btn_seq:
            files_to_run = data_stats["image_files"][:batch_n]
            if not files_to_run:
                files_to_run = generate_synthetic_batch_samples(count=batch_n)
            with st.spinner(f"Executing sequential single-core preprocessing on {len(files_to_run)} scans..."):
                seq_res = run_sequential_pipeline(files_to_run)
                st.session_state["bdc_seq_res"] = seq_res
                st.success(f"✅ Sequential: Processed {seq_res['files_processed']} scans in {seq_res['total_time_seconds']}s")

        if btn_spk:
            if not spark_env["ready"]:
                st.warning("⚠️ **Apache Spark not configured on this host** — a 64-bit Java Runtime (JRE/JDK) is required to initialize PySpark. Local sequential batch processing remains functional.")
            else:
                files_to_run = data_stats["image_files"][:batch_n]
                if not files_to_run:
                    files_to_run = generate_synthetic_batch_samples(count=batch_n)
                with st.spinner(f"Submitting Spark local[*] job ({len(files_to_run)} scans across {num_part} partitions)..."):
                    spk_res, spk_err = run_spark_pipeline(files_to_run, num_partitions=num_part)
                    if spk_err:
                        st.error(f"❌ **Spark Execution Notice:**\n\n{spk_err}")
                    else:
                        st.session_state["bdc_spk_res"] = spk_res
                        st.success(f"✅ Spark: Processed {spk_res['files_processed']} scans in {spk_res['total_time_seconds']}s")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)

        has_seq = "bdc_seq_res" in st.session_state
        has_spk = "bdc_spk_res" in st.session_state

        if has_seq or has_spk:
            seq_t = st.session_state["bdc_seq_res"]["total_time_seconds"] if has_seq else 0.0
            seq_tp = st.session_state["bdc_seq_res"]["throughput_files_per_sec"] if has_seq else 0.0
            spk_data = st.session_state.get("bdc_spk_res", {})
            spk_t = spk_data.get("total_time_seconds")
            spk_tp = spk_data.get("throughput_files_per_sec")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Sequential Time", f"{seq_t:.3f} s" if has_seq else "Pending", f"{seq_tp:.1f} scans/s" if has_seq else None)
            with m2:
                if spk_t is not None:
                    st.metric("Spark Job Time", f"{spk_t:.3f} s", f"{spk_tp:.1f} scans/s")
                else:
                    st.metric("Spark Job Time", "N/A — Not Configured", "Requires Java runtime")
            with m3:
                if has_seq and spk_t is not None:
                    s_ratio = round(seq_t / max(spk_t, 1e-6), 2)
                    st.metric("Spark Speedup", f"{s_ratio}x", "Acceleration")
                else:
                    st.metric("Spark Speedup", "N/A — Not Configured", "Requires Apache Spark")
            with m4:
                n_done = st.session_state["bdc_seq_res"]["files_processed"] if has_seq else spk_data.get("files_processed", 0)
                st.metric("Batch Count", f"{n_done} Scans", "Evaluated")

            fig_l, fig_tp = plot_spark_batch_comparison(seq_t, spk_t, seq_tp, spk_tp)
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.pyplot(fig_l)
            with col_c2:
                st.pyplot(fig_tp)
        else:
            st.info("ℹ️ Click 'Run Sequential Batch' above to execute local sequential preprocessing on `dataset/`.")

    # =========================================================================
    # TAB 4: PRESERVED LOCAL HOST SCALABILITY BENCHMARK
    # =========================================================================
    with tab_local_scale:
        st.markdown("#### Local Host Scalability Runner (`dataset/`)")
        st.caption("Measures local host execution scaling across 5, 10, 15, and 20 MRI scans.")

        col_sc_btn, col_sc_exp = st.columns([1, 2])
        with col_sc_btn:
            if st.button("📊 Run Local Scalability Benchmark (5, 10, 15, 20 scans)", use_container_width=True):
                with st.spinner("Benchmarking scalability across increasing batch sizes..."):
                    batch_sizes = [5, 10, 15, 20]
                    seq_times = []
                    spark_times = []

                    data_stats = inspect_dataset_directory("dataset")
                    all_scans = data_stats["image_files"]
                    if len(all_scans) < 20:
                        all_scans = generate_synthetic_batch_samples(count=20)

                    for b_size in batch_sizes:
                        subset = all_scans[:b_size]
                        s_res = run_sequential_pipeline(subset)
                        seq_times.append(s_res["total_time_seconds"])

                        if spark_env["ready"]:
                            sp_res, _ = run_spark_pipeline(subset, num_partitions=4)
                            spark_times.append(sp_res["total_time_seconds"] if sp_res else None)
                        else:
                            spark_times.append(None)

                    st.session_state["scale_data"] = {
                        "batch_sizes": batch_sizes,
                        "seq_times": seq_times,
                        "spark_times": spark_times,
                        "spark_ready": spark_env["ready"]
                    }
                    st.success("✅ Local scalability benchmark complete.")

        with col_sc_exp:
            if "scale_data" in st.session_state:
                sd = st.session_state["scale_data"]
                valid_spark = [t for t in sd["spark_times"] if t is not None]
                if len(valid_spark) == len(sd["batch_sizes"]):
                    fig_scale = plot_spark_scalability(sd["batch_sizes"], sd["seq_times"], sd["spark_times"])
                    st.pyplot(fig_scale)
                else:
                    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
                    ax.set_facecolor("#161d2f")
                    fig.patch.set_facecolor("#161d2f")
                    ax.plot(sd["batch_sizes"], sd["seq_times"], color="#3b82f6", linewidth=2.2, marker='o', label="Sequential (Measured)")
                    ax.set_title("Sequential Batch Scaling (Local Host Measurement)", color="#e2e8f0", fontsize=11, fontweight='bold')
                    ax.set_xlabel("Batch Size (Scans)", color="#e2e8f0")
                    ax.set_ylabel("Execution Time (s)", color="#e2e8f0")
                    ax.tick_params(colors="#e2e8f0")
                    for s in ax.spines.values():
                        s.set_color("#2d3748")
                    ax.grid(True, linestyle='--', alpha=0.3, color="#2d3748")
                    ax.legend(facecolor="#161d2f", edgecolor="#2d3748", labelcolor="#e2e8f0")
                    st.pyplot(fig)
                    st.caption("ℹ️ *Local Spark curve omitted because Java runtime is not configured on this Windows host. See Tabs 1–2 for completed Colab Spark `local[*]` results.*")
            else:
                st.caption("Click 'Run Local Scalability Benchmark' to measure and plot local scaling curves.")


if __name__ == "__main__":
    render_big_data_page()
