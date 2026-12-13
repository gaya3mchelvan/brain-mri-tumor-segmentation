"""
Parallel Programming Page: Local Host Benchmarks & Google Colab Tesla T4 Experimental Results.
1. Google Colab Experimental Results (pp/PP_Results/):
   - A. CPU Sequential vs AVX2 SIMD
   - B. OpenMP Parallel Processing (1T vs 2T)
   - C. CUDA GPU Acceleration (Basic vs Shared Memory)
   - D. GPU Vector Addition (Kernel-Only vs Full Pipeline H2D+Kernel+D2H)
   - E. Overall Indicative Cross-Paradigm Performance Analysis (15 consolidated records)
2. Local Host Experiment A: U-Net Forward Pass (base_features=64, 31,036,481 params)
3. Local Host Experiment B: Custom CUDA C++ Kernel & Local CPU Sequential vs SIMD Normalization
"""

import os
import sys
import streamlit as st
import numpy as np
import pandas as pd
from pp.benchmark import get_hardware_diagnostics, benchmark_normalization, benchmark_unet_inference
from pp.cuda_runner import compile_cuda_kernel
from pp.colab_benchmarks import load_pp_results_bundle
from ml.predict import load_unet_model, DEFAULT_WEIGHTS_PATH
from utils.mri_generator import generate_realistic_mri_case
from utils.visualization import (
    plot_three_tier_normalization,
    plot_gpu_transfer_overhead,
    plot_inference_comparison_bars,
    plot_colab_grouped_bars,
    plot_colab_speedup_overview
)
from utils.system_manager import (
    get_system_capabilities,
    resolve_effective_modes,
    render_execution_badge,
    try_import_torch
)


def render_parallel_programming_page():
    caps = get_system_capabilities()
    modes = resolve_effective_modes(caps=caps)
    diag = get_hardware_diagnostics()

    # Header Banner
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
        <div>
            <h2 style="margin: 0; color: #f8fafc;">⚡ Parallel Programming: SIMD, OpenMP & CUDA Acceleration</h2>
            <div style="color: #94a3b8; font-size: 0.9rem;">
                Subject Demonstration: Local Windows Host Hardware Benchmarks & Recorded Google Colab Tesla T4 Experiments
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Local Host Hardware Environment Status
    c_h1, c_h2, c_h3, c_h4 = st.columns(4)
    with c_h1:
        st.metric("Local CPU Architecture", f"{diag['cpu_count_physical']} Cores / {diag['cpu_count_logical']} Threads", "Local Windows Host")
    with c_h2:
        st.metric("Local System Memory", f"{diag['ram_total_gb']} GB RAM", "Host Memory")
    with c_h3:
        if diag["cuda_available"]:
            st.metric("Local CUDA Hardware", "Active", diag["cuda_device_name"])
        else:
            st.metric("Local CUDA Hardware", "Unavailable (Not Detected)", "Local CPU Mode Only")
    with c_h4:
        st.markdown(f"<div><strong>Local PP Engine:</strong> {render_execution_badge(modes['pp'])}</div>", unsafe_allow_html=True)

    if diag["cuda_available"]:
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 8px; padding: 10px 16px; margin-bottom: 14px; color: #6ee7b7; font-size: 0.9rem;">
            🔬 <strong>Local Hardware:</strong> Physical NVIDIA CUDA GPU detected on this host. Local GPU timings are separated from Google Colab Tesla T4 records.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background: rgba(148, 163, 184, 0.1); border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px; padding: 10px 16px; margin-bottom: 14px; color: #cbd5e1; font-size: 0.88rem;">
            ℹ️ <strong>Local Windows Host Notice:</strong> No local NVIDIA CUDA GPU is detected. Local GPU benchmarks report <strong>Unavailable / N/A</strong> without synthetic fabrication. Recorded Google Colab NVIDIA Tesla T4 results are shown separately in the Colab Experiments tab.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 10px 0 16px 0;'>", unsafe_allow_html=True)

    # Tabs Separating Google Colab Experimental Results vs Local Host Benchmarks
    tab_colab, tab_exp_a, tab_exp_b = st.tabs([
        "☁️ Colab Experimental Results (Sections A–E)",
        "🚀 Local Experiment A: U-Net Inference (CPU / Local CUDA)",
        "💻 Local Experiment B: Custom CUDA C++ & SIMD Kernel"
    ])

    # =========================================================================
    # TAB 1: GOOGLE COLAB EXPERIMENTAL RESULTS (pp/PP_Results/)
    # =========================================================================
    with tab_colab:
        pp_bundle = load_pp_results_bundle()
        env = pp_bundle["environment"]

        st.markdown("### ☁️ Google Colab Parallel Programming Experiments (NVIDIA Tesla T4)")
        st.markdown(f"""
        <div style="background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.35); border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; color: #bfdbfe; font-size: 0.88rem; line-height: 1.6;">
            ☁️ <strong>Recorded External Environment ({env['platform']}):</strong>
            CPU: <strong>{env['cpu_model']}</strong> ({env['cpu_cores_physical']} physical core, {env['cpu_cores_logical']} logical CPUs) &nbsp;|&nbsp;
            GPU: <strong>{env['gpu_model']}</strong> (~{env['gpu_vram_gb']:.2f} GB VRAM)<br>
            <span style="color: #93c5fd;">Source: <code>pp/PP_Results/</code> CSV datasets and PNG visualizations. Kept strictly separate from local Windows host diagnostics.</span>
        </div>
        """, unsafe_allow_html=True)

        for err_msg in pp_bundle["errors"]:
            st.error(f"❌ **Missing / Invalid Result File:** {err_msg}")
        for warn_msg in pp_bundle["warnings"]:
            st.warning(f"⚠️ {warn_msg}")

        dfs = pp_bundle["dataframes"]
        imgs = pp_bundle["images"]

        # ---------------------------------------------------------------------
        # A. CPU SEQUENTIAL VS SIMD
        # ---------------------------------------------------------------------
        st.markdown("#### A. CPU Sequential vs AVX2 SIMD (Matrix Multiplication)")
        if "cpu_opt" in dfs:
            df_cpu = dfs["cpu_opt"]
            cols_a = st.columns(3)
            for idx, (_, row) in enumerate(df_cpu.iterrows()):
                with cols_a[idx % 3]:
                    st.metric(
                        f"Matrix {row['Matrix Size']} — SIMD Speedup",
                        f"{row['SIMD Speedup (x)']:.2f}x",
                        f"{row['SIMD Improvement (%)']:.2f}% faster ({row['C++ Scalar (ms)']:.3f} ms → {row['AVX2 SIMD (ms)']:.3f} ms)"
                    )

            st.caption("ℹ️ **Measurement Context:** AVX2 SIMD timing includes B-matrix transposition, while the C++ scalar baseline does not.")

            col_a1, col_a2 = st.columns(2, gap="medium")
            with col_a1:
                fig_simd = plot_colab_grouped_bars(
                    labels=df_cpu["Matrix Size"].tolist(),
                    series_dict={
                        "C++ Scalar (ms)": df_cpu["C++ Scalar (ms)"].tolist(),
                        "AVX2 SIMD (ms)": df_cpu["AVX2 SIMD (ms)"].tolist(),
                    },
                    title="Colab CPU: C++ Scalar vs AVX2 SIMD Execution Time",
                    ylabel="Execution Time (ms)",
                    colors=["#3b82f6", "#06b6d4"],
                    value_fmt="{:.3f} ms"
                )
                st.pyplot(fig_simd)
            with col_a2:
                if "simd" in imgs:
                    st.image(imgs["simd"], caption="Colab Export: simd_comparison.png", use_container_width=True)
                else:
                    st.warning("⚠️ `simd_comparison.png` not found in `pp/PP_Results/`.")

            st.dataframe(
                df_cpu[["Matrix Size", "C++ Scalar (ms)", "AVX2 SIMD (ms)", "SIMD Speedup (x)", "SIMD Improvement (%)"]],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("⚠️ CPU Sequential vs SIMD results unavailable (`cpu_optimization_results.csv` missing or invalid).")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # B. OPENMP PARALLEL PROCESSING
        # ---------------------------------------------------------------------
        st.markdown("#### B. OpenMP Parallel Processing (1 Thread vs 2 Threads)")
        if "cpu_opt" in dfs:
            df_cpu = dfs["cpu_opt"]
            cols_b = st.columns(3)
            for idx, (_, row) in enumerate(df_cpu.iterrows()):
                with cols_b[idx % 3]:
                    st.metric(
                        f"Matrix {row['Matrix Size']} — OpenMP 2T Speedup",
                        f"{row['OpenMP Speedup (x)']:.2f}x",
                        f"Eff: {row['OpenMP Efficiency (%)']:.1f}% | Imp: {row['OpenMP Improvement (%)']:.1f}%"
                    )

            st.caption("ℹ️ **Thread Scope:** OpenMP measurements are strictly limited to 1-thread and 2-thread runs on Colab's 1 physical core / 2 logical CPUs.")

            col_b1, col_b2 = st.columns(2, gap="medium")
            with col_b1:
                fig_omp = plot_colab_grouped_bars(
                    labels=df_cpu["Matrix Size"].tolist(),
                    series_dict={
                        "OpenMP 1-Thread (ms)": df_cpu["OpenMP 1T (ms)"].tolist(),
                        "OpenMP 2-Thread (ms)": df_cpu["OpenMP 2T (ms)"].tolist(),
                    },
                    title="Colab OpenMP: 1-Thread vs 2-Thread Execution Time",
                    ylabel="Execution Time (ms)",
                    colors=["#3b82f6", "#8b5cf6"],
                    value_fmt="{:.3f} ms"
                )
                st.pyplot(fig_omp)
            with col_b2:
                if "openmp" in imgs:
                    st.image(imgs["openmp"], caption="Colab Export: openmp_scalability.png", use_container_width=True)
                else:
                    st.warning("⚠️ `openmp_scalability.png` not found in `pp/PP_Results/`.")

            st.dataframe(
                df_cpu[["Matrix Size", "OpenMP 1T (ms)", "OpenMP 2T (ms)", "OpenMP Speedup (x)", "OpenMP Efficiency (%)", "OpenMP Improvement (%)"]],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("⚠️ OpenMP results unavailable (`cpu_optimization_results.csv` missing or invalid).")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # C. CUDA GPU ACCELERATION
        # ---------------------------------------------------------------------
        st.markdown("#### C. CUDA GPU Acceleration (Basic CUDA vs Shared Memory CUDA — Tesla T4)")
        if "gpu_opt" in dfs:
            df_gpu = dfs["gpu_opt"]
            cols_c = st.columns(3)
            for idx, (_, row) in enumerate(df_gpu.iterrows()):
                with cols_c[idx % 3]:
                    st.metric(
                        f"Matrix {row['Matrix Size']} — Shared CUDA Speedup",
                        f"{row['Shared Speedup (x)']:.3f}x",
                        f"Basic: {row['Basic CUDA (ms)']:.4f} ms | Shared: {row['Shared CUDA (ms)']:.4f} ms ({row['Shared Improvement (%)']:.2f}%)"
                    )

            col_c1, col_c2 = st.columns(2, gap="medium")
            with col_c1:
                fig_cuda = plot_colab_grouped_bars(
                    labels=df_gpu["Matrix Size"].tolist(),
                    series_dict={
                        "Basic CUDA (ms)": df_gpu["Basic CUDA (ms)"].tolist(),
                        "Shared Memory CUDA (ms)": df_gpu["Shared CUDA (ms)"].tolist(),
                    },
                    title="Colab Tesla T4: Basic CUDA vs Shared Memory CUDA",
                    ylabel="Execution Time (ms)",
                    colors=["#8b5cf6", "#10b981"],
                    value_fmt="{:.4f} ms"
                )
                st.pyplot(fig_cuda)
            with col_c2:
                if "cuda" in imgs:
                    st.image(imgs["cuda"], caption="Colab Export: cuda_comparison.png", use_container_width=True)
                else:
                    st.warning("⚠️ `cuda_comparison.png` not found in `pp/PP_Results/`.")

            st.dataframe(df_gpu, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ CUDA optimization results unavailable (`gpu_optimization_results.csv` missing or invalid).")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # D. GPU VECTOR ADDITION (KERNEL-ONLY VS FULL PIPELINE)
        # ---------------------------------------------------------------------
        st.markdown("#### D. GPU Vector Addition (Kernel-Only vs Full Pipeline H2D + Kernel + D2H)")
        if "vector_add" in dfs:
            df_vec = dfs["vector_add"]
            st.info(
                "ℹ️ **Transfer Overhead Distinction:** **GPU Kernel (ms)** measures pure GPU compute excluding PCIe memory transfers, "
                "whereas **GPU Pipeline (ms)** includes **H2D + Kernel + D2H** PCIe transfer overhead."
            )

            cols_d = st.columns(3)
            for idx, (_, row) in enumerate(df_vec.iterrows()):
                with cols_d[idx % 3]:
                    st.metric(
                        f"Vector {row['Vector Size']} — Kernel vs Pipeline",
                        f"{row['Kernel Speedup (x)']:.2f}x / {row['Pipeline Speedup (x)']:.2f}x",
                        f"CPU: {row['CPU Seq (ms)']:.4f} ms | Kernel: {row['GPU Kernel (ms)']:.4f} ms | Pipeline: {row['GPU Pipeline (ms)']:.4f} ms"
                    )

            col_d1, col_d2 = st.columns(2, gap="medium")
            with col_d1:
                fig_vec = plot_colab_grouped_bars(
                    labels=df_vec["Vector Size"].tolist(),
                    series_dict={
                        "CPU Seq (ms)": df_vec["CPU Seq (ms)"].tolist(),
                        "GPU Kernel-Only (ms)": df_vec["GPU Kernel (ms)"].tolist(),
                        "GPU Full Pipeline (ms)": df_vec["GPU Pipeline (ms)"].tolist(),
                    },
                    title="Colab Vector Addition: CPU vs Kernel-Only vs Full Pipeline",
                    ylabel="Execution Time (ms, log scale)",
                    colors=["#3b82f6", "#10b981", "#f59e0b"],
                    log_scale=True,
                    value_fmt="{:.3f}"
                )
                st.pyplot(fig_vec)
            with col_d2:
                if "vector_add" in imgs:
                    st.image(imgs["vector_add"], caption="Colab Export: vector_addition_comparison.png", use_container_width=True)
                else:
                    st.warning("⚠️ `vector_addition_comparison.png` not found in `pp/PP_Results/`.")

            st.dataframe(df_vec, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ Vector addition results unavailable (`vector_addition_results.csv` missing or invalid).")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 18px 0;'>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # E. OVERALL PERFORMANCE ANALYSIS & EXPERIMENTAL LIMITATIONS
        # ---------------------------------------------------------------------
        st.markdown("#### E. Overall Performance Analysis (Indicative Cross-Paradigm Comparison)")
        st.warning(
            "⚠️ **Indicative Cross-Paradigm Label:** Cross-paradigm comparisons below combine CPU loop timings and CUDA event-based timings "
            "and are indicative rather than strictly controlled physical equivalents."
        )

        if "consolidated" in dfs:
            df_cons = dfs["consolidated"]
            # Peak recorded speedups per category
            simd_max = df_cons[df_cons["Experiment Category"].str.contains("SIMD", na=False)]["Computed Speedup Factor (x)"].max()
            omp_max = df_cons[df_cons["Experiment Category"].str.contains("OpenMP", na=False)]["Computed Speedup Factor (x)"].max()
            cuda_max = df_cons[df_cons["Experiment Category"].str.contains("Shared CUDA", na=False)]["Computed Speedup Factor (x)"].max()
            vec_k_max = df_cons[df_cons["Experiment Category"].str.contains("Kernel-Only", na=False)]["Computed Speedup Factor (x)"].max()

            ov1, ov2, ov3, ov4 = st.columns(4)
            with ov1:
                st.metric("Peak SIMD Speedup", f"{simd_max:.2f}x", "vs Scalar (128×128)")
            with ov2:
                st.metric("Peak OpenMP Speedup", f"{omp_max:.2f}x", "2T vs 1T (256×256)")
            with ov3:
                st.metric("Peak Shared CUDA Speedup", f"{cuda_max:.3f}x", "vs Basic CUDA (64×64)")
            with ov4:
                st.metric("Peak Vector Kernel Speedup", f"{vec_k_max:.2f}x", "vs CPU Seq (10M, Kernel-Only)")

            fig_ov_all = plot_colab_speedup_overview(df_cons)
            st.pyplot(fig_ov_all)

            col_e1, col_e2 = st.columns(2, gap="medium")
            with col_e1:
                if "speedup" in imgs:
                    st.image(imgs["speedup"], caption="Colab Export: speedup_comparison.png", use_container_width=True)
                else:
                    st.warning("⚠️ `speedup_comparison.png` not found in `pp/PP_Results/`.")
            with col_e2:
                if "combined" in imgs:
                    st.image(imgs["combined"], caption="Colab Export: pp_combined_performance_analysis.png", use_container_width=True)
                else:
                    st.warning("⚠️ `pp_combined_performance_analysis.png` not found in `pp/PP_Results/`.")

            st.markdown(f"**Consolidated Benchmark Records ({len(df_cons)} Records):**")
            st.dataframe(df_cons, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ Consolidated analysis unavailable (`consolidated_performance_analysis.csv` missing or invalid).")

        # Explicit Experimental Context & Limitations Card
        st.markdown("""
        <div class="medical-card" style="margin-top: 14px;">
            <strong style="color: #fbbf24;">📌 Experimental Context & Methodological Limitations (Google Colab):</strong>
            <ul style="margin: 8px 0 0 0; padding-left: 18px; font-size: 0.87rem; color: #cbd5e1; line-height: 1.6;">
                <li><strong>Hardware Context:</strong> Intel Xeon CPU @ 2.00 GHz (1 physical core, 2 logical CPUs) & NVIDIA Tesla T4 (~14.56 GB VRAM) on Google Colab.</li>
                <li><strong>Limitation 1 (SIMD Transposition):</strong> AVX2 SIMD timing includes B-matrix transposition, while the scalar baseline does not.</li>
                <li><strong>Limitation 2 (OpenMP Thread Scope):</strong> OpenMP measurements are limited to 1 and 2 threads matching the Colab host vCPU allocation.</li>
                <li><strong>Limitation 3 (CUDA Kernel-Only):</strong> CUDA kernel-only timing excludes Host-to-Device and Device-to-Host memory transfers.</li>
                <li><strong>Limitation 4 (CUDA Full Pipeline):</strong> CUDA full-pipeline timing includes H2D, kernel computation, and D2H PCIe transfers.</li>
                <li><strong>Limitation 5 (Indicative Comparisons):</strong> Cross-paradigm speedups compare CPU loop timers against CUDA event timers and are indicative rather than perfectly controlled physical comparisons.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # =========================================================================
    # TAB 2: LOCAL HOST EXPERIMENT A: U-NET FORWARD PASS
    # =========================================================================
    with tab_exp_a:
        st.markdown("### Local Experiment A: U-Net Forward Pass (Local Host Hardware)")
        st.caption(
            "Measures local host forward-pass latency using the final ML U-Net architecture "
            "(base_features=64, 31,036,481 parameters). Separate from Colab matrix/vector benchmarks."
        )
        st.info(
            "ℹ️ **Scope Note:** `pp/PP_Results/` contains Google Colab matrix multiplication and vector addition benchmarks. "
            "It does not include a Colab U-Net CPU-versus-T4 inference dataset."
        )

        col_a_ctrl, col_a_diag = st.columns([1, 1.2], gap="large")
        with col_a_ctrl:
            st.markdown("**Local U-Net Benchmark Controls:**")
            res_opt = st.selectbox("Tensor Resolution (H × W):", [(128, 128), (256, 256)], format_func=lambda r: f"{r[0]} × {r[1]} px", key="local_a_res")
            reps = st.slider("Averaging Iterations:", 1, 10, 3, key="exp_a_reps")

            if st.button("⏱️ Execute Local U-Net Hardware Benchmark", use_container_width=True, key="local_a_btn"):
                torch, torch_err = try_import_torch()
                if torch is None:
                    st.session_state.pop("exp_a_results", None)
                    st.session_state["exp_a_error"] = torch_err
                else:
                    st.session_state.pop("exp_a_error", None)
                    from ml.unet import UNet, count_trainable_parameters

                    with st.spinner("Executing U-Net (base_features=64, 31.04M params) forward pass on local hardware..."):
                        loaded_unet, ckpt_err = load_unet_model(DEFAULT_WEIGHTS_PATH, device=torch.device("cpu"), base_features=64)
                        if loaded_unet is None:
                            test_unet = UNet(in_channels=1, out_channels=1, bilinear=False, base_features=64)
                            ckpt_used = False
                        else:
                            test_unet = loaded_unet
                            ckpt_used = True

                        res_a = benchmark_unet_inference(
                            test_unet,
                            input_shape=(1, 1, res_opt[0], res_opt[1]),
                            iterations=reps
                        )
                        res_a["params"] = count_trainable_parameters(test_unet)
                        res_a["checkpoint_loaded"] = ckpt_used
                        res_a["checkpoint_err"] = ckpt_err
                        st.session_state["exp_a_results"] = res_a

        with col_a_diag:
            st.markdown("**Mathematical Formulations:**")
            col_eq1, col_eq2 = st.columns(2)
            with col_eq1:
                st.markdown("**Speedup Ratio ($S$):**")
                st.latex(r"S = \frac{T_{\text{CPU}}}{T_{\text{GPU}}}")
            with col_eq2:
                st.markdown("**Throughput (FPS):**")
                st.latex(r"\text{FPS} = \frac{1000}{T_{\text{latency (ms)}}}")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)

        if st.session_state.get("exp_a_error"):
            st.error(f"❌ **Local U-Net Benchmark Unavailable:**\n\n{st.session_state['exp_a_error']}")
        elif "exp_a_results" in st.session_state:
            ra = st.session_state["exp_a_results"]
            c_lat = ra["cpu_latency_ms"]
            g_lat = ra.get("gpu_latency_ms")
            speedup = ra.get("speedup")
            c_fps = 1000.0 / max(c_lat, 1e-6)
            g_fps = (1000.0 / max(g_lat, 1e-6)) if g_lat is not None else None

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Local Windows CPU Latency", f"{c_lat:.2f} ms", f"{c_fps:.1f} FPS")
            with m2:
                if g_lat is not None:
                    st.metric("Local CUDA GPU Latency", f"{g_lat:.2f} ms", f"{g_fps:.1f} FPS")
                else:
                    st.metric("Local CUDA GPU Latency", "Unavailable (No GPU)", "Local CUDA not detected")
            with m3:
                if speedup is not None:
                    st.metric("Local GPU Speedup", f"{speedup:.2f}x", "Physical Acceleration")
                else:
                    st.metric("Local CUDA Speedup", "Unavailable", "Requires local NVIDIA GPU")
            with m4:
                ckpt_tag = "Colab Checkpoint" if ra.get("checkpoint_loaded") else "UNet(base=64)"
                st.metric("U-Net Architecture", f"{ra.get('params', 31036481):,} params", ckpt_tag)

            fig_l, fig_t = plot_inference_comparison_bars(c_lat, g_lat)
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                st.pyplot(fig_l)
            with col_chart2:
                st.pyplot(fig_t)
        else:
            st.info("ℹ️ Click 'Execute Local U-Net Hardware Benchmark' above to measure local CPU forward-pass latency (31,036,481 params).")

    # =========================================================================
    # TAB 3: LOCAL HOST EXPERIMENT B: CUSTOM CUDA KERNEL & SIMD NORMALIZATION
    # =========================================================================
    with tab_exp_b:
        st.markdown("### Local Experiment B: Custom CUDA C++ Kernel & Local CPU/SIMD Normalization")
        st.caption("Local Windows hardware execution separating CPU Sequential, CPU SIMD (AVX), and local CUDA GPU (when available).")

        col_c_hdr, col_c_btn = st.columns([2, 1])
        with col_c_hdr:
            st.markdown("**Custom CUDA C++ Kernel Source (`pp/cuda_kernel.cu`):**")
        with col_c_btn:
            if diag["nvcc_available"]:
                if st.button("🔨 Compile CUDA Kernel (nvcc)", use_container_width=True):
                    ok, msg = compile_cuda_kernel()
                    if ok:
                        st.success(f"✅ {msg}")
                    else:
                        st.error(f"❌ {msg}")
            else:
                if sys.platform.startswith("win"):
                    st.caption("Windows compilation (`nvcc`): `nvcc -O3 --shared pp/cuda_kernel.cu -o pp/cuda_kernel.dll`")
                else:
                    st.caption("Linux compilation (`nvcc`): `nvcc -O3 -shared -Xcompiler -fPIC pp/cuda_kernel.cu -o pp/libcuda_kernel.so`")

        cuda_kernel_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "pp", "cuda_kernel.cu")
        with st.expander("📄 View Full CUDA C++ Kernel Source Code", expanded=False):
            if os.path.exists(cuda_kernel_path):
                with open(cuda_kernel_path, "r", encoding="utf-8") as f:
                    st.code(f.read(), language="cuda")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 14px 0;'>", unsafe_allow_html=True)
        st.markdown("#### Local Three-Tier Hardware Benchmark (Pixel Normalization)")

        col_b_ctrl, col_b_math = st.columns([1, 1.2], gap="large")
        with col_b_ctrl:
            sample_img, _, _ = generate_realistic_mri_case("case_01", size=256)
            st.write(f"Local test slice: 256×256 ({sample_img.size:,} pixels)")
            b_reps = st.slider("Normalization Repetitions:", 1, 10, 5, key="exp_b_reps")

            if st.button("⚡ Benchmark Local Pixel Normalization", use_container_width=True, key="local_b_btn"):
                with st.spinner("Measuring local sequential and SIMD execution..."):
                    nb_res = benchmark_normalization(sample_img, iterations=b_reps)
                    st.session_state["exp_b_results"] = nb_res

        with col_b_math:
            st.markdown("**Theoretical Speedup Formulas:**")
            col_eq3, col_eq4 = st.columns(2)
            with col_eq3:
                st.markdown("**Pure Kernel Speedup:**")
                st.latex(r"S_{\text{kernel}} = \frac{T_{\text{CPU\_Seq}}}{T_{\text{Kernel}}}")
            with col_eq4:
                st.markdown("**Total Speedup (with PCIe):**")
                st.latex(r"S_{\text{total}} = \frac{T_{\text{CPU\_Seq}}}{T_{\text{H2D}} + T_{\text{Kernel}} + T_{\text{D2H}}}")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 16px 0;'>", unsafe_allow_html=True)

        if "exp_b_results" in st.session_state:
            nb = st.session_state["exp_b_results"]

            mb1, mb2, mb3, mb4 = st.columns(4)
            with mb1:
                st.metric("1. Local CPU Sequential", f"{nb['cpu_sequential_ms']:.3f} ms", "Scalar Baseline")
            with mb2:
                st.metric("2. Local CPU SIMD (AVX)", f"{nb['cpu_vectorized_ms']:.3f} ms", f"{nb['speedup_simd']:.1f}x vs Seq")
            with mb3:
                if nb["gpu_available"] and nb["gpu_kernel_ms"] is not None:
                    st.metric("3. Local GPU Kernel", f"{nb['gpu_kernel_ms']:.4f} ms", f"{nb['speedup_gpu_kernel']}x vs Seq")
                else:
                    st.metric("3. Local CUDA Kernel", "Unavailable", "No local CUDA GPU")
            with mb4:
                if nb["gpu_available"] and nb["gpu_total_ms"] is not None:
                    st.metric("Local GPU Total (w/ PCIe)", f"{nb['gpu_total_ms']:.4f} ms", f"{nb['speedup_gpu_total']}x vs Seq")
                else:
                    st.metric("Local GPU Total (w/ PCIe)", "Unavailable", "No local CUDA GPU")

            num_match = nb.get("numerical_equivalence", True)
            max_diff = nb.get("max_absolute_difference", 0.0)
            st.markdown(f"""
            <div style="background: #141b2d; border-radius: 8px; padding: 14px 18px; margin: 14px 0; border: 1px solid rgba(139, 92, 246, 0.3);">
                <div style="color: #c4b5fd; font-weight: 700; font-size: 0.95rem; margin-bottom: 6px;">
                    🔍 Local Numerical Validation (CPU Sequential vs CPU SIMD)
                </div>
                <div style="color: #cbd5e1; font-size: 0.86rem; line-height: 1.6;">
                    • <code>np.allclose(out_seq, out_simd, atol=1e-5)</code>:
                      <span style="color: #34d399; font-weight: bold;">{'✅ 100% Equivalent (Max Abs Diff: ' + f'{max_diff:.6f}' + ')' if num_match else '❌ Mismatch'}</span>.
                </div>
            </div>
            """, unsafe_allow_html=True)

            col_ch1, col_ch2 = st.columns(2)
            with col_ch1:
                fig_three = plot_three_tier_normalization(
                    cpu_seq_ms=nb['cpu_sequential_ms'],
                    cpu_simd_ms=nb['cpu_vectorized_ms'],
                    gpu_total_ms=nb['gpu_total_ms'],
                    gpu_kernel_ms=nb['gpu_kernel_ms']
                )
                st.pyplot(fig_three)

            with col_ch2:
                if nb["gpu_available"] and nb["gpu_h2d_ms"] is not None:
                    fig_ov = plot_gpu_transfer_overhead(
                        h2d_ms=nb["gpu_h2d_ms"],
                        kernel_ms=nb["gpu_kernel_ms"],
                        d2h_ms=nb["gpu_d2h_ms"]
                    )
                    st.pyplot(fig_ov)
                else:
                    st.markdown("""
                    <div class="medical-card" style="padding: 24px; text-align: center;">
                        <h5 style="margin-top: 0; color: #94a3b8;">Local PCIe Data Transfer Profiler: Unavailable</h5>
                        <p style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.5;">
                            Local PCIe Host-to-Device and Device-to-Host profiling requires a physical NVIDIA GPU. Check the Colab tab for recorded Tesla T4 H2D+Kernel+D2H pipeline timings.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("ℹ️ Click 'Benchmark Local Pixel Normalization' above to execute local sequential and SIMD timings.")


if __name__ == "__main__":
    render_parallel_programming_page()
