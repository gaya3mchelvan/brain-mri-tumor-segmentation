"""
Home Page: Project Overview, Execution Architecture, and System Navigation.
"""

import streamlit as st
import numpy as np
from utils.mri_generator import generate_realistic_mri_case, DEMO_CASE_METADATA
from utils.system_manager import (
    get_system_capabilities,
    resolve_effective_modes,
    render_execution_badge
)


def render_home_page():
    # Probe effective execution mode
    global_mode = st.session_state.get("global_execution_mode", "auto")
    caps = get_system_capabilities()
    modes = resolve_effective_modes(global_mode, caps)

    # Hero Section
    st.markdown("""
    <div style="margin-bottom: 22px;">
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 6px;">
            <span style="font-size: 2.2rem;">🧠</span>
            <span class="hero-title" style="margin: 0;">Brain MRI Tumor Segmentation System</span>
        </div>
        <p class="hero-subtitle">
            AI-Powered Medical Image Segmentation with GPU Parallel Acceleration and Distributed Computing
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Execution Mode Mission Control Banner
    col_stat_l, col_stat_r = st.columns([2, 1])
    with col_stat_l:
        st.markdown(f"""
        <div style="background: #141b2d; border-radius: 10px; padding: 14px 18px; border: 1px solid rgba(139, 92, 246, 0.3); margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 700; color: #f8fafc; font-size: 0.92rem;">🔬 SYSTEM HARDWARE & REAL EXECUTION READINESS</span>
                <span style="font-size: 0.8rem; color: #34d399; font-weight: bold;">STRICT REAL EXECUTION</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;">
                <div style="background: #1e293b; padding: 8px 12px; border-radius: 6px; border: 1px solid #334155;">
                    <div style="font-size: 0.75rem; color: #94a3b8;">1. Machine Learning</div>
                    <div style="margin-top: 4px;">{render_execution_badge(modes['ml'])}</div>
                    <div style="font-size: 0.7rem; color: #cbd5e1; margin-top: 3px;">{modes['ml']['detail']}</div>
                </div>
                <div style="background: #1e293b; padding: 8px 12px; border-radius: 6px; border: 1px solid #334155;">
                    <div style="font-size: 0.75rem; color: #94a3b8;">2. Parallel Prog.</div>
                    <div style="margin-top: 4px;">{render_execution_badge(modes['pp'])}</div>
                    <div style="font-size: 0.7rem; color: #cbd5e1; margin-top: 3px;">{modes['pp']['detail']}</div>
                </div>
                <div style="background: #1e293b; padding: 8px 12px; border-radius: 6px; border: 1px solid #334155;">
                    <div style="font-size: 0.75rem; color: #94a3b8;">3. Big Data Comp.</div>
                    <div style="margin-top: 4px;">{render_execution_badge(modes['bdc'])}</div>
                    <div style="font-size: 0.7rem; color: #cbd5e1; margin-top: 3px;">{modes['bdc']['detail']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_stat_r:
        st.markdown("""
        <div style="background: #141b2d; border-radius: 10px; padding: 14px 18px; border: 1px solid rgba(255,255,255,0.08); margin-bottom: 20px;">
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.92rem; margin-bottom: 8px;">🚀 Quick Launch</div>
        """, unsafe_allow_html=True)
        if st.button("🩺 Launch Interactive Segmentation", use_container_width=True):
            st.session_state["selected_page"] = "Segmentation Demo"
            st.rerun()
        if st.button("▶️ Run Complete Demonstration", use_container_width=True):
            st.session_state["selected_page"] = "Segmentation Demo"
            st.session_state["selected_demo_case"] = "case_01"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # Overview Banner
    col_hero1, col_hero2 = st.columns([1.6, 1.0], gap="large")
    
    with col_hero1:
        st.markdown("""
        <div class="medical-card medical-card-purple">
            <h3 style="margin-top: 0; color: #c4b5fd;">🎯 Academic Research Project Overview</h3>
            <p style="color: #cbd5e1; line-height: 1.6; font-size: 0.95rem;">
                This system provides an end-to-end medical AI platform for <strong>Brain MRI Tumor Segmentation</strong>.
                Designed for unified evaluation across three foundational computer science disciplines:
            </p>
            <ul style="color: #cbd5e1; line-height: 1.7; font-size: 0.92rem;">
                <li><strong>Machine Learning:</strong> Deep semantic segmentation using the standard U-Net CNN architecture trained on BraTS MRI multi-modal scans.</li>
                <li><strong>Parallel Programming:</strong> GPU hardware acceleration for deep tensor operations alongside a custom CUDA C++ kernel for pixel-wise normalization.</li>
                <li><strong>Big Data Computing:</strong> Scalable distributed preprocessing pipeline orchestrating multi-patient MRI datasets with Apache Spark.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_hero2:
        # Visual MRI representation
        sample_slice, sample_mask, meta = generate_realistic_mri_case("case_01", size=220)
        st.markdown("""
        <div class="medical-card" style="text-align: center;">
            <div style="color: #94a3b8; font-size: 0.85rem; margin-bottom: 8px; font-weight: 600;">
                SYNTHETIC BRAIN SPECIMEN (AXIAL FLAIR)
            </div>
        """, unsafe_allow_html=True)
        st.image(sample_slice, caption="Case 01: Frontal-Temporal Glioblastoma with Cortical Gyri", clamp=True, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Three Research Domains
    st.markdown("### 🔬 Three Core Academic Engineering Pillars")
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="medical-card medical-card-blue">
            <div style="font-size: 1.6rem; margin-bottom: 8px;">🤖</div>
            <h4 style="margin: 0 0 8px 0; color: #93c5fd;">1. Machine Learning</h4>
            <p style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.5;">
                Fully convolutional U-Net with contracting encoder, bottleneck, skip connections, and expanding decoder for pixel-wise lesion segmentation.
            </p>
            <div style="margin-top: 10px;">
                <span class="badge-ready">BraTS Protocol</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="medical-card medical-card-purple">
            <div style="font-size: 1.6rem; margin-bottom: 8px;">⚡</div>
            <h4 style="margin: 0 0 8px 0; color: #c4b5fd;">2. Parallel Programming</h4>
            <p style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.5;">
                GPU acceleration for 2D convolution filters and custom CUDA C++ kernel with 2D thread grid execution for pixel-wise intensity scaling.
            </p>
            <div style="margin-top: 10px;">
                <span class="badge-ready">CUDA C++ Kernel</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="medical-card medical-card-cyan">
            <div style="font-size: 1.6rem; margin-bottom: 8px;">🌐</div>
            <h4 style="margin: 0 0 8px 0; color: #67e8f9;">3. Big Data Computing</h4>
            <p style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.5;">
                Distributed dataset pipeline leveraging Apache Spark / PySpark RDDs to parallelize batch preprocessing and normalization across compute nodes.
            </p>
            <div style="margin-top: 10px;">
                <span class="badge-ready">Apache Spark</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Workflow Diagram
    st.markdown("### 🔄 End-to-End Processing Workflow")
    st.markdown("""
    <div class="medical-card" style="padding: 24px;">
        <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; text-align: center;">
            <div style="flex: 1; min-width: 130px; background: #1e293b; padding: 14px 10px; border-radius: 8px; border: 1px solid #334155;">
                <div style="font-size: 1.2rem;">📂</div>
                <div style="font-weight: 700; color: #f8fafc; font-size: 0.9rem;">MRI Dataset</div>
                <div style="font-size: 0.75rem; color: #94a3b8;">BraTS Multi-modal</div>
            </div>
            <div style="color: #8b5cf6; font-size: 1.4rem; font-weight: bold;">➔</div>
            <div style="flex: 1; min-width: 130px; background: #1e293b; padding: 14px 10px; border-radius: 8px; border: 1px solid #334155;">
                <div style="font-size: 1.2rem;">⚙️</div>
                <div style="font-weight: 700; color: #f8fafc; font-size: 0.9rem;">Preprocessing</div>
                <div style="font-size: 0.75rem; color: #94a3b8;">Resizing & Scaling</div>
            </div>
            <div style="color: #8b5cf6; font-size: 1.4rem; font-weight: bold;">➔</div>
            <div style="flex: 1; min-width: 130px; background: #1e293b; padding: 14px 10px; border-radius: 8px; border: 1px solid #334155;">
                <div style="font-size: 1.2rem;">🧠</div>
                <div style="font-weight: 700; color: #f8fafc; font-size: 0.9rem;">U-Net Model</div>
                <div style="font-size: 0.75rem; color: #94a3b8;">CNN Inference</div>
            </div>
            <div style="color: #8b5cf6; font-size: 1.4rem; font-weight: bold;">➔</div>
            <div style="flex: 1; min-width: 130px; background: #1e293b; padding: 14px 10px; border-radius: 8px; border: 1px solid #334155;">
                <div style="font-size: 1.2rem;">🎯</div>
                <div style="font-weight: 700; color: #f8fafc; font-size: 0.9rem;">Tumor Mask</div>
                <div style="font-size: 0.75rem; color: #94a3b8;">Pixel-Wise Segmentation</div>
            </div>
            <div style="color: #8b5cf6; font-size: 1.4rem; font-weight: bold;">➔</div>
            <div style="flex: 1; min-width: 130px; background: #1e293b; padding: 14px 10px; border-radius: 8px; border: 1px solid #334155;">
                <div style="font-size: 1.2rem;">📊</div>
                <div style="font-weight: 700; color: #f8fafc; font-size: 0.9rem;">Performance</div>
                <div style="font-size: 0.75rem; color: #94a3b8;">Speedup & Metrics</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    render_home_page()
