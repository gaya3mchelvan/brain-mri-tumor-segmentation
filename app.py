"""
Brain MRI Tumor Segmentation System
Main Streamlit Application Entrypoint & Modular Dashboard Controller.

Academic Engineering Project:
"GPU-Accelerated Brain MRI Tumor Segmentation Using U-Net: Parallel Implementation and Scalability Analysis"
"""

import os
import sys
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pages.home import render_home_page
from pages.segmentation import render_segmentation_page
from pages.machine_learning import render_machine_learning_page
from pages.parallel_programming import render_parallel_programming_page
from pages.big_data import render_big_data_page
from pages.about import render_about_page
from pp.benchmark import get_hardware_diagnostics
from ml.predict import is_model_available


from utils.system_manager import (
    get_system_capabilities,
    resolve_effective_modes,
    render_execution_badge,
    reset_demo_state,
    MODE_AUTO,
    MODE_REAL,
    MODE_SIM
)


# Streamlit Page Setup
st.set_page_config(
    page_title="Brain MRI Tumor Segmentation System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


def load_custom_css():
    """Loads dark medical AI stylesheet from assets/style.css."""
    css_path = os.path.join(PROJECT_ROOT, "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def init_session_state():
    """Initializes global session state variables."""
    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "Home"
    if "selected_demo_case" not in st.session_state:
        st.session_state["selected_demo_case"] = "case_01"


def render_sidebar():
    """Renders the dark navigation sidebar with live hardware diagnostics and execution mode controller."""
    with st.sidebar:
        # Title and branding
        st.markdown("""
        <div style="padding: 10px 0 16px 0; border-bottom: 1px solid rgba(139, 92, 246, 0.2); margin-bottom: 14px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.8rem;">🧠</span>
                <div>
                    <div style="font-weight: 800; font-size: 1.05rem; color: #f8fafc; line-height: 1.2;">
                        Brain MRI AI
                    </div>
                    <div style="font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px;">
                        Segmentation Suite
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # -------------------------------------------------------------
        # SYSTEM EXECUTION ARCHITECTURE (REAL EXECUTION ONLY)
        # -------------------------------------------------------------
        st.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px;'>🔬 System Execution Mode</div>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background: #141b2d; border-radius: 8px; padding: 6px 10px; margin-bottom: 8px; border: 1px solid rgba(139, 92, 246, 0.3); text-align: center;">
            <span style="color: #a78bfa; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.5px;">100% REAL EXECUTION ONLY</span>
        </div>
        """, unsafe_allow_html=True)

        caps = get_system_capabilities()
        pillar_modes = resolve_effective_modes(caps=caps)
        
        st.markdown(f"""
        <div style="background: #141b2d; border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; border: 1px solid rgba(255,255,255,0.08); font-size: 0.78rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: #94a3b8; font-weight: 600;">ML U-Net:</span>
                {render_execution_badge(pillar_modes['ml'])}
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: #94a3b8; font-weight: 600;">PP CUDA:</span>
                {render_execution_badge(pillar_modes['pp'])}
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94a3b8; font-weight: 600;">BDC Spark:</span>
                {render_execution_badge(pillar_modes['bdc'])}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 14px 0;'>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # NAVIGATION MENU
        # -------------------------------------------------------------
        pages = [
            "Home",
            "Segmentation Demo",
            "Machine Learning",
            "Parallel Programming",
            "Big Data Computing",
            "About Project"
        ]

        current_idx = pages.index(st.session_state["selected_page"]) if st.session_state["selected_page"] in pages else 0
        selected = st.radio(
            "Navigation Menu",
            pages,
            index=current_idx,
            label_visibility="collapsed"
        )
        st.session_state["selected_page"] = selected

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 14px 0;'>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # DEMONSTRATION ACTION SHORTCUTS
        # -------------------------------------------------------------
        st.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;'>🎯 Demo Quick Actions</div>", unsafe_allow_html=True)
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🔄 Reset Demo", use_container_width=True, help="Clear cached predictions and benchmarks"):
                reset_demo_state(st.session_state)
                st.rerun()
        with col_btn2:
            if st.button("📂 Load Case 1", use_container_width=True, help="Load benchmark glioblastoma slice with ground truth"):
                st.session_state["selected_demo_case"] = "case_01"
                st.session_state["selected_page"] = "Segmentation Demo"
                st.rerun()

        if st.button("▶️ Run Full Demonstration", use_container_width=True, help="Guide through end-to-end demonstration flow"):
            st.session_state["selected_page"] = "Segmentation Demo"
            st.session_state["selected_demo_case"] = "case_01"
            st.rerun()

        st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 14px 0;'>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # SYSTEM HARDWARE DIAGNOSTICS
        # -------------------------------------------------------------
        st.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: #94a3b8; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.5px;'>Host Diagnostics</div>", unsafe_allow_html=True)
        
        diag = get_hardware_diagnostics()
        
        if caps["weights_present"]:
            st.markdown("<div>🤖 <strong>U-Net:</strong> <span class='badge-ready'>Weights Loaded</span></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div>🤖 <strong>U-Net:</strong> <span class='badge-pending'>Weights Needed</span></div>", unsafe_allow_html=True)

        if diag["cuda_available"]:
            st.markdown(f"<div style='margin-top: 4px;'>⚡ <strong>CUDA:</strong> <span class='badge-ready'>{diag['cuda_device_name']}</span></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='margin-top: 4px;'>⚡ <strong>CUDA:</strong> <span class='badge-unavailable'>No GPU (CPU Mode)</span></div>", unsafe_allow_html=True)

        if caps["spark_ready"]:
            st.markdown(f"<div style='margin-top: 4px;'>🌐 <strong>Spark:</strong> <span class='badge-ready'>v{caps['spark_version']}</span></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='margin-top: 4px;'>🌐 <strong>Spark:</strong> <span class='badge-pending'>Not Configured</span></div>", unsafe_allow_html=True)
        
        # Academic Project Metadata
        st.markdown("""
        <div style="font-size: 0.75rem; color: #64748b; line-height: 1.5;">
            <strong>Demonstration Pillars:</strong><br>
            • ML: U-Net Semantic Segmentation<br>
            • PP: GPU Acceleration & CUDA C++<br>
            • BDC: Apache Spark Distributed Preprocessing
        </div>
        """, unsafe_allow_html=True)


def main():
    load_custom_css()
    init_session_state()
    render_sidebar()

    # Route to selected page
    current_page = st.session_state["selected_page"]

    if current_page == "Home":
        render_home_page()
    elif current_page == "Segmentation Demo":
        render_segmentation_page()
    elif current_page == "Machine Learning":
        render_machine_learning_page()
    elif current_page == "Parallel Programming":
        render_parallel_programming_page()
    elif current_page == "Big Data Computing":
        render_big_data_page()
    elif current_page == "About Project":
        render_about_page()
    else:
        render_home_page()


if __name__ == "__main__":
    main()
