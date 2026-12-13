"""
About Page: Academic Research Objectives, Architecture Diagram, and Project Specifications.
"""

import streamlit as st


def render_about_page():
    st.markdown("""
    <div style="margin-bottom: 20px;">
        <h2 style="margin: 0; color: #f8fafc;">📑 About the Research Project</h2>
        <p style="color: #94a3b8; font-size: 0.95rem; margin-top: 4px;">
            Academic Engineering Project Specification and System Architecture.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Project Title and Objective
    st.markdown("""
    <div class="medical-card medical-card-purple">
        <h3 style="margin-top: 0; color: #c4b5fd;">
            GPU-Accelerated Brain MRI Tumor Segmentation Using U-Net: Parallel Implementation and Scalability Analysis
        </h3>
        <p style="color: #cbd5e1; font-size: 0.95rem; line-height: 1.7;">
            <strong>Primary Research Objective:</strong><br>
            To develop an end-to-end medical image segmentation system for brain MRI scans using a deep convolutional 
            U-Net model, and systematically evaluate its computational performance, hardware acceleration, and scalability 
            through GPU-accelerated tensor operations, custom low-level CUDA C++ parallel programming, and distributed 
            dataset preprocessing with Apache Spark.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Three Technical Components
    st.markdown("### 🏛️ The Three Technical Pillars")
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="medical-card">
            <h4 style="margin-top: 0; color: #93c5fd;">1. Machine Learning (ML)</h4>
            <ul style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6; padding-left: 18px;">
                <li>Fully Convolutional U-Net with contracting and expanding paths.</li>
                <li>Skip connections preserving boundary localization.</li>
                <li>Combined Binary Cross-Entropy and Soft Dice Loss.</li>
                <li>Quantitative evaluation using Dice Similarity Coefficient (DSC) and Intersection over Union (IoU).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="medical-card">
            <h4 style="margin-top: 0; color: #c4b5fd;">2. Parallel Programming (PP)</h4>
            <ul style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6; padding-left: 18px;">
                <li>Deep tensor acceleration on NVIDIA GPU Streaming Multiprocessors.</li>
                <li>Custom CUDA C++ kernel with 2D thread block grid for pixel normalization.</li>
                <li>Measurement of PCIe data-transfer overhead (Host-to-Device / Device-to-Host).</li>
                <li>Amdahl's Law speedup analysis ($S = T_{\\text{CPU}} / T_{\\text{GPU}}$).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="medical-card">
            <h4 style="margin-top: 0; color: #67e8f9;">3. Big Data Computing (BDC)</h4>
            <ul style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6; padding-left: 18px;">
                <li>Distributed MRI batch preprocessing pipeline using Apache Spark / PySpark.</li>
                <li>Resilient Distributed Dataset (RDD) partitioning across compute nodes.</li>
                <li>Parallelized image normalization, resizing, and data validation.</li>
                <li>Throughput comparison (files/sec) between sequential and distributed execution.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Architecture Diagram
    st.markdown("### 🏗️ System Architecture & Modular Dataflow")
    st.markdown("""
    <div class="medical-card" style="padding: 24px;">
        <div style="font-family: monospace; font-size: 0.88rem; line-height: 1.8; color: #cbd5e1; background: #0a0e17; padding: 20px; border-radius: 8px; border: 1px solid #1e293b;">
+---------------------------------------------------------------------------------------------------+<br>
|                                 STREAMLIT UNIFIED USER INTERFACE                                  |<br>
|   [Home]   [Segmentation Demo]   [Machine Learning]   [Parallel Programming]   [Big Data] [About] |<br>
+-------------------------------------------------+-------------------------------------------------+<br>
                                                  |<br>
           +--------------------------------------+--------------------------------------+<br>
           |                                      |                                      |<br>
           v                                      v                                      v<br>
+--------------------+                 +--------------------+                 +--------------------+<br>
|  ML MODULE (ml/)   |                 |   PP MODULE (pp/)  |                 |  BDC MODULE (bdc/) |<br>
| - unet.py          |                 | - cpu_processing.py|                 | - spark_proc.py    |<br>
| - predict.py       |                 | - cuda_kernel.cu   |                 | - data_pipeline.py |<br>
| - preprocessing.py |                 | - benchmark.py     |                 |                    |<br>
| - evaluation.py    |                 +--------------------+                 +--------------------+<br>
| - train.py         |                            |                                      |<br>
+--------------------+                            |                                      |<br>
           |                                      |                                      |<br>
           v                                      v                                      v<br>
+--------------------+                 +--------------------+                 +--------------------+<br>
|  PyTorch U-Net     |                 | Custom CUDA C++    |                 | Apache Spark RDD   |<br>
|  CNN Inference     |                 | 2D Thread Grid     |                 | Distributed Engine |<br>
+--------------------+                 +--------------------+                 +--------------------+<br>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Modular Directory Structure
    st.markdown("### 📁 Project Modular Directory Breakdown")
    st.markdown("""
    <div class="medical-card">
        <ul style="color: #cbd5e1; font-size: 0.9rem; line-height: 1.7; margin-bottom: 0;">
            <li><code>app.py</code>: Main Streamlit application entry point and sidebar controller.</li>
            <li><code>pages/</code>: Individual UI views for Home, Segmentation Demo, ML, PP, BDC, and About.</li>
            <li><code>ml/</code>: Deep learning architecture (U-Net), preprocessing, evaluation metrics (Dice/IoU), inference, and training.</li>
            <li><code>pp/</code>: High-resolution CPU timing, custom CUDA C++ kernel source, and hardware benchmarking.</li>
            <li><code>bdc/</code>: Apache Spark session configuration and distributed batch preprocessing pipeline.</li>
            <li><code>utils/</code>: Image I/O handling, validation, and dark-theme Matplotlib plotters.</li>
            <li><code>models/</code>: Directory for trained PyTorch checkpoints (<code>unet_brain_mri.pth</code>).</li>
            <li><code>dataset/</code>: Directory for multi-modal BraTS scans and synthetic test batches.</li>
            <li><code>assets/</code>: Styling stylesheets (<code>style.css</code>) and visual assets.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    render_about_page()

