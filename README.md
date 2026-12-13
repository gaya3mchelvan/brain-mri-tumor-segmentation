# Brain MRI Tumor Segmentation System
### GPU-Accelerated Brain MRI Tumor Segmentation Using U-Net: Parallel Implementation and Scalability Analysis

An integrated, professional medical AI research dashboard and modular Python backend built for academic demonstration across three distinct computing disciplines:
1. **Machine Learning (ML)** — Deep supervised semantic segmentation using U-Net on multi-modal BraTS brain MRI scans.
2. **Parallel Programming (PP)** — GPU hardware acceleration for deep convolutions, Amdahl's Law speedup analysis, and custom CUDA C++ pixel-wise normalization.
3. **Big Data Computing (BDC)** — Scalable distributed preprocessing pipeline orchestrating multi-patient MRI datasets with Apache Spark.

---

## 🏗️ System Architecture & Project Structure

```
Brain_MRI_Tumor_Segmentation/
│
├── app.py                      # Main Streamlit application and single navigation dashboard
│
├── .streamlit/
│   └── config.toml             # Streamlit configuration (suppresses duplicate nav, sets theme)
│
├── pages/                      # Dedicated subject demonstration views
│   ├── home.py                 # Project overview, research pillars, and workflow diagram
│   ├── segmentation.py         # Main interactive segmentation demo & quantitative metrics
│   ├── machine_learning.py     # BraTS benchmark data, U-Net CNN math, and loss curves
│   ├── parallel_programming.py # GPU U-Net acceleration, custom CUDA kernel & benchmark
│   ├── big_data.py             # Apache Spark distributed processing & throughput analysis
│   └── about.py                # Academic specifications and system architecture
│
├── ml/                         # Machine Learning Module
│   ├── unet.py                 # Full PyTorch U-Net architecture (DoubleConv, Down, Up, OutConv)
│   ├── train.py                # PyTorch training pipeline with Combined BCE + Soft Dice Loss
│   ├── predict.py              # Shared U-Net inference engine with honest weights verification
│   ├── preprocessing.py        # Bilinear resizing, Min-Max [0, 1], and Z-score standardization
│   └── evaluation.py           # Strictly calculated Dice Similarity (DSC) and IoU metrics
│
├── pp/                         # Parallel Programming Module
│   ├── cpu_processing.py       # Sequential vs SIMD-vectorized CPU normalization
│   ├── cuda_kernel.cu          # Custom CUDA C++ 2D grid kernel for pixel normalization
│   ├── cuda_runner.py          # nvcc compilation & ctypes shared-library execution engine
│   └── benchmark.py            # Three-tier hardware diagnostics and CPU vs GPU timer
│
├── bdc/                        # Big Data Computing Module
│   ├── spark_processing.py     # PySpark connector, SparkSession builder & Java detector
│   └── data_pipeline.py        # Sequential vs distributed batch preprocessing pipeline
│
├── utils/                      # Shared Utilities
│   ├── image_utils.py          # PNG/JPG/NPY I/O and synthetic Brain MRI slice generator
│   └── visualization.py        # Translucent tumor overlays and dark-theme Matplotlib plots
│
├── models/                     # Storage for trained PyTorch checkpoints (.pth)
├── dataset/                    # Storage for BraTS MRI scans and test patient slices
├── assets/
│   └── style.css               # Medical AI dark theme stylesheet
│
├── test_verification.py        # Automated test suite verifying all 6 modules
├── requirements.txt            # Python dependencies
└── README.md                   # Complete documentation and execution guide
```

---

## ⚡ Quick Start & Launch Instructions

### 1. Prerequisites
- Python 3.10+ (tested and verified on Python 3.11, 3.12, 3.13, 3.14)
- (Optional for GPU) NVIDIA GPU with CUDA drivers and `nvcc` installed
- (Optional for Spark) Java JRE/JDK 8, 11, or 17 and `pyspark`

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Launch the Application
Run the application using Python's module launcher to guarantee correct environment path resolution:
```powershell
python -m streamlit run app.py
```
The web dashboard will open in your default browser at `http://localhost:8501`.

---

## 🧭 Navigation & Design Refinement

- **Single Sidebar Navigation**: Streamlit's default multi-page navigation is cleanly suppressed via `.streamlit/config.toml` and `assets/style.css`.
- **No Blank Pages**: Every section is routed through `app.py`, with top-level execution guards in each page module for standalone testing.
- **Medical AI Dark Aesthetic**: Navy and charcoal background (`#0b0f19`), purple (`#8b5cf6`) and cyan/blue (`#3b82f6`) accents, rounded cards, live system diagnostics, and real metrics.

---

## 🔬 Demonstration Pillars & Subject Breakdown

### 1. Segmentation Demo
- **File Upload**: Accepts PNG, JPG, JPEG, and NPY files. Also includes a built-in synthetic BraTS FLAIR slice for immediate testing without external files.
- **Preprocessing**: Clinical resizing (128×128, 256×256, 512×512) and intensity normalization (Min-Max or Z-Score).
- **Inference Engine**: Reuses the central `ml.predict` module. If weights (`models/unet_brain_mri.pth`) are not present, explicitly alerts the user with training instructions rather than generating fake tumor masks.
- **Quantitative Metrics**: Calculates true Dice Similarity Coefficient (DSC) and Intersection over Union (IoU) only when paired with a ground-truth mask.

### 2. Machine Learning (ML)
- **BraTS Dataset Overview**: Explains the 4 MRI modalities (FLAIR, T1, T1ce, T2) and 3 sub-regions (Enhancing Tumor, Edema, Necrotic Core).
- **U-Net Architecture**: Explains the contracting encoder, spatial bottleneck, skip connections (which resolve spatial context loss), and expanding decoder.
- **Loss Function**: Mathematical rationale for Combined $\text{BCE} + \text{Dice Loss}$ to overcome extreme lesion-to-brain class imbalance (< 2% tumor voxels).
- **Interactive Training Demo**: Includes an in-app button to train U-Net for 1 epoch on sample brain slices to generate a real baseline checkpoint with live loss logging.

### 3. Parallel Programming (PP)
- **Strict Three-Tier Distinction**:
  - **Tier 1: CPU Sequential** — Single-threaded scalar loop baseline.
  - **Tier 2: CPU SIMD / Vectorized** — NumPy C-extension with AVX vector instructions (CPU parallelism, *not* GPU).
  - **Tier 3: GPU CUDA** — Massively parallel thread grid on GPU Streaming Multiprocessors.
- **Custom CUDA C++ Implementation**: Features `pp/cuda_kernel.cu` for pixel-wise normalization using a 2D block grid (`dim3 block(16, 16)`). Displays source code directly within the UI and provides `pp/cuda_runner.py` for `nvcc` compilation.
- **PCIe Data Transfer Overhead**: Measures Host-to-Device ($T_{\text{H2D}}$), pure Kernel ($T_{\text{Kernel}}$), and Device-to-Host ($T_{\text{D2H}}$) timings separately.
- **Amdahl's Law**: Mathematical formulas explaining theoretical speedup limits.

### 4. Big Data Computing (BDC)
- **Apache Spark / PySpark**: Connects to local Spark clusters via RDD parallelization. Automatically inspects PySpark and Java runtime readiness.
- **Batch Processing**: Compares sequential single-core throughput against distributed multi-partition mapping.
- **Dynamic Visualizations**: Automatically plots batch execution latency and throughput (scans/sec) comparisons when jobs are executed.

---

## ☁️ Google Colab Integration (GPU Acceleration & PySpark)

When demonstrating in Google Colab to access an NVIDIA GPU and Apache Spark:

1. Open a new notebook in Google Colab and set **Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU**.
2. Clone or upload your repository:
   ```python
   !git clone <your-repo-url>
   %cd Brain_MRI_Tumor_Segmentation
   ```
3. Install dependencies:
   ```bash
   !pip install -r requirements.txt
   !apt-get update && apt-get install -y openjdk-11-jdk-headless
   ```
4. Compile the custom CUDA kernel with `nvcc`:
   ```bash
   !nvcc -O3 -shared -Xcompiler -fPIC pp/cuda_kernel.cu -o pp/libcuda_kernel.so
   ```
5. Launch the Streamlit dashboard using localtunnel or ngrok:
   ```bash
   !pip install pyngrok
   !streamlit run app.py & npx localtunnel --port 8501
   ```
6. Alternatively, train U-Net with GPU acceleration from the CLI:
   ```bash
   python ml/train.py --data-dir dataset --epochs 25 --batch-size 8 --lr 0.0001
   ```
