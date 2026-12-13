"""
Visualization utilities for Brain MRI Tumor Segmentation.
Provides tumor overlay generation and styled Matplotlib diagnostic plots.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple


# Dark palette consistent with UI design
BG_COLOR = "#0e131f"
CARD_BG = "#161d2f"
TEXT_COLOR = "#e2e8f0"
ACCENT_PURPLE = "#8b5cf6"
ACCENT_BLUE = "#3b82f6"
ACCENT_CYAN = "#06b6d4"
ACCENT_RED = "#ef4444"
ACCENT_GREEN = "#10b981"
GRID_COLOR = "#2d3748"


def apply_dark_theme(ax, fig=None):
    """Applies medical AI dark theme to Matplotlib axis and figure."""
    if fig is not None:
        fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT_COLOR, which='both')
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, linestyle='--', alpha=0.3, color=GRID_COLOR)



def create_tumor_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    color_rgb: Tuple[int, int, int] = (239, 68, 68)
) -> np.ndarray:
    """
    Creates a translucent colored tumor overlay on an MRI image.
    Safely handles empty tumor masks.
    """

    if image is None or mask is None:
        raise ValueError("Image and mask must not be None.")

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    image = np.asarray(image)
    mask = np.asarray(mask)

    if image.size == 0 or mask.size == 0:
        raise ValueError("Image and mask must not be empty arrays.")

    # Normalize image
    if image.dtype in (np.float32, np.float64):
        img_norm = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    else:
        img_norm = np.clip(image, 0, 255).astype(np.uint8)

    # Convert grayscale to RGB
    if img_norm.ndim == 2:
        base_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
    elif img_norm.ndim == 3:
        base_rgb = img_norm[:, :, :3].copy()
    else:
        raise ValueError(f"Unsupported image dimensions: {img_norm.shape}")

    # Resize mask if necessary
    if mask.ndim > 2:
        mask = np.squeeze(mask)

    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")

    if mask.shape != base_rgb.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.float32),
            (base_rgb.shape[1], base_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    binary_mask = (mask > 0.5).astype(np.uint8)

    # Start with original MRI
    overlay = base_rgb.copy()

    # Only blend if tumor pixels actually exist
    if np.any(binary_mask):
        color_layer = np.zeros_like(base_rgb)
        color_layer[binary_mask == 1] = color_rgb

        overlay[binary_mask == 1] = cv2.addWeighted(
            base_rgb[binary_mask == 1],
            1.0 - alpha,
            color_layer[binary_mask == 1],
            alpha,
            0
        )

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(overlay, contours, -1, color_rgb, 2)

    return overlay


def create_error_comparison_overlay(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    alpha: float = 0.50
) -> np.ndarray:
    """
    Renders diagnostic confusion matrix overlay on MRI slice:
    - Green: True Positive (Overlap agreement)
    - Red: False Positive (Over-segmented region)
    - Amber/Yellow: False Negative (Missed tumor region)
    """
    if image.dtype in (np.float32, np.float64):
        img_norm = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    else:
        img_norm = image.astype(np.uint8)
        
    if img_norm.ndim == 2:
        base_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
    else:
        base_rgb = img_norm[:, :, :3].copy()
        
    p_bin = (pred_mask > 0.5).astype(np.uint8)
    g_bin = (gt_mask > 0.5).astype(np.uint8)
    
    if p_bin.shape[:2] != base_rgb.shape[:2]:
        p_bin = cv2.resize(p_bin, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    if g_bin.shape[:2] != base_rgb.shape[:2]:
        g_bin = cv2.resize(g_bin, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        
    tp = (p_bin == 1) & (g_bin == 1)
    fp = (p_bin == 1) & (g_bin == 0)
    fn = (p_bin == 0) & (g_bin == 1)
    
    overlay = base_rgb.copy()
    if np.any(tp):
        color_tp = np.full_like(base_rgb[tp], [16, 185, 129])
        overlay[tp] = cv2.addWeighted(base_rgb[tp], 1.0 - alpha, color_tp, alpha, 0)
    if np.any(fp):
        color_fp = np.full_like(base_rgb[fp], [239, 68, 68])
        overlay[fp] = cv2.addWeighted(base_rgb[fp], 1.0 - alpha, color_fp, alpha, 0)
    if np.any(fn):
        color_fn = np.full_like(base_rgb[fn], [245, 158, 11])
        overlay[fn] = cv2.addWeighted(base_rgb[fn], 1.0 - alpha, color_fn, alpha, 0)
        
    return overlay


def plot_loss_curves(
    epochs: List[int],
    train_losses: List[float],
    val_losses: List[float]
) -> plt.Figure:
    """Plots training and validation loss curves with a dark medical theme."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    apply_dark_theme(ax, fig)
    
    ax.plot(epochs, train_losses, color=ACCENT_BLUE, linewidth=2.2, label='Training Loss', marker='o', markersize=4)
    ax.plot(epochs, val_losses, color=ACCENT_PURPLE, linewidth=2.2, label='Validation Loss', marker='s', markersize=4)
    
    ax.set_title("U-Net Convergence (Combined BCE + Dice Loss)", fontsize=12, pad=10, fontweight='bold')
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    legend = ax.legend(facecolor=CARD_BG, edgecolor=GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)
        
    fig.tight_layout()
    return fig


def plot_execution_benchmark(
    cpu_time_ms: float,
    gpu_time_ms: Optional[float] = None,
    task_name: str = "Execution Time"
) -> plt.Figure:
    """Plots execution time comparison between CPU and GPU for U-Net forward pass."""
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=120)
    apply_dark_theme(ax, fig)
    
    labels = ['CPU']
    times = [cpu_time_ms]
    colors = [ACCENT_BLUE]
    
    if gpu_time_ms is not None:
        labels.append('GPU (CUDA)')
        times.append(gpu_time_ms)
        colors.append(ACCENT_PURPLE)
        
    bars = ax.bar(labels, times, color=colors, width=0.45, edgecolor='#374151', linewidth=1.2)
    
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f} ms",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    color=TEXT_COLOR, fontweight='bold', fontsize=9)
                    
    ax.set_title(f"Hardware Benchmark: {task_name}", fontsize=11, pad=12, fontweight='bold')
    ax.set_ylabel("Time (milliseconds)", fontsize=10)
    ax.set_ylim(0, max(times) * 1.25)
    
    fig.tight_layout()
    return fig


def plot_three_tier_normalization(
    cpu_seq_ms: float,
    cpu_simd_ms: float,
    gpu_total_ms: Optional[float] = None,
    gpu_kernel_ms: Optional[float] = None
) -> plt.Figure:
    """
    Plots the three distinct computation tiers for pixel-wise normalization:
    1. CPU Sequential (Single-Core scalar baseline)
    2. CPU SIMD Vectorized (NumPy C-extension vector operations)
    3. GPU CUDA (Parallel thread grid computation)
    """
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    apply_dark_theme(ax, fig)
    
    labels = ['CPU Sequential', 'CPU SIMD']
    times = [cpu_seq_ms, cpu_simd_ms]
    colors = [ACCENT_BLUE, ACCENT_CYAN]
    
    if gpu_total_ms is not None:
        labels.append('GPU CUDA (Total)')
        times.append(gpu_total_ms)
        colors.append(ACCENT_PURPLE)
        
    if gpu_kernel_ms is not None and gpu_kernel_ms != gpu_total_ms:
        labels.append('GPU CUDA (Pure Kernel)')
        times.append(gpu_kernel_ms)
        colors.append(ACCENT_GREEN)
        
    bars = ax.bar(labels, times, color=colors, width=0.45, edgecolor='#374151', linewidth=1.2)
    
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f} ms",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    color=TEXT_COLOR, fontweight='bold', fontsize=8.5)
                    
    ax.set_title("Pixel Normalization: Three-Tier Hardware Latency", fontsize=11, pad=12, fontweight='bold')
    ax.set_ylabel("Latency (milliseconds, log scale)", fontsize=9.5)
    ax.set_yscale('log')
    ax.set_ylim(min(times) * 0.4, max(times) * 3.5)
    
    fig.tight_layout()
    return fig


def plot_gpu_transfer_overhead(
    h2d_ms: float,
    kernel_ms: float,
    d2h_ms: float
) -> plt.Figure:
    """Plots the breakdown of GPU latency into Host-to-Device transfer, Kernel, and Device-to-Host transfer."""
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=120)
    apply_dark_theme(ax, fig)
    
    stages = ['H2D (PCIe Transfer)', 'GPU Kernel (Computation)', 'D2H (PCIe Transfer)']
    latencies = [h2d_ms, kernel_ms, d2h_ms]
    colors = ['#f59e0b', ACCENT_GREEN, '#3b82f6']
    
    bars = ax.barh(stages, latencies, color=colors, height=0.45, edgecolor='#374151')
    
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.4f} ms",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0),
                    textcoords="offset points",
                    ha='left', va='center',
                    color=TEXT_COLOR, fontweight='bold', fontsize=8.5)
                    
    ax.set_title("GPU PCIe Data-Transfer Overhead vs Pure Kernel Computation", fontsize=10.5, pad=10, fontweight='bold')
    ax.set_xlabel("Time (milliseconds)", fontsize=9.5)
    ax.set_xlim(0, max(latencies) * 1.35)
    
    fig.tight_layout()
    return fig


def plot_spark_scalability(
    file_counts: List[int],
    seq_times: List[float],
    spark_times: List[float]
) -> plt.Figure:
    """Plots scalability comparing sequential processing vs distributed Spark pipeline."""
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=120)
    apply_dark_theme(ax, fig)
    
    ax.plot(file_counts, seq_times, color=ACCENT_BLUE, marker='o', linewidth=2, label='Sequential (Single Core)')
    ax.plot(file_counts, spark_times, color=ACCENT_PURPLE, marker='^', linewidth=2, label='Apache Spark (Distributed)')
    
    ax.set_title("Dataset Scalability: Batch Preprocessing Latency", fontsize=11, pad=10, fontweight='bold')
    ax.set_xlabel("Number of MRI Scans Processed", fontsize=10)
    ax.set_ylabel("Processing Time (seconds)", fontsize=10)
    
    legend = ax.legend(facecolor=CARD_BG, edgecolor=GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)
        
    fig.tight_layout()
    return fig


def plot_spark_batch_comparison(
    seq_time_sec: float,
    spark_time_sec: Optional[float],
    seq_throughput: float,
    spark_throughput: Optional[float] = None
) -> Tuple[plt.Figure, plt.Figure]:
    """
    Plots two charts for Big Data Computing evaluation:
    1. Execution Latency (Sequential vs Spark)
    2. Processing Throughput (Files / Second)
    """
    # 1. Latency Figure
    fig_lat, ax_lat = plt.subplots(figsize=(5.5, 3.4), dpi=120)
    apply_dark_theme(ax_lat, fig_lat)
    
    labels = ['Sequential']
    times = [seq_time_sec]
    colors = [ACCENT_BLUE]
    
    if spark_time_sec is not None:
        labels.append('Apache Spark')
        times.append(spark_time_sec)
        colors.append(ACCENT_PURPLE)
        
    bars1 = ax_lat.bar(labels, times, color=colors, width=0.45, edgecolor='#374151')
    for bar in bars1:
        h = bar.get_height()
        ax_lat.annotate(f"{h:.3f} s",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha='center', va='bottom', color=TEXT_COLOR, fontweight='bold', fontsize=8.5)
    ax_lat.set_title("Batch Execution Latency", fontsize=10.5, pad=10, fontweight='bold')
    ax_lat.set_ylabel("Total Time (seconds)", fontsize=9.5)
    ax_lat.set_ylim(0, max(times) * 1.25)
    fig_lat.tight_layout()
    
    # 2. Throughput Figure
    fig_tp, ax_tp = plt.subplots(figsize=(5.5, 3.4), dpi=120)
    apply_dark_theme(ax_tp, fig_tp)
    
    tp_labels = ['Sequential']
    tp_vals = [seq_throughput]
    tp_colors = [ACCENT_BLUE]
    
    if spark_throughput is not None:
        tp_labels.append('Apache Spark')
        tp_vals.append(spark_throughput)
        tp_colors.append(ACCENT_PURPLE)
        
    bars2 = ax_tp.bar(tp_labels, tp_vals, color=tp_colors, width=0.45, edgecolor='#374151')
    for bar in bars2:
        h = bar.get_height()
        ax_tp.annotate(f"{h:.1f} scans/s",
                       xy=(bar.get_x() + bar.get_width() / 2, h),
                       xytext=(0, 4), textcoords="offset points",
                       ha='center', va='bottom', color=TEXT_COLOR, fontweight='bold', fontsize=8.5)
    ax_tp.set_title("Batch Throughput (Files / Sec)", fontsize=10.5, pad=10, fontweight='bold')
    ax_tp.set_ylabel("Throughput (scans/second)", fontsize=9.5)
    ax_tp.set_ylim(0, max(tp_vals) * 1.25)
    fig_tp.tight_layout()
    
    return fig_lat, fig_tp


def plot_pixel_intensity_histogram(raw_img: np.ndarray, norm_img: np.ndarray, norm_method: str = "minmax") -> plt.Figure:
    """Plots pixel intensity distribution before and after preprocessing normalization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2), dpi=120)
    apply_dark_theme(ax1, fig)
    apply_dark_theme(ax2)

    raw_vals = raw_img.flatten()
    norm_vals = norm_img.flatten()

    ax1.hist(raw_vals, bins=50, color=ACCENT_BLUE, alpha=0.85, edgecolor='#1e293b')
    ax1.set_title("Original Intensity Histogram", fontsize=10, pad=8, fontweight='bold')
    ax1.set_xlabel("Voxel Intensity", fontsize=9)
    ax1.set_ylabel("Pixel Frequency", fontsize=9)

    title_desc = f"Preprocessed [{norm_method.upper()}] Distribution"
    ax2.hist(norm_vals, bins=50, color=ACCENT_PURPLE, alpha=0.85, edgecolor='#1e293b')
    ax2.set_title(title_desc, fontsize=10, pad=8, fontweight='bold')
    ax2.set_xlabel("Normalized Value", fontsize=9)
    ax2.set_ylabel("Pixel Frequency", fontsize=9)

    fig.tight_layout()
    return fig


def plot_inference_comparison_bars(
    cpu_time_ms: float,
    gpu_time_ms: Optional[float] = None
) -> Tuple[plt.Figure, plt.Figure]:
    """Plots Latency (ms) and Throughput (FPS) for CPU vs GPU U-Net inference."""
    # Latency Plot
    fig_lat, ax_lat = plt.subplots(figsize=(5.2, 3.3), dpi=120)
    apply_dark_theme(ax_lat, fig_lat)
    
    labels = ['CPU']
    times = [cpu_time_ms]
    colors = [ACCENT_BLUE]
    
    if gpu_time_ms is not None:
        labels.append('GPU (CUDA)')
        times.append(gpu_time_ms)
        colors.append(ACCENT_PURPLE)
        
    bars1 = ax_lat.bar(labels, times, color=colors, width=0.45, edgecolor='#374151')
    for bar in bars1:
        h = bar.get_height()
        ax_lat.annotate(f"{h:.2f} ms", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 4), textcoords="offset points", ha='center', va='bottom',
                        color=TEXT_COLOR, fontweight='bold', fontsize=8.5)
    ax_lat.set_title("CPU vs NVIDIA CUDA GPU U-Net Inference Latency", fontsize=10, pad=10, fontweight='bold')
    ax_lat.set_ylabel("Time (milliseconds)", fontsize=9)
    ax_lat.set_ylim(0, max(times) * 1.25)
    fig_lat.tight_layout()

    # Throughput Plot (FPS = 1000 / ms)
    fig_tp, ax_tp = plt.subplots(figsize=(5.2, 3.3), dpi=120)
    apply_dark_theme(ax_tp, fig_tp)
    
    cpu_fps = 1000.0 / max(cpu_time_ms, 1e-6)
    tp_labels = ['CPU']
    fps_vals = [cpu_fps]
    tp_colors = [ACCENT_BLUE]
    
    if gpu_time_ms is not None:
        gpu_fps = 1000.0 / max(gpu_time_ms, 1e-6)
        tp_labels.append('GPU (CUDA)')
        fps_vals.append(gpu_fps)
        tp_colors.append(ACCENT_PURPLE)

    bars2 = ax_tp.bar(tp_labels, fps_vals, color=tp_colors, width=0.45, edgecolor='#374151')
    for bar in bars2:
        h = bar.get_height()
        ax_tp.annotate(f"{h:.1f} FPS", xy=(bar.get_x() + bar.get_width()/2, h),
                       xytext=(0, 4), textcoords="offset points", ha='center', va='bottom',
                       color=TEXT_COLOR, fontweight='bold', fontsize=8.5)
    ax_tp.set_title("Inference Throughput (Higher is Better)", fontsize=10, pad=10, fontweight='bold')
    ax_tp.set_ylabel("Frames Per Second (FPS)", fontsize=9)
    ax_tp.set_ylim(0, max(fps_vals) * 1.25)
    fig_tp.tight_layout()

    return fig_lat, fig_tp


def plot_colab_grouped_bars(
    labels: List[str],
    series_dict: dict,
    title: str,
    ylabel: str,
    colors: Optional[List[str]] = None,
    log_scale: bool = False,
    value_fmt: str = "{:.3f}"
) -> plt.Figure:
    """Renders a dark-theme grouped bar chart for recorded Colab PP CSV results."""
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=120)
    apply_dark_theme(ax, fig)

    palette = colors or [ACCENT_BLUE, ACCENT_PURPLE, ACCENT_CYAN, ACCENT_GREEN]
    x = np.arange(len(labels))
    n_series = len(series_dict)
    width = 0.72 / max(n_series, 1)

    all_vals = []
    for idx, (name, vals) in enumerate(series_dict.items()):
        offset = (idx - (n_series - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=name,
            color=palette[idx % len(palette)],
            edgecolor="#374151",
            linewidth=1.0
        )
        for bar in bars:
            h = bar.get_height()
            all_vals.append(h)
            ax.annotate(
                value_fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=7.5,
                fontweight="bold"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title, fontsize=10.5, pad=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9.5)
    if log_scale and all_vals and min(v for v in all_vals if v > 0) > 0:
        ax.set_yscale("log")
        ax.set_ylim(min(v for v in all_vals if v > 0) * 0.4, max(all_vals) * 2.8)
    elif all_vals:
        ax.set_ylim(0, max(all_vals) * 1.25)

    legend = ax.legend(facecolor=CARD_BG, edgecolor=GRID_COLOR, fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)
    fig.tight_layout()
    return fig


def plot_colab_speedup_overview(df_consolidated) -> plt.Figure:
    """Plots horizontal speedup comparison across all 15 consolidated Colab PP records."""
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=120)
    apply_dark_theme(ax, fig)

    labels = [
        f"{row['Experiment Category']} ({row['Workload Parameter']})"
        for _, row in df_consolidated.iterrows()
    ]
    speedups = df_consolidated["Computed Speedup Factor (x)"].tolist()
    colors = []
    for cat in df_consolidated["Experiment Category"]:
        if "SIMD" in cat:
            colors.append(ACCENT_CYAN)
        elif "OpenMP" in cat:
            colors.append(ACCENT_BLUE)
        elif "CUDA" in cat:
            colors.append(ACCENT_PURPLE)
        elif "Kernel-Only" in cat:
            colors.append(ACCENT_GREEN)
        else:
            colors.append("#f59e0b")

    y = np.arange(len(labels))
    bars = ax.barh(y, speedups, color=colors, height=0.62, edgecolor="#374151")
    ax.axvline(1.0, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.7)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.2f}x",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=TEXT_COLOR,
            fontsize=8.0,
            fontweight="bold"
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_title("Indicative Cross-Paradigm Speedup Overview (Google Colab Intel Xeon + Tesla T4)", fontsize=10.5, pad=10, fontweight="bold")
    ax.set_xlabel("Computed Speedup Factor (x) [>1.0x = Faster than Baseline]", fontsize=9.5)
    ax.set_xlim(0, max(speedups) * 1.18)
    fig.tight_layout()
    return fig

