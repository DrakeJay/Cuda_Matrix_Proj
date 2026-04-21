"""
generate_figures.py
─────────────────────────────────────────────────────────────
Generates all 5 figures for the CUDA Matrix Multiplication report.

Usage:
    python generate_figures.py

Output:
    figures/01_thread_mapping.png
    figures/02_memory_heatmap.png
    figures/03_speedup_chart.png
    figures/04_tile_comparison.png
    figures/05_pcie_overhead.png

HOW TO USE YOUR OWN DATA:
    Scroll down to the "YOUR DATA HERE" section and replace
    the placeholder values with your actual benchmark results.
    Then re-run the script.
─────────────────────────────────────────────────────────────
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (works without a display)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# ═══════════════════════════════════════════════════════════════
#                        YOUR DATA HERE
#
#  Replace these placeholder values with your actual measurements
#  from running ./matmul_bench
#
#  The values below are ESTIMATES for a Tesla K80 (Kepler, sm_37).
#  Your real numbers may differ — run the benchmark and swap them in!
# ═══════════════════════════════════════════════════════════════

MATRIX_SIZES = [256, 512, 1024, 2048, 4096]

# Execution times in milliseconds (from Table 1 of benchmark output)
# NOTE: K80 is ~6–8× slower than modern GPUs (RTX 3080/4090).
# Serial times depend on your CPU, not the GPU.
SERIAL_TIME_MS   = [25.0,  200.0,  1600.0,  13000.0,  105000.0]
NAIVE_TIME_MS    = [0.5,   3.2,    22.0,    160.0,    1200.0]
TILED_TIME_MS    = [0.3,   1.5,    8.0,     52.0,     380.0]
CUBLAS_TIME_MS   = [0.15,  0.6,    3.5,     22.0,     155.0]   # Optional — set to None to hide

# Tile size comparison at N=2048 (from Table 2 of benchmark output)
TILE_COMPARISON_N = 2048
TILE_8_TIME_MS   = 85.0
TILE_16_TIME_MS  = 52.0
TILE_32_TIME_MS  = 58.0

# PCIe transfer times in ms (from Table 3 of benchmark output)
# K80 uses PCIe Gen3 x16 (~12 GB/s effective)
PCIE_TRANSFER_MS = [0.06, 0.25, 1.0, 4.0, 16.0]

# GPU info (for annotation)
GPU_NAME = "NVIDIA Tesla K80"
GPU_PEAK_TFLOPS = 4.37        # Single-GPU FP32 peak (K80 has 2 GPUs on one card)


# ═══════════════════════════════════════════════════════════════
#                      STYLE CONFIGURATION
# ═══════════════════════════════════════════════════════════════

BLUE       = "#1F4E79"
MED_BLUE   = "#2E75B6"
LIGHT_BLUE = "#D6E4F0"
ACCENT     = "#E67E22"
GREEN      = "#27AE60"
RED        = "#E74C3C"
GRAY       = "#333333"
PURPLE     = "#8E44AD"
SLATE      = "#95A5A6"

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'savefig.facecolor': 'white',
})

# Output directory
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
#              HELPER: Compute GFLOPS from time
# ═══════════════════════════════════════════════════════════════

def compute_gflops(N, time_ms):
    """Effective GFLOPS = (2 * N^3) / (time_seconds * 1e9)"""
    if time_ms <= 0:
        return 0
    flops = 2.0 * N ** 3
    seconds = time_ms / 1000.0
    return flops / (seconds * 1e9)


# ═══════════════════════════════════════════════════════════════
# FIGURE 1: Thread-to-Element Mapping (Naive vs. Tiled)
#
# Shows how the naive kernel maps one thread per element with
# no cooperation, while the tiled kernel groups threads into
# blocks that share data.
# ═══════════════════════════════════════════════════════════════

def make_thread_mapping():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.suptitle("Thread-to-Element Mapping: Naive vs. Tiled Kernel",
                 fontsize=16, fontweight='bold', color=BLUE, y=0.98)

    n = 8  # Small matrix for visualization

    # ── Left: Naive kernel ──
    # Every cell is a unique color = every thread works alone
    ax1.set_title("Naive Kernel", fontsize=13, fontweight='bold', color=GRAY, pad=10)
    for i in range(n):
        for j in range(n):
            color = plt.cm.tab20((i * n + j) % 20)
            rect = plt.Rectangle((j, n - 1 - i), 1, 1,
                                 facecolor=color, edgecolor='white', linewidth=1.5)
            ax1.add_patch(rect)
            ax1.text(j + 0.5, n - 1 - i + 0.5, f"T{i},{j}",
                     ha='center', va='center', fontsize=6,
                     color='white', fontweight='bold')

    ax1.set_xlim(0, n)
    ax1.set_ylim(0, n)
    ax1.set_aspect('equal')
    ax1.set_xlabel("Matrix C columns \u2192", fontsize=10)
    ax1.set_ylabel("\u2190 Matrix C rows", fontsize=10)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.text(n / 2, -0.7,
             "Each thread computes ONE element\nAll reads from slow global memory",
             ha='center', fontsize=9, color=RED, style='italic')

    # ── Right: Tiled kernel ──
    # Same-colored cells = threads in the same block that cooperate
    ax2.set_title("Tiled Kernel", fontsize=13, fontweight='bold', color=GRAY, pad=10)
    tile_size = 4
    tile_colors = [MED_BLUE, ACCENT, GREEN, PURPLE]

    for bi in range(n // tile_size):
        for bj in range(n // tile_size):
            tc = tile_colors[bi * 2 + bj]
            for i in range(tile_size):
                for j in range(tile_size):
                    gi = bi * tile_size + i
                    gj = bj * tile_size + j
                    rect = plt.Rectangle((gj, n - 1 - gi), 1, 1,
                                         facecolor=tc, edgecolor='white',
                                         linewidth=1.5, alpha=0.75)
                    ax2.add_patch(rect)
                    ax2.text(gj + 0.5, n - 1 - gi + 0.5, f"T{i},{j}",
                             ha='center', va='center', fontsize=6,
                             color='white', fontweight='bold')

            # Block border
            rect = plt.Rectangle((bj * tile_size, n - (bi + 1) * tile_size),
                                 tile_size, tile_size,
                                 facecolor='none', edgecolor='black', linewidth=2.5)
            ax2.add_patch(rect)
            ax2.text(bj * tile_size + tile_size / 2,
                     n - bi * tile_size + 0.2,
                     f"Block({bi},{bj})",
                     ha='center', va='bottom', fontsize=7,
                     fontweight='bold', color=tc)

    ax2.set_xlim(0, n)
    ax2.set_ylim(0, n)
    ax2.set_aspect('equal')
    ax2.set_xlabel("Matrix C columns \u2192", fontsize=10)
    ax2.set_ylabel("\u2190 Matrix C rows", fontsize=10)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.text(n / 2, -0.7,
             "Threads in a block share tiles in shared memory\n"
             "Global reads reduced by factor of TILE_SIZE",
             ha='center', fontsize=9, color=GREEN, style='italic')

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    path = os.path.join(OUT_DIR, "01_thread_mapping.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [1/5] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 2: Memory Access Heatmap (Naive vs. Tiled)
#
# Each cell shows how many times that element of matrix A is
# read from global memory. Naive = N times. Tiled = N/T times.
# The color difference makes the waste visceral.
# ═══════════════════════════════════════════════════════════════

def make_memory_heatmap():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Global Memory Reads per Element: Naive vs. Tiled",
                 fontsize=16, fontweight='bold', color=BLUE, y=0.98)

    n = 8   # Visualization matrix size
    T = 4   # Tile size for demo

    # ── Left: Naive — every element read N times ──
    naive_reads = np.full((n, n), n, dtype=float)
    im1 = ax1.imshow(naive_reads, cmap='YlOrRd', vmin=0, vmax=n, aspect='equal')
    ax1.set_title(f"Naive: Each element read {n}\u00D7 from global memory",
                  fontsize=11, fontweight='bold', color=RED, pad=8)
    for i in range(n):
        for j in range(n):
            ax1.text(j, i, str(n), ha='center', va='center',
                     fontsize=10, fontweight='bold', color='white')
    ax1.set_xlabel("Column index k \u2192", fontsize=10)
    ax1.set_ylabel("\u2190 Row index i", fontsize=10)
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    fig.colorbar(im1, ax=ax1, label="Global memory reads", shrink=0.8)

    # ── Right: Tiled — each element read N/T times ──
    tiled_reads = np.full((n, n), n // T, dtype=float)
    im2 = ax2.imshow(tiled_reads, cmap='YlGn', vmin=0, vmax=n, aspect='equal')
    ax2.set_title(f"Tiled (T={T}): Each element read only {n // T}\u00D7",
                  fontsize=11, fontweight='bold', color=GREEN, pad=8)
    for i in range(n):
        for j in range(n):
            ax2.text(j, i, str(n // T), ha='center', va='center',
                     fontsize=10, fontweight='bold', color='white')
    ax2.set_xlabel("Column index k \u2192", fontsize=10)
    ax2.set_ylabel("\u2190 Row index i", fontsize=10)
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    fig.colorbar(im2, ax=ax2, label="Global memory reads", shrink=0.8)

    fig.text(0.5, 0.01,
             f"With tile size T={T}, global memory traffic drops {T}\u00D7 "
             f"\u2014 from {n}N\u00B2 to {n // T}N\u00B2 total reads for matrix A alone",
             ha='center', fontsize=10, color=BLUE, style='italic')

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    path = os.path.join(OUT_DIR, "02_memory_heatmap.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [2/5] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 3: Speedup vs. Matrix Size (line chart)
#
# Shows how speedup scales with problem size. The gap between
# naive and tiled grows because larger matrices benefit more
# from reduced memory traffic.
# ═══════════════════════════════════════════════════════════════

def make_speedup_chart():
    sizes = MATRIX_SIZES
    labels = [str(s) for s in sizes]

    # Compute speedups from your timing data
    naive_speedup = [s / n for s, n in zip(SERIAL_TIME_MS, NAIVE_TIME_MS)]
    tiled_speedup = [s / t for s, t in zip(SERIAL_TIME_MS, TILED_TIME_MS)]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = range(len(sizes))
    ax.plot(x, naive_speedup, 'o-', color=ACCENT, linewidth=2.5,
            markersize=8, label='Naive CUDA', zorder=5)
    ax.plot(x, tiled_speedup, 's-', color=GREEN, linewidth=2.5,
            markersize=8, label='Tiled CUDA (T=16)', zorder=5)

    # Optional: cuBLAS reference line
    if CUBLAS_TIME_MS is not None:
        cublas_speedup = [s / c for s, c in zip(SERIAL_TIME_MS, CUBLAS_TIME_MS)]
        ax.plot(x, cublas_speedup, 'D--', color=MED_BLUE, linewidth=2,
                markersize=7, label='cuBLAS (reference)', alpha=0.7, zorder=4)

    # Annotate peak tiled speedup
    peak_idx = len(sizes) - 1
    peak_val = tiled_speedup[peak_idx]
    ax.annotate(f'{peak_val:.0f}\u00D7',
                xy=(peak_idx, peak_val),
                xytext=(peak_idx - 0.7, peak_val * 1.15),
                fontsize=11, fontweight='bold', color=GREEN,
                arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.5))

    # Shaded regions showing the benefit of each optimization
    ax.fill_between(x, naive_speedup, alpha=0.1, color=ACCENT)
    ax.fill_between(x, naive_speedup, tiled_speedup, alpha=0.1, color=GREEN)

    # Label the shared memory benefit zone
    mid = len(sizes) // 2 + 1
    mid_y = (naive_speedup[mid] + tiled_speedup[mid]) / 2
    ax.annotate("Shared memory\nbenefit", xy=(mid, mid_y),
                fontsize=9, color=GREEN, ha='center',
                style='italic', fontweight='bold')

    # Label overhead zone
    ax.text(0.5, naive_speedup[0] * 0.4,
            "Launch overhead\ndominates here",
            fontsize=8, color='gray', ha='center', style='italic')

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Matrix Size (N\u00D7N)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Speedup over Serial Baseline (\u00D7)", fontsize=12, fontweight='bold')
    ax.set_title("Speedup vs. Matrix Size", fontsize=15, fontweight='bold', color=BLUE)
    ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "03_speedup_chart.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [3/5] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 4: Tile Size Comparison (bar chart)
#
# Side-by-side: execution time and GFLOPS for T=8, 16, 32.
# Shows why 16×16 is the sweet spot — 8 is too small (low reuse),
# 32 is too big (reduced occupancy).
# ═══════════════════════════════════════════════════════════════

def make_tile_comparison():
    N = TILE_COMPARISON_N
    tile_labels = ["8\u00D78", "16\u00D716", "32\u00D732"]
    times = [TILE_8_TIME_MS, TILE_16_TIME_MS, TILE_32_TIME_MS]
    gflops = [compute_gflops(N, t) for t in times]

    # Find the winner
    best_idx = times.index(min(times))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(f"Effect of Tile Size on Performance (N = {N})",
                 fontsize=15, fontweight='bold', color=BLUE, y=0.98)

    colors = [ACCENT, GREEN, MED_BLUE]

    # ── Left: Execution time ──
    bars1 = ax1.bar(tile_labels, times, color=colors,
                    width=0.5, edgecolor='white', linewidth=2)
    ax1.set_ylabel("Kernel Time (ms)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Tile Size", fontsize=11, fontweight='bold')
    ax1.set_title("Execution Time", fontsize=12, fontweight='bold', color=GRAY)

    for bar, val in zip(bars1, times):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(times) * 0.03,
                 f"{val:.1f} ms", ha='center', fontsize=11,
                 fontweight='bold', color=GRAY)

    ax1.set_ylim(0, max(times) * 1.35)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    # Star on the winner
    ax1.annotate("\u2605 Sweet spot",
                 xy=(best_idx, times[best_idx]),
                 xytext=(best_idx + 0.6, max(times) * 0.85),
                 fontsize=11, fontweight='bold', color=GREEN,
                 arrowprops=dict(arrowstyle='->', color=GREEN, lw=2))

    # ── Right: GFLOPS throughput ──
    bars2 = ax2.bar(tile_labels, gflops, color=colors,
                    width=0.5, edgecolor='white', linewidth=2)
    ax2.set_ylabel("Effective GFLOPS", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Tile Size", fontsize=11, fontweight='bold')
    ax2.set_title("Throughput", fontsize=12, fontweight='bold', color=GRAY)

    for bar, val in zip(bars2, gflops):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(gflops) * 0.03,
                 f"{val:.0f}", ha='center', fontsize=11,
                 fontweight='bold', color=GRAY)

    ax2.set_ylim(0, max(gflops) * 1.3)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    fig.text(0.5, 0.01,
             "8\u00D78: Too small \u2192 low reuse, high overhead  |  "
             "16\u00D716: Optimal balance  |  "
             "32\u00D732: More reuse but reduced occupancy",
             ha='center', fontsize=9, color=GRAY, style='italic')

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    path = os.path.join(OUT_DIR, "04_tile_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [4/5] {path}")


# ═══════════════════════════════════════════════════════════════
# FIGURE 5: PCIe Transfer Overhead (stacked bar chart)
#
# Shows kernel compute time vs. data transfer time side by side.
# For fast tiled kernels on large matrices, transfer can approach
# 40%+ of total wall time — the "loading dock" problem.
# ═══════════════════════════════════════════════════════════════

def make_pcie_chart():
    sizes = MATRIX_SIZES
    labels = [str(s) for s in sizes]

    x = np.arange(len(sizes))
    width = 0.3

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Naive bars (kernel + transfer stacked)
    ax.bar(x - width / 2, NAIVE_TIME_MS, width,
           label='Naive kernel', color=ACCENT,
           edgecolor='white', linewidth=1.5)
    ax.bar(x - width / 2, PCIE_TRANSFER_MS, width,
           bottom=NAIVE_TIME_MS, color=SLATE,
           edgecolor='white', linewidth=1.5, hatch='///')

    # Tiled bars (kernel + transfer stacked)
    ax.bar(x + width / 2, TILED_TIME_MS, width,
           label='Tiled kernel', color=GREEN,
           edgecolor='white', linewidth=1.5)
    ax.bar(x + width / 2, PCIE_TRANSFER_MS, width,
           bottom=TILED_TIME_MS, color=SLATE,
           edgecolor='white', linewidth=1.5, hatch='///')

    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Matrix Size (N\u00D7N)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Time (ms, log scale)", fontsize=12, fontweight='bold')
    ax.set_title("Kernel Time vs. PCIe Transfer Overhead",
                 fontsize=15, fontweight='bold', color=BLUE)

    # Custom legend
    legend_elements = [
        mpatches.Patch(facecolor=ACCENT, edgecolor='white', label='Naive kernel'),
        mpatches.Patch(facecolor=GREEN, edgecolor='white', label='Tiled kernel'),
        mpatches.Patch(facecolor=SLATE, edgecolor='white', hatch='///',
                       label='PCIe H\u2194D transfer'),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc='upper left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # Annotate the largest size where transfer is most significant
    last = len(sizes) - 1
    transfer_pct = PCIE_TRANSFER_MS[last] / (TILED_TIME_MS[last] + PCIE_TRANSFER_MS[last]) * 100
    ax.annotate(f"At N={sizes[last]}, transfer \u2248 {transfer_pct:.0f}% of\ntiled total time!",
                xy=(last + width / 2, PCIE_TRANSFER_MS[last] + TILED_TIME_MS[last]),
                xytext=(last - 1.5, (PCIE_TRANSFER_MS[last] + TILED_TIME_MS[last]) * 3),
                fontsize=10, fontweight='bold', color=RED,
                arrowprops=dict(arrowstyle='->', color=RED, lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FDEDEC',
                          edgecolor=RED, alpha=0.9))

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "05_pcie_overhead.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [5/5] {path}")


# ═══════════════════════════════════════════════════════════════
#                          RUN ALL
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Generating figures for {GPU_NAME}...")
    print(f"Output directory: {OUT_DIR}/\n")

    make_thread_mapping()
    make_memory_heatmap()
    make_speedup_chart()
    make_tile_comparison()
    make_pcie_chart()

    print(f"\nAll 5 figures saved to {OUT_DIR}/")
    print("Embed these in your report's [fill] image placeholders.")
