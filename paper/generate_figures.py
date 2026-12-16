"""Generate publication-quality vector PDF figures for the HSTA arXiv paper.

All plotted numeric series reproduce verified measurements from RTX 6000 Ada (sm_89)
benchmarks and Qwen3.5-0.8B 16K operator evaluations without extrapolation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

# Colorblind-safe palette (Okabe-Ito inspired)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_SLATE = "#4D5B6A"


def draw_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, body, fc="#F5F8FB", ec=C_BLUE, lw=1.3, title_color="#0E2A47"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top",
                fontsize=8.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top",
                fontsize=7.3, color="#222222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, label=None, dy=1.2, rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.35,head_length=0.55",
                color="#374151", lw=1.2,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="center",
                    fontsize=7.1, color="#374151",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88))

    # Top memory store
    box(2, 29, 25, 11, "1. Balanced Centroid Tree",
        "Build once per context & KV head\n"
        "Splits: keys | qmean | qcov\n"
        "Contiguous leaf-order KV + var_k, P, W",
        fc="#EEF4FA", ec=C_SLATE)

    box(33, 29, 27, 11, "PackedTreeMeta (HBM/RAM)",
        "Upper & leaf summaries (< 1.7% of N)\n"
        "mean_k, mean_v, log(n_A), radius r_A\n"
        "Fix A: var_k  |  Fix B: P_A, W_A, rho_A",
        fc="#F2F7F4", ec=C_GREEN, title_color="#0B4F3A")

    box(66, 29, 32, 11, "Stage 1.5: LeafStore & PageTable",
        "ResidentLeafStore (zero-copy HBM view)\n"
        "TieredLeafStore (LRU cache + NVMe fetch)\n"
        "deduplicate_leaves -> unique IDs & CSR",
        fc="#FFF8EE", ec=C_GOLD, title_color="#6E4700")

    # Bottom execution pipeline
    box(2, 4, 29, 17, "Block 1: Sublinear Traversal",
        "1 warp = 1 query row (sm_80 / sm_89)\n"
        "Top-down beam search: O(B F log_F(N/L))\n"
        "Adaptive cap: fixed | mass | log | head\n"
        "Emits kept leaf IDs + online summary\n"
        "accumulator (m_s, l_s, o_s) for unselected",
        fc="#EEF5FC", ec=C_BLUE, title_color="#0C3B66")

    box(37, 4, 31, 17, "Block 2: Flash-Style Leaf Worker",
        "Tiled online softmax over kept pages only\n"
        "Zero [H, C, B_leaf, L] materialization\n"
        "Soft leaf gates log g_i / log(1-g_i) in train\n"
        "Exact LSE merge: (m_e, l_e, o_e) + (m_s, l_s, o_s)\n"
        "Recomputing bwd w/ dLSE -> dQ, d_gate, d_sum",
        fc="#FDF3EE", ec=C_ORANGE, title_color="#7A3200")

    box(74, 4, 24, 17, "Exact-Partition Output",
        "E(q) U_disjoint_{A in S(q)} A = {1..N}\n"
        "Every token counted exactly once\n"
        "Recovers exact attn on full beams\n"
        "Feeds hybrid near+far LSE merge",
        fc="#F7F2FA", ec=C_PURPLE, title_color="#592647")

    arrow(27.6, 34.5, 32.4, 34.5)
    arrow(60.6, 34.5, 65.4, 34.5)
    arrow(46.5, 28.4, 18.0, 21.6, label="O(N/L) meta", dy=1.0)
    arrow(31.6, 12.5, 36.4, 12.5, label="kept\nleaves", dy=2.2)
    arrow(22.0, 21.6, 69.0, 28.4, label="dedup", dy=1.1, rad=-0.08)
    arrow(79.0, 28.4, 56.0, 21.6, label="PageView\n(HBM/SSD)", dy=-0.6)
    arrow(68.6, 12.5, 73.4, 12.5, label="O, LSE", dy=1.8)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_scaling() -> None:
    ns = np.array([8192, 16384, 32768, 65536, 131072])
    labels = ["8K", "16K", "32K", "64K", "128K"]
    x = np.arange(len(ns))

    # Exact values from gpu_kernel_report.json (bf16 & fp32, RTX 6000 Ada sm_89)
    bf16_cuda = [1.9413, 1.9533, 2.0232, 1.9293, 2.2182]
    bf16_ref = [4.7956, 4.805, 5.105, 5.253, 5.389]
    bf16_pages = [4.6221, 4.635, 4.976, 5.160, 5.463]
    bf16_sdpa_x = [0, 1, 2]
    bf16_sdpa = [3.023, 4.094, 6.610]
    fp32_sdpa = [4.312, 7.297, 13.668]

    c1_cuda = [0.7018, 0.7445, 0.6911, 0.7004, 0.7006]
    c1_gather = [1.365, 1.356, 1.747, 1.754, 1.767]

    mem_cuda = [27.259, 60.056, 98.604, 178.873, 339.032]
    mem_pages = [357.965, 383.1, 422.6, 505.1, 668.0]
    ops_red = [14.03, 27.68, 53.72, 101.76, 202.27]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.35))

    # Left: Latency scaling
    ax1.plot(x, bf16_cuda, marker="o", lw=2.0, color=C_BLUE, label="split_cuda Fwd+Bwd (bf16)")
    ax1.plot(x, bf16_pages, marker="s", lw=1.6, color=C_ORANGE, label="pages Fwd+Bwd (bf16)")
    ax1.plot(x, bf16_ref, marker="^", lw=1.4, ls=":", color=C_SLATE, label="split_ref Fwd+Bwd (bf16)")
    ax1.plot(bf16_sdpa_x, bf16_sdpa, marker="D", lw=1.6, ls="--", color=C_PURPLE, label="sdpa Fwd+Bwd (bf16, <=32K)")
    ax1.plot(bf16_sdpa_x, fp32_sdpa, marker="D", lw=1.3, ls="-.", color="#8C2D52", alpha=0.8, label="sdpa Fwd+Bwd (fp32, <=32K)")
    ax1.plot(x, c1_cuda, marker="v", lw=1.6, ls="--", color=C_GREEN, label="split_cuda Decode C=1 (bf16)")
    ax1.plot(x, c1_gather, marker="x", lw=1.3, ls=":", color=C_GOLD, label="gather Decode C=1 (bf16)")

    for xi, yi in zip(x, bf16_cuda):
        ax1.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.3, color=C_BLUE)
    ax1.annotate("2.22 ms", (4, 2.2182), textcoords="offset points", xytext=(-6, -12), ha="center", fontsize=7.5, fontweight="bold", color=C_BLUE)
    ax1.annotate("0.70 ms", (4, 0.7006), textcoords="offset points", xytext=(-6, 6), ha="center", fontsize=7.5, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Context length N (RTX 6000 Ada, sm_89)")
    ax1.set_ylabel("Median latency (ms)")
    ax1.set_ylim(0, 14.8)
    ax1.set_title("(a) Sublinear Kernel Latency vs Context Length")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, ncol=1)

    # Right: Peak memory + Ops reduction
    w = 0.34
    ax2.bar(x - w / 2, mem_cuda, width=w, color=C_BLUE, alpha=0.9, label="split_cuda Peak Alloc (MB)")
    ax2.bar(x + w / 2, mem_pages, width=w, color=C_ORANGE, alpha=0.82, label="pages Peak Alloc (MB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Context length N (bf16, Fwd+Bwd)")
    ax2.set_ylabel("Peak allocated VRAM (MB)")
    ax2.set_ylim(0, 780)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, ops_red, marker="o", lw=2.0, color=C_GREEN, label="Ops Reduction vs Exact")
    ax2_r.set_ylabel("Ops reduction factor (x)", color=C_GREEN)
    ax2_r.tick_params(axis="y", colors=C_GREEN)
    ax2_r.set_ylim(0, 235)
    ax2_r.grid(False)
    for xi, oi in zip(x, ops_red):
        ax2_r.annotate(f"{oi:.1f}x", (xi, oi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.6, fontweight="bold", color=C_GREEN)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax2.set_title("(b) Activation Memory Footprint & Ops Reduction")

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / "fig2_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_operator_ablation() -> None:
    # Exact values from runs/gtree_operator/fixAB_2026-11-01.txt (Qwen3.5-0.8B, 17,040 rows)
    variants = ["Base", "+A (Jensen)", "+B8 (VC)", "+AB8", "+AB16"]
    tok832_med = [0.1934, 0.1455, 0.1907, 0.1293, 0.1285]
    log128_vars = ["Base", "+A (Jensen)", "+AB8"]
    log128_med = [0.2597, 0.1961, 0.1771]

    layers = ["L3", "L7", "L11", "L15", "L19", "L23"]
    lx = np.arange(len(layers))
    l_base = [0.1184, 0.4564, 0.6426, 0.4461, 0.1628, 0.02932]
    l_a = [0.09932, 0.3700, 0.6222, 0.3577, 0.1110, 0.02076]
    l_ab8 = [0.06622, 0.3684, 0.6241, 0.3556, 0.1046, 0.01903]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.25))

    x1 = np.arange(len(variants))
    bars = ax1.bar(x1, tok832_med, width=0.52, color=[C_SLATE, C_GOLD, C_PURPLE, C_BLUE, C_GREEN], edgecolor="#222222", linewidth=0.5)
    for b, v in zip(bars, tok832_med):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)

    # Overlay log128 as inset markers at matching positions (Base, +A, +AB8)
    ax1.plot([0, 1, 3], log128_med, marker="D", lw=1.8, color=C_ORANGE, label="log:128 (~383 tok exact)")
    for xi, yi in zip([0, 1, 3], log128_med):
        ax1.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.4, color=C_ORANGE, fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(variants)
    ax1.set_ylabel("Median relative output error")
    ax1.set_ylim(0, 0.305)
    ax1.set_title("(a) Summary Corrections (17,040 Real Rows)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.text(4.0, 0.04, "-33.6%\nerror", ha="center", fontsize=8.0, fontweight="bold", color=C_GREEN,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF9F4", edgecolor=C_GREEN, lw=0.8))

    w = 0.25
    ax2.bar(lx - w, l_base, width=w, color=C_SLATE, label="tok:832 (Base)")
    ax2.bar(lx, l_a, width=w, color=C_GOLD, label="tok:832 + A (Jensen)")
    ax2.bar(lx + w, l_ab8, width=w, color=C_BLUE, label="tok:832 + AB8")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(layers)
    ax2.set_xlabel("Qwen3.5-0.8B cross-attention layer")
    ax2.set_ylabel("Median relative output error")
    ax2.set_ylim(0, 0.74)
    ax2.set_title("(b) Per-Layer Error Breakdown (tok:832)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / "fig3_operator_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_ssd_paging() -> None:
    # Exact values from gpu_kernel_report.json (bf16, cache_pages_per_head=96)
    labels = ["8K", "16K", "32K", "64K", "128K"]
    x = np.arange(len(labels))
    hit_rate = [70.55, 68.63, 59.77, 44.74, 19.66]
    reuse = [1.226, 1.251, 1.265, 1.257, 1.262]
    ssd_read_mb = [30.75, 32.094, 40.719, 56.281, 81.469]
    tree_meta_mb = [0.394, 0.787, 1.579, 3.158, 6.316]
    leaf_pay_mb = [8.0, 16.0, 32.0, 64.0, 128.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.15))

    ax1.plot(x, hit_rate, marker="o", lw=2.0, color=C_BLUE, label="LRU Cache Hit Rate (%)")
    for xi, yi in zip(x, hit_rate):
        ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Context length N (LRU cache = 75% of leaves/head)")
    ax1.set_ylabel("Cache hit rate (%)", color=C_BLUE)
    ax1.tick_params(axis="y", colors=C_BLUE)
    ax1.set_ylim(0, 88)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, reuse, marker="s", lw=1.7, ls="--", color=C_GREEN, label="Chunk Leaf Reuse Factor")
    ax1_r.set_ylabel("Reuse factor (x)", color=C_GREEN)
    ax1_r.tick_params(axis="y", colors=C_GREEN)
    ax1_r.set_ylim(1.0, 1.45)
    ax1_r.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white")
    ax1.set_title("(a) TieredLeafStore LRU Hit Rate & Deduplication Reuse")

    w = 0.27
    ax2.bar(x - w, ssd_read_mb, width=w, color=C_ORANGE, label="SSD Read / Chunk (MB)")
    ax2.bar(x, leaf_pay_mb, width=w, color=C_SLATE, alpha=0.75, label="Total Leaf Payload (MB)")
    ax2.bar(x + w, tree_meta_mb, width=w, color=C_GREEN, label="HBM PackedTreeMeta (MB)")
    for xi, m in zip(x, tree_meta_mb):
        ax2.annotate(f"{m:.1f}", (xi + w, m), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.0, color=C_GREEN)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Context length N (H=2, D=128, bf16)")
    ax2.set_ylabel("Megabytes (MB)")
    ax2.set_ylim(0, 148)
    ax2.set_title("(b) Tiered Storage Traffic vs HBM Tree Index")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / "fig4_ssd_paging.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    draw_architecture()
    draw_scaling()
    draw_operator_ablation()
    draw_ssd_paging()
    print(f"Generated 4 PDF figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
