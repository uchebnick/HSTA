"""Generate all publication-grade vector PDF figures for the HSTA paper.

Every plotted numeric series comes directly from saved JSON experiment results in ``paper/data/`` and
``paper/experiments/results/`` or the verbatim RTX 6000 Ada CUDA logs in ``docs/benchmarks.md``.
The sole illustrative panel is Fig. ``fig_jensen``(a), which computes exact formulas on a seeded 2D/anisotropic cluster
to illustrate the Cauchy-Schwarz clamp mechanism.

Usage:  python paper/make_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RES = HERE / "experiments" / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.2,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.45,
    "lines.linewidth": 1.45,
    "lines.markersize": 3.8,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
DARKBLUE = "#00466E"
SKY = "#56B4E9"
ORANGE = "#E69F00"
VERM = "#D55E00"
GREEN = "#009E73"
PINK = "#CC79A7"
GREY = "#707070"
LGREY = "#BDBDBD"

FULL_W = 6.75  # US letter with 0.875 in margins
HALF_W = 3.25
LAYERS_Q35 = ["3", "7", "11", "15", "19", "23"]


def _save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def _title(ax, letter: str, text: str) -> None:
    ax.set_title(f"$\\bf{{({letter})}}$ {text}", loc="left", fontsize=8.0, pad=4)


# ----------------------------------------------------------------------------------------------
# Verbatim RTX 6000 Ada (sm_89) CUDA benchmark data from docs/benchmarks.md
# ----------------------------------------------------------------------------------------------
N_CTX = np.array([8192, 16384, 32768, 65536, 131072])
CUDA_BF16 = dict(
    split=[1.941, 1.953, 2.023, 1.929, 2.218],
    ref=[4.796, 4.805, 5.105, 5.253, 5.389],
    pages=[4.622, 4.635, 4.976, 5.160, 5.463],
    sdpa=[3.023, 4.094, 6.610, None, None],
    mem_split=[27.3, 60.1, 98.6, 178.9, 339.0],
    mem_pages=[358.0, 383.1, 422.6, 505.1, 668.0],
    dec_split=[0.702, 0.745, 0.691, 0.700, 0.701],
    dec_gather=[1.365, 1.356, 1.747, 1.754, 1.767],
)
OPS_RED = [14.03, 27.68, 53.72, 101.76, 202.27]


def _ktick(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(N_CTX)
    ax.set_xticklabels(["8K", "16K", "32K", "64K", "128K"])
    ax.minorticks_off()


# ----------------------------------------------------------------------------------------------
# 1. Teaser plot (right side of Fig 1)
# ----------------------------------------------------------------------------------------------
def fig_teaser_plot():
    b = CUDA_BF16
    fig, ax = plt.subplots(figsize=(2.55, 1.95))
    sd = [v for v in b["sdpa"] if v is not None]
    ax.plot(N_CTX[:len(sd)], sd, "-^", c=VERM, label="Dense SDPA")
    ax.plot(N_CTX, b["split"], "-o", c=BLUE, label="HSTA (fwd+bwd)")
    ax.plot(N_CTX, b["dec_split"], "-o", c=SKY, mfc="white", label="HSTA (decode)")
    ax.scatter([N_CTX[3]], [6.85], marker="x", c=VERM, s=24, zorder=4)
    ax.text(N_CTX[3], 5.65, "mask\nlimit", fontsize=6.0, color=VERM, ha="center")
    ax.annotate("16$\\times$ context,\n+14% latency", (N_CTX[4], b["split"][4]), xytext=(-64, 18),
                textcoords="offset points", fontsize=6.4, color=DARKBLUE,
                arrowprops=dict(arrowstyle="->", color=DARKBLUE, lw=0.7))
    _ktick(ax)
    ax.set_ylim(0, 7.6)
    ax.set_ylabel("latency (ms)")
    ax.set_xlabel("context length $N$")
    ax.legend(loc="upper left", fontsize=6.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
    fig.tight_layout()
    _save(fig, "fig_teaser_plot")


# ----------------------------------------------------------------------------------------------
# 2. Wrong-half-space geometry (REAL Qwen3-0.6B L12 H0 + 57,344 pooled rows)
# ----------------------------------------------------------------------------------------------
def fig_geometry_whs():
    p = RES / "exp_g_geometry_main.json"
    if not p.exists():
        print("skip fig_geometry_whs (missing exp_g)")
        return
    d = json.loads(p.read_text())
    snap = d["snapshot_2d"]
    bg = np.array(snap["bg_xy"])
    q2 = snap["q2"]
    qvec = np.array(q2["q_2d"])
    qhat = qvec / np.linalg.norm(qvec)
    top_xy = np.array(q2["top40_xy"])
    top_p = np.array(q2["top40_p"])
    sizes = 10 + 180 * (top_p / max(top_p.max(), 1e-6))

    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.25), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.25]))

    for ax, letter, side_key, cent_key, win_key, whs_key, label_txt in [
        (axs[0], "a", "bg_side_keys", "keys_centroids_2d", "keys_win_side", "keys_whs_mass",
         "`keys` split: 59.8% wrong side"),
        (axs[1], "b", "bg_side_qcov", "qcov_centroids_2d", "qcov_win_side", "qcov_whs_mass",
         "Held-out `qcov`: 1.5% wrong side"),
    ]:
        bg_side = np.array(snap[side_key])
        win = q2[win_key]
        t_side = np.array(q2["top40_side_" + ("keys" if "keys" in side_key else "qcov")])
        cents = np.array(snap[cent_key])

        # Background keys colored softly by winning vs losing half-space
        ax.scatter(bg[bg_side == win, 0], bg[bg_side == win, 1], s=2.5, c="#C7E2F4", alpha=0.55, rasterized=True)
        ax.scatter(bg[bg_side != win, 0], bg[bg_side != win, 1], s=2.5, c="#E4E4E4", alpha=0.55, rasterized=True)

        # Draw approximate perpendicular bisector of the 2D projected centroids
        mid = 0.5 * (cents[0] + cents[1])
        diff = cents[1] - cents[0]
        if np.linalg.norm(diff) > 1e-6:
            perp = np.array([-diff[1], diff[0]]) / np.linalg.norm(diff)
            pts = np.vstack([mid - 14 * perp, mid + 14 * perp])
            ax.plot(pts[:, 0], pts[:, 1], "--", c="#444444", lw=0.8, alpha=0.75)

        # Draw iso-logit line orthogonal to q2 (showing where high q2 . k tokens live)
        qperp = np.array([-qhat[1], qhat[0]])
        qline = np.vstack([3.2 * qhat - 14 * qperp, 3.2 * qhat + 14 * qperp])
        ax.plot(qline[:, 0], qline[:, 1], ":", c=GREEN, lw=0.95, alpha=0.9)

        # Centroids
        ax.scatter(cents[win, 0], cents[win, 1], s=36, marker="s", c=BLUE, edgecolors="k", lw=0.5, zorder=5)
        ax.scatter(cents[1 - win, 0], cents[1 - win, 1], s=36, marker="s", c="#999999", edgecolors="k", lw=0.5, zorder=5)

        # Top-40 real attention tokens
        ok = t_side == win
        bad = ~ok
        if ok.any():
            ax.scatter(top_xy[ok, 0], top_xy[ok, 1], s=sizes[ok], c=BLUE, edgecolors="white", lw=0.35, zorder=6)
        if bad.any():
            ax.scatter(top_xy[bad, 0], top_xy[bad, 1], s=sizes[bad], marker="X", c=VERM, edgecolors="white", lw=0.3, zorder=7)

        # Query arrow
        ax.annotate("", xy=(qhat[0] * 6.2, qhat[1] * 6.2), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.4, mutation_scale=9), zorder=8)
        ax.text(qhat[0] * 6.6, qhat[1] * 6.4, "$q_2$", color=GREEN, fontsize=7.8, fontweight="bold")

        ax.set_xlim(-7.5, 9.5)
        ax.set_ylim(-8.5, 9.5)
        ax.set_xlabel("top query PC $e_1$")
        if letter == "a":
            ax.set_ylabel("2nd query PC $e_2$")
        else:
            ax.set_yticklabels([])
        ax.grid(False)
        ax.text(0.03, 0.04, f"wrong-side mass: {q2[whs_key]*100:.1f}%", transform=ax.transAxes,
                fontsize=6.5, fontweight="bold", color=VERM if q2[whs_key] > 0.2 else DARKBLUE,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        _title(ax, letter, "Euclidean keys split" if letter == "a" else "Held-out qcov split")
    # Fixed-size legend proxies so variable scatter bubbles never blow up the legend
    axs[0].scatter([], [], s=16, c="#9BC8E8", label="win half-space")
    axs[0].scatter([], [], s=16, c="#CCCCCC", label="lose half-space")
    axs[0].scatter([], [], s=24, c=BLUE, edgecolors="white", lw=0.3, label="top-40 (win)")
    axs[0].scatter([], [], s=26, marker="X", c=VERM, edgecolors="white", lw=0.3, label="top-40 (wrong)")
    axs[0].legend(loc="upper left", fontsize=5.8, handletextpad=0.3, borderaxespad=0.25, labelspacing=0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.8)

    # Panel (c): Wrong-half-space mass vs |cos(q, u)| across 57,344 real rows
    ax = axs[2]
    sg = d["summary_geometry"]
    for nm, lab, c, ls, mk in [
        ("keys_f2", "keys (37.0%)", VERM, "-", "o"),
        ("mips_lift_f2", "MIPS lift (34.8%)", ORANGE, "--", "^"),
        ("kmeans_f2", "k-means (33.4%)", GREY, ":", "s"),
        ("qcov_f2", "qcov (6.4%)", BLUE, "-", "D"),
    ]:
        bins = [b for b in sg[nm]["by_alignment_bin"] if b["n"] >= 50]
        xs = [0.5 * (b["cos_lo"] + b["cos_hi"]) for b in bins]
        ys = [100.0 * b["whs_mass_mean"] for b in bins]
        ax.plot(xs, ys, ls=ls, marker=mk, c=c, label=lab)
    # Subtle bars showing fraction of real queries in each bin for keys vs qcov
    ax2 = ax.twinx()
    for nm, offset, c in [("keys_f2", -0.015, VERM), ("qcov_f2", 0.015, BLUE)]:
        bins = [b for b in sg[nm]["by_alignment_bin"] if b["cos_hi"] <= 0.7]
        xs = [0.5 * (b["cos_lo"] + b["cos_hi"]) + offset for b in bins]
        fs = [100.0 * b["frac"] for b in bins]
        ax2.bar(xs, fs, width=0.026, color=c, alpha=0.14)
    ax2.set_ylabel("share of queries (%)", color=GREY, fontsize=7.0)
    ax2.set_ylim(0, 100)
    ax2.tick_params(axis="y", colors=GREY, labelsize=6.5)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#cccccc")

    ax.set_xlabel("alignment $|\\cos(q, u_{\\mathrm{split}})|$")
    ax.set_ylabel("wrong half-space mass (%)")
    ax.set_xlim(0, 0.50)
    ax.set_ylim(0, 46)
    ax.legend(loc="upper right", fontsize=6.4, title="mean WHS mass", title_fontsize=6.2)
    _title(ax, "c", "Wrong half-space vs. query angle")
    fig.tight_layout(w_pad=0.9)
    _save(fig, "fig_geometry_whs")


# ----------------------------------------------------------------------------------------------
# 3. Centroid shift with q & Euclidean/dot-product balls vs binary tree (Exp G + G2)
# ----------------------------------------------------------------------------------------------
def fig_centroid_shift_balls():
    pg = RES / "exp_g_geometry_main.json"
    pg2 = RES / "exp_g2_balls_and_drift_main.json"
    if not (pg.exists() and pg2.exists()):
        print("skip fig_centroid_shift_balls")
        return
    dg = json.loads(pg.read_text())
    dg2 = json.loads(pg2.read_text())
    snap = dg2["centroid_shift_snapshot_2d"]

    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.2), gridspec_kw=dict(width_ratios=[1.05, 1.05, 1.15]))

    # (a) Real shifting tilted centroids inside static Euclidean clusters (L12 H0)
    ax = axs[0]
    bg = np.array(snap["bg_xy"])
    ax.scatter(bg[:, 0], bg[:, 1], s=1.8, c="#DCDCDC", alpha=0.55, rasterized=True)
    q_cols = [VERM, BLUE, GREEN]
    q_labs = ["q_1", "q_2", "q_3"]
    # Plot 3 well-separated large clusters (indices 0, 1, 2) for instant visual clarity
    cl_sorted = sorted(snap["clusters"], key=lambda x: -x["count"])[:3]
    for cl in cl_sorted:
        mu = np.array(cl["mu_2d"])
        circ = Circle((mu[0], mu[1]), cl["rad_2d_p95"], fill=False, ec="#AAAAAA", ls=":", lw=0.65)
        ax.add_patch(circ)
        ax.scatter(mu[0], mu[1], s=22, marker="s", c="k", zorder=6)
        for qi, (tm, col) in enumerate(zip(cl["tilted_mu_2d"], q_cols)):
            tm = np.array(tm)
            ax.annotate("", xy=(tm[0], tm[1]), xytext=(mu[0], mu[1]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.95, mutation_scale=7), zorder=7)
            ax.scatter(tm[0], tm[1], s=14, c=col, zorder=8)
    # Legend proxies
    ax.scatter([], [], s=22, marker="s", c="k", label="static $\\mu_A$")
    for col, ql in zip(q_cols, q_labs):
        ax.plot([], [], "-o", c=col, ms=3, lw=1.0, label=f"$\\mu_A^*({ql})$")
    ax.set_xlim(-7.5, 9.5)
    ax.set_ylim(-8.5, 9.0)
    ax.set_xlabel("top query PC $e_1$")
    ax.set_ylabel("2nd query PC $e_2$")
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.6, handletextpad=0.3)
    _title(ax, "a", "Tilted centroids shift with $q$")

    # (b) Centroid shift cosine & ideal q-partition ARI vs angle(q1, q2)
    ax = axs[1]
    sc_bins = dg2["ball_and_drift_summary"]["kmeans_f2"]["centroid_shift_cos_vs_q_angle"]
    xs1 = [0.5 * (b["ang_lo"] + b["ang_hi"]) for b in sc_bins]
    ys1 = [b["shift_cos_mean"] for b in sc_bins]
    ax.plot(xs1, ys1, "-o", c=BLUE, label="shift $\\cos(\\Delta\\mu_1, \\Delta\\mu_2)$")
    ax.set_xlabel("angle $\\angle(q_1, q_2)$ (deg)")
    ax.set_ylabel("centroid-shift cosine", color=BLUE)
    ax.tick_params(axis="y", colors=BLUE)
    ax.set_ylim(0, 0.72)

    ax2 = ax.twinx()
    ari_bins = dg2["ideal_q_partition_ari_vs_angle"]
    xs2 = [0.5 * (b["ang_lo"] + b["ang_hi"]) for b in ari_bins]
    ys2 = [b["ari_mean"] for b in ari_bins]
    ax2.plot(xs2, ys2, "--s", c=VERM, label="ideal $q$-tree ARI")
    ax2.set_ylabel("ideal 16-slab ARI", color=VERM)
    ax2.tick_params(axis="y", colors=VERM)
    ax2.set_ylim(0, 0.17)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(VERM)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.1)
    _title(ax, "b", "Structure rotates with $q$")

    # (c) Geometry showdown: actual exact tokens read vs median relative error (nominal 512 & 1024)
    ax = axs[2]
    so = dg["summary_operator"]
    sd = dg2["dot_ball_operator"]
    series = [
        ("keys_f2", "keys ($F{=}2$)", VERM, "o", so["keys_f2"]),
        ("mips_lift_f2", "MIPS lift", ORANGE, "^", so["mips_lift_f2"]),
        ("kmeans_f2", "Euclid. k-means", GREY, "s", so["kmeans_f2"]),
        ("dot_ball_f2", "dot-ball (sph.)", PINK, "v", sd),
        ("qmean_f2", "qmean (1D)", SKY, "P", so["qmean_f2"]),
        ("qcov_f2", "qcov ($F{=}2$)", BLUE, "D", so["qcov_f2"]),
        ("qcov_f16", "qcov ($F{=}16$)", DARKBLUE, "*", so["qcov_f16"]),
    ]
    for nm, lab, c, mk, src in series:
        xs = [src["512"]["exact_mean"], src["1024"]["exact_mean"]]
        ys = [src["512"]["err"]["median"], src["1024"]["err"]["median"]]
        ax.plot(xs, ys, "-", c=c, lw=1.1, alpha=0.85)
        ax.scatter(xs, ys, c=c, marker=mk, s=42 if mk == "*" else 22, label=lab, zorder=4)
    ax.axvline(512, c="#cccccc", ls=":", lw=0.7)
    ax.axvline(1024, c="#cccccc", ls=":", lw=0.7)
    ax.set_xlabel("actual exact tokens read")
    ax.set_ylabel("median rel. output error")
    ax.set_xlim(420, 1820)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=5.8, handletextpad=0.25, labelspacing=0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)
    _title(ax, "c", "Error vs. actual read ($N{=}8$K)")
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_centroid_shift_balls")


# ----------------------------------------------------------------------------------------------
# 4. Real NVMe Disk-Backed KV Cache (Exp E)
# ----------------------------------------------------------------------------------------------
def fig_disk_nvme():
    p = RES / "exp_e_disk_kv_main.json"
    if not p.exists():
        print("skip fig_disk_nvme")
        return
    d = json.loads(p.read_text())
    avg = d["averaged"]

    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.05))

    # (a) LRU hit rate vs resident leaf cache fraction (log2-spaced x positions for crisp labels)
    ax = axs[0]
    frac_pos = {0.0625: 0, 0.125: 1, 0.25: 2, 0.50: 3}
    for key, lab, c, ls, mk in [
        ("decode_C1_b512_nocache", "seq. decode ($b{=}512$)", BLUE, "-", "o"),
        ("decode_C1_b1024_nocache", "seq. decode ($b{=}1024$)", DARKBLUE, "--", "s"),
        ("decode_C1_b512_shuffled_nocache", "shuffled ($b{=}512$)", VERM, ":", "^"),
    ]:
        rows = avg[key]
        xs = [frac_pos[r["cache_frac"]] for r in rows]
        ys = [100 * r["hit_rate_overall"] for r in rows]
        ax.plot(xs, ys, ls=ls, marker=mk, c=c, label=lab)
    ax.annotate("+21.3 pp", (0, 79.0), xytext=(0.04, 89.5), fontsize=6.0, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.7))
    ax.set_xlabel("resident leaf cache (% of KV)")
    ax.set_ylabel("LRU hit rate (%)")
    ax.set_ylim(50, 103)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["6.25%", "12.5%", "25%", "50%"])
    ax.legend(loc="lower right", fontsize=6.0)
    _title(ax, "a", "Real temporal locality ($N{=}16$K)")

    # (b) Steady-state NVMe bytes read per decode step (MB/layer) vs dense 64 MB
    ax = axs[1]
    rows = avg["decode_C1_b512_nocache"]
    x = np.arange(len(rows) + 1)
    vals = [64.0] + [r["disk_mb_per_step_steady"] for r in rows]
    cols = [VERM] + [BLUE] * len(rows)
    labs = ["dense\n(100%)", "6.2%\ncache", "12.5%\ncache", "25%\ncache", "50%\ncache"]
    ax.bar(x, vals, 0.58, color=cols)
    ax.set_yscale("log")
    for i, v in enumerate(vals):
        tag = f"{v:.0f}" if i == 0 else f"{rows[i - 1]['io_reduction_steady']:.0f}$\\times$"
        ax.text(i, v * 1.25, tag, ha="center", fontsize=6.1, color=VERM if i == 0 else DARKBLUE, fontweight="bold" if i > 0 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=6.6)
    ax.set_ylabel("disk read / step (MB / layer)")
    ax.set_ylim(0.01, 220)
    _title(ax, "b", "I/O reduction ($b{=}512$, steady)")

    # (c) Exact architectural footprint up to 1M tokens (Qwen3-0.6B, 28 layers, bf16)
    ax = axs[2]
    proj = [r for r in d["analytic_1M_projections"] if r["model"] == "Qwen3-0.6B"]
    ns = np.array([r["N"] for r in proj])
    kv_gb = [r["full_kv_gb"] for r in proj]
    idx_gb = [r["tree_index_gb"] for r in proj]
    cold_gb = [r["cold_disk_read_mb_b512"] / 1024.0 for r in proj]
    ax.plot(ns, kv_gb, "-^", c=VERM, label="full KV on disk")
    ax.plot(ns, idx_gb, "-o", c=BLUE, label="tree index (1.69%)")
    ax.plot(ns, cold_gb, "--s", c=GREEN, label="cold read/step (56 MiB)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([16384, 65536, 262144, 1048576])
    ax.set_xticklabels(["16K", "64K", "256K", "1M"])
    ax.minorticks_off()
    ax.annotate("112 GiB", (1048576, 112), xytext=(-2, 6), textcoords="offset points", ha="right", fontsize=6.0, color=VERM, fontweight="bold")
    ax.annotate("1.9 GiB", (1048576, 1.90), xytext=(-2, 6), textcoords="offset points", ha="right", fontsize=6.0, color=BLUE, fontweight="bold")
    ax.set_xlabel("context length $N$")
    ax.set_ylabel("GiB (Qwen3-0.6B, 28 layers)")
    ax.set_ylim(0.02, 480)
    ax.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    _title(ax, "c", "Scaling to 1M tokens (bf16)")

    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_disk_nvme")


# ----------------------------------------------------------------------------------------------
# 5. Jensen gap (toy clamp illustration + real Qwen3.5-0.8B 16K per-layer gap)
# ----------------------------------------------------------------------------------------------
def fig_jensen():
    rng = np.random.default_rng(7)
    D, n = 16, 64
    # Bounded symmetric two-point-dominated cluster so Gaussian overshoots Cauchy-Schwarz visibly
    keys = rng.choice([-1.0, 1.0], size=(n, D)) * np.array([1.8] + [0.15] * (D - 1))
    mu = keys.mean(0)
    var = keys.var(0)
    r = np.linalg.norm(keys - mu, axis=1).max()
    beta = D ** -0.5
    u = np.zeros(D); u[0] = 1.0
    norms = np.linspace(0, 10, 160)
    true_gap, gauss, fixa, bound = [], [], [], []
    for s in norms:
        q = s * u
        lg = beta * (keys @ q)
        lm = np.log(np.exp(lg - lg.max()).sum()) + lg.max()
        base = beta * (q @ mu) + math.log(n)
        true_gap.append(lm - base)
        g = 0.5 * (beta ** 2) * np.sum((q ** 2) * var)
        cs = beta * np.linalg.norm(q) * r
        gauss.append(g)
        fixa.append(min(g, cs))
        bound.append(cs)

    d = json.loads((DATA / "qwen35_fix_ablation.json").read_text())
    pl = d["aggregates"]["tok832"]["per_layer"]["jensen_gap"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 1.95), gridspec_kw=dict(width_ratios=[1.1, 1.0]))
    ax = axs[0]
    ax.plot(norms, true_gap, c="k", label="true gap $\\log Z_A - s_A$")
    ax.plot(norms, gauss, "--", c=ORANGE, label="unclamped Gaussian")
    ax.plot(norms, bound, ":", c=GREY, label="Cauchy-Schwarz $\\beta\\|q\\|r_A$")
    ax.plot(norms, fixa, c=BLUE, lw=2.2, alpha=0.85, label="Fix A $J_A(q)$ (clamped)")
    ax.axhline(0, c=VERM, lw=0.9, label="mean summary (0)")
    ax.set_xlabel("query norm $\\|q\\|$")
    ax.set_ylabel("log-mass correction (nats)")
    ax.set_ylim(-0.2, 6.5)
    ax.legend(loc="upper left", fontsize=6.1)
    _title(ax, "a", "Clamp stops quadratic overshoot (toy)")

    ax = axs[1]
    med = [pl[l]["median"] for l in LAYERS_Q35]
    p10 = [pl[l]["p10"] for l in LAYERS_Q35]
    p90 = [pl[l]["p90"] for l in LAYERS_Q35]
    mx = [pl[l]["max"] for l in LAYERS_Q35]
    x = np.arange(len(LAYERS_Q35))
    ax.bar(x, med, 0.58, color=VERM, alpha=0.85, label="median")
    ax.errorbar(x, med, yerr=[np.array(med) - p10, np.array(p90) - med], fmt="none", ecolor="k", lw=0.8, capsize=2.5, label="p10-p90")
    ax.scatter(x, mx, marker="_", c="k", s=40, label="max")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{l}" for l in LAYERS_Q35])
    ax.set_ylabel("missing log-mass (nats)")
    ax.legend(loc="upper right", fontsize=6.1)
    _title(ax, "b", "Real Qwen3.5-0.8B KV (16K, keys split)")
    fig.tight_layout(w_pad=1.3)
    _save(fig, "fig_jensen")


# ----------------------------------------------------------------------------------------------
# 6. Qwen3.5-0.8B Fix A/B ablation & mass levels & budget sweep
# ----------------------------------------------------------------------------------------------
def fig_fix_ablation():
    d = json.loads((DATA / "qwen35_fix_ablation.json").read_text())
    agg = d["aggregates"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 1.95), gridspec_kw=dict(width_ratios=[1.0, 1.3, 1.0]))
    ax = axs[0]
    names = ["tok832", "tok832+A", "tok832+B8", "tok832+AB8", "tok832+AB16"]
    labels = ["mean", "+A", "+B$_8$", "+A\n+B$_8$", "+A\n+B$_{16}$"]
    cols = [GREY, SKY, LGREY, BLUE, DARKBLUE]
    v = [agg[k]["pooled"]["out_rel_err"]["median"] for k in names]
    ax.bar(np.arange(5), v, 0.62, color=cols)
    for i, y in enumerate(v):
        ax.text(i, y + 0.004, f"{y:.3f}", ha="center", fontsize=6.2)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("median rel. output error")
    ax.set_ylim(0, 0.228)
    _title(ax, "a", "Pooled (17,040 rows)")

    ax = axs[1]
    x = np.arange(len(LAYERS_Q35))
    w = 0.27
    for j, (k, lab, c) in enumerate([("tok832", "mean", GREY), ("tok832+A", "+A", SKY), ("tok832+AB16", "+A+B$_{16}$", BLUE)]):
        pl = agg[k]["per_layer"]["out_rel_err"]
        ax.bar(x + (j - 1) * w, [pl[l]["median"] for l in LAYERS_Q35], w, color=c, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{l}" for l in LAYERS_Q35])
    ax.set_ylabel("median rel. output error")
    ax.legend(loc="upper right", fontsize=6.2)
    _title(ax, "b", "Per layer")

    ax = axs[2]
    recs = {}
    for r in d["records"]:
        recs.setdefault((r["domain"], r["layer"], r["head"]), {})[r["variant"]] = r["out_rel_err"]["median"]
    xs, ys, cs = [], [], []
    for (dom, layer, head), m in recs.items():
        if "tok832" in m and "tok832+AB16" in m:
            xs.append(m["tok832"]); ys.append(m["tok832+AB16"]); cs.append(LAYERS_Q35.index(str(layer)))
    ax.scatter(xs, ys, c=cs, cmap="viridis", s=14, edgecolors="none")
    lim = max(max(xs), max(ys)) * 1.05
    ax.plot([0, lim], [0, lim], "--", c=GREY, lw=0.8)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("mean summaries"); ax.set_ylabel("+A+B$_{16}$")
    better = sum(y < x for x, y in zip(xs, ys))
    ax.text(0.05, 0.88, f"{better}/{len(xs)} improve\n(L3 dark, L23 light)", transform=ax.transAxes, fontsize=5.9, va="top")
    _title(ax, "c", "Per (domain, layer, head)")
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_fix_ablation")


def fig_mass_levels():
    d = json.loads((DATA / "qwen35_fix_ablation.json").read_text())
    pl = d["aggregates"]["tok832"]["per_layer"]
    fig, ax = plt.subplots(figsize=(HALF_W, 1.9))
    x = np.arange(len(LAYERS_Q35))
    bottom = np.array([pl["mass_read"][l]["mean"] for l in LAYERS_Q35])
    ax.bar(x, bottom, 0.58, color=BLUE, label="exact leaves")
    cm = plt.get_cmap("Oranges")
    for lv in range(8):
        key = f"level_{lv}"
        if key not in pl:
            continue
        vals = np.array([pl[key][l]["mean"] for l in LAYERS_Q35])
        if vals.max() < 1e-3:
            continue
        ax.bar(x, vals, 0.58, bottom=bottom, color=cm(0.25 + 0.11 * lv), label=f"summary lv {lv}")
        bottom = bottom + vals
    ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in LAYERS_Q35])
    ax.set_ylabel("share of softmax mass"); ax.set_ylim(0, 1.05)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.1)
    ax.set_title("Where softmax mass sits (832 exact tok)", fontsize=8.0, loc="left")
    fig.tight_layout()
    _save(fig, "fig_mass_levels")


def fig_budget():
    d = json.loads((DATA / "qwen35_budget_sweep.json").read_text())
    agg = d["aggregates"]
    spec = [("tok256", "tok:256"), ("auto0.02", "auto:0.02"), ("log128", "log:128"),
            ("head128_soft1", "head:128 (soft)"), ("auto0.05", "auto:0.05"), ("tok832", "tok:832"),
            ("mass0.9", "mass:0.9"), ("tok2048", "tok:2048")]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W * 0.80, 1.85))
    fixed = [k for k, _ in spec if k.startswith("tok")]
    for ax, metric, ylab in [(axs[0], "out_rel_err", "median rel. output error"),
                             (axs[1], "logz_err", "median $\\Delta\\log Z$ (nats)")]:
        fx = [agg[k]["pooled"]["exact_tokens"]["mean"] for k in fixed]
        fy = [agg[k]["pooled"][metric]["median"] for k in fixed]
        ax.plot(fx, fy, "-o", c=GREY, label="fixed top-$k$")
        for k, lab in spec:
            if k in fixed:
                continue
            p = agg[k]["pooled"]
            c = {"auto": ORANGE, "log1": PINK, "head": BLUE, "mass": GREEN}[k[:4]]
            mk = {"auto": "s", "log1": "^", "head": "*", "mass": "D"}[k[:4]]
            ax.scatter(p["exact_tokens"]["mean"], p[metric]["median"], c=c, marker=mk, s=34 if mk == "*" else 18, zorder=3, label=lab)
        ax.set_xscale("log")
        ax.set_xticks([256, 512, 1024, 2048]); ax.set_xticklabels(["256", "512", "1K", "2K"])
        ax.minorticks_off()
        ax.set_xlabel("exact tokens read / row"); ax.set_ylabel(ylab)
    _title(axs[0], "a", "Accuracy vs. read budget")
    _title(axs[1], "b", "Normalizer drift")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.4)
    fig.tight_layout(w_pad=1.4)
    _save(fig, "fig_budget")


# ----------------------------------------------------------------------------------------------
# 7. RTX 6000 Ada CUDA scaling
# ----------------------------------------------------------------------------------------------
def fig_scaling():
    b = CUDA_BF16
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 1.95))
    ax = axs[0]
    ax.plot(N_CTX, b["split"], "-o", c=BLUE, label="split_cuda")
    ax.plot(N_CTX, b["pages"], "--s", c=GREY, label="PyTorch pages")
    sd = [v for v in b["sdpa"] if v is not None]
    ax.plot(N_CTX[:len(sd)], sd, "-^", c=VERM, label="dense SDPA")
    ax.scatter([N_CTX[3]], [6.85], marker="x", c=VERM, s=22)
    ax.text(N_CTX[3], 6.2, "mask\nlimit", fontsize=6.0, color=VERM, ha="center")
    _ktick(ax)
    ax.set_ylim(0, 7.5); ax.set_ylabel("fwd+bwd latency (ms)"); ax.set_xlabel("context length $N$")
    ax.legend(loc="center right", fontsize=6.2)
    _title(ax, "a", "Training step ($C{=}256$)")

    ax = axs[1]
    ax.plot(N_CTX, b["dec_split"], "-o", c=BLUE, label="split_cuda")
    ax.plot(N_CTX, b["dec_gather"], "--s", c=GREY, label="gather")
    _ktick(ax)
    ax.set_ylim(0, 2.15); ax.set_ylabel("latency (ms)"); ax.set_xlabel("context length $N$")
    ax.legend(loc="lower right", fontsize=6.2)
    _title(ax, "b", "Decode ($C{=}1$)")

    ax = axs[2]
    x = np.arange(5)
    ax.bar(x - 0.19, b["mem_split"], 0.38, color=BLUE, label="split_cuda")
    ax.bar(x + 0.19, b["mem_pages"], 0.38, color=LGREY, label="pages")
    ax.set_xticks(x); ax.set_xticklabels(["8K", "16K", "32K", "64K", "128K"])
    ax.set_ylabel("peak VRAM (MB)"); ax.set_xlabel("context length $N$")
    ax2 = ax.twinx()
    ax2.plot(x, OPS_RED, "-D", c=GREEN, ms=3.4)
    for i, v in enumerate(OPS_RED):
        ax2.annotate(f"{v:.0f}$\\times$", (i, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6.0, color=GREEN)
    ax2.set_ylabel("ops reduction", color=GREEN); ax2.set_ylim(0, 245); ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.legend(loc="upper left", fontsize=6.1)
    _title(ax, "c", "Memory & ops reduction")
    fig.tight_layout(w_pad=1.1)
    _save(fig, "fig_scaling")


# ----------------------------------------------------------------------------------------------
# 8. Exp A: 11-method baseline comparison on Qwen3-0.6B (8K & 16K)
# ----------------------------------------------------------------------------------------------
def fig_exp_a():
    p = RES / "exp_a_operator_main.json"
    if not p.exists():
        print("skip fig_exp_a (pending)")
        return
    d = json.loads(p.read_text())
    ns = [k for k in ("8192", "16384") if k in d["per_N"]]
    budgets = [256, 512, 1024, 2048]
    styles = [
        ("streaming", "StreamingLLM", GREY, "--", "s"),
        ("quest", "Quest (min/max)", ORANGE, "-.", "^"),
        ("oracle", "Oracle pages", "#222222", ":", "v"),
        ("hsta_keys", "HSTA keys", VERM, "--", "o"),
        ("hsta_qcov_f2", "HSTA qcov ($F{=}2$)", BLUE, "-", "D"),
        ("hsta_qcov_f16", "HSTA qcov ($F{=}16$)", DARKBLUE, "-", "*"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.05))
    # (a) 8K rel err vs budget, (b) 16K rel err vs budget, (c) 16K |dlz| vs budget
    for idx, nkey in enumerate(ns[:2]):
        ax = axs[idx]
        tab = d["per_N"][nkey]
        for m, lab, c, ls, mk in styles:
            if m not in tab:
                continue
            ys = [tab[m][str(b)]["err"]["median"] for b in budgets]
            ax.plot(budgets, ys, ls=ls, marker=mk, c=c, ms=5.0 if mk == "*" else 3.6, label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(budgets); ax.set_xticklabels(["256", "512", "1K", "2K"])
        ax.minorticks_off()
        ax.set_xlabel("exact-token budget")
        ax.set_ylabel("median rel. output error")
        _title(ax, "a" if idx == 0 else "b", f"Qwen3-0.6B, $N{{=}}{int(nkey)//1024}$K")

    ax = axs[2]
    nkey = ns[-1]
    tab = d["per_N"][nkey]
    for m, lab, c, ls, mk in styles:
        if m not in tab:
            continue
        ys = [abs(tab[m][str(b)]["dlz"]["median"]) for b in budgets]
        ax.plot(budgets, ys, ls=ls, marker=mk, c=c, ms=5.0 if mk == "*" else 3.6, label=lab)
    ax.set_xscale("log", base=2); ax.set_xticks(budgets); ax.set_xticklabels(["256", "512", "1K", "2K"])
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlabel("exact-token budget")
    ax.set_ylabel("median $|\\Delta\\log Z|$ (nats)")
    _title(ax, "c", f"Normalizer drift ($N{{=}}{int(nkey)//1024}$K)")
    # Subtle annotation showing RoPE-OOD sensitivity at 16K on panel (b) if cal8k file exists
    p_ood = RES / "exp_a_operator_16k_cal8k.json"
    if len(ns) >= 2 and p_ood.exists():
        d_ood = json.loads(p_ood.read_text())["per_N"]["16384"]["hsta_qcov_f16"]
        ys_ood = [d_ood[str(b)]["err"]["median"] for b in budgets]
        axs[1].plot(budgets, ys_ood, ":", marker="x", c=PINK, ms=3.5, lw=1.1, label="qcov (cal 8K, OOD)")
    h, lab = axs[1].get_legend_handles_labels() if len(ns) >= 2 else axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=min(len(lab), 4), fontsize=6.2, columnspacing=1.0, handletextpad=0.35)
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_exp_a")


# ----------------------------------------------------------------------------------------------
# 9. Exp B (End-to-end PPL) & Exp C (Beam-to-exact convergence)
# ----------------------------------------------------------------------------------------------
def fig_exp_bc():
    p = RES / "exp_b_ppl_c_conv_main.json"
    if not p.exists():
        print("skip fig_exp_bc (pending)")
        return
    d = json.loads(p.read_text())
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W * 0.90, 2.0))

    # (a) End-to-end PPL vs budget (all 28 layers, geometric mean of legal + code)
    ax = axs[0]
    pa = d["exp_b_ppl_avg"]
    dense_ppl = pa["dense"]["ppl"]
    budgets = [512, 1024, 2048]
    for m, lab, c, ls, mk in [
        ("hsta_keys", "HSTA keys ($F{=}2$)", VERM, ":", "o"),
        ("streaming", "StreamingLLM", GREY, "--", "s"),
        ("quest", "Quest (min/max)", ORANGE, "-.", "^"),
        ("hsta_qcov_f2", "HSTA qcov ($F{=}2$)", BLUE, "-", "D"),
        ("hsta_qcov_f16", "HSTA qcov ($F{=}16$)", DARKBLUE, "-", "*"),
    ]:
        ys = [pa[f"{m}@{b}"]["ppl"] for b in budgets if f"{m}@{b}" in pa]
        xs = [b for b in budgets if f"{m}@{b}" in pa]
        if xs:
            ax.plot(xs, ys, ls=ls, marker=mk, c=c, ms=5.2 if mk == "*" else 3.6, label=lab)
    ax.axhline(dense_ppl, c="k", lw=0.95, ls=":", label=f"dense ({dense_ppl:.2f})")
    ax.set_xscale("log", base=2); ax.set_xticks(budgets); ax.set_xticklabels(["512\n(6.2%)", "1K\n(12.5%)", "2K\n(25%)"])
    ax.set_yscale("log")
    ax.set_yticks([4.5, 5, 6, 8, 10, 15, 20])
    ax.set_yticklabels(["4.5", "5", "6", "8", "10", "15", "20"])
    ax.minorticks_off()
    ax.set_ylim(4.0, 42)
    ax.set_xlabel("exact-token budget (all 28 layers)")
    ax.set_ylabel("perplexity ($\\downarrow$, log scale)")
    ax.legend(loc="upper right", ncol=2, fontsize=5.3, columnspacing=0.65, handletextpad=0.3, frameon=False)
    _title(ax, "a", "Training-free PPL ($N{=}8$K + 512)")

    # (b) Exp C: exact recovery convergence
    ax = axs[1]
    conv = d["exp_c_convergence"]
    for nm, lab, c, ls, mk in [
        ("hsta_keys", "HSTA keys", VERM, "--", "o"),
        ("hsta_keys+AB8", "HSTA keys + A + B$_8$", ORANGE, "-.", "s"),
        ("hsta_qcov", "HSTA qcov ($F{=}2$)", BLUE, "-", "D"),
        ("hsta_qcov+B8", "HSTA qcov + B$_8$", DARKBLUE, "-", "*"),
    ]:
        rows = conv[nm]
        xs = [r["exact_tokens"] for r in rows]
        ys = [max(r["err_median"], 1e-6) for r in rows]
        ax.plot(xs, ys, ls=ls, marker=mk, c=c, ms=4.8 if mk == "*" else 3.5, label=lab)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([64, 256, 1024, 4096, 8192]); ax.set_xticklabels(["64", "256", "1K", "4K", "8K\n(full)"])
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax.set_ylim(4e-7, 5)
    ax.minorticks_off()
    ax.set_xlabel("exact tokens read (leaf beam $\\times$ 64)")
    ax.set_ylabel("median rel. output error ($\\downarrow$)")
    ax.legend(loc="lower left", fontsize=6.0)
    _title(ax, "b", "Convergence to exact attention")

    fig.tight_layout(w_pad=1.4)
    _save(fig, "fig_exp_bc")


if __name__ == "__main__":
    fig_teaser_plot()
    fig_geometry_whs()
    fig_centroid_shift_balls()
    fig_disk_nvme()
    fig_jensen()
    fig_fix_ablation()
    fig_mass_levels()
    fig_budget()
    fig_scaling()
    fig_exp_a()
    fig_exp_bc()
