"""Generate crisp 300-DPI figures for the 5-page CVPR report and PPTX slides.

Outputs under paper/figs/:
  1. fig1_pipeline.png              -- GeoSparse-3DGS architecture diagram
  2. fig2_qualitative.png           -- 3x5 qualitative RGB + disparity comparison
  3. fig3_sparsity_and_ablation.png -- Exp 1 scaling curves + Exp 2 ablation bars
  4. fig4_ablation_and_failures.png -- 5-variant horns ablation + real failure cases
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figs"
SAMPLES_DIR = ROOT / "outputs" / "ablation_samples"
CSV_PATH = ROOT / "outputs" / "metrics_summary.csv"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _box(ax, x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155", tc="#0F172A", lw=1.4, fontsize=9.2, subsize=7.4):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center", fontsize=subsize, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=tc)


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def build_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.15), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background group shading
    bg_loss = FancyBboxPatch(
        (0.605, 0.05), 0.375, 0.86,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.1, linestyle="--",
    )
    ax.add_patch(bg_loss)
    ax.text(0.792, 0.945, "GeoSparse-3DGS Multi-Task Objective (L_total)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#334155")

    # Column 1: Input
    _box(ax, 0.02, 0.37, 0.145, 0.32, "Sparse Input\nViews", "6 / 9 / 12 imgs\n+ poses & K\n(COLMAP / GT)", fc="#E0F2FE", ec="#0284C7", tc="#0C4A6E")

    # Column 2: Dual branches
    _box(ax, 0.215, 0.65, 0.18, 0.23, "Depth Anything V2", "Frozen (Small-hf)\nRelative Disparity d_mono\n(<5s / scene cache)", fc="#FEF3C7", ec="#D97706", tc="#78350F")
    _box(ax, 0.215, 0.23, 0.18, 0.30, "3D Gaussians\n+ gsplat RGB+ED", "means, log-scales, quats,\nlogit-opacity, SH (0-3)\nDefaultStrategy ADC", fc="#DCFCE7", ec="#16A34A", tc="#14532D")

    # Column 3: Alignment bridge
    _box(ax, 0.44, 0.50, 0.13, 0.20, "Depth -> Disp", "d_pred = 1/(D + eps)\nMatches mono\nordering (closer↑)", fc="#EDE9FE", ec="#7C3AED", tc="#4C1D95", fontsize=8.6)
    _box(ax, 0.44, 0.13, 0.13, 0.20, "Rendered RGB\n& Alpha", "I_pred + bg·(1-α)\nMask: α>0.5 ∩ M_fg", fc="#E2E8F0", ec="#475569", tc="#0F172A", fontsize=8.4, subsize=7.0)

    # Column 4: 4 loss branches
    _box(ax, 0.635, 0.72, 0.315, 0.155, "L_depth  (Global + Patch Pearson)", "1 - Corr(d_pred, d_mono)  •  Cosine Annealed λ_d(t)", fc="#FFF7ED", ec="#EA580C", tc="#7C2D12", fontsize=8.6, subsize=7.2)
    _box(ax, 0.635, 0.51, 0.315, 0.155, "L_smooth  (Edge-Aware Smooth)", "|∇(D/D̄)| · exp(-γ|∇I|)  •  Mean-Norm & Annealed", fc="#ECFDF5", ec="#059669", tc="#064E3B", fontsize=8.6, subsize=7.2)
    _box(ax, 0.635, 0.30, 0.315, 0.155, "L_reg  (Floater Suppression)", "0.5·α + 0.5·H_bin(α)  +  ReLU(s_max / s_mid - 6)", fc="#FDF2F8", ec="#DB2777", tc="#831843", fontsize=8.6, subsize=7.2)
    _box(ax, 0.635, 0.09, 0.315, 0.155, "L_rgb  (Photometric Loss)", "(1 - 0.2)·L1(I_pred, I_gt) + 0.2·(1 - SSIM)", fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A", fontsize=8.6, subsize=7.2)

    # Arrows (cleanly routed with zero text crossings!)
    _arrow(ax, 0.165, 0.58, 0.215, 0.76, color="#D97706")
    _arrow(ax, 0.165, 0.47, 0.215, 0.39, color="#16A34A")

    _arrow(ax, 0.395, 0.77, 0.635, 0.81, color="#D97706", rad=-0.03)
    _arrow(ax, 0.395, 0.46, 0.44, 0.59, color="#7C3AED")
    _arrow(ax, 0.395, 0.31, 0.44, 0.24, color="#475569")

    _arrow(ax, 0.57, 0.62, 0.635, 0.77, color="#EA580C")
    _arrow(ax, 0.57, 0.58, 0.635, 0.59, color="#059669")
    # Route L_reg cleanly through the horizontal corridor y=0.415 between Depth->Disp and Rendered RGB
    _arrow(ax, 0.395, 0.40, 0.635, 0.38, color="#DB2777", rad=0.0)
    _arrow(ax, 0.57, 0.21, 0.635, 0.17, color="#2563EB")

    # Small feedback annotation cleanly below boxes
    _arrow(ax, 0.70, 0.075, 0.295, 0.215, color="#1E293B", lw=1.25, rad=-0.16)
    ax.text(0.49, 0.02, "Differentiable backprop  →  Adam + DefaultStrategy (clone / split / prune)",
            ha="center", va="center", fontsize=7.6, color="#334155", style="italic")

    # Bottom-left key badge
    ax.text(0.02, 0.11, "Zero extra inference cost:\nDepth V2 runs offline once;\nreal-time FPS matches/beats 3DGS.",
            ha="left", va="center", fontsize=7.4, color="#475569",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#CBD5E1", lw=0.9))

    fig.savefig(OUT_DIR / "fig1_pipeline.png", dpi=260, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def _load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def build_fig2_qualitative() -> None:
    specs = [
        ("horns", "b0_vanilla_v9", "ours_full_v9", "LLFF: horns (9v)\n20.32 -> 22.56 dB\n(+2.24 dB)"),
        ("chair", "b0_vanilla_v9", "ours_full_v9", "Blender: chair (9v)\n18.69 -> 25.34 dB\n(+6.65 dB)"),
        ("desk2", "b0_vanilla_sparse10", "ours_full_sparse10", "Custom: desk2 (10v)\n27.36 -> 29.07 dB\n(+1.71 dB)"),
    ]
    col_titles = [
        "Ground Truth",
        "Vanilla 3DGS (RGB)",
        "GeoSparse-3DGS (RGB)",
        "Vanilla Disparity",
        "GeoSparse Disparity",
    ]
    fig, axes = plt.subplots(3, 5, figsize=(13.2, 6.5), dpi=300, constrained_layout=True)

    for r, (scene, b_dir, o_dir, rlabel) in enumerate(specs):
        imgs = [
            _load_rgb(SAMPLES_DIR / scene / o_dir / "test_000_gt.png"),
            _load_rgb(SAMPLES_DIR / scene / b_dir / "test_000_rgb.png"),
            _load_rgb(SAMPLES_DIR / scene / o_dir / "test_000_rgb.png"),
            _load_rgb(SAMPLES_DIR / scene / b_dir / "test_000_depth.png"),
            _load_rgb(SAMPLES_DIR / scene / o_dir / "test_000_depth.png"),
        ]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#CBD5E1")
                sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(rlabel, fontsize=8.8, fontweight="bold", labelpad=6, color="#0F172A")

    fig.savefig(OUT_DIR / "fig2_qualitative.png", dpi=180, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def build_fig3_sparsity_and_ablation() -> None:
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))

    # Panel (a): Exp 1 mean PSNR across 5 public scenes
    g1 = defaultdict(list)
    for r in rows:
        if r["exp"] != "exp1_sparse":
            continue
        vk = "Dense" if int(r["n_views_requested"]) <= 0 else r["n_views"]
        g1[(vk, r["method_name"])].append(float(r["psnr"]))

    views_x = ["6 views", "9 views", "12 views", "Dense\n(Upper Bound)"]
    v_keys = ["6", "9", "12", "Dense"]
    van_psnr = [np.mean(g1[(k, "b0_vanilla")]) for k in v_keys]
    our_psnr = [np.mean(g1[(k, "ours_full")]) for k in v_keys[:3]]

    # Panel (b): Exp 2 mean PSNR & #Gaussians at 9 views
    g2_p, g2_gs = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["exp"] == "exp2_ablation":
            g2_p[r["method_name"]].append(float(r["psnr"]))
            g2_gs[r["method_name"]].append(float(r["num_gaussians"]) / 1000.0)

    order = ["b0_vanilla", "b1_naive_l1", "a1_pearson", "a2_smooth", "ours_full"]
    labels = ["B0\nVanilla", "B1\nNaive L1", "A1\nPearson", "A2\n+Smooth", "Ours\nFull"]
    p_vals = [np.mean(g2_p[m]) for m in order]
    gs_vals = [np.mean(g2_gs[m]) for m in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), dpi=300, constrained_layout=True)

    # Plot (a)
    xs = np.arange(len(views_x))
    ax1.plot(xs, van_psnr, marker="o", linewidth=2.3, markersize=7, color="#64748B", label="Vanilla 3DGS (B0)")
    ax1.plot(xs[:3], our_psnr, marker="s", linewidth=2.6, markersize=7.5, color="#0D9488", label="GeoSparse-3DGS (Ours)")
    for i, (vp, op) in enumerate(zip(van_psnr[:3], our_psnr)):
        gain = round(op, 2) - round(vp, 2)
        ax1.annotate(f"+{gain:.2f} dB", (i, op), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=8.3, fontweight="bold", color="#0F766E")
        ax1.annotate(f"{vp:.2f}", (i, vp), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=7.6, color="#475569")
    ax1.annotate(f"{van_psnr[3]:.2f}", (3, van_psnr[3]), textcoords="offset points", xytext=(0, -14),
                 ha="center", fontsize=7.8, color="#475569")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(views_x, fontsize=9)
    ax1.set_ylabel("Mean PSNR (dB) ↑", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Sparsity Scaling (5 Public Scenes Avg.)", fontsize=10, fontweight="bold", pad=8)
    ax1.set_ylim(17.5, 31.8)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5, loc="upper left")

    # Plot (b)
    xb = np.arange(len(order))
    colors = ["#64748B", "#DC2626", "#D97706", "#2563EB", "#0D9488"]
    bars = ax2.bar(xb, p_vals, width=0.58, color=colors, edgecolor="white", linewidth=0.8)
    for b, pv in zip(bars, p_vals):
        ax2.text(b.get_x() + b.get_width() / 2, pv + 0.28, f"{pv:.2f}", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#0F172A")
    ax2.annotate("-3.79 dB\ncollapse!", xy=(1, p_vals[1]), xytext=(1.0, 15.8),
                 ha="center", fontsize=7.3, fontweight="bold", color="#FFFFFF")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylabel("Mean PSNR (dB) ↑", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(14.8, 26.2)
    ax2.set_title("(b) 9-View Component Ablation & #Gaussians", fontsize=10, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    # Secondary axis: #Gaussians
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xb, gs_vals, color="#0F172A", marker="D", markersize=5.5, linestyle="--", linewidth=1.4, label="#Gaussians (k) ↓")
    ax2_r.set_ylabel("#Gaussians (k) ↓", fontsize=9, fontweight="bold", color="#0F172A")
    ax2_r.set_ylim(265, 345)
    ax2_r.tick_params(axis="y", labelsize=8)
    ax2_r.annotate(f"Lowest: {gs_vals[-1]:.1f}k", (4, gs_vals[-1]), textcoords="offset points",
                   xytext=(-4, -18), ha="right", fontsize=7.4, fontweight="bold", color="#0F766E",
                   bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#0D9488", lw=0.8, alpha=0.95))
    ax2_r.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8)

    fig.savefig(OUT_DIR / "fig3_sparsity_and_ablation.png", dpi=260, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def build_fig4_ablation_and_failures() -> None:
    fig = plt.figure(figsize=(13.2, 6.2), dpi=300, constrained_layout=True)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.12])

    # Top 2 rows: 5-variant visual ablation on horns + GT
    ab_cols = [
        ("GT", SAMPLES_DIR / "horns" / "ours_full_v9" / "test_000_gt.png", None),
        ("B0: Vanilla\n20.32 dB", SAMPLES_DIR / "horns" / "b0_vanilla_v9" / "test_000_rgb.png", SAMPLES_DIR / "horns" / "b0_vanilla_v9" / "test_000_depth.png"),
        ("B1: Naive L1\n16.00 dB (-4.32)", SAMPLES_DIR / "horns" / "b1_naive_l1_v9" / "test_000_rgb.png", SAMPLES_DIR / "horns" / "b1_naive_l1_v9" / "test_000_depth.png"),
        ("A1: Pearson\n22.71 dB", SAMPLES_DIR / "horns" / "a1_pearson_v9" / "test_000_rgb.png", SAMPLES_DIR / "horns" / "a1_pearson_v9" / "test_000_depth.png"),
        ("A2: +Smooth\n22.80 dB", SAMPLES_DIR / "horns" / "a2_smooth_v9" / "test_000_rgb.png", SAMPLES_DIR / "horns" / "a2_smooth_v9" / "test_000_depth.png"),
        ("Ours: Full\n22.56 dB", SAMPLES_DIR / "horns" / "ours_full_v9" / "test_000_rgb.png", SAMPLES_DIR / "horns" / "ours_full_v9" / "test_000_depth.png"),
    ]
    for c, (title, rgb_p, dep_p) in enumerate(ab_cols):
        ax_top = fig.add_subplot(gs[0, c])
        ax_top.imshow(_load_rgb(rgb_p))
        ax_top.set_title(title, fontsize=8.4, fontweight="bold", pad=4,
                         color="#B91C1C" if "Naive" in title else ("#0F766E" if "Ours" in title else "#0F172A"))
        ax_top.set_xticks([]); ax_top.set_yticks([])
        if c == 0:
            ax_top.set_ylabel("(a) horns 9v\nRGB", fontsize=8.4, fontweight="bold")

        ax_bot = fig.add_subplot(gs[1, c])
        if dep_p is None:
            ax_bot.axis("off")
            ax_bot.text(0.5, 0.5, "Visual\nAblation\n(Disparity)\n\nB1 collapses\ndepth order",
                        ha="center", va="center", fontsize=8.0, color="#334155")
        else:
            ax_bot.imshow(_load_rgb(dep_p))
            ax_bot.set_xticks([]); ax_bot.set_yticks([])
            if c == 1:
                ax_bot.set_ylabel("Disparity", fontsize=8.4, fontweight="bold")

    # Bottom row: Failure cases on self-captured real scenes (desk2 & desk1)
    fail_panels = [
        ("desk2: GT", SAMPLES_DIR / "desk2" / "ours_full_sparse10" / "test_000_gt.png"),
        ("desk2: Ours RGB", SAMPLES_DIR / "desk2" / "ours_full_sparse10" / "test_000_rgb.png"),
        ("desk2: |RGB - GT|\n(glass & acrylic box)", SAMPLES_DIR / "desk2" / "ours_full_sparse10" / "test_000_err.png"),
        ("desk1: GT", SAMPLES_DIR / "desk1" / "ours_full_sparse10" / "test_000_gt.png"),
        ("desk1: Ours RGB", SAMPLES_DIR / "desk1" / "ours_full_sparse10" / "test_000_rgb.png"),
        ("desk1: |RGB - GT|\n(edges & occlusion)", SAMPLES_DIR / "desk1" / "ours_full_sparse10" / "test_000_err.png"),
    ]
    for c, (ftitle, fp) in enumerate(fail_panels):
        ax_f = fig.add_subplot(gs[2, c])
        ax_f.imshow(_load_rgb(fp))
        ax_f.set_title(ftitle, fontsize=8.0, fontweight="bold", pad=3)
        ax_f.set_xticks([]); ax_f.set_yticks([])
        if c == 0:
            ax_f.set_ylabel("(b) Failure Cases", fontsize=8.4, fontweight="bold")

    fig.savefig(OUT_DIR / "fig4_ablation_and_failures.png", dpi=180, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_pipeline()
    build_fig2_qualitative()
    build_fig3_sparsity_and_ablation()
    build_fig4_ablation_and_failures()
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"[OK] {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
