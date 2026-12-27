"""Aggregate outputs/**/metrics.json into CSV, CVPR LaTeX/MD tables, and figures.

Generates:
  - outputs/metrics_summary.csv
  - outputs/tables/exp1_sparse.{md,tex}
  - outputs/tables/exp2_ablation.{md,tex}
  - outputs/tables/exp3_custom.{md,tex}
  - outputs/figures/ablation_bar.png
  - outputs/figures/compare_<scene>_v9.png  (4-column qualitative comparison strip)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_all_metrics(outputs_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in sorted(outputs_dir.rglob("metrics.json")):
        rel = p.relative_to(outputs_dir)
        exp = rel.parts[0] if len(rel.parts) >= 2 else "misc"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["exp"] = exp
        data["run_dir"] = str(p.parent)
        records.append(data)
    return records


def save_csv(records: List[Dict[str, Any]], out_path: Path) -> None:
    fields = [
        "exp", "scene", "dataset_type", "method_name", "n_views", "n_views_requested",
        "split_name", "psnr", "ssim", "lpips", "num_gaussians", "render_fps",
        "peak_vram_mb", "train_time_sec", "run_dir",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)
    print(f"[OK] Saved CSV -> {out_path}")


def _write_md_and_tex(stem: Path, title: str, headers: List[str], rows: List[List[str]]) -> None:
    # Markdown
    md_lines = [f"# {title}", "", "| " + " | ".join(headers) + " |"]
    md_lines.append("| " + " | ".join([":---"] + ["---:" for _ in headers[1:]]) + " |")
    for row in rows:
        md_lines.append("| " + " | ".join(row) + " |")
    stem.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # CVPR LaTeX table
    align = "l" + "r" * (len(headers) - 1)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{title}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(h.replace("#", "\\#").replace("_", "\\_") for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        esc = [c.replace("#", "\\#").replace("_", "\\_") for c in row]
        tex_lines.append(" & ".join(esc) + " \\\\")
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    stem.with_suffix(".tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def build_exp1_table(records: List[Dict[str, Any]], tables_dir: Path) -> None:
    sub = [r for r in records if r["exp"] == "exp1_sparse"]
    if not sub:
        return
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in sub:
        v_key = "Dense" if int(r.get("n_views_requested", r["n_views"])) <= 0 else f"{r['n_views']}"
        grouped[(v_key, r["method_name"])].append(r)

    order = [("6", "b0_vanilla"), ("6", "ours_full"),
             ("9", "b0_vanilla"), ("9", "ours_full"),
             ("12", "b0_vanilla"), ("12", "ours_full"),
             ("Dense", "b0_vanilla")]
    headers = ["Views", "Method", "PSNR↑", "SSIM↑", "LPIPS↓", "#GS↓", "FPS↑"]
    rows = []
    for k in order:
        items = grouped.get(k, [])
        if not items:
            continue
        rows.append([
            k[0],
            k[1],
            f"{np.mean([x['psnr'] for x in items]):.2f}",
            f"{np.mean([x['ssim'] for x in items]):.4f}",
            f"{np.mean([x['lpips'] for x in items]):.4f}",
            f"{np.mean([x['num_gaussians'] for x in items]):.0f}",
            f"{np.mean([x['render_fps'] for x in items]):.1f}",
        ])
    _write_md_and_tex(
        tables_dir / "exp1_sparse",
        "Sparse-view comparison averaged across public scenes (Exp 1)",
        headers,
        rows,
    )
    print(f"[OK] Saved Exp 1 tables -> {tables_dir}/exp1_sparse.(md|tex)")


def build_exp2_table_and_plot(
    records: List[Dict[str, Any]], tables_dir: Path, figs_dir: Path
) -> None:
    sub = [r for r in records if r["exp"] == "exp2_ablation"]
    if not sub:
        return
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in sub:
        grouped[r["method_name"]].append(r)

    order = ["b0_vanilla", "b1_naive_l1", "a1_pearson", "a2_smooth", "ours_full"]
    labels = {
        "b0_vanilla": "B0: Vanilla 3DGS",
        "b1_naive_l1": "B1: + Naive L1 Depth",
        "a1_pearson": "A1: + Pearson Depth",
        "a2_smooth": "A2: + Edge Smooth",
        "ours_full": "Ours: + Opacity/Aniso + Anneal",
    }
    headers = ["Variant", "PSNR↑", "SSIM↑", "LPIPS↓", "#GS↓", "VRAM(MB)", "FPS↑"]
    rows = []
    psnr_vals, lpips_vals, names = [], [], []
    for m in order:
        items = grouped.get(m, [])
        if not items:
            continue
        p = float(np.mean([x["psnr"] for x in items]))
        s = float(np.mean([x["ssim"] for x in items]))
        lp = float(np.mean([x["lpips"] for x in items]))
        gs = float(np.mean([x["num_gaussians"] for x in items]))
        vr = float(np.mean([x["peak_vram_mb"] for x in items]))
        fps = float(np.mean([x["render_fps"] for x in items]))
        rows.append([labels.get(m, m), f"{p:.2f}", f"{s:.4f}", f"{lp:.4f}", f"{gs:.0f}", f"{vr:.0f}", f"{fps:.1f}"])
        psnr_vals.append(p)
        lpips_vals.append(lp)
        names.append(m)

    _write_md_and_tex(
        tables_dir / "exp2_ablation",
        "Component ablation at 9 sparse views averaged across public scenes (Exp 2)",
        headers,
        rows,
    )
    print(f"[OK] Saved Exp 2 tables -> {tables_dir}/exp2_ablation.(md|tex)")

    if len(names) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=200)
        x = np.arange(len(names))
        colors = ["#6c757d", "#d9534f", "#f0ad4e", "#5bc0de", "#2b8a3e"][: len(names)]
        axes[0].bar(x, psnr_vals, color=colors)
        axes[0].set_title("PSNR (dB) ↑")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].bar(x, lpips_vals, color=colors)
        axes[1].set_title("LPIPS ↓")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(figs_dir / "ablation_bar.png", bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved ablation plot -> {figs_dir}/ablation_bar.png")


def build_exp3_table(records: List[Dict[str, Any]], tables_dir: Path) -> None:
    sub = [r for r in records if r["exp"] == "exp3_custom"]
    if not sub:
        return
    headers = ["Scene", "Split", "Method", "PSNR↑", "SSIM↑", "LPIPS↓", "#GS↓", "FPS↑"]
    rows = []
    for r in sorted(sub, key=lambda d: (d["scene"], str(d.get("split_name", "")), d["method_name"])):
        rows.append([
            r["scene"],
            str(r.get("split_name") or f"v{r['n_views']}"),
            r["method_name"],
            f"{r['psnr']:.2f}",
            f"{r['ssim']:.4f}",
            f"{r['lpips']:.4f}",
            f"{r['num_gaussians']}",
            f"{r['render_fps']:.1f}",
        ])
    _write_md_and_tex(
        tables_dir / "exp3_custom",
        "Self-captured real scenes evaluation (Exp 3: New Data)",
        headers,
        rows,
    )
    print(f"[OK] Saved Exp 3 tables -> {tables_dir}/exp3_custom.(md|tex)")


def build_four_col_comparisons(outputs_dir: Path, figs_dir: Path) -> None:
    """Create 4-column strips: GT | Vanilla RGB/Depth | Ours RGB/Depth | Error Map."""
    for exp_name, b_name, o_name, tag in [
        ("exp1_sparse", "b0_vanilla_v9", "ours_full_v9", "v9"),
        ("exp3_custom", "b0_vanilla_sparse10", "ours_full_sparse10", "sparse10"),
        ("smoke", "b0_vanilla_v9", "ours_full_v9", "smoke_v9"),
    ]:
        exp_dir = outputs_dir / exp_name
        if not exp_dir.is_dir():
            continue
        for scene_dir in sorted(exp_dir.iterdir()):
            b_npz = scene_dir / b_name / "renders" / "raw_arrays" / "test_000.npz"
            o_npz = scene_dir / o_name / "renders" / "raw_arrays" / "test_000.npz"
            if not (b_npz.exists() and o_npz.exists()):
                continue
            b = np.load(str(b_npz))
            o = np.load(str(o_npz))
            gt = o["gt"]

            def _disp(npz_obj):
                dep = npz_obj["depth"].astype(np.float32)
                alp = npz_obj["alpha"].astype(np.float32)
                disp = 1.0 / (np.clip(dep, 1e-3, None) + 1e-4)
                vals = disp[alp > 0.5]
                if len(vals) > 10:
                    return disp, float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
                return disp, float(disp.min()), float(disp.max())

            bd, bmin, bmax = _disp(b)
            od, omin, omax = _disp(o)
            vmin, vmax = min(bmin, omin), max(bmax, omax)

            fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.2), dpi=180, constrained_layout=True)
            axes[0, 0].imshow(gt)
            axes[0, 0].set_title("Ground Truth")
            axes[0, 1].imshow(b["rgb"])
            axes[0, 1].set_title("Vanilla 3DGS (RGB)")
            axes[0, 2].imshow(o["rgb"])
            axes[0, 2].set_title("GeoSparse-3DGS (RGB)")
            im_err_b = axes[0, 3].imshow(b["err"].astype(np.float32), cmap="inferno", vmin=0, vmax=64)
            axes[0, 3].set_title("Vanilla |RGB - GT|")

            axes[1, 0].axis("off")
            axes[1, 0].text(
                0.5, 0.5,
                f"Scene: {scene_dir.name}\n({tag})\n\nShared Disparity\n& Error Scales",
                ha="center", va="center", fontsize=11,
            )
            axes[1, 1].imshow(bd, cmap="plasma", vmin=vmin, vmax=vmax)
            axes[1, 1].set_title("Vanilla Disparity")
            axes[1, 2].imshow(od, cmap="plasma", vmin=vmin, vmax=vmax)
            axes[1, 2].set_title("GeoSparse Disparity")
            axes[1, 3].imshow(o["err"].astype(np.float32), cmap="inferno", vmin=0, vmax=64)
            axes[1, 3].set_title("GeoSparse |RGB - GT|")

            for ax in axes.ravel():
                ax.set_xticks([])
                ax.set_yticks([])

            fig.colorbar(im_err_b, ax=axes[:, 3], shrink=0.82, pad=0.04, label="|RGB - GT| (0-64)")
            out_fig = figs_dir / f"compare_{scene_dir.name}_{tag}.png"
            fig.savefig(out_fig, bbox_inches="tight")
            plt.close(fig)
            print(f"[OK] Saved 4-col figure -> {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export tables and figures from experiment outputs.")
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.outputs_dir)
    tables_dir = out_dir / "tables"
    figs_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    records = load_all_metrics(out_dir)
    if not records:
        print(f"[WARN] No metrics.json found under {out_dir}")
        return

    save_csv(records, out_dir / "metrics_summary.csv")
    build_exp1_table(records, tables_dir)
    build_exp2_table_and_plot(records, tables_dir, figs_dir)
    build_exp3_table(records, tables_dir)
    build_four_col_comparisons(out_dir, figs_dir)


if __name__ == "__main__":
    main()
