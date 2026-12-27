"""Core GeoSparse-3DGS training script built on gsplat 1.5.3.

Supports:
  - Datasets: NeRF Synthetic (blender), LLFF (llff), Custom COLMAP (colmap)
  - Losses: RGB (L1 + D-SSIM), Naive L1 depth, Global+Patch Pearson disparity,
    edge-aware smoothness, binary opacity entropy, scale anisotropy penalty,
    and cosine depth weight annealing.
  - Outputs: checkpoint.pt, point_cloud.ply, metrics.json, and qualitative renders
    (GT, RGB, plasma depth, error heatmap, plus raw .npz arrays for 4-col plots).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import gsplat
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from gsplat.strategy import DefaultStrategy
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.cm as cm

# Allow running both as `python -m src.train_gs` and `python src/train_gs.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import (
    CameraView,
    SceneData,
    load_blender_scene,
    load_colmap_scene,
    load_llff_scene,
)
from src.losses import (
    edge_aware_smoothness_loss,
    get_depth_weight,
    naive_l1_depth_loss,
    opacity_entropy_loss,
    pearson_depth_loss,
    rgb_loss,
    scale_anisotropy_loss,
)
from src.metrics import Evaluator, benchmark_fps

SH_C0 = 0.28209479177387814


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load YAML config with optional single-level `_base_` inheritance."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_rel = cfg.pop("_base_", None)
    if base_rel:
        base_path = path.parent / base_rel
        with open(base_path, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}
        base_cfg.update(cfg)
        cfg = base_cfg
    return cfg


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / SH_C0


def _knn_init_scales(points: np.ndarray, scene_scale: float) -> np.ndarray:
    """Initialize log-scales from 3-NN distance (standard 3DGS heuristic)."""
    if len(points) >= 4:
        tree = cKDTree(points)
        dists, _ = tree.query(points, k=4)
        mean_d = dists[:, 1:].mean(axis=1)
        mean_d = np.clip(mean_d, 1e-4 * scene_scale, 0.2 * scene_scale)
    else:
        mean_d = np.full((len(points),), 0.02 * scene_scale, dtype=np.float32)
    return np.repeat(np.log(mean_d)[:, None], 3, axis=1).astype(np.float32)


def init_splats_and_optimizers(
    scene: SceneData, cfg: Dict[str, Any], device: torch.device
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Adam]]:
    """Create gsplat ParameterDict and per-attribute Adam optimizers."""
    pts = scene.init_points
    cols = np.clip(scene.init_colors, 0.0, 1.0)
    n = len(pts)

    sh_degree = int(cfg.get("sh_degree", 3))
    num_sh_rest = (sh_degree + 1) ** 2 - 1

    log_scales = _knn_init_scales(pts, scene.scene_scale)
    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0  # identity quaternion (w, x, y, z)
    opacities = np.full((n,), float(np.log(0.1 / 0.9)), dtype=np.float32)  # logit(0.1)

    sh0 = rgb_to_sh0(torch.from_numpy(cols)).unsqueeze(1)  # (N, 1, 3)
    shN = torch.zeros((n, num_sh_rest, 3), dtype=torch.float32)

    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(pts).to(device)),
            "scales": torch.nn.Parameter(torch.from_numpy(log_scales).to(device)),
            "quats": torch.nn.Parameter(torch.from_numpy(quats).to(device)),
            "opacities": torch.nn.Parameter(torch.from_numpy(opacities).to(device)),
            "sh0": torch.nn.Parameter(sh0.to(device)),
            "shN": torch.nn.Parameter(shN.to(device)),
        }
    )

    lr_map = {
        "means": float(cfg["means_lr"]) * scene.scene_scale,
        "scales": float(cfg["scales_lr"]),
        "quats": float(cfg["quats_lr"]),
        "opacities": float(cfg["opacities_lr"]),
        "sh0": float(cfg["sh0_lr"]),
        "shN": float(cfg["shN_lr"]),
    }
    optimizers = {
        name: torch.optim.Adam([splats[name]], lr=lr, eps=1e-15)
        for name, lr in lr_map.items()
    }
    return splats, optimizers


def get_means_lr(step: int, max_steps: int, lr_init: float, lr_final: float) -> float:
    """Log-linear decay schedule for Gaussian 3D positions."""
    t = min(1.0, max(0.0, step / max(1, max_steps)))
    return math.exp(math.log(lr_init) * (1.0 - t) + math.log(lr_final) * t)


def render_view(
    splats: torch.nn.ParameterDict,
    view: CameraView,
    active_sh_degree: int,
    bg_color: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Render RGB, Expected Depth, and Alpha via gsplat 1.5.3 `RGB+ED` mode.

    NOTE: We intentionally omit `backgrounds` inside `gsplat.rasterization` and
    composite manually so 4-channel RGB+ED never hits a channel-mismatch error.
    """
    viewmat = torch.from_numpy(view.w2c).to(device).unsqueeze(0)  # (1, 4, 4)
    K = torch.from_numpy(view.K).to(device).unsqueeze(0)  # (1, 3, 3)
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)  # (N, K, 3)

    renders, alphas, info = gsplat.rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=torch.exp(splats["scales"].clamp(min=-12.0, max=6.0)),
        opacities=torch.sigmoid(splats["opacities"]),
        colors=colors,
        viewmats=viewmat,
        Ks=K,
        width=view.width,
        height=view.height,
        sh_degree=active_sh_degree,
        render_mode="RGB+ED",
        packed=False,
    )
    rgb = renders[0, ..., :3] + (1.0 - alphas[0]) * bg_color
    depth = renders[0, ..., 3]  # (H, W) expected depth (larger = farther)
    alpha = alphas[0, ..., 0]   # (H, W) accumulated opacity
    return rgb, depth, alpha, info


def save_ply(splats: torch.nn.ParameterDict, out_path: Path) -> None:
    """Export trained Gaussians to a standard 3DGS .ply file."""
    xyz = splats["means"].detach().cpu().numpy()
    normals = np.zeros_like(xyz)
    f_dc = splats["sh0"].detach().transpose(1, 2).flatten(start_dim=1).cpu().numpy()
    f_rest = splats["shN"].detach().transpose(1, 2).flatten(start_dim=1).cpu().numpy()
    opac = splats["opacities"].detach().unsqueeze(1).cpu().numpy()
    scale = splats["scales"].detach().cpu().numpy()
    rot = splats["quats"].detach().cpu().numpy()

    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(f_dc.shape[1])]
    names += [f"f_rest_{i}" for i in range(f_rest.shape[1])]
    names += ["opacity"]
    names += [f"scale_{i}" for i in range(scale.shape[1])]
    names += [f"rot_{i}" for i in range(rot.shape[1])]

    dtype_full = [(n, "f4") for n in names]
    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attrs = np.concatenate([xyz, normals, f_dc, f_rest, opac, scale, rot], axis=1)
    elements[:] = list(map(tuple, attrs))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(out_path))


def _colorize(arr: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> np.ndarray:
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    rgb = matplotlib.colormaps[cmap_name](norm)[..., :3]
    return (rgb * 255.0).astype(np.uint8)


def _save_png_rgb(path: Path, rgb_uint8: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def evaluate_and_save(
    splats: torch.nn.ParameterDict,
    scene: SceneData,
    evaluator: Evaluator,
    active_sh_degree: int,
    bg_color: torch.Tensor,
    device: torch.device,
    save_renders: bool = False,
    render_dir: Path | None = None,
    max_saved_views: int = 8,
) -> Dict[str, float]:
    """Evaluate all held-out test views and optionally export qualitative renders."""
    psnrs, ssims, lpipss = [], [], []
    if save_renders and render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        raw_dir = render_dir / "raw_arrays"
        raw_dir.mkdir(parents=True, exist_ok=True)

    for idx, view in enumerate(scene.test_views):
        pred_rgb, pred_depth, pred_alpha, _ = render_view(
            splats, view, active_sh_degree, bg_color, device
        )
        gt_rgb = torch.from_numpy(view.image).to(device)
        m = evaluator.compute_metrics(pred_rgb, gt_rgb)
        psnrs.append(m["psnr"])
        ssims.append(m["ssim"])
        lpipss.append(m["lpips"])

        if save_renders and render_dir is not None and idx < max_saved_views:
            gt_np = (gt_rgb.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
            rgb_np = (pred_rgb.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
            dep_np = pred_depth.cpu().numpy()
            alp_np = pred_alpha.cpu().numpy()
            err_np = np.abs(rgb_np.astype(np.float32) - gt_np.astype(np.float32)).mean(axis=-1)

            valid = dep_np[alp_np > 0.5]
            if len(valid) > 10:
                vmin, vmax = float(np.percentile(valid, 2)), float(np.percentile(valid, 98))
            else:
                vmin, vmax = float(dep_np.min()), float(dep_np.max())
            # Display inverse depth (closer = brighter yellow/red) for intuitive readability
            disp_vis = 1.0 / (np.clip(dep_np, 1e-3, None) + 1e-4)
            dv = disp_vis[alp_np > 0.5]
            if len(dv) > 10:
                dmin, dmax = float(np.percentile(dv, 2)), float(np.percentile(dv, 98))
            else:
                dmin, dmax = float(disp_vis.min()), float(disp_vis.max())

            dep_u8 = _colorize(disp_vis, "plasma", dmin, dmax)
            err_u8 = _colorize(err_np, "inferno", 0.0, 64.0)

            _save_png_rgb(render_dir / f"test_{idx:03d}_gt.png", gt_np)
            _save_png_rgb(render_dir / f"test_{idx:03d}_rgb.png", rgb_np)
            _save_png_rgb(render_dir / f"test_{idx:03d}_depth.png", dep_u8)
            _save_png_rgb(render_dir / f"test_{idx:03d}_err.png", err_u8)

            np.savez_compressed(
                str(raw_dir / f"test_{idx:03d}.npz"),
                gt=gt_np,
                rgb=rgb_np,
                depth=dep_np.astype(np.float16),
                alpha=alp_np.astype(np.float16),
                err=err_np.astype(np.float16),
            )

    return {
        "psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "ssim": float(np.mean(ssims)) if ssims else 0.0,
        "lpips": float(np.mean(lpipss)) if lpipss else 0.0,
    }


def load_scene_by_type(args) -> SceneData:
    scene_dir = Path(args.scene_dir)
    if args.dataset_type == "blender":
        return load_blender_scene(
            scene_dir, n_views=args.n_views, downscale=args.downscale, seed=args.seed
        )
    if args.dataset_type == "llff":
        return load_llff_scene(
            scene_dir, n_views=args.n_views, factor=args.llff_factor, seed=args.seed
        )
    if args.dataset_type == "colmap":
        return load_colmap_scene(
            scene_dir,
            split_name=args.split_name,
            n_views=args.n_views if args.n_views > 0 else None,
            seed=args.seed,
        )
    raise ValueError(f"Unknown dataset_type: {args.dataset_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GeoSparse-3DGS on a single scene.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--dataset_type", type=str, required=True, choices=["blender", "llff", "colmap"]
    )
    parser.add_argument("--scene_dir", type=str, required=True, help="Scene directory path.")
    parser.add_argument("--n_views", type=int, default=9, help="Sparse views (<=0 for dense).")
    parser.add_argument("--split_name", type=str, default="train_sparse_10", help="COLMAP split.")
    parser.add_argument("--downscale", type=int, default=1, help="Blender downscale factor.")
    parser.add_argument("--llff_factor", type=int, default=4, help="LLFF images_<factor>.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override config max_steps.")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    parser.add_argument("--no_save_ckpt", action="store_true", help="Skip saving checkpoint.pt.")
    parser.add_argument("--no_save_ply", action="store_true", help="Skip saving point_cloud.ply.")
    args = parser.parse_args()

    cfg = load_yaml_config(Path(args.config))
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.seed is not None:
        cfg["seed"] = args.seed
    args.seed = int(cfg["seed"])

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = load_scene_by_type(args)
    depth_loss_type = str(cfg.get("depth_loss_type", "none"))
    has_depths = sum(1 for v in scene.train_views if v.mono_disp is not None)
    if depth_loss_type != "none" and has_depths < len(scene.train_views):
        print(
            f"[WARN] Only {has_depths}/{len(scene.train_views)} train views have cached "
            f"Depth-Anything-V2 maps! Run `python -m src.datasets.preprocess_depth "
            f"--scene_dir {args.scene_dir}` first for depth supervision."
        )

    print(
        f"=== [{cfg['method_name']}] scene={scene.name} ({args.dataset_type}) "
        f"| train={len(scene.train_views)} test={len(scene.test_views)} "
        f"| init_pts={len(scene.init_points)} scale={scene.scene_scale:.2f} "
        f"| steps={cfg['max_steps']} ==="
    )

    # Pre-move training views to GPU for maximum 4090D throughput (tiny memory footprint)
    train_gpu: List[Dict[str, Any]] = []
    for v in scene.train_views:
        train_gpu.append(
            {
                "view": v,
                "gt_rgb": torch.from_numpy(v.image).to(device),
                "gt_mask": torch.from_numpy(v.mask).to(device) if v.mask is not None else None,
                "mono_disp": (
                    torch.from_numpy(v.mono_disp).to(device) if v.mono_disp is not None else None
                ),
            }
        )

    bg_val = 1.0 if scene.white_bg else 0.0
    bg_color = torch.full((3,), bg_val, dtype=torch.float32, device=device)

    splats, optimizers = init_splats_and_optimizers(scene, cfg, device)
    strategy = DefaultStrategy(
        refine_start_iter=int(cfg["refine_start_iter"]),
        refine_stop_iter=int(cfg["refine_stop_iter"]),
        refine_every=int(cfg["refine_every"]),
        reset_every=int(cfg["reset_every"]),
        grow_grad2d=float(cfg["grow_grad2d"]),
        grow_scale3d=float(cfg["grow_scale3d"]),
        prune_opa=float(cfg["prune_opa"]),
        prune_scale3d=float(cfg["prune_scale3d"]),
        absgrad=bool(cfg.get("absgrad", False)),
        verbose=False,
    )
    strategy.check_sanity(splats, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene.scene_scale)

    evaluator = Evaluator(device)
    max_steps = int(cfg["max_steps"])
    max_sh_degree = int(cfg.get("sh_degree", 3))
    sh_interval = int(cfg.get("sh_increase_interval", 1000))
    means_lr_init = float(cfg["means_lr"]) * scene.scene_scale
    means_lr_final = float(cfg["means_lr_final"]) * scene.scene_scale
    eval_steps = set(int(s) for s in cfg.get("eval_steps", []))
    eval_steps.add(max_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    eval_history: List[Dict[str, Any]] = []
    order: List[int] = []

    pbar = tqdm(range(1, max_steps + 1), desc=f"{scene.name}/{cfg['method_name']}")
    for step in pbar:
        if not order:
            order = torch.randperm(len(train_gpu)).tolist()
        item = train_gpu[order.pop()]
        view: CameraView = item["view"]
        gt_rgb: torch.Tensor = item["gt_rgb"]
        gt_mask = item["gt_mask"]
        mono_disp = item["mono_disp"]

        active_sh = min(max_sh_degree, (step - 1) // max(1, sh_interval))

        # Update means learning rate (log-linear decay)
        cur_means_lr = get_means_lr(step, max_steps, means_lr_init, means_lr_final)
        for pg in optimizers["means"].param_groups:
            pg["lr"] = cur_means_lr

        # 1) Forward pass via gsplat 1.5.3
        pred_rgb, pred_depth, pred_alpha, info = render_view(
            splats, view, active_sh, bg_color, device
        )

        # 2) Pre-backward strategy hook
        strategy.step_pre_backward(
            params=splats, optimizers=optimizers, state=strategy_state, step=step, info=info
        )

        # 3) Compute GeoSparse-3DGS total loss
        loss_rgb = rgb_loss(pred_rgb, gt_rgb, ssim_weight=float(cfg["ssim_weight"]))
        total_loss = loss_rgb

        # Valid pixel mask: rendered opacity > 0.5 intersected with foreground mask (Blender)
        valid_mask = (pred_alpha.detach() > 0.5).float()
        if gt_mask is not None:
            valid_mask = valid_mask * gt_mask

        # Depth prior loss (H1) with optional cosine annealing (H3)
        lam_depth = get_depth_weight(
            step=step,
            max_steps=max_steps,
            base_weight=float(cfg.get("lambda_depth", 0.0)),
            anneal=bool(cfg.get("depth_anneal", False)),
            start_frac=float(cfg.get("anneal_start_frac", 0.5)),
            min_factor=float(cfg.get("anneal_min_factor", 0.1)),
        )
        loss_depth_val = 0.0
        if (
            depth_loss_type != "none"
            and lam_depth > 0.0
            and mono_disp is not None
            and step >= int(cfg.get("depth_start_iter", 0))
        ):
            if depth_loss_type == "naive_l1":
                l_dep = naive_l1_depth_loss(pred_depth, mono_disp, valid_mask)
            elif depth_loss_type == "pearson":
                l_dep = pearson_depth_loss(
                    pred_depth,
                    mono_disp,
                    valid_mask,
                    patch_size=int(cfg.get("patch_size", 64)),
                    num_patches=int(cfg.get("num_patches", 16)),
                )
            else:
                raise ValueError(f"Unknown depth_loss_type: {depth_loss_type}")
            total_loss = total_loss + lam_depth * l_dep
            loss_depth_val = float(l_dep.item())

        # Edge-aware depth smoothness (H2), annealed alongside depth when enabled
        lam_smooth = get_depth_weight(
            step=step,
            max_steps=max_steps,
            base_weight=float(cfg.get("lambda_smooth", 0.0)),
            anneal=bool(cfg.get("depth_anneal", False)),
            start_frac=float(cfg.get("anneal_start_frac", 0.5)),
            min_factor=float(cfg.get("anneal_min_factor", 0.1)),
        )
        if lam_smooth > 0.0 and step >= int(cfg.get("depth_start_iter", 0)):
            l_sm = edge_aware_smoothness_loss(
                pred_depth, gt_rgb, valid_mask, gamma=float(cfg.get("smooth_gamma", 10.0))
            )
            total_loss = total_loss + lam_smooth * l_sm

        # Floater suppression regularizers (H3)
        if step >= int(cfg.get("reg_start_iter", 1000)):
            lam_opa = float(cfg.get("lambda_opacity", 0.0))
            if lam_opa > 0.0:
                total_loss = total_loss + lam_opa * opacity_entropy_loss(splats["opacities"])
            lam_aniso = float(cfg.get("lambda_aniso", 0.0))
            if lam_aniso > 0.0:
                total_loss = total_loss + lam_aniso * scale_anisotropy_loss(
                    splats["scales"], max_ratio=float(cfg.get("aniso_max_ratio", 10.0))
                )

        # 4) Backward pass
        total_loss.backward()

        # 5) Optimizer step
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        # 6) Post-backward strategy hook (clone / split / prune / opacity reset)
        strategy.step_post_backward(
            params=splats,
            optimizers=optimizers,
            state=strategy_state,
            step=step,
            info=info,
            packed=False,
        )

        if step % 200 == 0 or step == max_steps:
            pbar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                dep=f"{loss_depth_val:.3f}",
                n_gs=splats["means"].shape[0],
            )

        if step in eval_steps:
            is_final = step == max_steps
            em = evaluate_and_save(
                splats=splats,
                scene=scene,
                evaluator=evaluator,
                active_sh_degree=active_sh,
                bg_color=bg_color,
                device=device,
                save_renders=is_final,
                render_dir=out_dir / "renders" if is_final else None,
            )
            em["step"] = step
            em["num_gaussians"] = int(splats["means"].shape[0])
            eval_history.append(em)
            print(
                f"  [Eval @{step}] PSNR={em['psnr']:.2f} SSIM={em['ssim']:.4f} "
                f"LPIPS={em['lpips']:.4f} #GS={em['num_gaussians']}"
            )

    train_time_sec = float(time.perf_counter() - t_start)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if torch.cuda.is_available()
        else 0.0
    )

    # Measure steady-state rendering FPS across held-out test views
    final_sh = min(max_sh_degree, (max_steps - 1) // max(1, sh_interval))
    render_fps = benchmark_fps(
        lambda i: render_view(splats, scene.test_views[i], final_sh, bg_color, device),
        num_views=len(scene.test_views),
    )

    final_metrics = eval_history[-1]
    summary = {
        "method_name": cfg["method_name"],
        "scene": scene.name,
        "dataset_type": args.dataset_type,
        "n_views": len(scene.train_views),
        "n_views_requested": args.n_views,
        "split_name": args.split_name if args.dataset_type == "colmap" else None,
        "n_test_views": len(scene.test_views),
        "psnr": final_metrics["psnr"],
        "ssim": final_metrics["ssim"],
        "lpips": final_metrics["lpips"],
        "num_gaussians": int(splats["means"].shape[0]),
        "peak_vram_mb": peak_vram_mb,
        "render_fps": render_fps,
        "train_time_sec": train_time_sec,
        "eval_history": eval_history,
        "config": cfg,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.no_save_ckpt:
        ckpt = {
            "splats": {k: v.detach().cpu() for k, v in splats.items()},
            "sh_degree": final_sh,
            "white_bg": scene.white_bg,
            "scene_scale": scene.scene_scale,
            "config": cfg,
        }
        torch.save(ckpt, str(out_dir / "checkpoint.pt"))

    if not args.no_save_ply:
        save_ply(splats, out_dir / "point_cloud.ply")

    print(
        f"[DONE] {scene.name}/{cfg['method_name']} -> "
        f"PSNR={summary['psnr']:.2f} SSIM={summary['ssim']:.4f} LPIPS={summary['lpips']:.4f} "
        f"#GS={summary['num_gaussians']} FPS={summary['render_fps']:.1f} "
        f"VRAM={summary['peak_vram_mb']:.0f}MB Time={summary['train_time_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
