"""Smooth camera-trajectory video renderer (single or side-by-side comparison)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import gsplat
import imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import load_blender_scene, load_colmap_scene, load_llff_scene


def load_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[Dict[str, torch.Tensor], int, bool]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    splats = {k: v.to(device) for k, v in ckpt["splats"].items()}
    sh_degree = int(ckpt.get("sh_degree", 3))
    white_bg = bool(ckpt.get("white_bg", False))
    return splats, sh_degree, white_bg


def _look_at(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build OpenCV world-to-camera matrix (forward = +Z, right = +X, down = +Y)."""
    fwd = target - cam_pos
    fwd = fwd / max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    c2w[:3, 3] = cam_pos
    return np.linalg.inv(c2w).astype(np.float32)


def generate_orbit_trajectory(
    ref_w2cs: List[np.ndarray],
    dataset_type: str,
    num_frames: int = 120,
) -> List[np.ndarray]:
    """Generate a smooth closed loop tailored to object-centric vs forward-facing scenes."""
    c2ws = np.stack([np.linalg.inv(w) for w in ref_w2cs], axis=0)
    centers = c2ws[:, :3, 3]
    mean_c = centers.mean(axis=0)
    mean_fwd = c2ws[:, :3, 2].mean(axis=0)
    mean_fwd = mean_fwd / max(np.linalg.norm(mean_fwd), 1e-8)
    mean_up = -c2ws[:, :3, 1].mean(axis=0)  # OpenCV -Y is up
    mean_up = mean_up / max(np.linalg.norm(mean_up), 1e-8)

    if dataset_type == "blender":
        # Full 360-degree orbit around origin at average training radius/elevation
        radius = float(np.linalg.norm(centers[:, :2], axis=1).mean())
        z_height = float(centers[:, 2].mean())
        target = np.zeros(3, dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        out = []
        for i in range(num_frames):
            ang = 2.0 * np.pi * i / num_frames
            pos = np.array(
                [radius * np.cos(ang), radius * np.sin(ang), z_height], dtype=np.float32
            )
            out.append(_look_at(pos, target, up))
        return out

    # LLFF / forward-facing custom: gentle spiral sway around mean camera pose
    right = c2ws[:, :3, 0].mean(axis=0)
    right = right / max(np.linalg.norm(right), 1e-8)
    spread_x = float(np.std((centers - mean_c) @ right)) * 0.9
    spread_y = float(np.std((centers - mean_c) @ mean_up)) * 0.9
    spread_x = max(spread_x, 0.05)
    spread_y = max(spread_y, 0.03)
    focus_dist = max(float(np.linalg.norm(centers - mean_c, axis=1).mean()) * 2.5, 2.0)
    target = mean_c + mean_fwd * focus_dist

    out = []
    for i in range(num_frames):
        ang = 2.0 * np.pi * i / num_frames
        pos = mean_c + right * (spread_x * np.cos(ang)) + mean_up * (spread_y * np.sin(ang))
        out.append(_look_at(pos.astype(np.float32), target.astype(np.float32), mean_up))
    return out


@torch.no_grad()
def render_frame(
    splats: Dict[str, torch.Tensor],
    sh_degree: int,
    white_bg: bool,
    w2c: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render RGB uint8 (H, W, 3) and colorized disparity uint8 (H, W, 3)."""
    viewmat = torch.from_numpy(w2c).to(device).unsqueeze(0)
    K_t = torch.from_numpy(K).to(device).unsqueeze(0)
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    bg = torch.full((3,), 1.0 if white_bg else 0.0, device=device)

    renders, alphas, _ = gsplat.rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=torch.exp(splats["scales"].clamp(min=-12.0, max=6.0)),
        opacities=torch.sigmoid(splats["opacities"]),
        colors=colors,
        viewmats=viewmat,
        Ks=K_t,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB+ED",
        packed=False,
    )
    rgb = renders[0, ..., :3] + (1.0 - alphas[0]) * bg
    depth = renders[0, ..., 3].cpu().numpy()
    alpha = alphas[0, ..., 0].cpu().numpy()

    rgb_u8 = (rgb.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    disp = 1.0 / (np.clip(depth, 1e-3, None) + 1e-4)
    dv = disp[alpha > 0.5]
    if len(dv) > 10:
        dmin, dmax = float(np.percentile(dv, 2)), float(np.percentile(dv, 98))
    else:
        dmin, dmax = float(disp.min()), float(disp.max())
    norm = np.clip((disp - dmin) / max(dmax - dmin, 1e-6), 0.0, 1.0)
    dep_u8 = (matplotlib.colormaps["plasma"](norm)[..., :3] * 255.0).astype(np.uint8)
    return rgb_u8, dep_u8


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render smooth RGB+Depth trajectory MP4.")
    parser.add_argument("--ckpt_ours", type=str, required=True, help="Ours checkpoint.pt")
    parser.add_argument("--ckpt_baseline", type=str, default=None, help="Optional baseline ckpt.")
    parser.add_argument(
        "--dataset_type", type=str, required=True, choices=["blender", "llff", "colmap"]
    )
    parser.add_argument("--scene_dir", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--num_frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--downscale", type=int, default=1)
    parser.add_argument("--llff_factor", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc_dir = Path(args.scene_dir)
    if args.dataset_type == "blender":
        scene = load_blender_scene(sc_dir, n_views=0, eval_max_views=25, downscale=args.downscale)
    elif args.dataset_type == "llff":
        scene = load_llff_scene(sc_dir, n_views=0, factor=args.llff_factor)
    else:
        scene = load_colmap_scene(sc_dir, split_name="train_dense")

    ref_view = scene.test_views[0] if scene.test_views else scene.train_views[0]
    w, h, K = ref_view.width, ref_view.height, ref_view.K
    traj = generate_orbit_trajectory(
        [v.w2c for v in scene.train_views], args.dataset_type, args.num_frames
    )

    ours_s, ours_sh, ours_bg = load_checkpoint(Path(args.ckpt_ours), device)
    base = load_checkpoint(Path(args.ckpt_baseline), device) if args.ckpt_baseline else None

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for w2c in traj:
        o_rgb, o_dep = render_frame(ours_s, ours_sh, ours_bg, w2c, K, w, h, device)
        if base is not None:
            b_rgb, b_dep = render_frame(base[0], base[1], base[2], w2c, K, w, h, device)
            top = np.concatenate(
                [_label(b_rgb, "Vanilla 3DGS (RGB)"), _label(o_rgb, "GeoSparse-3DGS (RGB)")],
                axis=1,
            )
            bot = np.concatenate(
                [_label(b_dep, "Vanilla 3DGS (Depth)"), _label(o_dep, "GeoSparse-3DGS (Depth)")],
                axis=1,
            )
            panel = np.concatenate([top, bot], axis=0)
        else:
            panel = np.concatenate(
                [_label(o_rgb, "GeoSparse-3DGS (RGB)"), _label(o_dep, "GeoSparse-3DGS (Depth)")],
                axis=1,
            )
        # Ensure even dimensions for H.264 / yuv420p compatibility
        ph, pw = panel.shape[:2]
        panel = panel[: ph - (ph % 2), : pw - (pw % 2)]
        frames.append(panel)

    imageio.mimsave(str(out_path), frames, fps=args.fps, codec="libx264", quality=8)
    print(f"[OK] Saved {len(frames)}-frame video -> {out_path}")


if __name__ == "__main__":
    main()
