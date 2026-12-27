"""LLFF forward-facing real dataset loader in OpenCV camera convention."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from .common import (
    CameraView,
    SceneData,
    compute_scene_scale,
    load_cached_disparity,
    sample_uniform_indices,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG"}


def _pick_llff_image_dir(scene_dir: Path, factor: int = 4) -> Path:
    """Prefer images_<factor> (e.g. images_4 ~1008x756), fallback cleanly."""
    candidates = [
        scene_dir / f"images_{factor}",
        scene_dir / "images_4",
        scene_dir / "images_8",
        scene_dir / "images",
    ]
    for c in candidates:
        if c.is_dir():
            files = [p for p in c.iterdir() if p.suffix in IMAGE_EXTS]
            if files:
                return c
    raise FileNotFoundError(f"No valid images directory found in {scene_dir}")


def _init_points_in_frustum(
    train_views: List[CameraView],
    bounds: np.ndarray,
    num_points: int = 20000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize 3D points uniformly in training camera frustums within [near, far]."""
    rng = np.random.default_rng(seed)
    near = float(np.percentile(bounds[:, 0], 10)) * 0.9
    far = float(np.percentile(bounds[:, 1], 90)) * 1.1
    near = max(near, 0.05)
    far = max(far, near + 0.5)

    pts_list = []
    cols_list = []
    per_view = max(1, num_points // len(train_views))

    for v in train_views:
        fx, fy = v.K[0, 0], v.K[1, 1]
        cx, cy = v.K[0, 2], v.K[1, 2]
        u = rng.uniform(0, v.width - 1, size=per_view)
        vv = rng.uniform(0, v.height - 1, size=per_view)
        # Sample inverse depth uniformly for balanced foreground/background density
        inv_z = rng.uniform(1.0 / far, 1.0 / near, size=per_view)
        z = 1.0 / inv_z
        x = (u - cx) * z / fx
        y = (vv - cy) * z / fy
        pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)  # (M, 4)
        c2w = np.linalg.inv(v.w2c)
        pts_world = (c2w @ pts_cam.T).T[:, :3]
        ui = np.clip(u.astype(int), 0, v.width - 1)
        vi = np.clip(vv.astype(int), 0, v.height - 1)
        cols = v.image[vi, ui]
        pts_list.append(pts_world.astype(np.float32))
        cols_list.append(cols.astype(np.float32))

    return np.concatenate(pts_list, axis=0), np.concatenate(cols_list, axis=0)


def load_llff_scene(
    scene_dir: Path,
    n_views: int = 9,
    factor: int = 4,
    llffhold: int = 8,
    num_init_points: int = 20000,
    seed: int = 42,
) -> SceneData:
    """Load an LLFF scene with standard holdout (every 8th view for test)."""
    scene_dir = Path(scene_dir)
    poses_arr = np.load(str(scene_dir / "poses_bounds.npy"))
    poses = poses_arr[:, :-2].reshape(-1, 3, 5)  # [N, 3, 5] -> [R_llff | t | hwf]
    bounds = poses_arr[:, -2:]  # [N, 2] -> [near, far]

    img_dir = _pick_llff_image_dir(scene_dir, factor=factor)
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix in IMAGE_EXTS])
    if len(img_paths) != len(poses):
        raise ValueError(
            f"LLFF image count ({len(img_paths)}) != poses count ({len(poses)}) in {scene_dir}"
        )

    depths_dir = scene_dir / "depths"
    all_views: List[CameraView] = []

    for i, img_path in enumerate(img_paths):
        rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
        h, w = rgb.shape[:2]

        # LLFF stores [down, right, back]; convert to OpenCV [right, down, forward]
        R_llff = poses[i, :, :3]
        t_llff = poses[i, :, 3]
        hwf = poses[i, :, 4]
        R_cv = np.stack([R_llff[:, 1], R_llff[:, 0], -R_llff[:, 2]], axis=1)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_cv
        c2w[:3, 3] = t_llff
        w2c = np.linalg.inv(c2w).astype(np.float32)

        orig_h, orig_w, orig_f = float(hwf[0]), float(hwf[1]), float(hwf[2])
        fx = orig_f * (w / orig_w)
        fy = orig_f * (h / orig_h)
        K = np.array(
            [[fx, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        mono_disp = load_cached_disparity(depths_dir, img_path.name, (h, w))
        all_views.append(
            CameraView(
                uid=i,
                image_name=img_path.name,
                image=rgb,
                mask=None,
                mono_disp=mono_disp,
                w2c=w2c,
                K=K,
                width=w,
                height=h,
            )
        )

    # Standard LLFF split: every `llffhold`-th frame is held out for test
    test_idx = [i for i in range(len(all_views)) if i % llffhold == 0]
    train_pool = [i for i in range(len(all_views)) if i % llffhold != 0]
    chosen_rel = sample_uniform_indices(len(train_pool), n_views)
    train_idx = [train_pool[k] for k in chosen_rel]

    train_views = [all_views[i] for i in train_idx]
    test_views = [all_views[i] for i in test_idx]
    train_bounds = bounds[train_idx]

    init_points, init_colors = _init_points_in_frustum(
        train_views, train_bounds, num_points=num_init_points, seed=seed
    )
    scene_scale = max(
        compute_scene_scale([v.w2c for v in train_views]),
        float(np.percentile(train_bounds[:, 1], 90)) * 0.25,
    )

    return SceneData(
        name=scene_dir.name,
        train_views=train_views,
        test_views=test_views,
        init_points=init_points,
        init_colors=init_colors,
        scene_scale=scene_scale,
        white_bg=False,
    )
