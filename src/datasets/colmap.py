"""Custom COLMAP scene loader with strict training-view point-cloud filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Set

import numpy as np
from PIL import Image

from .common import (
    CameraView,
    SceneData,
    compute_scene_scale,
    load_cached_disparity,
    read_colmap_model,
    sample_uniform_indices,
)


def _locate_colmap_dirs(scene_dir: Path):
    """Prefer undistorted dense/ outputs produced by run_colmap.sh."""
    if (scene_dir / "dense" / "sparse").is_dir() and (scene_dir / "dense" / "images").is_dir():
        return scene_dir / "dense" / "sparse", scene_dir / "dense" / "images"
    if (scene_dir / "sparse" / "0").is_dir() and (scene_dir / "images").is_dir():
        return scene_dir / "sparse" / "0", scene_dir / "images"
    if (scene_dir / "sparse").is_dir() and (scene_dir / "images").is_dir():
        return scene_dir / "sparse", scene_dir / "images"
    raise FileNotFoundError(
        f"Could not find COLMAP sparse/ and images/ directories under {scene_dir}"
    )


def load_colmap_scene(
    scene_dir: Path,
    split_name: str = "train_sparse_10",
    n_views: Optional[int] = None,
    seed: int = 42,
) -> SceneData:
    """Load a self-captured COLMAP scene using splits.json and zero-leakage point init.

    Args:
        scene_dir: Path to data/custom/<scene>/
        split_name: Key inside splits.json (e.g. 'train_sparse_10' or 'train_dense').
        n_views: If positive, uniformly subsample from the requested split.
        seed: Random seed used only if sparse points need padding.
    """
    scene_dir = Path(scene_dir)
    sparse_dir, img_dir = _locate_colmap_dirs(scene_dir)
    cameras, images, points3d = read_colmap_model(sparse_dir)

    name_to_img = {im.name: im for im in images.values()}
    all_names = sorted(name_to_img.keys())

    splits_path = scene_dir / "splits.json"
    if splits_path.exists():
        with open(splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
        train_names: List[str] = [n for n in splits[split_name] if n in name_to_img]
        test_names: List[str] = [n for n in splits["test"] if n in name_to_img]
    else:
        test_names = [n for i, n in enumerate(all_names) if i % 4 == 0]
        train_names = [n for i, n in enumerate(all_names) if i % 4 != 0]

    if n_views is not None and n_views > 0 and n_views < len(train_names):
        sel = sample_uniform_indices(len(train_names), n_views)
        train_names = [train_names[i] for i in sel]

    depths_dir = scene_dir / "depths"

    def _build_views(names: List[str], uid_offset: int) -> List[CameraView]:
        out: List[CameraView] = []
        for idx, name in enumerate(names):
            im = name_to_img[name]
            cam = cameras[im.camera_id]
            img_path = img_dir / name
            rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            h, w = rgb.shape[:2]
            K = cam.to_K()
            # Adjust K if stored image resolution differs from COLMAP metadata
            if (w, h) != (cam.width, cam.height):
                K[0, :] *= w / float(cam.width)
                K[1, :] *= h / float(cam.height)
            mono_disp = load_cached_disparity(depths_dir, name, (h, w))
            out.append(
                CameraView(
                    uid=uid_offset + idx,
                    image_name=name,
                    image=rgb,
                    mask=None,
                    mono_disp=mono_disp,
                    w2c=im.w2c.copy(),
                    K=K,
                    width=w,
                    height=h,
                )
            )
        return out

    train_views = _build_views(train_names, 0)
    test_views = _build_views(test_names, len(train_views))

    # Strict anti-leakage: only initialize from 3D points observed in training views
    train_ids: Set[int] = {name_to_img[n].image_id for n in train_names}
    pts_xyz = []
    pts_rgb = []
    for p in points3d.values():
        if any(iid in train_ids for iid in p.image_ids):
            pts_xyz.append(p.xyz)
            pts_rgb.append(p.rgb)

    if len(pts_xyz) > 0:
        init_points = np.stack(pts_xyz, axis=0).astype(np.float32)
        init_colors = np.stack(pts_rgb, axis=0).astype(np.float32)
    else:
        init_points = np.zeros((0, 3), dtype=np.float32)
        init_colors = np.zeros((0, 3), dtype=np.float32)

    scene_scale = compute_scene_scale([v.w2c for v in train_views])

    # Pad with random points around camera look-at box if sparse point cloud is tiny
    min_pts = 1000
    if len(init_points) < min_pts:
        rng = np.random.default_rng(seed)
        centers = np.stack([np.linalg.inv(v.w2c)[:3, 3] for v in train_views], axis=0)
        center = centers.mean(axis=0)
        pad_n = min_pts - len(init_points)
        pad_xyz = center + rng.uniform(-scene_scale * 0.5, scene_scale * 0.5, size=(pad_n, 3))
        pad_rgb = rng.uniform(0.3, 0.7, size=(pad_n, 3))
        if len(init_points) == 0:
            init_points = pad_xyz.astype(np.float32)
            init_colors = pad_rgb.astype(np.float32)
        else:
            init_points = np.concatenate([init_points, pad_xyz.astype(np.float32)], axis=0)
            init_colors = np.concatenate([init_colors, pad_rgb.astype(np.float32)], axis=0)

    return SceneData(
        name=scene_dir.name,
        train_views=train_views,
        test_views=test_views,
        init_points=init_points,
        init_colors=init_colors,
        scene_scale=scene_scale,
        white_bg=False,
    )
