"""NeRF Synthetic (Blender) dataset loader in OpenCV camera convention."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image

from .common import (
    CameraView,
    SceneData,
    load_cached_disparity,
    sample_uniform_indices,
)


def _load_split_views(
    scene_dir: Path,
    split_file: str,
    indices: List[int] | None = None,
    downscale: int = 1,
    uid_offset: int = 0,
) -> List[CameraView]:
    meta_path = scene_dir / split_file
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    camera_angle_x = float(meta["camera_angle_x"])
    frames = meta["frames"]
    if indices is not None:
        frames = [frames[i] for i in indices]

    depths_dir = scene_dir / "depths"
    views: List[CameraView] = []

    for i, frame in enumerate(frames):
        rel_path = frame["file_path"].lstrip("./")
        img_path = scene_dir / rel_path
        if img_path.suffix == "":
            img_path = img_path.with_suffix(".png")
        rel_key = str(img_path.relative_to(scene_dir)).replace("\\", "/")

        rgba = np.array(Image.open(img_path).convert("RGBA"), dtype=np.float32) / 255.0
        if downscale > 1:
            nh = max(1, rgba.shape[0] // downscale)
            nw = max(1, rgba.shape[1] // downscale)
            rgba = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)

        h, w = rgba.shape[:2]
        alpha = rgba[..., 3]
        # Composite onto pure white background to match standard NeRF Synthetic protocol
        rgb = rgba[..., :3] * alpha[..., None] + (1.0 - alpha[..., None])
        mask = (alpha > 0.5).astype(np.float32)

        # OpenGL (right-up-back) -> OpenCV (right-down-forward)
        c2w_gl = np.array(frame["transform_matrix"], dtype=np.float64)
        c2w_cv = c2w_gl.copy()
        c2w_cv[:, 1:3] *= -1.0
        w2c = np.linalg.inv(c2w_cv).astype(np.float32)

        focal = 0.5 * w / np.tan(0.5 * camera_angle_x)
        K = np.array(
            [[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        mono_disp = load_cached_disparity(depths_dir, rel_key, (h, w))
        views.append(
            CameraView(
                uid=uid_offset + i,
                image_name=rel_key,
                image=rgb.astype(np.float32),
                mask=mask,
                mono_disp=mono_disp,
                w2c=w2c,
                K=K,
                width=w,
                height=h,
            )
        )
    return views


def load_blender_scene(
    scene_dir: Path,
    n_views: int = 9,
    eval_max_views: int = 25,
    downscale: int = 1,
    num_init_points: int = 20000,
    seed: int = 42,
) -> SceneData:
    """Load a Blender synthetic scene with uniform sparse training views."""
    scene_dir = Path(scene_dir)
    with open(scene_dir / "transforms_train.json", "r", encoding="utf-8") as f:
        total_train = len(json.load(f)["frames"])
    with open(scene_dir / "transforms_test.json", "r", encoding="utf-8") as f:
        total_test = len(json.load(f)["frames"])

    train_idx = sample_uniform_indices(total_train, n_views)
    test_idx = (
        sample_uniform_indices(total_test, eval_max_views)
        if eval_max_views > 0
        else list(range(total_test))
    )

    train_views = _load_split_views(scene_dir, "transforms_train.json", train_idx, downscale, 0)
    test_views = _load_split_views(
        scene_dir, "transforms_test.json", test_idx, downscale, len(train_views)
    )

    # No COLMAP cloud exists for Blender synthetic; initialize uniformly in [-1.3, 1.3]^3
    rng = np.random.default_rng(seed)
    init_points = rng.uniform(-1.3, 1.3, size=(num_init_points, 3)).astype(np.float32)
    init_colors = rng.uniform(0.2, 0.8, size=(num_init_points, 3)).astype(np.float32)

    return SceneData(
        name=scene_dir.name,
        train_views=train_views,
        test_views=test_views,
        init_points=init_points,
        init_colors=init_colors,
        scene_scale=2.0,
        white_bg=True,
    )
