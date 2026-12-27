"""Offline monocular disparity precomputation using frozen Depth-Anything-V2.

Saves float32 .npy relative inverse-depth (disparity) maps under <scene_dir>/depths/
so training never spends GPU time running the depth foundation model repeatedly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# Allow running both as `python -m src.datasets.preprocess_depth` and directly
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.datasets.common import depth_cache_path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG"}


def _discover_images(scene_dir: Path) -> List[Tuple[Path, str]]:
    """Return list of (image_path, rel_key) pairs matching each dataset loader."""
    pairs: List[Tuple[Path, str]] = []

    # 1) LLFF (check before Blender because some LLFF scenes like fern include transforms_*.json)
    if (scene_dir / "poses_bounds.npy").exists():
        for name in ("images_4", "images_8", "images"):
            d = scene_dir / name
            if d.is_dir():
                imgs = [p for p in sorted(d.iterdir()) if p.suffix in IMAGE_EXTS]
                if imgs:
                    return [(p, p.name) for p in imgs]

    # 2) Blender synthetic (require train/ subdir to avoid misclassifying LLFF exports)
    if (scene_dir / "transforms_train.json").exists() and (scene_dir / "train").is_dir():
        for sub in ("train", "test"):
            d = scene_dir / sub
            if d.is_dir():
                for p in sorted(d.iterdir()):
                    if p.suffix in IMAGE_EXTS:
                        rel_key = str(p.relative_to(scene_dir)).replace("\\", "/")
                        pairs.append((p, rel_key))
        return pairs

    # 3) Custom COLMAP (prefer undistorted dense/images)
    for rel in ("dense/images", "images"):
        d = scene_dir / rel
        if d.is_dir():
            imgs = [p for p in sorted(d.iterdir()) if p.suffix in IMAGE_EXTS]
            if imgs:
                return [(p, p.name) for p in imgs]

    return pairs


def _discover_scenes(data_root: Path) -> List[Path]:
    scenes: List[Path] = []
    for sub in ("nerf_synthetic", "llff", "custom"):
        root = data_root / sub
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and _discover_images(child):
                scenes.append(child)
    return scenes


@torch.no_grad()
def preprocess_scene(
    scene_dir: Path,
    processor,
    model,
    device: torch.device,
    overwrite: bool = False,
) -> int:
    """Compute and cache Depth-Anything-V2 disparity maps for one scene."""
    pairs = _discover_images(scene_dir)
    if not pairs:
        print(f"[WARN] No images found in {scene_dir}")
        return 0

    depths_dir = scene_dir / "depths"
    depths_dir.mkdir(parents=True, exist_ok=True)
    processed = 0

    for img_path, rel_key in tqdm(pairs, desc=f"Depth [{scene_dir.name}]"):
        out_path = depth_cache_path(depths_dir, rel_key)
        if out_path.exists() and not overwrite:
            continue

        # Composite RGBA Blender images onto white to match training input RGB
        im = Image.open(img_path)
        if im.mode == "RGBA":
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im).convert("RGB")
        else:
            im = im.convert("RGB")
        w, h = im.size

        inputs = processor(images=im, return_tensors="pt").to(device)
        pred = model(**inputs).predicted_depth  # (1, H', W') relative disparity
        pred = F.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze(0).squeeze(0)
        disp = pred.float().cpu().numpy()
        np.save(str(out_path), disp.astype(np.float16))
        processed += 1

    print(f"[OK] {scene_dir.name}: saved {processed} new depth maps -> {depths_dir}")
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Depth-Anything-V2 disparity maps.")
    parser.add_argument("--data_root", type=str, default=None, help="Root data/ directory.")
    parser.add_argument("--scene_dir", type=str, default=None, help="Single scene directory.")
    parser.add_argument(
        "--model_id",
        type=str,
        default="depth-anything/Depth-Anything-V2-Small-hf",
        help="HuggingFace depth model ID.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing .npy maps.")
    args = parser.parse_args()

    if not args.scene_dir and not args.data_root:
        parser.error("Provide either --scene_dir or --data_root.")

    scenes = [Path(args.scene_dir)] if args.scene_dir else _discover_scenes(Path(args.data_root))
    if not scenes:
        print("[WARN] No valid scenes found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device} ...")
    processor = AutoImageProcessor.from_pretrained(args.model_id, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(args.model_id).to(device).eval()

    total = 0
    for sc in scenes:
        total += preprocess_scene(sc, processor, model, device, overwrite=args.overwrite)
    print(f"Done. Total newly cached disparity maps: {total}")


if __name__ == "__main__":
    main()
