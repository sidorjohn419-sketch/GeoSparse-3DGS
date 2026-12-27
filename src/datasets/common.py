"""Shared data structures, sparse view sampling, and pure-Python COLMAP reader."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CameraView:
    """Single calibrated camera view in OpenCV (right-down-forward) convention."""

    uid: int
    image_name: str
    image: np.ndarray  # (H, W, 3) float32 in [0, 1]
    mask: Optional[np.ndarray]  # (H, W) float32 in {0, 1}, or None for full frame
    mono_disp: Optional[np.ndarray]  # (H, W) float32 relative disparity, or None
    w2c: np.ndarray  # (4, 4) float32 world-to-camera matrix
    K: np.ndarray  # (3, 3) float32 intrinsic matrix
    width: int
    height: int


@dataclass
class SceneData:
    """Loaded scene container ready for gsplat training and evaluation."""

    name: str
    train_views: List[CameraView]
    test_views: List[CameraView]
    init_points: np.ndarray  # (N, 3) float32
    init_colors: np.ndarray  # (N, 3) float32 in [0, 1]
    scene_scale: float
    white_bg: bool = False


def depth_cache_path(depths_dir: Path, rel_key: str) -> Path:
    """Map a relative image key (e.g. 'train/r_0.png') to a deterministic .npy path."""
    stem = str(Path(rel_key).with_suffix("")).replace("\\", "__").replace("/", "__")
    return depths_dir / f"{stem}.npy"


def load_cached_disparity(
    depths_dir: Path, rel_key: str, target_hw: Tuple[int, int]
) -> Optional[np.ndarray]:
    """Load precomputed Depth-Anything-V2 disparity map and resize if needed."""
    import cv2

    p = depth_cache_path(depths_dir, rel_key)
    if not p.exists():
        # Fallback to plain filename stem for convenience
        alt = depths_dir / f"{Path(rel_key).stem}.npy"
        if not alt.exists():
            return None
        p = alt
    disp = np.load(str(p)).astype(np.float32)
    h, w = target_hw
    if disp.shape[:2] != (h, w):
        disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)
    return disp


def sample_uniform_indices(total: int, n_views: int) -> List[int]:
    """Deterministically select `n_views` uniformly spaced indices from [0, total)."""
    if n_views <= 0 or n_views >= total:
        return list(range(total))
    if n_views == 1:
        return [total // 2]
    idx = np.linspace(0, total - 1, n_views)
    return [int(round(v)) for v in idx]


def compute_scene_scale(w2cs: List[np.ndarray]) -> float:
    """Estimate scene scale as max distance from camera-center centroid (3DGS convention)."""
    centers = np.stack([np.linalg.inv(w2c)[:3, 3] for w2c in w2cs], axis=0)
    centroid = centers.mean(axis=0, keepdims=True)
    radius = np.linalg.norm(centers - centroid, axis=1).max()
    return float(max(radius * 1.1, 1.0))


# ---------------------------------------------------------------------------
# Pure-Python COLMAP binary & text model reader
# ---------------------------------------------------------------------------

COLMAP_CAMERA_MODELS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),  # f, cx, cy
    1: ("PINHOLE", 4),         # fx, fy, cx, cy
    2: ("SIMPLE_RADIAL", 4),   # f, cx, cy, k
    3: ("RADIAL", 5),          # f, cx, cy, k1, k2
    4: ("OPENCV", 8),          # fx, fy, cx, cy, k1, k2, p1, p2
}


@dataclass
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def to_K(self) -> np.ndarray:
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            f, cx, cy = self.params[0], self.params[1], self.params[2]
            fx = fy = f
        elif self.model in ("PINHOLE", "OPENCV"):
            fx, fy, cx, cy = self.params[:4]
        else:
            raise ValueError(f"Unsupported COLMAP camera model: {self.model}")
        return np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32
        )


@dataclass
class ColmapImage:
    image_id: int
    name: str
    camera_id: int
    w2c: np.ndarray  # (4, 4) float32


@dataclass
class ColmapPoint3D:
    point_id: int
    xyz: np.ndarray
    rgb: np.ndarray  # [0, 1] float32
    image_ids: List[int]


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (qw, qx, qy, qz) to 3x3 rotation matrix."""
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [
                1 - 2 * qy * qy - 2 * qz * qz,
                2 * qx * qy - 2 * qw * qz,
                2 * qx * qz + 2 * qw * qy,
            ],
            [
                2 * qx * qy + 2 * qw * qz,
                1 - 2 * qx * qx - 2 * qz * qz,
                2 * qy * qz - 2 * qw * qx,
            ],
            [
                2 * qx * qz - 2 * qw * qy,
                2 * qy * qz + 2 * qw * qx,
                1 - 2 * qx * qx - 2 * qy * qy,
            ],
        ],
        dtype=np.float64,
    )


def _read_next_bytes(fid, num_bytes: int, fmt: str):
    return struct.unpack("<" + fmt, fid.read(num_bytes))


def _read_cameras_binary(path: Path) -> Dict[int, ColmapCamera]:
    cameras: Dict[int, ColmapCamera] = {}
    with open(path, "rb") as fid:
        num_cameras = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            props = _read_next_bytes(fid, 24, "iiQQ")
            camera_id, model_id, width, height = props
            if model_id not in COLMAP_CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP model_id: {model_id}")
            model_name, num_params = COLMAP_CAMERA_MODELS[model_id]
            params = np.array(
                _read_next_bytes(fid, 8 * num_params, "d" * num_params),
                dtype=np.float64,
            )
            cameras[camera_id] = ColmapCamera(
                camera_id, model_name, int(width), int(height), params
            )
    return cameras


def _read_images_binary(path: Path) -> Dict[int, ColmapImage]:
    images: Dict[int, ColmapImage] = {}
    with open(path, "rb") as fid:
        num_images = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = props[8]
            chars = []
            while True:
                ch = _read_next_bytes(fid, 1, "c")[0]
                if ch == b"\x00":
                    break
                chars.append(ch.decode("utf-8"))
            name = "".join(chars)
            num_pts2d = _read_next_bytes(fid, 8, "Q")[0]
            # Skip 2D keypoints payload: (x, y, point3D_id) = 24 bytes each
            fid.seek(num_pts2d * 24, 1)
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = qvec2rotmat(qvec).astype(np.float32)
            w2c[:3, 3] = tvec.astype(np.float32)
            images[image_id] = ColmapImage(image_id, name, camera_id, w2c)
    return images


def _read_points3d_binary(path: Path) -> Dict[int, ColmapPoint3D]:
    points: Dict[int, ColmapPoint3D] = {}
    with open(path, "rb") as fid:
        num_pts = _read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_pts):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            point_id = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float32)
            rgb = np.array(props[4:7], dtype=np.float32) / 255.0
            track_len = _read_next_bytes(fid, 8, "Q")[0]
            track = _read_next_bytes(fid, 8 * track_len, "ii" * track_len)
            image_ids = [int(track[i]) for i in range(0, len(track), 2)]
            points[point_id] = ColmapPoint3D(point_id, xyz, rgb, image_ids)
    return points


def _read_cameras_text(path: Path) -> Dict[int, ColmapCamera]:
    cameras: Dict[int, ColmapCamera] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model = elems[1]
            width, height = int(elems[2]), int(elems[3])
            params = np.array([float(v) for v in elems[4:]], dtype=np.float64)
            cameras[cam_id] = ColmapCamera(cam_id, model, width, height, params)
    return cameras


def _read_images_text(path: Path) -> Dict[int, ColmapImage]:
    images: Dict[int, ColmapImage] = {}
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    for i in range(0, len(lines), 2):
        elems = lines[i].split()
        image_id = int(elems[0])
        qvec = np.array([float(v) for v in elems[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in elems[5:8]], dtype=np.float64)
        camera_id = int(elems[8])
        name = " ".join(elems[9:])
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = qvec2rotmat(qvec).astype(np.float32)
        w2c[:3, 3] = tvec.astype(np.float32)
        images[image_id] = ColmapImage(image_id, name, camera_id, w2c)
    return images


def _read_points3d_text(path: Path) -> Dict[int, ColmapPoint3D]:
    points: Dict[int, ColmapPoint3D] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            pid = int(elems[0])
            xyz = np.array([float(elems[1]), float(elems[2]), float(elems[3])], dtype=np.float32)
            rgb = np.array([float(elems[4]), float(elems[5]), float(elems[6])], dtype=np.float32) / 255.0
            track = elems[8:]
            image_ids = [int(track[i]) for i in range(0, len(track), 2)]
            points[pid] = ColmapPoint3D(pid, xyz, rgb, image_ids)
    return points


def read_colmap_model(
    sparse_dir: Path,
) -> Tuple[Dict[int, ColmapCamera], Dict[int, ColmapImage], Dict[int, ColmapPoint3D]]:
    """Read a COLMAP sparse model directory (.bin preferred, fallback to .txt)."""
    if (sparse_dir / "cameras.bin").exists():
        cams = _read_cameras_binary(sparse_dir / "cameras.bin")
        imgs = _read_images_binary(sparse_dir / "images.bin")
        pts = _read_points3d_binary(sparse_dir / "points3D.bin")
        return cams, imgs, pts
    if (sparse_dir / "cameras.txt").exists():
        cams = _read_cameras_text(sparse_dir / "cameras.txt")
        imgs = _read_images_text(sparse_dir / "images.txt")
        pts = _read_points3d_text(sparse_dir / "points3D.txt")
        return cams, imgs, pts
    raise FileNotFoundError(f"No COLMAP model files found in {sparse_dir}")
