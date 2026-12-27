#!/usr/bin/env bash
# End-to-end headless CPU-safe COLMAP pipeline for self-captured phone videos.
# Usage: bash scripts/run_colmap.sh <scene_name> <video_path> [target_frames=50]
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/run_colmap.sh <scene_name> <video_path> [target_frames=50]"
  exit 1
fi

SCENE_NAME="$1"
VIDEO_PATH="$2"
TARGET_FRAMES="${3:-50}"

SCENE_DIR="data/custom/${SCENE_NAME}"
mkdir -p "${SCENE_DIR}/images" "${SCENE_DIR}/sparse" "${SCENE_DIR}/dense"

# 1. Compute FPS to extract ~TARGET_FRAMES evenly spaced frames (max width 1280 for speed)
DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "${VIDEO_PATH}")
EXTRACT_FPS=$(python -c "d=max(float('${DURATION}'), 1.0); print(f'{float(${TARGET_FRAMES})/d:.4f}')")
echo "[1/5] Extracting ~${TARGET_FRAMES} frames (duration=${DURATION}s, fps=${EXTRACT_FPS}) ..."
rm -f "${SCENE_DIR}/images/"*.jpg "${SCENE_DIR}/images/"*.png
ffmpeg -y -i "${VIDEO_PATH}" \
  -vf "fps=${EXTRACT_FPS},scale='min(1280,iw)':-2" \
  -q:v 2 "${SCENE_DIR}/images/frame_%04d.jpg" \
  -loglevel warning

NUM_FRAMES=$(ls -1 "${SCENE_DIR}/images/"*.jpg | wc -l)
echo "      Extracted ${NUM_FRAMES} frames into ${SCENE_DIR}/images/"

# 2. Headless CPU-safe COLMAP SfM (AutoDL apt colmap 3.7 is CPU-only)
export QT_QPA_PLATFORM=offscreen
DB_PATH="${SCENE_DIR}/database.db"
rm -f "${DB_PATH}"

echo "[2/5] Running COLMAP feature extraction (CPU) ..."
colmap feature_extractor \
  --database_path "${DB_PATH}" \
  --image_path "${SCENE_DIR}/images" \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model SIMPLE_RADIAL \
  --SiftExtraction.use_gpu 0 \
  --SiftExtraction.max_image_size 1600 \
  --SiftExtraction.max_num_features 8192

echo "[3/5] Running COLMAP exhaustive matching & sparse mapping (CPU) ..."
colmap exhaustive_matcher \
  --database_path "${DB_PATH}" \
  --SiftMatching.use_gpu 0

colmap mapper \
  --database_path "${DB_PATH}" \
  --image_path "${SCENE_DIR}/images" \
  --output_path "${SCENE_DIR}/sparse"

if [ ! -d "${SCENE_DIR}/sparse/0" ]; then
  echo "[ERROR] COLMAP mapper failed to produce sparse/0. Check video stability/overlap."
  exit 1
fi

echo "[4/5] Undistorting images to clean PINHOLE model ..."
colmap image_undistorter \
  --image_path "${SCENE_DIR}/images" \
  --input_path "${SCENE_DIR}/sparse/0" \
  --output_path "${SCENE_DIR}/dense" \
  --output_type COLMAP \
  --max_image_size 1280

# 3. Create deterministic leakage-free splits.json (10 sparse train, 15 test, rest dense)
echo "[5/5] Generating splits.json and caching Depth-Anything-V2 disparity maps ..."
python - "${SCENE_DIR}" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, ".")
from src.datasets.common import read_colmap_model

scene_dir = Path(sys.argv[1])
sparse_dir = scene_dir / "dense" / "sparse"
if not (sparse_dir / "cameras.bin").exists() and not (sparse_dir / "cameras.txt").exists():
    sparse_dir = scene_dir / "sparse" / "0"

_, images, points3d = read_colmap_model(sparse_dir)
names = sorted([im.name for im in images.values()])
n_total = len(names)
print(f"      COLMAP registered images: {n_total}, sparse 3D points: {len(points3d)}")
if n_total < 15:
    raise RuntimeError(f"Too few registered images ({n_total}); recapture with slower motion.")

n_test = min(15, max(5, n_total // 3))
test_idx = set(int(round(v)) for v in np.linspace(0, n_total - 1, n_test))
test_names = [names[i] for i in sorted(test_idx)]
train_dense = [names[i] for i in range(n_total) if i not in test_idx]

n_sparse = min(10, len(train_dense))
sp_idx = [int(round(v)) for v in np.linspace(0, len(train_dense) - 1, n_sparse)]
train_sparse_10 = [train_dense[i] for i in sp_idx]

splits = {
    "n_total": n_total,
    "train_sparse_10": train_sparse_10,
    "train_dense": train_dense,
    "test": test_names,
}
with open(scene_dir / "splits.json", "w", encoding="utf-8") as f:
    json.dump(splits, f, indent=2)
print(f"      splits.json saved: sparse={len(train_sparse_10)}, dense={len(train_dense)}, test={len(test_names)}")
PY

python -m src.datasets.preprocess_depth --scene_dir "${SCENE_DIR}"
echo "[DONE] Custom scene '${SCENE_NAME}' is ready at ${SCENE_DIR}"
