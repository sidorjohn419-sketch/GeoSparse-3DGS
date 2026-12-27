#!/usr/bin/env bash
# Fast smoke test on BOTH Blender (`lego`) and LLFF (`horns`) at 9 sparse views.
set -euo pipefail

LEGO_DIR="data/nerf_synthetic/lego"
HORNS_DIR="data/llff/horns"

if [ ! -f "${LEGO_DIR}/transforms_train.json" ]; then
  echo "[ERROR] ${LEGO_DIR} not found. Run: python scripts/download_data.py --data_root data --preprocess_depth"
  exit 1
fi

echo "=== [1/4] lego (Blender, 9 views): B0 Vanilla ==="
python -m src.train_gs \
  --config configs/b0_vanilla.yaml \
  --dataset_type blender \
  --scene_dir "${LEGO_DIR}" \
  --n_views 9 \
  --max_steps 5000 \
  --output_dir outputs/smoke/lego/b0_vanilla_v9

echo "=== [2/4] lego (Blender, 9 views): Ours Full ==="
python -m src.train_gs \
  --config configs/ours_full.yaml \
  --dataset_type blender \
  --scene_dir "${LEGO_DIR}" \
  --n_views 9 \
  --max_steps 5000 \
  --output_dir outputs/smoke/lego/ours_full_v9

if [ -f "${HORNS_DIR}/poses_bounds.npy" ]; then
  echo "=== [3/4] horns (LLFF, 9 views): B0 Vanilla ==="
  python -m src.train_gs \
    --config configs/b0_vanilla.yaml \
    --dataset_type llff \
    --scene_dir "${HORNS_DIR}" \
    --n_views 9 \
    --max_steps 5000 \
    --output_dir outputs/smoke/horns/b0_vanilla_v9

  echo "=== [4/4] horns (LLFF, 9 views): Ours Full ==="
  python -m src.train_gs \
    --config configs/ours_full.yaml \
    --dataset_type llff \
    --scene_dir "${HORNS_DIR}" \
    --n_views 9 \
    --max_steps 5000 \
    --output_dir outputs/smoke/horns/ours_full_v9
else
  echo "[WARN] ${HORNS_DIR} missing, skipping LLFF smoke test."
fi

echo "=== Smoke Test Summary ==="
python - <<'PY'
import json
from pathlib import Path

print(f"{'Scene':<10} {'Method':<14} {'PSNR↑':>8} {'SSIM↑':>8} {'LPIPS↓':>8} {'#GS↓':>9} {'FPS↑':>8} {'Time(s)':>8}")
print("-" * 79)
for scene in ("lego", "horns"):
    for name in ("b0_vanilla_v9", "ours_full_v9"):
        p = Path("outputs/smoke") / scene / name / "metrics.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"{scene:<10} {d['method_name']:<14} {d['psnr']:>8.2f} {d['ssim']:>8.4f} {d['lpips']:>8.4f} "
              f"{d['num_gaussians']:>9d} {d['render_fps']:>8.1f} {d['train_time_sec']:>8.1f}")
PY
