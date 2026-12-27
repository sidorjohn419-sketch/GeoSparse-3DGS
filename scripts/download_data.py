"""Selectively download NeRF Synthetic & LLFF subsets via HuggingFace mirror.

Downloads from `YouLiXiya/nerf` (respects HF_ENDPOINT=https://hf-mirror.com),
extracts ONLY:
  - data/nerf_synthetic/{lego, chair}
  - data/llff/{fern, horns, room}
deletes the large ZIP archives to save disk space, and optionally runs
Depth-Anything-V2 disparity precomputation.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Iterable, Set

from huggingface_hub import hf_hub_download

REPO_ID = "YouLiXiya/nerf"
SYNTHETIC_SCENES = {"lego", "chair"}
LLFF_SCENES = {"fern", "horns", "room"}


def _extract_selected(zip_path: Path, dest_root: Path, allowed: Set[str]) -> int:
    """Extract only allowed top-level scene folders from a ZIP archive."""
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if not parts or parts[0].startswith("__MACOSX"):
                continue
            # Strip optional outer wrapper folder (e.g. "nerf_synthetic/lego/...")
            if len(parts) >= 2 and parts[0] in ("nerf_synthetic", "nerf_llff_data"):
                parts = parts[1:]
            if len(parts) < 2 or parts[0] not in allowed:
                continue
            out_path = dest_root.joinpath(*parts)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            extracted += 1
    return extracted


def _fetch_and_extract(
    zip_name: str,
    dest_root: Path,
    allowed: Iterable[str],
    tmp_dir: Path,
    keep_zips: bool,
) -> None:
    allowed_set = set(allowed)
    already_done = all((dest_root / s).is_dir() and any((dest_root / s).iterdir()) for s in allowed_set)
    if already_done:
        print(f"[SKIP] {dest_root} already contains {sorted(allowed_set)}")
        return

    print(f"Downloading {zip_name} from HuggingFace dataset {REPO_ID} "
          f"(HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'default')}) ...")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_zip = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=zip_name,
            repo_type="dataset",
            local_dir=str(tmp_dir),
        )
    )
    print(f"Extracting {sorted(allowed_set)} -> {dest_root} ...")
    n = _extract_selected(local_zip, dest_root, allowed_set)
    print(f"[OK] Extracted {n} files into {dest_root}")

    if not keep_zips and local_zip.exists():
        # Follow symlink if hf_hub_download cached externally
        real_path = local_zip.resolve()
        local_zip.unlink(missing_ok=True)
        if real_path != local_zip and real_path.exists():
            real_path.unlink(missing_ok=True)
        print(f"[CLEAN] Removed archive {zip_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GeoSparse-3DGS public datasets.")
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--keep_zips", action="store_true")
    parser.add_argument("--preprocess_depth", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    tmp_dir = data_root / "_downloads"

    try:
        _fetch_and_extract(
            "nerf_synthetic.zip", data_root / "nerf_synthetic", SYNTHETIC_SCENES, tmp_dir, args.keep_zips
        )
        _fetch_and_extract(
            "nerf_llff_data.zip", data_root / "llff", LLFF_SCENES, tmp_dir, args.keep_zips
        )
    except Exception as exc:
        print(f"\n[ERROR] Automated download failed: {exc}")
        print("Fallback options:")
        print("  1) Ensure `export HF_ENDPOINT=https://hf-mirror.com` is set.")
        print("  2) Manually download nerf_synthetic.zip & nerf_llff_data.zip from:")
        print("     - https://hf-mirror.com/datasets/YouLiXiya/nerf")
        print("     - https://drive.google.com/drive/folders/128yBriW1IG_3NJ5Rp7APSTZsJqdJdfc1")
        print("     and place {lego,chair} in data/nerf_synthetic/ and {fern,horns,room} in data/llff/.")
        sys.exit(1)

    if args.preprocess_depth:
        print("\nRunning Depth-Anything-V2 disparity precomputation ...")
        cmd = [sys.executable, "-m", "src.datasets.preprocess_depth", "--data_root", str(data_root)]
        subprocess.run(cmd, check=True)

    print("\nAll requested datasets are ready!")


if __name__ == "__main__":
    main()
