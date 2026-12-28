# GeoSparse-3DGS

**Depth- and Geometry-Regularized 3D Gaussian Splatting for Sparse-View Scene Reconstruction**

> **DLCV Final Project (Option 1)**  
> **Authors:** Chen Yu (`2330026026`) & Du Minghan (`2330026035`)  
> **Deliverables:** [5-Page CVPR Report (PDF)](paper/GeoSparse_3DGS_Report.pdf) · [11-Slide Presentation (PPTX)](slides/GeoSparse_3DGS_Presentation_Final.pptx) · [4:17 Dual-Speaker Script](slides/PRESENTATION_SCRIPT.md) · [Metrics CSV](outputs/metrics_summary.csv)

---

## Headline Results (66 Experiments on Single RTX 4090)

### Exp 1: Sparsity Scaling (5 Public Scenes Avg.: `lego`, `chair`, `fern`, `horns`, `room`)
| Views | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | #GS ↓ | FPS ↑ | PSNR Gain |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | Vanilla 3DGS (`B0`) | 19.33 | 0.7264 | 0.2430 | **233,912** | 727.8 | — |
| 6 | **GeoSparse-3DGS (`Ours`)** | **21.47** | **0.7910** | **0.1818** | 243,449 | **755.4** | **+2.14 dB** |
| 9 | Vanilla 3DGS (`B0`) | 21.80 | 0.8163 | 0.1682 | 310,810 | 532.9 | — |
| 9 | **GeoSparse-3DGS (`Ours`)** | **23.83** | **0.8539** | **0.1256** | **305,711** | **632.9** | **+2.03 dB** |
| 12 | Vanilla 3DGS (`B0`) | 24.84 | 0.8664 | 0.1124 | 331,693 | 585.6 | — |
| 12 | **GeoSparse-3DGS (`Ours`)** | **25.60** | **0.8816** | **0.1030** | **321,834** | **680.8** | **+0.75 dB** |
| Dense | Vanilla 3DGS (Upper Bound) | 30.02 | 0.9228 | 0.0757 | 372,356 | 649.3 | — |

### Exp 2: 9-View Component Ablation (5 Public Scenes Avg.)
| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | #GS ↓ | VRAM (MB) | FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`: Vanilla 3DGS | 21.80 | 0.8163 | 0.1682 | 310,810 | 725 | 532.9 |
| `B1`: + Naive L1 Depth | 18.01 | 0.7179 | 0.3077 | 285,353 | 692 | 689.8 |
| `A1`: + Pearson Disparity | **23.84** | 0.8557 | 0.1229 | 317,988 | 733 | 665.4 |
| `A2`: + Edge Smooth | 23.82 | **0.8573** | **0.1227** | 318,563 | 736 | **678.6** |
| **`Ours`**: + Opacity/Aniso + Anneal | 23.83 | 0.8539 | 0.1256 | **305,711** | **720** | 632.9 |

### Exp 3: Self-Captured New Data (10 Sparse Views vs. 35 Dense Views, Zero-Leakage COLMAP)
| Scene | Split | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | #GS ↓ | FPS ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `desk1` (50/50 reg, 15.7k pts, 0.44 px) | Sparse-10 | `b0_vanilla` | 27.85 | 0.9416 | 0.0681 | 371,110 | 551.3 |
| `desk1` | Sparse-10 | **`ours_full`** | **28.15** | **0.9462** | **0.0596** | **358,400** | **617.8** |
| `desk1` | Dense-35 | `b0_vanilla` | 31.03 | 0.9665 | 0.0476 | 492,167 | 517.8 |
| `desk2` (50/50 reg, 48.4k pts, 0.31 px) | Sparse-10 | `b0_vanilla` | 27.36 | 0.9152 | 0.0999 | **302,417** | **642.9** |
| `desk2` | Sparse-10 | **`ours_full`** | **29.07** | **0.9205** | **0.0907** | 312,710 | 642.8 |
| `desk2` | Dense-35 | `b0_vanilla` | 32.26 | 0.9493 | 0.0709 | 425,831 | 589.5 |

![Qualitative Comparison](paper/figs/fig2_qualitative.png)

---

## Repository Structure

```text
GeoSparse-3DGS/
├── configs/                        # Reproducible YAML configs (B0, B1, A1, A2, Ours)
├── src/
│   ├── datasets/                   # Blender, LLFF, COLMAP loaders + Depth V2 cache script
│   ├── losses.py                   # Vectorized GPU losses (Pearson, Smooth, Opacity, Aniso)
│   ├── metrics.py                  # PSNR, SSIM, LPIPS, synchronized FPS benchmark
│   ├── train_gs.py                 # Core gsplat 1.5.3 trainer (RGB+ED, DefaultStrategy)
│   └── render.py                   # Smooth side-by-side RGB+Depth MP4 renderer
├── scripts/
│   ├── download_data.py            # Selective HuggingFace download (lego, chair, fern, horns, room)
│   ├── run_colmap.sh               # Headless CPU COLMAP + undistortion + splits.json + depth
│   ├── run_smoke_test.sh           # Fast lego & horns 9-view sanity check
│   ├── run_all_experiments.sh      # Resumable Exp 1 + Exp 2 + Exp 3 batch runner
│   ├── make_figures_and_tables.py  # Auto-exports CSV, LaTeX/MD tables, 4-col comparisons
│   ├── build_paper_assets.py       # Generates the 4 CVPR figures in paper/figs/
│   ├── build_slides.py             # Generates the initial 10-slide PPTX draft
│   └── patch_minimalist_ppt.py     # Builds the final 11-slide minimalist PPTX with embedded demos
├── paper/
│   ├── main.tex                    # CVPR 2-column LaTeX source (strict 5-page body + refs)
│   ├── references.bib              # 19 BibTeX citations
│   ├── figs/                       # Architecture, qualitative, quantitative & failure figures
│   └── GeoSparse_3DGS_Report.pdf   # Compiled final report PDF
├── slides/
│   ├── GeoSparse_3DGS_Presentation_Final.pptx  # Final 11-slide minimalist deck (with 2 embedded MP4 demos)
│   └── PRESENTATION_SCRIPT.md      # 4:17 balanced dual-speaker script (2:05 / 2:12)
├── outputs/
│   ├── metrics_summary.csv         # All 70 logged runs (smoke + exp1/2/3)
│   ├── tables/                     # Generated Markdown & LaTeX tables
│   ├── custom_splits/              # desk1_splits.json & desk2_splits.json
│   └── figures/                    # Static comparison strips (MP4s excluded from Git)
├── CAPTURE_GUIDE.md                # Smartphone capture checklist
└── requirements.txt                # Verified AutoDL/GPUShare Python 3.10 + CUDA 12.4 stack
```

---

## Reproducing Everything

### 1. Environment (Linux GPU, CUDA 12.4, Python 3.10)
```bash
conda create -n gs python=3.10 -y && conda activate gs
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install ninja jaxtyping rich
pip install gsplat==1.5.3+pt24cu124 --index-url https://docs.gsplat.studio/whl/pt24cu124
pip install -r requirements.txt
apt-get install -y ffmpeg colmap tmux
```

### 2. Data Preparation & Depth Caching
```bash
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1  # optional mirror in China
python scripts/download_data.py --data_root data --preprocess_depth
```

### 3. Smoke Test & Full Batch Experiments
```bash
bash scripts/run_smoke_test.sh
bash scripts/run_all_experiments.sh  # resumable; skips completed metrics.json
```

### 4. Process Custom Smartphone Videos
```bash
bash scripts/run_colmap.sh desk1 data/custom/desk1.mp4 50
bash scripts/run_colmap.sh desk2 data/custom/desk2.mp4 50
```

### 5. Sharing Rendered Demo Videos
The 4 high-resolution side-by-side comparison videos (`~116 MB` total, ignored by Git for fast cloning) live locally under `outputs/figures/`:
- `video_chair_v9.mp4` (24.2 MB)
- `video_horns_v9.mp4` (40.1 MB)
- `video_desk1_sparse10.mp4` (24.2 MB)
- `video_desk2_sparse10.mp4` (27.8 MB)

Share them with teammates via cloud drive, or play `video_horns_v9.mp4` and `video_desk2_sparse10.mp4` directly from Slide 9 of `slides/GeoSparse_3DGS_Presentation_Final.pptx` (already embedded with looping autoplay) when recording the 4:17 presentation video.

---

## Authors & Contributions
- **Du Minghan (`2330026035`)**: Problem formulation & model design, cloud GPU setup, core `gsplat` + regularized losses implementation, GPU vectorization, 66 experiment runs, Report (Methodology/Experiments), Slides 6–11 & Part 2 narration.
- **Chen Yu (`2330026026`)**: Literature review & H1–H3/ablation design, smartphone New Data capture (`desk1` / Computer desk, `desk2` / Display shelf) & COLMAP verification/splits, evaluation pipeline & figures/tables/video rendering, Report (Abstract/Intro/Data/Limitations/Conclusion/Refs), Slides 1–5 & Part 1 narration.
