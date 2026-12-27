# GeoSparse-3DGS — 4:15 Balanced Dual-Speaker Presentation Script

- **Target duration:** **4 min 15 sec** (strictly within course requirement **4:00–4:30**, hard cap **< 5:00**)
- **Speaker balance:**
  - **Chen Yu (2330026026):** `0:00 – 2:08` (**2:08**, Slides 1–5, ~290 words)
  - **Du Minghan (2330026035):** `2:08 – 4:15` (**2:07**, Slides 6–10, ~290 words)
- **Speaking pace:** ~135 words/min (clear, unhurried academic tone)

---

## Part 1 — Chen Yu (`0:00 – 2:08`)

### Slide 1 — Title Slide (`0:00 – 0:18`)
Hello everyone! I am Chen Yu, and together with my teammate Du Minghan, we present **GeoSparse-3DGS**: depth- and geometry-regularized 3D Gaussian Splatting for sparse-view scene reconstruction. In short, our method improves 6-view PSNR by **+2.14 dB** while preserving real-time rendering speeds of over 600 frames per second.

### Slide 2 — Motivation & Scientific Hypotheses (`0:18 – 0:50`)
Standard 3D Gaussian Splatting delivers photorealistic synthesis from 50 to 200 images, but when only 6 to 12 views are available, RGB photometric loss alone is severely under-constrained. The optimizer creates semi-transparent floating artifacts—or floaters—right in front of training cameras. Prior few-shot NeRF methods fix this slowly, while sparse 3DGS works add extra heuristics. We investigate whether carefully aligned, annealed regularizers can stabilize `gsplat` with **zero extra inference cost**, through three hypotheses: **H1**, scale-invariant aligned Pearson depth correlation outperforms naive L1; **H2**, mean-normalized edge-aware smoothness cleans textureless surfaces; and **H3**, floater suppression with annealing cuts redundant Gaussians while preserving detail.

### Slide 3 — Method Overview (`0:50 – 1:18`)
Here is our pipeline. First, a frozen **Depth Anything V2 Small** model caches relative disparity maps once offline in under 5 seconds per scene. During training, `gsplat` renders both RGB and expected ray depth via `RGB+ED` mode. Here is a **critical ordering fix**: Depth Anything V2 outputs relative *disparity*, where closer objects are larger, whereas `RGB+ED` outputs expected *depth*, where farther objects are larger. We invert rendered depth via one over D plus epsilon before applying four fully vectorized GPU losses.

### Slide 4 — Core Regularizers & Engineering Fixes (`1:18 – 1:44`)
Our objective adds three geometric terms. First, a **global plus 16-patch Pearson disparity loss** invariant to unknown scale and shift. Second, a **mean-normalized edge-aware smoothness loss** that behaves consistently across Blender, LLFF, and COLMAP scales. Third, **floater suppression**: we combine L1 opacity sparsity with binary entropy—preventing weak floaters above 0.5 from locking to 1—and penalize only needle-like ratios `s_max / s_mid` to preserve flat surfels. Cosine annealing decays depth and smoothness weights from 100% down to 5%, and GPU vectorization cut training time by **2.6 times**, from 307 to 117 seconds.

### Slide 5 — Datasets & Self-Captured New Data (`1:44 – 2:08`)
We evaluate on five standard public scenes—LLFF `fern`, `horns`, `room`, and NeRF Synthetic `lego`, `chair`—plus **two self-captured smartphone scenes**, `desk1` and `desk2`. After extracting 50 frames per video and running headless COLMAP, both achieved **50 out of 50 registered images** under 0.44 pixels error. Crucially, our sparse-10 initialization filters out 3D points unseen by training frames to prevent test-view leakage. In total, we ran **66 experiments** on a single RTX 4090. Now I'll hand over to Minghan for the results!

---

## Part 2 — Du Minghan (`2:08 – 4:15`)

### Slide 6 — Exp 1: Sparsity Scaling (`2:08 – 2:38`)
Thanks, Chen Yu! Looking at Experiment 1 averaged across all five public scenes, GeoSparse-3DGS beats vanilla 3DGS on **every single quality metric** at 6, 9, and 12 views. Even better, the margin widens monotonically as inputs grow sparser: **+2.14 dB** at 6 views, **+2.03 dB** at 9 views, and **+0.76 dB** at 12 views. At 9 and 12 views, pruning floaters also cuts redundant Gaussians and boosts throughput by **+95 to +100 FPS**. Highlights include **+6.65 dB** on `chair` 9-view and **+3.52 dB** on `horns` 6-view.

### Slide 7 — Exp 2: 9-View Component Ablation (`2:38 – 3:06`)
Experiment 2 isolates each hypothesis at 9 views. Look at **B1, Naive L1 depth**: ignoring scale, shift, and depth ordering causes a **-3.79 dB collapse**, down to 18.01 dB—you can literally see the dinosaur skull shatter on `horns`. Switching to our aligned Pearson loss in **A1** restores **+5.83 dB** over B1. Adding edge-aware smoothness (**A2**) achieves the best SSIM and LPIPS by smoothing flat walls. Finally, **Ours Full** keeps peak PSNR while removing **12.9 thousand Gaussians** and lowering VRAM below the baseline.

### Slide 8 — Qualitative Results & Self-Captured New Data (`3:06 – 3:34`)
*[Cue: optionally play 4–6 seconds silently of `video_horns_v9.mp4` or `video_desk2_sparse10.mp4` while speaking]*  
Visually, GeoSparse-3DGS removes heavy background floaters on `horns`, eliminates ghosting on `chair`, and sharpens disparity edges across our real-world captures. Quantitatively on our new data, `desk1` improves by **+0.30 dB** while gaining **+66.5 FPS**, and the cluttered `desk2` scene jumps **+1.71 dB**—from 27.36 to 29.07 dB, recovering **35% of the gap** to the dense 35-view upper bound.

### Slide 9 — Limitations, Failure Cases & Future Work (`3:34 – 3:56`)
To be transparent about limitations: first, frozen monocular priors struggle on **transparent and specular surfaces**—notice the bright error hotspots on the acrylic display case and sunlit window in `desk2`, and why glossy surfaces on `room` 9-view tie PSNR at 25.89 versus 25.96 dB. Second, regularization cannot hallucinate **unobserved back faces**. Third, blurred phone captures can cause **COLMAP drift**. Future work includes confidence-weighted depth masking, stronger metric depth backbones, and generative priors for occluded regions.

### Slide 10 — Conclusion & Contributions (`3:56 – 4:15`)
In summary, GeoSparse-3DGS delivers strong, consistent sparse-view gains—up to **+2.14 dB** on public benchmarks and **+1.71 dB** on self-captured phone data—with real-time **600 to 950 FPS** and zero extra inference cost. Both teammates contributed equally across code, experiments, new data, report, and slides. All code, configs, tables, and our 5-page CVPR report are on GitHub. Thank you for watching!

---

## Recording Checklist
- Embed `outputs/figures/video_horns_v9.mp4` and/or `video_desk2_sparse10.mp4` onto Slide 8 in PowerPoint (Trim to 4s loop, auto-play muted while Du Minghan narrates).
- Do one dry run with a stopwatch — aim for **4:10–4:25**, never exceed **5:00**.
- Export slides as PDF (`slides/GeoSparse_3DGS_Presentation.pdf`) alongside the video for submission!
