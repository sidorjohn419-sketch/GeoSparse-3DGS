# GeoSparse-3DGS — 4:18 English Presentation Script (11-Slide Minimalist Deck)

- **Deck**: `slides/GeoSparse_3DGS_Presentation_Final.pptx` (11 slides, Option A)
- **Target Duration**: **4 minutes 18 seconds** (strictly under the 5:00 hard cap, ~42 s buffer)
- **Speaker Split & Pacing (Balanced ~50 / 50)**:
  - **Chen Yu (`2330026026`)**: Slides 1–5 (`0:00 – 2:05`, 234 words, ~112 wpm) — *Introduction, Problem, Method, Data & Protocol*
  - **Du Minghan (`2330026035`)**: Slides 6–11 (`2:05 – 4:18`, 285 words, ~129 wpm) — *Benchmarks, Ablation, Smartphone Capture, Live Motion Demo, Limitations & Summary*

---

## Part 1 — Chen Yu (`2330026026`, Slides 1–5 | `0:00 – 2:05`)

### Slide 1 — GeoSparse-3DGS (`0:00 – 0:16`)
> Hello, I'm Chen Yu. Du Minghan and I built GeoSparse-3DGS. We wanted to learn whether depth cues could help us reconstruct a scene from just a few training photos.

### Slide 2 — What happens when the camera moves? (`0:16 – 0:43`)
> Look at the green strip along the top of this chair. Standard Gaussian splatting leaves a blur around the left corner. With so few views, several different shapes can explain the same training images. Our model uses a depth estimate from each photo to narrow down those possibilities.

### Slide 3 — How we align depth with disparity (`0:43 – 1:10`)
> The front of the table is closer than the TV. Our renderer gives the table a smaller depth value, but Depth Anything gives it a larger disparity value. We invert the rendered depth so the two maps agree on which object is closer. Pearson correlation then lets us compare them without knowing precise distances.

### Slide 4 — How depth guides the reconstruction (`1:10 – 1:36`)
> The bright yellow patches behind the skull suggest that parts of the background are too close. We compare depth across the whole image and in small patches. We also smooth flat surfaces while preserving edges and penalize thin, stray Gaussians. Late in training, we relax the depth constraints so fine details can emerge.

### Slide 5 — Five public scenes and two phone videos (`1:36 – 2:05`)
> We used five public scenes and filmed two more on a phone. For each video, COLMAP estimated the camera poses and point cloud from all fifty frames. We kept points visible in training views. Both methods used ten images for color supervision and the same fifteen for testing. Minghan will show what changed.

---

## Part 2 — Du Minghan (`2330026035`, Slides 6–11 | `2:05 – 4:18`)

### Slide 6 — PSNR rose in 14 of 15 comparisons (`2:05 – 2:29`)
> Thanks, Chen Yu. Starting with the five public scenes, GeoSparse improves PSNR, our image accuracy score, in 14 of 15 comparisons. It also improves SSIM and LPIPS in all 15. Gains peak at +2.14 dB for six views. Even without Chair, the other four scenes still average +0.87 dB at nine views.

### Slide 7 — Aligned Pearson drives +5.83 dB over Naive L1 (`2:29 – 2:56`)
> Next, our nine-view ablation tests the three design choices Chen Yu described. Naive L1 collapses PSNR by 3.79 dB. On Horns, inverted depth blurs the background into the skull. Switching to aligned Pearson recovers +5.83 dB. Edge-aware smoothness gives the best perceptual scores, while stray-Gaussian penalties and annealing cut nearly thirteen thousand Gaussians at the lowest memory.

### Slide 8 — Both phone scenes improved with ten views (`2:56 – 3:18`)
> Turning to the two phone videos Chen Yu just set up, both scenes improve on every metric with ten training views. On the computer desk, PSNR gains 0.30 dB while cutting 12.7 thousand floaters. On the display shelf, GeoSparse gains +1.71 dB, closing 35 percent of the gap to a dense capture.

### Slide 9 — Novel views in motion: Standard vs. GeoSparse [LIVE DEMO] (`3:18 – 3:38`)
*(Both 4-second looping videos play side by side)*
> Here are novel views in motion: standard 3DGS on the left, labeled Vanilla, and GeoSparse on the right, with RGB above disparity. On Horns, bright floating patches behind the skull vanish as the camera moves. On the display shelf, geometry stays crisp at over 640 FPS.

### Slide 10 — Where monocular priors still struggle (`3:38 – 3:59`)
> We also see clear failure modes. Monocular depth struggles with the transparent acrylic case on the shelf and unseen desk-edge occlusions. Room at nine views was our only slight PSNR dip, though SSIM and LPIPS still improved. Next, we plan multi-view confidence masks, 2DGS surfels, and metric priors.

### Slide 11 — Depth regularization fixes sparse-view 3DGS (`3:59 – 4:18`)
> To answer our opening question: yes. Aligned depth cues give GeoSparse-3DGS up to +2.14 dB at six views, +5.83 dB over Naive L1, and +1.71 dB on real phone video. It renders at 633 to 755 FPS on one RTX 4090, with zero extra inference network. Thank you.

---

## Recording & Playback Checklist
1. Open `slides/GeoSparse_3DGS_Presentation_Final.pptx` in Microsoft PowerPoint and enter **Slide Show** mode once on **Slide 9** to confirm both looping videos start automatically (if Office prompts for media playback, set **Playback → Start: Automatically + Loop until Stopped + Volume: Mute**).
2. Record screen + mic at 1080p 30fps with a natural handoff at `2:05` between Slide 5 and Slide 6.
3. Verify final video duration is **4:00 – 4:40** (strictly ≤ 5:00).
