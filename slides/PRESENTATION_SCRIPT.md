# GeoSparse-3DGS — 4:17 English Presentation Script (11-Slide Minimalist Deck)

- **Deck**: `slides/GeoSparse_3DGS_Presentation_Final.pptx` (11 slides, Option A)
- **Target Duration**: **4 minutes 17 seconds** (strictly under the 5:00 hard cap, ~43 s buffer)
- **Speaker Split & Pacing (Balanced ~50 / 50)**:
  - **Chen Yu (`2330026026`)**: Slides 1–5 (`0:00 – 2:05`, 237 words, ~114 wpm) — *Introduction, Problem, Method, Data & Protocol*
  - **Du Minghan (`2330026035`)**: Slides 6–11 (`2:05 – 4:17`, 294 words, ~134 wpm) — *Benchmarks, Ablation, Smartphone Capture, Live Motion Demo, Limitations & Summary*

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

## Part 2 — Du Minghan (`2330026035`, Slides 6–11 | `2:05 – 4:17`)

### Slide 6 — PSNR rose in 14 of 15 comparisons (`2:05 – 2:29`)
> Thanks, Chen Yu. First, let's look at the five public scenes. Higher PSNR means a sharper match to the real view. Our model won in fourteen of fifteen tests, gaining 2.14 dB at six views and 2.03 dB at nine views. Even without the chair, the other four scenes still gained 0.87 dB.

### Slide 7 — Aligned Pearson drives +5.83 dB over Naive L1 (`2:29 – 2:55`)
> Next, we tested each part of our method at nine views. Look at the horns on the right. A naive L1 depth loss drops PSNR by 3.79 dB, blurring the skull. Aligning depth with Pearson jumps back by 5.83 dB. Our full model keeps that accuracy with four percent fewer Gaussians.

### Slide 8 — Both phone scenes improved with ten views (`2:55 – 3:17`)
> Now let's look at the two phone videos Chen Yu introduced. With ten training views, both scenes improved. On the computer desk, PSNR rose by 0.30 dB with a much cleaner depth map. On the display shelf, we gained 1.71 dB, closing 35 percent of the gap to dense views.

### Slide 9 — Novel views in motion: Standard vs. GeoSparse [LIVE DEMO] (`3:17 – 3:37`)
*(Both 4-second looping videos play side by side)*
> Here you can see the scenes in motion, with standard 3DGS on the left and our model on the right. On the horns, we gain 2.23 dB and the bright floating patches behind the skull disappear. On the display shelf, the moving view stays sharp at over 640 FPS.

### Slide 10 — Where monocular priors still struggle (`3:37 – 3:57`)
> Of course, our method still has limits. In the error maps, the clear plastic case and the hidden desk edge still show mistakes. The room scene also had a tiny 0.07 dB dip in PSNR. Next, we can trust the depth less whenever different views disagree.

### Slide 11 — Depth regularization fixes sparse-view 3DGS (`3:57 – 4:17`)
> So, do depth cues help with sparse views? Yes. We gain up to 2.14 dB on public scenes and 1.71 dB on real phone video. Because depth is only used during training, rendering stays fast at over 630 FPS with no extra network. Thank you.

---

## Recording & Playback Checklist
1. Open `slides/GeoSparse_3DGS_Presentation_Final.pptx` in Microsoft PowerPoint and enter **Slide Show** mode once on **Slide 9** to confirm both looping videos start automatically (if Office prompts for media playback, set **Playback → Start: Automatically + Loop until Stopped + Volume: Mute**).
2. Record screen + mic at 1080p 30fps with a natural handoff at `2:05` between Slide 5 and Slide 6.
3. Verify final video duration is **4:00 – 4:40** (strictly ≤ 5:00).
