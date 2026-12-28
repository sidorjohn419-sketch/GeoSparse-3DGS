# GeoSparse-3DGS — 4:17 English Presentation Script (11-Slide Minimalist Deck)

- **Deck**: `slides/GeoSparse_3DGS_Presentation_Final.pptx` (11 slides, Option A)
- **Target Duration**: **4 minutes 17 seconds** (strictly under the 5:00 hard cap, ~43 s buffer)
- **Speaker Split (Balanced ~50 / 50)**:
  - **Chen Yu (`2330026026`)**: Slides 1–5 (`0:00 – 2:05`, ~2 min 05 s) — *Introduction, Problem, Method, Data & Protocol*
  - **Du Minghan (`2330026035`)**: Slides 6–11 (`2:05 – 4:17`, ~2 min 12 s) — *Benchmarks, Ablation, Smartphone Capture, Live Motion Demo, Limitations & Summary*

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

### Slide 6 — PSNR rose in 14 of 15 comparisons (`2:05 – 2:30`)
> Thanks, Chen Yu. Across the five public benchmarks, GeoSparse improves PSNR in 14 of 15 settings and beats standard 3DGS on SSIM and LPIPS in all 15 runs. Gains peak at six views with +2.14 dB and nine views with +2.03 dB, while nine- and twelve-view models also use fewer Gaussians and render 95 to 100 FPS faster. Even excluding Chair's +6.65 dB jump, the other four scenes still average +0.87 dB at nine views.

### Slide 7 — Aligned Pearson drives +5.83 dB over Naive L1 (`2:30 – 2:58`)
> Our nine-view ablation validates all three hypotheses. Simply matching expected depth to monocular disparity with Naive L1 collapses PSNR by 3.79 dB — on Horns on the right, it drops to 16.00 dB as inverted depth blurs the background into the skull. Switching to aligned global-plus-patch Pearson recovers +5.83 dB immediately. Adding edge-aware smoothness gives the best SSIM and LPIPS, and our full model with floater suppression and cosine annealing keeps peak PSNR while cutting 12,852 Gaussians and achieving the lowest memory at 720 MB.

### Slide 8 — Both phone scenes improved with ten views (`2:58 – 3:20`)
> On our two handheld smartphone captures with only ten training views and zero test-view point leakage, both scenes improve on every metric. On the computer desk, PSNR increases by 0.30 dB while LPIPS drops by 12.5 percent, cutting 12.7 thousand floaters and speeding up rendering by 66 FPS. On the cluttered display shelf, GeoSparse gains +1.71 dB, recovering 35 percent of the gap toward a 35-view dense capture.

### Slide 9 — Novel views in motion: Vanilla vs. GeoSparse [LIVE DEMO] (`3:20 – 3:40`)
*(Both 4-second looping videos auto-play side by side)*
> Here you can see novel viewpoints in motion: Vanilla 3DGS on the left, GeoSparse on the right, with RGB on top and inverse depth below. On Horns, the bright floating artifacts behind the skull completely disappear as the camera orbits. On our phone-captured display shelf, geometry stays crisp and stable at over 640 FPS — with zero depth network running at inference time.

### Slide 10 — Where monocular priors still struggle (`3:40 – 4:00`)
> We also see clear failure modes. Monocular depth struggles with the transparent acrylic case on the shelf and cannot hallucinate occluded desk edges unseen in training. Room at nine views was our only slight PSNR dip on specular surfaces, though SSIM and LPIPS still improved. Next, we plan multi-view confidence masking, 2DGS planar surfels, and metric or generative priors for occlusions.

### Slide 11 — Depth regularization fixes sparse-view 3DGS (`4:00 – 4:17`)
> In summary, GeoSparse-3DGS brings up to +2.14 dB at six views, +5.83 dB over naive L1 depth, and +1.71 dB on real phone video — all with zero extra inference network, rendering at 633 to 755 FPS on an RTX 4090. All code and results are available on our GitHub repository. Thank you for listening.

---

## Recording & Playback Checklist
1. Open `slides/GeoSparse_3DGS_Presentation_Final.pptx` in Microsoft PowerPoint and enter **Slide Show** mode once on **Slide 9** to confirm both looping videos start automatically (if PowerPoint asks to enable media or update playback, click **Playback → Start: Automatically + Loop until Stopped + Volume: Mute** for both videos).
2. Record screen + mic at 1080p 30fps (OBS / PowerPoint Record / Zoom) with clear handoff at `2:05` between Slide 5 and Slide 6.
3. Verify final video duration is **4:00 – 4:40** (strictly ≤ 5:00).
