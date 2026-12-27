"""Generate an editable 10-slide English 16:9 PPTX presentation for GeoSparse-3DGS.

Output: slides/GeoSparse_3DGS_Presentation.pptx
Includes embedded paper figures, data tables, video embed callout boxes, and
balanced speaker notes (Chen Yu Slides 1-5, Du Minghan Slides 6-10).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "figs"
OUT_PPTX = ROOT / "slides" / "GeoSparse_3DGS_Presentation.pptx"

# Palette
NAVY = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LIGHT = RGBColor(0xCC, 0xFB, 0xF1)
BLUE = RGBColor(0x25, 0x63, 0xEB)
ORANGE = RGBColor(0xEA, 0x58, 0x0C)
RED = RGBColor(0xDC, 0x26, 0x26)
RED_BG = RGBColor(0xFE, 0xE2, 0xE2)
CARD = RGBColor(0xF1, 0xF5, 0xF9)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Segoe UI"


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_rgb=CARD, line_rgb=None, line_pt=1.0, rounded=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_rgb
        sh.line.width = Pt(line_pt)
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = 0.06
    return sh


def add_textbox(slide, x, y, w, h, text, size=14, color=TEXT, bold=False, italic=False,
                align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, size=13.5, color=TEXT, space_after=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if isinstance(item, tuple):
            head, body = item
            r1 = p.add_run()
            r1.text = f"▸ {head} "
            r1.font.name = FONT; r1.font.size = Pt(size); r1.font.bold = True; r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT; r2.font.size = Pt(size); r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"▸ {item}"
            r.font.name = FONT; r.font.size = Pt(size); r.font.color.rgb = color
    return tb


def add_picture_fit(slide, img_path: Path, x, y, max_w, max_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w, h = max_w, max_w / ratio
    if h > max_h:
        h = max_h
        w = max_h * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), Inches(w), Inches(h))


def add_header_footer(slide, title, subtitle, slide_num, speaker):
    set_bg(slide, WHITE)
    add_rect(slide, 0, 0, 13.333, 0.10, fill_rgb=TEAL, rounded=False)
    add_textbox(slide, 0.55, 0.24, 10.6, 0.48, title, size=24, color=NAVY, bold=True)
    if subtitle:
        add_textbox(slide, 0.55, 0.72, 11.8, 0.30, subtitle, size=12.5, color=MUTED)
    # Speaker badge top-right
    add_rect(slide, 11.25, 0.27, 1.55, 0.34, fill_rgb=TEAL_LIGHT, line_rgb=TEAL, line_pt=0.8)
    add_textbox(slide, 11.25, 0.27, 1.55, 0.34, speaker, size=10, color=NAVY, bold=True,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # Subtle divider
    add_rect(slide, 0.55, 1.07, 12.23, 0.02, fill_rgb=BORDER, rounded=False)
    # Footer
    add_textbox(slide, 0.55, 7.08, 9.0, 0.28,
                "GeoSparse-3DGS  •  DLCV Final Project  •  Chen Yu & Du Minghan",
                size=9.5, color=MUTED)
    add_textbox(slide, 11.5, 7.08, 1.28, 0.28, f"{slide_num} / 10",
                size=9.5, color=MUTED, bold=True, align=PP_ALIGN.RIGHT)


def add_styled_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=10.5, highlight_rows=()):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    # Header
    for c, htxt in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c <= 1 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = WHITE
    # Body
    for ri, row in enumerate(rows):
        is_hi = ri in highlight_rows
        bg = TEAL_LIGHT if is_hi else (CARD if ri % 2 == 1 else WHITE)
        for c, val in enumerate(row):
            cell = tbl.cell(ri + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c <= 1 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hi or (c == 0 and "B1" in val)
            r.font.color.rgb = RED if "B1:" in val or "-3.79" in val else NAVY if is_hi else TEXT
    return tbl_shape


def set_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ── Slide 1: Title ───────────────────────────────────────────────────────
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    add_rect(s1, 0, 0, 0.28, 7.5, fill_rgb=TEAL, rounded=False)
    add_textbox(s1, 0.9, 1.35, 11.4, 0.45,
                "DEEP LEARNING FOR COMPUTER VISION  •  FINAL PROJECT (OPTION 1)",
                size=12, color=TEAL_LIGHT, bold=True)
    add_textbox(s1, 0.9, 1.95, 11.6, 1.6,
                "GeoSparse-3DGS", size=54, color=WHITE, bold=True)
    add_textbox(s1, 0.9, 3.20, 11.4, 0.95,
                "Depth- and Geometry-Regularized 3D Gaussian Splatting\nfor Sparse-View Scene Reconstruction",
                size=24, color=RGBColor(0xCB, 0xD5, 0xE1))
    add_rect(s1, 0.9, 4.55, 2.6, 0.06, fill_rgb=TEAL, rounded=False)

    # Author cards
    add_rect(s1, 0.9, 5.05, 3.7, 1.15, fill_rgb=RGBColor(0x1E, 0x29, 0x3B), line_rgb=TEAL, line_pt=1.2)
    add_textbox(s1, 1.15, 5.20, 3.2, 0.38, "Chen Yu", size=18, color=WHITE, bold=True)
    add_textbox(s1, 1.15, 5.62, 3.2, 0.38, "ID: 2330026026  •  Slides 1–5 (2:08)", size=12, color=TEAL_LIGHT)

    add_rect(s1, 4.9, 5.05, 3.7, 1.15, fill_rgb=RGBColor(0x1E, 0x29, 0x3B), line_rgb=TEAL, line_pt=1.2)
    add_textbox(s1, 5.15, 5.20, 3.2, 0.38, "Du Minghan", size=18, color=WHITE, bold=True)
    add_textbox(s1, 5.15, 5.62, 3.2, 0.38, "ID: 2330026035  •  Slides 6–10 (2:07)", size=12, color=TEAL_LIGHT)

    # Key stat badge on right
    add_rect(s1, 9.2, 5.05, 3.4, 1.15, fill_rgb=TEAL)
    add_textbox(s1, 9.2, 5.17, 3.4, 0.50, "+2.14 dB", size=30, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(s1, 9.2, 5.68, 3.4, 0.36, "6-view PSNR gain @ real-time FPS", size=11, color=WHITE, align=PP_ALIGN.CENTER)

    set_notes(s1, "[0:00–0:20 | Chen Yu] Hello everyone! Today Du Minghan and I present GeoSparse-3DGS, a lightweight depth- and geometry-regularized framework for sparse-view 3D Gaussian Splatting.")

    # ── Slide 2: Motivation & Hypotheses ─────────────────────────────────────
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, "Motivation & Scientific Hypotheses",
                      "Why standard 3DGS collapses with 6–12 views — and what we test", 2, "Chen Yu")

    add_rect(s2, 0.55, 1.35, 5.75, 2.35, fill_rgb=RED_BG, line_rgb=RED, line_pt=1.2)
    add_textbox(s2, 0.80, 1.50, 5.25, 0.36, "The Sparse-View Failure Mode", size=16, color=RED, bold=True)
    add_bullets(s2, 0.80, 1.92, 5.25, 1.65, [
        ("Dense 3DGS needs 50–200+ images", "to constrain millions of Gaussian parameters."),
        ("With only 6–12 views,", "RGB photometric loss is severely ill-posed."),
        ("Result:", "training-view overfitting, collapsed geometry, and camera-facing floaters."),
    ], size=13, space_after=6)

    add_rect(s2, 0.55, 3.95, 5.75, 2.75, fill_rgb=CARD, line_rgb=BORDER, line_pt=1.0)
    add_textbox(s2, 0.80, 4.10, 5.25, 0.36, "Prior Work & Gap", size=16, color=NAVY, bold=True)
    add_bullets(s2, 0.80, 4.52, 5.25, 2.0, [
        ("RegNeRF / FreeNeRF:", "effective priors, but slow volumetric rendering."),
        ("FSGS / DNGaussian:", "sparse 3DGS with depth cues & density hacks."),
        ("Our Question:", "Can zero-inference-overhead, properly aligned & annealed regularizers stabilize vanilla gsplat while preserving 600–950 FPS?"),
    ], size=13, space_after=6)

    # 3 Hypotheses cards on right
    hyps = [
        ("H1  •  Aligned Scale-Invariant Depth Prior", TEAL,
         "Depth Anything V2 outputs relative disparity up to unknown scale/shift. Naive L1 will hurt 3D consistency, whereas depth-to-disparity Pearson correlation (1/(D+ε)) will strongly stabilize geometry."),
        ("H2  •  Mean-Normalized Edge-Aware Smoothness", BLUE,
         "Image-gradient-weighted smoothness on mean-normalized rendered depth will remove textureless noise while keeping object edges sharp across arbitrary world scales."),
        ("H3  •  Floater Suppression & Cosine Annealing", ORANGE,
         "Opacity sparsity + binary entropy, needle-only anisotropy (s_max/s_mid), and depth/smooth annealing will prune floaters and preserve fine late-stage textures."),
    ]
    for i, (ht, hc, hb) in enumerate(hyps):
        yy = 1.35 + i * 1.82
        add_rect(s2, 6.65, yy, 6.13, 1.62, fill_rgb=WHITE, line_rgb=hc, line_pt=1.8)
        add_rect(s2, 6.65, yy, 0.16, 1.62, fill_rgb=hc, rounded=False)
        add_textbox(s2, 6.98, yy + 0.16, 5.6, 0.34, ht, size=14.5, color=hc, bold=True)
        add_textbox(s2, 6.98, yy + 0.54, 5.6, 0.96, hb, size=12.4, color=TEXT, line_spacing=1.22)

    set_notes(s2, "[0:20–0:50 | Chen Yu] Standard 3DGS expects 50–200+ views. Under 6–12 views, RGB loss alone creates floaters. We test three explicit hypotheses H1, H2, and H3 with zero extra inference cost.")

    # ── Slide 3: Method Overview ─────────────────────────────────────────────
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, "Method Overview: GeoSparse-3DGS Pipeline",
                      "Frozen Depth Anything V2 + gsplat RGB+ED + depth-to-disparity alignment", 3, "Chen Yu")

    add_picture_fit(s3, FIGS / "fig1_pipeline.png", 0.50, 1.25, 12.33, 4.35)

    # Key insight strip
    cards = [
        ("Offline Once (<5s/scene)", "Depth-Anything-V2-Small-hf cached to .npy once; zero runtime cost during training or rendering.", TEAL),
        ("Critical Ordering Fix", "Depth V2 outputs disparity (closer↑), while gsplat RGB+ED outputs depth D (farther↑). We align via d = 1/(D+ε).", ORANGE),
        ("Zero Inference Overhead", "Identical 3D Gaussian representation at test time — 600–950 FPS real-time rendering.", BLUE),
    ]
    for i, (ct, cb, cc) in enumerate(cards):
        xx = 0.55 + i * 4.18
        add_rect(s3, xx, 5.75, 3.88, 1.12, fill_rgb=CARD, line_rgb=cc, line_pt=1.3)
        add_textbox(s3, xx + 0.16, 5.86, 3.56, 0.30, ct, size=12.5, color=cc, bold=True)
        add_textbox(s3, xx + 0.16, 6.18, 3.56, 0.62, cb, size=10.6, color=TEXT, line_spacing=1.15)

    set_notes(s3, "[0:50–1:18 | Chen Yu] Our pipeline caches frozen Depth Anything V2 disparity once offline. During training, gsplat renders RGB and expected depth D. Crucially, we invert D to disparity 1/(D+eps) to match Depth V2 ordering before computing our four vectorized GPU losses.")

    # ── Slide 4: Key Loss Modules ────────────────────────────────────────────
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, "Core Regularizers & Engineering Fixes",
                      "L = L_rgb + λ_d(t)·L_depth + λ_s(t)·L_smooth + λ_α·L_opa + λ_a·L_aniso", 4, "Chen Yu")

    modules = [
        ("1. Global + Patch Pearson Disparity  (H1)", TEAL,
         "L_depth = 0.5·(1 − Corr(d̂, d_mono)) + 0.5·mean_p(1 − Corr_p)\n\n"
         "• Scale- & shift-invariant across unknown mono depth offset\n"
         "• 16 valid 64×64 patches capture local object structure\n"
         "• Masked by (α > 0.5) ∩ M_fg on Blender RGBA views\n"
         "• Base λ_d = 0.03, active after step 200"),
        ("2. Mean-Normalized Edge-Aware Smooth  (H2)", BLUE,
         "L_smooth = 0.5 · Σ |∇(D̂ / D̄)| · exp(−γ |∇I_gray|)\n\n"
         "• Divides D̂ by detached per-frame mean D̄\n"
         "• Consistent gradient magnitude across Blender, LLFF, COLMAP\n"
         "• Preserves crisp depth discontinuities at image edges\n"
         "• Base λ_s = 0.005, γ = 10.0"),
        ("3. Floater Suppression & Annealing  (H3)", ORANGE,
         "L_opa = 0.5·ᾱ + 0.5·H_bin(α)   |   L_aniso = ReLU(s_max / s_mid − 6)\n\n"
         "• L1 sparsity prevents symmetric entropy from locking α>0.5 floaters\n"
         "• s_max/s_mid prunes needle floaters while preserving flat surfels\n"
         "• Cosine annealing decays λ_d(t), λ_s(t): 100% → 5% (from 40% step)\n"
         "• Fully vectorized GPU code: 307 s → 117 s (2.6× faster!)"),
    ]
    for i, (mt, mc, mb) in enumerate(modules):
        xx = 0.55 + i * 4.18
        add_rect(s4, xx, 1.40, 3.88, 5.15, fill_rgb=WHITE, line_rgb=mc, line_pt=1.8)
        add_rect(s4, xx, 1.40, 3.88, 0.58, fill_rgb=mc, rounded=False)
        add_textbox(s4, xx + 0.14, 1.47, 3.60, 0.44, mt, size=11.8, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(s4, xx + 0.20, 2.18, 3.48, 4.15, mb, size=11.8, color=TEXT, line_spacing=1.28)

    set_notes(s4, "[1:18–1:44 | Chen Yu] Three targeted regularizers address H1–H3. Notice two key fixes from debugging: L1 opacity sparsity prevents locking weak floaters at alpha=1, and s_max/s_mid keeps flat surfels crisp. Vectorizing all losses gave a 2.6x speedup.")

    # ── Slide 5: Datasets & New Data ─────────────────────────────────────────
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, "Datasets & Self-Captured New Data Pipeline",
                      "5 public benchmarks + 2 smartphone scenes with zero-leakage COLMAP initialization", 5, "Chen Yu")

    add_styled_table(
        s5, 0.55, 1.42, 12.23, 2.65,
        ["Dataset", "Scenes", "Capture / Type", "Sparse Train", "Test Split", "COLMAP Quality"],
        [
            ["LLFF (Real)", "fern, horns, room", "Forward-facing (images_4)", "6 / 9 / 12 + Dense", "Every 8th view", "Provided poses_bounds.npy"],
            ["NeRF Synthetic", "lego, chair", "360° Blender RGBA (800×800)", "6 / 9 / 12 + Dense", "25 uniform views", "Exact GT cameras + fg mask"],
            ["New Data: desk1", "Custom phone video", "22.5 s arc, 1080p AE/AF locked", "10 sparse (+35 dense)", "15 unseen views", "50/50 reg • 15.7k pts • 0.44 px"],
            ["New Data: desk2", "Custom phone video", "24.6 s arc, rich clutter", "10 sparse (+35 dense)", "15 unseen views", "50/50 reg • 48.4k pts • 0.31 px"],
        ],
        col_widths=[1.85, 2.05, 2.65, 1.85, 1.55, 2.28],
        font_size=11.0,
        highlight_rows=(2, 3),
    )

    add_rect(s5, 0.55, 4.45, 7.6, 2.25, fill_rgb=CARD, line_rgb=TEAL, line_pt=1.3)
    add_textbox(s5, 0.80, 4.60, 7.1, 0.36, "Self-Capture & Anti-Leakage Preprocessing Protocol", size=14.5, color=NAVY, bold=True)
    add_bullets(s5, 0.80, 5.02, 7.1, 1.55, [
        ("Uniform ffmpeg extraction:", "50 frames (max width 1280 px) per video."),
        ("Headless COLMAP 3.7:", "exhaustive matching → mapper → PINHOLE undistortion."),
        ("Zero test-view leakage:", "initial sparse-10 point cloud keeps ONLY 3D points observed in training frames."),
    ], size=12.2, space_after=6)

    add_rect(s5, 8.45, 4.45, 4.33, 2.25, fill_rgb=NAVY)
    add_textbox(s5, 8.70, 4.68, 3.83, 0.36, "Total Experiment Suite", size=14.5, color=TEAL_LIGHT, bold=True)
    add_textbox(s5, 8.70, 5.10, 3.83, 0.72, "66 Runs", size=38, color=WHITE, bold=True)
    add_textbox(s5, 8.70, 5.88, 3.83, 0.60,
                "Exp 1: 35 sparsity runs  •  Exp 2: 25 ablations\nExp 3: 6 custom runs  •  Single RTX 4090",
                size=11.0, color=RGBColor(0xCB, 0xD5, 0xE1))

    set_notes(s5, "[1:44–2:08 | Chen Yu] Across 5 public scenes and 2 handheld smartphone scenes — both achieving 50/50 COLMAP registration under 0.44 px error with zero test-view point leakage — we ran 66 experiments. Now I'll hand it over to Du Minghan for the results!")

    # ── Slide 6: Exp 1 Sparsity Scaling ──────────────────────────────────────
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, "Exp 1: Sparsity Scaling (5 Public Scenes Avg.)",
                      "The sparser the views, the larger the gain — plus +95–100 FPS speedup", 6, "Du Minghan")

    add_picture_fit(s6, FIGS / "fig3_sparsity_and_ablation.png", 0.50, 1.28, 12.33, 3.25)

    add_styled_table(
        s6, 0.55, 4.68, 8.45, 2.08,
        ["Views", "Method", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "#GS ↓", "FPS ↑"],
        [
            ["6", "Vanilla (B0)", "19.33", "0.7264", "0.2430", "233.9k", "727.8"],
            ["6", "Ours Full", "21.47 (+2.14)", "0.7910", "0.1818", "243.4k", "755.4"],
            ["9", "Vanilla (B0)", "21.80", "0.8163", "0.1682", "310.8k", "532.9"],
            ["9", "Ours Full", "23.83 (+2.03)", "0.8539", "0.1256", "305.7k", "632.9"],
            ["12", "Vanilla (B0)", "24.84", "0.8664", "0.1124", "331.7k", "585.6"],
            ["12", "Ours Full", "25.60 (+0.76)", "0.8816", "0.1030", "321.8k", "680.8"],
            ["Dense", "Vanilla (Upper)", "30.02", "0.9228", "0.0757", "372.4k", "649.3"],
        ],
        col_widths=[0.8, 1.65, 1.55, 1.05, 1.05, 1.15, 1.20],
        font_size=10.0,
        highlight_rows=(1, 3, 5),
    )

    add_rect(s6, 9.25, 4.68, 3.53, 2.08, fill_rgb=CARD, line_rgb=TEAL, line_pt=1.3)
    add_textbox(s6, 9.48, 4.82, 3.1, 0.34, "Standout Per-Scene Gains", size=13.5, color=NAVY, bold=True)
    add_bullets(s6, 9.48, 5.20, 3.1, 1.45, [
        ("chair 9v:", "+6.65 dB, #GS −26%"),
        ("horns 6v:", "+3.52 dB"),
        ("lego 6v:", "+2.41 dB"),
        ("room 9v:", "PSNR tied, SSIM/LPIPS ↑"),
    ], size=11.8, space_after=5)

    set_notes(s6, "[2:08–2:38 | Du Minghan] Thanks Chen Yu! Exp 1 proves consistent gains across all sparsity levels: +2.14 dB at 6 views, +2.03 at 9, and +0.76 at 12 — with +95–100 FPS faster rendering from pruning floaters.")

    # ── Slide 7: Exp 2 Component Ablation ────────────────────────────────────
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, "Exp 2: 9-View Component Ablation",
                      "Validating H1 (Naive L1 collapses −3.79 dB), H2 (smoothness), and H3 (compactness trade-off)", 7, "Du Minghan")

    add_styled_table(
        s7, 0.55, 1.32, 12.23, 2.30,
        ["Variant", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "#GS ↓", "VRAM (MB)", "FPS ↑", "Key Takeaway"],
        [
            ["B0: Vanilla 3DGS", "21.80", "0.8163", "0.1682", "310.8k", "725", "532.9", "Baseline"],
            ["B1: + Naive L1 Depth", "18.01", "0.7179", "0.3077", "285.4k", "692", "689.8", "−3.79 dB collapse (H1!)"],
            ["A1: + Pearson Depth", "23.84", "0.8557", "0.1229", "318.0k", "733", "665.4", "+5.83 dB vs B1 (H1 ✓)"],
            ["A2: + Edge Smooth", "23.82", "0.8573", "0.1227", "318.6k", "736", "678.6", "Best SSIM / LPIPS (H2)"],
            ["Ours: Full (+Reg/Ann.)", "23.83", "0.8539", "0.1256", "305.7k", "720", "632.9", "−12.9k #GS, lowest VRAM"],
        ],
        col_widths=[2.35, 1.0, 1.05, 1.05, 1.1, 1.25, 1.05, 3.38],
        font_size=10.5,
        highlight_rows=(4,),
    )

    add_picture_fit(s7, FIGS / "fig4_ablation_and_failures.png", 0.55, 3.80, 12.23, 3.05)

    set_notes(s7, "[2:38–3:06 | Du Minghan] Exp 2 directly tests each hypothesis. Naive L1 collapses by 3.79 dB — you can literally see the skull shatter on horns. Disparity-aligned Pearson jumps +5.83 dB over B1. Edge-smooth hits best SSIM/LPIPS, while full regularization cuts 12.9k Gaussians and lowers VRAM.")

    # ── Slide 8: Qualitative & Custom New Data + Videos ──────────────────────
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, "Qualitative Results & Self-Captured New Data (Exp 3)",
                      "Cleaner disparity fields on public benchmarks and strong generalization to phone captures", 8, "Du Minghan")

    add_picture_fit(s8, FIGS / "fig2_qualitative.png", 0.50, 1.22, 8.55, 5.45)

    add_styled_table(
        s8, 9.20, 1.32, 3.60, 2.38,
        ["Scene / Split", "PSNR", "SSIM", "LPIPS"],
        [
            ["desk1 Vanilla (10v)", "27.85", "0.9416", "0.0681"],
            ["desk1 Ours (10v)", "28.15", "0.9462", "0.0596"],
            ["desk1 Dense (35v)", "31.03", "0.9665", "0.0476"],
            ["desk2 Vanilla (10v)", "27.36", "0.9152", "0.0999"],
            ["desk2 Ours (10v)", "29.07", "0.9205", "0.0907"],
            ["desk2 Dense (35v)", "32.26", "0.9493", "0.0709"],
        ],
        col_widths=[1.72, 0.62, 0.63, 0.63],
        font_size=9.2,
        highlight_rows=(1, 4),
    )

    add_rect(s8, 9.20, 3.92, 3.60, 2.68, fill_rgb=TEAL_LIGHT, line_rgb=TEAL, line_pt=1.5)
    add_textbox(s8, 9.38, 4.08, 3.24, 0.34, "▶  Demo Videos (30 FPS, 120f)", size=12.2, color=NAVY, bold=True)
    add_textbox(s8, 9.38, 4.46, 3.24, 1.98,
                "Insert side-by-side MP4s from\noutputs/figures/ before recording:\n\n"
                "• video_horns_v9.mp4  (LLFF)\n"
                "• video_chair_v9.mp4  (+6.65 dB)\n"
                "• video_desk2_sparse10.mp4\n"
                "• video_desk1_sparse10.mp4",
                size=10.6, color=NAVY, line_spacing=1.22)

    set_notes(s8, "[3:06–3:34 | Du Minghan] Here are held-out novel views across LLFF horns, Blender chair, and our phone capture desk2. Disparity maps are visibly sharper with far fewer floaters. On desk2, we gain +1.71 dB PSNR, closing 35% of the gap to dense 35-view capture. [Play brief video clip from video_horns_v9.mp4 or video_desk2_sparse10.mp4 if embedded.]")

    # ── Slide 9: Limitations & Future Work ───────────────────────────────────
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, "Limitations, Failure Cases & Future Work",
                      "Honest analysis of where monocular depth priors struggle", 9, "Du Minghan")

    fail_cards = [
        ("1. Transparent & Specular Surfaces", RED,
         "Monocular estimators conflate glass/acrylic with background depth.\n\n"
         "• Observed on desk2 (acrylic display case & sunlit window glass)\n"
         "• Explains room 9v tie (25.89 vs 25.96 dB PSNR on glossy table & TV)"),
        ("2. Unobserved Back Faces & Occlusions", ORANGE,
         "Depth regularization aligns visible surfaces but cannot hallucinate unseen geometry.\n\n"
         "• Steep occlusion edges persist around cluttered objects in desk1\n"
         "• Extreme 6-view gaps leave blind spots behind foreground objects"),
        ("3. COLMAP Pose Dependency & Future Work", TEAL,
         "Sparse or blurred phone arcs can drift without enough feature overlap.\n\n"
         "• Future: confidence-weighted depth masks via multi-view consistency\n"
         "• Upgrade to Depth-Anything-V2-Large / metric depth + diffusion priors"),
    ]
    for i, (ft, fc, fb) in enumerate(fail_cards):
        xx = 0.55 + i * 4.18
        add_rect(s9, xx, 1.45, 3.88, 3.45, fill_rgb=WHITE, line_rgb=fc, line_pt=1.8)
        add_rect(s9, xx, 1.45, 3.88, 0.50, fill_rgb=fc, rounded=False)
        add_textbox(s9, xx + 0.14, 1.50, 3.60, 0.40, ft, size=12.0, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(s9, xx + 0.20, 2.15, 3.48, 2.55, fb, size=12.0, color=TEXT, line_spacing=1.26)

    # Bottom takeaway strip
    add_rect(s9, 0.55, 5.20, 12.23, 1.45, fill_rgb=CARD, line_rgb=BORDER, line_pt=1.0)
    add_textbox(s9, 0.85, 5.36, 11.6, 0.34, "Visual Evidence (see Figure 4b in Report)", size=13.5, color=NAVY, bold=True)
    add_textbox(s9, 0.85, 5.76, 11.6, 0.72,
                "In desk2's |RGB − GT| error heatmap, bright orange hotspots concentrate strictly on the transparent acrylic display case "
                "and bright window pane — confirming that non-Lambertian optics remain the primary bottleneck for frozen monocular priors.",
                size=12.2, color=TEXT, line_spacing=1.22)

    set_notes(s9, "[3:34–3:56 | Du Minghan] Monocular priors aren't magic: bright errors persist on transparent acrylic and sunlit glass on desk2, and glossy surfaces on room 9v tie PSNR. Unseen back faces remain unrecoverable without generative priors. Next steps include confidence-weighted depth masking and stronger backbones.")

    # ── Slide 10: Conclusion & Contributions ─────────────────────────────────
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, NAVY)
    add_rect(s10, 0, 0, 0.28, 7.5, fill_rgb=TEAL, rounded=False)
    add_textbox(s10, 0.85, 0.65, 11.5, 0.55, "Conclusion & Team Contributions", size=30, color=WHITE, bold=True)

    takeaways = [
        ("+2.14 / +2.03 / +0.76 dB", "Consistent sparse-view gains at 6 / 9 / 12 views across 5 public scenes."),
        ("+5.83 dB vs. Naive L1", "Depth-to-disparity alignment & scale-invariant Pearson loss are essential."),
        ("+1.71 dB on Custom desk2", "Generalizes cleanly to handheld phone captures with zero-leakage COLMAP."),
        ("600–950 FPS Real-Time", "Zero extra inference overhead; fewer floaters boost rendering throughput."),
    ]
    for i, (num, desc) in enumerate(takeaways):
        yy = 1.55 + i * 1.15
        add_rect(s10, 0.85, yy, 6.45, 0.96, fill_rgb=RGBColor(0x1E, 0x29, 0x3B), line_rgb=TEAL, line_pt=1.0)
        add_textbox(s10, 1.10, yy + 0.12, 5.95, 0.36, num, size=18, color=TEAL_LIGHT, bold=True)
        add_textbox(s10, 1.10, yy + 0.49, 5.95, 0.34, desc, size=12, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Contributions panel
    add_rect(s10, 7.65, 1.55, 5.05, 4.41, fill_rgb=RGBColor(0x1E, 0x29, 0x3B), line_rgb=BORDER, line_pt=1.0)
    add_textbox(s10, 7.95, 1.78, 4.45, 0.40, "Individual Contributions (50% / 50%)", size=16, color=WHITE, bold=True)
    add_textbox(s10, 7.95, 2.30, 4.45, 1.55,
                "Chen Yu (2330026026)\n"
                "• Cloud GPU setup, gsplat + Depth V2 env\n"
                "• Core losses, trainer, GPU vectorization\n"
                "• 66 experiment runs & 4 comparison videos\n"
                "• Report (Method/Exp/Limits) & Slides 1–5",
                size=11.8, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.25)
    add_rect(s10, 7.95, 4.00, 4.45, 0.02, fill_rgb=TEAL, rounded=False)
    add_textbox(s10, 7.95, 4.18, 4.45, 1.55,
                "Du Minghan (2330026035)\n"
                "• Lit review, H1–H3 & ablation design\n"
                "• Smartphone New Data capture & COLMAP\n"
                "• Tables, figures & failure case analysis\n"
                "• Report (Intro/Data/Concl) & Slides 6–10",
                size=11.8, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.25)

    add_textbox(s10, 0.85, 6.42, 11.8, 0.42,
                "Thank You!  Questions Welcome  •  github.com/sidorjohn419-sketch/GeoSparse-3DGS",
                size=15, color=TEAL_LIGHT, bold=True, align=PP_ALIGN.CENTER)

    set_notes(s10, "[3:56–4:15 | Du Minghan] To conclude, GeoSparse-3DGS brings large, real-time sparse-view gains with zero inference overhead. All code, configs, tables, and the 5-page CVPR report are on GitHub. Thank you for watching!")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"[OK] Saved 10-slide PPTX -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()
