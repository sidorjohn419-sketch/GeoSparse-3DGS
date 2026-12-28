"""
Patch the minimalist 10-slide GeoSparse-3DGS PowerPoint deck using Option A:
- Slides 1-5 (Chen Yu): 100% UNTOUCHED (no shape, text, layout, or note changes).
- Slides 6-8 (Du Minghan): Aligned with the finalized 5-page CVPR paper & exact metrics.
- NEW Slide 9 (Dark): Live Motion Demo with 2 side-by-side embedded H.264 MP4 loops
  (LLFF horns 9v & Phone Display shelf 10v) with crisp poster frames and autoplay/loop XML.
- Slide 10 (orig. Slide 9): Limitations & Future Work with mechanism captions and 3 next steps.
- Slide 11 (orig. Slide 10): Summary, 50/50 balanced team credits with student IDs, and GitHub link.
- Updated English Speaker Notes for Slides 6-11 (~2:12, total presentation ~4:17).
"""

import os
import cv2
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn

ROOT = r"c:\Users\mh\Desktop\CV_Project"
SRC_PPTX = os.path.join(ROOT, "slides", "original_10slide_backup.pptx")
OUT_PPTX = os.path.join(ROOT, "slides", "GeoSparse_3DGS_Presentation_Final.pptx")
POSTER_DIR = os.path.join(ROOT, "slides", "_posters_tmp")

VID_HORNS = os.path.join(ROOT, "outputs", "figures", "video_horns_v9.mp4")
VID_DESK2 = os.path.join(ROOT, "outputs", "figures", "video_desk2_sparse10.mp4")

# Exact palette sampled from the minimalist template
C_DARK_BG   = RGBColor(0x17, 0x12, 0x2F)
C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
C_INK       = RGBColor(0x19, 0x15, 0x31)
C_SUB_LIGHT = RGBColor(0x4B, 0x4B, 0x63)
C_SUB_DARK  = RGBColor(0xE9, 0xE5, 0xF5)
C_BODY_DARK = RGBColor(0xE6, 0xE1, 0xF3)
C_FOOT_DARK = RGBColor(0xC9, 0xBF, 0xDE)
C_PURPLE    = RGBColor(0x67, 0x35, 0xB8)
C_PEACH     = RGBColor(0xFF, 0xAE, 0x74)
C_ALERT_BG  = RGBColor(0xFC, 0xE6, 0xD7)
C_ALERT_TXT = RGBColor(0x95, 0x2E, 0x1A)


def set_single_para(shape, text, size_pt=None, bold=None, color=None, font_name="Arial", align=PP_ALIGN.LEFT):
    tf = shape.text_frame
    tf.word_wrap = True
    # Preserve existing formatting from first run if not explicitly overridden
    orig_font = None
    if tf.paragraphs and tf.paragraphs[0].runs:
        orig_font = tf.paragraphs[0].runs[0].font
    orig_size = orig_font.size if (orig_font and orig_font.size) else Pt(16)
    orig_bold = orig_font.bold if (orig_font and orig_font.bold is not None) else False
    orig_color = None
    if orig_font and orig_font.color and orig_font.color.type == 1:
        orig_color = orig_font.color.rgb

    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(size_pt) if size_pt is not None else orig_size
    r.font.bold = bold if bold is not None else orig_bold
    if color is not None:
        r.font.color.rgb = color
    elif orig_color is not None:
        r.font.color.rgb = orig_color


def add_textbox(slide, left, top, width, height, text, size_pt, color, bold=False, align=PP_ALIGN.LEFT, line_spacing=None):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    if line_spacing is not None:
        p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = "Arial"
    r.font.size = Pt(size_pt)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.clear()
    tf.text = text


def extract_poster(video_path, out_png, frame_idx=25):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
    cv2.imwrite(out_png, frame)
    return out_png


def configure_movies_autoplay_loop(slide, movie_shape_ids):
    """
    Set PowerPoint OOXML timing so both embedded videos start automatically
    with slide entry, loop continuously until stopped, and stay muted.
    """
    sld = slide._element
    old_timing = sld.find(qn("p:timing"))
    if old_timing is not None:
        sld.remove(old_timing)

    media_nodes = []
    for idx, spid in enumerate(movie_shape_ids):
        nid_base = 10 + idx * 10
        media_nodes.append(f"""
          <p:video>
            <p:cMediaNode vol="0" mute="1">
              <p:cTn id="{nid_base}" repeatCount="indefinite" fill="hold">
                <p:stCondLst>
                  <p:cond delay="0"/>
                </p:stCondLst>
              </p:cTn>
              <p:tgtEl>
                <p:spTgt spid="{spid}"/>
              </p:tgtEl>
            </p:cMediaNode>
          </p:video>
        """)

    timing_xml = f"""
    <p:timing {nsdecls('p')}>
      <p:tnLst>
        <p:par>
          <p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">
            <p:childTnLst>
              <p:seq concurrent="1" nextAc="seek">
                <p:cTn id="2" dur="indefinite" nodeType="mainSeq">
                  <p:childTnLst>
                    <p:par>
                      <p:cTn id="3" fill="hold">
                        <p:stCondLst>
                          <p:cond delay="0"/>
                        </p:stCondLst>
                        <p:childTnLst>
                          <p:par>
                            <p:cTn id="4" fill="hold">
                              <p:stCondLst>
                                <p:cond delay="0"/>
                              </p:stCondLst>
                              <p:childTnLst>
                                <p:par>
                                  <p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="withEffect">
                                    <p:stCondLst>
                                      <p:cond delay="0"/>
                                    </p:stCondLst>
                                    <p:childTnLst>
                                      {''.join(media_nodes)}
                                    </p:childTnLst>
                                  </p:cTn>
                                </p:par>
                              </p:childTnLst>
                            </p:cTn>
                          </p:par>
                        </p:childTnLst>
                      </p:cTn>
                    </p:par>
                  </p:childTnLst>
                </p:cTn>
                <p:prevCondLst>
                  <p:cond evt="onPrev" delay="0">
                    <p:tgtEl><p:sldTgt/></p:tgtEl>
                  </p:cond>
                </p:prevCondLst>
                <p:nextCondLst>
                  <p:cond evt="onNext" delay="0">
                    <p:tgtEl><p:sldTgt/></p:tgtEl>
                  </p:cond>
                </p:nextCondLst>
              </p:seq>
            </p:childTnLst>
          </p:cTn>
        </p:par>
      </p:tnLst>
    </p:timing>
    """
    sld.append(parse_xml(timing_xml))


def move_slide(prs, old_index, new_index):
    """Move a slide from old_index to new_index in prs.slides._sldIdLst."""
    sldIdLst = prs.slides._sldIdLst
    slides = list(sldIdLst)
    el = slides[old_index]
    sldIdLst.remove(el)
    sldIdLst.insert(new_index, el)


def main():
    prs = Presentation(SRC_PPTX)
    assert len(prs.slides) == 10, f"Expected 10 slides, got {len(prs.slides)}"

    # =========================================================================
    # SLIDES 1-5: STRICTLY UNTOUCHED (Chen Yu's section)
    # =========================================================================

    # =========================================================================
    # SLIDE 6 (index 5): Exp 1 — Sparse-View Benchmarks (White)
    # =========================================================================
    s6 = prs.slides[5]
    set_single_para(
        s6.shapes[2],
        "SSIM rose and LPIPS fell in all 15 runs; 9–12 views also cut floaters and gain +95–100 FPS",
        size_pt=17.5, bold=False, color=C_SUB_LIGHT
    )
    add_textbox(
        s6, left=0.65, top=5.98, width=5.85, height=0.35,
        text="GeoSparse mean PSNR: 21.47 / 23.83 / 25.60 dB vs. Dense 30.02 dB",
        size_pt=12.5, color=C_SUB_LIGHT, bold=False
    )
    set_single_para(
        s6.shapes[6],
        "Without Chair (+6.65 dB), the other four scenes still gained +0.87 dB on average at nine views.",
        size_pt=18.0, bold=False, color=C_INK
    )
    set_notes(s6, (
        "Notes\n"
        "Du Minghan   2:05–2:30\n"
        "Thanks, Chen Yu. Across the five public benchmarks, GeoSparse improves PSNR in 14 of 15 settings "
        "and beats standard 3DGS on SSIM and LPIPS in all 15 runs. Gains peak at six views with +2.14 dB "
        "and nine views with +2.03 dB, while nine- and twelve-view models also use fewer Gaussians and render "
        "95 to 100 FPS faster. Even excluding Chair's +6.65 dB jump, the other four scenes still average +0.87 dB at nine views."
    ))

    # =========================================================================
    # SLIDE 7 (index 6): Exp 2 — Ablation & Hypothesis Check (White)
    # =========================================================================
    s7 = prs.slides[6]
    set_single_para(
        s7.shapes[3],
        "Aligned Pearson drives +5.83 dB over Naive L1",
        size_pt=32.0, bold=True, color=C_INK
    )
    set_single_para(
        s7.shapes[4],
        "Naive L1 collapses (−3.79 dB); full GeoSparse matches peak PSNR with 4% fewer Gaussians",
        size_pt=17.5, bold=False, color=C_SUB_LIGHT
    )

    # Highlight Naive L1 PSNR cell (Row 2, Col 1) with the exact alert style from Slide 6
    tbl7 = s7.shapes[0].table
    c_naive = tbl7.cell(2, 1)
    c_naive.fill.solid()
    c_naive.fill.fore_color.rgb = C_ALERT_BG
    for p in c_naive.text_frame.paragraphs:
        for r in p.runs:
            r.font.bold = True
            r.font.color.rgb = C_ALERT_TXT

    # Enrich right image captions with exact horns PSNR deltas (aligned to photo width)
    lbl_naive = s7.shapes[5]
    lbl_naive.width = Inches(3.25)
    set_single_para(lbl_naive, "Naive L1 · 16.00 dB (−4.32)", size_pt=13.5, bold=True, color=C_ALERT_TXT)

    lbl_aligned = s7.shapes[6]
    lbl_aligned.width = Inches(3.25)
    set_single_para(lbl_aligned, "Aligned Pearson · 22.71 dB (+2.39)", size_pt=13.5, bold=True, color=C_PURPLE)

    # Hypothesis check summary (H1-H3)
    set_single_para(s7.shapes[7], "HYPOTHESIS CHECK (H1–H3)", size_pt=14.5, bold=True, color=C_PURPLE)
    s7.shapes[8].top = Inches(6.08)
    s7.shapes[8].height = Inches(1.25)
    set_single_para(
        s7.shapes[8],
        "H1 (aligned Pearson) drives the +5.83 dB recovery over Naive L1. H2 (edge-aware smoothness) "
        "yields the best SSIM and LPIPS. H3 (floater suppression + cosine annealing) matches peak PSNR "
        "while saving 12,852 Gaussians (−4%) with the lowest VRAM (720 MB).",
        size_pt=16.0, bold=False, color=C_INK
    )
    set_notes(s7, (
        "Notes\n"
        "Du Minghan   2:30–2:58\n"
        "Our nine-view ablation validates all three hypotheses. Simply matching expected depth to monocular "
        "disparity with Naive L1 collapses PSNR by 3.79 dB — on Horns on the right, it drops to 16.00 dB as "
        "inverted depth blurs the background into the skull. Switching to aligned global-plus-patch Pearson "
        "recovers +5.83 dB immediately. Adding edge-aware smoothness gives the best SSIM and LPIPS, and our "
        "full model with floater suppression and cosine annealing keeps peak PSNR while cutting 12,852 Gaussians "
        "and achieving the lowest memory at 720 MB."
    ))

    # =========================================================================
    # SLIDE 8 (index 7): Exp 3 — Self-Captured Smartphone Scenes (Dark)
    # =========================================================================
    s8 = prs.slides[7]
    # Row 1: Computer desk (desk1)
    s8.shapes[12].left = Inches(0.65)
    s8.shapes[12].width = Inches(2.95)
    set_single_para(s8.shapes[12], "Computer desk (desk1)", size_pt=17.0, bold=True, color=C_WHITE)

    s8.shapes[13].left = Inches(3.65)
    s8.shapes[13].width = Inches(1.75)

    s8.shapes[14].left = Inches(5.38)
    s8.shapes[14].width = Inches(7.35)
    set_single_para(
        s8.shapes[14],
        "27.85 → 28.15 dB  •  LPIPS 0.068 → 0.060  •  −12.7k GS, +66.5 FPS",
        size_pt=14.8, bold=False, color=C_SUB_DARK
    )

    # Row 2: Display shelf (desk2)
    s8.shapes[17].left = Inches(0.65)
    s8.shapes[17].width = Inches(2.95)
    set_single_para(s8.shapes[17], "Display shelf (desk2)", size_pt=17.0, bold=True, color=C_WHITE)

    s8.shapes[18].left = Inches(3.65)
    s8.shapes[18].width = Inches(1.75)

    s8.shapes[19].left = Inches(5.38)
    s8.shapes[19].width = Inches(7.35)
    set_single_para(
        s8.shapes[19],
        "27.36 → 29.07 dB  •  LPIPS 0.100 → 0.091  •  35% of Dense-35 gap recovered",
        size_pt=14.8, bold=False, color=C_SUB_DARK
    )

    # Footnote with transparent zero-leakage protocol (clean single line)
    s8.shapes[20].left = Inches(0.65)
    s8.shapes[20].top = Inches(6.98)
    s8.shapes[20].width = Inches(12.10)
    set_single_para(
        s8.shapes[20],
        "15 unseen test views/scene. Dense-35 upper bounds: 31.03 dB (desk1), 32.26 dB (desk2). "
        "Sparse-10 uses training-view COLMAP points only (zero leakage).",
        size_pt=11.5, bold=False, color=C_FOOT_DARK
    )
    set_notes(s8, (
        "Notes\n"
        "Du Minghan   2:58–3:20\n"
        "On our two handheld smartphone captures with only ten training views and zero test-view point leakage, "
        "both scenes improve on every metric. On the computer desk, PSNR increases by 0.30 dB while LPIPS drops "
        "by 12.5 percent, cutting 12.7 thousand floaters and speeding up rendering by 66 FPS. On the cluttered "
        "display shelf, GeoSparse gains +1.71 dB, recovering 35 percent of the gap toward a 35-view dense capture."
    ))

    # =========================================================================
    # SLIDE 10 (currently index 8, orig Slide 9): Limitations & Future Work (White)
    # =========================================================================
    s9_orig = prs.slides[8]
    set_single_para(
        s9_orig.shapes[1],
        "Where monocular priors still struggle",
        size_pt=32.5, bold=True, color=C_INK
    )
    set_single_para(
        s9_orig.shapes[2],
        "Error maps highlight transparent surfaces, unseen occlusions, and specular reflections",
        size_pt=17.5, bold=False, color=C_SUB_LIGHT
    )
    # Concise mechanism caption under the 2x2 error map grid
    add_textbox(
        s9_orig, left=0.65, top=6.09, width=7.10, height=0.36,
        text="Top: transparent acrylic case (merged depth)   |   Bottom: unseen desk-edge occlusions",
        size_pt=13.0, color=C_SUB_LIGHT, bold=False
    )
    # Enriched right explanation under Room 9v
    s9_orig.shapes[10].top = Inches(5.36)
    s9_orig.shapes[10].width = Inches(4.36)
    s9_orig.shapes[10].height = Inches(1.10)
    set_single_para(
        s9_orig.shapes[10],
        "Glossy table & dark TV: PSNR 25.96 → 25.89 dB (−0.07), while SSIM (0.907→0.913) and "
        "LPIPS (0.136→0.126) improved. Sparse phone arcs also rely on stable COLMAP poses.",
        size_pt=14.8, bold=False, color=C_INK
    )
    # Next steps
    s9_orig.shapes[11].top = Inches(6.62)
    s9_orig.shapes[11].width = Inches(1.65)
    set_single_para(s9_orig.shapes[11], "NEXT STEPS", size_pt=14.5, bold=True, color=C_PURPLE)

    s9_orig.shapes[12].left = Inches(2.32)
    s9_orig.shapes[12].top = Inches(6.60)
    s9_orig.shapes[12].width = Inches(10.42)
    s9_orig.shapes[12].height = Inches(0.55)
    set_single_para(
        s9_orig.shapes[12],
        "1) Multi-view depth confidence masks   •   2) 2DGS planar surfels   •   3) Metric / diffusion priors",
        size_pt=15.5, bold=False, color=C_INK
    )
    set_notes(s9_orig, (
        "Notes\n"
        "Du Minghan   3:40–4:00\n"
        "We also see clear failure modes. Monocular depth struggles with the transparent acrylic case on the shelf "
        "and cannot hallucinate occluded desk edges unseen in training. Room at nine views was our only slight PSNR "
        "dip on specular surfaces, though SSIM and LPIPS still improved. Next, we plan multi-view confidence "
        "masking, 2DGS planar surfels, and metric or generative priors for occlusions."
    ))

    # =========================================================================
    # SLIDE 11 (currently index 9, orig Slide 10): Summary & Contributions (Dark)
    # =========================================================================
    s10_orig = prs.slides[9]
    # Keep shapes[0] (right full-bleed fernPhoto) untouched!
    # Title
    s10_orig.shapes[1].left = Inches(0.58)
    s10_orig.shapes[1].top = Inches(0.52)
    s10_orig.shapes[1].width = Inches(5.95)
    s10_orig.shapes[1].height = Inches(1.20)
    tf_t = s10_orig.shapes[1].text_frame
    tf_t.clear()
    for i, line in enumerate(["Depth regularization fixes", "sparse-view 3DGS"]):
        p = tf_t.paragraphs[0] if i == 0 else tf_t.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = line
        r.font.name = "Arial"
        r.font.size = Pt(31.0)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Hero stat
    s10_orig.shapes[2].left = Inches(0.58)
    s10_orig.shapes[2].top = Inches(1.88)
    s10_orig.shapes[2].width = Inches(5.85)
    s10_orig.shapes[2].height = Inches(0.82)
    set_single_para(s10_orig.shapes[2], "+2.14 dB", size_pt=45.0, bold=True, color=C_PEACH)

    # Sub-stat across 6/9/12 views
    s10_orig.shapes[3].left = Inches(0.60)
    s10_orig.shapes[3].top = Inches(2.74)
    s10_orig.shapes[3].width = Inches(5.90)
    s10_orig.shapes[3].height = Inches(0.50)
    set_single_para(
        s10_orig.shapes[3],
        "at 6 views   •   +2.03 dB at 9v   •   +0.75 dB at 12v",
        size_pt=16.5, bold=True, color=C_WHITE
    )

    # 3 crisp takeaways
    s10_orig.shapes[4].left = Inches(0.60)
    s10_orig.shapes[4].top = Inches(3.38)
    s10_orig.shapes[4].width = Inches(5.95)
    s10_orig.shapes[4].height = Inches(1.90)
    tf_b = s10_orig.shapes[4].text_frame
    tf_b.word_wrap = True
    tf_b.clear()
    bullets = [
        "•  +5.83 dB over Naive L1 — scale-invariant alignment is key",
        "•  Up to +1.71 dB on self-captured smartphone scenes",
        "•  633–755 FPS avg on RTX 4090 — zero test-time overhead",
    ]
    for i, btxt in enumerate(bullets):
        p = tf_b.paragraphs[0] if i == 0 else tf_b.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = btxt
        r.font.name = "Arial"
        r.font.size = Pt(15.5)
        r.font.bold = False
        r.font.color.rgb = C_BODY_DARK

    # Cleanly aligned 50/50 team credits with student IDs
    # shapes[7]=Du Minghan, shapes[6]=Du role, shapes[5]=Chen Yu, shapes[8]=Chen role
    s10_orig.shapes[7].left = Inches(0.60)
    s10_orig.shapes[7].top = Inches(5.52)
    s10_orig.shapes[7].width = Inches(2.75)
    s10_orig.shapes[7].height = Inches(0.42)
    set_single_para(s10_orig.shapes[7], "Du Minghan (2330026035)", size_pt=13.5, bold=True, color=C_WHITE)

    s10_orig.shapes[6].left = Inches(3.40)
    s10_orig.shapes[6].top = Inches(5.52)
    s10_orig.shapes[6].width = Inches(3.22)
    s10_orig.shapes[6].height = Inches(0.48)
    set_single_para(s10_orig.shapes[6], "Model design, code & training", size_pt=13.5, bold=False, color=C_BODY_DARK)

    s10_orig.shapes[5].left = Inches(0.60)
    s10_orig.shapes[5].top = Inches(6.02)
    s10_orig.shapes[5].width = Inches(2.75)
    s10_orig.shapes[5].height = Inches(0.42)
    set_single_para(s10_orig.shapes[5], "Chen Yu (2330026026)", size_pt=13.5, bold=True, color=C_WHITE)

    s10_orig.shapes[8].left = Inches(3.40)
    s10_orig.shapes[8].top = Inches(6.02)
    s10_orig.shapes[8].width = Inches(3.22)
    s10_orig.shapes[8].height = Inches(0.48)
    set_single_para(s10_orig.shapes[8], "Phone capture, COLMAP & eval", size_pt=13.5, bold=False, color=C_BODY_DARK)

    # GitHub URL footer
    add_textbox(
        s10_orig, left=0.60, top=6.72, width=6.00, height=0.40,
        text="github.com/sidorjohn419-sketch/GeoSparse-3DGS",
        size_pt=13.0, color=C_PEACH, bold=False
    )

    set_notes(s10_orig, (
        "Notes\n"
        "Du Minghan   4:00–4:17\n"
        "In summary, GeoSparse-3DGS brings up to +2.14 dB at six views, +5.83 dB over naive L1 depth, "
        "and +1.71 dB on real phone video — all with zero extra inference network, rendering at 633 to 755 FPS "
        "on an RTX 4090. All code and results are available on our GitHub repository. Thank you for listening."
    ))

    # =========================================================================
    # NEW SLIDE 9 (inserted after Slide 8 -> index 8): Live Motion Demo (Dark)
    # =========================================================================
    poster_horns = extract_poster(VID_HORNS, os.path.join(POSTER_DIR, "poster_horns.png"), frame_idx=25)
    poster_desk2 = extract_poster(VID_DESK2, os.path.join(POSTER_DIR, "poster_desk2.png"), frame_idx=25)

    blank_layout = prs.slide_layouts[5]  # 'Blank'
    s_demo = prs.slides.add_slide(blank_layout)
    bg = s_demo.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_DARK_BG

    # Title & Subtitle matching Slide 4 & Slide 8 pixel-for-pixel
    add_textbox(
        s_demo, left=0.62, top=0.44, width=12.12, height=0.65,
        text="Novel views in motion: Vanilla vs. GeoSparse",
        size_pt=32.5, color=C_WHITE, bold=True
    )
    add_textbox(
        s_demo, left=0.65, top=1.12, width=12.06, height=0.55,
        text="Side-by-side RGB (top) and inverse depth (bottom) along smooth novel trajectories",
        size_pt=18.0, color=C_SUB_DARK, bold=False
    )

    # Left & Right Video Panel Headings (dual-color runs: white label + peach gain)
    def add_dual_heading(slide, left, top, width, label, gain):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.40))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r1 = p.add_run()
        r1.text = label + "   "
        r1.font.name = "Arial"
        r1.font.size = Pt(16.5)
        r1.font.bold = True
        r1.font.color.rgb = C_WHITE
        r2 = p.add_run()
        r2.text = gain
        r2.font.name = "Arial"
        r2.font.size = Pt(16.5)
        r2.font.bold = True
        r2.font.color.rgb = C_PEACH

    # Aspect-ratio-exact equal-height placement:
    # horns = 2016x1520 (1.3263), desk2 = 2560x1440 (1.7778)
    # H = 3.76 in -> w1 = 4.99 in, w2 = 6.68 in; gap = 0.36 in -> total = 12.03 in (x=0.65..12.68)
    add_dual_heading(s_demo, 0.65, 1.82, 5.05, "LLFF: horns (9 views)", "+2.23 dB")
    add_dual_heading(s_demo, 6.00, 1.82, 6.70, "Phone capture: Display shelf (10 views)", "+1.71 dB")

    m_horns = s_demo.shapes.add_movie(
        VID_HORNS,
        Inches(0.65), Inches(2.25), Inches(4.99), Inches(3.76),
        poster_frame_image=poster_horns,
        mime_type="video/mp4"
    )
    m_desk2 = s_demo.shapes.add_movie(
        VID_DESK2,
        Inches(6.00), Inches(2.25), Inches(6.68), Inches(3.76),
        poster_frame_image=poster_desk2,
        mime_type="video/mp4"
    )

    configure_movies_autoplay_loop(s_demo, [m_horns.shape_id, m_desk2.shape_id])

    # Captions under videos (clean single line each)
    add_textbox(
        s_demo, left=0.65, top=6.12, width=5.05, height=0.40,
        text="Floaters behind skull vanish in motion  •  480 FPS",
        size_pt=14.0, color=C_SUB_DARK, bold=False
    )
    add_textbox(
        s_demo, left=6.00, top=6.12, width=6.68, height=0.40,
        text="Cleaner geometry on real handheld capture  •  643 FPS",
        size_pt=14.0, color=C_SUB_DARK, bold=False
    )

    # Footnote matching Slide 8
    add_textbox(
        s_demo, left=0.65, top=6.95, width=12.03, height=0.40,
        text="4-second loops (120 novel frames @ 30 fps) rendered by pure 3DGS on RTX 4090 — zero extra inference network or overhead.",
        size_pt=12.5, color=C_FOOT_DARK, bold=False
    )

    set_notes(s_demo, (
        "Notes\n"
        "Du Minghan   3:20–3:40\n"
        "Here you can see novel viewpoints in motion: Vanilla 3DGS on the left, GeoSparse on the right, "
        "with RGB on top and inverse depth below. On Horns, the bright floating artifacts behind the skull "
        "completely disappear as the camera orbits. On our phone-captured display shelf, geometry stays crisp "
        "and stable at over 640 FPS — with zero depth network running at inference time."
    ))

    # Reorder the newly added demo slide (currently index 10) right after Slide 8 (index 7 -> new index 8)
    move_slide(prs, old_index=10, new_index=8)

    prs.save(OUT_PPTX)
    sz_mb = os.path.getsize(OUT_PPTX) / (1024 * 1024)
    print(f"[OK] Saved {OUT_PPTX} ({len(prs.slides)} slides, {sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
