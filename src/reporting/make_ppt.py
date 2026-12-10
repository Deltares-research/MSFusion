from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from PIL import Image

O = r"D:\et-ms-fusion\outputs\\"
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = 13.333, 7.5
NAVY = RGBColor(0x0B, 0x3C, 0x5D)


def text(s, t, x, y, w, h, size, bold=False, color=RGBColor(0x22, 0x22, 0x22)):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.text = t
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color


def title_slide(t, sub):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    text(s, t, 0.8, 2.4, 11.7, 1.6, 40, True, RGBColor(255, 255, 255))
    text(s, sub, 0.8, 4.2, 11.7, 1.5, 20, False, RGBColor(0xDD, 0xEE, 0xF5))


def fig_slide(title, files, note):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, title, 0.4, 0.15, 12.5, 0.7, 26, True, NAVY)
    top, bottom = 0.9, 6.6
    n = len(files)
    cw = (W - 0.6) / n
    for i, f in enumerate(files):
        w, h = Image.open(O + f).size
        sc = min((cw - 0.1) / w, (bottom - top) / h)
        pw, ph = w * sc, h * sc
        s.shapes.add_picture(O + f, Inches(0.3 + i * cw + (cw - pw) / 2),
                             Inches(top + (bottom - top - ph) / 2), Inches(pw), Inches(ph))
    text(s, note, 0.4, 6.65, 12.5, 0.8, 15)


title_slide("Multi-Scale Sensing Fusion – Deventer railway",
            "Recap: data exploration, signatures, InSAR prediction, sensor translation, helicopter point clouds\n"
            "6.57 km · 1,314 cross-sections (5 m) · RD New")

fig_slide("Study area and data layers", ["01_overview.png"],
          "AHN4, AHN6, MLS, EGMS InSAR, GLG groundwater, GeoTOP soil sampled onto 5 m cross-sections.")
fig_slide("Attributes mapped along the line", ["02_attribute_maps.png"],
          "Spatial patterns of point-cloud, InSAR and environmental attributes.")
fig_slide("Attributes along chainage", ["03_chainage_profiles.png"],
          "AHN4/AHN6/MLS heights agree (rho ~0.99); MLS has a +43 m datum offset.")
fig_slide("Data coverage and gaps", ["04_missingness.png"],
          "InSAR has 162-627 sections missing per track; GLG gaps near 1000-1100 m; MLS gaps at start.")
fig_slide("Cross-source relationships", ["05_cross_source_scatter.png", "06_correlation_key.png"],
          "Heights agree across sensors; geometric features are not comparable in absolute terms; InSAR link to features is weak (|rho| <= 0.3).")
fig_slide("Spatial autocorrelation", ["07_autocorrelation.png"],
          "Neighbouring 5 m sections are correlated, so spatial block CV is required.")
fig_slide("Geotechnical context (BRO)", ["08_bro_cpt_boreholes.png", "09_bro_along_chainage.png"],
          "Only 2 CPT, 13 BHR-GT, 1 BHR-G within 200 m (chainage 0-2,360 m); no GeoLab tests within 2 km. No independent labels.")
fig_slide("Option C: signatures along the line", ["11_signatures_chainage.png"],
          "Unsupervised signatures and anomaly scores along chainage.")
fig_slide("Signature space and cluster profiles", ["12_signature_pca.png", "13_cluster_profiles.png"],
          "Clusters describe distinct cross-section shapes; interpreted qualitatively.")
fig_slide("Option A: predicting InSAR velocity", ["14_insar_prediction.png"],
          "Signed InSAR velocity is not predictable (block-CV rho ~0); |velocity| reaches rho ~0.2.")
fig_slide("Options E/F: feature translation AHN -> MLS", ["15_translation_bins.png", "16_translation_section.png"],
          "Sparse-cloud features can partly reconstruct rich-cloud features; texture transfers better than absolute geometry.")
fig_slide("Helicopter point clouds: height change along line", ["17_heli_chainage.png"],
          "5 epochs (2020-05, 2020-09, 2024-03, 2024-07, 2026-03), sampled like the gpkg and validated vs AHN4 (rho 0.99).")
fig_slide("Heli change maps and densities (raw)", ["18_heli_dz_density_maps.png"],
          "Raw change shows a 5-10 cm flight offset on the embankment (600-2600 m).")
fig_slide("Cross-section profile", ["19_heli_cross_profile.png"],
          "Typical cross-section with heli epochs.")
fig_slide("Offset correction", ["20_heli_offset_corrected.png"],
          "Smooth 205 m crest offset removed; crest change becomes ~0 +/- 1 cm (local-change detector only).")
fig_slide("Corrected change maps", ["21_heli_dz_maps_corrected.png"],
          "Vegetation and catenary still dominate the outer bins.")
fig_slide("Vegetation / catenary masking", ["24_heli_dz_masked.png"],
          "Mask on height range, roughness, planarity. Outer p90|dz| median 35.7 -> 3.0 cm. Local dips near 1500, 2500, 4850-5000 m (-5 to -8 cm).")
fig_slide("Epoch signatures and change", ["22_heli_signatures_change.png"],
          "Heli epoch anomalies correlate 0.69-0.80; AHN->heli2026 translation: planarity rho 0.34 -> 0.82.")
fig_slide("InSAR vs measured heli change", ["23_insar_vs_heli_dz.png"],
          "No relation for signed values (rho ~0). |InSAR| vs crest |dz| rho 0.29; |vel| prediction 0.17 -> 0.31 with masked change.")

s = prs.slides.add_slide(prs.slide_layouts[6])
text(s, "Conclusions and next steps", 0.4, 0.2, 12.5, 0.8, 30, True, NAVY)
text(s,
     "- Sensors agree on height; features need harmonisation (translation works for texture).\n"
     "- InSAR velocity is not predictable from point-cloud features or measured heli change; weak link only for magnitude.\n"
     "- Heli change after offset correction and masking is ~0 +/- 1-2 cm; a few local dips need checking.\n"
     "- No independent deformation labels exist; results frame feasibility and limits.\n\n"
     "Next: verify local dips with imagery/rail works; check catenary effect on AHN/MLS features; "
     "improve InSAR target (asc/desc decomposition, time-series features); signature catalogue and workflow report.",
     0.6, 1.2, 12, 5, 20)

prs.save(r"D:\et-ms-fusion\Deventer_fusion_recap.pptx")
print("ok", len(prs.slides))
