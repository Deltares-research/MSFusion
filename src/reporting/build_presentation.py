"""Build presentation/PCA_clustering_InSAR.pptx from existing figures."""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FD = os.path.join(ROOT, "clustering_figures", "deventer")
FR = os.path.join(ROOT, "clustering_figures", "dronten")
FS = os.path.join(ROOT, "clustering_figures_subsets", "summary")
OUT = os.path.join(ROOT, "presentation")
os.makedirs(OUT, exist_ok=True)

NAVY = RGBColor(0x12, 0x3B, 0x5E)
GREY = RGBColor(0x55, 0x55, 0x55)
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, s, size=18, bold=False, color=GREY):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
        p.space_after = Pt(6)
    return tb


def pic(slide, path, x, y, w, h):
    """Place image centred inside the box, keeping aspect ratio."""
    if not os.path.exists(path):
        text(slide, x, y, w, 0.5, "MISSING: " + os.path.basename(path), 12)
        return
    from PIL import ImageChops
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        im = im.crop((max(bbox[0] - 10, 0), max(bbox[1] - 10, 0),
                      min(bbox[2] + 10, im.width), min(bbox[3] + 10, im.height)))
    path = os.path.join(OUT, "_trim_%d.png" % len(os.listdir(OUT)))
    im.save(path)
    iw, ih = im.size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                             Inches(pw), Inches(ph))


def slide(title, notes=""):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.5, 0.25, W - 1, 0.9, title, 28, True, NAVY)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(title, items, notes=""):
    s = slide(title, notes)
    text(s, 0.7, 1.4, W - 1.4, 5.5, ["•  " + i for i in items], 22)
    return s


def one_fig(title, path, caption, notes=""):
    s = slide(title, notes)
    pic(s, path, 0.4, 1.2, W - 0.8, 5.5)
    text(s, 0.5, 6.8, W - 1, 0.6, caption, 16)
    return s


def two_fig(title, p1, p2, l1, l2, caption, notes="", stack=False):
    s = slide(title, notes)
    if stack:
        text(s, 0.4, 1.0, 6, 0.4, l1, 14, True, NAVY)
        pic(s, p1, 0.3, 1.35, W - 0.6, 2.65)
        text(s, 0.4, 4.0, 6, 0.4, l2, 14, True, NAVY)
        pic(s, p2, 0.3, 4.35, W - 0.6, 2.45)
        text(s, 0.5, 6.85, W - 1, 0.6, caption, 14)
        return s
    text(s, 0.4, 1.15, 6.2, 0.4, l1, 16, True, NAVY)
    text(s, 6.9, 1.15, 6.2, 0.4, l2, 16, True, NAVY)
    pic(s, p1, 0.3, 1.6, 6.3, 5.1)
    pic(s, p2, 6.8, 1.6, 6.3, 5.1)
    text(s, 0.5, 6.8, W - 1, 0.6, caption, 16)
    return s


# 1 Title
s = prs.slides.add_slide(BLANK)
text(s, 0.8, 2.3, W - 1.6, 1.5, "Grouping railway sections with sensor data", 40, True, NAVY)
text(s, 0.8, 3.8, W - 1.6, 1.5,
     ["PCA, clustering, InSAR check and subsurface data",
      "Deventer and Dronten  |  Multi-Scale Sensing Fusion, ET project"], 22)
s.notes_slide.notes_text_frame.text = "Overview of what we did and what we learned."

# 2 Question
bullets("The question", [
    "Can we group 5 m track sections by their shape and environment?",
    "Do the groups point to places that behave differently?",
    "InSAR is NOT used to build the groups. It is only an independent check afterwards.",
    "Two sites: Deventer (4 sensors incl. helicopter) and Dronten (AHN4, AHN5, MLS).",
], "Key design choice: InSAR is kept out of the grouping so it can validate it.")

# 3 Data
bullets("Data used", [
    "Point clouds: AHN4, AHN6, mobile laser scanning (MLS), helicopter (Deventer only)",
    "Environment: groundwater level (GLG) and soil map",
    "Satellite InSAR: 8 data sets of ground movement (used only for checking)",
    "Subsurface: 57 CPTs and 145 boreholes at Deventer; 6 CPTs and 27 boreholes at Dronten",
    "Dronten InSAR is line-of-sight; Deventer is vertical, so values are not directly comparable",
], "Subsurface at Dronten is shallow (~2 m) and absent in the first 600 m.")

# 4 Method
two_fig("Method: from many measurements to a few section types",
        os.path.join(FD, "03_preprocessing.png"), os.path.join(FD, "04_pca.png"),
        "1. Clean and scale the features", "2. PCA: keep the main patterns",
        "Steps: 5 m sections, features, PCA, clustering, check against InSAR.")

# 5 Choosing k
two_fig("How many groups? Plus outliers that fit no group",
        os.path.join(FD, "06_clusters.png"), os.path.join(FR, "06_clusters.png"),
        "Deventer: 4 groups, 46 outlier sections", "Dronten: 3 groups, 27 outlier sections",
        "Number of groups chosen by stability and fit; outliers are unusual sections.")

# 6 Profiles
two_fig("What makes each group different",
        os.path.join(FD, "07_cluster_profiles.png"), os.path.join(FR, "07_cluster_profiles.png"),
        "Deventer", "Dronten",
        "Reading: red = above average, blue = below average for that feature.")

# 7 Track view / contiguity
two_fig("The groups form coherent stretches along the track",
        os.path.join(FD, "08_track_view.png"), os.path.join(FD, "09_contiguity.png"),
        "Groups along the track (Deventer)", "Longer runs than random shuffling",
        "Groups were built without position, yet neighbouring sections share a group.")

# 8,9 Figure 16
one_fig("Deventer: groups, InSAR movement and soil along the track",
        os.path.join(FD, "16_clusters_and_global_insar_trend.png"),
        "Pooled InSAR (top) next to cluster, CPTs and boreholes. The -5 mm/yr spot near 3,100 m is not captured by any group.")
one_fig("Dronten: groups, InSAR movement and soil along the track",
        os.path.join(FR, "16_clusters_and_global_insar_trend.png"),
        "Dronten values are line-of-sight. Boreholes are shallow and start after ~600 m.")

# 10 Boxplots
two_fig("Do the groups explain InSAR movement? Mostly no",
        os.path.join(FD, "11_insar_by_cluster.png"), os.path.join(FR, "11_insar_by_cluster.png"),
        "Deventer: share explained 0.6% (chance 1.3%)", "Dronten: 28% (chance 28%)",
        "Dronten is at chance level because one broad stretch sinks. Exception: embankment crest (Deventer C4) moves about 0.3 mm/yr less.", stack=True)

# 11 Subsets
one_fig("Which data sources are needed?",
        os.path.join(FS, "subset_comparison.png"),
        "AHN4 + AHN6 + environment reproduces the full result (agreement 0.79). MLS and helicopter are not required for section typing.")

# 12 Subsurface as input
bullets("Adding CPTs and boreholes as PCA input", [
    "4 features per section from the nearest sounding within 250 m (top 6 m).",
    "Deventer: groups almost unchanged (agreement 0.94); Dronten 0.995.",
    "InSAR still not explained by the groups at Deventer; at Dronten the same 5 of 8 sources as before.",
    "Conclusion: soundings are too sparse and shallow to change the picture.",
], "ALL+SUB subset results.")

# 13 Subsurface vs InSAR
bullets("Soft layers (clay + peat) versus InSAR", [
    "Deventer: thickest soft layer in the embankment crest group (C4, median 1.3 m).",
    "Thickness versus InSAR: weak link at Deventer (rho 0.16) and Dronten (rho 0.34, p = 0.057).",
    "Coverage: Deventer 92% of sections have a sounding within 250 m; Dronten none in the first 600 m.",
    "GeoTOP has no data at either site.",
], "Weak but consistent direction; not proof.")

# 14 Conclusions
bullets("Conclusions", [
    "Shape + environment give physically sensible, coherent section types.",
    "These types do not explain InSAR movement (Deventer 0.6% of variance, Dronten at chance).",
    "Robust exception: the embankment crest is found by every AHN/heli-based subset.",
    "AHN4 + AHN6 + environment is enough for section typing.",
    "Groundwater agreement comes mostly from the environment inputs.",
], "Key messages.")

# 15 Limits & next steps
bullets("Limits and next steps", [
    "Limits: sparse, shallow soundings; InSAR is line-of-sight at Dronten; single-epoch features.",
    "Next: deeper soil data (esp. first 600 m at Dronten), a look at the -5 mm/yr spot near 3,100 m.",
    "Next: decide the main run variant (smoothed or not) and test on a third site.",
], "Open decisions.")

out = os.path.join(OUT, "PCA_clustering_InSAR.pptx")
prs.save(out)
print("saved", out, len(prs.slides), "slides")
