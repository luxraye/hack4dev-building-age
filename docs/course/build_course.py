"""Builds Building_Age_Short_Course.pdf (A4) with reportlab.

Run:  python make_figures.py && python build_course.py
Figures reused from the project: submission/slides/assets/*.png, E/figs/*.png, X/nyc_f1_vs_log2n.png.
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table,
                                TableStyle, Image, KeepTogether, PageBreak, CondPageBreak)
from reportlab.lib.utils import ImageReader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "Building_Age_Short_Course.pdf")

# ---------------------------------------------------------------- fonts
LIB = "/usr/share/fonts/truetype/liberation/"
DJV = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("Body", LIB + "LiberationSerif-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", LIB + "LiberationSerif-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", LIB + "LiberationSerif-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", LIB + "LiberationSerif-BoldItalic.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-BoldItalic")
pdfmetrics.registerFont(TTFont("Head", DJV + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans", DJV + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", DJV + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")

NAVY = colors.HexColor("#173f6b")
ACCENT = colors.HexColor("#1f6fb2")
KEYBG = colors.HexColor("#eaf2fa")
CHKBG = colors.HexColor("#f6f1e7")
GRID = colors.HexColor("#b9c4cf")

# ---------------------------------------------------------------- styles
body = ParagraphStyle("body", fontName="Body", fontSize=11, leading=14.2, alignment=TA_JUSTIFY,
                      spaceAfter=5)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=2.5)
h1 = ParagraphStyle("h1", fontName="Head", fontSize=14.5, leading=18, textColor=NAVY,
                    spaceBefore=10, spaceAfter=5)
h2 = ParagraphStyle("h2", fontName="Head", fontSize=11.5, leading=14, textColor=ACCENT,
                    spaceBefore=6, spaceAfter=3)
title = ParagraphStyle("title", fontName="Head", fontSize=21, leading=26, textColor=NAVY,
                       alignment=TA_LEFT, spaceAfter=4)
subtitle = ParagraphStyle("subtitle", fontName="Sans", fontSize=11, leading=15,
                          textColor=colors.HexColor("#444444"), spaceAfter=10)
caption = ParagraphStyle("caption", fontName="Body-Italic", fontSize=9.5, leading=12,
                         alignment=TA_LEFT, textColor=colors.HexColor("#333333"), spaceAfter=8)
boxtxt = ParagraphStyle("boxtxt", parent=body, fontSize=10.5, leading=13.5, spaceAfter=0,
                        alignment=TA_LEFT)
cell = ParagraphStyle("cell", fontName="Body", fontSize=9.5, leading=11.5, alignment=TA_LEFT)
cellc = ParagraphStyle("cellc", parent=cell, alignment=TA_CENTER)
cellh = ParagraphStyle("cellh", fontName="Sans-Bold", fontSize=8.6, leading=10.5,
                       alignment=TA_CENTER, textColor=colors.white)
gloss = ParagraphStyle("gloss", parent=body, fontSize=9.8, leading=12.1, spaceAfter=2.6,
                       alignment=TA_LEFT)
ans = ParagraphStyle("ans", parent=body, fontSize=10, leading=12.8, spaceAfter=3, alignment=TA_LEFT)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))


def H1(t):
    story.append(CondPageBreak(3.2 * cm))
    P(t, h1)


def H2(t):
    story.append(CondPageBreak(2.2 * cm))
    P(t, h2)


def bullets(items):
    for it in items:
        story.append(Paragraph(it, bullet, bulletText="•"))


def callout(label, text, bg=KEYBG, line=ACCENT):
    p = Paragraph(f"<font name='Sans-Bold' color='#173f6b'>{label}</font>&nbsp;&nbsp;{text}", boxtxt)
    t = Table([[p]], colWidths=[16.4 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3, line),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(Spacer(1, 3))
    story.append(t)
    story.append(Spacer(1, 7))


def key(text):
    callout("Key idea.", text)


def check(text):
    callout("Check your understanding.", text, bg=CHKBG, line=colors.HexColor("#c08a2b"))


def figure(path, width_cm, cap):
    ir = ImageReader(path)
    w, h = ir.getSize()
    wd = width_cm * cm
    img = Image(path, width=wd, height=wd * h / w)
    story.append(KeepTogether([Spacer(1, 2), img, Spacer(1, 3), Paragraph(cap, caption)]))


def table(rows, widths, header_bg=NAVY, bold_rows=(), zebra=True, align_first_left=True):
    data = []
    for i, r in enumerate(rows):
        out = []
        for j, c in enumerate(r):
            if i == 0:
                out.append(Paragraph(c, cellh))
            else:
                st = cell if (j == 0 and align_first_left) else cellc
                txt = f"<b>{c}</b>" if i in bold_rows else c
                out.append(Paragraph(txt, st))
        data.append(out)
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    ts = [("BACKGROUND", (0, 0), (-1, 0), header_bg),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                ts.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f6f9")))
    t.setStyle(TableStyle(ts))
    story.append(Spacer(1, 2))
    story.append(t)
    story.append(Spacer(1, 7))


# ================================================================ CONTENT
P("Teaching a Computer to Date Buildings from Space", title)
P("A short course on our Hack4Dev 2026 building-age project, written for engineering students "
  "who have not met data science before &nbsp;|&nbsp; Team Madrid, University of Botswana", subtitle)

P("<b>How to read this.</b> Each section introduces only the ideas needed for the next one. New terms "
  "are in <b>bold</b> and explained on the spot; all of them are collected again in the glossary "
  "(Section 11). Every section ends with one short question; the answers are on the last page. "
  "You already know more than you think: radiation heat transfer, signal filtering and reliability "
  "all turn up again here under different names.")

# ---------------------------------------------------------------- 1
H1("1. The problem and why it matters")
P("Engineers who plan cities need to know <i>when</i> buildings were built. Age is a good proxy for "
  "construction method, insulation standard, structural code and remaining service life. That feeds "
  "energy-efficiency policy (old envelopes leak heat), disaster-risk models (pre-code masonry fails "
  "first in earthquakes and floods) and infrastructure maintenance. Many fast-growing cities, Gaborone "
  "among them, have incomplete or outdated building registers. Surveying every building on foot is slow "
  "and expensive.")
P("Satellite imagery, by contrast, is free, global and goes back decades. The hackathon question was: "
  "<i>can we infer a neighbourhood's construction era from 40 years of satellite measurements, learn this "
  "in one city that has good records, and then move it to a new city using only a handful of local "
  "examples?</i> The training city was Madrid; the new city was Amsterdam. If the method transfers, a city "
  "with poor records could map its building stock cheaply by checking just a few hundred buildings.")
check("Why is “learn in Madrid, adapt to Amsterdam” harder than simply learning in Amsterdam?")

# ---------------------------------------------------------------- 2
H1("2. The data: 40 years of reflected sunlight")
P("The data are not photographs. They are numbers from NASA/USGS <b>Landsat</b> satellites, which have "
  "imaged the whole Earth every couple of weeks since the 1980s. Each city is cut into a grid of "
  "<b>pixels</b>, squares 30 m by 30 m (about the footprint of a small apartment block). Only squares with "
  "at least 15% building cover are kept. For each square we have one cloud-free summer reading per year, "
  "1984 to 2024, and each reading contains six numbers called <b>spectral bands</b>.")
H2("What is a spectral band? (You already know this.)")
P("In radiation heat transfer you met the spectral reflectivity ρ<sub>λ</sub>: the fraction of "
  "incident radiation at wavelength λ that a surface reflects. For an opaque surface "
  "ρ<sub>λ</sub> + α<sub>λ</sub> = 1, so whatever is not reflected is absorbed. A satellite "
  "band measures exactly this, averaged over a wavelength window: the <b>surface reflectance</b>, the "
  "fraction of sunlight reflected back up. Landsat's six bands are Blue, Green, Red (visible, about "
  "0.45–0.69 µm), Near-infrared (NIR, about 0.8 µm) and two Short-wave infrared bands (SWIR1 "
  "about 1.6 µm, SWIR2 about 2.2 µm).")
P("Different materials have different “spectral fingerprints”. Healthy plants absorb red light "
  "for photosynthesis but reflect NIR strongly, so the ratio "
  "NDVI = (NIR − Red)/(NIR + Red) is high over vegetation and low over concrete or asphalt. "
  "Such ratios are called <b>spectral indices</b>. Roofs, roads, bare soil and water all have their own "
  "shapes across the six bands. Over 40 years, a square's record shows how its surface changed.")
H2("Labels, classes and the two cities")
P("For training we also need the right answers, called <b>labels</b>. Each square's label is the "
  "area-weighted mean construction year of its buildings, grouped into four age <b>classes</b>. The "
  "class 1/2 boundary marks a historic building boom in each city: mass concrete housing in Madrid, "
  "post-war reconstruction in Amsterdam.")
table([["City", "Squares", "Class 1", "Class 2", "Class 3", "Class 4"],
       ["Madrid (training city)", "76,263", "13,794<br/>(before 1960)", "27,152<br/>(1960–84)",
        "18,672<br/>(1984–2004)", "16,645<br/>(2004–24)"],
       ["Amsterdam (new city)", "25,992", "7,568<br/>(before 1945)", "8,802<br/>(1945–84)",
        "6,745<br/>(1984–2004)", "2,877<br/>(2004–24)"]],
      [4.2, 2.1, 2.5, 2.5, 2.5, 2.5])
P("Notice that Amsterdam's class 4 is small (11% of squares). Keep that in mind for Section 4. In "
  "Amsterdam we were allowed to use labels for only <b>5, 25, 50, 100 or 200 squares per class</b>; "
  "the rest are scored.")
check("A roof reflects 30% of incoming SWIR radiation. Ignoring transmission, what fraction does it absorb?")

# ---------------------------------------------------------------- 3
H1("3. Just enough machine learning")
P("<b>Supervised learning</b> means learning a rule from examples whose answers are known. Each "
  "example is described by <b>features</b> (input numbers, e.g. “average NDVI over 1984–94”) and "
  "has a label (the age class). The computer fits a function from features to label. This is "
  "<b>classification</b> because the output is a category, not a continuous number (that would be "
  "<b>regression</b>).")
P("We fit the function on a <b>training set</b> and judge it on a separate <b>test set</b> it has never "
  "seen. The danger is <b>overfitting</b>: a model flexible enough to memorise the training examples, "
  "noise included, but which fails on new ones. It is like fitting a tenth-order polynomial through "
  "eleven noisy measurements: zero error on those points, nonsense between them.")
H2("Trees, forests and boosting")
P("A <b>decision tree</b> is a flowchart of yes/no questions on the features (“Is NIR trend below "
  "−0.002 per year? Is SWIR1 rank above 70%?”), ending in a class. One deep tree overfits easily. A "
  "<b>random forest</b> trains hundreds of trees, each on a random subset of data and features, and lets "
  "them vote. Combining many models like this is called an <b>ensemble</b>; averaging cancels individual "
  "trees' errors, much like averaging repeated measurements reduces noise.")
P("<b>Gradient boosting</b> also builds many small trees, but in sequence: each new tree is trained to "
  "fix the errors the previous trees still make, like an iterative solver that corrects its residual each "
  "step. <b>LightGBM</b> is a fast, widely used gradient-boosting library. Settings chosen by the user "
  "before training, such as the number of trees, are called <b>hyperparameters</b>.")
H2("Logistic regression and probabilities")
P("<b>Logistic regression</b> is the simplest useful classifier: it forms a weighted sum of the "
  "features for each class and converts the sums into <b>probabilities</b> that add up to 1 (e.g. "
  "class 1: 0.10, class 2: 0.70, class 3: 0.15, class 4: 0.05). Because it is linear, it needs few "
  "examples and rarely overfits, which is why we use it where labels are scarce. A model is "
  "<b>well calibrated</b> if, among squares it rates 70% likely, about 70% really are that class.")
key("Flexible models (boosted trees) need lots of data; simple models (logistic regression) cope with "
    "little. Our design uses each where it fits: the flexible model in data-rich Madrid, the simple one "
    "in data-poor Amsterdam.")
check("Your model scores 99% on its training squares and 55% on new squares. What has probably happened?")

# ---------------------------------------------------------------- 4
H1("4. How we measure success: macro F1")
P("The obvious score is <b>accuracy</b>, the fraction of squares classified correctly. It misleads when "
  "classes have very different sizes (<b>class imbalance</b>). In Amsterdam only 11% of squares are "
  "class 4; a model that never predicts class 4 loses at most 11% accuracy, yet is useless for finding "
  "new buildings, which might be exactly what a planner wants.")
P("So we score each class separately. For class <i>k</i>:")
bullets(["<b>Precision</b>: of the squares we <i>called</i> class <i>k</i>, what fraction really are? "
         "(“When it raises the alarm, is it right?”)",
         "<b>Recall</b>: of the squares that <i>really are</i> class <i>k</i>, what fraction did we find? "
         "(“Does it catch them all?”)",
         "<b>F1</b> = 2PR/(P + R), the harmonic mean, which is high only if both are high. Precision 0.9 "
         "with recall 0.1 gives F1 = 0.18, not 0.5."])
P("The <b>macro F1</b> is the plain average of the four per-class F1 scores, so the small class counts as "
  "much as the big ones. With four classes, random guessing gives about 0.25; perfect is 1.0. The "
  "hackathon prizes were for the average over the five label budgets, for the best single budget and for "
  "25 labels per class.")
P("A <b>confusion matrix</b> shows the whole picture: rows are true classes, columns are predicted "
  "classes, and each cell counts (or gives the fraction of) squares. Correct answers lie on the diagonal; "
  "everything off it is an error, and its position tells you <i>which</i> mistake (see Figure 4).")
check("A class has 100 squares. The model labels 80 squares as that class, 60 of them correctly. "
      "What are precision, recall and F1?")

# ---------------------------------------------------------------- 5
H1("5. The baseline and its blind spot")
P("The organisers supplied a <b>baseline</b>, a reference model every team had to beat. It summarised "
  "each square by 58 features (band averages and similar) and trained a random forest on Madrid. Applied "
  "directly to Amsterdam with no local labels it scored only 0.34: the two cities differ in climate, "
  "haze, building materials (stucco and concrete against brick) and density, so raw reflectance values "
  "do not travel.")
P("Reading the code, we found that the baseline's Amsterdam step <b>ignores the Madrid model "
  "entirely</b>. It averages the few labelled Amsterdam squares of each class and assigns every other "
  "square to the nearest class average. Nothing learned from 76,000 Madrid squares is used. That is why "
  "its score stops improving at about 0.61, however many labels it gets (Figure 3): a single average per "
  "class is too crude a description of a class.")
key("A transfer method should actually transfer something. Our whole design grew from making Madrid's "
    "knowledge useful in Amsterdam, not just collecting more Amsterdam labels.")
check("Why can't the baseline gain much from 200 labels compared with 25?")

# ---------------------------------------------------------------- 6
H1("6. Our model, step by step")
figure(os.path.join(HERE, "fig_pipeline.png"), 16.4,
       "Figure 1. The two-stage pipeline. Stage 1 is trained once on Madrid; Stage 2 runs in seconds for "
       "any new city and any number of labels.")
P("<b>(1) City-relative features.</b> Instead of raw reflectance we describe each square by its "
  "<b>percentile rank</b> among its own city's squares that year (“brighter in SWIR1 than 80% of "
  "Amsterdam in 1995”). Whole-city offsets, such as a hazier atmosphere or a different sensor "
  "calibration, cancel out. We build 14 yearly series (six bands, five indices, brightness, two band "
  "ratios) and summarise each over time: average level, variability, early/middle/late averages, trend, and "
  "size and year of its largest jump. Finally every feature is <b>standardised</b> within its city "
  "(converted to a <b>z-score</b>: subtract the city mean, divide by the city <b>standard deviation</b>). "
  "That gives 448 features.")
P("<b>(2) A pretrained foundation model.</b> <b>Presto</b>, from NASA Harvest, is a small "
  "<b>transformer</b> (a type of neural network that handles sequences) already trained on millions of "
  "satellite pixel time series worldwide. A model trained on huge, broad data and reused for many tasks "
  "is a <b>foundation model</b>; reusing its knowledge is <b>transfer learning</b>. We did not retrain "
  "it. We used it frozen, as a feature extractor: it turns each square's history into an <b>embedding</b>, "
  "a list of 640 numbers that act as a learned fingerprint. Presto expects a different satellite "
  "(Sentinel-2), so we mapped our Landsat bands onto its inputs and masked the ones we lack. It ran on "
  "an ordinary CPU in about five minutes for all 102,000 squares.")
P("<b>(3) The Madrid model.</b> A LightGBM classifier (500 trees) is trained on all 1,088 features of "
  "the Madrid squares. For any square, in any city, it outputs four class probabilities.")
P("<b>(4) Madrid guesses, Amsterdam corrects.</b> Madrid's probabilities are the <i>first guess</i> for "
  "every Amsterdam square. They are systematically off, because brick Amsterdam is not concrete Madrid. A "
  "logistic regression trained on the few labelled Amsterdam squares then learns the <i>correction</i>. "
  "Its inputs are the first guess plus 40 summary directions of Amsterdam's own features, found by "
  "<b>principal component analysis (PCA)</b>, which compresses 1,088 correlated numbers into the 40 "
  "combinations that vary most. Few inputs plus a simple model is exactly what five-label "
  "(<b>few-shot</b>) learning needs.")
P("<b>(5) Self-training.</b> The corrected model is very confident about many unlabelled Amsterdam "
  "squares. We take the most confident 40% of each predicted class as <b>pseudo-labels</b> (provisional "
  "answers), train a small LightGBM on them, and blend its output 50/50 with the logistic regression. The "
  "model teaches itself the shape of Amsterdam without ever seeing those squares' true labels. "
  "Removing this step costs 0.01–0.02.")
P("<b>(6) Peak rule.</b> With 50 or more labels per class the correction is reliable enough to be "
  "stricter: the self-training model sees all features and keeps only the top 20% of pseudo-labels "
  "(+0.0155 on average for n = 50–200).")
P("<b>(7) Smart labelling (optional).</b> If we may choose <i>which</i> squares get labelled, we group "
  "Amsterdam into 4<i>n</i> clusters with <b>k-means</b> (an algorithm that splits data into groups of "
  "similar points) and label the square nearest each cluster's centre. The labels then cover the variety "
  "of the city instead of clumping. Choosing what to label is the idea behind <b>active learning</b>.")
figure(os.path.join(HERE, "fig_waterfall.png"), 15.0,
       "Figure 2. Where the gain comes from (average Amsterdam macro F1 over n = 5–200; held-out half). "
       "Values marked ~ are approximate because steps were measured on slightly different configurations.")
key("Each step solves one named problem: city differences (relative features), little local data "
    "(borrowed Madrid knowledge plus a simple corrector), and wasted unlabelled data (self-training).")
check("Why does the corrector use logistic regression rather than another LightGBM?")

# ---------------------------------------------------------------- 7
H1("7. Keeping ourselves honest")
P("It is easy to fool yourself in machine learning. Our biggest worry was <b>data leakage</b>: "
  "information from the test set seeping into training, so the score looks better than reality.")
H2("Neighbours are near-duplicates")
P("Neighbouring squares look almost identical: same street, same era, same trees. This is "
  "<b>spatial autocorrelation</b>. If test squares are chosen at random, almost every test square has a "
  "neighbour in the training set, and the model “peeks”. The fix is <b>cross-validation</b> by "
  "<b>spatial blocks</b>. In cross-validation the data are split into folds; each fold in turn is held out "
  "for testing while the rest trains, and the scores are averaged. We made the folds whole ~1 km "
  "neighbourhoods. Random splitting inflated the Madrid score by about 0.035 (0.629 vs 0.594 for the same "
  "model), which is larger than many of the improvements teams compete over.")
H2("Tune on one half, report on the other")
P("Every choice made while looking at a score slightly overfits that score. So we cut Amsterdam into two "
  "halves by neighbourhood. All design decisions used the <b>dev</b> half; the <b>test</b> half was used "
  "once, at the end, with everything frozen. Comparing the halves showed our early tuning had flattered "
  "results by about 0.01.")
H2("A rule set in advance, and fair comparisons")
bullets([
    "<b>Kill rule.</b> Before testing any new component we fixed the bar: keep it only if it raises the "
    "average dev score by at least 0.005 <i>and</i> wins at least 8 of 10 trials. This stops wishful "
    "thinking after the fact.",
    "<b>Paired comparisons.</b> Results vary with which squares happen to be labelled. So both versions of "
    "a model are run on the <i>same</i> 10 random label draws and compared draw by draw, like testing two "
    "engine settings on the same dynamometer runs rather than on different days.",
    "<b>Bootstrap confidence intervals.</b> To ask “could this gain be luck?” we resample the 10 "
    "differences with replacement thousands of times and take the range holding 95% of the resampled "
    "averages: the <b>bootstrap</b> estimate of a <b>confidence interval</b>. Presto passed with +0.0057 "
    "(interval +0.003 to +0.009, 8/10 wins).",
    "<b>Transductive vs inductive.</b> Our Stage 2 uses the <i>unlabelled</i> imagery of all Amsterdam "
    "squares (for z-scores, PCA and self-training) but never their labels. That is <b>transductive</b> "
    "learning and is realistic: a new city's imagery is all available; only labels are scarce. For cases "
    "where it is not allowed, an <b>inductive</b> fallback touches only the labelled squares and costs "
    "about 0.02 (0.650 at 25 labels).",
])
key("A score is only as trustworthy as the procedure that produced it. Spatial blocks, a held-out half "
    "used once, a pre-set kill rule and paired trials turn a lucky number into evidence.")
check("Why would random test squares make a satellite model look better than it really is?")

# ---------------------------------------------------------------- 8
H1("8. Results and error analysis")
P("Final numbers on the held-out Amsterdam half, run once, 10 trials per label budget (mean ± "
  "standard deviation of macro F1); Madrid by spatial-block cross-validation.")
table([["Model", "Madrid", "n=5", "n=25", "n=50", "n=100", "n=200", "Avg"],
       ["Organiser baseline", "0.593", "0.545", "0.598", "0.602", "0.609", "0.609", "0.593"],
       ["Ours, random labels", "0.642", "0.574", "0.652", "0.695", "0.722", "0.739", "0.677"],
       ["Ours, smart labels", "0.642", "0.596", "0.652", "0.701", "0.734", "0.758", "0.688"],
       ["Gain (random labels)", "+0.049", "+0.029", "+0.054", "+0.093", "+0.113", "+0.130", "+0.084"]],
      [4.1, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], bold_rows=(2,))
P("Spreads are small: ±0.014 for Madrid, ±0.016 at n = 25 and ±0.004 at n = 200. The "
  "gain grows with the number of labels, because our corrector can use extra labels while the baseline's "
  "class averages cannot (Figure 3).")
figure(os.path.join(ROOT, "submission/slides/assets/f1_vs_log2n_final.png"), 12.5,
       "Figure 3. Amsterdam macro F1 against labels per class (log scale). Error bars: ±1 standard "
       "deviation over 10 trials. The baseline flattens near 0.61; ours keeps climbing.")
H2("Where does it go wrong?")
figure(os.path.join(ROOT, "submission/slides/assets/a_confusion.png"), 14.5,
       "Figure 4. Confusion matrices, each row normalised to 1. Almost all errors fall in a neighbouring "
       "era; the largest is old (class 1) confused with post-war (class 2).")
P("Two patterns stand out. First, errors are mostly to the <i>adjacent</i> era, and they are most "
  "common for squares whose mean year is within five years of a class boundary (error rate 0.43, against "
  "0.17–0.25 for squares far from any boundary; Figure 5). A 1958 and a 1962 block look the same "
  "from space. Second, the class 1/2 split is physically hard: anything built before 1984 was already "
  "standing when the record starts, so no construction event is visible.")
figure(os.path.join(ROOT, "E/figs/c_error_vs_boundary.png"), 10.0,
       "Figure 5. Error rate against distance of a square's mean construction year from the nearest "
       "class boundary.")
P("<b>Looking at the mistakes.</b> We examined the 15 most confident Amsterdam errors in satellite "
  "views and Street View (one person, informal, not ground truth). Eleven were non-residential: oil-tank "
  "farms, warehouses, depots, schools and offices, where the surface signal says little about building "
  "age. One was a mixed-age block, one a renovated school, one a genuine model error on clear 1950s "
  "flats, and one a probable <i>label</i> error: 17th–19th-century canal houses recorded as 1949, "
  "which the model had called “old”. The practical fix is a land-use mask that excludes "
  "industrial sites.")
P("<b>A third city as a stress test.</b> To check we had not tailored the method to Amsterdam, we built "
  "a New York dataset ourselves from raw Landsat scenes and official building footprints (136,000 "
  "squares in Brooklyn, Queens and lower Manhattan) and applied the frozen pipeline unchanged. New York "
  "is harder (67% of squares are pre-1945), so all scores are lower, but ours beat the baseline at every "
  "budget: 0.35 vs 0.28 at 25 labels and 0.43 (0.47 with smart labels) vs 0.30 at 200. A New York model "
  "trained with <i>all</i> labels reaches 0.57, so 200 labels per class recover about 83% of that ceiling.")
figure(os.path.join(ROOT, "X/nyc_f1_vs_log2n.png"), 11.0,
       "Figure 6. New York stress test. Bands: ±1 standard deviation over 10 trials. Dashed line: "
       "a model trained with every New York label; dotted: the Madrid model with no New York labels.")
check("Looking at Figure 4, which pair of classes is hardest to separate, and what physical reason "
      "explains it?")

# ---------------------------------------------------------------- 9
H1("9. What did not work, and why that is still useful")
P("Negative results are results. Each of these was tested on the dev half and removed by the kill rule:")
bullets([
    "<b>Predict the year, then bin it.</b> Regression to a single year scored 0.49 on average. Labels are "
    "averages of mixed-age squares, so a single number is noisy; predicting the class directly was better.",
    "<b>Ordinal model</b> (exploiting that class 1 &lt; 2 &lt; 3 &lt; 4), <b>class-bias tuning</b> and "
    "<b>EM prior correction</b> (re-estimating how common each class is in Amsterdam): no gain, or worse.",
    "<b>Uncertainty-based label picking</b> (label the squares the model is least sure about) lost to "
    "simple representative picks: the most uncertain squares are often the odd, mixed or industrial ones.",
    "<b>A bigger LightGBM</b>: no gain. The bottleneck was the data, not model capacity.",
    "<b>Metric learning</b>, suggested by the organisers (training a network so same-class squares land "
    "close together; we tried the supervised-contrastive variant, SupCon): −0.012 on average.",
])
P("<b>The construction-event (“blip”) detector.</b> For each square and each possible year we "
  "tested whether a “before/after” step explains the 40-year record better than a flat line. It "
  "dates post-1984 construction to within about 4 years in Madrid and 3 years in Amsterdam, without any "
  "Amsterdam tuning. It also revealed a clear physical fingerprint: old neighbourhoods get steadily "
  "<i>greener</i> over 40 years as street trees mature, while new builds show a sharp <i>loss</i> of "
  "vegetation at construction. It improved the score by only +0.002 to +0.003, below the bar, because "
  "the other features already captured that information, so it was dropped from the model. We kept it "
  "for explanation: it shows the model learns physics, not noise.")
check("The blip detector clearly works, yet we dropped it. Why is that consistent with the kill rule?")

# ---------------------------------------------------------------- 10
H1("10. An engineer's lens")
bullets([
    "<b>Dimensionless groups.</b> The Reynolds number lets a wind-tunnel model stand in for a full-size "
    "wing because scale cancels. Spectral indices such as NDVI are ratios that cancel overall "
    "illumination; percentile ranks cancel whole-city offsets. Same trick: find quantities that are "
    "invariant to the things you want to ignore.",
    "<b>Signals and control.</b> A 40-year reflectance record is a noisy signal. The blip detector is "
    "step-change detection; trend and early/late averages are low-pass filtering. A <b>Kalman filter</b> or "
    "a <b>hidden Markov model (HMM)</b>, which tracks a hidden state (“bare land”, "
    "“construction”, “built”) from noisy observations, is state estimation exactly as in "
    "control systems, and a natural next step.",
    "<b>Radiation.</b> Albedo, reflectivity and emissivity are heat-transfer properties; Landsat's thermal "
    "band (not used here) measures surface temperature, which links building age to urban heat islands "
    "and envelope losses.",
    "<b>Reliability.</b> Materials weather and vegetation matures, much as components degrade over a "
    "service life. Telling a building's age from its surface is a cousin of condition monitoring in "
    "machine design.",
])

# ---------------------------------------------------------------- 11 Glossary
P("11. Glossary", h1)
G = [
    ("Active learning", "Choosing which examples to label so that each label teaches the model as much as possible."),
    ("Bootstrap", "Estimating uncertainty by resampling your data with replacement many times and seeing how much the result varies."),
    ("Class / class imbalance", "A category the model can output (here, four age eras). Imbalance means some classes have far fewer examples than others."),
    ("Classification", "Predicting a category, as opposed to regression, which predicts a continuous number."),
    ("Confidence interval", "A range likely (e.g. 95%) to contain the true value of a quantity, given the variation in the data."),
    ("Confusion matrix", "A table of true class (rows) against predicted class (columns); the diagonal holds correct answers."),
    ("Cross-validation", "Splitting data into folds, testing on each fold in turn after training on the rest, and averaging the scores."),
    ("Data leakage", "Information about the test data sneaking into training, which makes scores look better than they are."),
    ("Decision tree", "A flowchart of yes/no questions on the features that ends in a prediction."),
    ("Embedding", "A list of numbers produced by a neural network that summarises an input; similar inputs get similar embeddings."),
    ("Ensemble", "A combination of several models whose predictions are averaged or voted on, usually more accurate than any one."),
    ("Feature", "An input number describing an example, such as the average NDVI of a square from 1984 to 1994."),
    ("Few-shot learning", "Learning a task from very few labelled examples, here as few as five per class."),
    ("Foundation model", "A large model pretrained on broad data and reused for many tasks; Presto is one for satellite pixels."),
    ("Gradient boosting / LightGBM", "Building many small trees in sequence, each correcting the remaining errors of the earlier ones. LightGBM is a fast library for it."),
    ("Hyperparameter", "A setting chosen before training (e.g. number of trees), not learned from the data."),
    ("Inductive / transductive", "Inductive: the model uses only training data and must work on any future input. Transductive: it may also use the unlabelled inputs it will be asked about (never their labels)."),
    ("k-means", "An algorithm that splits data into k groups so that each point is close to its group's centre."),
    ("Label", "The known right answer for a training example (here, a square's age class)."),
    ("Logistic regression", "A simple linear classifier that turns weighted sums of features into class probabilities."),
    ("Markov chain / HMM", "A Markov chain moves between states with fixed probabilities that depend only on the current state. A hidden Markov model infers those states from noisy observations."),
    ("Metric learning", "Training a model so that the distance between embeddings reflects similarity (same class close, different classes far)."),
    ("Overfitting", "Fitting the training data, noise included, so closely that performance on new data suffers."),
    ("Paired comparison", "Comparing two models on exactly the same data draws, so that luck of the draw cancels out."),
    ("PCA (principal component analysis)", "Compressing many correlated features into a few combinations that capture most of the variation."),
    ("Percentile rank", "The percentage of values in a group that lie below a given value (“brighter than 80% of the city”)."),
    ("Precision / recall / F1", "Precision: share of predicted class-k items that are truly k. Recall: share of true class-k items found. F1: their harmonic mean."),
    ("Macro average", "The plain average of a score over classes, so every class counts equally regardless of size."),
    ("Probability calibration", "How well predicted probabilities match observed frequencies (70% predictions right about 70% of the time)."),
    ("Random forest", "An ensemble of decision trees, each trained on random subsets of data and features, that vote."),
    ("Self-training / pseudo-labels", "Using a model's own confident predictions on unlabelled data as provisional labels (pseudo-labels) to train further."),
    ("Spatial autocorrelation", "Nearby places tend to be similar; for testing, neighbours behave like near-copies."),
    ("Standard deviation", "The typical size of deviations from the mean; a measure of spread."),
    ("Standardisation / z-score", "Rescaling a feature as (value − mean)/standard deviation, so features share a common scale."),
    ("Supervised learning", "Learning a mapping from features to labels using examples where the labels are known."),
    ("Training / test set", "Data used to fit the model, and separate data held back to judge it honestly."),
    ("Transfer learning", "Reusing knowledge learned on one task or place (Madrid, or Presto's global data) for another."),
    ("Transformer", "A neural-network design that processes sequences by letting every element weigh its relation to every other."),
]
G.sort(key=lambda x: x[0].lower())
from reportlab.platypus.flowables import BalancedColumns
story.append(BalancedColumns([Paragraph(f"<b>{a}.</b> {b}", gloss) for a, b in G], nCols=2,
                             innerPadding=9, spaceBefore=0, spaceAfter=4))

# ---------------------------------------------------------------- Answers
story.append(Spacer(1, 6))
story.append(CondPageBreak(5 * cm))
P("Answers to “Check your understanding”", h1)
A = [
    "<b>1.</b> Madrid and Amsterdam differ in climate, haze, materials and density, so patterns learned in "
    "one city do not match the other's numbers directly; and Amsterdam provides only a handful of labels.",
    "<b>2.</b> 70% (α = 1 − ρ for an opaque surface).",
    "<b>3.</b> Overfitting: it memorised the training squares instead of learning a general rule.",
    "<b>4.</b> Precision = 60/80 = 0.75; recall = 60/100 = 0.60; F1 = 2(0.75)(0.60)/(1.35) ≈ 0.67.",
    "<b>5.</b> It summarises each class by one average and ignores Madrid; more labels only sharpen the "
    "averages, they cannot describe a class with several distinct looks.",
    "<b>6.</b> With 5–25 labels per class, a flexible model would overfit; a linear model with a few "
    "inputs (first guess + 40 PCA components) learns a stable correction.",
    "<b>7.</b> Spatial autocorrelation: test squares would have near-identical neighbours in training, "
    "a form of data leakage.",
    "<b>8.</b> Classes 1 and 2. Both were built before the 1984 start of the record, so no construction "
    "event is visible; and labels near the boundary year are ambiguous.",
    "<b>9.</b> The rule judges the gain in the score, not whether a component is clever; its "
    "information was already carried by other features (+0.003 &lt; 0.005).",
]
for a in A:
    P(a, ans)
P("<font size=8.5 color='#555555'>Sources: team report, submission documents and result files of the Hack4Dev "
  "2026 project. Figures 3–6 are the team's own plots; Figures 1 and 2 were drawn for this course. "
  "Landsat data courtesy of NASA/USGS; Presto model by NASA Harvest.</font>", ans)


# ================================================================ page template
def on_page(c, doc):
    c.saveState()
    w, h = A4
    c.setStrokeColor(GRID); c.setLineWidth(0.5)
    c.line(2 * cm, 1.45 * cm, w - 2 * cm, 1.45 * cm)
    c.setFont("Sans", 8); c.setFillColor(colors.HexColor("#555555"))
    c.drawString(2 * cm, 1.0 * cm, "Building Age from Space: a short course")
    c.drawRightString(w - 2 * cm, 1.0 * cm, f"Page {doc.page}")
    c.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                      topMargin=1.8 * cm, bottomMargin=2.0 * cm,
                      title="Teaching a Computer to Date Buildings from Space",
                      author="Hack4Dev 2026, Team Madrid", subject="Short course on the building-age project")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0,
              rightPadding=0, topPadding=0, bottomPadding=0)
doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
doc.build(story)
print("wrote", OUT)
