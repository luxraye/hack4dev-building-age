const pptxgen = require("pptxgenjs");
const SK = "/root/.claude/skills/synced/473fa05b-9149-47bb-9d2e-d0cc6f48cdd5_8393dd8d-6bc2-4d9b-8e4d-c0cc1e0d349e/pptx";
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const A = "/home/claude/hack4dev-building-age/submission/slides/assets/";
const OUT = "/home/claude/hack4dev-building-age/submission/slides/Hack4Dev_Madrid_BuildingAge.pptx";

const THEME = {
  name: "Madrid",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14232E", lt1: "FFFFFF", dk2: "55646D", lt2: "EEF2F4",
    accent1: "1F7A8C", accent2: "C4533A", accent3: "0B2B3B",
    accent4: "E0A03A", accent5: "5E9C6B", accent6: "8A949A",
    hlink: "1F7A8C", folHlink: "55646D",
  },
};
const H = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "Madrid guesses, Amsterdam corrects";
pres.author = "Team Madrid, University of Botswana";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 1.0,
        fontSize: 30, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Team Madrid  |  Hack4Dev 2026  |  University of Botswana",
        options: { x: 0.6, y: 7.0, w: 7, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.0, y: 7.0, w: 0.7, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: H.accent3 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.5, w: 12.1, h: 1.2,
        fontSize: 40, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
});

const fontB = { fontFace: "Calibri" };
function card(s, x, y, w, h, name, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: fill || C.background2 }, line: { color: fill || C.background2, width: 0 }, objectName: name });
}
function txt(s, text, o) { s.addText(text, Object.assign({ isTextBox: true, margin: 0, valign: "top", color: C.text1 }, o)); }
function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
function circleNum(s, n, x, y, d, fill) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill || C.accent1 }, line: { color: fill || C.accent1, width: 0 }, objectName: "num" + n });
  txt(s, String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1 });
}

const ABSTRACT = "Many fast-growing cities, Gaborone among them, lack reliable records of when buildings were built. We classify building age from 40 years of free Landsat imagery, learning in Madrid and adapting to Amsterdam with 5 to 200 labelled squares per class. Each 30 m square is described by its percentile rank within its own city plus embeddings from NASA Harvest's pretrained Presto model. A Madrid LightGBM gives a first guess; a corrector learned from the Amsterdam labels fixes it, the model teaches itself from confident unlabelled squares, and smoothing over neighbouring squares removes speckle. On a held-out Amsterdam half, run once with random labels, it reaches 0.692 macro F1 on average against 0.593 for the organisers' baseline (+0.099; +0.073 at 25 labels per class). Errors cluster at era boundaries and industrial sites.";

// ---------- 1 title + abstract ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Madrid guesses, Amsterdam corrects", { placeholder: "title" });
  txt(s, "Building age from 40 years of satellite data  |  Team Madrid, University of Botswana  |  Hack4Dev 2026",
    { x: 0.6, y: 1.65, w: 12.1, h: 0.4, fontSize: 18, color: C.accent4 });
  card(s, 0.6, 2.35, 12.1, 4.55, "abstract-card", C.accent1);
  txt(s, "ABSTRACT", { x: 0.95, y: 2.55, w: 3, h: 0.3, fontSize: 14, bold: true, color: C.background1, charSpacing: 3 });
  txt(s, ABSTRACT, { x: 0.95, y: 2.95, w: 11.4, h: 3.8, fontSize: 19, color: C.background1, lineSpacingMultiple: 1.05 });
  s.addNotes("Welcome. We are Team Madrid from the University of Botswana. Our idea: learn building age in a city with plenty of labels, Madrid, then let a small set of labels in a new city, Amsterdam, correct the first guess. The abstract on screen is the official one, so I will not read it. Three things to remember: we describe every pixel relative to its own city so the model travels; we use a pretrained NASA foundation model; and we validated honestly, with spatial blocks and a held-out Amsterdam half run exactly once. The headline, with random labels as in the organisers' protocol: 0.692 macro F1 on average against 0.593 for the baseline, plus 0.099, and plus 0.073 at 25 labels per class.");
}

// ---------- 2 problem ----------
{
  const s = content("Cities that grow fastest often know their buildings least",
    "Why this matters. Planners, disaster-risk modellers and energy-efficiency programmes all need to know when buildings were built, because age predicts materials, structural risk and energy use. Many fast-growing cities, Gaborone is a local example, have incomplete or out-of-date registers. Satellite imagery is free and global, and Landsat has been recording since 1984. If age can be read from it, a city can map its building stock cheaply. The catch: we can only afford a handful of local labels, so the model must learn elsewhere and transfer. That is exactly the hackathon task: train on Madrid, adapt to Amsterdam with 5 to 200 labels per class.");
  const rows = [
    ["Urban planning", "Where is the old, renovation-ready stock?"],
    ["Disaster risk", "Older buildings fail differently in floods and quakes"],
    ["Energy policy", "Age predicts insulation and heating demand"],
    ["Poor records", "Gaborone and many cities have no building register"],
  ];
  rows.forEach((r, i) => {
    const y = 1.65 + i * 1.2;
    card(s, 0.6, y, 6.6, 1.0, "reason" + i);
    circleNum(s, i + 1, 0.85, y + 0.22, 0.56, i === 3 ? C.accent2 : C.accent1);
    txt(s, r[0], { x: 1.65, y: y + 0.12, w: 5.3, h: 0.35, fontSize: 18, bold: true });
    txt(s, r[1], { x: 1.65, y: y + 0.52, w: 5.3, h: 0.35, fontSize: 14, color: C.text2 });
  });
  card(s, 7.6, 1.65, 5.1, 4.6, "task-card", C.accent3);
  txt(s, "THE TASK", { x: 7.95, y: 1.9, w: 4.4, h: 0.3, fontSize: 14, bold: true, color: C.accent4, charSpacing: 3 });
  txt(s, "Learn in Madrid", { x: 7.95, y: 2.35, w: 4.4, h: 0.45, fontSize: 24, bold: true, color: C.background1, fontFace: "Cambria" });
  txt(s, "76,263 labelled squares", { x: 7.95, y: 2.85, w: 4.4, h: 0.35, fontSize: 16, color: C.background1 });
  txt(s, "then adapt to Amsterdam", { x: 7.95, y: 3.55, w: 4.4, h: 0.45, fontSize: 24, bold: true, color: C.background1, fontFace: "Cambria" });
  txt(s, "with only 5 to 200 labelled squares per class", { x: 7.95, y: 4.05, w: 4.4, h: 0.65, fontSize: 16, color: C.background1 });
  txt(s, "Score: macro F1 on 4 age classes (chance is 0.25)", { x: 7.95, y: 5.1, w: 4.4, h: 0.8, fontSize: 14, color: C.accent4 });
}

// ---------- 3 data ----------
{
  const s = content("The data: 40 summers of six colours for every 30 m square",
    "The data is numbers, not photos. Each city is cut into 30 metre squares, and we keep only squares with at least 15 percent building cover. For each square there is one summer reading per year from 1984 to 2024, in six Landsat bands: blue, green, red, near-infrared and two short-wave infrared. The label is the area-weighted mean construction year, binned into four classes. Madrid has 76 thousand squares, Amsterdam 26 thousand and Amsterdam has far fewer new-build squares. The first class boundary is city specific: 1960 in Madrid, 1945 in Amsterdam.");
  // pixel schematic
  const cols = [H.accent2, H.accent4, H.accent1, H.accent3];
  const pat = [[0,0,1,1,2],[0,1,1,2,2],[1,1,2,2,3],[1,2,2,3,3]];
  pat.forEach((row, r) => row.forEach((k, c) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 0.6 + c * 0.62, y: 1.65 + r * 0.62, w: 0.56, h: 0.56,
      fill: { color: cols[k] }, line: { color: "FFFFFF", width: 0.5 }, objectName: `px${r}${c}` });
  }));
  txt(s, "30 m squares, coloured by age class", { x: 0.6, y: 4.2, w: 3.1, h: 0.5, fontSize: 14, color: C.text2 });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: 3.85, y: 2.65, w: 0.5, h: 0.4, fill: { color: C.accent6 }, line: { color: C.accent6, width: 0 }, objectName: "arrow1" });
  card(s, 4.5, 1.65, 3.0, 2.5, "sig-card");
  txt(s, "40 years", { x: 4.7, y: 1.8, w: 2.6, h: 0.65, fontSize: 36, bold: true, color: C.accent1, fontFace: "Cambria" });
  txt(s, "x 6 spectral bands", { x: 4.7, y: 2.5, w: 2.6, h: 0.4, fontSize: 18, bold: true });
  txt(s, "one summer reading per year, 1984 to 2024", { x: 4.7, y: 3.0, w: 2.6, h: 0.9, fontSize: 14, color: C.text2 });
  // class legend
  const lab = ["1  oldest (before 1960 Madrid / 1945 Amsterdam)", "2  1960 or 1945 to 1984", "3  1984 to 2004", "4  2004 to 2024"];
  lab.forEach((l, i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 5.0 + i * 0.42, w: 0.3, h: 0.3, fill: { color: cols[i] }, line: { color: cols[i], width: 0 }, objectName: "leg" + i });
    txt(s, l, { x: 1.05, y: 4.98 + i * 0.42, w: 6.4, h: 0.34, fontSize: 14, valign: "middle" });
  });
  s.addChart(pres.charts.BAR, [
    { name: "Madrid (76,263)", labels: ["Class 1", "Class 2", "Class 3", "Class 4"], values: [13794, 27152, 18672, 16645] },
    { name: "Amsterdam (25,992)", labels: ["Class 1", "Class 2", "Class 3", "Class 4"], values: [7568, 8802, 6745, 2877] },
  ], { x: 7.9, y: 1.55, w: 4.8, h: 5.1, barDir: "col", barGapWidthPct: 60,
    chartColors: [H.accent3, H.accent2], showLegend: true, legendPos: "b", legendFontSize: 14, legendFontFace: "+mn-lt", legendColor: H.dk1,
    showTitle: true, title: "Squares per age class", titleFontSize: 16, titleColor: H.dk1, titleFontFace: "+mn-lt",
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: H.dk1, valAxisLabelFontSize: 12, valAxisLabelFontFace: "+mn-lt", valAxisLabelFormatCode: "#,##0",
    valGridLine: { color: "D5DBDF", size: 0.5 }, catGridLine: { style: "none" },
    showValue: false });
}

// ---------- 4 approach ----------
{
  const s = content("Approach: Madrid guesses, Amsterdam corrects",
    "Here is the whole method in one picture. Step one, features that travel: instead of raw reflectance we use each square's percentile rank among its own city's squares each year, which cancels climate, haze and brightness differences, plus 640-number embeddings from NASA Harvest's Presto foundation model, run on CPU in about five minutes. Step two, a LightGBM trained only on Madrid. Step three, its four class log-probabilities are a first guess for every Amsterdam square. Step four, a logistic regression trained on the few Amsterdam labels, using the first guess plus 40 principal components, corrects the guess. Step five, self-teaching: a LightGBM is trained on the confident unlabelled Amsterdam squares. Step six, new on Day 3, neighbour smoothing: each square's final scores are blended 50/50 with the mean of its 5 by 5 neighbourhood. Neighbouring squares tend to share an era, so this is a spatial low-pass filter, with the same intuition as a Markov random field. It acts on predictions only, never on labels, and gained 0.021 on dev with 10 of 10 paired wins. Amsterdam labels are only ever the small support set.");
  const steps = [
    ["City-proof features", "Percentile rank in each city, plus Presto embeddings", H.accent1],
    ["Madrid model", "LightGBM on 76k labelled squares", H.accent3],
    ["First guess", "4 class log-probabilities per Amsterdam square", H.accent6],
    ["Amsterdam correction", "Logistic regression on the 5 to 200 labels per class", H.accent2],
    ["Self-teaching", "LightGBM learns from confident unlabelled squares", H.accent5],
    ["Neighbour smoothing", "Blend each square's scores 50/50 with its 5x5 neighbours", H.accent4],
  ];
  const w = 1.85, gap = 0.2;
  steps.forEach((st, i) => {
    const x = 0.6 + i * (w + gap);
    const dark = i === 5 ? C.text1 : C.background1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.75, w, h: 3.3, rectRadius: 0.08, fill: { color: st[2] }, line: { color: st[2], width: 0 }, objectName: "step" + i });
    txt(s, String(i + 1), { x: x + 0.18, y: 1.9, w: 0.6, h: 0.5, fontSize: 28, bold: true, color: dark, fontFace: "Cambria" });
    txt(s, st[0], { x: x + 0.18, y: 2.5, w: w - 0.3, h: 0.9, fontSize: 18, bold: true, color: dark });
    txt(s, st[1], { x: x + 0.18, y: 3.45, w: w - 0.3, h: 1.5, fontSize: 14, color: dark });
    if (i < 5) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + w + 0.01, y: 3.25, w: gap - 0.02, h: 0.3, fill: { color: C.text2 }, line: { color: C.text2, width: 0 }, objectName: "arr" + i });
  });
  card(s, 0.6, 5.3, 12.1, 1.45, "rule-card");
  txt(s, "Trained on Madrid labels", { x: 0.9, y: 5.45, w: 3.2, h: 0.35, fontSize: 16, bold: true, color: C.accent3 });
  txt(s, "Steps 1 to 2", { x: 0.9, y: 5.85, w: 3.2, h: 0.6, fontSize: 14, color: C.text2 });
  txt(s, [
    { text: "Amsterdam labels used: only the small support set (steps 4 to 5). ", options: { bold: true } },
    { text: "Step 6 is a spatial low-pass filter (Markov-random-field intuition: neighbours share an era). It smooths predictions only, never labels." },
  ], { x: 4.3, y: 5.45, w: 8.2, h: 1.2, fontSize: 16 });
}

// ---------- 5 validation ----------
{
  const s = content("Honest validation: no peeking allowed",
    "Validation is where many teams fool themselves. Neighbouring 30 metre squares look almost identical, so a random train-test split lets the model see a test square's twin during training. We hold out whole one-kilometre blocks instead, five folds repeated twice. For the same model that drops Madrid from 0.629 to 0.594, so random splits inflate the score by about 0.035. Our final Madrid score is 0.642 plus or minus 0.014 under spatial blocks. For Amsterdam we tuned on one half of the city and reported only on the other half, which we ran once. Early tuning had flattered results by about 0.01. Finally every comparison is paired: both models see the same ten random supports, and we report bootstrap confidence intervals.");
  const items = [
    ["+0.035", "inflation from random splits", "We hold out ~1 km blocks (spatial CV, 5 folds x 2)", H.accent2],
    ["0.642", "Madrid macro F1, spatial CV", "std 0.014; RF baseline 0.593 (+0.049, 10/10 folds)", H.accent1],
    ["2 halves", "Amsterdam dev / test", "Tune on dev, report on test once. Tuning had flattered by ~0.01", H.accent3],
    ["10 draws", "paired, with 95% CIs", "Both models get identical label supports in each trial", H.accent5],
  ];
  items.forEach((it, i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.65 + Math.floor(i / 2) * 2.6;
    card(s, x, y, 5.95, 2.4, "val" + i);
    txt(s, it[0], { x: x + 0.3, y: y + 0.2, w: 5.3, h: 0.9, fontSize: 44, bold: true, color: it[3], fontFace: "Cambria" });
    txt(s, it[1], { x: x + 0.3, y: y + 1.1, w: 5.3, h: 0.4, fontSize: 18, bold: true });
    txt(s, it[2], { x: x + 0.3, y: y + 1.55, w: 5.3, h: 0.7, fontSize: 14, color: C.text2 });
  });
}

// ---------- 5b validation choices ----------
{
  const s = content("Validation choices matter: repeats add precision, not score",
    "A coordinator asked how folds and repeats change a cross-validation score, so we measured it on the organisers' random forest on Madrid, from 3 folds by 1 repeat up to 10 folds by 2. Dots are means with standard error, thin bars are the spread across fits. First, repeats do not change the expected F1, only how precisely we know it: 5 folds by 1 gives 0.6315 and 5 by 5 gives 0.6303 with random splits. A single lucky split can look higher, but that is noise. Second, more folds are slightly higher, about plus 0.005 from 3 to 10, because each fit sees more training data. Third, the big one: random splits are inflated by about 0.036 compared with spatial-block splits at every setting, because neighbouring squares leak. So the choice of fold count cannot rescue a random split. This is why every Madrid number we report uses spatial blocks, five folds with two repeats.");
  s.addImage({ path: A + "cv_folds_repeats.png", x: 0.6, y: 1.5, w: 7.7, h: 4.96, objectName: "cv-plot", altText: "Madrid random forest macro F1 for random and spatial cross-validation across fold and repeat settings: random is about 0.036 higher at every setting" });
  txt(s, "Organisers' random forest on Madrid. Dots: mean with standard error; thin bars: spread across fits.", { x: 0.6, y: 6.52, w: 7.7, h: 0.4, fontSize: 12, color: C.text2 });
  const facts = [
    ["+0.036", "random CV is inflated by this much at every fold count"],
    ["Repeats", "tighten the error bar, they do not raise the mean"],
    ["+0.005", "more folds (3 to 10) help slightly: more training data per fit"],
  ];
  facts.forEach((f, i) => {
    const y = 1.5 + i * 1.7;
    card(s, 8.7, y, 4.0, 1.5, "cvf" + i);
    txt(s, f[0], { x: 8.95, y: y + 0.15, w: 3.5, h: 0.7, fontSize: 36, bold: true, color: i === 0 ? C.accent2 : C.accent1, fontFace: "Cambria" });
    txt(s, f[1], { x: 8.95, y: y + 0.85, w: 3.55, h: 0.6, fontSize: 14, color: C.text2 });
  });
}

// ---------- 6 decisions ----------
{
  const s = content("What we tried: a kill rule decided what stayed",
    "Every component had to earn its place. The kill rule, fixed in advance on the dev half: keep a component only if its paired gain is at least plus 0.005 and it wins at least 8 of 10 trials. Presto embeddings passed, plus 0.006. Self-teaching passed clearly: in the final model, removing it costs 0.014 on average, between 0.011 and 0.020 at every budget. Neighbour smoothing, added in the Day 3 challenger round, passed by a wide margin: plus 0.021 on dev, 10 of 10 paired wins. The peak rule for 50 or more labels gained plus 0.0155. Our physics-based blip detector gained only plus 0.003, so it is not in the model, though it drives the physics story. The Day 3 challenger round tried the strongest outside ideas against the incumbent, on dev, paired, same kill rule, and all were killed. TabPFN, the tabular foundation model: alone it is 0.037 worse, and as an add-on only plus 0.003. Metric learning with SupCon and triplet losses, which the organisers suggested: the best was 0.012 worse and Madrid kNN on the embedding reached only 0.62. XGBoost: plus 0.0003 in Amsterdam and plus 0.0025 on Madrid. CatBoost: zero. ExtraTrees: minus 0.005. A three-model ensemble: plus 0.003. So the simple LightGBM stays. Without the transductive steps, using no unlabelled Amsterdam data, the score drops about 0.02; the 0.017 figure was measured before smoothing was added. Earlier failures: predicting a year then binning, ordinal models, per-class bias tuning and prior correction.");
  const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent3 }, fontSize: 14 } });
  const verdict = (t, col) => ({ text: t, options: { bold: true, color: col, fontSize: 14 } });
  const c = (t) => ({ text: t, options: { fontSize: 14, color: C.text1 } });
  const rows = [
    [hd("Decision"), hd("Evidence (dev half, paired, average over n)"), hd("Verdict")],
    [c("Neighbour smoothing (5x5, 50/50)"), c("+0.021 (CI [+0.020, +0.022]), 10/10 wins"), verdict("Kept (Day 3)", C.accent5)],
    [c("Self-teaching on confident squares"), c("Removing it: -0.014 avg (-0.011 to -0.020 per n)"), verdict("Kept", C.accent5)],
    [c("Presto embeddings (C)"), c("+0.006 over rank features, 8/10 wins"), verdict("Kept", C.accent5)],
    [c("Peak rule (n of 50 or more)"), c("+0.0155 avg over n=50/100/200, 10/10 wins"), verdict("Kept", C.accent5)],
    [c("Blip / change-point features (B)"), c("+0.003 < 0.005 threshold"), verdict("Dropped: kill rule", C.accent2)],
    [{ text: "Challengers: TabPFN, SupCon/triplet metric learning, XGBoost, CatBoost, ExtraTrees, 3-model ensemble", options: { fontSize: 14, color: C.text1 } },
     c("TabPFN alone -0.037 (add-on +0.003); metric learning best -0.012 (Madrid kNN 0.62); XGBoost +0.0003; CatBoost 0.000; ExtraTrees -0.005; ensemble +0.003"), verdict("All killed", C.accent2)],
    [c("Without the transductive steps"), c("About -0.02 (older -0.017 measured before smoothing)"), verdict("Kept; fallback ready", C.accent5)],
    [c("Year-then-bin, ordinal, bias, EM prior"), c("0.49 avg / -0.15 / -0.0002 / -0.001"), verdict("Failed", C.accent2)],
  ];
  s.addTable(rows, { x: 0.6, y: 1.5, w: 12.1, colW: [4.4, 5.3, 2.4], rowH: [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 1.1, 0.4, 0.4], fontFace: "Calibri",
    border: { type: "solid", pt: 0.5, color: "D5DBDF" }, valign: "middle", margin: [0, 0.12, 0, 0.12] });
  txt(s, "Kill rule: keep a component only if its paired gain is at least +0.005 with at least 8/10 wins.",
    { x: 0.6, y: 6.2, w: 12.1, h: 0.4, fontSize: 16, bold: true, color: C.accent2 });
}

// ---------- 7 results table ----------
{
  const s = content("Results: ahead of baseline at every label budget",
    "This is the required results table, final model. Amsterdam numbers are the held-out half, ten trials, run once with the frozen configuration; mean and standard deviation. Madrid is spatial-block cross-validation. Row one is the organisers' approach re-run by us on the same half. Row two is our final model with random support sets per class, which is the organisers' protocol, so this is our headline: 0.692 on average against 0.593. Row three is optional, and only applies if we are allowed to choose which squares to label: with k-means representative selection and the same budget of four times n labels it reaches 0.707. Row four is the gain of row two over the baseline: plus 0.043 at five labels, plus 0.073 at 25 and plus 0.099 on average. Madrid spatial CV is 0.642 against 0.593, a paired gain of plus 0.049, 10 of 10 folds. Neighbour smoothing, plus 0.021 on dev, and the peak rule are included in all our numbers.");
  const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent3 }, fontSize: 14, align: "center" } });
  const hdL = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent3 }, fontSize: 14, align: "left" } });
  const m = (v, sd, bold, col) => ({ text: [
    { text: v, options: { fontSize: 18, bold, color: col || C.text1, breakLine: !!sd } },
    ...(sd ? [{ text: "+/- " + sd, options: { fontSize: 12, color: C.text2 } }] : []) ], options: { align: "center" } });
  const d = (v, sub) => ({ text: [
    { text: v, options: { fontSize: 18, bold: true, color: C.accent5, breakLine: !!sub } },
    ...(sub ? [{ text: sub, options: { fontSize: 12, color: C.text2 } }] : []) ], options: { align: "center", fill: { color: "E4EFE6" } } });
  const lbl = (t, sub) => ({ text: [{ text: t, options: { fontSize: 16, bold: true, breakLine: true } }, { text: sub, options: { fontSize: 12, color: C.text2 } }], options: { align: "left" } });
  const A1 = C.accent1;
  const rows = [
    [hdL("Model"), hd("Madrid"), hd("Ams n=5"), hd("n=25"), hd("n=50"), hd("n=100"), hd("n=200"), hd("Ams avg")],
    [lbl("Organiser baseline", "re-run, same half"), m("0.593", "0.012"), m("0.545", "0.027"), m("0.598", "0.015"), m("0.602", "0.007"), m("0.609", "0.006"), m("0.609", "0.005"), m("0.593")],
    [lbl("Ours, final: random support", "organisers' protocol (headline)"), m("0.642", "0.014", true, A1), m("0.588", "0.038", true, A1), m("0.671", "0.019", true, A1), m("0.710", "0.011", true, A1), m("0.739", "0.008", true, A1), m("0.755", "0.005", true, A1), m("0.692", null, true, A1)],
    [lbl("Ours + representative", "optional: we choose which squares to label"), m("0.642", "0.014", false, A1), m("0.643", "0.015", false, A1), m("0.671", "0.006", false, A1), m("0.705", "0.009", false, A1), m("0.747", "0.006", false, A1), m("0.767", "0.004", false, A1), m("0.707", null, false, A1)],
    [lbl("Gain, random support", "ours minus baseline"), d("+0.049", "10/10 folds"), d("+0.043"), d("+0.073"), d("+0.108"), d("+0.130"), d("+0.146"), d("+0.099")],
  ];
  s.addTable(rows, { x: 0.6, y: 1.5, w: 12.1, colW: [3.3, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25, 1.3], rowH: [0.4, 0.75, 0.75, 0.75, 0.75],
    border: { type: "solid", pt: 0.5, color: "D5DBDF" }, valign: "middle", margin: [0, 0.08, 0, 0.1] });
  txt(s, "Macro F1, mean and std over 10 trials. Madrid: spatial-block CV. Amsterdam: held-out half, run once, 5 to 200 labels per class (representative: 4n labels, optional). Avg = mean of the five budgets. Gain = difference of means.",
    { x: 0.6, y: 5.45, w: 12.1, h: 0.6, fontSize: 14, color: C.text2 });
  card(s, 0.6, 6.15, 12.1, 0.7, "peak-card", C.background2);
  txt(s, [{ text: "Included above: ", options: { bold: true } }, { text: "neighbour smoothing (dev +0.021, 10/10 wins) and the peak rule for n of 50 or more (dev +0.0155, 10/10 wins)." }],
    { x: 0.85, y: 6.15, w: 11.6, h: 0.7, fontSize: 16, valign: "middle" });
}

// ---------- 8 F1 vs samples ----------
{
  const s = content("More labels help us; the baseline flattens",
    "This is the required F1 versus log2 sample size plot, with error bars from ten draws. Grey dashed is the organisers' baseline, blue is our final model with random support sets, orange is the optional version where we choose which squares to label. The baseline flattens almost immediately: its transfer step never uses the Madrid model, so more Amsterdam labels barely help. Ours keeps rising, because the Madrid first guess gives the corrector a head start, self-teaching exploits unlabelled data, and smoothing cleans up the map. The gap grows from 0.04 at five labels to 0.15 at two hundred. Error bars are standard deviations over ten trials. Representative selection is far better at five labels, equal at 25, and ahead again from 100 up.");
  s.addImage({ path: A + "f1_vs_log2n_final.png", x: 0.6, y: 1.5, w: 7.7, h: 4.93, objectName: "f1-plot", altText: "Macro F1 versus log2 labelled samples per class: organiser baseline, final model with random support, final model with representative selection" });
  const facts = [
    ["+0.073", "at 25 labels per class, the hardest regime"],
    ["+0.146", "at 200 labels: baseline flattens, ours keeps rising"],
    ["+0.021", "neighbour smoothing on dev, 10/10 paired wins"],
  ];
  facts.forEach((f, i) => {
    const y = 1.5 + i * 1.7;
    card(s, 8.7, y, 4.0, 1.5, "fact" + i);
    txt(s, f[0], { x: 8.95, y: y + 0.15, w: 3.5, h: 0.7, fontSize: 36, bold: true, color: C.accent1, fontFace: "Cambria" });
    txt(s, f[1], { x: 8.95, y: y + 0.85, w: 3.5, h: 0.6, fontSize: 14, color: C.text2 });
  });
}

// ---------- 9 smart label selection ----------
{
  const s = content("Optional: choosing which squares to label",
    "This is optional, and only applies if the organisers allow us to choose which Amsterdam squares to label. The organisers indicated random sampling, so our headline row is random. If we may choose, we compare two ways of spending the same budget of four times n labels on the held-out half, ten trials, final frozen model. Blue: random squares per class. Orange: we cluster Amsterdam squares with k-means into four n clusters and label the square nearest each centre, so labels cover every kind of neighbourhood. Classes are then not exactly balanced, but none was missing in any trial. Result: 0.707 on average against 0.692. Plus 0.055 at five labels, equal at 25, about equal at 50, plus 0.008 at 100 and plus 0.012 at 200, and the spread across draws is about three times smaller at 25 labels, 0.006 against 0.019. In earlier dev experiments, labelling the squares the model is least sure about collapsed to 0.52, because it picks atypical squares and misses whole classes.");
  const L = ["n=5", "n=25", "n=50", "n=100", "n=200"];
  s.addChart(pres.charts.BAR, [
    { name: "Random per class (organisers' protocol)", labels: L, values: [0.588, 0.671, 0.710, 0.739, 0.755] },
    { name: "Representative selection (k-means, 4n labels)", labels: L, values: [0.643, 0.671, 0.705, 0.747, 0.767] },
  ], { x: 0.6, y: 1.5, w: 7.6, h: 5.2, barDir: "col", barGapWidthPct: 50, barGrouping: "clustered", chartColors: [H.accent1, H.accent2],
    showLegend: true, legendPos: "b", legendFontSize: 14, legendFontFace: "+mn-lt", legendColor: H.dk1,
    showTitle: true, title: "Macro F1, held-out Amsterdam half, 10 trials", titleFontSize: 16, titleColor: H.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.000",
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: H.dk1, valAxisLabelFontSize: 12, valAxisLabelFontFace: "+mn-lt", valAxisMinVal: 0.5, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    valGridLine: { color: "D5DBDF", size: 0.5 }, catGridLine: { style: "none" } });
  const facts = [
    ["0.707 vs 0.692", "average F1, same label budget; only if we may choose"],
    ["3x steadier", "std 0.006 vs 0.019 at n=25; 0.004 vs 0.005 at n=200"],
    ["+0.055", "at n=5 (0.643 vs 0.588); equal at n=25 and n=50"],
  ];
  facts.forEach((f, i) => {
    const y = 1.5 + i * 1.7;
    card(s, 8.5, y, 4.2, 1.5, "sel" + i);
    txt(s, f[0], { x: 8.75, y: y + 0.15, w: 3.8, h: 0.7, fontSize: 30, bold: true, color: C.accent1, fontFace: "Cambria" });
    txt(s, f[1], { x: 8.75, y: y + 0.85, w: 3.7, h: 0.6, fontSize: 14, color: C.text2 });
  });
}

// ---------- 9b New York stress test ----------
{
  const s = content("Stress test: a third city (New York)",
    "A third city, to check we did not just fit Madrid and Amsterdam. Neither we nor the organisers trained on New York. We built it ourselves from raw Landsat, 122 summer scenes from 1984 to 2024 from the Planetary Computer, and the official NYC building footprints, 366 thousand with a construction year. That gives 136 thousand 30 metre squares in Brooklyn, Queens and lower Manhattan, 67 percent of them built before 1945. We froze the Madrid model and ran exactly the same few-shot protocol, ten trials per label budget. Zero-shot, the frozen Madrid model scores only 0.138. With labels, ours reaches 0.349 at 25 per class against 0.283 for the baseline; at 200 per class 0.426 with random labels and 0.472 with representative selection against 0.300. On average 0.363 and 0.391 against 0.283. The gap to the baseline grows with n, as in Amsterdam. Absolute scores are lower because New York is harder: a model trained on all New York labels with spatial-block cross-validation only reaches 0.569, our ceiling line. With 200 labels per class we get about 83 percent of that, 0.472 over 0.569. Caveats: our Landsat processing follows Roy 2016 sensor harmonisation and may differ from the organisers' processing; New York construction years are often rounded or imputed; and the footprints are current, so demolished buildings are missing.");
  s.addImage({ path: A + "nyc_f1_vs_log2n.png", x: 0.6, y: 1.5, w: 7.7, h: 4.95, objectName: "nyc-plot", altText: "Macro F1 versus labelled New York squares per class: baseline, ours with random labels, ours with representative labels, zero-shot and all-labels ceiling of 0.569" });
  txt(s, "Built by us: 122 Landsat summers + 366k footprints = 136k squares (Brooklyn, Queens, lower Manhattan). Frozen Madrid model, run before neighbour smoothing was added.",
    { x: 0.6, y: 6.5, w: 7.7, h: 0.45, fontSize: 12, color: C.text2 });
  const facts = [
    ["0.349 vs 0.283", "at 25 per class; at 200: 0.426 random / 0.472 representative vs 0.300"],
    ["~83% of ceiling", "200 labels per class reach 0.472 of 0.569 (all NYC labels)"],
    ["Gap grows with n", "lower scores: NYC is harder. Zero-shot is only 0.138"],
  ];
  facts.forEach((f, i) => {
    const y = 1.5 + i * 1.7;
    card(s, 8.7, y, 4.0, 1.5, "nyc" + i);
    txt(s, f[0], { x: 8.95, y: y + 0.15, w: 3.6, h: 0.6, fontSize: 28, bold: true, color: C.accent1, fontFace: "Cambria" });
    txt(s, f[1], { x: 8.95, y: y + 0.8, w: 3.6, h: 0.65, fontSize: 14, color: C.text2 });
  });
}

// ---------- 10 error analysis ----------
{
  const s = content("Error analysis: mistakes land in the neighbouring era",
    "Where does the model go wrong? The confusion matrices, Madrid on the left from spatial cross-validation, Amsterdam at 25 labels on the right, show errors mostly go to the adjacent era. Madrid's pre-1960 class leaks about a third into the next class. 82 percent of Madrid's errors are within ten years of a class boundary, though 75 percent of squares are, so boundary squares are only moderately over-represented: the label itself is ambiguous there. In Amsterdam, class 2, 1945 to 84, is weakest: dense post-war squares are read as pre-war. Errors cluster spatially, whole blocks wrong together. And Presto features carried about 58 percent of the model's gain, which shows why the foundation model mattered. The figure comes from an earlier run with the blip features added; the patterns are the same in the final model.");
  s.addImage({ path: A + "a_confusion.png", x: 0.6, y: 1.55, w: 7.3, h: 3.97, objectName: "confusion", altText: "Row-normalised confusion matrices for Madrid and Amsterdam" });
  txt(s, "Row-normalised. Madrid: spatial-block CV. Amsterdam: n=25, pooled 10 draws. Earlier A+B+C run; same patterns as the final model.", { x: 0.6, y: 5.65, w: 7.3, h: 0.5, fontSize: 12, color: C.text2 });
  const pts = [
    ["Adjacent-era errors", "Most mistakes are one class off"],
    ["Boundary squares", "82% of Madrid errors within 10 years of a class edge"],
    ["Amsterdam class 2", "Dense 1945-84 squares read as pre-war"],
    ["Clustered in space", "Whole blocks wrong together"],
    ["Presto matters", "~58% of the gain in the earlier run"],
  ];
  pts.forEach((p, i) => {
    const y = 1.55 + i * 1.02;
    card(s, 8.2, y, 4.5, 0.9, "find" + i);
    txt(s, p[0], { x: 8.4, y: y + 0.08, w: 4.1, h: 0.3, fontSize: 16, bold: true, color: C.accent1 });
    txt(s, p[1], { x: 8.4, y: y + 0.4, w: 4.1, h: 0.45, fontSize: 14, color: C.text1 });
  });
  txt(s, "Madrid errors: 82% are within 10 years of a boundary, where 75% of squares sit; the label itself is ambiguous there.", { x: 0.6, y: 6.2, w: 7.3, h: 0.6, fontSize: 14, color: C.text2 });
}

// ---------- 11 street view ----------
{
  const s = content("Street View audit: most worst errors are not homes",
    "To see why the most confident mistakes happen, we looked at 15 squares where the model was over 99 percent sure and wrong, using Google satellite and Street View. This is an informal audit, one analyst, no measurements. The result: eleven of fifteen are non-residential, tank farms, warehouses, schools, offices and depots, whose satellite signal means something else. That points to a simple fix, a land-use mask. On the left, a genuine model error: plain 1950s gallery flats the model called pre-war. On the right, a label error: Prinsengracht canal houses, centuries old, recorded as 1949, and the model was right. Imagery is from Google.");
  const imgs = [
    ["id15_postwar_gallery_flats_sv_pred1_true2.jpg", "Model wrong: 1950s gallery flats (true 1945-84), predicted pre-1945", 0.6],
    ["id38_prinsengracht_canal_houses_sv_pred1_true2.jpg", "Label wrong: Prinsengracht canal houses recorded as 1949, model said pre-1945", 6.75],
  ];
  imgs.forEach((im, i) => {
    s.addImage({ path: A + im[0], x: im[2], y: 1.5, w: 5.95, h: 2.59, objectName: "sv" + i, altText: im[1] });
    txt(s, im[1], { x: im[2], y: 4.15, w: 5.95, h: 0.6, fontSize: 14, bold: true });
    txt(s, "Imagery: Google", { x: im[2], y: 4.75, w: 5.95, h: 0.25, fontSize: 11, color: C.text2 });
  });
  const st = [["11 / 15", "worst errors are non-residential: tank farms, warehouses, schools, offices"], ["1 / 15", "is a label error; 1 more is a mixed-age block"], ["Fix", "mask industrial land use before predicting age"]];
  st.forEach((x, i) => {
    const cx = 0.6 + i * 4.1;
    card(s, cx, 5.25, 3.9, 1.5, "aud" + i);
    txt(s, x[0], { x: cx + 0.25, y: 5.35, w: 3.4, h: 0.55, fontSize: 28, bold: true, color: i === 2 ? C.accent5 : C.accent2, fontFace: "Cambria" });
    txt(s, x[1], { x: cx + 0.25, y: 5.95, w: 3.45, h: 0.75, fontSize: 14 });
  });
}

// ---------- 12 physics ----------
{
  const s = content("Physics: new builds strip vegetation, old areas green",
    "This is our originality slide. We asked what a building does to a pixel's 40-year record. A new build clears vegetation: you see a sharp loss of greenness at the construction year. Old neighbourhoods do the opposite: street trees and courtyards mature, so they get steadily greener. The two drawings are schematic, not data. Our blip detector tests, for every square and every possible year, whether a before-and-after split explains the series better than a flat line. For post-1984 construction it dates the building to within about 4.2 years in Madrid and 3.0 years in Amsterdam, and we never tuned it on Amsterdam. Honest limits: it is blind before 1984, so it cannot split classes 1 and 2, and as a feature it added only 0.003, so we kept it for explanation, not the model.");
  const panel = (x, title, sub, pts, col, name) => {
    card(s, x, 1.5, 5.95, 3.2, name);
    txt(s, title, { x: x + 0.3, y: 1.65, w: 5.4, h: 0.4, fontSize: 20, bold: true, color: col });
    txt(s, sub, { x: x + 0.3, y: 2.05, w: 5.4, h: 0.35, fontSize: 14, color: C.text2 });
    for (let i = 0; i < pts.length - 1; i++) {
      const [x1, y1] = pts[i], [x2, y2] = pts[i + 1];
      const fx = x + 0.4 + x1 * 5.1, fx2 = x + 0.4 + x2 * 5.1;
      const fy = 2.5 + y1 * 1.7, fy2 = 2.5 + y2 * 1.7;
      s.addShape(pres.shapes.LINE, { x: Math.min(fx, fx2), y: Math.min(fy, fy2), w: Math.abs(fx2 - fx) || 0.001, h: Math.abs(fy2 - fy) || 0.001,
        flipV: (fy2 - fy) * (fx2 - fx) < 0, line: { color: col, width: 3.5 }, objectName: name + "-ln" + i });
    }
    txt(s, "1984", { x: x + 0.4, y: 4.3, w: 1, h: 0.3, fontSize: 12, color: C.text2 });
    txt(s, "2024", { x: x + 4.5, y: 4.3, w: 1, h: 0.3, fontSize: 12, color: C.text2, align: "right" });
    txt(s, "schematic", { x: x + 2.4, y: 4.3, w: 1.3, h: 0.3, fontSize: 12, color: C.text2, align: "center", italic: true });
  };
  panel(0.6, "Old areas: greener each year", "Trees and courtyards mature", [[0, 0.85], [1, 0.1]], C.accent5, "pold");
  panel(6.75, "New builds: a sharp vegetation drop", "Blip detector finds the construction year", [[0, 0.1], [0.55, 0.1], [0.55, 0.85], [1, 0.85]], C.accent2, "pnew");
  const st = [["~4.2 yr", "construction-year error, Madrid (post-1984)"], ["~3.0 yr", "construction-year error, Amsterdam, never tuned there"], ["Blind <1984", "cannot split classes 1 and 2"]];
  st.forEach((x, i) => {
    const cx = 0.6 + i * 4.1;
    card(s, cx, 5.0, 3.9, 1.75, "ph" + i);
    txt(s, x[0], { x: cx + 0.25, y: 5.1, w: 3.4, h: 0.65, fontSize: 30, bold: true, color: i === 2 ? C.accent4 : C.accent1, fontFace: "Cambria" });
    txt(s, x[1], { x: cx + 0.25, y: 5.8, w: 3.45, h: 0.85, fontSize: 14 });
  });
}

// ---------- 13 limits & next ----------
{
  const s = content("Limitations and next steps",
    "We want to be upfront about limits. All our scores come from our own splits; the organisers' hidden test sets will decide. Our adaptation uses unlabelled Amsterdam imagery, which mirrors a real deployment, and without the transductive steps, using no unlabelled Amsterdam data, the score is about 0.02 lower; the older 0.017 measurement was taken before smoothing was added. Labels are noisy for mixed-age squares near boundaries. And the satellite record simply cannot see construction before 1984. Next steps: first, a land-use mask so industrial sites are not forced into residential age classes; second, more cities beyond our New York stress test, to see how far the transfer recipe generalises; third, a Gaborone pilot, where the problem actually bites, with a small local labelling campaign using our representative-selection strategy to keep the labelling cost low.");
  card(s, 0.6, 1.55, 5.95, 5.1, "lim-card");
  txt(s, "Limitations", { x: 0.9, y: 1.75, w: 5.4, h: 0.45, fontSize: 22, bold: true, color: C.accent2 });
  txt(s, [
    { text: "Scores use our own held-out splits, not the organisers' hidden sets", options: { bullet: true, breakLine: true } },
    { text: "Adaptation and smoothing use unlabelled Amsterdam imagery; without them about -0.02", options: { bullet: true, breakLine: true } },
    { text: "Labels are noisy for mixed-age squares near boundaries", options: { bullet: true, breakLine: true } },
    { text: "No construction signal before 1984", options: { bullet: true, breakLine: true } },
    { text: "Industrial and non-residential squares fool the model", options: { bullet: true } },
  ], { x: 0.9, y: 2.35, w: 5.4, h: 4.1, fontSize: 18, paraSpaceAfter: 16 });
  card(s, 6.75, 1.55, 5.95, 5.1, "next-card", C.accent3);
  txt(s, "Next steps", { x: 7.05, y: 1.75, w: 5.4, h: 0.45, fontSize: 22, bold: true, color: C.accent4 });
  const nx = [["Land-use mask", "Screen out industrial sites before predicting age"], ["More cities", "New York stress test done; test further cities"], ["Gaborone pilot", "Real city with poor records; label with our selection strategy"]];
  nx.forEach((n, i) => {
    const y = 2.45 + i * 1.4;
    circleNum(s, i + 1, 7.05, y, 0.5, C.accent4);
    txt(s, n[0], { x: 7.8, y: y - 0.05, w: 4.7, h: 0.4, fontSize: 18, bold: true, color: C.background1 });
    txt(s, n[1], { x: 7.8, y: y + 0.4, w: 4.7, h: 0.7, fontSize: 14, color: C.background1 });
  });
}

// ---------- 14 thanks ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Thank you", { placeholder: "title" });
  s.addNotes("Thank you. To recap in three lines: city-relative features plus a NASA foundation model let a Madrid model travel; a Madrid first guess, an Amsterdam correction, self-teaching and neighbour smoothing gain 0.099 F1 on average and 0.073 at 25 labels per class with random labels; and every number was validated with spatial blocks, a held-out half and paired intervals, and the strongest outside challengers all failed our kill rule. We thank Hack4Dev, DARA and the University of Botswana for hosting, and the mentors for their guidance. We are happy to take questions.");
  const st = [["+0.099", "average macro F1 over baseline (0.692 vs 0.593), random labels"], ["+0.073", "at 25 labels per class"], ["0.707", "average F1 if we choose which squares to label (optional)"]];
  st.forEach((x, i) => {
    const cx = 0.6 + i * 4.1;
    card(s, cx, 2.3, 3.9, 2.2, "end" + i, C.accent1);
    txt(s, x[0], { x: cx + 0.3, y: 2.55, w: 3.3, h: 0.9, fontSize: 48, bold: true, color: C.background1, fontFace: "Cambria" });
    txt(s, x[1], { x: cx + 0.3, y: 3.55, w: 3.3, h: 0.8, fontSize: 16, color: C.background1 });
  });
  txt(s, "Team Madrid  |  University of Botswana", { x: 0.6, y: 5.2, w: 12.1, h: 0.5, fontSize: 24, bold: true, color: C.background1, fontFace: "Cambria" });
  txt(s, "With thanks to Hack4Dev, DARA, UB and our mentors. Questions?", { x: 0.6, y: 5.8, w: 12.1, h: 0.5, fontSize: 18, color: C.accent4 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written");
})();
