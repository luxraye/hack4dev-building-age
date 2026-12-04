const pptxgen = require("pptxgenjs");
const SK = "/root/.claude/skills/synced/473fa05b-9149-47bb-9d2e-d0cc6f48cdd5_8393dd8d-6bc2-4d9b-8e4d-c0cc1e0d349e/pptx";
const { applyTheme } = require(SK + "/scripts/apply_theme.js");
const A = "/home/claude/hack4dev-building-age/submission/slides/assets/";
const OUT = "/home/claude/hack4dev-building-age/submission/slides/GroupScyther_BuildingAge_Presentation.pptx";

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
pres.author = "Group Scyther, University of Botswana";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 1.0,
        fontSize: 30, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Group Scyther  |  Hack4Dev DSHP 2026  |  University of Botswana",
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

const N = require('./notes_simple.json');

// 1 title + abstract
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Madrid guesses, Amsterdam corrects", { placeholder: "title" });
  txt(s, "Dating buildings from 40 years of satellite data  |  Hack4Dev DSHP 2026, University of Botswana",
    { x: 0.6, y: 1.6, w: 12.1, h: 0.4, fontSize: 18, color: C.accent4 });
  card(s, 0.6, 2.15, 12.1, 4.0, "abstract-card", C.accent1);
  txt(s, "ABSTRACT", { x: 0.95, y: 2.3, w: 3, h: 0.3, fontSize: 14, bold: true, color: C.background1, charSpacing: 3 });
  txt(s, ABSTRACT, { x: 0.95, y: 2.7, w: 11.4, h: 3.35, fontSize: 18, color: C.background1, lineSpacingMultiple: 1.05 });
  txt(s, [{ text: "Group Scyther: ", options: { bold: true, color: C.accent4 } },
    { text: "Gift Jr Nakedi (lead), Peter Bonang, Katso John Obotsang, Unity Ndimande" }],
    { x: 0.6, y: 6.45, w: 12.1, h: 0.4, fontSize: 18, color: C.background1 });
  s.addNotes(N[1]);
}
// 2 problem
{
  const s = content("Many cities don't know how old their buildings are", N[2]);
  [["Why it matters", "Building age drives renovation planning, disaster risk and energy policy. Gaborone, like many fast-growing cities, has no complete building register."],
   ["What we have", "Free Landsat satellite images: one summer reading per year, 1984 to 2024, for every 30 m square of a city."],
   ["The task", "Learn building age in Madrid (76,000 labelled squares), then adapt to Amsterdam with only 5 to 200 labelled squares per age class."]]
  .forEach((r, i) => {
    const y = 1.6 + i * 1.75;
    card(s, 0.6, y, 12.1, 1.5, "p" + i, i === 2 ? C.accent3 : C.background2);
    txt(s, r[0], { x: 0.95, y: y + 0.2, w: 3.2, h: 1.1, fontSize: 24, bold: true, fontFace: "Cambria", color: i === 2 ? C.accent4 : C.text1, valign: "middle" });
    txt(s, r[1], { x: 4.2, y: y + 0.2, w: 8.2, h: 1.1, fontSize: 20, color: i === 2 ? C.background1 : C.text1, valign: "middle" });
  });
}
// 3 headline
{
  const s = content("The result: clearly better than the baseline", N[3]);
  [["0.593", "Organiser baseline", "average macro F1 on Amsterdam", C.accent6],
   ["0.692", "Our model", "average macro F1 on Amsterdam", C.accent1],
   ["+0.099", "Improvement", "ahead at every label budget", C.accent5]].forEach((k, i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.7, 3.9, 3.3, "k" + i);
    txt(s, k[0], { x: x + 0.3, y: 1.95, w: 3.3, h: 1.3, fontSize: 60, bold: true, fontFace: "Cambria", color: k[3] });
    txt(s, k[1], { x: x + 0.3, y: 3.4, w: 3.3, h: 0.5, fontSize: 22, bold: true });
    txt(s, k[2], { x: x + 0.3, y: 3.95, w: 3.3, h: 0.8, fontSize: 16, color: C.text2 });
  });
  txt(s, "Macro F1 averages accuracy over the 4 age classes equally (0.25 = guessing, 1.0 = perfect). Random labels, as the organisers specify; scored once on a locked half of Amsterdam.",
    { x: 0.6, y: 5.35, w: 12.1, h: 0.9, fontSize: 18, color: C.text2 });
}
// 4 how
{
  const s = content("How we got there: Madrid guesses, Amsterdam corrects", N[4]);
  [["1", "Make the data comparable", "Rank each square against its own city every year, so Madrid's sun and Amsterdam's green stop mattering. Add a NASA pretrained model (Presto) that summarises each square's 40-year history.", C.accent1],
   ["2", "Madrid makes a first guess", "A LightGBM model learns from 76,000 labelled Madrid squares and gives every Amsterdam square a first guess.", C.accent3],
   ["3", "Amsterdam corrects it", "A simple, regularised formula learns from the few Amsterdam labels how to fix Madrid's guesses. The model then learns from its own confident answers, and neighbouring squares are smoothed.", C.accent2]]
  .forEach((r, i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.9, 4.55, "h" + i, r[3]);
    txt(s, r[0], { x: x + 0.3, y: 1.8, w: 1, h: 0.7, fontSize: 40, bold: true, fontFace: "Cambria", color: C.background1 });
    txt(s, r[1], { x: x + 0.3, y: 2.6, w: 3.3, h: 0.9, fontSize: 22, bold: true, color: C.background1 });
    txt(s, r[2], { x: x + 0.3, y: 3.55, w: 3.3, h: 2.5, fontSize: 16, color: C.background1 });
  });
  txt(s, "Only the n Amsterdam labels per class are ever used. The Amsterdam step runs in seconds on a normal CPU.",
    { x: 0.6, y: 6.35, w: 12.1, h: 0.45, fontSize: 16, bold: true, color: C.text1 });
}
// 5 honest
{
  const s = content("We measured honestly", N[5]);
  [["No peeking between neighbours", "Neighbouring squares are near-twins, so we test on whole 1 km neighbourhoods the model never saw. Random splits would have flattered us by about 0.04."],
   ["A locked test half", "We tuned on one half of Amsterdam and reported on the other half, exactly once."],
   ["Fair comparisons", "Every change was tested on identical random label draws (10 each). We kept a change only if it helped clearly; most ideas failed and were dropped."]]
  .forEach((r, i) => {
    const y = 1.6 + i * 1.75;
    card(s, 0.6, y, 12.1, 1.5, "v" + i);
    circleNum(s, i + 1, 0.9, y + 0.45, 0.6, C.accent1);
    txt(s, r[0], { x: 1.8, y: y + 0.15, w: 10.6, h: 0.5, fontSize: 22, bold: true });
    txt(s, r[1], { x: 1.8, y: y + 0.65, w: 10.6, h: 0.75, fontSize: 17, color: C.text2 });
  });
}
// 6 results table
{
  const s = content("Results: ahead of the baseline at every label budget", N[6]);
  const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: H.accent3 }, align: "center", fontSize: 18 } });
  const m = (v, sd, b, col) => ({ text: [{ text: v, options: { fontSize: 22, bold: b, color: col, breakLine: true } }, { text: "± " + sd, options: { fontSize: 13, color: C.text2 } }], options: { align: "center" } });
  const lb = (t, b) => ({ text: t, options: { bold: b, fontSize: 18 } });
  const A1 = C.accent1;
  const rows = [
    [hd(""), hd("Madrid"), hd("n = 5"), hd("n = 25"), hd("n = 50"), hd("n = 100"), hd("n = 200"), hd("Avg")],
    [lb("Organiser baseline", false), m("0.593", "0.012"), m("0.545", "0.027"), m("0.598", "0.015"), m("0.602", "0.007"), m("0.609", "0.006"), m("0.609", "0.005"), { text: "0.593", options: { align: "center", fontSize: 22 } }],
    [lb("Our model", true), m("0.659", "0.015", true, A1), m("0.588", "0.038", true, A1), m("0.671", "0.019", true, A1), m("0.710", "0.011", true, A1), m("0.739", "0.008", true, A1), m("0.755", "0.005", true, A1), { text: "0.692", options: { align: "center", fontSize: 22, bold: true, color: A1 } }],
    [lb("Gain", true), ...["+0.066", "+0.043", "+0.073", "+0.108", "+0.130", "+0.146", "+0.099"].map(v => ({ text: v, options: { align: "center", fontSize: 20, bold: true, color: H.accent5, fill: { color: "E8F2EA" } } }))],
  ];
  s.addTable(rows, { x: 0.6, y: 1.6, w: 12.1, colW: [2.75, 1.35, 1.3, 1.3, 1.3, 1.35, 1.35, 1.4], rowH: [0.55, 1.0, 1.0, 0.7],
    border: { type: "solid", pt: 0.5, color: "D5DBDF" }, valign: "middle", margin: [0, 0.08, 0, 0.12] });
  txt(s, "Macro F1, mean ± std. Amsterdam: 10 random label draws per budget, locked held-out half. Madrid: 1 km neighbourhood cross-validation.",
    { x: 0.6, y: 5.05, w: 12.1, h: 0.6, fontSize: 15, color: C.text2 });
  card(s, 0.6, 5.75, 12.1, 0.9, "prize", C.background2);
  txt(s, [{ text: "Prize numbers:  ", options: { bold: true } }, { text: "average 0.692  ·  peak 0.755 (n = 200)  ·  low-data 0.671 (n = 25)" }],
    { x: 0.9, y: 5.75, w: 11.6, h: 0.9, fontSize: 20, valign: "middle" });
}
// 7 plot
{
  const s = content("More labels keep helping us; the baseline levels off", N[7]);
  s.addImage({ path: A + "f1_simple.png", x: 0.6, y: 1.45, w: 8.0, h: 4.8, objectName: "f1", altText: "Macro F1 versus labelled squares per class on a log2 scale, our model against the organiser baseline" });
  card(s, 8.9, 1.6, 3.8, 4.5, "take", C.accent3);
  txt(s, "TAKEAWAY", { x: 9.2, y: 1.85, w: 3.2, h: 0.3, fontSize: 14, bold: true, color: C.accent4, charSpacing: 3 });
  txt(s, "The baseline stops improving at about 0.61. Ours keeps learning from every extra label, so the gap grows from +0.04 to +0.15.",
    { x: 9.2, y: 2.3, w: 3.2, h: 2.6, fontSize: 19, color: C.background1 });
  txt(s, "Error bars: ± std over 10 draws. Axis starts near chance (0.25).", { x: 9.2, y: 5.0, w: 3.2, h: 0.9, fontSize: 13, color: C.accent4 });
}
// 8 worked / didn't
{
  const s = content("What worked, what didn't", N[8]);
  card(s, 0.6, 1.6, 5.95, 4.6, "w", "E8F2EA");
  txt(s, "WORKED", { x: 0.9, y: 1.8, w: 5, h: 0.4, fontSize: 18, bold: true, color: H.accent5, charSpacing: 3 });
  txt(s, [["Ranking each square within its own city", "the biggest single gain"], ["Madrid guess + Amsterdam correction", "instead of retraining"], ["Learning from its own confident answers", "+0.014"], ["Smoothing over neighbouring squares", "+0.016"], ["NASA Presto embeddings", "+0.006"]]
    .flatMap((r, i, a) => [{ text: r[0], options: { bold: true, breakLine: true } }, { text: r[1], options: { color: C.text2, fontSize: 15, breakLine: i < a.length - 1 } }]),
    { x: 0.9, y: 2.3, w: 5.4, h: 3.8, fontSize: 18, paraSpaceAfter: 4 });
  card(s, 6.75, 1.6, 5.95, 4.6, "d", "F6E9E5");
  txt(s, "DIDN'T", { x: 7.05, y: 1.8, w: 5, h: 0.4, fontSize: 18, bold: true, color: H.accent2, charSpacing: 3 });
  txt(s, [["Swapping in other models", "XGBoost, CatBoost, ExtraTrees, TabPFN"], ["Tuning model settings", "moved scores by under 0.02"], ["Predicting the exact year", "0.49, far worse"], ["Construction-date detector", "accurate, but added only 0.002"], ["Class rebalancing, ordinal models", "no gain"]]
    .flatMap((r, i, a) => [{ text: r[0], options: { bold: true, breakLine: true } }, { text: r[1], options: { color: C.text2, fontSize: 15, breakLine: i < a.length - 1 } }]),
    { x: 7.05, y: 2.3, w: 5.4, h: 3.8, fontSize: 18, paraSpaceAfter: 4 });
  txt(s, "Rule: keep a change only if it gains at least +0.005 and wins at least 8 of 10 identical draws.", { x: 0.6, y: 6.35, w: 12.1, h: 0.45, fontSize: 16, bold: true });
}
// 9 errors
{
  const s = content("Where it still goes wrong", N[9]);
  s.addImage({ path: A + "id38_prinsengracht_canal_houses_sv_pred1_true2.jpg", x: 0.6, y: 1.55, w: 6.0, h: 2.62, objectName: "sv", altText: "Street View of Prinsengracht canal houses" });
  txt(s, "Canal houses recorded as 1949 in the data; the model said pre-war, and it was right. Imagery: Google",
    { x: 0.6, y: 4.25, w: 6.0, h: 0.7, fontSize: 14, color: C.text2 });
  [["Mostly one era off", "Mistakes land in the neighbouring era, where a square's label is itself an average of mixed buildings."],
   ["Non-homes confuse it", "11 of the 15 worst errors were warehouses, schools or tank farms."],
   ["Before 1984 is hard", "The satellite record starts in 1984, so the two oldest eras show no construction event."]]
  .forEach((r, i) => {
    const y = 1.55 + i * 1.6;
    card(s, 6.9, y, 5.8, 1.4, "e" + i);
    txt(s, r[0], { x: 7.15, y: y + 0.12, w: 5.3, h: 0.45, fontSize: 20, bold: true });
    txt(s, r[1], { x: 7.15, y: y + 0.6, w: 5.3, h: 0.75, fontSize: 15, color: C.text2 });
  });
}
// 10 limits + thanks
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Limitations, next steps, thank you", { placeholder: "title" });
  txt(s, "LIMITATIONS", { x: 0.6, y: 1.9, w: 5.8, h: 0.35, fontSize: 16, bold: true, color: C.accent4, charSpacing: 3 });
  txt(s, [["Scores are from our own held-out split; the organisers' test sets decide", ""], ["Uses unlabelled Amsterdam imagery; a labels-only fallback is about 0.05 lower", ""], ["No construction signal before 1984; labels are noisy near era boundaries", ""]]
    .map((r, i, a) => ({ text: r[0], options: { bullet: true, breakLine: i < a.length - 1 } })),
    { x: 0.6, y: 2.35, w: 5.9, h: 2.6, fontSize: 17, color: C.background1, paraSpaceAfter: 8 });
  txt(s, "NEXT STEPS", { x: 6.9, y: 1.9, w: 5.8, h: 0.35, fontSize: 16, bold: true, color: C.accent4, charSpacing: 3 });
  txt(s, [["Mask industrial land use before predicting", ""], ["Choose which squares to survey: 0.707 vs 0.692", ""], ["A Gaborone pilot with a small field survey", ""]]
    .map((r, i, a) => ({ text: r[0], options: { bullet: true, breakLine: i < a.length - 1 } })),
    { x: 6.9, y: 2.35, w: 5.8, h: 2.6, fontSize: 17, color: C.background1, paraSpaceAfter: 8 });
  card(s, 0.6, 5.3, 12.1, 1.5, "thx", C.accent1);
  txt(s, "Thank you. Questions welcome.", { x: 0.95, y: 5.45, w: 11.4, h: 0.6, fontSize: 28, bold: true, fontFace: "Cambria", color: C.background1 });
  txt(s, "Group Scyther, University of Botswana  ·  with thanks to Hack4Dev, DARA, UB and our mentors  ·  full technical appendix available",
    { x: 0.95, y: 6.1, w: 11.4, h: 0.5, fontSize: 15, color: C.background1 });
  s.addNotes(N[10]);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written");
})();
