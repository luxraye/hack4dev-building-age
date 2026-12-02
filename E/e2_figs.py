
import sys, json
sys.path.insert(0,'/home/participant-f1/.h4d')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix
from scipy.stats import spearmanr
from common import load_city
OUT = '/home/participant-f1/.h4d/E/'; FIG = OUT + 'figs/'
plt.rcParams.update({'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 15, 'figure.dpi': 150, 'savefig.dpi': 150, 'savefig.bbox': 'tight'})
OI = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'verm': '#D55E00', 'sky': '#56B4E9', 'pink': '#CC79A7', 'grey': '#7f7f7f', 'yellow': '#F0E442'}
CL = [1, 2, 3, 4]
d = np.load(OUT + 'e1.npz', allow_pickle=True)
mm, _, _ = load_city('Madrid'); am, _, _ = load_city('Amsterdam')
ym, ya = mm.age_class.values, am.age_class.values
oof, boof = d['oof'], d['boof']
tq, tp, tb, tt = d['tq'], d['tp'], d['tb'], d['tt']
R = {}
def pcf1(y, p): return f1_score(y, p, average=None, labels=CL)
f_mad, b_mad = pcf1(ym, oof), pcf1(ym, boof)
f_ams, b_ams = pcf1(ya[tq], tp), pcf1(ya[tq], tb)
R['perclass_f1'] = dict(madrid_final=f_mad.round(3).tolist(), madrid_base=b_mad.round(3).tolist(), ams25_final=f_ams.round(3).tolist(), ams25_base=b_ams.round(3).tolist())
R['macro_pooled'] = dict(madrid_final=float(f_mad.mean()), madrid_base=float(b_mad.mean()), ams_final=float(f_ams.mean()), ams_base=float(b_ams.mean()))
lab = ['1 oldest', '2', '3', '4 newest']
# (a) confusion matrices
fig, ax = plt.subplots(1, 2, figsize=(13, 5.8))
for a, (t, y, p) in zip(ax, [('Madrid (spatial-block CV, out-of-fold)', ym, oof), ('Amsterdam (25 labels/class, pooled 10 trials)', ya[tq], tp)]):
    cm = confusion_matrix(y, p, labels=CL, normalize='true')
    im = a.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): a.text(j, i, '%.2f' % cm[i, j], ha='center', va='center', fontsize=16, color='white' if cm[i, j] > 0.5 else 'black')
    a.set_xticks(range(4)); a.set_yticks(range(4)); a.set_xticklabels(CL); a.set_yticklabels(CL)
    a.set_xlabel('Predicted age class'); a.set_ylabel('True age class'); a.set_title(t, fontsize=14)
    R['cm_' + t.split()[0]] = cm.round(3).tolist()
fig.suptitle('Row-normalised confusion matrices: errors are mostly to the adjacent class', fontsize=18)
fig.savefig(FIG + 'a_confusion.png'); plt.close(fig)
# (b) per-class F1
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for a, t, b, f in [(ax[0], 'Madrid (CV)', b_mad, f_mad), (ax[1], 'Amsterdam (n=25)', b_ams, f_ams)]:
    x = np.arange(4)
    a.bar(x - 0.2, b, 0.4, color=OI['grey'], label='Organiser baseline'); a.bar(x + 0.2, f, 0.4, color=OI['blue'], label='Final model')
    for xi, v in zip(x - 0.2, b): a.text(xi, v + 0.01, '%.2f' % v, ha='center', fontsize=12)
    for xi, v in zip(x + 0.2, f): a.text(xi, v + 0.01, '%.2f' % v, ha='center', fontsize=12)
    a.set_xticks(x); a.set_xticklabels(lab); a.set_xlabel('Age class'); a.set_title(t); a.set_ylim(0, 1)
ax[0].set_ylabel('F1'); ax[0].legend(loc='lower left', fontsize=12)
fig.suptitle('Per-class F1: baseline vs final model', fontsize=18); fig.savefig(FIG + 'b_perclass_f1.png'); plt.close(fig)
# (c) boundary distance
BM, BA = [1960, 1984, 2004], [1945, 1984, 2004]
def bdist(yr, B): return np.min(np.abs(yr[:, None] - np.array(B)[None]), 1)
em = (oof != ym); dm = bdist(mm.weighted_mean_year.values, BM)
ea_all = (tp != ya[tq]); da = bdist(am.weighted_mean_year.values[tq], BA)
edges = [0, 5, 10, 15, 20, 25, 100]; bl = ['0-5', '5-10', '10-15', '15-20', '20-25', '25+']
def binrate(dist, err):
    r, n = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (dist >= lo) & (dist < hi); r.append(err[s].mean() if s.sum() else np.nan); n.append(int(s.sum()))
    return np.array(r), n
rm, nm = binrate(dm, em); ra, na = binrate(da, ea_all)
fig, a = plt.subplots(figsize=(10, 5.5)); x = np.arange(6)
a.bar(x - 0.2, rm, 0.4, color=OI['orange'], label='Madrid'); a.bar(x + 0.2, ra, 0.4, color=OI['blue'], label='Amsterdam n=25')
for xi, v in zip(x - 0.2, rm): a.text(xi, v + 0.01, '%.2f' % v, ha='center', fontsize=11)
for xi, v in zip(x + 0.2, ra): a.text(xi, v + 0.01, '%.2f' % v, ha='center', fontsize=11)
a.set_xticks(x); a.set_xticklabels(bl); a.set_xlabel('Distance of weighted_mean_year to nearest class boundary (years)'); a.set_ylabel('Error rate'); a.legend(fontsize=13)
a.set_title('Errors concentrate near class boundaries'); fig.savefig(FIG + 'c_error_vs_boundary.png'); plt.close(fig)
R['boundary'] = dict(madrid_rate=np.round(rm, 3).tolist(), madrid_n=nm, ams_rate=np.round(ra, 3).tolist(), ams_n=na,
    madrid_err_within5=float(em[dm < 5].sum() / em.sum()), madrid_pix_within5=float((dm < 5).mean()),
    madrid_err_within10=float(em[dm < 10].sum() / em.sum()), madrid_pix_within10=float((dm < 10).mean()),
    ams_err_within5=float(ea_all[da < 5].sum() / ea_all.sum()), ams_pix_within5=float((da < 5).mean()),
    ams_err_within10=float(ea_all[da < 10].sum() / ea_all.sum()), ams_pix_within10=float((da < 10).mean()))
# (d) coverage
def covplot(a, cov, err, title, c):
    qs = np.quantile(cov, np.linspace(0, 1, 7)); qs[-1] += 1e-9; idx = np.digitize(cov, qs[1:-1])
    r = [err[idx == k].mean() for k in range(6)]; lb = ['%.2f-%.2f' % (qs[k], qs[k + 1]) for k in range(6)]
    a.bar(range(6), r, color=c); a.set_xticks(range(6)); a.set_xticklabels(lb, rotation=35, ha='right', fontsize=11); a.set_title(title); a.set_xlabel('Building coverage (sextiles)')
    return np.round(r, 3).tolist(), float(spearmanr(cov, err)[0])
fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
r1, s1 = covplot(ax[0], mm.coverage.values, em, 'Madrid', OI['orange']); r2, s2 = covplot(ax[1], am.coverage.values[tq], ea_all, 'Amsterdam n=25', OI['blue'])
ax[0].set_ylabel('Error rate'); fig.suptitle('Error rate vs building coverage', fontsize=18); fig.savefig(FIG + 'd_error_vs_coverage.png'); plt.close(fig)
R['coverage'] = dict(madrid_rate=r1, madrid_spearman=s1, ams_rate=r2, ams_spearman=s2)
# (e) maps (Madrid OOF; Amsterdam trial 0)
fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
for a, t, X, Y, ok in [(ax[0], 'Madrid (out-of-fold)', mm.pixel_x.values, mm.pixel_y.values, ~em)]:
    a.scatter(X[ok], Y[ok], s=1, c='#bdbdbd', marker='s', linewidths=0); a.scatter(X[~ok], Y[~ok], s=1.5, c=OI['verm'], marker='s', linewidths=0)
    a.set_title(t + ': %.0f%% wrong' % (100 * em.mean()))
s0 = tt == 0; q0 = tq[s0]; e0 = tp[s0] != ya[q0]
a = ax[1]; X, Y = am.pixel_x.values[q0], am.pixel_y.values[q0]
a.scatter(X[~e0], Y[~e0], s=2, c='#bdbdbd', marker='s', linewidths=0); a.scatter(X[e0], Y[e0], s=3, c=OI['verm'], marker='s', linewidths=0)
a.set_title('Amsterdam n=25, trial 0 (test half): %.0f%% wrong' % (100 * e0.mean()))
for a in ax: a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.invert_yaxis()
fig.suptitle('Where the model is wrong (red) vs right (grey)', fontsize=18); fig.savefig(FIG + 'e_error_maps.png'); plt.close(fig)
# (f) F1 vs log2 samples
F = json.load(open('/home/participant-f1/.h4d/results/F_ABC_test.json'))['amsterdam']; B = json.load(open('/home/participant-f1/.h4d/results/00_organiser_baseline.json'))['amsterdam']
ns = [5, 25, 50, 100, 200]
fig, a = plt.subplots(figsize=(9.5, 6))
for D, c, l, m in [(B, OI['grey'], 'Organiser baseline (prototype)', 's'), (F, OI['blue'], 'Final model', 'o')]:
    a.errorbar(np.log2(ns), [D[str(n)]['mean'] for n in ns], yerr=[D[str(n)]['std'] for n in ns], color=c, marker=m, ms=9, lw=2.5, capsize=5, label=l)
a.set_xticks(np.log2(ns)); a.set_xticklabels(['%d\n(log2=%.1f)' % (n, np.log2(n)) for n in ns], fontsize=12)
a.set_xlabel('Labelled samples per class in Amsterdam (log2 scale)'); a.set_ylabel('Macro F1 (mean +/- std, 10 trials)'); a.grid(alpha=0.3); a.legend(fontsize=13, loc='lower right')
a.set_title('Amsterdam few-shot transfer: F1 vs number of labelled samples'); fig.savefig(FIG + 'f_f1_vs_samples.png'); plt.close(fig)
R['f1_vs_n'] = {n: dict(final=[F[str(n)]['mean'], F[str(n)]['std']], base=[B[str(n)]['mean'], B[str(n)]['std']]) for n in ns}
# (g) importance
g, nm_, fam = d['gain'], d['names'], d['fam']; o = np.argsort(-g)[:15]
fc = {'A_rank': OI['blue'], 'A_raw': OI['sky'], 'B_change': OI['orange'], 'C_presto': OI['green']}
fig, a = plt.subplots(figsize=(11, 7))
a.barh(range(15)[::-1], g[o] / g.sum() * 100, color=[fc[f] for f in fam[o]])
a.set_yticks(range(15)[::-1]); a.set_yticklabels([str(nm_[i]) for i in o], fontsize=13)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=v, label=k) for k, v in fc.items()], fontsize=13, loc='lower right')
a.set_xlabel('Share of total gain (%)'); a.set_title('Madrid LightGBM: top-15 features by gain')
fig.savefig(FIG + 'g_feature_importance.png'); plt.close(fig)
R['importance'] = dict(top15=[(str(nm_[i]), fam[i], round(float(g[i] / g.sum() * 100), 2)) for i in o],
    family_share={k: round(float(g[fam == k].sum() / g.sum() * 100), 1) for k in fc}, family_nfeat={k: int((fam == k).sum()) for k in fc},
    top15_family_count={k: int((fam[o] == k).sum()) for k in fc})
# class-2 Amsterdam diagnosis
yt = ya[tq]; yr = am.weighted_mean_year.values[tq]; cv_ = am.coverage.values[tq]; blk = am.block.values[tq]
c2 = yt == 2; e2 = c2 & (tp != 2)
R['class2'] = dict(n_pred_obs=int(c2.sum()), recall=float(1 - e2.sum() / c2.sum()), pred_as_1=float((tp[c2] == 1).mean()), pred_as_3=float((tp[c2] == 3).mean()), pred_as_4=float((tp[c2] == 4).mean()),
    precision2=float((yt[tp == 2] == 2).mean()), f1_2=float(f_ams[1]))
dist45 = np.abs(yr - 1945)
for w in (5, 10): R['class2']['pix_within%d_of_1945' % w] = float((dist45[c2] < w).mean()); R['class2']['err_within%d_of_1945' % w] = float((dist45[e2] < w).mean())
e21 = c2 & (tp == 1); R['class2']['asclass1_err_within5'] = float((dist45[e21] < 5).mean()); R['class2']['asclass1_err_within10'] = float((dist45[e21] < 10).mean())
R['class2']['err_rate_by_dist_1945'] = {('%d-%d' % (lo, hi)): round(float((tp[c2 & (dist45 >= lo) & (dist45 < hi)] != 2).mean()), 3) for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 40)] if (c2 & (dist45 >= lo) & (dist45 < hi)).sum()}
R['class2']['err_rate_by_dist_1945_n'] = {('%d-%d' % (lo, hi)): int((c2 & (dist45 >= lo) & (dist45 < hi)).sum()) for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 40)]}
R['class2']['year_median_correct_vs_err'] = [float(np.median(yr[c2 & ~e2])), float(np.median(yr[e2]))]
R['class2']['coverage_median_correct_vs_err'] = [float(np.median(cv_[c2 & ~e2])), float(np.median(cv_[e2]))]
R['class2']['coverage_spearman_with_error'] = float(spearmanr(cv_[c2], e2[c2])[0])
lo_c = cv_[c2] < np.quantile(cv_[c2], 1 / 3); hi_c = cv_[c2] > np.quantile(cv_[c2], 2 / 3)
R['class2']['err_low_cov_tercile'] = float(e2[c2][lo_c].mean()); R['class2']['err_high_cov_tercile'] = float(e2[c2][hi_c].mean())
# spatial clustering (per block, pooled over trials)
df = pd.DataFrame(dict(blk=blk, err=(tp != yt), c2=c2, e2=e2))
bs = df.groupby('blk').agg(n=('err', 'size'), er=('err', 'mean'), n2=('c2', 'sum'), e2=('e2', 'sum')); bs = bs[bs.n >= 20]
tot = df.err.sum(); hb = bs.index[bs.er > 0.5]
R['cluster_all'] = dict(n_blocks=int(len(bs)), blocks_gt50=int(len(hb)), frac_errors_in_gt50_blocks=float(df[df.blk.isin(hb)].err.sum() / tot), frac_pixels_in_gt50_blocks=float(df.blk.isin(hb).mean()), overall_err=float(df.err.mean()))
b2 = bs[bs.n2 >= 10].copy(); b2['r2'] = b2.e2 / b2.n2; hb2 = b2.index[b2.r2 > 0.5]
R['cluster_class2'] = dict(n_blocks=int(len(b2)), blocks_gt50=int(len(hb2)), frac_c2_errors_in_gt50_blocks=float(df[df.blk.isin(hb2)].e2.sum() / df.e2.sum()), frac_c2_pixels_in_gt50_blocks=float(df[df.blk.isin(hb2)].c2.sum() / df.c2.sum()))
# same for Madrid
dfm = pd.DataFrame(dict(blk=mm.block.values, err=em)); bm = dfm.groupby('blk').agg(n=('err', 'size'), er=('err', 'mean')); bm = bm[bm.n >= 20]; hm = bm.index[bm.er > 0.5]
R['cluster_madrid'] = dict(n_blocks=int(len(bm)), blocks_gt50=int(len(hm)), frac_errors_in_gt50_blocks=float(dfm[dfm.blk.isin(hm)].err.sum() / dfm.err.sum()), frac_pixels_in_gt50_blocks=float(dfm.blk.isin(hm).mean()))
# class-2 map
fig, a = plt.subplots(figsize=(7.5, 7)); X, Y = am.pixel_x.values[q0], am.pixel_y.values[q0]; c0 = ya[q0] == 2; p0 = tp[s0]
a.scatter(X[~c0], Y[~c0], s=1.5, c='#e0e0e0', marker='s', linewidths=0)
a.scatter(X[c0 & (p0 == 2)], Y[c0 & (p0 == 2)], s=3, c=OI['green'], marker='s', linewidths=0, label='class 2 correct')
a.scatter(X[c0 & (p0 != 2)], Y[c0 & (p0 != 2)], s=3, c=OI['verm'], marker='s', linewidths=0, label='class 2 wrong')
a.legend(markerscale=5, fontsize=12); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.invert_yaxis(); a.set_title('Amsterdam class 2 (1945-84), trial 0')
fig.savefig(FIG + 'h_class2_map.png'); plt.close(fig)
json.dump(R, open(OUT + 'e2_results.json', 'w'), indent=1, default=float)
print(json.dumps(R, default=float)[:100], 'DONE')
