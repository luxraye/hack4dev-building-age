import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D={"random_3x3":[0.6283,0.6289,0.6224,0.6288,0.6254,0.6232,0.6236,0.6251,0.6282],"spatial_3x3":[0.6031,0.5826,0.5829,0.6057,0.5856,0.5815,0.6033,0.5856,0.5813],
"random_10x1":[0.6258,0.6341,0.6419,0.6386,0.6297,0.6434,0.6283,0.628,0.6286,0.626],"spatial_10x1":[0.5924,0.6117,0.5965,0.5789,0.6331,0.6204,0.6108,0.5855,0.5756,0.5479],
"random_5x5":[0.6292,0.6386,0.6328,0.631,0.6259,0.6273,0.6342,0.6319,0.6302,0.623,0.6242,0.6336,0.6283,0.6358,0.6274,0.6294,0.6284,0.6266,0.6339,0.6307,0.6335,0.6293,0.6331,0.6314,0.6271],
"spatial_5x5":[0.5849,0.5913,0.58,0.6077,0.6082,0.5841,0.5895,0.5762,0.6072,0.6104,0.587,0.591,0.5753,0.6033,0.6113,0.5853,0.5949,0.5793,0.601,0.6116,0.5855,0.5928,0.5761,0.6058,0.6124],
"random_10x2":[0.6258,0.6341,0.6419,0.6386,0.6297,0.6434,0.6283,0.628,0.6286,0.626,0.628,0.6332,0.6384,0.6323,0.6351,0.6317,0.634,0.6315,0.6329,0.6182],
"spatial_10x2":[0.5924,0.6117,0.5965,0.5789,0.6331,0.6204,0.6108,0.5855,0.5756,0.5479,0.5822,0.614,0.6142,0.5797,0.6287,0.6089,0.6043,0.5821,0.5776,0.5513]}
WALL={"random_3x3":409,"spatial_3x3":344,"random_10x1":540,"spatial_10x1":553,"random_5x5":1172,"spatial_5x5":1152,"random_10x2":1055,"spatial_10x2":1068}
for k in("random","spatial"):
    D[k+"_5x1"]=D[k+"_5x5"][:5]; D[k+"_3x1"]=D[k+"_3x3"][:3]
json.dump(D,open("cv_fits.json","w"))
cfgs=[(3,1),(3,3),(5,1),(5,5),(10,1),(10,2)]
rows=[];S={}
for k in("random","spatial"):
    for f,r in cfgs:
        v=np.array(D[f"{k}_{f}x{r}"]);S[(k,f,r)]=(v.mean(),v.std(ddof=1),v.std(ddof=1)/np.sqrt(len(v)),len(v))
fig,ax=plt.subplots(figsize=(9,5.8));x=np.arange(len(cfgs));
for k,c,o in(("random","#1f77b4",-.1),("spatial","#d95f02",.1)):
    m=[S[(k,f,r)][0] for f,r in cfgs];sd=[S[(k,f,r)][1] for f,r in cfgs];se=[S[(k,f,r)][2] for f,r in cfgs]
    ax.errorbar(x+o,m,yerr=sd,fmt="none",ecolor=c,alpha=.45,capsize=6,lw=1.5,label=f"{k}: ±1 SD across fits")
    ax.errorbar(x+o,m,yerr=se,fmt="o",color=c,capsize=3,lw=2.5,label=f"{k}: mean ± SE (SD/√fits)")
ax.set_xticks(x);ax.set_xticklabels([f"{f} folds × {r}\n({S[('random',f,r)][3]} fits)" for f,r in cfgs]);ax.set_ylabel("Macro F1 (Madrid CV)");ax.set_title("Madrid RF CV score vs number of folds and repeats")
ax.grid(axis="y",alpha=.3);ax.legend(fontsize=8,loc="lower center",ncol=2,bbox_to_anchor=(0.5,-0.28));plt.tight_layout();plt.savefig("cv_folds_repeats.png",dpi=150)
t="| Config | Random mean ± SD | SE | Spatial mean ± SD | SE | Gap | Wall random / spatial |\n|---|---|---|---|---|---|---|\n"
for f,r in cfgs:
    a=S[("random",f,r)];b=S[("spatial",f,r)];w=[WALL.get(f"{k}_{f}x{r}") for k in("random","spatial")]
    ws=" / ".join(f"{int(z)} s" if z else "(subset of {}x{} run)".format(f,{3:3,5:5}[f]) for z in w) if w[0] else "(first repeat of %dx%d run)"%(f,{3:3,5:5}[f])
    t+=f"| {f}×{r} ({a[3]} fits) | {a[0]:.4f} ± {a[1]:.4f} | {a[2]:.4f} | {b[0]:.4f} ± {b[1]:.4f} | {b[2]:.4f} | {a[0]-b[0]:+.4f} | {ws} |\n"
print(t);open("table.md","w").write(t)
