import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/home/claude/hack4dev-building-age/results/"
ns=['5','25','50','100','200']
def L(f): return json.load(open(R+f))['amsterdam']
B,F,P=L('R_test_baseline.json'),L('FINAL2_random_test.json'),L('FINAL2_repr_test.json')
x=np.log2([5,25,50,100,200])
plt.rcParams.update({'font.size':15})
fig,ax=plt.subplots(figsize=(10,6.4),dpi=200)
for d,lab,c,m,ls,off in [(B,'Organiser baseline','#555555','s','--',-0.05),(F,'Ours, final (random support)','#0072B2','o','-',0),(P,'Ours + representative selection (optional)','#D55E00','^','-',0.05)]:
    ax.errorbar(x+off,[d[n]['mean'] for n in ns],yerr=[d[n]['std'] for n in ns],label=lab,color=c,marker=m,ls=ls,lw=2.5,ms=8,capsize=4,capthick=2)
ax.set_xticks(x); ax.set_xticklabels([f"{n}\n({v:.1f})" for n,v in zip([5,25,50,100,200],x)])
ax.set_xlabel("Labelled squares per class (log2 in brackets)"); ax.set_ylabel("Macro F1 (mean ± std, 10 trials)")
ax.axhline(0.25,color='#999999',lw=1.5,ls=':'); ax.text(np.log2(5)+0.1,0.262,'chance (4 classes) = 0.25',ha='left',va='bottom',fontsize=12,color='#666666')
ax.set_ylim(0.2,0.8); ax.set_yticks([0.25,0.3,0.4,0.5,0.6,0.7,0.8])
ax.grid(alpha=.3); ax.spines[['top','right']].set_visible(False); ax.legend(loc='lower right',bbox_to_anchor=(1,0.2),frameon=False,fontsize=13)
fig.tight_layout(); fig.savefig("assets/f1_vs_log2n_final.png")
