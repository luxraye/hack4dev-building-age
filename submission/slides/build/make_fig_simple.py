import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/home/claude/hack4dev-building-age/results/"
ns=['5','25','50','100','200']
def L(f): return json.load(open(R+f))['amsterdam']
B,F=L('R_test_baseline.json'),L('FINAL2_random_test.json')
x=np.log2([5,25,50,100,200])
plt.rcParams.update({'font.size':20})
fig,ax=plt.subplots(figsize=(11,6.6),dpi=200)
for d,lab,c,m,ls in [(B,'Organiser baseline','#666666','s','--'),(F,'Our model','#1F7A8C','o','-')]:
    ax.errorbar(x,[d[n]['mean'] for n in ns],yerr=[d[n]['std'] for n in ns],label=lab,color=c,marker=m,ls=ls,lw=3.5,ms=11,capsize=6,capthick=2.5)
for n,xx in zip(ns,x):
    dx=0.25 if n=='5' else 0; ha='left' if n=='5' else 'center'
    ax.text(xx,F[n]['mean']+(F[n]['std']+0.012 if n=='5' else 0.022),f"{F[n]['mean']:.3f}",ha='center',color='#1F7A8C',fontsize=17,fontweight='bold')
    ax.text(xx+dx,B[n]['mean']-(0.03 if n=='5' else 0.045),f"{B[n]['mean']:.3f}",ha=ha,color='#666666',fontsize=16)
ax.set_xticks(x); ax.set_xticklabels(['5','25','50','100','200'])
ax.set_xlabel("Labelled Amsterdam squares per class (log2 scale)"); ax.set_ylabel("Macro F1")
ax.axhline(0.25,color='#999999',lw=1.5,ls=':'); ax.text(x[0],0.262,'chance = 0.25',ha='left',va='bottom',fontsize=15,color='#777777')
ax.set_ylim(0.2,0.82); ax.set_yticks([0.25,0.4,0.5,0.6,0.7,0.8])
ax.grid(alpha=.3); ax.spines[['top','right']].set_visible(False); ax.legend(loc='lower right',frameon=False,fontsize=18)
fig.tight_layout(); fig.savefig("assets/f1_simple.png")
