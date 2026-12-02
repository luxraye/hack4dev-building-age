"""F1 vs log2(n) for the NYC third-city test, from results/NYC_*.json (run locally)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = 'results'
L = lambda k: json.load(open(f'{R}/NYC_{k}.json'))
fig, ax = plt.subplots(figsize=(7, 4.5))
for k, lab, c, m in (('baseline', 'Organiser-style baseline (prototype)', '#8a8a8a', 's'),
                     ('ours_random', 'Ours, random labels', '#2563eb', 'o'),
                     ('ours_repr', 'Ours, representative labels (4n)', '#ea580c', '^')):
    d = L(k)['nyc']; n = np.array([int(x) for x in d]); mu = np.array([d[x]['mean'] for x in d]); sd = np.array([d[x]['std'] for x in d])
    ax.plot(np.log2(n), mu, marker=m, color=c, label=lab, lw=2); ax.fill_between(np.log2(n), mu - sd, mu + sd, color=c, alpha=0.15)
ax.axhline(L('zeroshot')['f1'], color='#8a8a8a', ls=':', lw=1.2, label='Zero-shot (frozen Madrid model)')
ax.axhline(L('ceiling')['mean'], color='#111111', ls='--', lw=1.2, label='Supervised NYC ceiling (all labels, block CV)')
ax.set_xticks(np.log2([5, 25, 50, 100, 200])); ax.set_xticklabels(['5', '25', '50', '100', '200'])
ax.set_xlabel('Labelled NYC pixels per class, n (log2 scale)'); ax.set_ylabel('Macro F1 on unlabelled NYC pixels')
ax.set_title('Third-city test: New York City (Brooklyn/Queens/Lower Manhattan), 10 trials ±1 sd', fontsize=10)
ax.set_ylim(0.1, 0.62); ax.grid(alpha=0.3); ax.spines[['top', 'right']].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig('X/nyc_f1_vs_log2n.png', dpi=150)
