"""Draw the comparison figures and write scores.csv. Usage: python plot.py REPO_FOLDER runs.npz"""
import sys; from os.path import dirname, realpath; HERE = dirname(realpath(__file__)); sys.path.insert(0, HERE)
import analyze as A, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'text.color': '#191919',
    'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'lines.solid_capstyle': 'round', 'savefig.dpi': 170})
BLUE, ORANGE, AQUA, PINK, BROWN, INK, MUTE = '#257de0', '#f47230', '#00b894', '#e24d8b', '#8a5a00', '#191919', '#666666'; P, S, V, Y, TE = A.P, A.S, A.V, A.Y, A.TE; grid = np.linspace(0, 1, 201); y = Y[TE]
NAME = {'original': 'Original network', 'class_weights': 'Class-weight fix', 'initial_weights': 'Initial-weight fix', 'both': 'Both weight fixes', 'dropout': 'Dropout fix',
        'carry': 'No repeats, heads read every node', 'skip': 'No repeats, heads read each pathway once',
        'signed_copy': 'Forced deletion and amplification signs',
        'levels': 'Activity levels', 'levels_bias': 'Activity levels, with biases', 'no_bias': 'No biases',
        'single_head': 'Single head (main, loss weight 631)', 'single_head_low': 'Single head, loss weight 63', 'single_head_high': 'Single head, loss weight 6,310',
        'single_first': 'Single head, reads each pathway once', 'single_skip': 'Single head, no repeats',
        'longest': 'Longest route (main)', 'longest_bottom': 'Longest route, loss weights 2–325,000', 'longest_top': 'Longest route, loss weights 0.002–400'}
NAME = {c: n for c, n in NAME.items() if c in P}
def roc(p):
    f, t, _ = roc_curve(y, p, drop_intermediate=False); return np.array([t[f <= g + 1e-9].max() for g in grid])
def pr(p):
    a, b, _ = precision_recall_curve(y, p); return np.array([a[b >= g - 1e-9].max() for g in grid])
C = {c: (np.stack([roc(q.mean(0)[TE]) for q in P[c]]), np.stack([pr(q.mean(0)[TE]) for q in P[c]])) for c in NAME}
def curve(ax, c, k, color, label=None, seeds=True, lw=2, z=3):
    if seeds:
        for s in C[c][k]: ax.plot(grid, s, color=color, lw=.6, alpha=.22, zorder=2)
    ax.plot(grid, C[c][k].mean(0), color=color, lw=lw, label=label, zorder=z)
def frame(ax, k, labels=True):
    ax.set(xlim=(-.01, 1.01), ylim=(0, 1.02), aspect='equal'); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
    if k == 0: ax.plot([0, 1], [0, 1], color=MUTE, lw=1.2, dashes=(5, 3), zorder=1)
    else: ax.axhline(y.mean(), color=MUTE, lw=1.2, dashes=(5, 3), zorder=1)
    if labels: ax.set_xlabel(['False positive rate', 'Recall'][k]); ax.set_ylabel(['True positive rate', 'Precision'][k])
def head(fig, title, sub, top): fig.text(.02, top, title, size=14, weight='bold', va='top'); fig.text(.02, top - .32 / fig.get_figheight(), sub, size=10, color=MUTE, va='top', linespacing=1.35)
# 1. ROC and precision-recall: original vs longest route
fig, ax = plt.subplots(1, 2, figsize=(10, 6)); fig.subplots_adjust(left=.07, right=.98, bottom=.09, top=.8, wspace=.2)
for k in (0, 1):
    for c, col in (('original', BLUE), ('longest', ORANGE)): curve(ax[k], c, k, col, '%s: %s %.3f' % (NAME[c].replace(' (main)', ''), ['AUC', 'AUPRC'][k], S[c][:, k].mean()))
    frame(ax[k], k); ax[k].set_title(['ROC curve', 'Precision-recall curve'][k]); ax[k].legend(loc='lower right' if k == 0 else 'lower left', frameon=True, facecolor='white', edgecolor='none', framealpha=1, bbox_to_anchor=None if k == 0 else (0, .36))
ax[0].text(.6, .55, 'Random guessing', color=MUTE, size=9, rotation=45, ha='center', va='center'); ax[1].text(.01, y.mean() - .02, 'Random guessing (%.2f)' % y.mean(), color=MUTE, size=9, va='top')
head(fig, 'Original vs longest-route network', 'Thick lines: average of 20 trainings. Thin lines: each training (random seed). 102 test samples, 34 metastatic.', .97); fig.savefig(HERE + '/1_roc_and_precision_recall.png'); plt.close()
# 2. every seed's scores
order = list(NAME); col = lambda c, other='#8a8a8a': BLUE if c == 'original' else ORANGE if c.startswith('longest') else AQUA if c.startswith('single') else PINK if c in ('carry', 'skip') else BROWN if c.startswith(('signed', 'levels', 'no_bias')) else other
low = lambda D, k: min(D[c][:, k].min() for c in order if c != 'longest_top') - .006
cells = [('Test AUC', S, 0, (low(S, 0), .97)), ('Validation AUC', V, 0, (low(V, 0), .97)), ('Test AUPRC', S, 1, (low(S, 1), .94)), ('Test accuracy', S, 2, (low(S, 2), .92))]
fig, ax = plt.subplots(1, 4, figsize=(13, 10.2), sharey=True); fig.subplots_adjust(left=.225, right=.985, bottom=.05, top=.85, wspace=.08); r = np.random.RandomState(0)
for a, (t, D, k, l) in zip(ax, cells):
    a.axvline(D['original'][:, k].mean(), color=MUTE, lw=1.5, dashes=(4, 2.7), zorder=1); a.set(xlim=l, title=t); a.grid(axis='y', visible=False); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for i, c in enumerate(order):
        v = D[c][:, k]
        if c == 'longest_top': a.text(l[0] + .02 * (l[1] - l[0]), i, '← off the scale: average %.2f' % v.mean(), va='center', size=9, color=MUTE, bbox=dict(fc='white', ec='none', pad=.8)); continue
        assert l[0] < v.min() and v.max() < l[1], (t, c, v.min(), v.max())
        a.scatter(v, i + r.uniform(-.2, .2, len(v)), s=22, color=col(c), alpha=.45, lw=0, zorder=2); a.scatter(v.mean(), i, s=75, color=col(c), edgecolor='white', lw=2, zorder=4); a.text(v.mean(), i - .3, '%.3f' % v.mean(), ha='center', va='bottom', size=9, zorder=5, bbox=dict(fc='white', ec='none', pad=.8))
ax[0].set_yticks(range(len(order)), [NAME[c] for c in order], color=INK); ax[0].set_ylim(len(order) - .5, -.75)
head(fig, 'Scores of every training', 'Small dots: one training each (20 per setup). Large dots: their average. Dashed line: the original network’s average. Test and validation have 102 samples each.\nThe heads\u2019 loss weights rise with depth: 2 to 400 in the original network and the main longest-route version.', .97); fig.savefig(HERE + '/2_scores_by_seed.png'); plt.close()
# 3 and 4. ROC and precision-recall curves of each setup, against the original
panels = [c for c in NAME if c not in ('original', 'longest_top', 'single_head_low', 'single_head_high')]; cols = 4; rows = -(-len(panels) // cols); high = 3.3 * rows + 1.3
for k in (0, 1):
    fig, ax = plt.subplots(rows, cols, figsize=(3.1 * cols + .7, high), sharex=True, sharey=True); fig.subplots_adjust(left=.7 / (3.1 * cols + .7), right=.985, bottom=.55 / high, top=1 - 1.27 / high, wspace=.1, hspace=.2)
    for a in ax.flat[len(panels):]: a.axis('off')
    for a, c in zip(ax.flat, panels):
        curve(a, 'original', k, BLUE, seeds=False, lw=1.6, z=4); curve(a, c, k, col(c, '#4a4a4a')); frame(a, k, False); a.set_title(NAME[c].replace(' (main, loss weight 631)', ' (main)').replace(', ', ',\n'), size=10)
        a.text(*[(.98, .06), (.03, .06)][k], '%s %.3f\noriginal %.3f' % (['AUC', 'AUPRC'][k], S[c][:, k].mean(), S['original'][:, k].mean()), ha=['right', 'left'][k], size=9, bbox=dict(fc='white', ec='none', pad=2))
    fig.supxlabel(['False positive rate', 'Recall'][k], size=10, color=MUTE); fig.supylabel(['True positive rate', 'Precision'][k], size=10, color=MUTE)
    head(fig, ['ROC', 'Precision-recall'][k] + ' curves: each setup against the original', 'Blue line in every panel: the original network\u2019s average. Other thick line: that setup\u2019s average; thin lines: its 20 trainings.\nDashed line: random guessing%s. 102 test samples, 34 metastatic.' % ['', ' (precision %.2f)' % y.mean()][k], .98)
    fig.savefig(HERE + ['/3_roc_all_setups.png', '/4_precision_recall_all_setups.png'][k]); plt.close()
# 5. AUC of each head
fig, ax = plt.subplots(figsize=(9, 5)); fig.subplots_adjust(left=.085, right=.97, bottom=.12, top=.8)
for c, cc, mk, n in (('original', BLUE, 'o', 'Original network'), ('longest', ORANGE, 'o', 'Longest route (main)'), ('longest_bottom', ORANGE, 's', 'Longest route, loss weights 2–325,000')):
    h = np.array([[A.auc(y, q[k][TE]) for k in range(q.shape[0])] for q in P[c]]); x = np.arange(h.shape[1]); ax.fill_between(x, h.min(0), h.max(0), color=cc, alpha=.1, lw=0); ax.plot(x, h.mean(0), color=cc, lw=2, marker=mk, ms=7, mec='white', mew=1.5, ls='-' if mk == 'o' else (0, (4, 2)), label=n)
ax.set_xticks(range(13), ['genes'] + ['h%d' % i for i in range(1, 13)]); ax.set(xlabel='Layer the head reads (h5 is the top of the original network, h12 of the longest-route network)', ylabel='Test AUC of that head alone', ylim=(.86, .97)); ax.grid(axis='x', visible=False); ax.legend(frameon=False, loc='lower left')
head(fig, 'Score of each output head by depth', 'Average of 20 trainings; shading: lowest to highest. P-NET’s prediction is the plain average of its heads.', .97); fig.savefig(HERE + '/5_auc_by_head.png'); plt.close()
# 6. what the single head uses: each layer's share of the metastatic vs primary gap in the score before the sigmoid
if 'single_head' in P:
    Lc = np.stack([A.Z['layers_single_head/%d' % i][:, TE] for i in range(len(P['single_head']))]); gap = Lc[:, :, y == 1].mean(2) - Lc[:, :, y == 0].mean(2); share = 100 * gap / gap.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 4.8)); fig.subplots_adjust(left=.09, right=.97, bottom=.13, top=.76); ax.bar(range(6), share.mean(0), width=.3, color=AQUA); r = np.random.RandomState(0)
    for k in range(6): ax.scatter(k + .27 + r.uniform(-.05, .05, len(share)), share[:, k], s=14, color=MUTE, alpha=.45, lw=0); ax.text(k, share[:, k].mean() + .5, '%.0f%%' % share[:, k].mean(), ha='center', va='bottom')
    ax.set_xticks(range(6), ['genes'] + ['h%d%s' % (i, ' (top)' if i == 5 else '') for i in range(1, 6)]); ax.set(xlabel='Layer', ylabel='Share of the gap (%)', ylim=(0, 30)); ax.grid(axis='x', visible=False)
    head(fig, 'What the single head uses from each layer', 'Share of the gap in average score (before the sigmoid) between metastatic and primary test samples that comes\nfrom each layer\u2019s nodes. Bars: average of 20 trainings. Dots: each training.', .97); fig.savefig(HERE + '/6_single_head_by_layer.png'); plt.close()
pd.DataFrame([dict(setup=c, seed=i, test_auc=S[c][i, 0], test_auprc=S[c][i, 1], test_accuracy=S[c][i, 2], validation_auc=V[c][i, 0], validation_auprc=V[c][i, 1], validation_accuracy=V[c][i, 2]) for c in order for i in range(len(S[c]))]).round(4).to_csv(HERE + '/scores.csv', index=False)
# test and validation pooled: 204 samples
m = A.TE | A.VA; A.pos, A.neg = np.where(Y[m] == 1)[0], np.where(Y[m] == 0)[0]
for c in NAME: q = P[c].mean(1)[:, m]; a, b = q[:, A.pos][:, :, None], q[:, A.neg][:, None, :]; A.T[c] = (a > b) + .5 * (a == b)
for c in NAME: print('%-16s pooled AUC %.3f diff %+.3f %s' % (c, A.T[c].mean(), A.T[c].mean() - A.T['original'].mean(), '' if c == 'original' else np.round(A.boot(c, 'original', 3000), 3)))
h = {c: np.array([A.auc(Y[m], q.mean(0)[m]) for q in P[c]]) for c in NAME}; print({c: round(v.std(ddof=1), 4) for c, v in h.items()})
