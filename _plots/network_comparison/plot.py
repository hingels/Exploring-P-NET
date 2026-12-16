"""Draw the comparison figures and write scores.csv. Usage: python plot.py REPO_FOLDER runs.npz"""
import sys; from os.path import dirname, realpath; HERE = dirname(realpath(__file__)); sys.path.insert(0, HERE)
import analyze as A, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'text.color': '#191919',
    'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'lines.solid_capstyle': 'round', 'savefig.dpi': 170})
BLUE, ORANGE, INK, MUTE = '#257de0', '#f47230', '#191919', '#666666'; P, S, V, Y, TE = A.P, A.S, A.V, A.Y, A.TE; grid = np.linspace(0, 1, 201); y = Y[TE]
NAME = {'original': 'Original network', 'class_weights': 'Class-weight fix', 'initial_weights': 'Initial-weight fix', 'both': 'Both weight fixes', 'dropout': 'Dropout fix',
        'longest': 'Longest route (main)', 'longest_bottom': 'Longest route, loss weights 2–325,000', 'longest_top': 'Longest route, loss weights 0.002–400'}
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
order = ['original', 'class_weights', 'initial_weights', 'both', 'dropout', 'longest', 'longest_bottom', 'longest_top']; lim = [(.86, 1), (.80, .94), (.78, .92)]; col = lambda c: BLUE if c == 'original' else ORANGE if c.startswith('longest') else '#8a8a8a'
cells = [('Test AUC', S, 0, (.885, .965)), ('Validation AUC', V, 0, (.885, .965)), ('Test AUPRC', S, 1, (.83, .925)), ('Test accuracy', S, 2, (.80, .92))]
fig, ax = plt.subplots(1, 4, figsize=(13, 5.2), sharey=True); fig.subplots_adjust(left=.215, right=.985, bottom=.07, top=.76, wspace=.08); r = np.random.RandomState(0)
for a, (t, D, k, l) in zip(ax, cells):
    a.axvline(D['original'][:, k].mean(), color=MUTE, lw=1.5, dashes=(4, 2.7), zorder=1); a.set(xlim=l, title=t); a.grid(axis='y', visible=False); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for i, c in enumerate(order):
        v = D[c][:, k]
        if c == 'longest_top': a.text(l[0] + .02 * (l[1] - l[0]), i, '← off the scale: average %.2f' % v.mean(), va='center', size=9, color=MUTE, bbox=dict(fc='white', ec='none', pad=.8)); continue
        assert l[0] < v.min() and v.max() < l[1], (t, c, v.min(), v.max())
        a.scatter(v, i + r.uniform(-.2, .2, len(v)), s=22, color=col(c), alpha=.45, lw=0, zorder=2); a.scatter(v.mean(), i, s=75, color=col(c), edgecolor='white', lw=2, zorder=4); a.text(v.mean(), i - .3, '%.3f' % v.mean(), ha='center', va='bottom', size=9, zorder=5, bbox=dict(fc='white', ec='none', pad=.8))
ax[0].set_yticks(range(8), [NAME[c] for c in order], color=INK); ax[0].set_ylim(7.5, -.75)
head(fig, 'Scores of every training', 'Small dots: one training each (20 per setup). Large dots: their average. Dashed line: the original network’s average. Test and validation have 102 samples each.\nThe heads\u2019 loss weights rise with depth: 2 to 400 in the original network and the main longest-route version.', .97); fig.savefig(HERE + '/2_scores_by_seed.png'); plt.close()
# 3. ROC small multiples
fig, ax = plt.subplots(2, 3, figsize=(10, 7.9), sharex=True, sharey=True); fig.subplots_adjust(left=.07, right=.98, bottom=.07, top=.84, wspace=.1, hspace=.2)
for a, c in zip(ax.flat, ['class_weights', 'initial_weights', 'both', 'dropout', 'longest', 'longest_bottom']):
    curve(a, 'original', 0, BLUE, seeds=False, lw=1.6, z=4); curve(a, c, 0, ORANGE if c.startswith('longest') else '#4a4a4a'); frame(a, 0, False); a.set_title(NAME[c].replace(', loss', ',\nloss'), size=10); a.text(.98, .06, 'AUC %.3f\noriginal %.3f' % (S[c][:, 0].mean(), S['original'][:, 0].mean()), ha='right', size=9, bbox=dict(fc='white', ec='none', pad=2))
fig.supxlabel('False positive rate', size=10, color=MUTE); fig.supylabel('True positive rate', size=10, color=MUTE)
head(fig, 'ROC curves: each setup against the original', 'Blue line in every panel: the original network’s average. Other thick line: that setup’s average; thin lines: its 20 trainings. 102 test samples.', .98); fig.savefig(HERE + '/3_roc_all_setups.png'); plt.close()
# 4. AUC of each head
fig, ax = plt.subplots(figsize=(9, 5)); fig.subplots_adjust(left=.085, right=.97, bottom=.12, top=.8)
for c, cc, mk, n in (('original', BLUE, 'o', 'Original network'), ('longest', ORANGE, 'o', 'Longest route (main)'), ('longest_bottom', ORANGE, 's', 'Longest route, loss weights 2–325,000')):
    h = np.array([[A.auc(y, q[k][TE]) for k in range(q.shape[0])] for q in P[c]]); x = np.arange(h.shape[1]); ax.fill_between(x, h.min(0), h.max(0), color=cc, alpha=.1, lw=0); ax.plot(x, h.mean(0), color=cc, lw=2, marker=mk, ms=7, mec='white', mew=1.5, ls='-' if mk == 'o' else (0, (4, 2)), label=n)
ax.set_xticks(range(13), ['genes'] + ['h%d' % i for i in range(1, 13)]); ax.set(xlabel='Layer the head reads (h5 is the top of the original network, h12 of the longest-route network)', ylabel='Test AUC of that head alone', ylim=(.86, .97)); ax.grid(axis='x', visible=False); ax.legend(frameon=False, loc='lower left')
head(fig, 'Score of each output head by depth', 'Average of 20 trainings; shading: lowest to highest. P-NET’s prediction is the plain average of its heads.', .97); fig.savefig(HERE + '/4_auc_by_head.png'); plt.close()
pd.DataFrame([dict(setup=c, seed=i, test_auc=S[c][i, 0], test_auprc=S[c][i, 1], test_accuracy=S[c][i, 2], validation_auc=V[c][i, 0], validation_auprc=V[c][i, 1], validation_accuracy=V[c][i, 2]) for c in order for i in range(len(S[c]))]).round(4).to_csv(HERE + '/scores.csv', index=False)
# test and validation pooled: 204 samples
m = A.TE | A.VA; A.pos, A.neg = np.where(Y[m] == 1)[0], np.where(Y[m] == 0)[0]
for c in NAME: q = P[c].mean(1)[:, m]; a, b = q[:, A.pos][:, :, None], q[:, A.neg][:, None, :]; A.T[c] = (a > b) + .5 * (a == b)
for c in NAME: print('%-16s pooled AUC %.3f diff %+.3f %s' % (c, A.T[c].mean(), A.T[c].mean() - A.T['original'].mean(), '' if c == 'original' else np.round(A.boot(c, 'original', 3000), 3)))
h = {c: np.array([A.auc(Y[m], q.mean(0)[m]) for q in P[c]]) for c in NAME}; print({c: round(v.std(ddof=1), 4) for c, v in h.items()})
