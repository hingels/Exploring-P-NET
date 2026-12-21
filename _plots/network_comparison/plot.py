"""Draw the comparison figures and write scores.csv. Usage: python plot.py REPO_FOLDER runs.npz"""
import sys; from os.path import dirname, realpath; HERE = dirname(realpath(__file__)); sys.path.insert(0, HERE)
import analyze as A, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'text.color': '#191919',
    'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'lines.solid_capstyle': 'round', 'savefig.dpi': 170})
BLUE, ORANGE, AQUA, PINK, BROWN, INK, MUTE = '#257de0', '#f47230', '#00b894', '#e24d8b', '#8a5a00', '#191919', '#666666'; P, S, V, Y, TE = A.P, A.S, A.V, A.Y, A.TE; grid = np.linspace(0, 1, 201); y = Y[TE]
NAME = {'original': 'Original P-NET', 'class_weights': 'Erratum 2 fixed: class weights applied', 'initial_weights': 'Erratum 3 fixed: initial weights scaled by each node\u2019s inputs',
        'both': 'Errata 2 and 3 fixed', 'dropout': 'Erratum 4 fixed: dropout applied in training',
        'carry': 'Idea 3: repeats pass values on', 'skip': 'Ideas 3 + 4: repeats pass values on; heads read each pathway once',
        'signed_copy': 'Idea 5: deletion weights \u2264 0, amplification weights \u2265 0',
        'levels': 'Ideas 5\u20137: activity levels (signed weights, no biases)', 'levels_bias': 'Ideas 5 + 6: activity levels, with biases', 'no_bias': 'Idea 7: original P-NET without biases',
        'single_head': 'Idea 2: single head reading every layer', 'single_head_low': 'Idea 2: single head reading every layer', 'single_head_high': 'Idea 2: single head reading every layer',
        'single_first': 'Ideas 2 + 4: single head; reads each pathway once', 'single_skip': 'Ideas 2\u20134: single head; repeats pass values on, read once',
        'longest': 'Idea 1: longest-route layering (12 pathway layers)', 'longest_bottom': 'Idea 1: longest-route layering (12 pathway layers)', 'longest_top': 'Idea 1: longest-route layering (12 pathway layers)'}
# Errata and ideas are numbered as in the README. Setups that differ only in something the erratum or idea doesn't
# specify (such as the loss coefficients) share a name; their α line tells them apart.
NAME = {c: n for c, n in NAME.items() if c in P}
# each setup's loss coefficients, one per head, as train_networks.py sets them (ALPHAS)
K13 = np.arange(13); g3 = lambda v: '[%s]' % ','.join(('%d' % float('%.3g' % a)) if a >= 100 else '%.3g' % a for a in v)  # 3 significant figures, never in e-notation
ALPHA = {c: 'α=[2,7,20,54,148,400] (original)' for c in NAME}
ALPHA.update(single_head='α=[631] (the original\u2019s sum)', single_head_low='α=[63.1] (a tenth of 631)', single_head_high='α=[6310] (10 \u00d7 631)', single_first='α=[631] (the original\u2019s sum)', single_skip='α=[631] (the original\u2019s sum)',
             longest='α=%s (geometric, 2 to 400)' % g3(2 * 200 ** (K13 / 12)), longest_bottom='α=%s (\u00d7e per head from 2, like the original)' % g3(2 * np.exp(K13)),
             longest_top='α=%s (\u00d7e per head up to 400, like the original)' % g3(400 * np.exp(K13 - 12)))
def wrap(s, n=62):  # break a long α list after a comma; its note goes after the list
    lst, note = s.split(' (', 1); out = ['']
    for w in [t + ',' for t in lst.split(',')[:-1]] + [lst.split(',')[-1]]:
        if len(out[-1]) + len(w) > n and out[-1]: out.append('')
        out[-1] += w
    note = '(' + note; out[-1] += ' ' + note if len(out[-1]) + len(note) < n else ''; out += [] if out[-1].endswith(note) else [note]
    return '\n'.join(out)
FIGS = []  # (file, title, caption) for figures.html
def save(fig, file, title, caption): fig.savefig(HERE + '/' + file); plt.close(fig); FIGS.append((file, title, caption))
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
# 1. ROC and precision-recall: original vs longest route
fig, ax = plt.subplots(1, 2, figsize=(10, 5.1)); fig.subplots_adjust(left=.07, right=.98, bottom=.1, top=.93, wspace=.2)
for k in (0, 1):
    for c, col in (('original', BLUE), ('longest', ORANGE)): curve(ax[k], c, k, col, '%s: %s %.3f' % (NAME[c].split(' (')[0], ['AUC', 'AUPRC'][k], S[c][:, k].mean()))
    frame(ax[k], k); ax[k].set_title(['ROC curve', 'Precision-recall curve'][k]); ax[k].legend(loc='lower right' if k == 0 else 'lower left', frameon=True, facecolor='white', edgecolor='none', framealpha=1, bbox_to_anchor=None if k == 0 else (0, .36))
ax[0].text(.6, .55, 'Random guessing', color=MUTE, size=9, rotation=45, ha='center', va='center'); ax[1].text(.01, y.mean() - .02, 'Random guessing (%.2f)' % y.mean(), color=MUTE, size=9, va='top')
save(fig, '1_roc_and_precision_recall.png', 'Original vs longest-route network', 'Thick lines: average of 20 trainings. Thin lines: each training (random seed). 102 test samples, 34 metastatic.')
# 2. every seed's scores, for all setups and then for each group (same scales), with a diagram of the group's change
order = list(NAME); col = lambda c, other='#8a8a8a': BLUE if c == 'original' else ORANGE if c.startswith('longest') else AQUA if c.startswith('single') else PINK if c in ('carry', 'skip') else BROWN if c.startswith(('signed', 'levels', 'no_bias')) else other
low = lambda D, k: min(D[c][:, k].min() for c in order if c != 'longest_top') - .006
cells = [('Test AUC', S, 0, (low(S, 0), .97)), ('Validation AUC', V, 0, (low(V, 0), .97)), ('Test AUPRC', S, 1, (low(S, 1), .94)), ('Test accuracy', S, 2, (low(S, 2), .92))]
import schematics as SC
ROW, LABEL_W = .66, 4.9  # inches per setup, and for the names
def scores(rows, file, title, caption, diagram=None, row=ROW):
    """diagram: (group, color) to draw each setup's change to the network beside its row (schematics.py)."""
    diagram_w = 4.1 if diagram else 0; legend_w = 2.2 if diagram else 0; n = len(rows); hgt = row * n + 1.05; plot_w = 8.9; w = LABEL_W + plot_w + (diagram_w + legend_w + .5 if diagram else 0) + .2
    fig = plt.figure(figsize=(w, hgt)); r = np.random.RandomState(0); top = 1 - .5 / hgt; bot = .55 / hgt
    ax = [fig.add_axes([(LABEL_W + i * plot_w / 4 + .17) / w, bot, (plot_w / 4 - .34) / w, top - bot], sharey=None) for i in range(4)]
    for i in range(4): fig.add_artist(matplotlib.lines.Line2D([(LABEL_W + i * plot_w / 4) / w] * 2, [bot - .3 / hgt, 1 - .12 / hgt], color='#c2c2c2', lw=1))  # separators between the panels
    for j, (a, (t, D, k, l)) in enumerate(zip(ax, cells)):
        a.axvline(D['original'][:, k].mean(), color=MUTE, lw=1.5, dashes=(4, 2.7), zorder=1); a.set(xlim=l, ylim=(n - .5, -.75)); a.set_title(t); a.grid(axis='y', visible=False); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4)); a.set_yticks([])
        a.spines['left'].set_visible(False)
        for i, c in enumerate(rows):
            v = D[c][:, k]
            if c == 'longest_top': a.text(l[0] + .02 * (l[1] - l[0]), i, '← off the scale: average %.2f' % v.mean(), va='center', size=9, color=MUTE, bbox=dict(fc='white', ec='none', pad=.8), zorder=6); continue
            assert l[0] < v.min() and v.max() < l[1], (t, c, v.min(), v.max())
            a.scatter(v, i + r.uniform(-.2, .2, len(v)), s=22, color=col(c), alpha=.45, lw=0, zorder=2); a.scatter(v.mean(), i, s=75, color=col(c), edgecolor='white', lw=2, zorder=4); a.text(v.mean(), i - .3, '%.3f' % v.mean(), ha='center', va='bottom', size=9, zorder=5, bbox=dict(fc='white', ec='none', pad=.8))
    for i, c in enumerate(rows):  # the setup's name, and its loss coefficients below it
        y0 = ax[0].transData.transform((0, i))[1] / fig.dpi / hgt
        fig.text((LABEL_W - .05) / w, y0 + .02 / hgt, NAME[c], ha='right', va='bottom', size=10.5, color=INK)
        fig.text((LABEL_W - .05) / w, y0 - .01 / hgt, wrap(ALPHA[c]), ha='right', va='top', size=8, color=MUTE, linespacing=1.25)
    if diagram:  # one drawing per row, centred on it, as tall as the row allows
        step = abs(ax[0].transData.transform((0, 1))[1] - ax[0].transData.transform((0, 0))[1]) / fig.dpi; dh = min(step * .9, diagram_w * SC.H / SC.W); dw = dh * SC.W / SC.H
        for i, c in enumerate(rows):
            y0 = ax[0].transData.transform((0, i))[1] / fig.dpi
            SC.draw(fig.add_axes([(w - .15 - legend_w - diagram_w + (diagram_w - dw) / 2) / w, (y0 - dh / 2) / hgt, dw / w, dh / hgt]), c, diagram[1], diagram[0])
        fig.add_artist(matplotlib.lines.Line2D([(w - legend_w - .1) / w] * 2, [bot - .3 / hgt, 1 - .12 / hgt], color='#c2c2c2', lw=1))
        SC.legend(fig.add_axes([(w - legend_w) / w, bot, (legend_w - .05) / w, 1 - .12 / hgt - bot]), diagram[0], diagram[1], dh / SC.H)
    save(fig, file, title, caption)
dots = 'Small dots: one training each (20 per setup). Large dots: their average. Dashed line: the original P-NET’s average. Test and validation have 102 samples each. α: each head’s loss coefficient, from the gene layer’s head up. Errata and ideas are numbered as in the README; rows that share a name differ only in α.'
scores(order, '2_scores_by_seed.png', 'Scores of every training', dots)
GROUPS = [('class_weights initial_weights both dropout', '#5f5f5f', 'fixes', 'Training fixes',
           'Errata 2\u20134 fixed: three settings the original code asks for but never applies. The network is unchanged. Class weights (Erratum 2) act only on the training loss: '
           'in every training step, each sample\u2019s term in every head\u2019s loss is multiplied by its class\u2019s weight (1.52 for metastatic, 0.75 for primary). The factor is the same for '
           'every head, so it doesn\u2019t weight the heads against each other; the heads\u2019 loss coefficients \u03b1 are unchanged, the prediction is still the plain mean of the heads, '
           'and the validation and test scores and the decision threshold are unweighted. Dropout (Erratum 4) also acts in training only.'),
          ('carry skip', PINK, 'repeats', 'No repeated pathways', 'Idea 3: P-NET copies a pathway into every layer between its genes and its parent, and each copy has its own weight, bias and tanh. Here a copy passes its pathway\u2019s value on unchanged. Idea 4: the heads read each pathway once, at its first (lowest) node.'),
          ('signed_copy levels levels_bias no_bias', BROWN, 'signs', 'Forced signs and no biases', 'Idea 5: deletion weights forced \u2264 0 and amplification weights \u2265 0. Idea 6: pathway-to-pathway weights forced positive, or negative where the child pathway\u2019s name says it works against its parent. Idea 7: no biases in the gene and pathway layers. Together, Ideas 5\u20137 try to make each activation readable as an activity level.'),
          ('single_head single_head_low single_head_high single_first single_skip', AQUA, 'single', 'A single output head', 'Idea 2: one head reads every gene and pathway node together, instead of one head per layer and the mean of their outputs. Its loss coefficient \u03b1 scales its term in the training loss; the three Idea 2 rows differ only in \u03b1.'),
          ('longest longest_bottom longest_top', ORANGE, 'longest', 'Longest-route layering', 'Idea 1: every pathway at the depth of its longest route to a top-level pathway, giving 12 pathway layers instead of 5, and so 13 heads. Nothing says what their loss coefficients should be, so three schedules were tried.')]
for i, (cs, gc, g, t, about) in enumerate(GROUPS):
    rows = ['original'] + [c for c in cs.split() if c in NAME]
    scores(rows, '2%s_scores_%s.png' % ('abcde'[i], t.lower().replace(' ', '_').replace('-', '_')), 'Scores of every training: ' + t.lower(),
           about + ' The original P-NET (blue) is repeated at the top for comparison; the axes match the figure with every setup. ' + dots + ' Right: each setup\u2019s change to a small example network (legend at the far right).', (g, gc), row=1.35)
# 3 and 4. ROC and precision-recall curves of each setup, against the original
panels = [c for c in NAME if c not in ('original', 'longest_top', 'single_head_low', 'single_head_high')]; cols = 4; rows = -(-len(panels) // cols); high = 3.5 * rows + .8
for k in (0, 1):
    fig, ax = plt.subplots(rows, cols, figsize=(3.1 * cols + .7, high), sharex=True, sharey=True); fig.subplots_adjust(left=.7 / (3.1 * cols + .7), right=.985, bottom=.55 / high, top=1 - .75 / high, wspace=.1, hspace=.3)
    for a in ax.flat[len(panels):]: a.axis('off')
    for a, c in zip(ax.flat, panels):
        curve(a, 'original', k, BLUE, seeds=False, lw=1.6, z=4); curve(a, c, k, col(c, '#4a4a4a')); frame(a, k, False); a.set_title(NAME[c].replace('; ', ';\n').replace(': ', ':\n').replace(' (12', '\n(12') + ('\nα ×e per head from 2' if c == 'longest_bottom' else ''), size=9.5)
        a.text(*[(.98, .06), (.03, .06)][k], '%s %.3f\noriginal %.3f' % (['AUC', 'AUPRC'][k], S[c][:, k].mean(), S['original'][:, k].mean()), ha=['right', 'left'][k], size=9, bbox=dict(fc='white', ec='none', pad=2))
    fig.supxlabel(['False positive rate', 'Recall'][k], size=10, color=MUTE); fig.supylabel(['True positive rate', 'Precision'][k], size=10, color=MUTE)
    save(fig, ['3_roc_all_setups.png', '4_precision_recall_all_setups.png'][k], ['ROC', 'Precision-recall'][k] + ' curves: each setup against the original', 'Blue line in every panel: the original P-NET’s average. Other thick line: that setup’s average; thin lines: its 20 trainings. Dashed line: random guessing%s. 102 test samples, 34 metastatic.' % ['', ' (precision %.2f)' % y.mean()][k])
# 5. AUC of each head
fig, ax = plt.subplots(figsize=(9, 4.3)); fig.subplots_adjust(left=.085, right=.97, bottom=.14, top=.96)
for c, cc, mk, n in (('original', BLUE, 'o', 'Original P-NET'), ('longest', ORANGE, 'o', 'Idea 1: longest-route layering, α geometric from 2 to 400'), ('longest_bottom', ORANGE, 's', 'Idea 1: longest-route layering, α ×e per head from 2')):
    h = np.array([[A.auc(y, q[k][TE]) for k in range(q.shape[0])] for q in P[c]]); x = np.arange(h.shape[1]); ax.fill_between(x, h.min(0), h.max(0), color=cc, alpha=.1, lw=0); ax.plot(x, h.mean(0), color=cc, lw=2, marker=mk, ms=7, mec='white', mew=1.5, ls='-' if mk == 'o' else (0, (4, 2)), label=n)
ax.set_xticks(range(13), ['genes'] + ['h%d' % i for i in range(1, 13)]); ax.set(xlabel='Layer the head reads (h5 is the top of the original network, h12 of the longest-route network)', ylabel='Test AUC of that head alone', ylim=(.86, .97)); ax.grid(axis='x', visible=False); ax.legend(frameon=False, loc='lower left')
save(fig, '5_auc_by_head.png', 'Score of each output head by depth', 'Average of 20 trainings; shading: lowest to highest. P-NET’s prediction is the plain average of its heads.')
# 6. what the single head uses: each layer's share of the metastatic vs primary gap in the score before the sigmoid
if 'single_head' in P:
    Lc = np.stack([A.Z['layers_single_head/%d' % i][:, TE] for i in range(len(P['single_head']))]); gap = Lc[:, :, y == 1].mean(2) - Lc[:, :, y == 0].mean(2); share = 100 * gap / gap.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 3.9)); fig.subplots_adjust(left=.09, right=.97, bottom=.16, top=.95); ax.bar(range(6), share.mean(0), width=.3, color=AQUA); r = np.random.RandomState(0)
    for k in range(6): ax.scatter(k + .27 + r.uniform(-.05, .05, len(share)), share[:, k], s=14, color=MUTE, alpha=.45, lw=0); ax.text(k, share[:, k].mean() + .5, '%.0f%%' % share[:, k].mean(), ha='center', va='bottom')
    ax.set_xticks(range(6), ['genes'] + ['h%d%s' % (i, ' (top)' if i == 5 else '') for i in range(1, 6)]); ax.set(xlabel='Layer', ylabel='Share of the gap (%)', ylim=(0, 30)); ax.grid(axis='x', visible=False)
    save(fig, '6_single_head_by_layer.png', 'What the single head uses from each layer', 'Share of the gap in average score (before the sigmoid) between metastatic and primary test samples that comes from each layer\u2019s nodes. Bars: average of 20 trainings. Dots: each training.')
# figures.html: every figure with its title and caption, which are kept out of the images
import html as H
with open(HERE + '/figures.html', 'w') as f:
    f.write('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>P-NET network comparison: figures</title>\n'
            '<style>body{margin:0 auto;max-width:1400px;padding:24px 32px 64px;font:15px/1.5 "Helvetica Neue",Arial,sans-serif;color:#191919;background:#fff}h1{font-size:24px;margin:0 0 4px}'
            'p.lede{color:#666;margin:0 0 28px}figure{margin:0 0 48px}figure img{display:block;max-width:100%;height:auto}figcaption{max-width:75ch;margin-top:10px;color:#444}'
            'figcaption b{display:block;color:#191919;font-size:17px;margin-bottom:2px}.file{color:#888;font:12px Menlo,monospace}</style></head><body>\n'
            '<h1>P-NET network comparison</h1><p class="lede">Each setup was trained 20 times with different random seeds. Drawn by <span class="file">plot.py</span>.</p>\n')
    for i, (file, t, c) in enumerate(FIGS):
        f.write('<figure id="%s"><img src="%s" alt="%s"><figcaption><b>%s</b>%s <span class="file">%s</span></figcaption></figure>\n' % (file[:-4], file, H.escape(t, True), H.escape(t), H.escape(c), file))
    f.write('</body></html>\n')
pd.DataFrame([dict(setup=c, seed=i, test_auc=S[c][i, 0], test_auprc=S[c][i, 1], test_accuracy=S[c][i, 2], validation_auc=V[c][i, 0], validation_auprc=V[c][i, 1], validation_accuracy=V[c][i, 2]) for c in order for i in range(len(S[c]))]).round(4).to_csv(HERE + '/scores.csv', index=False)
# test and validation pooled: 204 samples
m = A.TE | A.VA; A.pos, A.neg = np.where(Y[m] == 1)[0], np.where(Y[m] == 0)[0]
for c in NAME: q = P[c].mean(1)[:, m]; a, b = q[:, A.pos][:, :, None], q[:, A.neg][:, None, :]; A.T[c] = (a > b) + .5 * (a == b)
for c in NAME: print('%-16s pooled AUC %.3f diff %+.3f %s' % (c, A.T[c].mean(), A.T[c].mean() - A.T['original'].mean(), '' if c == 'original' else np.round(A.boot(c, 'original', 3000), 3)))
h = {c: np.array([A.auc(Y[m], q.mean(0)[m]) for q in P[c]]) for c in NAME}; print({c: round(v.std(ddof=1), 4) for c, v in h.items()})
