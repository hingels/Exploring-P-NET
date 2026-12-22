"""Draw the comparison figures and write scores.csv. Usage: python plot.py REPO_FOLDER runs.npz"""
import sys; from os.path import dirname, realpath; HERE = dirname(realpath(__file__)); sys.path.insert(0, HERE)
import itertools, analyze as A, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.mlab, matplotlib.patheffects
from sklearn.metrics import roc_curve, precision_recall_curve
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans'], 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'text.color': '#191919',
    'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'center', 'lines.solid_capstyle': 'round', 'savefig.dpi': 170})
def bold_face():
    """Matplotlib reads only the first face of a .ttc file, so without this Helvetica Neue has no bold."""
    import tempfile; from fontTools.ttLib import TTCollection; from matplotlib import font_manager as fm
    try: faces = TTCollection('/System/Library/Fonts/HelveticaNeue.ttc').fonts
    except OSError: return  # another system: the fallback fonts have their own bold
    f = tempfile.NamedTemporaryFile(suffix='.ttf'); next(t for t in faces if t['name'].getDebugName(4) == 'Helvetica Neue Bold').save(f); f.flush()
    fm.fontManager.ttflist.append(fm.FontEntry(f.name, 'Helvetica Neue', 'normal', 'normal', 700, 'normal', 'scalable')); return f  # the file lasts as long as this object
BOLD = bold_face()
BLUE, ORANGE, AQUA, PINK, BROWN, INK, MUTE = '#257de0', '#f47230', '#00b894', '#e24d8b', '#8a5a00', '#191919', '#666666'; P, S, V, Y, TE = A.P, A.S, A.V, A.Y, A.TE; grid = np.linspace(0, 1, 201); y = Y[TE]
NAME = {'original': 'Original P-NET', 'pathways': 'Erratum 2 fixed: left-out pathways added', 'dropout': 'Erratum 3 fixed: dropout applied in training',
        'class_weights': 'Erratum 5 fixed: class weights applied', 'initial_weights': 'Erratum 6 fixed: initial weights scaled by each node\u2019s inputs',
        'carry': 'Idea 1: repeats pass values on', 'skip': 'Ideas 1 + 2: repeats pass values on; heads read each pathway once',
        'signed_copy': 'Idea 3: deletion weights \u2264\u00a00, amplification weights \u2265\u00a00',
        'levels_bias': 'Ideas 3 + 4: activity levels, with biases', 'levels': 'Ideas 3\u20135: activity levels (signed weights, no biases)', 'no_bias': 'Idea 5: original P-NET without biases',
        'single_head': 'Idea 6: single head reading every layer', 'single_head_low': 'Idea 6: single head reading every layer', 'single_head_high': 'Idea 6: single head reading every layer',
        'single_first': 'Ideas 2 + 6: single head; reads each pathway once', 'single_skip': 'Ideas 1 + 2 + 6: single head; repeats pass values on, read once',
        'longest': 'Idea 7: longest-route layering (12 pathway layers)', 'longest_bottom': 'Idea 7: longest-route layering (12 pathway layers)', 'longest_top': 'Idea 7: longest-route layering (12 pathway layers)'}
# Errata and ideas are numbered as in the README. Setups that differ only in something the erratum or idea doesn't
# specify (such as the loss coefficients) share a name; their α line tells them apart.
NAME = {c: n for c, n in NAME.items() if c in P}
# trained but not drawn, only written to scores.csv: the combinations of the fixes to Errata 3, 5 and 6
HIDDEN = [c for c in ('dropout_class', 'dropout_initial', 'both', 'all_fixes') if c in P]
# each setup's loss coefficients, one per head, as train_networks.py sets them (ALPHAS)
K13 = np.arange(13); g3 = lambda v: '[%s]' % ','.join(('%d' % float('%.3g' % a)) if a >= 100 else '%.3g' % a for a in v)  # 3 significant figures, never in e-notation
ALPHA = {c: 'α=[2,7,20,54,148,400] (original)' for c in NAME}
ALPHA.update(single_head='α=[631] (the original\u2019s sum)', single_head_low='α=[63.1] (a tenth of 631)', single_head_high='α=[6310] (10 \u00d7 631)', single_first='α=[631] (the original\u2019s sum)', single_skip='α=[631] (the original\u2019s sum)',
             longest='α=%s (geometric, 2 to 400)' % g3(2 * 200 ** (K13 / 12)), longest_bottom='α=%s (\u00d7e per head from 2)' % g3(2 * np.exp(K13)),
             longest_top='α=%s (\u00d7e per head up to 400)' % g3(400 * np.exp(K13 - 12)))
def fit(fig, s, size, width):  # break s, at spaces or after commas, into the fewest lines no wider than width inches, of similar lengths
    t = fig.text(0, 0, '', size=size); rd = fig.canvas.get_renderer()
    def lines(width):
        out = ['']
        for w in s.replace(',', ',\0').replace(' ', ' \0').split('\0'):
            t.set_text((out[-1] + w).rstrip())
            if out[-1] and t.get_window_extent(rd).width / fig.dpi > width: out.append('')
            out[-1] += w
        return [l.rstrip() for l in out]
    best = lines(width); n = len(best)
    while n > 1 and width > 1:
        width -= .05; l = lines(width)
        if len(l) > n: break
        best = l
    t.remove(); return best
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
# 2. every seed's scores, for all setups and then for each group, with a diagram of the group's change
order = list(NAME); col = lambda c, other='#8a8a8a': BLUE if c == 'original' else ORANGE if c.startswith('longest') else AQUA if c.startswith('single') else PINK if c in ('carry', 'skip') else BROWN if c.startswith(('signed', 'levels', 'no_bias')) else other
cells = [('Test AUC', S, 0), ('Validation AUC', V, 0), ('Test AUPRC', S, 1), ('Test accuracy', S, 2)]
import schematics as SC
def cloud(v, cut=2):
    """Smoothed distribution of v (a Gaussian kernel, Scott's bandwidth), scaled to a peak of 1 and drawn to cut bandwidths past the data."""
    kde = matplotlib.mlab.GaussianKDE(v); bw = kde.factor * v.std(ddof=1); x = np.linspace(v.min() - cut * bw, v.max() + cut * bw, 200); d = kde(x); return x, d / d.max()
def corput(n):
    """The first n terms of the base-2 van der Corput sequence (1/2, 1/4, 3/4, 1/8, ...): quasi-random, so any run of them is spread evenly over 0 to 1."""
    return np.array([sum((k >> b & 1) / 2 ** (b + 1) for b in range(k.bit_length())) for k in range(1, n + 1)])
def raincloud(a, v, i, u, color):
    """v's distribution with every value inside it and a line at the average, and its box plot below, around height i. u: inches (the y axis's units) per unit of height."""
    x, d = cloud(v); base = i + .22 * u; d = .45 * u * d
    a.fill_between(x, base - d, base, color=color, alpha=.22, lw=0, zorder=2); a.plot(x, base - d, color=color, lw=1.1, zorder=2)
    # each value's height: from left to right, the next van der Corput term's share of the distribution's height there, less a dot's radius at each end
    q = np.sort(v); top = np.interp(q, x, d); size = 16 * u ** 2; rad = np.minimum(size ** .5 / 2 / 72, top / 2)
    a.scatter(q, base - rad - corput(len(q)) * (top - 2 * rad), s=size, color=color, alpha=.75, lw=0, zorder=3)
    a.plot([v.mean()] * 2, [base, i - .26 * u], color=INK, lw=1.4, solid_capstyle='butt', zorder=4)  # the average, up to its number
    line = dict(color=color, lw=1.2, solid_capstyle='butt'); a.boxplot(v, positions=[base + .11 * u], widths=.12 * u, orientation='horizontal', showfliers=False, showcaps=False, manage_ticks=False, patch_artist=True, zorder=3,
        boxprops=dict(facecolor=color, edgecolor=color, lw=.8, alpha=.55), whiskerprops=line, medianprops=dict(color=INK, lw=1.6, solid_capstyle='butt'))
WIDTH = 10.5  # inches, for every figure; type sizes assume it is shrunk to about 6.5 on a page
def scores(rows, file, title, caption, diagram=None):
    """diagram: (group, color) to draw each setup's change to the network beside its row (schematics.py), and a legend below."""
    label_w, diagram_w, row, sub, foot, u = (2.55, 2.95, 1.12, .74, {'fixes': 1.45, 'longest': .85}.get(diagram[0], 1.12), .9) if diagram else (3.85, 0, .68, .64, .5, .68)
    fig = plt.figure(figsize=(WIDTH, 5)); groups = [list(g) for _, g in itertools.groupby(rows, NAME.get)]  # setups that share a name are listed under it
    names = [fit(fig, NAME[g[0]], 11, label_w - .15) for g in groups]; at, mid, tops, ends, h = {}, [], [], [], 0  # inches below the panels' top: each setup's scores, each group's middle, name and end
    for g, name in zip(groups, names):
        head = .17 * len(name) + .02 if len(g) > 1 else 0; high = head + sub * len(g) if head else row
        if head and diagram and diagram[0] == 'longest': head += .16; high += .16  # room for the bars above the first variant's heads
        for i, c in enumerate(g): at[c] = h + (head + sub * (i + .5) if head else row / 2)
        mid.append(h + high / 2); tops.append(h + .1 + max(0, head - .17 * len(name) - .02)); h += high; ends.append(h)
    hgt = h + .45 + foot; fig.set_size_inches(WIDTH, hgt); Y = lambda d: hgt - .45 - d
    plot_w = WIDTH - label_w - diagram_w - .05; step = plot_w / 4; top = 1 - .45 / hgt; bot = foot / hgt
    rule = lambda x, y: fig.add_artist(matplotlib.lines.Line2D(x, y, color='#c2c2c2', lw=1))
    for e in ends[:-1]: fig.add_artist(matplotlib.lines.Line2D([.15 / WIDTH, 1 - .1 / WIDTH], [Y(e) / hgt] * 2, color='#d9d9d9', lw=.8))  # between setups with different names
    for j, (t, D, k) in enumerate(cells):
        x0 = label_w + j * step; rule([x0 / WIDTH] * 2, [bot - .3 / hgt, 1 - .1 / hgt])  # separators between the panels
        a = fig.add_axes([(x0 + .1) / WIDTH, bot, (step - .2) / WIDTH, top - bot]); v = np.concatenate([cloud(D[c][:, k])[0] for c in rows if c != 'longest_top']); pad = .02 * np.ptp(v); l = v.min() - pad, v.max() + pad
        a.axvline(D['original'][:, k].mean(), color=MUTE, lw=1.3, dashes=(4, 2.7), zorder=1); a.set(xlim=l, ylim=(h, 0)); a.set_title(t, size=11); a.grid(axis='y', visible=False)
        a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f')); a.tick_params(labelsize=10); a.set_yticks([]); a.spines['left'].set_visible(False)
        half = .21 / (step - .2) * (l[1] - l[0])  # half an average's label, kept inside the panel
        lo, hi = np.ceil(100 * (l[0] + .4 * half) - 1e-6), np.floor(100 * (l[1] - .4 * half) + 1e-6)  # ticks, in hundredths: two or three, on multiples of their spacing if possible
        options = [(k % d != 0, len(q) != 3, d not in (1, 2, 5, 10), d, q) for d in range(1, 13) if d > 175 * half for k in np.arange(lo, lo + d) for q in [list(np.arange(k, hi + 1, d))] if len(q) in (2, 3)]
        ticks = np.array(min(options)[-1]) / 100
        a.set_xticks(ticks)
        for c in rows:
            i = at[c]; v = D[c][:, k]; box = dict(fc='white', ec='none', pad=.8)
            if c == 'longest_top': a.text(l[0], i, '\u2190 off the scale\n(average %.2f)' % v.mean(), va='center', size=9.5, color=MUTE, bbox=box, zorder=6); continue
            raincloud(a, v, i, u, col(c))
            a.text(np.clip(v.mean(), l[0] + half, l[1] - half), i - u * .25, '%.3f' % v.mean(), ha='center', va='bottom', size=10, zorder=6, path_effects=[matplotlib.patheffects.withStroke(linewidth=2.5, foreground='white', alpha=.85)])
    def label(lines, y):  # right-aligned lines of (text, size, color, height), from y inches down
        for t, size, color, h in lines: fig.text((label_w - .08) / WIDTH, y / hgt, t, ha='right', va='top', size=size, color=color); y -= h
    for g, name, t in zip(groups, names, tops):  # each name, with its loss coefficients below it: one line for a lone setup, one entry beside each row of scores for variants
        name = [(l, 11, INK, .17) for l in name]
        al = {c: [(l, 9, MUTE, .145) for part in (ALPHA[c].replace('] (', ']\0(').split('\0') if c.startswith('longest') else [ALPHA[c]]) for l in fit(fig, part, 9, label_w - .15)] for c in g}
        if len(g) == 1: name += al.pop(g[0]); label(name, Y(at[g[0]]) + sum(l[3] for l in name) / 2)
        else: label(name, Y(t))
        for c in al: label(al[c], Y(at[c]) + .145 * len(al[c]) / 2)
    if diagram:  # one drawing per name, centred on its rows, and the legend
        dw = diagram_w - .2; dh = dw * SC.H / SC.W; long = diagram[0] == 'longest'; rule([(WIDTH - diagram_w - .05) / WIDTH] * 2, [.05 / hgt if long else bot - .3 / hgt, 1 - .1 / hgt])
        for g, m in zip(groups, mid):
            if long and len(g) > 1:  # the bars once, and each variant's heads beside its scores
                b = Y(at[g[-1]]) - sub / 2; SC.layering_variants(fig.add_axes([(WIDTH - dw - .08) / WIDTH, b / hgt, dw / WIDTH, (Y(at[g[0]]) + .85 - b) / hgt]), g, [Y(at[c]) - b for c in g]); continue
            a = fig.add_axes([(WIDTH - dw - .08) / WIDTH, (Y(m) - dh / 2) / hgt, dw / WIDTH, dh / hgt]); SC.draw(a, g[0], diagram[1], diagram[0], varied=len(g) > 1)
            if long: SC.axes_key(a)
        if long: SC.size_key(fig.add_axes([(WIDTH - dw - .08) / WIDTH, .05 / hgt, dw / WIDTH, (foot - .05) / hgt]))  # in the diagrams' column, so it doesn't seem to describe the scores
        else: rule([.15 / WIDTH, 1 - .1 / WIDTH], [(foot - .5) / hgt] * 2); SC.legend(fig.add_axes([.2 / WIDTH, .05 / hgt, (WIDTH - .3) / WIDTH, (foot - .6) / hgt]), diagram[0], diagram[1], dw / SC.W)
    save(fig, file, title, caption)
dots = 'Dots: one training each (20 per setup), inside the trainings’ smoothed distribution, whose tails extend a little past the actual scores; every peak is drawn at the same height, and a dot’s height within the shape has no meaning. Below: a box plot (box: middle half of the trainings; black line: median; whiskers: the rest, up to 1.5 box lengths away). Vertical line and number: average. Dashed line: the original P-NET’s average. Test and validation have 102 samples each. α: each head’s loss coefficient, from the gene layer’s head up. Errata and ideas are numbered as in the README; setups listed under one name differ only in α. ' \
    'Smoothed distributions: Gaussian kernel density estimates of each setup’s 20 scores, from matplotlib.mlab.GaussianKDE(scores) with its default bw_method=None, which is Scott’s rule: ' \
    'the kernel’s standard deviation is n^(−1/5) (0.549 for n = 20) times the scores’ sample standard deviation (n − 1 in the denominator). Each estimate is evaluated at 200 evenly spaced points (numpy.linspace), ' \
    'from 2 kernel standard deviations below the lowest score to 2 above the highest, and divided by its maximum. Each dot’s height is a fraction of the distribution’s height at its score; the fractions, from the lowest score to the highest, are the terms of the base-2 van der Corput sequence, which spreads them evenly.'
scores(order, '2_scores_by_seed.png', 'Scores of every training', dots)
GROUPS = [('pathways dropout class_weights initial_weights', '#5f5f5f', 'fixes', 'Training fixes',
           'Errata 2, 3, 5 and 6 fixed, one at a time. The fix to Erratum 2 changes the network: it adds the pathways that the original code leaves out (11 nodes in h1) and their connections (501 edges). The others leave the network unchanged and correct training settings. Class weights (Erratum 5) act only on the training loss: '
           'in every training step, each sample\u2019s term in every head\u2019s loss is multiplied by its class\u2019s weight (1.52 for metastatic, 0.75 for primary). The factor is the same for '
           'every head, so it doesn\u2019t weight the heads against each other; the heads\u2019 loss coefficients \u03b1 are unchanged, the prediction is still the plain mean of the heads, '
           'and the validation and test scores and the decision threshold are unweighted. Dropout (Erratum 3) also acts in training only.'),
          ('carry skip', PINK, 'repeats', 'No repeated pathways', 'Idea 1: the original P-NET copies a pathway into every layer between its genes and its parent, and each copy has its own weight, bias and tanh, so it can change the pathway\u2019s value. Idea 1 removes the copies\u2019 weights, biases and tanh, so they pass the value on unchanged. Idea 2: the heads read each pathway once, at its first (lowest) node.'),
          ('signed_copy levels_bias levels no_bias', BROWN, 'signs', 'Forced signs and no biases', 'Idea 3: deletion weights forced \u2264 0 and amplification weights \u2265 0. Idea 4: pathway-to-pathway weights forced positive, or negative where the child pathway\u2019s name says it works against its parent. Idea 5: no biases in the gene and pathway layers. Together, Ideas 3\u20135 try to make each activation readable as an activity level.'),
          ('single_head single_head_low single_head_high single_first single_skip', AQUA, 'single', 'A single output head', 'Idea 6: one head reads every gene and pathway node together, instead of one head per layer and the mean of their outputs. Its loss coefficient \u03b1 scales its term in the training loss; the three Idea 6 rows differ only in \u03b1.'),
          ('longest longest_bottom longest_top', ORANGE, 'longest', 'Longest-route layering', 'Idea 7: every pathway at the depth of its longest route to a top-level pathway, giving 12 pathway layers instead of 5, and so 13 heads. Nothing says what their loss coefficients should be, so three schedules were tried.')]
for i, (cs, gc, g, t, about) in enumerate(GROUPS):
    rows = ['original'] + [c for c in cs.split() if c in NAME]
    scores(rows, '2%s_scores_%s.png' % ('abcde'[i], t.lower().replace(' ', '_').replace('-', '_')), 'Scores of every training: ' + t.lower(),
           about + ' The original P-NET (blue) is repeated at the top for comparison; the horizontal axes are fitted to this figure\u2019s setups, so they differ from the other figures\u2019. ' + dots + (' Right: each network\u2019s layers as bars, with each layer\u2019s head below, sized by its \u03b1. The three schedules share their layers, so the bars are drawn once, with the first; the dots in the other two stand for the same bars.' if g == 'longest' else ' Right: each setup\u2019s change to a small example network (legend below)' + ('; the colored \u03b1 marks what the setups under one name vary.' if g == 'single' else '.')), (g, gc))
# 3 and 4. ROC and precision-recall curves of each setup, against the original
panels = [c for c in NAME if c not in ('original', 'longest_top', 'single_head_low', 'single_head_high')]; cols = 4; rows = -(-len(panels) // cols); high = 3.5 * rows + .8
for k in (0, 1):
    fig, ax = plt.subplots(rows, cols, figsize=(3.1 * cols + .7, high), sharex=True, sharey=True); fig.subplots_adjust(left=.7 / (3.1 * cols + .7), right=.985, bottom=.55 / high, top=1 - .75 / high, wspace=.1, hspace=.3)
    for a in ax.flat[len(panels):]: a.axis('off')
    for a, c in zip(ax.flat, panels):
        curve(a, 'original', k, BLUE, seeds=False, lw=1.6, z=4); curve(a, c, k, col(c, '#4a4a4a')); frame(a, k, False); a.set_title(NAME[c].replace('; ', ';\n').replace(': ', ':\n').replace(' (12', '\n(12') , size=9.5)
        a.text(*[(.98, .06), (.03, .06)][k], '%s %.3f\noriginal %.3f' % (['AUC', 'AUPRC'][k], S[c][:, k].mean(), S['original'][:, k].mean()), ha=['right', 'left'][k], size=9, bbox=dict(fc='white', ec='none', pad=2))
    for a, b, c in zip(ax.flat, ax.flat[1:], panels):  # two panels that share a name: the name once, centred over both, and each one's α below
        if (c, NAME.get('longest_bottom')) != ('longest', NAME[c]): continue
        for q, t in ((a, 'α geometric, 2 to 400'), (b, 'α ×e per head from 2')): q.set_title(t, size=9.5, weight='normal')
        p, q = a.get_position(), b.get_position(); y1 = p.y1 + .3 / high; fig.add_artist(matplotlib.lines.Line2D([p.x0, q.x1], [y1] * 2, color='#c2c2c2', lw=1)); fig.text((p.x0 + q.x1) / 2, y1 + .06 / high, NAME[c], size=9.5, weight='bold', ha='center', va='bottom')
    fig.supxlabel(['False positive rate', 'Recall'][k], size=10, color=MUTE); fig.supylabel(['True positive rate', 'Precision'][k], size=10, color=MUTE)
    save(fig, ['3_roc_all_setups.png', '4_precision_recall_all_setups.png'][k], ['ROC', 'Precision-recall'][k] + ' curves: each setup against the original', 'Blue line in every panel: the original P-NET’s average. Other thick line: that setup’s average; thin lines: its 20 trainings. Dashed line: random guessing%s. 102 test samples, 34 metastatic.' % ['', ' (precision %.2f)' % y.mean()][k])
# 5. AUC of each head
fig, ax = plt.subplots(figsize=(9, 4.3)); fig.subplots_adjust(left=.085, right=.97, bottom=.14, top=.96)
for c, cc, mk, n in (('original', BLUE, 'o', 'Original P-NET'), ('longest', ORANGE, 'o', '   α geometric, 2 to 400'), ('longest_bottom', ORANGE, 's', '   α ×e per head from 2')):
    if c == 'longest': ax.plot([], [], lw=0, label='Idea 7: longest-route layering')  # the name once, its variants below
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
            'p.lede{color:#666;margin:0 0 28px}figure{margin:0 auto 48px;width:fit-content;max-width:100%}figure img{display:block;max-width:100%;height:auto}figcaption{max-width:75ch;margin:10px auto 0;color:#444}'
            'figcaption b{display:block;text-align:center;color:#191919;font-size:17px;margin-bottom:2px}.file{color:#888;font:12px Menlo,monospace}</style></head><body>\n'
            '<h1>P-NET network comparison</h1><p class="lede">Each setup was trained 20 times with different random seeds. Drawn by <span class="file">plot.py</span>.</p>\n')
    for i, (file, t, c) in enumerate(FIGS):
        f.write('<figure id="%s"><img src="%s" alt="%s"><figcaption><b>%s</b>%s <span class="file">%s</span></figcaption></figure>\n' % (file[:-4], file, H.escape(t, True), H.escape(t), H.escape(c), file))
    f.write('</body></html>\n')
pd.DataFrame([dict(setup=c, seed=i, test_auc=S[c][i, 0], test_auprc=S[c][i, 1], test_accuracy=S[c][i, 2], validation_auc=V[c][i, 0], validation_auprc=V[c][i, 1], validation_accuracy=V[c][i, 2]) for c in order + HIDDEN for i in range(len(S[c]))]).round(4).to_csv(HERE + '/scores.csv', index=False)
# test and validation pooled: 204 samples
m = A.TE | A.VA; A.pos, A.neg = np.where(Y[m] == 1)[0], np.where(Y[m] == 0)[0]
for c in order + HIDDEN: q = P[c].mean(1)[:, m]; a, b = q[:, A.pos][:, :, None], q[:, A.neg][:, None, :]; A.T[c] = (a > b) + .5 * (a == b)
for c in order + HIDDEN: print('%-16s pooled AUC %.3f diff %+.3f %s' % (c, A.T[c].mean(), A.T[c].mean() - A.T['original'].mean(), '' if c == 'original' else np.round(A.boot(c, 'original', 3000), 3)))
h = {c: np.array([A.auc(Y[m], q.mean(0)[m]) for q in P[c]]) for c in order + HIDDEN}; print({c: round(v.std(ddof=1), 4) for c, v in h.items()})
