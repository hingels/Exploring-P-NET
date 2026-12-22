"""One small diagram per named setup, drawn beside its scores (plot.py), and a legend for each figure.
The part of the network a setup leaves alone is light gray; what it changes is in the setup's color, and what it
removes is marked with a colored ×.

The tiny network: genes A (top) and B, each with three inputs (mutation, deletion, amplification); pathways P and Q;
P's repeat P' (P-NET repeats a pathway in every layer between its genes and its parent; P and P' share a fill) and R;
the top pathway T. Each layer has its own head; the heads' outputs meet on a line below them, which ends in the
prediction ŷ, their mean. 𝓛 is the training loss: one term per head, scaled by the head's loss coefficient α."""
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D
BASE, FILL, COPY, TXT = '#b3b3b3', 'white', '#e4e4e4', '#555555'
W, H = 11.3, 3.7  # the drawing's size, in its own units
N = {'A': (1.4, 3.0), 'B': (1.4, 1.8), 'P': (3.2, 3.0), 'Q': (3.2, 1.8), "P'": (5.0, 3.0), 'R': (5.0, 1.8), 'T': (6.8, 2.4)}
COLS = [('A', 'B'), ('P', 'Q'), ("P'", 'R'), ('T',)]
EDGES = [('A', 'P'), ('B', 'P'), ('B', 'Q'), ('P', "P'"), ('Q', 'R'), ("P'", 'T'), ('R', 'T')]
PATHWAY_SIGN = {('P', "P'"): '+', ('Q', 'R'): '\u2212', ("P'", 'T'): '+', ('R', 'T'): '+'}  # gene-to-pathway weights stay free
R_, RH, YH, YB = .3, .2, 1.0, .4  # node and head radius; the heads' height, and that of the line their outputs meet on
NEW, RN = (3.2, 2.4), .19  # the pathway that Erratum 2's fix adds, between P and Q
YHAT, LOSS = (9.1, YB), (8.7, 1.95)
HEAD = [(N[c[0]][0] + .8, YH) for c in COLS]

def _line(ax, a, b, color, lw, r0=R_, r1=R_, ls='-', arrow=True, z=2):
    a, b = np.array(a, float), np.array(b, float); u = (b - a) / np.linalg.norm(b - a); a, b = a + u * r0, b - u * r1
    if arrow: ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=5 + 2 * lw), zorder=z)
    else: ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='round'))
def _cross(ax, xy, color, s=.17, lw=1.6):
    x, y = xy
    for d in (1, -1): ax.add_line(Line2D([x - s, x + s], [y - s * d, y + s * d], color=color, lw=lw, zorder=8, solid_capstyle='round', clip_on=False))
def _setup(ax, w=W, h=H): ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect('equal'); ax.axis('off')
def _yhat(ax, xy, color=None):
    ax.add_patch(Circle(xy, .34, fc=color or 'white', ec=color or BASE, lw=1.1, zorder=6))
    ax.text(*xy, r'$\hat y$', ha='center', va='center', size=8, color='white' if color else '#808080', zorder=7)
def _loss(ax, xy, color=None):
    ax.add_patch(Rectangle((xy[0] - .32, xy[1] - .32), .64, .64, fc=color or 'white', ec=color or BASE, lw=1.1, zorder=6))
    ax.text(*xy, r'$\mathcal{L}$', ha='center', va='center', size=8.5, color='white' if color else '#808080', zorder=7)

def tiny(ax, color, inputs_signed=False, pathway_signed=False, biases=None, weights=False, dropout=False,
         pass_on=False, single=False, unread_copy=False, class_weights=False, loss=False, alpha=None, new=False):
    """biases: None (not drawn), 'kept' (gray) or 'cut' (removed). weights: every weight's initial range changes.
    new: a pathway the original leaves out, with its connections.
    pass_on: P' is no longer a neuron; it passes P on. unread_copy: no head reads P'. loss: draw 𝓛.
    alpha: the single head's loss coefficient, written on its way into 𝓛 (None: it varies, so a colored α)."""
    _setup(ax); hl = lambda on: (color, 1.5) if on else (BASE, .9)
    for g in 'AB':  # each gene's three inputs: mutation, deletion, amplification
        x, y = N[g]
        for d, s in zip((.4, 0, -.4), ('', '\u2212', '+')):
            _line(ax, (.55, y + d), (x, y), *hl(weights or (inputs_signed and s)), r0=0)
            if inputs_signed and s: ax.text(.3, y + d, s, color=color, size=10, weight='bold', ha='center', va='center', zorder=9)
    for a, b in EDGES:
        _line(ax, N[a], N[b], *hl(weights or (pass_on and (a, b) == ('P', "P'"))), r0=.1 if pass_on and a == "P'" else R_, r1=.1 if pass_on and b == "P'" else R_)
        if pathway_signed and (a, b) in PATHWAY_SIGN:
            x, y = (np.array(N[a]) + N[b]) / 2; ax.text(x - .05, y + .32, PATHWAY_SIGN[(a, b)], color=color, size=10, weight='bold', ha='center', va='center', zorder=9)
    if biases:  # a bias: a short stub with a dot, into each neuron from above (upright, so the legs of the × don't cover it)
        for n, (x, y) in N.items():
            if pass_on and n == "P'": continue
            tip = (x, y + .66); ax.add_line(Line2D([x, x], [tip[1], y + R_], color=BASE, lw=1.1, zorder=2, clip_on=False)); ax.add_patch(Circle(tip, .08, fc=BASE, ec='none', zorder=3, clip_on=False))
            if biases == 'cut': _cross(ax, tip, color, .14, 1.4)
    for n, xy in N.items():
        if pass_on and n == "P'": ax.add_patch(Circle(xy, .1, fc=color, ec='none', zorder=5)); continue
        dropped = dropout and n in ('B', 'Q')
        ax.add_patch(Circle(xy, R_, fc=COPY if n in ('P', "P'") else FILL, ec=BASE, lw=1, zorder=5, alpha=.4 if dropped else 1))
        if dropout and n != 'T': ax.add_patch(Circle(xy, R_ + .13, fc='none', ec=color, lw=1.1, ls=(0, (1.5, 1.2)), zorder=4))
        if dropped: _cross(ax, xy, color, .15, 1.4)
    if new:
        for n in 'AB': _line(ax, N[n], NEW, color, 1.5, r1=RN)
        _line(ax, NEW, N['R'], color, 1.5, r0=RN); _line(ax, NEW, HEAD[1], color, .8, r0=RN, r1=RH); ax.add_patch(Circle(NEW, RN, fc=color, ec='none', zorder=6))
    r0 = lambda n: .1 if pass_on and n == "P'" else R_
    def unread(xy, to, r1): _line(ax, xy, to, color, 1, r0=r0("P'"), r1=r1, ls=(0, (1.5, 1.5)), arrow=False); _cross(ax, tuple(np.array(xy) * .75 + np.array(to) * .25), color)  # near P', clear of R
    if single:  # every node feeds one head, whose output is the prediction
        for n, xy in N.items():
            if n == "P'" and unread_copy: unread(xy, YHAT, .34); continue
            _line(ax, xy, YHAT, color, 1.1, r0=r0(n), r1=.34)
        _yhat(ax, YHAT, color)
        if loss:  # the head's loss term, scaled by its loss coefficient
            to = (10.9, YB); _line(ax, YHAT, to, BASE, 1, r0=.34, r1=.32); _loss(ax, to)
            ax.text((YHAT[0] + to[0]) / 2 + .05, YB + .78, '\u03b1=' + alpha if alpha else '\u03b1', color=TXT if alpha else color, size=8.5 if alpha else 13, ha='center', va='center', zorder=9, weight='normal' if alpha else 'bold')
    else:  # a head per layer; their outputs meet below them and go on to the prediction, their mean
        for i, c in enumerate(COLS):
            for n in c:
                if n == "P'" and unread_copy: unread(N[n], HEAD[i], RH); continue
                _line(ax, N[n], HEAD[i], BASE, .8, r0=r0(n), r1=RH)
            ax.add_patch(Circle(HEAD[i], RH, fc=BASE, ec='none', zorder=6))
            ax.add_line(Line2D([HEAD[i][0]] * 2, [YH - RH, YB], color=BASE, lw=.9, zorder=3))
            if loss: _line(ax, HEAD[i], LOSS, color if class_weights else BASE, .7, r0=RH, r1=.36, arrow=False, z=1)
        ax.add_line(Line2D([HEAD[0][0], YHAT[0] - .34], [YB, YB], color=BASE, lw=.9, zorder=3)); _yhat(ax, YHAT)
        if loss: _loss(ax, LOSS, color if class_weights else None)
        if class_weights: ax.add_patch(Circle((LOSS[0] + .85, LOSS[1]), .3, fc=color, ec='none', zorder=6)); ax.add_patch(Circle((LOSS[0] + 1.55, LOSS[1]), .16, fc='white', ec=color, lw=1.2, zorder=6))

LAYERS = {False: [9229, 1387, 1066, 447, 147, 26], True: [9229, 1544, 1544, 1542, 1542, 1541, 1536, 1505, 1390, 1057, 445, 146, 26]}
K = np.arange(13)
ALPHAS = {'original': [2, 7, 20, 54, 148, 400], 'longest': 2 * 200 ** (K / 12), 'longest_bottom': 2 * np.exp(K), 'longest_top': 400 * np.exp(K - 12)}
DX, YC, YHEAD = .78, 2.55, .85  # bar spacing; the bars' centre line; the heads' line
bar_h = lambda n: .4 * np.log10(n)      # bar height: log of the layer's neuron count
dot_r = lambda a: max(.035, .045 * np.log10(a / .001))  # head radius: grows linearly with log α (never below a visible dot)
X = lambda j: .45 + j * DX  # a layer's column
def _bars(ax, sizes, yc, end):
    """Each layer as a bar centred on yc (height: log of its neuron count), with a line down to end."""
    for j, n in enumerate(sizes):
        h = bar_h(n); ax.add_patch(Rectangle((X(j) - .25, yc - h / 2), .5, h, fc=BASE, ec='none')); ax.add_line(Line2D([X(j)] * 2, [yc - h / 2, end], color=BASE, lw=.7, zorder=1))
def _heads(ax, alphas, y):  # a head per layer, sized by its loss coefficient
    for j, a in enumerate(alphas): ax.add_patch(Circle((X(j), y), dot_r(a), fc=BASE, ec='white', lw=.6, zorder=3))
def _vdots(ax, n, y):  # an ellipsis going down from y, in each of n columns
    for j in range(n):
        for d in (0, .19, .38): ax.add_patch(Circle((X(j), y - d), .05, fc=TXT, ec='none', zorder=3))
def layering_variants(ax, cs, ys):
    """Setups cs, which share their layers: the bars once, above the first setup's heads, and beside each setup's scores
    (at heights ys, in inches from the bottom of ax) an ellipsis in each line, which ends in that setup's head."""
    w, h = ax.get_position().size * ax.figure.get_size_inches(); u = w / W; _setup(ax, W, h / u); ys = [y / u for y in ys]; n = len(LAYERS[True])
    _bars(ax, LAYERS[True], ys[0] + 2.3, ys[0] + 1.2)
    for c, y in zip(cs, ys):
        _vdots(ax, n, y + 1); _heads(ax, ALPHAS[c], y - .35)
        for j in range(n): ax.add_line(Line2D([X(j)] * 2, [y + .42, y - .35], color=BASE, lw=.7, zorder=1))

def axes_key(ax):
    """What the bars' height and order mean, in the space to the right of the original network's six bars."""
    x, y = 5.7, 1.45
    for tip in ((x + 5, y), (x, y + 1.9)): _line(ax, (x, y), tip, TXT, 1, r0=0, r1=0)
    ax.text(x + .3, y + 1.5, 'Neurons (log scale)', size=10, color=TXT, va='center'); ax.text(x, y - .5, 'Layer (genes to top)', size=10, color=TXT, va='center')

def size_key(ax):
    """Example head sizes, at the diagrams' scale (ax must have the same units per inch)."""
    h = ax.get_position().height * ax.figure.get_figheight() / (ax.get_position().width * ax.figure.get_figwidth() / W); _setup(ax, W, h)
    ax.text(.2, h - .5, 'Head radius (log \u03b1), for \u03b1 =', size=10, color=TXT, va='center')
    for x, a, t in ((.7, .01, '0.01'), (2.5, 1, '1'), (4.4, 100, '100'), (6.9, 1e4, '10,000'), (9.8, 3e5, '300,000')):
        ax.add_patch(Circle((x, h - 1.6), dot_r(a), fc=BASE, ec='none')); ax.text(x, h - 2.6, t, size=10, color=TXT, ha='center', va='center')

def draw(ax, c, color, group, varied=False):
    """The diagram for setup c, in the figure of the given group. varied: it stands for several setups that differ only in α, which is marked."""
    if group == 'longest': _setup(ax); _bars(ax, LAYERS[False], YC, YHEAD); _heads(ax, ALPHAS[c], YHEAD); return  # the original; for the others, layering_variants
    k = dict(class_weights=dict(class_weights=True), initial_weights=dict(weights=True), both=dict(class_weights=True, weights=True), dropout=dict(dropout=True), pathways=dict(new=True),
             dropout_class=dict(dropout=True, class_weights=True), dropout_initial=dict(dropout=True, weights=True), all_fixes=dict(dropout=True, class_weights=True, weights=True),
             carry=dict(pass_on=True), skip=dict(pass_on=True, unread_copy=True),
             signed_copy=dict(inputs_signed=True, biases='kept'), levels=dict(inputs_signed=True, pathway_signed=True, biases='cut'),
             levels_bias=dict(inputs_signed=True, pathway_signed=True, biases='kept'), no_bias=dict(biases='cut'),
             single_head=dict(single=True, alpha='631'),
             single_first=dict(single=True, unread_copy=True, alpha='631'), single_skip=dict(single=True, pass_on=True, unread_copy=True, alpha='631')).get(c, {})
    if varied: k['alpha'] = None
    if group == 'signs': k.setdefault('biases', 'kept')
    if group in ('fixes', 'single'): k['loss'] = True
    return tiny(ax, color, **k)

# ---- the legend: only what the row names, the α lines and the caption don't already say ----
def legend(ax, group, color, unit):
    """Draw the legend for a group's figure in ax, left to right, starting a new line when one is full.
    unit: inches per unit in the diagrams; the legend uses the same, so its symbols and head sizes match theirs."""
    f = ax.figure; b = ax.get_position(); wu, hu = b.width * f.get_figwidth() / unit, b.height * f.get_figheight() / unit
    _setup(ax, wu, hu); at = [.05, hu - .7]; rd = f.canvas.get_renderer()
    text = lambda x, yy, t, **k: ax.text(x, yy, t, **dict(dict(size=10, color=TXT, va='center'), **k))
    wide = lambda t: t.get_window_extent(rd).width / f.dpi / unit
    def row(glyph, t, g=.5):  # g: half the symbol's width
        tx = text(0, 0, t); w = 2 * g + .25 + wide(tx)
        if at[0] + w > wu: at[0] = .05; at[1] -= 1.25
        glyph(at[0] + g, at[1]); tx.set_position((at[0] + 2 * g + .25, at[1])); at[0] += w + .55
    circle = lambda r, **k: (lambda x, yy: ax.add_patch(Circle((x, yy), r, **k)))
    row(circle(R_, fc=FILL, ec=BASE, lw=1), 'Gene or pathway', R_)
    row(circle(R_, fc=COPY, ec=BASE, lw=1), 'Pathway and its repeat', R_)
    if group == 'signs':
        row(lambda x, yy: [_line(ax, (x - .5, yy + d), (x + .4, yy), BASE, .9, r0=0, r1=0) for d in (.35, 0, -.35)], 'Mutation, deletion, amplification')
        row(lambda x, yy: (ax.add_line(Line2D([x, x], [yy + .2, yy - .2], color=BASE, lw=1.1)), circle(.08, fc=BASE, ec='none')(x, yy + .2)), 'Bias', .1)
    row(circle(RH, fc=BASE, ec='none'), 'Head', RH)
    row(lambda x, yy: _yhat(ax, (x, yy)), 'Prediction', .34)
    if group in ('fixes', 'single'): row(lambda x, yy: _loss(ax, (x, yy)), 'Training loss', .34)
    if group == 'fixes':
        row(circle(RN, fc=color, ec='none'), 'Added pathway', RN)
        row(lambda x, yy: _line(ax, (x - .5, yy), (x + .5, yy), color, 1.5, r0=0, r1=0), 'New initial range')
        row(lambda x, yy: (circle(.3, fc=color, ec='none')(x - .25, yy), circle(.16, fc='white', ec=color, lw=1.2)(x + .39, yy)), 'Class weight: metastatic, primary', .55)
        row(circle(R_ + .13, fc='none', ec=color, lw=1.1, ls=(0, (1.5, 1.2))), 'Dropout', .43)
        row(lambda x, yy: _cross(ax, (x, yy), color, .15, 1.4), 'Dropped in this step', .2)
        return
    if group in ('repeats', 'single'):
        row(lambda x, yy: (_line(ax, (x - .5, yy), (x + .4, yy), color, 1.5, r0=0, r1=.1), circle(.1, fc=color, ec='none')(x + .4, yy)), 'Value passed on')
    if group == 'signs': row(lambda x, yy: text(x, yy, '\u2212 +', color=color, weight='bold', ha='center'), 'Forced sign')
    row(lambda x, yy: _cross(ax, (x, yy), color), 'Removed', .2)
    if group == 'single': row(lambda x, yy: text(x, yy, '\u03b1', color=color, size=13, weight='bold', ha='center'), 'Varied loss coefficient', .2)
