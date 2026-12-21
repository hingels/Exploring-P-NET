"""One small diagram per setup, drawn beside that setup's row of scores (plot.py), and a legend for each figure.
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
W, H = 12.0, 3.7  # the drawing's size, in its own units
N = {'A': (1.4, 3.0), 'B': (1.4, 1.8), 'P': (3.2, 3.0), 'Q': (3.2, 1.8), "P'": (5.0, 3.0), 'R': (5.0, 1.8), 'T': (6.8, 2.4)}
COLS = [('A', 'B'), ('P', 'Q'), ("P'", 'R'), ('T',)]
EDGES = [('A', 'P'), ('B', 'P'), ('B', 'Q'), ('P', "P'"), ('Q', 'R'), ("P'", 'T'), ('R', 'T')]
PATHWAY_SIGN = {('P', "P'"): '+', ('Q', 'R'): '\u2212', ("P'", 'T'): '+', ('R', 'T'): '+'}  # gene-to-pathway weights stay free
R_, RH, YH, YB = .3, .2, 1.0, .35  # node and head radius; the heads' height, and that of the line their outputs meet on
YHAT, LOSS = (9.1, YB), (8.7, 1.95)
HEAD = [(N[c[0]][0] + .8, YH) for c in COLS]

def _line(ax, a, b, color, lw, r0=R_, r1=R_, ls='-', arrow=True, z=2):
    a, b = np.array(a, float), np.array(b, float); u = (b - a) / np.linalg.norm(b - a); a, b = a + u * r0, b - u * r1
    if arrow: ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=5 + 2 * lw), zorder=z)
    else: ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='round'))
def _cross(ax, xy, color, s=.17, lw=1.6):
    x, y = xy
    for d in (1, -1): ax.add_line(Line2D([x - s, x + s], [y - s * d, y + s * d], color=color, lw=lw, zorder=8, solid_capstyle='round'))
def _setup(ax, w=W, h=H): ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect('equal'); ax.axis('off')
def _yhat(ax, xy, color=None):
    ax.add_patch(Circle(xy, .34, fc=color or 'white', ec=color or BASE, lw=1.1, zorder=6))
    ax.text(*xy, r'$\hat y$', ha='center', va='center', size=8, color='white' if color else '#808080', zorder=7)
def _loss(ax, xy, color=None):
    ax.add_patch(Rectangle((xy[0] - .32, xy[1] - .32), .64, .64, fc=color or 'white', ec=color or BASE, lw=1.1, zorder=6))
    ax.text(*xy, r'$\mathcal{L}$', ha='center', va='center', size=8.5, color='white' if color else '#808080', zorder=7)
def _samples(ax, x, y, color):  # in the loss, a metastatic training sample (filled) counts for more than a primary one (open)
    ax.add_patch(Circle((x, y), .3, fc=color, ec='none', zorder=6)); ax.add_patch(Circle((x, y - .78), .16, fc='white', ec=color, lw=1.2, zorder=6))

def tiny(ax, color, inputs_signed=False, pathway_signed=False, biases=None, weights=False, dropout=False,
         pass_on=False, single=False, unread_copy=False, class_weights=False, loss=False, alpha=None):
    """biases: None (not drawn), 'kept' (gray) or 'cut' (removed). weights: every weight's initial range changes.
    pass_on: P' is no longer a neuron; it passes P on. unread_copy: no head reads P'. loss: draw 𝓛.
    alpha: the single head's loss coefficient, written on its way into 𝓛 (colored if it isn't 631)."""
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
    if biases:  # a bias: a short stub with a dot, into each neuron
        for n, (x, y) in N.items():
            if pass_on and n == "P'": continue
            tip = (x - .4, y + .52); ax.add_line(Line2D([tip[0], x - .17], [tip[1], y + .24], color=BASE, lw=.9, zorder=2)); ax.add_patch(Circle(tip, .08, fc=BASE, ec='none', zorder=3))
            if biases == 'cut': _cross(ax, tip, color, .14, 1.4)
    for n, xy in N.items():
        if pass_on and n == "P'": ax.add_patch(Circle(xy, .1, fc=color, ec='none', zorder=5)); continue
        dropped = dropout and n in ('B', 'Q')
        ax.add_patch(Circle(xy, R_, fc=COPY if n in ('P', "P'") else FILL, ec=BASE, lw=1, zorder=5, alpha=.4 if dropped else 1))
        if dropout and n != 'T': ax.add_patch(Circle(xy, R_ + .13, fc='none', ec=color, lw=1.1, ls=(0, (1.5, 1.2)), zorder=4))
        if dropped: _cross(ax, xy, color, .15, 1.4)
    r0 = lambda n: .1 if pass_on and n == "P'" else R_
    def unread(xy, to, r1): _line(ax, xy, to, color, 1, r0=r0("P'"), r1=r1, ls=(0, (1.5, 1.5)), arrow=False); _cross(ax, tuple(np.array(xy) * .75 + np.array(to) * .25), color)  # near P', clear of R
    if single:  # every node feeds one head, whose output is the prediction
        for n, xy in N.items():
            if n == "P'" and unread_copy: unread(xy, YHAT, .34); continue
            _line(ax, xy, YHAT, color, 1.1, r0=r0(n), r1=.34)
        _yhat(ax, YHAT, color)
        if loss:  # the head's loss term, scaled by its loss coefficient
            to = (10.9, YB); _line(ax, YHAT, to, BASE, 1, r0=.34, r1=.32); _loss(ax, to)
            ax.text((YHAT[0] + to[0]) / 2 + .05, YB + .55, r'$\alpha$=' + alpha, color=color if alpha != '631' else TXT, size=7.5, ha='center', va='center', zorder=9, weight='bold' if alpha != '631' else 'normal')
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
DX, YC, YHEAD = .78, 2.45, .62  # bar spacing; the bars' centre line; the heads' line
bar_h = lambda n: .4 * np.log10(n)      # bar height: log of the layer's node count
dot_r = lambda a: max(.035, .045 * np.log10(a / .001))  # head radius: grows linearly with log α (never below a visible dot)
def layering(ax, c, color):
    """Each layer as a bar centred on one line (height: log of its node count), with its head below, sized by its loss coefficient α."""
    _setup(ax); long = c != 'original'
    for j, (n, a) in enumerate(zip(LAYERS[long], ALPHAS[c])):
        x = .45 + j * DX; h = bar_h(n)
        ax.add_patch(Rectangle((x - .25, YC - h / 2), .5, h, fc=color if long else BASE, ec='none'))
        ax.add_line(Line2D([x, x], [YC - h / 2, YHEAD], color=BASE, lw=.6, zorder=1))
        ax.add_patch(Circle((x, YHEAD), dot_r(a), fc=color if long else BASE, ec='white', lw=.6, zorder=3))

def draw(ax, c, color, group):
    """The diagram for setup c, in the figure of the given group."""
    if group == 'longest': return layering(ax, c, color)
    k = dict(class_weights=dict(class_weights=True), initial_weights=dict(weights=True), both=dict(class_weights=True, weights=True), dropout=dict(dropout=True),
             carry=dict(pass_on=True), skip=dict(pass_on=True, unread_copy=True),
             signed_copy=dict(inputs_signed=True, biases='kept'), levels=dict(inputs_signed=True, pathway_signed=True, biases='cut'),
             levels_bias=dict(inputs_signed=True, pathway_signed=True, biases='kept'), no_bias=dict(biases='cut'),
             single_head=dict(single=True, alpha='631'), single_head_low=dict(single=True, alpha='63.1'), single_head_high=dict(single=True, alpha='6310'),
             single_first=dict(single=True, unread_copy=True, alpha='631'), single_skip=dict(single=True, pass_on=True, unread_copy=True, alpha='631')).get(c, {})
    if group == 'signs': k.setdefault('biases', 'kept')
    if group in ('fixes', 'single'): k['loss'] = True
    return tiny(ax, color, **k)

# ---- the legend: a small glyph and a short label per entry ----
def legend(ax, group, color):
    """Draw the legend for a group's figure in ax; 1 unit = 0.26 in, as in the diagrams."""
    f = ax.figure; b = ax.get_position(); wu, hu = b.width * f.get_figwidth() / .26, b.height * f.get_figheight() / .26
    _setup(ax, wu, hu); y = [hu - .4]
    def row(glyph, text, lines=1):
        h = .62 * lines; glyph(1.0, y[0] - min(h, 1.3) / 2); ax.text(2.0, y[0], text, size=8.5, color=TXT, va='top', ha='left', linespacing=1.2); y[0] -= max(h, .7) + .35
    def head(text): y[0] -= .2; ax.text(.2, y[0], text, size=9, weight='bold', color='#191919', va='top'); y[0] -= 1.0
    node = lambda fill: (lambda x, yy: ax.add_patch(Circle((x, yy), R_, fc=fill, ec=BASE, lw=1, zorder=5)))
    bar = lambda c, h=.6: (lambda x, yy: ax.add_patch(Rectangle((x - .25, yy - h / 2), .5, h, fc=c, ec='none')))
    if group == 'longest':
        head('Axes (every row)')
        x0, y0 = .5, y[0] - 1.9
        _line(ax, (x0, y0), (x0 + 2.6, y0), TXT, 1, r0=0, r1=0); ax.text(x0 + 2.8, y0, 'Layer, from the\ngenes to the top', size=8.5, color=TXT, va='center', linespacing=1.2)
        _line(ax, (x0, y0), (x0, y0 + 2.0), TXT, 1, r0=0, r1=0); ax.text(x0 + .35, y0 + 1.5, 'Nodes in the layer\n(bar height, log scale)', size=8.5, color=TXT, va='center', linespacing=1.2)
        y[0] = y0 - .9; head('Head size: loss coefficient \u03b1')
        for a, t in ((.01, '0.01'), (1, '1'), (100, '100'), (1e4, '10,000'), (3e5, '300,000')):
            r = dot_r(a); y[0] -= max(0, r - .25); ax.add_patch(Circle((1.0, y[0]), r, fc=BASE, ec='none')); ax.text(2.0, y[0], '\u03b1 = ' + t, size=8.5, color=TXT, va='center'); y[0] -= max(.7, r + .45)
        ax.text(.2, y[0] + .1, 'Radius grows linearly with\nlog \u03b1 (the area does not)', size=8, color=TXT, va='top', linespacing=1.2); y[0] -= 1.2
        head('Color'); row(bar(BASE), 'Original P-NET: 6 layers'); row(bar(color), 'Longest-route layering:\n13 layers', 2)
        return
    head('The network')
    row(node(FILL), 'Gene or pathway node')
    row(node(COPY), 'A pathway and its repeat\nin the next layer', 2)
    if group == 'signs':
        row(lambda x, yy: [_line(ax, (x - .6, yy + d), (x + .1, yy), BASE, .9, r0=0, r1=0) for d in (.3, 0, -.3)], 'A gene\u2019s inputs, top down:\nmutation, deletion,\namplification', 3)
        row(lambda x, yy: (ax.add_line(Line2D([x - .3, x + .1], [yy + .25, yy - .1], color=BASE, lw=.9)), ax.add_patch(Circle((x - .3, yy + .25), .08, fc=BASE, ec='none'))), 'Bias')
    row(lambda x, yy: ax.add_patch(Circle((x, yy), RH, fc=BASE, ec='none')), 'Head (one per layer)')
    row(lambda x, yy: _yhat(ax, (x, yy)), 'Prediction: the mean\nof the heads\u2019 outputs', 2)
    if group in ('fixes', 'single'):
        row(lambda x, yy: _loss(ax, (x, yy)), 'Training loss: a term per\nhead, scaled by its loss\ncoefficient \u03b1. Not used to\npredict, validate or test', 4)
    head('Changes')
    row(lambda x, yy: _line(ax, (x - .5, yy), (x + .5, yy), color, 1.5, r0=0, r1=0), 'Changed')
    row(lambda x, yy: _cross(ax, (x, yy), color), 'Removed')
    if group == 'fixes':
        row(lambda x, yy: _line(ax, (x - .5, yy), (x + .5, yy), color, 1.5, r0=0, r1=0), 'Every weight: initial\nrange from its node\u2019s inputs', 2)
        row(lambda x, yy: (ax.add_patch(Circle((x - .25, yy), .3, fc=color, ec='none')), ax.add_patch(Circle((x + .45, yy), .16, fc='white', ec=color, lw=1.2))), 'Class weights: in the loss,\na metastatic training sample\n(filled) counts \u00d71.52, a\nprimary one (open) \u00d70.75', 4)
        row(lambda x, yy: ax.add_patch(Circle((x, yy), R_ + .13, fc='none', ec=color, lw=1.1, ls=(0, (1.5, 1.2)))), 'Dropout, in training only:\neach step drops some\nnodes\u2019 outputs (faded, \u00d7)', 3)
    if group == 'repeats':
        row(lambda x, yy: (_line(ax, (x - .6, yy), (x - .08, yy), color, 1.5, r0=0, r1=0), ax.add_patch(Circle((x, yy), .1, fc=color, ec='none'))), 'The repeat passes its\npathway\u2019s value on: no\nweight, bias or tanh', 3)
    if group == 'signs':
        row(lambda x, yy: ax.text(x, yy, '\u2212 +', color=color, size=10, weight='bold', ha='center', va='center'), 'Weight forced \u2264 0 or \u2265 0')
    if group == 'single':
        row(lambda x, yy: _yhat(ax, (x, yy), color), 'One head reads every node;\nits output is the prediction', 2)
        row(lambda x, yy: ax.text(x, yy, r'$\alpha$', color=color, size=11, ha='center', va='center'), 'Its loss coefficient: scales\nits loss term in training,\nnot the prediction', 3)
