"""One small diagram per setup, drawn beside that setup's row of scores (plot.py). The part of the network a setup
leaves alone is light gray; what it changes is in the setup's color, and what it removes is marked with a colored ×.

The tiny network: genes A (top) and B, each with three inputs (mutation, deletion, amplification); pathways P and Q;
P's copy P' (P-NET repeats a pathway in every layer between its genes and its parent; P and P' share a fill) and R;
the top pathway T. Each layer has its own head, and the prediction ŷ is the mean of the heads."""
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D
BASE, FILL, COPY = '#b3b3b3', 'white', '#e4e4e4'
W, H = 11.0, 3.7  # the drawing's size, in its own units
N = {'A': (1.4, 3.0), 'B': (1.4, 1.8), 'P': (3.2, 3.0), 'Q': (3.2, 1.8), "P'": (5.0, 3.0), 'R': (5.0, 1.8), 'T': (6.8, 2.4)}
COLS = [('A', 'B'), ('P', 'Q'), ("P'", 'R'), ('T',)]
EDGES = [('A', 'P'), ('B', 'P'), ('B', 'Q'), ('P', "P'"), ('Q', 'R'), ("P'", 'T'), ('R', 'T')]
PATHWAY_SIGN = {('P', "P'"): '+', ('Q', 'R'): '\u2212', ("P'", 'T'): '+', ('R', 'T'): '+'}  # gene-to-pathway weights stay free
R_, RH, YH, YHAT = .3, .2, .55, (9.1, .55)
HEAD = [(N[c[0]][0] + .8, YH) for c in COLS]

def _line(ax, a, b, color, lw, r0=R_, r1=R_, ls='-', arrow=True, z=2):
    a, b = np.array(a, float), np.array(b, float); u = (b - a) / np.linalg.norm(b - a); a, b = a + u * r0, b - u * r1
    if arrow: ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=5 + 2 * lw), zorder=z)
    else: ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z))
def _cross(ax, xy, color, s=.17, lw=1.6):
    x, y = xy
    for d in (1, -1): ax.add_line(Line2D([x - s, x + s], [y - s * d, y + s * d], color=color, lw=lw, zorder=8, solid_capstyle='round'))
def _setup(ax): ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')

def tiny(ax, color, inputs_signed=False, pathway_signed=False, biases=None, weights=False, dropout=False,
         pass_on=False, single=False, unread_copy=False, class_weights=False, tag=None):
    """biases: None (not drawn), 'kept' (gray) or 'cut' (removed). weights: every weight's initial value changes.
    pass_on: P' is no longer a neuron; it passes P on. unread_copy: no head reads P'. tag: a note by ŷ."""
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
    if single:  # every node feeds one head, which gives the prediction
        for n, xy in N.items():
            if n == "P'" and unread_copy: unread(xy, YHAT, .34); continue
            _line(ax, xy, YHAT, color, 1.1, r0=r0(n), r1=.34)
        ax.add_patch(Circle(YHAT, .34, fc=color, ec='none', zorder=6))
    else:  # a head per layer, then their mean
        for i, c in enumerate(COLS):
            for n in c:
                if n == "P'" and unread_copy: unread(N[n], HEAD[i], RH); continue
                _line(ax, N[n], HEAD[i], BASE, .8, r0=r0(n), r1=RH)
            ax.add_patch(Circle(HEAD[i], RH, fc=BASE, ec='none', zorder=6))
        ax.add_line(Line2D([HEAD[0][0], YHAT[0] - .34], [YH, YH], color=BASE, lw=.9, zorder=3))
        ax.add_patch(Circle(YHAT, .34, fc='white', ec=BASE, lw=1.1, zorder=6))
    ax.text(*YHAT, r'$\hat y$', ha='center', va='center', size=8, color='white' if single else '#808080', zorder=7)
    if class_weights:  # in the loss, a metastatic sample (filled) counts for more than a primary one (open)
        x, y = YHAT[0] + .85, YHAT[1] + .05
        ax.add_patch(Circle((x, y), .3, fc=color, ec='none', zorder=6)); ax.add_patch(Circle((x + .75, y), .16, fc='white', ec=color, lw=1.2, zorder=6))
    if tag: ax.text(YHAT[0] + .5, YHAT[1], tag, color=color, size=8, weight='bold', ha='left', va='center', zorder=9)

LAYERS = {False: [9229, 1387, 1066, 447, 147, 26], True: [9229, 1544, 1544, 1542, 1542, 1541, 1536, 1505, 1390, 1057, 445, 146, 26]}
K = np.arange(13)
ALPHAS = {'original': [2, 7, 20, 54, 148, 400], 'longest': 2 * 200 ** (K / 12), 'longest_bottom': 2 * np.exp(K), 'longest_top': 400 * np.exp(K - 12)}
def layering(ax, c, color):
    """Each layer as a bar (height: log of its node count) with its head below, sized by the head's loss coefficient α."""
    _setup(ax); long = c != 'original'
    for j, (n, a) in enumerate(zip(LAYERS[long], ALPHAS[c])):
        x = .45 + j * .78; h = .45 * np.log10(n); y0 = 1.5  # bars stand on a common baseline
        ax.add_patch(Rectangle((x - .25, y0), .5, h, fc=color if long else BASE, ec='none'))
        ax.add_line(Line2D([x, x], [y0, .7], color=BASE, lw=.6, zorder=1))
        ax.add_patch(Circle((x, .7), .03 + .045 * np.log10(a / .001), fc=color if long else BASE, ec='white', lw=.6, zorder=3))

def draw(ax, c, color, group):
    """The diagram for setup c, in a figure of the given group ('longest' draws layers instead of the tiny network)."""
    if group == 'longest': return layering(ax, c, color)
    k = dict(class_weights=dict(class_weights=True), initial_weights=dict(weights=True), both=dict(class_weights=True, weights=True), dropout=dict(dropout=True),
             carry=dict(pass_on=True), skip=dict(pass_on=True, unread_copy=True),
             signed_copy=dict(inputs_signed=True, biases='kept'), levels=dict(inputs_signed=True, pathway_signed=True, biases='cut'),
             levels_bias=dict(inputs_signed=True, pathway_signed=True, biases='kept'), no_bias=dict(biases='cut'),
             single_head=dict(single=True), single_head_low=dict(single=True, tag='\u00d70.1'), single_head_high=dict(single=True, tag='\u00d710'),
             single_first=dict(single=True, unread_copy=True), single_skip=dict(single=True, pass_on=True, unread_copy=True))
    kw = k.get(c, dict(biases='kept') if group == 'signs' else {})
    return tiny(ax, color, **kw)
