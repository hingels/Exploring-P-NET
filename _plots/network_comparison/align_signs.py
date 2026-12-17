"""Do activations point the same way in every training, and can flipping nodes after training fix it?
Usage: python align_signs.py REPO_FOLDER runs.npz [setups]   (reads runs_weights.npz, which train_networks.py saves beside runs.npz)

tanh(-x) = -tanh(x), so negating a node's incoming weights, its bias and all its outgoing weights changes no prediction.
Genes are flipped so their value follows amplification - deep deletion over the training samples. Mutation isn't used,
because it can inactivate or activate a gene. Genes with no copy-number change in training have nothing to set their
direction, so for them a positive value just means 'mutated';
then, layer by layer, pathways are flipped so their value follows the sum of the (already flipped) nodes that feed them.
"""
import sys, numpy as np
ROOT, RUNS = sys.argv[1:3]; R = np.load(ROOT + '/_reference/pnet_reference.npz'); W = np.load(RUNS.replace('.npz', '_weights.npz')); X = R['x'].astype('f4'); TR = R['is_train']; SEEN = X[TR].sum(0).reshape(-1, 3) > 0
E = [R['edges%d' % i] for i in range(1, 6)]; N = [9229] + [len(R['h%d_pathway_ids' % i]) for i in range(1, 6)]; off = np.concatenate([[0], np.cumsum(N)]); eo = np.concatenate([[0], np.cumsum([len(e) for e in E])])
def dense(i, w): m = np.zeros((N[i], N[i+1]), 'f4'); m[E[i][:, 0], E[i][:, 1]] = w; return m
MASK = [dense(i, 1) for i in range(5)]; WANT = np.where(SEEN[:, 1] | SEEN[:, 2], X[:, 2::3] - X[:, 1::3], X[:, 0::3])
def forward(p):
    w0, b, w, v, c = p; h = [np.tanh((X * w0).reshape(len(X), -1, 3).sum(2) + b[:off[1]])]
    for i in range(5): h.append(np.tanh(h[-1] @ dense(i, w[eo[i]:eo[i+1]]) + b[off[i+1]:off[i+2]]))
    return h, np.mean([1 / (1 + np.exp(-(h[i] @ v[off[i]:off[i+1]] + c[i]))) for i in range(6)], 0)
def align(p, h):
    """The same network with some nodes flipped."""
    w0, b, w, v, c = [a.copy() for a in p]; goal = WANT; s = []
    for i in range(6):
        g = goal[TR]; s.append(np.where(((h[i][TR] - h[i][TR].mean(0)) * (g - g.mean(0))).sum(0) < 0, -1, 1).astype('f4'))
        if i < 5: goal = (h[i] * s[i]) @ MASK[i]
    f = np.concatenate(s); w0 *= np.repeat(s[0], 3); b *= f; v *= f
    for i in range(5): w[eo[i]:eo[i+1]] *= s[i][E[i][:, 0]] * s[i+1][E[i][:, 1]]
    return [w0, b, w, v, c]
def agreement(A):
    """Share of pairs of trainings in which a node rises and falls in the same direction; mean over nodes that vary."""
    use = A.std(1).mean(0) > 1e-3; A = A - A.mean(1, keepdims=True); n = len(A); return (sum(((A[i:i+1] * A[i+1:]).sum(1) > 0).sum(0) for i in range(n)) / (n * (n - 1) / 2))[use].mean()
for c in sys.argv[3].split(',') if len(sys.argv) > 3 else list(dict.fromkeys(k.split('/')[0] for k in W.files)):
    raw, new, change, wrong = [], [], 0, []
    for s in range(len([k for k in W.files if k.startswith(c + '/')]) // 5):
        p = [W['%s/%d/%s' % (c, s, k)] for k in ('w0', 'b', 'w', 'v', 'c')]; h, y = forward(p); q = align(p, h); h2, y2 = forward(q); change = max(change, abs(y - y2).max())
        raw.append([a[TR] for a in h]); new.append([a[TR] for a in h2]); wrong.append([((q[0].reshape(-1, 3) * [0, -1, 1])[:, k] < 0)[SEEN[:, k]].mean() for k in (1, 2)])
    print('%-12s same direction, genes then h1-h5: as trained %s, after flipping %s | largest change in a prediction %.0e | weights still against the rule (deletion, amplification) %s'
          % (c, *[np.round([agreement(np.stack([h[i] for h in H])) for i in range(6)], 2) for H in (raw, new)], change, np.round(np.mean(wrong, 0), 2)), flush=True)
