import sys, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap, precision_recall_curve
"""Scores of every training, and 95% ranges for the differences. Usage: python analyze.py REPO_FOLDER runs.npz"""
ROOT, RUNS = sys.argv[1:3]
R = np.load(ROOT + '/_reference/pnet_reference.npz'); Y = R['y'].astype(int); TR, TE, VA = R['is_train'], R['is_test'], R['is_validation']
Z = np.load(RUNS); CF = list(dict.fromkeys(k.split('/')[0] for k in Z.files if not k.startswith('layers_'))); P = {c: np.stack([Z[k] for k in Z.files if k.startswith(c + '/')]) for c in CF}  # seeds x heads x samples
def threshold(y, p):
    a, b, t = precision_recall_curve(y, p); f = 2 * a * b / np.maximum(a + b, 1e-12); return t[min(np.argmax(f), len(t) - 1)]
def scores(p, m): return auc(Y[m], p[m]), ap(Y[m], p[m]), ((p[m] >= threshold(Y[TR], p[TR])) == Y[m]).mean()
S = {c: np.array([scores(q.mean(0), TE) for q in P[c]]) for c in CF}; V = {c: np.array([scores(q.mean(0), VA) for q in P[c]]) for c in CF}
pos, neg = np.where(Y[TE] == 1)[0], np.where(Y[TE] == 0)[0]
T = {c: (lambda q: (q[:, pos][:, :, None] > q[:, neg][:, None, :]) + .5 * (q[:, pos][:, :, None] == q[:, neg][:, None, :]))(P[c].mean(1)[:, TE]) for c in CF}
def boot(a, b, n=4000):
    r = np.random.RandomState(0); out = []
    ta, tb = T[a].astype('f4'), T[b].astype('f4')
    for _ in range(n):
        wp = np.bincount(r.randint(len(pos), size=len(pos)), minlength=len(pos)) / len(pos); wn = np.bincount(r.randint(len(neg), size=len(neg)), minlength=len(neg)) / len(neg)
        sa, sb = r.randint(len(ta), size=len(ta)), r.randint(len(tb), size=len(tb)); f = lambda t: (np.einsum('spn,p,n->s', t, wp, wn, optimize=True))
        out.append(f(ta)[sa].mean() - f(tb)[sb].mean())
    return np.percentile(out, [2.5, 97.5])
if __name__ == '__main__':
    print('samples: test %d (%d metastatic), validation %d; seeds' % (TE.sum(), Y[TE].sum(), VA.sum()), {c: len(P[c]) for c in CF})
    for c in CF:
        a = S[c]; d = a.mean(0) - S['original'].mean(0); se = np.sqrt(a.var(0, ddof=1) / len(a) + S['original'].var(0, ddof=1) / len(a))
        print('%-16s AUC %.3f sd %.3f [%.3f-%.3f] AUPRC %.3f sd %.3f acc %.3f sd %.3f | val AUC %.3f AUPRC %.3f | train AUC %.3f | AUC diff %+.3f (t %.1f) test-sample+seed 95%% %s' % ((c, a[:, 0].mean(), a[:, 0].std(ddof=1), a[:, 0].min(), a[:, 0].max(), a[:, 1].mean(), a[:, 1].std(ddof=1), a[:, 2].mean(), a[:, 2].std(ddof=1), V[c][:, 0].mean(), V[c][:, 1].mean(), np.mean([auc(Y[TR], q.mean(0)[TR]) for q in P[c]]), d[0], d[0] / se[0] if c != 'original' else 0, '' if c == 'original' else np.round(boot(c, 'original'), 3))))
        print('   heads AUC', np.round([np.mean([auc(Y[TE], q[k][TE]) for q in P[c]]) for k in range(P[c].shape[1])], 3), '| ensemble of seeds %.3f' % auc(Y[TE], P[c].mean((0, 1))[TE]), '| NaN', np.isnan(P[c]).any())
    for d in sorted(glob.glob(ROOT + '/_logs/p1000/pnet/*/P-net_ALL_testing.csv')):
        t = pd.read_csv(d, index_col=0); names = set(R['sample_names'][TE]); t = t[t.index.isin(names)]; print(d.split('/')[-2].replace('onsplit_average_reg_10_tanh_large_testing', '') or '(none)', len(t), '%.3f' % auc(t['y'], t['pred_scores']), list(t.columns))
