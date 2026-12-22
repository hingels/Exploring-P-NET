"""Fast P-NET trainer (Numba, edge lists, hand-written backpropagation) used to compare networks over many seeds.
SPOILER for anyone reimplementing P-NET: this contains the backpropagation.

Needs _reference/pnet_reference.npz (see _reference/README.md). From the top-level folder:
    python _plots/network_comparison/train_networks.py . check                       # compare with the reference
    python _plots/network_comparison/train_networks.py . original,longest 20 runs.npz  # 20 trainings of each setup
CONFIGS lists the setups. analyze.py and plot.py read the result.
"""
import sys, json, math, time, numpy as np, numba as nb
from os.path import dirname, realpath; sys.path.insert(0, dirname(realpath(__file__))); from sign_masks import sign_masks
from concurrent.futures import ProcessPoolExecutor
ROOT = sys.argv[1]; f4 = np.float32
R = np.load(ROOT + '/_reference/pnet_reference.npz'); X = R['x'].astype(f4); Y = R['y'].astype(f4); TR, TE, VA = R['is_train'], R['is_test'], R['is_validation']
def network(name):
    if name == 'original': return [R['edges%d' % i].astype(np.int64) for i in range(1, 6)], [9229] + [len(R['h%d_pathway_ids' % i]) for i in range(1, 6)]
    L = json.load(open(ROOT + '/_plots/layer_map/pnet_graph.json')); L = L if name == 'fixed' else L[name]; pos = {g: i for i, g in enumerate(R['gene_names'])}
    E = [np.array(e, np.int64).reshape(-1, 2) for e in L['edges']]; E[0][:, 0] = [pos[L['names'][0][i]] for i in E[0][:, 0]]
    return E, [len(n) for n in L['names']]
@nb.njit(fastmath=True)
def step(x, y, sw, w0, b, w, v, c, g0, gb, gw, gv, gc, src, dst, eo, off, AL, MU, single, lin, masks, back):  # lin: repeats that pass their value on unchanged
    B = x.shape[1]; K = len(eo); n = off[-1]
    h = np.zeros((n, B), np.float32); P = np.zeros((K, B), np.float32); losses = np.zeros(K)
    for g in range(off[1]):
        for j in range(B): h[g, j] = np.tanh(x[3*g, j] * w0[3*g] + x[3*g+1, j] * w0[3*g+1] + x[3*g+2, j] * w0[3*g+2] + b[g])
    drop = masks.shape[0] > 0; hd = h.copy() if drop else h
    for l in range(K):
        if l:
            for e in range(eo[l-1], eo[l]):
                s, t, we = src[e], dst[e], w[e]
                for j in range(B): h[t, j] += hd[s, j] * we
            for k in range(off[l], off[l+1]):
                if lin[k]: continue
                for j in range(B): h[k, j] = np.tanh(h[k, j] + b[k])
        if drop:
            for k in range(off[l], off[l+1]):
                for j in range(B): hd[k, j] = h[k, j] * masks[k, j]
    if back: D = np.zeros((n, B), np.float32)
    if single:  # one head on all layers together: zs is the sum of every layer's contribution
        Z = np.zeros((K, B), np.float32); zs = np.full(B, c[0], np.float32)
        for l in range(K):
            for k in range(off[l], off[l+1]):
                for j in range(B): Z[l, j] += h[k, j] * v[k]
            for j in range(B): zs[j] += Z[l, j]
    for l in range(K):
        if single: z = zs
        else:
            z = np.full(B, c[l], np.float32)
            for k in range(off[l], off[l+1]):
                for j in range(B): z[j] += h[k, j] * v[k]
        r = np.empty(B, np.float32); s = np.float32(0)
        for j in range(B):
            p = 1 / (1 + np.exp(-z[j])); P[l, j] = p; r[j] = (p - y[j]) * AL[l] * sw[j] / B; s += r[j]
            if l == 0 or not single: losses[l] += (max(z[j], 0) - z[j] * y[j] + np.log1p(np.exp(-abs(z[j])))) / B
        if not back: continue
        if l == 0 or not single: gc[l] = s
        for k in range(off[l], off[l+1]):
            a = np.float32(0)
            for j in range(B): a += r[j] * h[k, j]; D[k, j] += r[j] * v[k]
            gv[k] = a + 2 * MU[l] * v[k]
    if not back:
        if single: P = np.concatenate((P[:1], Z))  # the prediction, then each layer's contribution before the sigmoid
        return P, losses
    for l in range(K - 1, -1, -1):
        for k in range(off[l], off[l+1]):
            a = np.float32(0)
            if not lin[k]:
                for j in range(B): D[k, j] *= 1 - h[k, j] * h[k, j]
            for j in range(B): a += D[k, j]
            gb[k] = a
        if l:
            for e in range(eo[l-1], eo[l]):
                s, t, we = src[e], dst[e], w[e]; a = np.float32(0)
                if drop:
                    for j in range(B): a += D[t, j] * hd[s, j]; D[s, j] += D[t, j] * we * masks[s, j]
                else:
                    for j in range(B): a += D[t, j] * h[s, j]; D[s, j] += D[t, j] * we
                gw[e] = a + np.float32(.002) * we
    for i in range(len(w0)):
        a = np.float32(0); g = i // 3
        for j in range(B): a += D[g, j] * x[i, j]
        g0[i] = a + np.float32(.002) * w0[i]
    return P, losses
@nb.njit(fastmath=True)
def adam(p, g, m, u, lr, t):
    a = np.float32(lr * math.sqrt(1 - .999 ** t) / (1 - .9 ** t))
    for i in range(len(p)): m[i] = np.float32(.9) * m[i] + np.float32(.1) * g[i]; u[i] = np.float32(.999) * u[i] + np.float32(.001) * g[i] * g[i]; p[i] -= a * m[i] / (np.sqrt(u[i]) + np.float32(1e-7))
ALPHAS = {'original': lambda K: [2, 7, 20, 54, 148, 400], 'geometric': lambda K: 2 * 200 ** (np.arange(K) / (K - 1)),
          'single': lambda K: [631.] * K, 'single_low': lambda K: [63.1] * K, 'single_high': lambda K: [6310.] * K,  # one head: one loss weight
          'top': lambda K: 400 * np.exp(-np.arange(K)[::-1]), 'bottom': lambda K: 2 * np.exp(np.arange(K))}
class Net:
    def __init__(s, name, alpha, opt=''):
        E, N = network(name); s.E, s.N, K = E, N, len(N); s.K = K; s.off = np.concatenate([[0], np.cumsum(N)]); s.eo = np.concatenate([[0], np.cumsum([len(e) for e in E])])
        s.src = np.concatenate([e[:, 0] + s.off[i] for i, e in enumerate(E)]).astype(np.int32); s.dst = np.concatenate([e[:, 1] + s.off[i+1] for i, e in enumerate(E)]).astype(np.int32)
        s.single = alpha.startswith('single'); s.AL = np.array(ALPHAS[alpha](K), f4); s.MU = np.array([.005] + [.01] * (K - 1), f4)
        # repeats: nodes of a pathway that is also in the layer below. Each has that one input.
        rep, same = np.zeros(s.off[-1], bool), np.zeros(s.eo[-1], bool)
        if 's' in opt or 'f' in opt:
            assert name == 'original'; ids = [np.zeros(N[0], 'U20')] + [R['h%d_pathway_ids' % i] for i in range(1, 6)]
            for i in range(1, K - 1): same[s.eo[i]:s.eo[i+1]] = ids[i][E[i][:, 0]] == ids[i+1][E[i][:, 1]]
            rep[s.dst[same]] = True; assert (np.bincount(s.dst, minlength=len(rep))[rep] == 1).all()
        s.lin = rep if 's' in opt else np.zeros(len(rep), bool); s.fixed = same if 's' in opt else np.zeros(len(same), bool)  # s: repeats keep their value
        s.unread = rep if 'f' in opt else np.zeros(len(rep), bool)  # f: heads read only a pathway's first (lowest) node
        s.zero = 'z' in opt  # z: no biases in the gene and pathway layers, so unaltered genes give exactly 0 everywhere
        # forced signs: +1 or -1 for each weight whose sign is fixed, 0 for free weights
        s.sign = [np.zeros(27687, f4), np.zeros(s.eo[-1], f4)]; s.soft = 'w' in opt
        if 'n' in opt: s.sign[0][1::3] = -1; s.sign[0][2::3] = 1  # n: deep deletion lowers a gene's value, amplification raises it. Mutation is free: it can inactivate or activate a gene
        if 'r' in opt: s.sign[1][s.eo[1]:] = np.concatenate(sign_masks(ROOT, [R['h%d_pathway_ids' % i] for i in range(1, 6)], E[1:]))  # r: pathway-to-pathway signs from Reactome's names. Gene-to-pathway weights are free
    def clamp(s, p, w): p[1][s.lin] = 0; p[2][s.fixed] = w; p[3][s.unread] = 0; p[1][:] *= not s.zero  # w=1 for weights, 0 for gradients
    def signs(s, p, f=lambda a: np.maximum(a, 0)):  # f=abs for the starting weights, then clip at 0 after every Adam step
        for a, k in zip((p[0], p[2]), s.sign): a[:] = np.where(k == 0, a, k * f(k * a))
    # w: the other way to force signs. The trained number is raw, and the weight is sign * softplus(raw). L2 still applies to the weight, not to raw
    def raw(s, p): return p if not s.soft else [np.where(k == 0, a, np.log(np.expm1(np.maximum(np.abs(a), 1e-6)))).astype(f4) if k is not None else a for a, k in zip(p, (s.sign[0], None, s.sign[1], None, None))]
    def weights(s, u, p):
        for a, r, k in zip((p[0], p[2]), (u[0], u[2]), s.sign): a[:] = np.where(k == 0, r, k * np.logaddexp(0, r))
    def chain(s, g, u):
        for a, r, k in zip((g[0], g[2]), (u[0], u[2]), s.sign): a *= np.where(k == 0, 1, k / (1 + np.exp(-r)))
    def run(s, x, y, sw, p, g, masks=np.zeros((0, 0), f4), back=True): return step(np.ascontiguousarray(x.T), y, sw, *p, *g, s.src, s.dst, s.eo, s.off, s.AL, s.MU, s.single, s.lin, masks, back)
# the repeated pathways: s = repeats pass their value on unchanged (the same as an edge that skips layers), f = heads read each pathway once
# forced signs: signed_copy = deletion weights can't be positive, amplification weights can't be negative
# levels = the same with softplus, no biases, and pathway-to-pathway signs from sign_masks.py
# levels_bias = levels with biases; no_bias = the original without biases
CONFIGS = {'levels': ('original', 'original', 'nrzw'), 'levels_bias': ('original', 'original', 'nrw'), 'no_bias': ('original', 'original', 'z'),
           'signed_copy': ('original', 'original', 'n'),
           'carry': ('original', 'original', 's'), 'skip': ('original', 'original', 'sf'), 'single_first': ('original', 'single', 'f'), 'single_skip': ('original', 'single', 'sf'),
           'single_head': ('original', 'single', ''), 'single_head_low': ('original', 'single_low', ''), 'single_head_high': ('original', 'single_high', ''), 'original': ('original', 'original', ''), 'class_weights': ('original', 'original', 'c'), 'initial_weights': ('original', 'original', 'i'), 'both': ('original', 'original', 'ci'), 'dropout': ('original', 'original', 'd'),
           'dropout_class': ('original', 'original', 'cd'), 'dropout_initial': ('original', 'original', 'di'), 'all_fixes': ('original', 'original', 'cdi'),  # with both: every combination of these three fixes
           'pathways': ('fixed', 'original', ''),  # Erratum 2 fixed: the network that --fix-terminal-pathways builds
           'longest': ('longest', 'geometric', ''), 'longest_top': ('longest', 'top', ''), 'longest_bottom': ('longest', 'bottom', '')}
def train(job, epochs=300):
    cfg, seed = job; name, alpha, opt = CONFIGS[cfg]; n = Net(name, alpha, opt); q = np.random.RandomState(seed); t0 = time.time()
    lec = lambda m: q.uniform(-1, 1, m) * math.sqrt(3 / math.sqrt(m))
    def fan(m, d): return q.uniform(-1, 1, m) * np.sqrt(3 / np.bincount(d)[d])
    p = [fan(27687, np.arange(27687) // 3) if 'i' in opt else lec(27687), np.zeros(n.off[-1]), np.concatenate([fan(len(e), e[:, 1]) if 'i' in opt else lec(len(e)) for e in n.E]),
         np.concatenate([q.uniform(-1, 1, m) * math.sqrt(6 / ((n.off[-1] if n.single else m) + 1)) for m in n.N]), np.zeros(n.K)]; p = [a.astype(f4) for a in p]; n.clamp(p, 1); n.signs(p, np.abs); u = n.raw(p)
    if n.soft: p = [a.copy() for a in u]; n.weights(u, p)  # u: what Adam changes; p: the weights
    g, m1, m2 = ([np.zeros_like(a) for a in p] for _ in range(3)); xt, yt = X[TR], Y[TR]; cw = np.where(yt > 0, len(yt) / 2 / yt.sum(), len(yt) / 2 / (1 - yt).sum()).astype(f4) if 'c' in opt else np.ones(len(yt), f4); t = 0
    rate = np.full(n.off[-1], .1); rate[:9229] = .5
    for ep in range(epochs):
        o = q.permutation(len(yt)); lr = 1e-3 * .25 ** ((1 + ep) // 50)
        for i in (o[a:a+50] for a in range(0, len(yt), 50)):
            mk = ((q.random_sample((n.off[-1], len(i))) >= rate[:, None]) / (1 - rate[:, None])).astype(f4) if 'd' in opt else np.zeros((0, 0), f4)
            n.run(xt[i], yt[i], cw[i], p, g, mk); n.clamp(g, 0); t += 1
            if n.soft: n.chain(g, u)
            for a, b, c, d in zip(u, g, m1, m2): adam(a, b, c, d, lr, t)
            if not n.soft: n.signs(p); continue
            for a, b in zip(p, u): a[:] = b
            n.weights(u, p)
    P, L = n.run(X, Y, np.ones(len(Y), f4), p, g, back=False); return cfg, seed, P, time.time() - t0, p
def check():
    n = Net('original', 'original'); p = [R['w0'], np.concatenate([R['b%d' % i] for i in range(6)]), np.concatenate([R['w%d' % i] for i in range(1, 6)]), np.concatenate([R['v%d' % i] for i in range(1, 7)]), np.array([R['c%d' % i] for i in range(1, 7)])]
    p = [a.astype(f4).copy() for a in p]; g = [np.zeros_like(a) for a in p]; b = R['batch']; P, L = n.run(X[b], Y[b], np.ones(50, f4), p, g)
    G = [R['grad_w0'], np.concatenate([R['grad_b%d' % i] for i in range(6)]), np.concatenate([R['grad_w%d' % i] for i in range(1, 6)]), np.concatenate([R['grad_v%d' % i] for i in range(1, 7)]), np.array([R['grad_c%d' % i] for i in range(1, 7)])]
    print('prediction %.0e, losses %.0e, gradients %s (largest %.1f)' % (abs(P.mean(0) - R['out_prediction']).max(), abs(L - R['loss_heads']).max(), ['%.0e' % abs(a - c).max() for a, c in zip(g, G)], max(abs(c).max() for c in G)))
    for a, c in zip(p, g): adam(a, c, np.zeros_like(a), np.zeros_like(a), 1e-3, 1)
    print('Adam step %.0e' % max(abs(p[0] - R['step_w0']).max(), max(abs(p[1][n.off[i]:n.off[i+1]] - R['step_b%d' % i]).max() for i in range(6))))
    # finite differences on the new network, with dropout masks: the generalized depth and the dropout path
    for name, alpha in (('longest', 'geometric'), ('original', 'single')):
        n = Net(name, alpha); q = np.random.RandomState(0); p = [(.5 * q.uniform(-1, 1, m)).astype(f4) for m in (27687, n.off[-1], n.eo[-1], n.off[-1], n.K)]; g = [np.zeros_like(a) for a in p]
        mk = ((q.random_sample((n.off[-1], 50)) >= .1) / .9).astype(f4); one = np.ones(50, f4); n.run(X[b], Y[b], one, p, g, mk)
        def total(p): P, L = n.run(X[b], Y[b], one, p, None if 0 else [a.copy() for a in g], mk, back=False); return float(L @ n.AL.astype(float)) + .001 * sum((a.astype(float) ** 2).sum() for a in (p[0], p[2])) + sum(n.MU[l] * (p[3][n.off[l]:n.off[l+1]].astype(float) ** 2).sum() for l in range(n.K))
        for k in range(5):
            d = g[k] / np.linalg.norm(g[k]); e = 2e-3; up = [a + (e * d).astype(f4) if j == k else a for j, a in enumerate(p)]; dn = [a - (e * d).astype(f4) if j == k else a for j, a in enumerate(p)]
            print('  %s, %s, group %d: directional derivative %.4f vs gradient norm %.4f' % (name, alpha, k, (total(up) - total(dn)) / 2 / e, np.linalg.norm(g[k])))
    # the forced-sign networks: softplus gradients, and exact zeros for a sample without alterations
    n = Net(*CONFIGS['levels']); q = np.random.RandomState(0); p = [(.5 * q.uniform(-1, 1, m)).astype(f4) for m in (27687, n.off[-1], n.eo[-1], n.off[-1], n.K)]; n.clamp(p, 1); n.signs(p, np.abs); u = n.raw(p); MU = [.001, 0, .001, n.MU.repeat(n.N), 0]
    def total(u): p = [a.copy() for a in u]; n.weights(u, p); P, L = n.run(X[b], Y[b], np.ones(50, f4), p, [np.zeros_like(a) for a in p], back=False); return float(L @ n.AL.astype(float)) + sum((m * a.astype(float) ** 2).sum() for a, m in zip(p, MU))
    g = [np.zeros_like(a) for a in p]; n.weights(u, p); n.run(X[b], Y[b], np.ones(50, f4), p, g); n.clamp(g, 0); n.chain(g, u)
    for k in (0, 2, 3, 4):
        d = g[k] / np.linalg.norm(g[k]); e = 2e-3; up, dn = ([a + (x * d).astype(f4) if j == k else a for j, a in enumerate(u)] for x in (e, -e)); print('  levels, group %d: directional derivative %.4f vs gradient norm %.4f' % (k, (total(up) - total(dn)) / 2 / e, np.linalg.norm(g[k])))
    assert all((k * a >= 0).all() for a, k in zip((p[0], p[2]), n.sign)) and (p[1] == 0).all()
    z = activations(n, p); assert all((h == 0).all() for h in z); print('  levels: a sample with no alterations gives exactly 0 in all %d gene and pathway nodes' % sum(map(len, z)))
def activations(n, p, x=None):
    """Every layer's activations for one sample, by default one without any alteration."""
    h = [np.tanh(((np.zeros(27687, f4) if x is None else x) * p[0]).reshape(-1, 3).sum(1) + p[1][:n.off[1]])]
    for i, e in enumerate(n.E): h.append(np.tanh(np.bincount(e[:, 1], h[-1][e[:, 0]] * p[2][n.eo[i]:n.eo[i+1]], n.N[i+1]) + p[1][n.off[i+1]:n.off[i+2]]))
    return h

if __name__ == '__main__':
    check()
    if sys.argv[2] == 'check': t = time.time(); print('longest 20 epochs', '%.1fs' % train(('longest', 0), 20)[3], 'original', '%.1fs' % train(('original', 0), 20)[3]); sys.exit()
    cfgs, seeds, out = sys.argv[2].split(','), int(sys.argv[3]), sys.argv[4]; jobs = [(c, s) for s in range(seeds) for c in cfgs]; res, W = {}, {}; t = time.time()
    with ProcessPoolExecutor(4) as ex:
        for c, s, P, sec, p in ex.map(train, jobs): W.update({'%s/%d/%s' % (c, s, k): a for k, a in zip(('w0', 'b', 'w', 'v', 'c'), p)}); res['%s/%d' % (c, s)] = P[:1] if c.startswith('single') else P; res.update({'layers_%s/%d' % (c, s): P[1:]} if c.startswith('single') else {}); print(c, s, '%.0fs' % sec, flush=True)
    np.savez_compressed(out, **res); np.savez_compressed(out.replace('.npz', '_weights.npz'), **W); print('done %.0fs' % (time.time() - t))
