"""Export P-NET's layer connectivity, with Reactome names, as JSON for the layer map (_plots/layer_map).

Python 3 re-implementation of the original (Python 2) layer construction:
data_reader.combine (gene set), reactome.ReactomeNetwork.get_layers and
builders_utils.get_layer_maps (masks), using the settings of
train/params/P1000/pnet/onsplit_average_reg_10_tanh_large_testing.py
(mut_important + cnv_del + cnv_amp, union, coding genes only, 5 hidden layers,
add_unk_genes=False). Only the data files' header rows are read.

The exported network is the patched one, i.e. what P-NET builds with
`train/run_me.py --fix-terminal-pathways` (fix_terminal_pathways=True; see
complete_network in data/pathways/reactome.py). The network the paper's model was trained
with is built too, only to mark what the patch adds: nodes and edges that are not in it are
listed under "added". Built without the patch, this code reproduces the trained model
exactly: layer sizes 9229, 1387, 1066, 447, 147, 26 and 15651, 1396, 1070, 447, 148 masked
edges (the parameter counts in the saved model summary, minus biases).

Usage: python3 analysis/sup/export_layer_graph.py [DATABASE_DIR] [OUTPUT_JSON] [--reactions REACTIONS_JSON_GZ]
  DATABASE_DIR defaults to <repo>/_database (the extracted data bundle from the README)
  OUTPUT_JSON  defaults to pnet_graph.json in the current directory
  --reactions  reactions of the same Reactome release (release 65), as written by reactome_reactions.py:
               also writes reactions_graph.json next to OUTPUT_JSON (see the end of this file)

Output: {"names": [[...] per layer h0..h5], "ids": [[] for h0, Reactome IDs for h1..h5],
         "edges": [[lower_idx, upper_idx, ...] flattened, one list per pair of adjacent layers],
         "added": {"nodes": [[node_idx, ...] per layer], "edges": [[lower_idx, upper_idx, ...] per pair]},
         "original": {"sizes": [...], "edges": [...]}}
"""
import argparse, json, re
from os.path import abspath, dirname, join
import networkx as nx
import pandas as pd

REPO = dirname(dirname(dirname(abspath(__file__))))
ap = argparse.ArgumentParser(description='Export P-NET layer connectivity (patched network) with Reactome names as JSON.')
ap.add_argument('database_dir', nargs='?', default=join(REPO, '_database'))
ap.add_argument('output_json', nargs='?', default='pnet_graph.json')
ap.add_argument('--reactions', help='reactions JSON (.json.gz) from analysis/sup/reactome_reactions.py, release 65')
args = ap.parse_args()
DB, OUT = args.database_dir, args.output_json
R = join(DB, 'pathways', 'Reactome')
N_LEVELS = 5

# ---------- gene set (data_reader.Data with mut_important, cnv_del, cnv_amp; union; coding only)
selected = set(pd.read_csv(join(DB, 'genes', 'tcga_prostate_expressed_genes_and_cancer_genes.csv'))['genes'])
proc = join(DB, 'prostate', 'processed')
mut_cols = set(pd.read_csv(join(proc, 'P1000_final_analysis_set_cross_important_only.csv'), index_col=0, nrows=0).columns)
cnv_cols = set(pd.read_csv(join(proc, 'P1000_data_CNA_paper.csv'), index_col=0, nrows=0).columns)
cols = (mut_cols & selected) | (cnv_cols & selected)
coding = pd.read_csv(join(DB, 'genes', 'HUGO_genes', 'protein-coding_gene_with_coordinate_minimal.txt'), sep='\t', header=None)
cols &= set(coding[3].unique())
genes = sorted(cols)  # alphabetical, unlike the model's own order (columns.levels[0]); the edges are the same
print('genes', len(genes), 'inputs', 3 * len(genes))

# ---------- Reactome (same pandas defaults as the original: first line read as header)
names_df = pd.read_csv(join(R, 'ReactomePathways.txt'), sep='\t')
names_df.columns = ['reactome_id', 'pathway_name', 'species']
id2name = dict(zip(names_df.reactome_id, names_df.pathway_name))
hier = pd.read_csv(join(R, 'ReactomePathwaysRelation.txt'), sep='\t')
hier.columns = ['child', 'parent']
rows = []
for line in open(join(R, 'ReactomePathways.gmt')):
    f = [re.sub('_copy.*', '', g) for g in line.strip().split('\t')]
    f = [re.sub('\\n.*', '', g) for g in f]
    for g in f[3:]:
        rows.append((f[1], g))
pg = pd.DataFrame(rows, columns=['group', 'gene'])

human = hier[hier['child'].str.contains('HSA')]
net = nx.from_pandas_edgelist(human, 'child', 'parent', create_using=nx.DiGraph())
roots = [n for n, d in net.in_degree() if d == 0]
net.add_edges_from([('root', n) for n in roots])


def add_edges(G, node, n):
    src = node
    for l in range(n):
        tgt = node + '_copy' + str(l + 1)
        G.add_edge(src, tgt)
        src = tgt


def nodes_at(netw, d):
    s = set(nx.ego_graph(netw, 'root', radius=d))
    if d >= 1:
        s -= set(nx.ego_graph(netw, 'root', radius=d - 1))
    return list(s)


def build(fix):
    """Masks between consecutive layers (genes first), as P-NET builds them with fix_terminal_pathways=fix."""
    sub = nx.ego_graph(net, 'root', radius=N_LEVELS).copy()
    if fix:
        # a pathway is a leaf when no child sits exactly one level below it
        depth = nx.single_source_shortest_path_length(sub, 'root')
        leaves = [n for n in sub if n != 'root' and not any(depth[v] == depth[n] + 1 for v in sub.successors(n))]
    else:
        leaves = [n for n, d in sub.out_degree() if d == 0]
    for node in leaves:
        dist = len(nx.shortest_path(sub, source='root', target=node))
        if dist <= N_LEVELS:
            add_edges(sub, node, N_LEVELS - dist + 1)
    layers = []
    for i in range(N_LEVELS):
        dct = {}
        for n in nodes_at(sub, i):
            dct[re.sub('_copy.*', '', n)] = [re.sub('_copy.*', '', x) for x in sub.successors(n)]
        layers.append(dct)
    # gene layer: every pathway at the deepest level with the fix, only those with no children without it
    terms = nodes_at(sub, N_LEVELS) if fix else [n for n, d in sub.out_degree() if d == 0]
    layers.append({re.sub('_copy.*', '', p): pg[pg['group'] == re.sub('_copy.*', '', p)]['gene'].unique() for p in terms})
    # get_layer_maps (add_unk_genes=False): rows = lower layer, cols = upper layer
    index, masks = list(genes), []
    for layer in layers[::-1]:
        pathways = sorted(layer.keys())  # sorted: set/dict order varies between runs
        idx = set(index)
        edges = [(c, p) for p in pathways for c in sorted(set(layer[p])) if c in idx]
        masks.append({'lower': index, 'upper': pathways, 'edges': edges})
        index = pathways
    return masks[:-1]  # the last map (26 -> root) is not a layer in the model


original, patched = build(False), build(True)
for label, m in (('original (trained model)', original), ('patched (exported)', patched)):
    print(label, '| layer sizes', [len(genes)] + [len(x['upper']) for x in m], '| edges', [len(x['edges']) for x in m])

names = [list(genes)] + [[id2name.get(p, p) for p in m['upper']] for m in patched]
ids = [[]] + [list(m['upper']) for m in patched]
edges, added_edges = [], []
added_nodes = [[]] + [[i for i, p in enumerate(m['upper']) if p not in set(o['upper'])] for m, o in zip(patched, original)]
for m, o in zip(patched, original):
    lo = {n: i for i, n in enumerate(m['lower'])}
    up = {n: i for i, n in enumerate(m['upper'])}
    edges.append([v for a, b in m['edges'] for v in (lo[a], up[b])])
    old = set(o['edges'])
    added_edges.append([v for a, b in m['edges'] if (a, b) not in old for v in (lo[a], up[b])])
for m, o in zip(patched, original):
    assert set(o['edges']) <= set(m['edges']), 'the patch removed an edge'
print('added nodes per layer', [len(x) for x in added_nodes], '| added edges per map', [len(x) // 2 for x in added_edges])

# ---------- re-layered network: one node per gene and per pathway (padding copies merged), with
# every Reactome relation between pathways in the network as an edge, including the ones the masks
# drop. Columns are topological generations of the child -> parent graph, so every parent lies to
# the right of all its children. A virtual source above every pathway keeps genes alone in column 0.
def merged(masks):
    """(child, parent) pairs with padding copies merged; a copy's link to its original disappears."""
    return {(a, b) for m in masks for a, b in m['edges'] if a != b}


present = {p for m in patched for p in m['upper']}
present_orig = {p for m in original for p in m['upper']}
top = {}  # pathway id -> (layer, index) of its highest instance in the exported network
for l, m in enumerate(patched, start=1):
    for i, p in enumerate(m['upper']):
        top[p] = (l, i)
kept, kept_orig = merged(patched), merged(original)
# the relation file's columns are named child, parent above (as in P-NET), but hold parent, child
reactome = set(zip(human['child'], human['parent']))
assert {(c, p) for c, p in kept if p in present and c in present} <= {(c, p) for p, c in reactome}
extra = {(c, p) for p, c in reactome if p in present and c in present} - kept  # relations the masks drop
dg = nx.DiGraph()
dg.add_nodes_from(genes)
dg.add_nodes_from(present)
dg.add_edges_from(kept | extra)
assert nx.is_directed_acyclic_graph(dg)
SOURCE = '__virtual_source__'
dg.add_edges_from((SOURCE, p) for p in present)
gens = [sorted(n for n in g if n != SOURCE) for g in nx.topological_generations(dg)]
gens = [g for g in gens if g]
gene_idx = {g: i for i, g in enumerate(genes)}
ref = lambda n: (0, gene_idx[n]) if n in gene_idx else top[n]
pos = {n: (k, j) for k, g in enumerate(gens) for j, n in enumerate(g)}
assert all(pos[c][0] < pos[p][0] for c, p in kept | extra)
regen_edges = []
for c, p in sorted(kept | extra):
    flags = (4 if (c, p) in extra else 0) | (2 if (c, p) in kept and (c, p) not in kept_orig else 0)
    regen_edges += [pos[c][0], pos[c][1], pos[p][0], pos[p][1], flags]
regen = {'nodes': [[v for n in g for v in ref(n)] for g in gens],
         'edges': regen_edges,
         'added_nodes': [[j for j, n in enumerate(g) if n in present and n not in present_orig] for g in gens]}
spans = [pos[p][0] - pos[c][0] for c, p in kept | extra]
print('re-layered: generation sizes', [len(g) for g in gens], '| edges', len(kept | extra),
      '(%d relations the masks drop)' % len(extra), '| longest edge spans', max(spans), 'columns')

# ---------- longest-route networks: P-NET's layered construction (padding copies, edges only between
# neighboring columns), but each pathway sits at its longest route from the top within the chosen set of
# pathways, which is the smallest change of levels under which every relation points down a level or more.
# Each pathway has a chain of padding copies reaching down to one level above its deepest child (or to the
# deepest pathway level if it gets genes); a child connects to the copy one level above it. Every Reactome
# relation between the chosen pathways becomes an edge; the ones P-NET's masks drop are flagged.
dropped_rel = {(p, c) for p, c in reactome} - {(p, c) for c, p in kept}  # relations P-NET's (patched) masks drop


def longest_route_network(pathways, gene_links, label, reactions=None):
    """pathways: the pathway ids to include; gene_links: {pathway: genes} for the pathways that get genes.
    reactions: optional (ids, names, {reaction: [(gene, role bits)]}): a reaction column between the genes
    and the pathways; gene_links then maps pathways to reactions, which connect to the pathway's lowest copy."""
    rel = [(p, c) for p, c in sorted(reactome) if p in pathways and c in pathways]
    hn = nx.DiGraph()
    hn.add_nodes_from(sorted(pathways))  # sorted: set order varies between runs
    hn.add_edges_from(rel)
    assert nx.is_directed_acyclic_graph(hn)
    lvl = {}
    for n in nx.topological_sort(hn):
        lvl[n] = 1 + max((lvl[q] for q in hn.predecessors(n)), default=0)
    lmax = max(lvl.values())
    deepest = {q: max([lvl[c] for c in hn.successors(q)] + ([lmax + 1] if q in gene_links else [])) for q in hn}
    assert all(deepest[q] > lvl[q] for q in hn), 'a pathway with neither children nor genes'
    bottom = [list(genes)] + ([list(reactions[0])] if reactions else [])  # columns below the pathways
    B = len(bottom)
    col = lambda level: lmax + B - level  # column 0 = genes, column B + lmax - 1 = top-level pathways
    cols = bottom + [[] for _ in range(lmax)]
    for q in hn:
        for v in range(lvl[q], deepest[q]):  # the pathway itself, then its padding copies
            cols[col(v)].append(q)
    for j in range(B, len(cols)):
        cols[j].sort()
    at = [{n: i for i, n in enumerate(c)} for c in cols]
    edges_, xrel_ = [[] for _ in range(len(cols) - 1)], [[] for _ in range(len(cols) - 1)]
    roles = []  # reactions only: role bits of each gene -> reaction edge, in the order of edges_[0]

    def link(lower_col, child, parent, flag=False):
        pair = (at[lower_col][child], at[lower_col + 1][parent])
        edges_[lower_col].extend(pair)
        if flag:
            xrel_[lower_col].extend(pair)
    if reactions:
        for r in reactions[0]:
            for g, bits in reactions[2][r]:
                link(0, g, r)
                roles.append(bits)
    for q, gs in sorted(gene_links.items()):
        for g in gs:
            link(B - 1, g, q)
    for q in hn:
        for v in range(lvl[q] + 1, deepest[q]):  # copy at level v -> instance at level v - 1
            link(col(v), q, q)
    for q, c in rel:
        link(col(lvl[c]), c, q, (q, c) in dropped_rel)
    moved = sum(1 for q in pathways if q in depth_in_pnet and lvl[q] != depth_in_pnet[q])
    print(label + ': deepest level', lmax, '| column sizes', [len(c) for c in cols],
          '| edges', sum(len(e) // 2 for e in edges_), '| relations P-NET drops:', sum(len(x) // 2 for x in xrel_),
          '| pathways at a different level than in P-NET:', moved)
    out = {'names': bottom[:1] + ([list(reactions[1])] if reactions else []) + [[id2name.get(q, q) for q in c] for c in cols[B:]],
           'ids': [[]] + cols[1:], 'edges': edges_, 'xrel': xrel_}
    if reactions:
        out['roles'] = roles
    return out


gene_set = set(genes)
depth_in_pnet = {}  # level from the top (1 = top-level) of each pathway's highest instance in P-NET's network
for l, m in enumerate(patched, start=1):
    for q in m['upper']:
        depth_in_pnet[q] = N_LEVELS + 1 - l
# all human pathways, no level limit; as in P-NET, only leaf pathways' gene sets are used
all_pathways = {q for pair in reactome for q in pair}
has_child = {q for q, c in reactome}
genes_of = pg.groupby('group')['gene'].apply(set).to_dict()
longest = longest_route_network(all_pathways, {q: sorted(genes_of.get(q, set()) & gene_set) for q in all_pathways - has_child},
                                'longest route, all pathways')
# P-NET's pathways and gene connections, moved to extra levels only where a relation between them requires it
pnet_gene_links = {}
for g, q in kept:
    if g in gene_set:
        pnet_gene_links.setdefault(q, set()).add(g)
for q in patched[0]['upper']:  # every pathway P-NET pads down to the genes keeps that link, even without genes
    pnet_gene_links.setdefault(q, set())
extended = longest_route_network(present, {q: sorted(v) for q, v in pnet_gene_links.items()}, 'longest route, P-NET pathways')

# ---------- reactions: genes -> reactions -> all human pathways (longest route, no level limit). A reaction's
# genes are its inputs, outputs and catalysts, with complexes and sets broken down to genes (regulators and polymer
# units left out); with these, the union over a pathway's reactions and subpathways reproduces every gene set in
# ReactomePathways.gmt. Each reaction connects to every pathway that directly contains it. Reaction-order links
# (Reactome's precedingEvent) are not edges; they are listed separately as pairs of reaction indices.
if args.reactions:
    import gzip
    rx = json.load(gzip.open(args.reactions, 'rt'))
    rpaths = rx['pathways']
    human_ids = {q for q in id2name if q.startswith('R-HSA-')}
    assert set(rpaths) == human_ids, 'reactions JSON is from another Reactome release'
    reacts = sorted(rx['reactions'], key=lambda r: r['id'])
    ROLE = {'input': 1, 'output': 2, 'catalyst': 4}
    rgenes = {}
    for r in reacts:
        bits = {}
        for role, b in ROLE.items():
            for g in r[role]:
                if g in gene_set:
                    bits[g] = bits.get(g, 0) | b
        rgenes[r['id']] = sorted(bits.items())
    rlinks = {}
    for r in reacts:
        for q in r['pathways']:
            rlinks.setdefault(q, []).append(r['id'])
    rnet = longest_route_network(set(rpaths), rlinks, 'genes -> reactions -> all pathways',
                                 ([r['id'] for r in reacts], [r['name'] for r in reacts], rgenes))
    ridx = {r['id']: i for i, r in enumerate(reacts)}
    rnet['order'] = [v for r in reacts for p in r['preceding'] if p in ridx for v in (ridx[p], ridx[r['id']])]
    print('reactions:', len(reacts), '| with a P-NET gene:', sum(1 for r in reacts if rgenes[r['id']]),
          '| gene -> reaction edges:', len(rnet['roles']), '| reaction-order links:', len(rnet['order']) // 2)
    rout = join(dirname(abspath(OUT)), 'reactions_graph.json')
    with open(rout, 'w') as f:
        json.dump(rnet, f, separators=(',', ':'))
    print('wrote', rout)

with open(OUT, 'w') as f:
    json.dump({'names': names, 'ids': ids, 'edges': edges, 'longest': longest, 'extended': extended,
               'added': {'nodes': added_nodes, 'edges': added_edges},
               'original': {'sizes': [len(genes)] + [len(x['upper']) for x in original],
                            'edges': [len(x['edges']) for x in original]},
               'regen': regen},
              f, separators=(',', ':'))
print('wrote', OUT)
