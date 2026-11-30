"""Export P-NET's exact layer connectivity, with Reactome names, as JSON.

Python 3 re-implementation of the original (Python 2) layer construction:
data_reader.combine (gene set), reactome.ReactomeNetwork.get_layers and
builders_utils.get_layer_maps (masks), using the settings of
train/params/P1000/pnet/onsplit_average_reg_10_tanh_large_testing.py
(mut_important + cnv_del + cnv_amp, union, coding genes only, 5 hidden layers,
add_unk_genes=False). Only the data files' header rows are read.

The result reproduces the trained model: layer sizes 9229, 1387, 1066, 447, 147, 26
and 15651, 1396, 1070, 447, 148 masked edges (the parameter counts in the saved
model summary, minus biases).

Usage: python3 analysis/sup/export_layer_graph.py [DATABASE_DIR] [OUTPUT_JSON]
  DATABASE_DIR defaults to <repo>/_database (the extracted data bundle from the README)
  OUTPUT_JSON  defaults to pnet_graph.json in the current directory

Output: {"names": [[...] per layer h0..h5], "ids": [[] for h0, Reactome IDs for h1..h5],
         "edges": [[lower_idx, upper_idx, ...] flattened, one list per pair of adjacent layers]}
"""
import json, re, sys
from os.path import abspath, dirname, join
import networkx as nx
import pandas as pd

REPO = dirname(dirname(dirname(abspath(__file__))))
DB = sys.argv[1] if len(sys.argv) > 1 else join(REPO, '_database')
OUT = sys.argv[2] if len(sys.argv) > 2 else 'pnet_graph.json'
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
genes = sorted(cols)  # columns.levels[0] is sorted
print('genes', len(genes), 'inputs', 3 * len(genes))

# ---------- Reactome (same pandas defaults as the original: first line read as header)
names = pd.read_csv(join(R, 'ReactomePathways.txt'), sep='\t')
names.columns = ['reactome_id', 'pathway_name', 'species']
id2name = dict(zip(names.reactome_id, names.pathway_name))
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


sub = nx.ego_graph(net, 'root', radius=N_LEVELS).copy()
terms = [n for n, d in sub.out_degree() if d == 0]
for node in terms:
    dist = len(nx.shortest_path(sub, source='root', target=node))
    if dist <= N_LEVELS:
        add_edges(sub, node, N_LEVELS - dist + 1)


def nodes_at(netw, d):
    s = set(nx.ego_graph(netw, 'root', radius=d))
    if d >= 1:
        s -= set(nx.ego_graph(netw, 'root', radius=d - 1))
    return list(s)


layers = []
for i in range(N_LEVELS):
    dct = {}
    for n in nodes_at(sub, i):
        dct[re.sub('_copy.*', '', n)] = [re.sub('_copy.*', '', x) for x in sub.successors(n)]
    layers.append(dct)
terms = [n for n, d in sub.out_degree() if d == 0]
gl = {}
for p in terms:
    pn = re.sub('_copy.*', '', p)
    gl[pn] = pg[pg['group'] == pn]['gene'].unique()
layers.append(gl)

# ---------- get_layer_maps (add_unk_genes=False): rows = lower layer, cols = upper layer
index = list(genes)
masks = []
for layer in layers[::-1]:
    pathways = sorted(layer.keys())  # sorted: set/dict order varies between runs
    edges = []
    idx = set(index)
    for p in pathways:
        children = layer[p]
        for c in sorted(set(children)):
            if c in idx:
                edges.append((c, p))
    masks.append({'lower': index, 'upper': pathways, 'edges': edges})
    index = pathways

sizes = [len(genes)] + [len(m['upper']) for m in masks]
print('layer sizes', sizes)
print('edges per map', [len(m['edges']) for m in masks])

# ---------- export (the last map, 26 -> root, is not a layer in the model)
used = masks[:-1]
names = [list(genes)] + [[id2name.get(p, p) for p in m['upper']] for m in used]
ids = [[]] + [list(m['upper']) for m in used]
edges = []
for m in used:
    lo = {n: i for i, n in enumerate(m['lower'])}
    up = {n: i for i, n in enumerate(m['upper'])}
    edges.append([v for a, b in m['edges'] for v in (lo[a], up[b])])
with open(OUT, 'w') as f:
    json.dump({'names': names, 'ids': ids, 'edges': edges}, f, separators=(',', ':'))
print('wrote', OUT)
