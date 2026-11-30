"""Compare P-NET's pathway layers with the full Reactome hierarchy they were built from.

Reads the graph written by export_layer_graph.py and the human pathway relations in
<DATABASE_DIR>/pathways/Reactome/ReactomePathwaysRelation.txt, prints how many Reactome
relations the network keeps and why the rest are missing, and writes every missing relation
to a JSON file that the layer map (_plots/layer_map) can display.

Usage: python3 analysis/sup/reactome_coverage.py [DATABASE_DIR] [GRAPH_JSON] [--out DROPPED_JSON]
  DATABASE_DIR defaults to <repo>/_database
  GRAPH_JSON   defaults to pnet_graph.json in the current directory
  --out        defaults to reactome_dropped.json in the current directory

Each missing relation gets one reason:
  deeper_than_limit  parent or child is deeper than the network's 5 pathway levels
  not_one_level_down the child is at the same level as the parent or above it (its shortest
                     route from the top goes through another parent), so no edge is made
  vanished           both pathways are within 5 levels but one is absent from the network
                     (see --fix-terminal-pathways in export_layer_graph.py)
"""
import argparse, json
from collections import Counter
from os.path import abspath, dirname, join
import networkx as nx
import pandas as pd

REPO = dirname(dirname(dirname(abspath(__file__))))
ap = argparse.ArgumentParser(description='Compare P-NET pathway layers with the Reactome hierarchy.')
ap.add_argument('database_dir', nargs='?', default=join(REPO, '_database'))
ap.add_argument('graph_json', nargs='?', default='pnet_graph.json')
ap.add_argument('--out', default='reactome_dropped.json')
args = ap.parse_args()
R = join(args.database_dir, 'pathways', 'Reactome')
N_LEVELS = 5

raw = pd.read_csv(join(R, 'ReactomePathwaysRelation.txt'), sep='\t', header=None, names=['parent', 'child'])
print('relations in file:', len(raw))
# read the file the way the model code does (first line consumed as a header; human = first column has HSA)
h = pd.read_csv(join(R, 'ReactomePathwaysRelation.txt'), sep='\t')
h.columns = ['parent', 'child']
h = h[h['parent'].str.contains('HSA')]
names = pd.read_csv(join(R, 'ReactomePathways.txt'), sep='\t', header=None, names=['id', 'name', 'species'])
id2name = dict(zip(names['id'], names['name']))

net = nx.from_pandas_edgelist(h, 'parent', 'child', create_using=nx.DiGraph())
tops = [n for n, d in net.in_degree() if d == 0]
net.add_edges_from(('root', t) for t in tops)
depth = nx.single_source_shortest_path_length(net, 'root')
print('human relations:', len(h), '| human pathways:', net.number_of_nodes() - 1,
      '| top-level:', len(tops), '| deepest level:', max(depth.values()))
print('pathways per level:', dict(sorted(Counter(v for k, v in depth.items() if k != 'root').items())))

g = json.load(open(args.graph_json))
ids = g['ids']
in_model = set(x for l in range(1, len(ids)) for x in ids[l])
kept = set()
for l in range(1, len(g['edges'])):
    E = g['edges'][l]
    for j in range(0, len(E), 2):
        child, parent = ids[l][E[j]], ids[l + 1][E[j + 1]]
        if child != parent:  # skip a pathway's link to its own padding copy
            kept.add((parent, child))

rel = sorted(set(zip(h['parent'], h['child'])))
assert kept <= set(rel), 'the graph has pathway edges that are not Reactome relations'
dropped, reasons = [], Counter()
for p, c in rel:
    if (p, c) in kept:
        reasons['kept'] += 1
        continue
    if depth[p] > N_LEVELS or depth[c] > N_LEVELS:
        why = 'deeper_than_limit'
    elif depth[c] != depth[p] + 1:
        why = 'not_one_level_down'
    else:
        why = 'vanished'
    reasons[why] += 1
    dropped.append({'parent': p, 'child': c, 'reason': why})
for k in ['kept', 'deeper_than_limit', 'not_one_level_down', 'vanished']:
    print(f'  {k}: {reasons[k]} ({reasons[k] / len(rel):.1%})')
shallow = {k for k, v in depth.items() if k != 'root' and v <= N_LEVELS}
print('pathways deeper than level', N_LEVELS, '(not in the network):', sum(1 for k, v in depth.items() if v > N_LEVELS))
print('pathways within', N_LEVELS, 'levels but not in the network:', len(shallow - in_model))
for m in sorted(shallow - in_model):
    print('   ', m, id2name.get(m, ''))

used = {x for d in dropped for x in (d['parent'], d['child'])}
out = {'relations': len(rel), 'kept': reasons['kept'], 'dropped': dropped,
       'names': {x: id2name.get(x, x) for x in sorted(used)},
       'depth': {x: depth[x] for x in sorted(used)}}
with open(args.out, 'w') as f:
    json.dump(out, f, separators=(',', ':'))
print('wrote', args.out)
