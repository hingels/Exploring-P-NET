"""Export the graph of Reactome reactions for the reaction graph page (_plots/reaction_graph).

Nodes are the human reactions of one Reactome release (release 65, the one P-NET was built from). Two kinds of
directed links join them:
  - reaction order: Reactome's precedingEvent, from the earlier reaction to the later one;
  - shared entities: from reaction A to reaction B when a physical entity A outputs is an input or catalyst of B.
    Entities are compartment-specific, as in Reactome ("ATP [cytosol]" differs from "ATP [mitochondrial
    matrix]"). Very common entities (ATP, water, H+, ...) would link most reactions to each other, so an entity
    joins reactions only while it is an input or catalyst of at most MAX_USES reactions and an output of at most
    MAX_USES. Each link keeps its shared entities and its "uses": the smallest such count among them, so the page
    can tighten the cutoff further.
The graph is not acyclic: reaction order alone has 72 cycles, and shared entities add many more.

Usage: python3 analysis/sup/export_reaction_graph.py REACTIONS_JSON_GZ [OUTPUT_JSON]
  REACTIONS_JSON_GZ  written by analysis/sup/reactome_reactions.py (with entity lists)
  OUTPUT_JSON        defaults to reaction_graph.json in the current directory

Starting positions ("xy") come from networkx's spring layout of all links (directions ignored), scaled so a
typical link is about SPRING_LENGTH long, which is the page's force-layout spring length. The page's layout
starts from them and keeps running, so it opens close to a settled state instead of from random positions.

Output: {"names", "ids", "tops" (top-level pathway indices per reaction), "pathways" (direct pathway indices per
         reaction), "topNames", "pathwayNames", "order": [a, b, ...], "mol": {"a", "b", "uses", "off", "ents"},
         "entities": {"names", "uses"}, "maxUses"}
"""
import gzip, json, sys
from collections import defaultdict
import networkx as nx
import numpy as np

MAX_USES = 100
SPRING_LENGTH = 30
src = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else 'reaction_graph.json'
d = json.load(gzip.open(src, 'rt'))
R = sorted(d['reactions'], key=lambda r: r['id'])
P, E = d['pathways'], d['entities']
assert 'input_entities' in R[0], 'regenerate the reactions JSON with the current reactome_reactions.py'
idx = {r['id']: i for i, r in enumerate(R)}

# top-level pathways above each pathway
parents = defaultdict(set)
for p, v in P.items():
    for c in v['sub']:
        parents[c].add(p)
memo = {}


def tops_of(p):
    if p not in memo:
        memo[p] = {p} if not parents[p] else set().union(*(tops_of(q) for q in parents[p]))
    return memo[p]


top_names = sorted({t for p in P for t in tops_of(p)}, key=lambda t: P[t]['name'])
top_idx = {t: i for i, t in enumerate(top_names)}
pw_names = sorted(P, key=lambda p: P[p]['name'])
pw_idx = {p: i for i, p in enumerate(pw_names)}

# reaction order
order = []
for r in R:
    for q in r['preceding']:
        if q in idx and q != r['id']:
            order += [idx[q], idx[r['id']]]

# shared entities
cons, prod = defaultdict(set), defaultdict(set)
for i, r in enumerate(R):
    for e in r['input_entities'] + r['catalyst_entities']:
        cons[e].add(i)
    for e in r['output_entities']:
        prod[e].add(i)
uses = {e: max(len(cons[e]), len(prod[e])) for e in E}
links = defaultdict(set)
for e in E:
    if uses[e] > MAX_USES:
        continue
    for a in prod[e]:
        for b in cons[e]:
            if a != b:
                links[(a, b)].add(e)
ents = sorted({e for s in links.values() for e in s}, key=lambda e: E[e]['name'])
ent_idx = {e: i for i, e in enumerate(ents)}
mol = {'a': [], 'b': [], 'uses': [], 'off': [0], 'ents': []}
for (a, b), s in sorted(links.items()):
    es = sorted(s, key=lambda e: (uses[e], E[e]['name']))
    mol['a'].append(a)
    mol['b'].append(b)
    mol['uses'].append(uses[es[0]])
    mol['ents'] += [ent_idx[e] for e in es]
    mol['off'].append(len(mol['ents']))

# starting positions
ug = nx.Graph()
ug.add_nodes_from(range(len(R)))
ug.add_edges_from(zip(order[0::2], order[1::2]))
ug.add_edges_from(zip(mol['a'], mol['b']))
pos = nx.spring_layout(ug, seed=1, iterations=60)
xy = np.array([pos[i] for i in range(len(R))])
lengths = [np.linalg.norm(xy[a] - xy[b]) for a, b in ug.edges()]
xy *= SPRING_LENGTH * 3 / max(np.median(lengths), 1e-9)

data = {
    'names': [r['name'] for r in R], 'ids': [r['id'] for r in R],
    'tops': [sorted({top_idx[t] for p in r['pathways'] for t in tops_of(p)}) for r in R],
    'pathways': [sorted(pw_idx[p] for p in r['pathways']) for r in R],
    'topNames': [P[t]['name'] for t in top_names], 'pathwayNames': [P[p]['name'] for p in pw_names],
    'order': order, 'mol': mol,
    'entities': {'names': [E[e]['name'] for e in ents], 'uses': [uses[e] for e in ents]},
    'maxUses': MAX_USES,
    'xy': [round(float(v), 1) for p in xy for v in p],
}
with open(out_path, 'w') as f:
    json.dump(data, f, separators=(',', ':'))
print('reactions', len(R), '| reaction-order links', len(order) // 2, '| shared-entity links', len(mol['a']),
      '(entities used by at most %d reactions: %d)' % (MAX_USES, len(ents)), '| wrote', out_path)
