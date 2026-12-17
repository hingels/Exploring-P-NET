"""+1 or -1 for every pathway-to-pathway edge: -1 where the child is a negative regulator of its parent, judging by its name.
Usage, to print every -1 edge for checking: python sign_masks.py REPO_FOLDER
"""
import re, sys
FOLDER = '/_database/pathways/Reactome/'
# The word usually comes first ("Negative regulation of MET activity"), but a few names end with it ("EGFR downregulation").
NEGATIVE = re.compile(r'^(Negative (epigenetic )?regulat(ion|ors)|Inhibition|Down-?regulation|Suppression|Repression|Attenuation|Deactivation|Termination|Silencing|Antagonism)\b|\b(Down-?regulation|Attenuation)$', re.I)
# Names that match although the child doesn't work against this parent: (child, parent): reason
EXCEPTIONS = {
    ('Inhibition of TSC complex formation by PKB', 'mTOR signalling'): 'TSC inhibits mTOR, so inhibiting TSC activates mTOR',
    ('Downregulation of ERBB2:ERBB3 signaling', 'Downregulation of ERBB2 signaling'): 'the parent is itself the downregulation; its own edge has the -1',
    ('Repression of WNT target genes', 'Degradation of beta-catenin by the destruction complex'): 'both switch WNT signaling off',
    ('Inhibition of the proteolytic activity of APC/C required for the onset of anaphase by mitotic spindle checkpoint components', 'Mitotic Spindle Checkpoint'): 'inhibiting APC/C is what the checkpoint does'}
def reactome(root):
    names = dict(l.rstrip('\n').split('\t')[:2] for l in open(root + FOLDER + 'ReactomePathways.txt', encoding='utf8') if l.rstrip().endswith('Homo sapiens'))
    edges = {tuple(l.split()) for l in open(root + FOLDER + 'ReactomePathwaysRelation.txt') if 'R-HSA' in l}  # (parent, child)
    return {k: v.strip() for k, v in names.items()}, edges
def edge_sign(child, parent, names, edges):
    if child == parent: return 1  # P-NET's copy of a pathway into the next layer
    assert (parent, child) in edges, (parent, child)
    return -1 if NEGATIVE.search(names[child]) and (names[child], names[parent]) not in EXCEPTIONS else 1
def sign_masks(root, ids, edge_lists):
    """ids: pathway IDs of h1 to h5. edge_lists: (node below, node) rows into h2 to h5. Returns one array of +1/-1 per edge list."""
    names, edges = reactome(root); return [[edge_sign(ids[i][a], ids[i+1][b], names, edges) for a, b in e] for i, e in enumerate(edge_lists)]
if __name__ == '__main__':
    import numpy as np
    R = np.load(sys.argv[1] + '/_reference/pnet_reference.npz'); ids = [R['h%d_pathway_ids' % i] for i in range(1, 6)]; E = [R['edges%d' % i] for i in range(2, 6)]; S = sign_masks(sys.argv[1], ids, E); names, _ = reactome(sys.argv[1]); used = set()
    for i, (e, s) in enumerate(zip(E, S)):
        same = sum(ids[i][a] == ids[i+1][b] for a, b in e); print('\nh%d -> h%d: %d edges, %d of them copies, %d negative' % (i + 1, i + 2, len(e), same, s.count(-1)))
        for (a, b), k in zip(e, s):
            pair = names[ids[i][a]], names[ids[i+1][b]]; used.add(pair)
            if k < 0: print('  -1  %s -> %s' % pair)
            elif pair in EXCEPTIONS: print('  +1  %s -> %s (exception: %s)' % (*pair, EXCEPTIONS[pair]))
    assert set(EXCEPTIONS) <= used
