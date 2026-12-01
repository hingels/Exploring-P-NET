"""Build human gene -> reaction -> pathway links from tables extracted by reactome_dump_extract.py,
and compare with P-NET's local Reactome files (ReactomePathways.txt / Relation / .gmt).
Usage: python3 reactome_reactions.py EXTRACT_DIR REACTOME_DIR [OUT_JSON]
"""
import csv, gzip, json, os, sys
from collections import defaultdict

ext, rdir = sys.argv[1], sys.argv[2]
out_json = sys.argv[3] if len(sys.argv) > 3 else None
csv.field_size_limit(1 << 30)


def table(name):
    p = os.path.join(ext, name + '.tsv.gz')
    if not os.path.exists(p):
        return []
    with gzip.open(p, 'rt') as f:
        r = csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
        hdr = next(r)
        return [dict(zip(hdr, row)) for row in r]


def multi(name, col):
    d = defaultdict(list)
    for r in table(name):
        d[r['DB_ID']].append(r[col])
    return d


schema = json.load(open(os.path.join(ext, 'schema.json')))
cls, disp, si_of = {}, {}, {}
for r in table('DatabaseObject'):
    cls[r['DB_ID']] = r['_class']
    disp[r['DB_ID']] = r['_displayName']
    si_of[r['DB_ID']] = r['stableIdentifier']
stid = {r['DB_ID']: r['identifier'] for r in table('StableIdentifier')}
sid = {k: stid.get(v, '') for k, v in si_of.items()}

EVENT_RXN = {'Reaction', 'BlackBoxEvent', 'Polymerisation', 'Depolymerisation', 'FailedReaction', 'ReactionlikeEvent'}
PATH = {'Pathway', 'TopLevelPathway'}
human = lambda k: sid.get(k, '').startswith('R-HSA-')

has_event = multi('Pathway_2_hasEvent', 'hasEvent')
inputs = multi('ReactionlikeEvent_2_input', 'input')
outputs = multi('ReactionlikeEvent_2_output', 'output')
cat_of = multi('ReactionlikeEvent_2_catalystActivity', 'catalystActivity')
cat_pe = {r['DB_ID']: r['physicalEntity'] for r in table('CatalystActivity')}
preceding = multi('Event_2_precedingEvent', 'precedingEvent')
# regulation: newer schema has ReactionlikeEvent_2_regulatedBy; older has Regulation.regulatedEntity
regs = defaultdict(list)
for r in table('ReactionlikeEvent_2_regulatedBy'):
    regs[r['DB_ID']].append(r['regulatedBy'])
reg_rows = table('Regulation')
regulator = {r['DB_ID']: r.get('regulator', '') for r in reg_rows}
for r in reg_rows:
    if r.get('regulatedEntity'):
        regs[r['regulatedEntity']].append(r['DB_ID'])

children = defaultdict(list)
for t, c in [('Complex_2_hasComponent', 'hasComponent'), ('EntitySet_2_hasMember', 'hasMember'), ('CandidateSet_2_hasCandidate', 'hasCandidate')] + (
             [] if not os.environ.get('WITH_POLYMER') else [('Polymer_2_repeatedUnit', 'repeatedUnit')]):
    for k, v in multi(t, c).items():
        children[k] += v
ewas_ref = {r['DB_ID']: r['referenceEntity'] for r in table('EntityWithAccessionedSequence')}
gene_name = {}
for r in table('ReferenceSequence_2_geneName'):
    if r['geneName_rank'] == '0':
        gene_name[r['DB_ID']] = r['geneName']
ref_db = {r['DB_ID']: r.get('referenceDatabase', '') for r in table('ReferenceEntity')}
ref_gene = {r['DB_ID']: r.get('variantIdentifier', '') for r in table('ReferenceIsoform')}
# isoforms point at their parent product via isoformParent (ReferenceIsoform_2_isoformParent) if gene name missing
iso_parent = {k: v[0] for k, v in multi('ReferenceIsoform_2_isoformParent', 'isoformParent').items()}

gene_cache = {}


def genes(pe, stack=()):
    if pe in gene_cache:
        return gene_cache[pe]
    if pe in stack:
        return set()
    g = set()
    if pe in ewas_ref:
        ref = ewas_ref[pe]
        name = gene_name.get(ref) or gene_name.get(iso_parent.get(ref, ''), '')
        if name:
            g.add(name)
    for c in children.get(pe, []):
        g |= genes(c, stack + (pe,))
    gene_cache[pe] = g
    return g


rxns = sorted(k for k, c in cls.items() if c in EVENT_RXN and human(k))
paths = sorted(k for k, c in cls.items() if c in PATH and human(k))
roles = {}
for r in rxns:
    ri = set().union(*[genes(x) for x in inputs.get(r, [])]) if inputs.get(r) else set()
    ro = set().union(*[genes(x) for x in outputs.get(r, [])]) if outputs.get(r) else set()
    rc = set().union(*[genes(cat_pe.get(x, '')) for x in cat_of.get(r, [])]) if cat_of.get(r) else set()
    rr = set().union(*[genes(regulator.get(x, '')) for x in regs.get(r, [])]) if regs.get(r) else set()
    roles[r] = (ri, ro, rc, rr)

# pathway -> direct reactions and subpathways
p_rxn, p_sub = defaultdict(list), defaultdict(list)
rset, pset = set(rxns), set(paths)
for p in paths:
    for e in has_event.get(p, []):
        if e in rset:
            p_rxn[p].append(e)
        elif e in pset:
            p_sub[p].append(e)

# compare with local files
loc_paths = {l.split('\t')[0]: l.split('\t')[1] for l in open(os.path.join(rdir, 'ReactomePathways.txt'))
             if l.startswith('R-HSA-')}
loc_rel = {tuple(l.split()) for l in open(os.path.join(rdir, 'ReactomePathwaysRelation.txt')) if l.startswith('R-HSA-')}
loc_gmt = {}
for l in open(os.path.join(rdir, 'ReactomePathways.gmt')):
    f = l.rstrip('\n').split('\t')
    loc_gmt[f[1]] = set(f[3:])
dump_paths = {sid[p]: disp[p] for p in paths}
dump_rel = {(sid[p], sid[c]) for p in paths for c in p_sub[p]}


def closure_genes(defn):
    memo = {}

    def g(p, stack=()):
        if p in memo:
            return memo[p]
        if p in stack:
            return set()
        s = set()
        for r in p_rxn[p]:
            for i, part in enumerate(roles[r]):
                if i in defn:
                    s |= part
        for c in p_sub[p]:
            s |= g(c, stack + (p,))
        memo[p] = s
        return s
    return {sid[p]: g(p) for p in paths}


report = {
    'pathways': {'dump': len(dump_paths), 'local': len(loc_paths), 'shared': len(set(dump_paths) & set(loc_paths)),
                 'same_name': sum(dump_paths.get(k) == v for k, v in loc_paths.items())},
    'relations': {'dump': len(dump_rel), 'local': len(loc_rel), 'shared': len(dump_rel & loc_rel)},
    'reactions': len(rxns), 'reactions_with_genes': sum(1 for r in rxns if any(roles[r])),
}
for name, defn in [('in+out+cat', {0, 1, 2}), ('in+out+cat+reg', {0, 1, 2, 3})]:
    cg = closure_genes(defn)
    shared = [k for k in loc_gmt if k in cg]
    exact = sum(cg[k] == loc_gmt[k] for k in shared)
    jac = sum(len(cg[k] & loc_gmt[k]) / max(1, len(cg[k] | loc_gmt[k])) for k in shared) / max(1, len(shared))
    report['gmt_' + name] = {'shared_sets': len(shared), 'local_sets': len(loc_gmt), 'exact': exact,
                             'mean_jaccard': round(jac, 4)}
print(json.dumps(report, indent=1))

if out_json:
    rx_parents = defaultdict(list)
    for p in paths:
        for r in p_rxn[p]:
            rx_parents[r].append(sid[p])
    # physical entities as Reactome lists them on the reaction (compartment-specific: "ATP [cytosol]" and
    # "ATP [mitochondrial matrix]" are different entities), not broken down into genes
    ent_id = lambda pe: sid.get(pe) or 'db:' + pe
    used = set()

    def ents(pes):
        out = sorted({ent_id(pe) for pe in pes if pe})
        used.update(pe for pe in pes if pe)
        return out
    data = {
        'reactions': [{'id': sid[r], 'name': disp[r], 'class': cls[r], 'pathways': sorted(rx_parents[r]),
                       'input': sorted(roles[r][0]), 'output': sorted(roles[r][1]),
                       'catalyst': sorted(roles[r][2]), 'regulator': sorted(roles[r][3]),
                       'input_entities': ents(inputs.get(r, [])), 'output_entities': ents(outputs.get(r, [])),
                       'catalyst_entities': ents(cat_pe.get(x, '') for x in cat_of.get(r, [])),
                       'preceding': sorted(sid[x] for x in preceding.get(r, []) if x in rset)} for r in rxns],
        'pathways': {sid[p]: {'name': disp[p], 'sub': sorted(sid[c] for c in p_sub[p]),
                              'reactions': sorted(sid[r] for r in p_rxn[p])} for p in paths},
        'entities': {ent_id(pe): {'name': disp.get(pe, ''), 'class': cls.get(pe, '')} for pe in sorted(used)},
        'report': report,
    }
    json.dump(data, gzip.open(out_json, 'wt'))
