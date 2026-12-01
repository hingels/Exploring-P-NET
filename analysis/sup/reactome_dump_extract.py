"""Stream a Reactome MySQL dump (gk_current.sql.gz) from stdin and keep only the tables needed
to place reactions between genes and pathways. Writes <out>/schema.json and <out>/<table>.tsv.gz.
Usage: curl -s URL | gunzip | python3 reactome_dump_extract.py OUT_DIR
"""
import gzip, json, os, re, sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

KEEP_TABLES = re.compile(r'^(DatabaseObject|StableIdentifier|Event|Event_2_.*|Pathway|Pathway_2_.*|'
                         r'ReactionlikeEvent|ReactionlikeEvent_2_.*|BlackBoxEvent.*|CatalystActivity|CatalystActivity_2_.*|'
                         r'Regulation|Regulation_2_.*|Complex_2_.*|EntitySet_2_.*|CandidateSet_2_.*|Polymer|Polymer_2_.*|'
                         r'EntityWithAccessionedSequence|GenomeEncodedEntity|PhysicalEntity|PhysicalEntity_2_.*|'
                         r'ReferenceEntity|ReferenceEntity_2_name|ReferenceSequence|ReferenceSequence_2_geneName|'
                         r'ReferenceGeneProduct|ReferenceIsoform|ReferenceDatabase|ReferenceDatabase_2_name)$')
KEEP_CLASSES = {
    'Pathway', 'TopLevelPathway', 'Reaction', 'BlackBoxEvent', 'Polymerisation', 'Depolymerisation',
    'FailedReaction', 'ReactionlikeEvent', 'CellLineagePath', 'CellDevelopmentStep',
    'EntityWithAccessionedSequence', 'Complex', 'DefinedSet', 'CandidateSet', 'OpenSet', 'EntitySet', 'Polymer',
    'SimpleEntity', 'GenomeEncodedEntity', 'OtherEntity', 'ChemicalDrug', 'ProteinDrug', 'RNADrug', 'Drug', 'Cell',
    'ReferenceGeneProduct', 'ReferenceIsoform', 'ReferenceDNASequence', 'ReferenceRNASequence', 'ReferenceMolecule',
    'ReferenceTherapeutic', 'Species', 'CatalystActivity', 'Regulation', 'PositiveRegulation', 'NegativeRegulation',
    'Requirement', 'PositiveGeneExpressionRegulation', 'NegativeGeneExpressionRegulation', 'ReferenceDatabase'}

TOK = re.compile(r"\(|\)|'((?:[^'\\]|\\.)*)'|(NULL)|([^,()']+)")
UNESC = re.compile(r'\\(.)')
ESC = {'n': ' ', 't': ' ', 'r': ' ', '0': ''}


def rows(values):
    row = None
    for m in TOK.finditer(values):
        t = m.group(0)
        if t == '(':
            row = []
        elif t == ')':
            yield row
            row = None
        elif row is not None:
            if m.group(1) is not None:
                row.append(UNESC.sub(lambda e: ESC.get(e.group(1), e.group(1)), m.group(1)).replace('\t', ' '))
            elif m.group(2):
                row.append('')
            else:
                row.append(m.group(3).strip())


schema, counts, files = {}, {}, {}
cur, cols = None, None
keep_si = set()  # StableIdentifier DB_IDs referenced by kept DatabaseObject rows
INS = re.compile(r'^INSERT INTO `([^`]+)` VALUES ')
for line in sys.stdin.buffer:
    line = line.decode('utf-8', 'replace')
    if line.startswith('CREATE TABLE'):
        cur = line.split('`')[1]
        cols = []
        schema[cur] = cols
        continue
    if cur is not None and line.startswith('  `'):
        cols.append(line.split('`')[1])
        continue
    m = INS.match(line)
    if not m:
        continue
    t = m.group(1)
    counts[t] = counts.get(t, 0)
    if not KEEP_TABLES.match(t):
        counts[t] += line.count('),(') + 1
        continue
    if t not in files:
        files[t] = gzip.open(os.path.join(out, t + '.tsv.gz'), 'wt')
        files[t].write('\t'.join(schema[t]) + '\n')
    f = files[t]
    hdr = schema[t]
    if t == 'DatabaseObject':
        ic, isi = hdr.index('_class'), hdr.index('stableIdentifier')
    for r in rows(line[m.end():]):
        counts[t] += 1
        if t == 'DatabaseObject':
            if r[ic] not in KEEP_CLASSES:
                continue
            if r[isi]:
                keep_si.add(r[isi])
        elif t == 'StableIdentifier' and r[0] not in keep_si:
            continue
        f.write('\t'.join(r) + '\n')

for f in files.values():
    f.close()
json.dump({'tables': schema, 'rows': counts, 'kept': sorted(files)}, open(os.path.join(out, 'schema.json'), 'w'), indent=1)
print('tables', len(schema), 'kept', len(files), file=sys.stderr)
