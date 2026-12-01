// Precompute settled starting positions for the reaction graph page (_plots/reaction_graph).
// Runs the page's own physics (force_layout.js) on the links the page shows by default (reaction order, plus
// shared entities used by at most 20 reactions) until it cools down, and stores the positions as "xy" in
// reaction_graph.json. Reactions without those links keep a position from a spiral, and the page lays them out
// when they are shown. Run after export_reaction_graph.py:
//   node analysis/sup/settle_reaction_layout.js _plots/reaction_graph/reaction_graph.json
const fs = require('fs'), path = require('path');
const { createLayout } = require(path.join(__dirname, '../../_plots/reaction_graph/force_layout.js'));
const file = process.argv[2];
const d = JSON.parse(fs.readFileSync(file, 'utf8'));
const N = d.names.length, DEFAULT_USES = 20, seen = new Set(), pairs = [];
const add = (a, b) => { const k = a * N + b; if (a !== b && !seen.has(k)) { seen.add(k); pairs.push(a, b); } };
for (let j = 0; j < d.order.length; j += 2) add(d.order[j], d.order[j + 1]);
for (let j = 0; j < d.mol.a.length; j++) if (d.mol.uses[j] <= DEFAULT_USES) add(d.mol.a[j], d.mol.b[j]);
const L = createLayout(N, Int32Array.from(pairs), null, { alphaDecay: 0.006 });  // slower cooling than the page: a better start
const t0 = Date.now(); let ticks = 0;
while (L.running()) { L.tick(); ticks++; }
const xy = L.positions();
d.xy = Array.from(xy, v => Math.round(v * 10) / 10);
fs.writeFileSync(file, JSON.stringify(d));
console.log(`settled ${N} reactions, ${pairs.length / 2} links: ${ticks} ticks, ${((Date.now() - t0) / ticks).toFixed(1)} ms per tick; wrote ${file}`);
