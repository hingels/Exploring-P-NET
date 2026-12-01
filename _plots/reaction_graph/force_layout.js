/* Force-directed layout for the reaction graph page.

Physics in the style of d3-force: each tick applies link springs, Barnes-Hut many-body repulsion and a weak pull
toward the center to the velocities, then friction, then moves the nodes. A "temperature" (alpha) scales every
force and decays toward zero, so the layout cools down and stops instead of oscillating forever. A link's
strength is divided by the smaller of its two ends' link counts, so hubs with many links do not get yanked around.

The same file runs in two places:
  - in the page, as a Web Worker, so the physics never holds up drawing, panning or zooming;
  - in Node, through analysis/sup/settle_reaction_layout.js, to precompute settled starting positions.
*/
(function () {
'use strict';

const DEFAULTS = {
  linkDistance: 30,   // rest length of a link
  linkStrength: 1,    // multiplied by 1 / (smaller link count of the link's two ends)
  repulsion: 30,      // many-body strength (all nodes push each other apart)
  friction: 0.4,      // share of velocity lost per tick
  gravity: 0.02,      // pull toward the center, keeps separate clusters from drifting away
  theta: 1.1,         // Barnes-Hut accuracy: larger is faster and coarser
  repelEvery: 2,      // recompute repulsion every this many ticks; it changes slowly, and it is most of a tick's cost
  alphaMin: 0.002,    // the layout stops once alpha falls below this
  alphaDecay: 0.0228, // about 300 ticks from alpha 1 to alphaMin
};

function createLayout(n, links, xy, params) {
  const P = Object.assign({}, DEFAULTS, params || {});
  const x = new Float64Array(n), y = new Float64Array(n), vx = new Float64Array(n), vy = new Float64Array(n);
  const fixed = new Uint8Array(n), fx = new Float64Array(n), fy = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (xy && isFinite(xy[2 * i]) && isFinite(xy[2 * i + 1])) { x[i] = xy[2 * i]; y[i] = xy[2 * i + 1]; }
    else { const r = 10 * Math.sqrt(0.5 + i), a = i * Math.PI * (3 - Math.sqrt(5)); x[i] = r * Math.cos(a); y[i] = r * Math.sin(a); }
  }
  const m = links.length / 2, deg = new Int32Array(n);
  for (let j = 0; j < links.length; j++) deg[links[j]]++;
  const bias = new Float64Array(m), lstr = new Float64Array(m);
  function linkParams() {
    for (let k = 0; k < m; k++) {
      const s = links[2 * k], t = links[2 * k + 1];
      bias[k] = deg[s] / (deg[s] + deg[t]);
      lstr[k] = P.linkStrength / Math.min(deg[s], deg[t]);
    }
  }
  linkParams();
  let alpha = 1, alphaTarget = 0;

  // ---------- Barnes-Hut quadtree in flat arrays ----------
  let cap = 0, kids, qm, qsx, qsy, qsize, leaf, next = new Int32Array(n);
  function grow(need) {
    if (need <= cap) return;
    let c = Math.max(need, cap * 2, 1024);
    const k2 = new Int32Array(c * 4), m2 = new Float64Array(c), x2 = new Float64Array(c), y2 = new Float64Array(c), s2 = new Float64Array(c), l2 = new Int32Array(c);
    if (cap) { k2.set(kids); m2.set(qm); x2.set(qsx); y2.set(qsy); s2.set(qsize); l2.set(leaf); }
    kids = k2; qm = m2; qsx = x2; qsy = y2; qsize = s2; leaf = l2; cap = c;
  }
  let count = 0, rx0 = 0, ry0 = 0;
  const ox = new Float64Array(64), oy = new Float64Array(64);
  function newNode(size) {
    grow(count + 1);
    const q = count++;
    kids[4 * q] = kids[4 * q + 1] = kids[4 * q + 2] = kids[4 * q + 3] = -1;
    qm[q] = 0; qsx[q] = 0; qsy[q] = 0; qsize[q] = size; leaf[q] = -1;
    return q;
  }
  function build() {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) { if (x[i] < x0) x0 = x[i]; if (x[i] > x1) x1 = x[i]; if (y[i] < y0) y0 = y[i]; if (y[i] > y1) y1 = y[i]; }
    const size = Math.max(x1 - x0, y1 - y0, 1) * 1.0001;
    rx0 = x0; ry0 = y0; count = 0; newNode(size);
    for (let i = 0; i < n; i++) insert(i);
  }
  function insert(i) {
    let q = 0, bx = rx0, by = ry0, depth = 0;
    for (;;) {
      const empty = qm[q] === 0;
      qm[q] += 1; qsx[q] += x[i]; qsy[q] += y[i];
      if (empty && leaf[q] === -1 && kids[4 * q] === -1 && kids[4 * q + 1] === -1 && kids[4 * q + 2] === -1 && kids[4 * q + 3] === -1) { leaf[q] = i; next[i] = -1; return; }
      const h = qsize[q] / 2;
      if (leaf[q] >= 0) {
        const b = leaf[q];
        if (depth > 40 || (Math.abs(x[b] - x[i]) < 1e-9 && Math.abs(y[b] - y[i]) < 1e-9)) { next[i] = b; leaf[q] = i; return; }
        // split: move the chain headed by b (all at b's position) into its quadrant
        leaf[q] = -2;
        const qb = (x[b] >= bx + h ? 1 : 0) + (y[b] >= by + h ? 2 : 0);
        const c = newNode(h);
        kids[4 * q + qb] = c;
        for (let k = b; k >= 0; k = next[k]) { qm[c] += 1; qsx[c] += x[k]; qsy[c] += y[k]; }
        leaf[c] = b;
      }
      const qi = (x[i] >= bx + h ? 1 : 0) + (y[i] >= by + h ? 2 : 0);
      if (qi & 1) bx += h;
      if (qi & 2) by += h;
      let c = kids[4 * q + qi];
      if (c === -1) { c = newNode(h); kids[4 * q + qi] = c; }
      q = c; depth++;
    }
  }
  let stack = new Int32Array(1024), tickNo = 0;
  const rax = new Float64Array(n), ray = new Float64Array(n);  // repulsion per unit of alpha, reused between recomputations
  function repel(strength) {
    const th2 = P.theta * P.theta;
    for (let i = 0; i < n; i++) {
      let sp = 0; stack[sp++] = 0;
      let ax = 0, ay = 0;
      const xi = x[i], yi = y[i];
      while (sp) {
        const q = stack[--sp];
        if (qm[q] === 0) continue;
        if (leaf[q] >= 0) {
          for (let b = leaf[q]; b >= 0; b = next[b]) {
            if (b === i) continue;
            let dx = x[b] - xi, dy = y[b] - yi, l = dx * dx + dy * dy;
            if (l === 0) { dx = (Math.random() - 0.5) * 1e-3; dy = (Math.random() - 0.5) * 1e-3; l = dx * dx + dy * dy; }
            if (l < 1) l = Math.sqrt(l);
            ax += dx * strength / l; ay += dy * strength / l;
          }
          continue;
        }
        const cx = qsx[q] / qm[q], cy = qsy[q] / qm[q];
        const dx = cx - xi, dy = cy - yi;
        let l = dx * dx + dy * dy;
        const w = qsize[q];
        if (w * w / th2 < l) {
          if (l < 1) l = Math.sqrt(l);
          ax += dx * strength * qm[q] / l; ay += dy * strength * qm[q] / l;
          continue;
        }
        if (sp + 4 > stack.length) { const s2 = new Int32Array(stack.length * 2); s2.set(stack); stack = s2; }
        for (let k = 0; k < 4; k++) { const c = kids[4 * q + k]; if (c >= 0) stack[sp++] = c; }
      }
      rax[i] = ax; ray[i] = ay;
    }
  }

  function tick() {
    alpha += (alphaTarget - alpha) * P.alphaDecay;
    // links (d3-force's forceLink)
    for (let k = 0; k < m; k++) {
      const s = links[2 * k], t = links[2 * k + 1];
      let dx = x[t] + vx[t] - x[s] - vx[s], dy = y[t] + vy[t] - y[s] - vy[s];
      let l = Math.sqrt(dx * dx + dy * dy) || 1e-6;
      l = (l - P.linkDistance) / l * alpha * lstr[k];
      dx *= l; dy *= l;
      const b = bias[k];
      vx[t] -= dx * b; vy[t] -= dy * b;
      vx[s] += dx * (1 - b); vy[s] += dy * (1 - b);
    }
    // many-body repulsion (forceManyBody) and the pull toward the center (forceX / forceY)
    if (tickNo++ % P.repelEvery === 0) { build(); repel(-P.repulsion); }
    for (let i = 0; i < n; i++) { vx[i] += rax[i] * alpha; vy[i] += ray[i] * alpha; }
    const g = P.gravity * alpha;
    for (let i = 0; i < n; i++) { vx[i] -= x[i] * g; vy[i] -= y[i] * g; }
    const keep = 1 - P.friction;
    for (let i = 0; i < n; i++) {
      if (fixed[i]) { x[i] = fx[i]; y[i] = fy[i]; vx[i] = 0; vy[i] = 0; continue; }
      vx[i] *= keep; vy[i] *= keep; x[i] += vx[i]; y[i] += vy[i];
    }
  }

  return {
    tick,
    get alpha() { return alpha; },
    running() { return alpha >= P.alphaMin || alphaTarget > 0; },
    reheat(a) { alpha = Math.max(alpha, a); },
    setAlpha(a) { alpha = a; },
    setTarget(a) { alphaTarget = a; },
    setParams(p) { Object.assign(P, p); linkParams(); tickNo = 0; },
    fix(i, px, py) { fixed[i] = 1; fx[i] = px; fy[i] = py; },
    unfix(i) { fixed[i] = 0; },
    positions(out) { out = out || new Float32Array(2 * n); for (let i = 0; i < n; i++) { out[2 * i] = x[i]; out[2 * i + 1] = y[i]; } return out; },
  };
}

// ---------- Web Worker protocol ----------
// in:  {type:'init', n, links, xy, params, alpha} | {type:'params', params} | {type:'pause'} | {type:'resume'}
//      {type:'reheat', alpha} | {type:'fix', i, x, y} | {type:'unfix', i}
// out: {xy: Float32Array, alpha, running}
if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof module === 'undefined') {
  let L = null, paused = false, timer = 0, lastPost = 0, dirty = false;
  const post = force => {
    const now = Date.now();
    if (!force && now - lastPost < 4) { dirty = true; return; }
    lastPost = now; dirty = false;
    const xy = L.positions();
    self.postMessage({ xy, alpha: L.alpha, running: L.running() && !paused }, [xy.buffer]);
  };
  const loop = () => {
    timer = 0;
    if (!L || paused) return;
    if (L.running()) { L.tick(); post(false); timer = setTimeout(loop, 0); }
    else post(true);
  };
  const kick = () => { if (!timer && !paused) timer = setTimeout(loop, 0); };
  self.onmessage = e => {
    const d = e.data;
    if (d.type === 'init') { L = createLayout(d.n, d.links, d.xy, d.params); if (d.alpha != null) L.setAlpha(d.alpha); kick(); post(true); }
    else if (!L) return;
    else if (d.type === 'params') { L.setParams(d.params); L.reheat(0.3); kick(); }
    else if (d.type === 'pause') { paused = true; post(true); }
    else if (d.type === 'resume') { paused = false; kick(); }
    else if (d.type === 'reheat') { L.reheat(d.alpha); kick(); }
    else if (d.type === 'fix') { L.fix(d.i, d.x, d.y); L.setTarget(0.1); L.reheat(0.1); kick(); }
    else if (d.type === 'unfix') { L.unfix(d.i); L.setTarget(0); kick(); }
  };
}

if (typeof module !== 'undefined') module.exports = { createLayout, DEFAULTS };
})();
