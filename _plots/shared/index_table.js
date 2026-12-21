// The index table, shared by the dependency graph and the layer map so the two stay identical.
// Each page's folder links to this file, and each artifact is published with a copy of it.
// indexTable(m) returns the table's HTML; m(tex) wraps a TeX string the way the calling page typesets math.
// In the cells, $...$ is TeX and the rest is plain text.
window.indexTable = m => {
  const rows = [
    ['$\\mathbf x\\equiv\\mathbf h_{-1}$', '$i_{-1}$', 'the 27,687 inputs'],
    ['$\\boldsymbol{\\zeta}_l=W_l\\mathbf h_{l-1}+\\mathbf b_l$', '$j_l$', 'the $N_l$ nodes of layer $l$'],
    ['$\\mathbf h_l=\\tanh(\\boldsymbol{\\zeta}_l)$', '$i_l$', 'the same $N_l$ nodes'],
    ['$W_l$', '$p_l,\\ i_{l-1}$', 'row: the $N_l$ pre-activations $\\boldsymbol{\\zeta}_l$ of layer $l$; column: the $N_{l-1}$ activations $\\mathbf h_{l-1}$ of layer $l-1$'],
    ['$\\mathbf b_l$', '$p_l$', 'the $N_l$ pre-activations $\\boldsymbol{\\zeta}_l$ of layer $l$'],
    ['$\\mathbf v_m$', '$i_{m-1}$', 'the $N_{m-1}$ activations $\\mathbf h_{m-1}$ of layer $m-1$'],
    ['$z_m,\\ o_m,\\ c_m,\\ \\Omega,\\ \\mathcal L$', 'none', 'N/A (scalars)'],
  ];
  const esc = s => s.replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const cell = s => s.split('$').map((t, i) => i % 2 ? m(t) : esc(t)).join('');
  return '<table class="index-table"><thead><tr><th scope="col">Quantity</th><th scope="col">Index</th><th scope="col">Runs over</th></tr></thead><tbody>' +
    rows.map(([q, i, r]) => `<tr><th scope="row">${cell(q)}</th><td>${cell(i)}</td><td>${cell(r)}</td></tr>`).join('') +
    '</tbody></table>';
};
