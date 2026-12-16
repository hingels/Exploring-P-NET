# Reference values for reimplementing P-NET

`pnet_reference.npz` holds the processed data, the masks, one set of trained weights, and what each step of the network should produce with them. It was exported from `pnet_one_file.py` with the weights of a default `run_me.py` training, and checked against a separate PyTorch version.

The file itself is not in this repository, because it contains per-sample data from the original authors' data files.

```python
import numpy as np
r = np.load('_reference/pnet_reference.npz')
x = r['x'].astype('float32')      # (1011, 27687)
batch = x[r['batch']]             # the 50 samples that the out_, loss_, grad_ and step_ values are for
# ... compute your h0 ...
print(abs(my_h0 - r['out_h0']).max())
```

## Contents

In the names below, `i` is a layer (0 to 5) and `k` is a head (1 to 6). Head `k` reads layer `k - 1`.

| Names | What it is |
|---|---|
| `x`, `y` | Inputs (samples × 3 per gene: mutation, deep deletion, amplification) and labels (1 = metastatic) |
| `sample_names`, `gene_names` | Row names of `x`, and the gene of each h0 node |
| `is_train`, `is_validation`, `is_test` | The fixed split, as True/False per sample |
| `h1_pathway_ids` … `h5_pathway_ids`, `h1_pathway_names` … | Which pathway each node of h1 to h5 is |
| `edges1` … `edges5` | Allowed connections into h1 to h5: one row per connection, (node in the layer below, node in this layer) |
| `w0`, `b0` | h0's weights, in the order of `x`'s columns, and biases |
| `w1` … `w5`, `b1` … `b5` | The pathway layers' weights, one per row of `edges`*i*, and biases |
| `v1` … `v6`, `c1` … `c6` | Each head's weights and bias |
| `batch` | Row numbers of the 50 training samples used for the values below |
| `out_h0` … `out_h5` | Each layer's output, after tanh |
| `out_z1` … `out_z6`, `out_o1` … `out_o6` | Each head's weighted sum, and its sigmoid |
| `out_prediction` | The mean of the six heads |
| `loss_heads`, `loss_l2`, `loss_total` | Each head's cross-entropy (before its loss weight), the L2 penalty, and the full loss |
| `grad_w0`, `grad_b0`, … | Gradient of `loss_total` for each weight and bias |
| `step_w0`, `step_b0`, … | Each weight and bias after one Adam step from zero moments, with learning rate 0.001 |
| `prediction_all` | The prediction for all 1,011 samples |
| `threshold`, `test_auc`, `test_auprc` | Threshold chosen on the training samples, and scores on the 102 test samples |

## A checking order

Each step relies only on the ones before it, so the first mismatch points to the mistake.

1. `out_h0`, then `out_h1` to `out_h5`
2. `out_z1` to `out_z6`, then `out_o1` to `out_o6` and `out_prediction`
3. `loss_heads`, `loss_l2`, `loss_total`
4. `grad_…`, if you write backpropagation yourself. Start with `grad_c6` and `grad_v6`, and work back to `grad_w0`.
5. `step_…`
6. `prediction_all`, `threshold`, `test_auc`, `test_auprc`
7. A full training from random weights. It won't match exactly, but eight runs of a fast version scored test AUCs of 0.928 to 0.951.

## How close is close enough

With 32-bit numbers, the PyTorch version matched to about 5e-7 for layer outputs, 5e-6 for `out_z`, and 1e-4 for gradients (the largest gradient is above 20).

PyTorch's Adam won't match `step_…` exactly with `eps=1e-7`, because Keras 2.2.4 uses `eps` at a different point in the formula. `eps=1e-7 / 0.001 ** 0.5` reproduces Keras's first step. The difference only affects weights with near-zero gradients, so it doesn't matter for real training.
