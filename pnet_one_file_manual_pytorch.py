# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# This is a Jupytext file.

# %%
import numpy as np
r = np.load('_reference/pnet_reference.npz')
x = r['x'].astype('float32')      # (1011, 27687)
batch = x[r['batch']]             # the 50 samples that the out_, loss_, grad_ and step_ values are for
batch

# %%
x

# %%
from matplotlib import pyplot as plt
plt.matshow(x)
plt.axis('off')
plt.axis('equal')

# %%
import pandas as pd
# with np.load('_reference/pnet_reference.npz') as data:
#     df = pd.DataFrame({key: data[key] for key in data.files})
# df

with np.load('_reference/pnet_reference.npz') as data:
    summary = pd.DataFrame([
        {"key": k, "shape": data[k].shape, "rank": len(data[k].shape), "dtype": data[k].dtype}
        for k in data.files
    ])
ranks = summary['rank'].unique()
for rank, name in zip(ranks, ['Scalars:', 'Vectors:', 'Matrices:']):
    # print(summary[summary['rank']==rank])
    _ = summary[summary['rank']==rank]['key'].to_numpy()
    _.sort()
    print(name)
    print(_)
    print()

# %%
summary[summary['rank']==2]

# %%

# %%
r['out_h0']

# %%
x = r['x'][r['batch']]

# %%
x


# %%
def get_z0(x, w0, b0):
    print(w0.dtype, x.dtype)
    weighted_x = w0*x
    a, b = weighted_x.shape
    assert b/3 == b//3
    weighted_x_in_threes = np.reshape(weighted_x, shape=(a,b//3,3))
    z = weighted_x_in_threes.sum(axis=-1) + b0
    
    print(f"{w0.shape=}")
    print(f"{x.shape=}")
    print()
    print(f"{weighted_x.shape=}")
    print()
    print(f"{weighted_x_in_threes.shape=}")
    print()
    print(f"{b0.shape=}")
    print()
    print(f"{z.shape=}")

    return z

class Expr(str):
    def __add__(self, other):
        return Expr(f'{self}+{other}')
    def __mul__(self, other):
        return Expr(f'{self}*{other}')

_rows, _cols = 4, 6
get_z0(
    np.reshape(np.array([Expr(f'x{i}') for i in range(_rows*_cols)], dtype=object), (_rows,_cols)),
    np.array([Expr(f'w{i}') for i in range(_cols)], dtype=object),
    np.array([Expr(f'b{i}') for i in range(_cols//3)], dtype=object)
)
# np.reshape([f'+x{i}' for i in range(_rows*_cols)], (_rows,_cols))

# %%
z0 = get_z0(r['x'][r['batch']], r['w0'], r['b0'])

# %%
h0 = np.tanh(z0)
h0

# %%
r['out_h0']

# %%
np.sum(np.abs(np.tanh(z) - r['out_h0']) > 1e-5)

# %%

# %%
W1 = np.zeros(shape = (1387, 9229))
W1.T[*r['edges1'].T] = r['w1']
W1

# %%
h0.shape

# %%
np.einsum('ik,jk', W1, h0).T

# %%
z1 = np.einsum('ik,jk', W1, h0).T + r['b1']
h1 = np.tanh(z1)
h1

# %%
r['out_h1']

# %%
zo1 = (h0 * r['v1']).sum(axis=1) + r['c1']
o1 = sigmoid(zo1)
o1

# %%
r['out_o1']


# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

layer_sizes = [9229, 1387, 1066, 447, 147, 26]
h_list = [h0]
o_list = [o1]
for i, size_i in enumerate(layer_sizes):
    if i == 0: continue
    print(i, size_i)
    size_iMinus1, h_iMinus1 = layer_sizes[i-1], h_list[i-1]
    W_i = np.zeros(shape = (size_i, size_iMinus1))
    W_i.T[*r[f'edges{i}'].T] = r[f'w{i}']
    
    z_i = np.einsum('jl,kl', W_i, h_iMinus1).T + r[f'b{i}']
    h_i = np.tanh(z_i)
    
    zo_iPlus1 = (h_i * r[f'v{i+1}']).sum(axis=1) + r[f'c{i+1}']
    o_iPlus1 = sigmoid(zo_iPlus1)
    
    h_list.append(h_i)
    o_list.append(o_iPlus1)
len(h_list)

# %%
o_list[-1]

# %%
r['out_o6']

# %%
prediction = np.mean(o_list, axis=0)
prediction

# %%
r['out_prediction']

# %%

# %%
import torch

# device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
device = "cpu"
print(f"Using {device} device")

# # Define model
# class NeuralNetwork(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.flatten = nn.Flatten()
#         self.linear_relu_stack = nn.Sequential(
#             nn.Linear(28*28, 512),
#             nn.ReLU(),
#             nn.Linear(512, 512),
#             nn.ReLU(),
#             nn.Linear(512, 10)
#         )

#     def forward(self, x):
#         x = self.flatten(x)
#         logits = self.linear_relu_stack(x)
#         return logits

# model = NeuralNetwork().to(device)
# print(model)

# %%

# %%
list(r.keys())

# %%

# %%
# @title
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.path import Path
import numpy as np

def _draw_bracket(ax, btype, lw=2.0, color='black'):
    """Draws a scalable vector bracket filling (0, 1) vertically in ax."""
    x_left, x_right = 0.25, 0.75
    y_bot, y_top = 0.02, 0.98

    if btype == '[':
        verts = [(x_right, y_bot), (x_left, y_bot), (x_left, y_top), (x_right, y_top)]
        codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]
    elif btype == ']':
        verts = [(x_left, y_bot), (x_right, y_bot), (x_right, y_top), (x_left, y_top)]
        codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]
    elif btype == '(':
        verts = [(x_right, y_bot), (x_left, 0.25), (x_left, 0.75), (x_right, y_top)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    elif btype == ')':
        verts = [(x_left, y_bot), (x_right, 0.25), (x_right, 0.75), (x_left, y_top)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    elif btype == '{':
        verts = [
            (x_right, y_bot), (0.5, y_bot), (0.5, 0.12), (0.5, 0.38),
            (0.5, 0.5), (x_left, 0.5), (x_left, 0.5),
            (0.5, 0.5), (0.5, 0.62), (0.5, 0.88),
            (0.5, y_top), (x_right, y_top), (x_right, y_top)
        ]
        codes = [Path.MOVETO] + [Path.CURVE4] * 12
    elif btype == '}':
        verts = [
            (x_left, y_bot), (0.5, y_bot), (0.5, 0.12), (0.5, 0.38),
            (0.5, 0.5), (x_right, 0.5), (x_right, 0.5),
            (0.5, 0.5), (0.5, 0.62), (0.5, 0.88),
            (0.5, y_top), (x_left, y_top), (x_left, y_top)
        ]
        codes = [Path.MOVETO] + [Path.CURVE4] * 12

    patch = mpatches.PathPatch(
        Path(verts, codes), facecolor='none', edgecolor=color,
        lw=lw, capstyle='round', joinstyle='round'
    )
    ax.add_patch(patch)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')


def plot_matrix_equation(items, titles=None, cmap='Blues', vmin=None, vmax=None,
                         show_values=True, show_grid=True, val_fmt="{:.2g}",
                         cell_size=0.65, symbol_width=0.6, bracket_width=0.3,
                         bracket_grow=0.6, shared_scale=True, **imshow_kwargs):
    """
    Plots an equation from a flat list of matrices, operator strings, and brackets.
    Example `items`: ['{', '(', A, '+', B, ')', r'$\\times$', C, '}', '=', D]

    Parameters:
    - vmin, vmax: float, optional
        Explicit minimum and maximum data values for colormap scaling. If None,
        they are inferred from the matrices (globally if `shared_scale=True`,
        or per-matrix if `shared_scale=False`).
    - show_grid: bool, default True
        Whether to draw subtle border lines between matrix cells.
    - cell_size: float, default 0.65
        Width and height (in inches) of a single 1x1 matrix cell.
    - symbol_width: float, default 0.6
        Horizontal width (in inches) of each operator symbol subplot,
        independent of `cell_size`.
    - bracket_width: float, default 0.3
        Horizontal width (in inches) of each bracket subplot,
        independent of `cell_size`.
    - bracket_grow: float, default 0.6
        Extra vertical height (measured in matrix rows) added to a bracket pair
        beyond the tallest item inside it.
    - **imshow_kwargs:
        Any additional keyword arguments passed directly to `ax.imshow()`.
    """
    open_to_close = {'(': ')', '[': ']', '{': '}'}
    close_to_open = {')': '(', ']': '[', '}': '{'}

    # 1. Tokenize items
    tokens = []
    mat_idx = 0
    for item in items:
        if isinstance(item, str):
            s = item.strip()
            if s in open_to_close or s in close_to_open:
                tokens.append({'type': 'bracket', 'val': s, 'height': 0.0})
            else:
                tokens.append({'type': 'op', 'val': item, 'height': 1.0})
        else:
            arr = np.asarray(item)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            rows, cols = arr.shape
            title = titles[mat_idx] if (titles and mat_idx < len(titles)) else None
            tokens.append({
                'type': 'matrix', 'val': arr,
                'rows': rows, 'cols': cols,
                'height': float(rows), 'title': title
            })
            mat_idx += 1

    # 2. Match brackets and compute dynamic heights bottom-up
    stack = []
    pairs = []
    for idx, tok in enumerate(tokens):
        if tok['type'] == 'bracket':
            b = tok['val']
            if b in open_to_close:
                stack.append((idx, b))
            else:
                if not stack:
                    raise ValueError(f"Unmatched closing bracket '{b}' at index {idx}.")
                open_idx, open_b = stack.pop()
                if open_b != close_to_open[b]:
                    raise ValueError(f"Mismatched closing bracket '{b}' at index {idx}.")
                pairs.append((open_idx, idx))
    if stack:
        unclosed_idx, unclosed_b = stack[-1]
        raise ValueError(f"Unclosed bracket '{unclosed_b}' at index {unclosed_idx}.")

    for open_idx, close_idx in pairs:
        inner_heights = [tokens[k]['height'] for k in range(open_idx + 1, close_idx)]
        max_inner = max(inner_heights) if inner_heights else 1.0
        b_height = max_inner + bracket_grow
        tokens[open_idx]['height'] = b_height
        tokens[close_idx]['height'] = b_height

    # 3. Calculate GridSpec layout (widths in inches, heights in matrix rows)
    max_total_height = max(t['height'] for t in tokens)
    width_inches = [
        t['cols'] * cell_size if t['type'] == 'matrix'
        else (bracket_width if t['type'] == 'bracket' else symbol_width)
        for t in tokens
    ]

    fig_width = sum(width_inches)
    fig_height = max_total_height * cell_size + (0.6 if titles else 0.2)

    fig = plt.figure(figsize=(fig_width, fig_height))
    outer_gs = gridspec.GridSpec(1, len(tokens), width_ratios=width_inches, wspace=0.12)

    all_mats = [t['val'] for t in tokens if t['type'] == 'matrix']
    if shared_scale and all_mats:
        global_vmin = min(m.min() for m in all_mats)
        global_vmax = max(m.max() for m in all_mats)

    def get_centered_ax(col_idx, item_height):
        if np.isclose(item_height, max_total_height):
            return fig.add_subplot(outer_gs[col_idx])
        pad = (max_total_height - item_height) / 2.0
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=outer_gs[col_idx],
            height_ratios=[pad, item_height, pad], hspace=0
        )
        _, mid_spec, _ = inner_gs
        return fig.add_subplot(mid_spec)

    # 4. Render elements
    for idx, t in enumerate(tokens):
        if t['type'] == 'matrix':
            m, rows, cols = t['val'], t['rows'], t['cols']
            ax = get_centered_ax(idx, t['height'])

            # Determine effective vmin and vmax (manual overrides take precedence)
            eff_vmin = vmin if vmin is not None else (global_vmin if shared_scale else m.min())
            eff_vmax = vmax if vmax is not None else (global_vmax if shared_scale else m.max())

            im_kw = {
                'cmap': cmap,
                'vmin': eff_vmin,
                'vmax': eff_vmax,
                'aspect': 'equal'
            }
            im_kw.update(imshow_kwargs)

            # Strip vmin/vmax if a custom `norm` was provided in imshow_kwargs
            if im_kw.get('norm') is not None:
                if vmin is None:
                    im_kw.pop('vmin', None)
                if vmax is None:
                    im_kw.pop('vmax', None)

            ax.imshow(m, **im_kw)
            ax.set_xticks([])
            ax.set_yticks([])

            if show_grid:
                ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
                ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
                ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5, alpha=0.2)
                ax.tick_params(which='minor', bottom=False, left=False)

            if t['title']:
                ax.set_title(t['title'], fontsize=13, pad=8)

            if show_values:
                thresh = (eff_vmin + eff_vmax) / 2.0
                for (r, c), val in np.ndenumerate(m):
                    color = 'white' if (eff_vmax > eff_vmin and val > thresh) else 'black'
                    ax.text(c, r, val_fmt.format(val), ha='center', va='center',
                            color=color, fontsize=11, fontweight='bold')

        elif t['type'] == 'bracket':
            ax_b = get_centered_ax(idx, t['height'])
            _draw_bracket(ax_b, t['val'])

        elif t['type'] == 'op':
            ax_sym = fig.add_subplot(outer_gs[idx])
            ax_sym.axis('off')
            ax_sym.text(0.5, 0.5, t['val'], fontsize=20, ha='center', va='center')

    plt.tight_layout()
    return fig



# %%
# Create matrices of varying dimensions
A = np.random.randint(0, 5, size=(4, 2))
B = np.random.randint(0, 5, size=(2, 3))
C = np.random.randint(0, 5, size=(4, 3))
D = A @ B + C

fig = plot_matrix_equation(
    ['{', '[', A, r"$\times$", B, ']', '}', "$+$", C, "$=$", D],
    titles=["A (4×2)", "B (2×3)", "C (4×3)", "D (4×3)"],
    cmap="YlGnBu",
    shared_scale=False  # False is helpful for multiplication when D has much larger numbers
)

# %%
