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
from matplotlib import pyplot as plt

# %%
r = np.load('_reference/pnet_reference.npz')
x_full = r['x'].astype('float32')      # (1011, 27687)
x_batch = x_full[r['batch']]             # the 50 samples that the out_, loss_, grad_ and step_ values are for
x_full.shape, x_batch.shape

# %%
alpha_values = np.array([2,7,20,54,148,400])
def alpha(head: int):
    return alpha_values[head-1]

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def frobenius_norm(W):
    return np.sum(W.flatten()**2)


# %%
def get_z0(x, w0, b0, print_shapes = False):
    weighted_x = w0*x
    a, b = weighted_x.shape
    assert b/3 == b//3
    weighted_x_in_threes = np.reshape(weighted_x, shape=(a,b//3,3))
    z = weighted_x_in_threes.sum(axis=-1) + b0
    
    if print_shapes:
        print(w0.dtype, x.dtype)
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


# %%
z0 = get_z0(x_batch, r['w0'], r['b0'], print_shapes=True)
h0 = np.tanh(z0)

# %%
zo1 = (h0 * r['v1']).sum(axis=1) + r['c1']
o1 = sigmoid(zo1)

# %%
layer_sizes = [9229, 1387, 1066, 447, 147, 26]
W_list = [r['w0']]
h_list = [h0]
o_list = [o1]
for i, size_i in enumerate(layer_sizes):
    if i == 0: continue
    print(i, size_i)
    size_iMinus1, h_iMinus1 = layer_sizes[i-1], h_list[i-1]
    W_i = np.zeros(shape = (size_i, size_iMinus1))
    W_i.T[*r[f'edges{i}'].T] = r[f'w{i}']
    W_list.append(W_i)
    
    z_i = np.einsum('jl,kl', W_i, h_iMinus1).T + r[f'b{i}']
    h_i = np.tanh(z_i)
    
    zo_iPlus1 = (h_i * r[f'v{i+1}']).sum(axis=1) + r[f'c{i+1}']
    o_iPlus1 = sigmoid(zo_iPlus1)
    
    h_list.append(h_i)
    o_list.append(o_iPlus1)
len(h_list)


# %%
def o(head: int):
    return o_list[head-1]


# %%
prediction = np.mean(o_list, axis=0)
prediction

# %%
r['out_prediction']

# %%
print([len(_W.shape) for _W in W_list])
print([len(frobenius_norm(_W).shape) for _W in W_list])

# %%
import torch
from torch import nn

y = r['y'][r['batch']]

layers_L2_coeff = 0.001
heads_L2_coeffs = [0.005] + [0.01]*5
def mu(head: int):
    return heads_L2_coeffs[head-1]

L2_penalty = layers_L2_coeff*np.sum([frobenius_norm(_W) for _W in W_list]) + np.sum([head_L2_coeff*frobenius_norm(r[f'v{k}']) for k, head_L2_coeff in enumerate(heads_L2_coeffs, start=1)])
print(f'{L2_penalty=};\t{r['loss_l2']=}')
losses = np.array([
    np.mean([
        nn.functional.binary_cross_entropy(torch.Tensor(o_k), torch.Tensor(y), reduction = 'none')
    ])
    for o_k in o_list
])
print(f'{losses=};\t{r['loss_heads']=}')
loss = (alpha_values*losses).sum() + L2_penalty
print(f'{loss=};\t{r['loss_total']=}')

# %% [markdown]
# $$\mathcal L = \sum_{m=1}^{n_\text{layers}} \left[ \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B\Bigl(-y[k]\log o_{m}[k]-(1-y[k])\log(1-o_{m}[k])\Bigr)\right] + \Omega$$
#
# $$\begin{align}\Omega &= \lambda\sum_{l=0}^{n_\text{layers}-1} \|W_l\|^2 + \sum_{m=1}^{n_\text{layers}} \mu_m \|\mathbf{v}_m\|^2\\ &= \lambda\sum_{l=0}^{n_\text{layers}-1} \sum_{p_l,q_l} {(W_l)_{p_l,q_l}}^2 + \sum_{m=1}^{n_\text{layers}} \mu_m \sum_{r_m} {(\mathbf{v}_m)_{r_m}}^2\end{align}$$
#
# Here, $\|\cdots\|$ is the Frobenius norm.
#
# The layers are $l = 0, \dots, n_\text{layers}-1$, and there is one head per layer: head $m$ reads $\mathbf{h}_{m-1}$, so the heads are $m = 1, \dots, n_\text{layers}$.

# %% [markdown]
# $$z_m = \mathbf{v}_m^\top\mathbf{h}_{m-1} + c_m = \sum_{r_m}\Bigl((\mathbf{v}_m)_{r_m}(\mathbf{h}_{m-1})_{r_m}\Bigr) + c_m$$
#
# $$o_m = \sigma(z_m)$$

# %% [markdown]
# <!-- $$\mathbf{h}_l = \tanh(\zeta_l) = \sum_{i_l} \underbrace{\tanh\bigl((\zeta_l)_{i_l}\bigr)}_{(\mathbf{h}_l)_{i_l}}\hat e_{i_l},\text{ where }\zeta_l = W_l\mathbf{h}_{l-1} + \mathbf{b}_l = \sum_{j_l,i_{l-1}}\Bigl((W_l)_{j_l,i_{l-1}}(\mathbf{h}_{l-1})_{i_{l-1}} + (\mathbf{b}_l)_{j_l}\Bigr)\hat e_{j_l}$$
#
# ($\hat e_i$ is the $i^\text{th}$ unit basis vector, having a single $1$ entry with all other entries being $0$.) -->
#
# $$(\zeta_l)_{j_l} = (W_l\mathbf{h}_{l-1} + \mathbf{b}_l)_{j_l} = \sum_{i_{l-1}}\Bigl((W_l)_{j_l,i_{l-1}}(\mathbf{h}_{l-1})_{i_{l-1}}\Bigr) + (\mathbf{b}_l)_{j_l}$$
#
# $$(\mathbf{h}_l)_{i_l} = \tanh\bigl((\zeta_l)_{i_l}\bigr)$$

# %% [markdown]
# $$\sigma'(z_m) = \frac{e^{-z_m}}{(1+e^{-z_m})^2} = \bigl(1-\sigma(z_m)\bigr)\sigma(z_m) = (1-o_m)o_m$$

# %% [markdown]
# $$\tanh'\bigl((\zeta_l)_{j_l}\bigr) = 1 - \Bigl(\tanh\bigl((\zeta_l)_{j_l}\bigr)\Bigr)^2 = 1 - {(\mathbf{h}_l)_{j_l}}^2$$

# %% [markdown]
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial o_{m}[k]} &= \sum_{m'=1}^{n_\text{layers}} \left[ \alpha_{m'}\cdot\frac{1}{B} \sum_{k'=1}^B\Bigl(\frac{-y[k']}{o_{m'}[k']}[m'=m][k'=k]+\frac{1-y[k']}{1-o_{m'}[k']}[m'=m][k'=k]\Bigr)\right] \\ &= \frac{\alpha_m}{B}\cdot\frac{-y[k](1-o_{m}[k]) + o_{m}[k](1-y[k])}{(1-o_{m}[k])\ o_{m}[k]}\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{(1-o_{m}[k])\ o_{m}[k]}\right) \end{aligned}$$

# %% [markdown]
# <!-- $$\mathcal L = \mathcal L\Bigl(\Bigl\{o_m\bigl(z_m(\mathbf{h}_{m-1}(\cdots), \mathbf{v}_m, c_m)\bigr)\Bigr\}, \Omega\bigl(\{W_l\}, \{\mathbf{v}_m\}\bigr)\Bigr)$$ -->
#
# $$\frac{\partial\mathcal L}{\partial z_{m}[k]} = \frac{\partial\mathcal L}{\partial o_{m}[k]} \cdot \frac{\partial o_{m}[k]}{\partial z_{m}[k]} = \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{(1-o_{m}[k])o_{m}[k]}\right)\cdot\sigma'(z_m[k]) = \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{\cancel{(1-o_{m}[k])o_{m}[k]}}\right)\cancel{(1-o_m[k])o_m[k]} = \frac{\alpha_m}{B}(o_{m}[k]-y[k])$$
#
# $$\frac{\partial\mathcal L}{\partial (\mathbf{v}_m)_{r_m}} = \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{m}[k]}\underbrace{\frac{\partial z_{m}[k]}{\partial (\mathbf{v}_m)_{r_m}}}_{(\mathbf{h}_{m-1}[k])_{r_m}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{v}_m)_{r_m}}}_{2\mu_m(\mathbf{v}_m)_{r_m}} = \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B (o_{m}[k]-y[k])(\mathbf{h}_{m-1}[k])_{r_m} + 2\mu_m(\mathbf{v}_m)_{r_m}$$
#
# $$\frac{\partial\mathcal L}{\partial c_m} = \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{m}[k]}\underbrace{\frac{\partial z_{m}[k]}{\partial c_m}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial c_m}}_{0} = \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B (o_{m}[k]-y[k])$$

# %% [markdown]
# $$\overbrace{\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}}}^{\text{loss dependence on layer }l} = \frac{\partial\mathcal L}{\partial z_{l+1}} \overbrace{\frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_{i_l}}}^{\text{head }l+1\text{ dependence on layer }l} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\zeta_{l+1})_{j_{l+1}}}\overbrace{\frac{\partial(\zeta_{l+1})_{j_{l+1}}}{\partial (\mathbf{h}_l)_{i_l}}}^{\text{layer }l+1\text{ dependence on layer }l}$$
#
# $$(\delta_l)_{j_l} \equiv \frac{\partial\mathcal L}{\partial(\zeta_l)_{j_l}} = \sum_{i_l}\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}} \cdot \frac{\partial(\mathbf{h}_l)_{i_l}}{\partial(\zeta_l)_{j_l}} = \sum_{i_l}\left(\frac{\partial\mathcal L}{\partial z_{l+1}} \cdot \frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_{i_l}} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\zeta_{l+1})_{j_{l+1}}} \frac{\partial(\zeta_{l+1})_{j_{l+1}}}{\partial (\mathbf{h}_l)_{i_l}}\right) \cdot \underbrace{[i_l{=}j_l]\,\tanh'\bigl((\zeta_l)_{j_l}\bigr)}_{[i_l{=}j_l]\,(1 - {(\mathbf{h}_l)_{i_l}}^2)} = \left(\frac{\alpha_{l+1}}{B}(o_{l+1}-y) \cdot (\mathbf{v}_{l+1})_{j_l} + \sum_{j_{l+1}}(\delta_{l+1})_{j_{l+1}} (W_{l+1})_{j_{l+1},j_l}\right) \cdot (1 - {(\mathbf{h}_l)_{j_l}}^2)$$
#
# For the last layer, $l = n_\text{layers}-1$, there is no layer $l+1$, so the sums over $j_{l+1}$ drop out.
#
# <!-- $$\frac{\partial\mathcal L}{\partial (W_{l})_{p_l,q_l}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_{p_l}}}_{(\delta_l[k])_{p_l}}\frac{\partial (\zeta_l[k])_{p_l}}{\partial (W_{l})_{p_l,q_l}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{p_l,q_l}}}_{2\lambda(W_{l})_{p_l,q_l}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial z_{l+1}[k]}}_{\frac{\alpha_{l+1}}{B}(o_{l+1}[k]-y[k])} \cdot (\mathbf{v}_{l+1})_{p_l} \cdot (1 - {(\mathbf{h}_l[k])_{p_l}}^2) \cdot (\mathbf{h}_{l-1}[k])_{q_l} + 2\lambda(W_{l})_{p_l,q_l}$$ -->
#
# $$\frac{\partial\mathcal L}{\partial (W_{l})_{p_l,q_l}} = \sum_{k=1}^B \sum_{j_l}\underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_{j_l}}}_{(\delta_l[k])_{j_l}}\underbrace{\frac{\partial (\zeta_l[k])_{j_l}}{\partial (W_{l})_{p_l,q_l}}}_{[j_l{=}p_l]\,(\mathbf{h}_{l-1}[k])_{q_l}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{p_l,q_l}}}_{2\lambda(W_{l})_{p_l,q_l}} = \sum_{k=1}^B (\delta_l[k])_{p_l} (\mathbf{h}_{l-1}[k])_{q_l} + 2\lambda(W_{l})_{p_l,q_l}$$
#
# $$(\mathbf{h}_{0-1}[k])_{q_0} = (\mathbf{h}_{-1}[k])_{q_0} \equiv (\mathbf x[k])_{q_0}$$

# %% [markdown]
# <!-- $$\frac{\partial\mathcal L}{\partial (b_{l})_{p_l}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_{p_l}}}_{(\delta_l[k])_{p_l}}\underbrace{\frac{\partial (\zeta_l[k])_{p_l}}{\partial (b_{l})_{p_l}}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (b_{l})_{p_l}}}_{0} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial z_{l+1}[k]}}_{\frac{\alpha_{l+1}}{B}(o_{l+1}[k]-y[k])} \cdot (\mathbf{v}_{l+1})_{p_l} \cdot (1 - {(\mathbf{h}_l[k])_{p_l}}^2)$$ -->
#
# $$\frac{\partial\mathcal L}{\partial (b_{l})_{p_l}} = \sum_{k=1}^B \sum_{j_l}\underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_{j_l}}}_{(\delta_l[k])_{j_l}}\underbrace{\frac{\partial (\zeta_l[k])_{j_l}}{\partial (b_{l})_{p_l}}}_{[j_l{=}p_l]} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (b_{l})_{p_l}}}_{0} = \sum_{k=1}^B (\delta_l[k])_{p_l}$$
#
# (Here, $p_l$ indexes nodes, not edges. $[a{=}b]$ is $1$ if $a=b$ and $0$ otherwise: the Kronecker delta, written as a bracket so it isn't confused with $\delta_l$.)

# %%
B = r['batch'].size

def get_delta_values():
    delta_vals = [None]*num_layers
    for l in range(num_layers)[::-1]: # For num_layers=6, this is [5, 4, 3, 2, 1, 0]. Fills in delta_vals backward.
        term_1 = (alpha(l+1)/B) * (o(l+1)-y)[:,None] * r[f'v{l+1}']
        print(term_1.shape)
        term_2 = 0
        if l != num_layers-1:
            term_2 = delta_vals[l+1] @ W_list[l+1]
            print(delta_vals[l+1].shape, W_list[l+1].shape, term_2.shape)
        delta_vals[l] = (term_1+term_2) * (1 - h_list[l]**2)
    return delta_vals

delta_vals = get_delta_values()

# %%
edges0 = np.array([
    [i, i//3]
    for i in range(len(r['w0']))
])

def dLdv(l):
    return alpha(l) * np.mean((o(l)-y)[:,None] * h_list[l-1], axis=0) + 2*mu(l)*r[f'v{l}']
def dLdc(l):
    return alpha(l) * np.mean(o(l)-y)
def dLdW(l):
    j, i = r[f'edges{l}'].T if l != 0 else edges0.T
    h_l_minus_1 = h_list[l-1] if l != 0 else x_batch
    δ_l = delta_vals[l]
    return np.sum(δ_l[:, i] * h_l_minus_1[:, j] + 2*layers_L2_coeff*r[f'w{l}'], axis=0)
def dLdb(l):
    δ_l = delta_vals[l]
    return np.sum(δ_l, axis=0)


# %%
from scipy import stats

num_layers = len(h_list)

fig, axs = plt.subplots(num_layers,2)
fig.set_figwidth(fig.get_figheight()*2)
fig.set_figheight(fig.get_figheight()*num_layers)
linewidth = 0.5

for i, ax in enumerate(axs[:,0],start=0):
    plt.sca(ax)
    _x, _y = r[f'grad_b{i}'], dLdb(i)
    _min = min(_x.min(), _y.min())
    _max = max(_x.max(), _y.max())
    plt.plot([_min,_max], [_min,_max], color='black', linewidth=0.5)
    
    plt.scatter(_x, _y, zorder=2, s=10)
    _slope, _intercept, _r, _p, _se = stats.linregress(_x,_y)
    plt.plot([_min,_max], [_slope*_min+_intercept,_slope*_max+_intercept])
    
    plt.axis('equal')
    plt.grid()
    plt.xlabel(f"r['grad_b{i}']")
    plt.ylabel(f"dLdb({i})")
for i, ax in enumerate(axs[:,1],start=0):
    plt.sca(ax)
    _x, _y = r[f'grad_w{i}'], dLdW(i)
    _min = min(_x.min(), _y.min())
    _max = max(_x.max(), _y.max())
    plt.plot([_min,_max], [_min,_max], color='black', linewidth=0.5)
    
    plt.scatter(_x, _y, zorder=2, s=10)
    _slope, _intercept, _r, _p, _se = stats.linregress(_x,_y)
    plt.plot([_min,_max], [_slope*_min+_intercept,_slope*_max+_intercept])
    
    plt.axis('equal')
    plt.grid()
    plt.xlabel(f"r['grad_w{i}']")
    plt.ylabel(f"dLdW({i})")

# %%
from scipy import stats

num_side_heads = len(o_list)

fig, axs = plt.subplots(num_side_heads,1)
fig.set_figheight(fig.get_figheight()*num_side_heads)
linewidth = 0.5

print('Biases:')
for i in range(num_side_heads):
    print(f'\tdLdc({i+1})={dLdc(i+1)};\tr["grad_c{i+1}"]"={r[f"grad_c{i+1}"]}')

print()
print('Weights:\n')
for i, ax in enumerate(axs,start=1):
    plt.sca(ax)
    _x, _y = r[f'grad_v{i}'], dLdv(i)
    _min = min(_x.min(), _y.min())
    _max = max(_x.max(), _y.max())
    plt.plot([_min,_max], [_min,_max], color='black', linewidth=0.5)
    
    plt.scatter(_x, _y, zorder=2, s=10)
    _slope, _intercept, _r, _p, _se = stats.linregress(_x,_y)
    plt.plot([_min,_max], [_slope*_min+_intercept,_slope*_max+_intercept])
    
    plt.axis('equal')
    plt.grid()
    plt.xlabel(f"r['grad_v{i}']")
    plt.ylabel(f"dLdv({i})")
