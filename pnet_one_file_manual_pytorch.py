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
# $$\mathcal L = \sum_{k=1}^6 \alpha_k\cdot\frac{1}{B}\sum_{i=1}^B\Bigl(-y[i]\log o_{k}[i]-(1-y[i])\log(1-o_{k}[i])\Bigr) + \Omega(\{W_l\}, \{\mathbf{v}_k\})$$
#
# $$\Omega(\{W_l\}, \{\mathbf{v}_k\}) = \lambda\sum_{l=0}^5 ||W_l||^2 + \sum_{k=1}^6 \mu_k ||\mathbf{v}_k||^2 = \lambda\sum_{l=0}^5 \sum_{i,j} {(W_l)_{i,j}}^2 + \sum_{k=1}^6 \mu_k \sum_{i} {(\mathbf{v}_k)_i}^2$$

# %% [markdown]
# $$o_l = \sigma(z_l),\text{ where }z_l = \mathbf{v}_l^\top\mathbf{h}_{l-1} + c_l = \sum_{i}(\mathbf{v}_l)_i(\mathbf{h}_{l-1})_i + c_l.$$

# %% [markdown]
# <!-- $$\mathbf{h}_l = \tanh(\zeta_l) = \sum_i \underbrace{\tanh\bigl((\zeta_l)_i\bigr)}_{(\mathbf{h}_l)_i}\hat e_i,\text{ where }\zeta_l = W_l\mathbf{h}_{l-1} + \mathbf{b}_l = \sum_{i,j}\Bigl((W_l)_{i,j}(\mathbf{h}_{l-1})_j + (\mathbf{b}_l)_i\Bigr)\hat e_i$$
#
# ($\hat e_i$ is the $i^\text{th}$ unit basis vector, having a single $1$ entry with all other entries being $0$.) -->
#
# $$(\mathbf{h}_l)_k = \tanh\bigl((\zeta_l)_k\bigr),\text{ where }(\zeta_l)_k = (W_l\mathbf{h}_{l-1} + \mathbf{b}_l)_k = \sum_{j}\Bigl((W_l)_{k,j}(\mathbf{h}_{l-1})_j + (\mathbf{b}_l)_k\Bigr)$$

# %% [markdown]
# $$\frac{\partial\mathcal L}{\partial o_{l}[j]} = \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{(1-o_{l}[j])o_{l}[j]}\right)$$

# %% [markdown]
# $$\frac{\partial \Omega}{\partial (W_l)_{i,j}} = 2\lambda(W_l)_{i,j}$$
#
# $$\frac{\partial \Omega}{\partial (\mathbf{v}_l)_{i}} = 2\mu_l(\mathbf{v}_l)_{i}$$

# %% [markdown]
# $$\sigma'(z_l) = \frac{e^{-z_l}}{(1+e^{-z_l})^2} = \bigl(1-\sigma(z_l)\bigr)\sigma(z_l) = (1-o_l)o_l$$

# %% [markdown]
# $$\tanh'\bigl((\zeta_l)_i\bigr) = 1 - \Bigl(\tanh\bigl((\zeta_l)_i\bigr)\Bigr)^2 = 1 - {(\mathbf{h}_l)_i}^2$$

# %% [markdown]
# ## Method 1:
#
# (I mixed notations $v_{l,m}$ and $(\mathbf{v}_l)_{m}$; may want to fix that.)
#
# $$\frac{\partial o_l}{\partial v_{l,m}} = \sigma'(z_l)\underbrace{\frac{\partial}{\partial v_{l,m}}\overbrace{(\mathbf{v}_l^\top\mathbf{h}_{l-1} + c_l)}^{z_l}}_{h_{l-1,m}} = (1-o_l)o_l h_{l-1,m}$$
#
# $$\frac{\partial o_l}{\partial c_{l}} = \sigma'(z_l)\underbrace{\frac{\partial}{\partial c_{l}}\overbrace{(\mathbf{v}_l^\top\mathbf{h}_{l-1} + c_l)}^{z_l}}_{1} = (1-o_l)o_l$$
#
# For $m^\text{th}$ weight entering $l^\text{th}$ side head (assumed to remain constant throughout all iterations, indexed by $j$, of the batch): $$\frac{\partial\mathcal L}{\partial v_{l,m}} = \sum_{j=1}^B \frac{\partial\mathcal L}{\partial o_{l}[j]}\frac{\partial o_{l}[j]}{\partial v_{l,m}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial v_{l,m}}}_{2\mu_l(\mathbf{v}_l)_{m}} = \sum_{j=1}^B \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{\cancel{(1-o_{l}[j])o_{l}[j]}}\right) \cancel{(1-o_{l}[j])o_{l}[j]}\ h_{l-1,m}[j] + 2\mu_l(\mathbf{v}_l)_{m} = \alpha_l\cdot\frac{1}{B}\sum_{j=1}^B (o_{l}[j]-y[j])h_{l-1,m}[j] + 2\mu_l(\mathbf{v}_l)_{m}$$
#
# $$\frac{\partial\mathcal L}{\partial c_{l}} = \sum_{j=1}^B \frac{\partial\mathcal L}{\partial o_{l}[j]}\frac{\partial o_{l}[j]}{\partial c_{l}} = \sum_{j=1}^B \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{\cancel{(1-o_{l}[j])o_{l}[j]}}\right) \cancel{(1-o_{l}[j])o_{l}[j]} = \alpha_l\cdot\frac{1}{B}\sum_{j=1}^B (o_{l}[j]-y[j])$$

# %% [markdown]
# $$\frac{\partial\mathcal L}{\partial (\mathbf{h}_{l-1})_k} = \frac{\partial\mathcal L}{\partial o_l} \frac{\partial o_l}{\partial (\mathbf{h}_{l-1})_k} = \frac{\alpha_l}{B}\left(\frac{o_{l}-y}{(1-o_{l})o_{l}}\right) \cdot \overbrace{\sigma'(z_l)}^{(1-o_l)o_l} \underbrace{\frac{\partial}{\partial (\mathbf{h}_{l-1})_k}\left( \sum_{i}(\mathbf{v}_l)_i(\mathbf{h}_{l-1})_i + c_l \right)}_{(\mathbf{v}_l)_k} = \frac{\alpha_l}{B}\left(\frac{o_{l}-y}{\cancel{(1-o_{l})o_{l}}}\right) \cdot \cancel{(1-o_l)o_l}\ (\mathbf{v}_l)_k = \frac{\alpha_l}{B}(o_{l}-y) (\mathbf{v}_l)_k$$

# %% [markdown]
# $$\begin{align} \frac{\partial \mathbf{h}_l}{\partial (W_l)_{i,j}} &= \frac{\partial}{\partial (W_l)_{i,j}}\sum_k (\mathbf{h}_l)_k\hat e_k = \sum_k\frac{\partial (\mathbf{h}_l)_k}{\partial (\zeta_l)_k} \frac{\partial (\zeta_l)_k}{\partial (W_l)_{i,j}} \hat e_k = \overbrace{\frac{\partial \mathbf{h}_l}{\partial \zeta_l}}^\text{elementwise} \odot \frac{\partial \zeta_l}{\partial (W_l)_{i,j}}\\ &= \tanh'(\zeta_l)\odot\frac{\partial}{\partial (W_l)_{i,j}}\sum_{m,n}\Bigl((W_l)_{m,n}(\mathbf{h}_{l-1})_n + (\mathbf{b}_l)_m\Bigr)\hat e_m \\ &= \tanh'(\zeta_l) \odot (\mathbf{h}_{l-1})_j\hat e_i \\ &= \Bigl(\tanh'\bigl((\zeta_l)_i\bigr) (\mathbf{h}_{l-1})_j\Bigr)\hat e_i \\ &= \Bigl( \bigl(1 - {(\mathbf{h}_l)_i}^2\bigr) (\mathbf{h}_{l-1})_j\Bigr)\hat e_i \end{align}$$
#
#
# $$\frac{\partial (\mathbf{h}_l)_k}{\partial (W_l)_{i,j}} = \delta_{i,k}\bigl(1 - {(\mathbf{h}_l)_i}^2\bigr) (\mathbf{h}_{l-1})_j$$

# %% [markdown]
# $$\frac{\partial\mathcal L}{\partial (W_{l-1})_{i,j}} = \sum_{j=1}^B\sum_{k} \frac{\partial\mathcal L}{\partial (\mathbf{h}_{l-1})_k[j]}\frac{\partial (\mathbf{h}_{l-1})_k[j]}{\partial (W_{l-1})_{i,j}} = \sum_{j=1}^B\sum_{k} \left(\frac{\alpha_l}{B}(o_{l}[j]-y[j]) (\mathbf{v}_l)_k\right)  \Bigl(\delta_{i,k}\bigl(1 - {(\mathbf{h}_{l-1})_i}^2\bigr) (\mathbf{h}_{l-2})_j\Bigr) = \sum_{j=1}^B \left(\frac{\alpha_l}{B}(o_{l}[j]-y[j]) (\mathbf{v}_l)_i\right)  \Bigl(\bigl(1 - {(\mathbf{h}_{l-1})_i}^2\bigr) (\mathbf{h}_{l-2})_j\Bigr)   $$

# %% [markdown]
# ## Method 2:
#
# $$\mathcal L = \mathcal L\Bigl(\Bigl\{o_k\bigl(z_k(\mathbf{h}_{l-1}(\cdots), \{\mathbf{v}_k\}, \{\mathbf{c}_k\})\bigr)\Bigr\}, \Omega\bigl(\{W_l\}, \{\mathbf{v}_k\}\bigr)\Bigr)$$
#
# $$\frac{\partial\mathcal L}{\partial z_{l}[j]} = \frac{\partial\mathcal L}{\partial o_{l}[j]} \cdot \frac{\partial o_{l}[j]}{\partial z_{l}[j]} = \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{(1-o_{l}[j])o_{l}[j]}\right)\cdot\sigma'(z_l[j]) = \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{\cancel{(1-o_{l}[j])o_{l}[j]}}\right)\cancel{(1-o_l[j])o_l[j]} = \frac{\alpha_l}{B}(o_{l}[j]-y[j])$$
#
# $$\frac{\partial\mathcal L}{\partial (\mathbf{v}_l)_m} = \sum_{j=1}^B \frac{\partial\mathcal L}{\partial z_{l}[j]}\underbrace{\frac{\partial z_{l}[j]}{\partial (\mathbf{v}_l)_m}}_{(\mathbf{h}_{l-1})_m} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{v}_l)_m}}_{2\mu_l(\mathbf{v}_l)_{m}} = \alpha_l\cdot\frac{1}{B}\sum_{j=1}^B (o_{l}[j]-y[j])(\mathbf{h}_{l-1})_m + 2\mu_l(\mathbf{v}_l)_{m}$$
#
# $$\frac{\partial\mathcal L}{\partial c_l} = \sum_{j=1}^B \frac{\partial\mathcal L}{\partial z_{l}[j]}\underbrace{\frac{\partial z_{l}[j]}{\partial c_l}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial c_l}}_{0} = \alpha_l\cdot\frac{1}{B}\sum_{j=1}^B (o_{l}[j]-y[j])$$

# %% [markdown]
# Or:
#
# $$\overbrace{\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_i}}^{\text{loss dependence on layer }l} = \frac{\partial\mathcal L}{\partial z_{l+1}} \overbrace{\frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_i}}^{\text{head }l+1\text{ dependence on layer }l} + \sum_{m}\frac{\partial\mathcal L}{\partial(\zeta_{l+1})_m}\overbrace{\frac{\partial(\zeta_{l+1})_m}{\partial (\mathbf{h}_l)_i}}^{\text{layer }l+1\text{ dependence on layer }l}$$
#
# $$(\delta_l)_i \equiv \frac{\partial\mathcal L}{\partial(\zeta_l)_i} = \frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_i} \cdot \frac{\partial(\mathbf{h}_l)_i}{\partial(\zeta_l)_i} = \left(\frac{\partial\mathcal L}{\partial z_{l+1}} \frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_i} + \sum_{m}\frac{\partial\mathcal L}{\partial(\zeta_{l+1})_m} \frac{\partial(\zeta_{l+1})_m}{\partial (\mathbf{h}_l)_i}\right) \cdot \underbrace{\tanh'\bigl((\zeta_l)_i\bigr)}_{1 - {(\mathbf{h}_l)_i}^2} = \left(\underbrace{\frac{\partial\mathcal L}{\partial z_{l+1}}}_{\frac{\alpha_{l+1}}{B}(o_{l+1}-y)} (\mathbf{v}_{l+1})_i + \sum_{m}(\delta_{l+1})_m (W_{l+1})_{m,i}\right) \cdot (1 - {(\mathbf{h}_l)_i}^2)$$
#
# <!-- $$\frac{\partial\mathcal L}{\partial (W_{l})_{i,j}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_i}}_{(\delta_l[k])_i}\frac{\partial (\zeta_l[k])_i}{\partial (W_{l})_{i,j}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{i,j}}}_{2\lambda(W_{l})_{i,j}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial z_{l+1}[k]}}_{\frac{\alpha_{l+1}}{B}(o_{l+1}[k]-y[k])} \cdot (\mathbf{v}_{l+1})_i \cdot (1 - {(\mathbf{h}_l[k])_i}^2) \cdot (\mathbf{h}_{l-1}[k])_j + 2\lambda(W_{l})_{i,j}$$ -->
#
# $$\frac{\partial\mathcal L}{\partial (W_{l})_{i,j}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_i}}_{(\delta_l[k])_i}\frac{\partial (\zeta_l[k])_i}{\partial (W_{l})_{i,j}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{i,j}}}_{2\lambda(W_{l})_{i,j}} = \sum_{k=1}^B (\delta_l[k])_i (\mathbf{h}_{l-1}[k])_j + 2\lambda(W_{l})_{i,j}$$
#
# $$(\mathbf{h}_{0-1}[k])_j = (\mathbf{h}_{-1}[k])_j := (\mathbf x[k])_j$$

# %% [markdown]
# <!-- $$\frac{\partial\mathcal L}{\partial (b_{l})_{i}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_i}}_{(\delta_l[k])_i}\underbrace{\frac{\partial (\zeta_l[k])_i}{\partial (b_{l})_{i}}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (b_{l})_{i}}}_{0} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial z_{l+1}[k]}}_{\frac{\alpha_{l+1}}{B}(o_{l+1}[k]-y[k])} \cdot (\mathbf{v}_{l+1})_i \cdot (1 - {(\mathbf{h}_l[k])_i}^2)$$ -->
#
# $$\frac{\partial\mathcal L}{\partial (b_{l})_{i}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial (\zeta_l[k])_i}}_{(\delta_l[k])_i}\underbrace{\frac{\partial (\zeta_l[k])_i}{\partial (b_{l})_{i}}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (b_{l})_{i}}}_{0} = \sum_{k=1}^B (\delta_l[k])_i$$
#
# (Here, $i$ indexes nodes, not edges.)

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
