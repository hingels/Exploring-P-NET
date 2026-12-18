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
np.sum(np.abs(np.tanh(z0) - r['out_h0']) > 1e-5)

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
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# %%
zo1 = (h0 * r['v1']).sum(axis=1) + r['c1']
o1 = sigmoid(zo1)
o1

# %%
r['out_o1']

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
o_list[-1]

# %%
r['out_o6']

# %%
prediction = np.mean(o_list, axis=0)
prediction

# %%
r['out_prediction']

# %%
print([len(_W.shape) for _W in W_list])

def frobenius_norm(W):
    return np.sum(W.flatten()**2)

print([frobenius_norm(_W) for _W in W_list])

# %%
np.sum([frobenius_norm(_W) for _W in W_list])

# %%
# # alpha = [2,7,20,54,148,400]
# # [
# #     alpha[k]*np.mean([
# #         -y[i]*np.log(o_k_i) - (1-y[i])*np.log(1-o_k_i)
# #         for i, o_k_i in enumerate(o_k)
# #     ])
# #     for k, o_k in enumerate(o_list)
# # ]

# # [
# #     np.mean([
# #         -y[i]*np.log(o_k_i) - (1-y[i])*np.log(1-o_k_i)
# #         for i, o_k_i in enumerate(o_k)
# #     ])
# #     for k, o_k in enumerate(o_list)
# # ]

# [
#     np.mean([
#         -y[i]*np.log(o_k_i.astype(np.float64)) - (1-y[i])*np.log(1-o_k_i.astype(np.float64))
#         for i, o_k_i in enumerate(o_k)
#     ])
#     for k, o_k in enumerate(o_list)
# ]

# %%
import torch
from torch import nn

y = r['y'][r['batch']]
layers_L2_coeff = 0.001
heads_L2_coeffs = [0.005] + [0.01]*5
L2_penalty = layers_L2_coeff*np.sum([frobenius_norm(_W) for _W in W_list]) + np.sum([head_L2_coeff*frobenius_norm(r[f'v{k}']) for k, head_L2_coeff in enumerate(heads_L2_coeffs, start=1)])
print(f'{L2_penalty=};\t{r['loss_l2']=}')
# loss = sum(
#     np.mean([
#         -y[i]*np.log(o_k_i) - (1-y[i])*np.log(1-o_k_i)
#         for i, o_k_i in enumerate(o_k)
#     ])
#     for k, o_k in enumerate(o_list)
# )
losses = np.array([
    np.mean([
        nn.functional.binary_cross_entropy(torch.Tensor(o_k), torch.Tensor(y), reduction = 'none')
    ])
    for o_k in o_list
])
print(f'{losses=};\t{r['loss_heads']=}')
alpha = np.array([2,7,20,54,148,400])
loss = (alpha*losses).sum() + L2_penalty
print(f'{loss=};\t{r['loss_total']=}')

# %%
r['grad_c6']

# %% [markdown]
# $$\mathcal L = \sum_{k=1}^6 \alpha_k\cdot\frac{1}{B}\sum_{i=1}^B\Bigl(-y[i]\log o_{k}[i]-(1-y[i])\log(1-o_{k}[i])\Bigr) + \Omega(\{W_l\}, \{\mathbf{v}_k\})$$
#
# $$\Omega(\{W_l\}, \{\mathbf{v}_k\}) = \lambda\sum_{l=0}^5 ||W_l||^2 + \sum_{k=1}^6 \mu_k ||\mathbf{v}_k||^2 = \lambda\sum_{l=0}^5 \sum_{i,j} {(W_l)_{i,j}}^2 + \sum_{k=1}^6 \mu_k \sum_{i} {(\mathbf{v}_k)_i}^2$$

# %% [markdown]
# $$o_l = \sigma(z_l),\text{ where }z_l = \mathbf{v}_l^\top\mathbf{h}_{l-1} + c_l = \sum_{i}(\mathbf{v}_l)_i(\mathbf{h}_{l-1})_i + c_l.$$

# %% [markdown]
# $$\frac{\partial\mathcal L}{\partial o_{l}[j]} = \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{(1-o_{l}[j])o_{l}[j]}\right)$$

# %% [markdown]
# $$\sigma'(z_l) = \frac{e^{-z_l}}{(1+e^{-z_l})^2} = \bigl(1-\sigma(z_l)\bigr)\sigma(z_l) = (1-o_l)o_l$$

# %% [markdown]
# $$\frac{\partial \Omega}{\partial (W_l)_{i,j}} = 2\lambda(W_l)_{i,j}$$
#
# $$\frac{\partial \Omega}{\partial (\mathbf{v}_l)_{i}} = 2\mu_l(\mathbf{v}_l)_{i}$$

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
# $$\mathbf{h}_l = \tanh(\zeta_l) = \sum_i \underbrace{\tanh\bigl((\zeta_l)_i\bigr)}_{(\mathbf{h}_l)_i}\hat e_i,\text{ where }\zeta_l = W_l\mathbf{h}_{l-1} + \mathbf{b}_l = \sum_{i,j}\Bigl((W_l)_{i,j}(\mathbf{h}_{l-1})_j + (\mathbf{b}_l)_i\Bigr)\hat e_i$$
#
# ($\hat e_i$ is the $i^\text{th}$ unit basis vector, having a single $1$ entry with all other entries being $0$.)

# %% [markdown]
# $$\frac{\partial\mathcal L}{\partial (\mathbf{h}_{l-1})_k} = \frac{\partial\mathcal L}{\partial o_l} \frac{\partial o_l}{\partial (\mathbf{h}_{l-1})_k} = \frac{\alpha_l}{B}\left(\frac{o_{l}-y}{(1-o_{l})o_{l}}\right) \cdot \overbrace{\sigma'(z_l)}^{(1-o_l)o_l} \underbrace{\frac{\partial}{\partial (\mathbf{h}_{l-1})_k}\left( \sum_{i}(\mathbf{v}_l)_i(\mathbf{h}_{l-1})_i + c_l \right)}_{(\mathbf{v}_l)_k} = \frac{\alpha_l}{B}\left(\frac{o_{l}-y}{\cancel{(1-o_{l})o_{l}}}\right) \cdot \cancel{(1-o_l)o_l}\ (\mathbf{v}_l)_k = \frac{\alpha_l}{B}(o_{l}-y) (\mathbf{v}_l)_k$$

# %% [markdown]
# $$\tanh'\bigl((\zeta_l)_i\bigr) = 1 - \Bigl(\tanh\bigl((\zeta_l)_i\bigr)\Bigr)^2 = 1 - {(\mathbf{h}_l)_i}^2$$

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
# $$\frac{\partial\mathcal L}{\partial z_{l}[j]} = \frac{\partial\mathcal L}{\partial o_{l}[j]}\frac{\partial o_{l}[j]}{\partial z_{l}[j]} = \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{(1-o_{l}[j])o_{l}[j]}\right)\cdot\sigma'(z_l[j]) = \frac{\alpha_l}{B}\left(\frac{o_{l}[j]-y[j]}{\cancel{(1-o_{l}[j])o_{l}[j]}}\right)\cancel{(1-o_l[j])o_l[j]} = \frac{\alpha_l}{B}(o_{l}[j]-y[j])$$
#
# $$\frac{\partial\mathcal L}{\partial (\mathbf{v}_l)_m} = \sum_{j=1}^B \frac{\partial\mathcal L}{\partial z_{l}[j]}\underbrace{\frac{\partial z_{l}[j]}{\partial (\mathbf{v}_l)_m}}_{(\mathbf{h}_{l-1})_m} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{v}_l)_m}}_{2\mu_l(\mathbf{v}_l)_{m}} = \alpha_l\cdot\frac{1}{B}\sum_{j=1}^B (o_{l}[j]-y[j])(\mathbf{h}_{l-1})_m + 2\mu_l(\mathbf{v}_l)_{m}$$
#
# $$\frac{\partial\mathcal L}{\partial c_l} = \sum_{j=1}^B \frac{\partial\mathcal L}{\partial z_{l}[j]}\underbrace{\frac{\partial z_{l}[j]}{\partial c_l}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial c_l}}_{0} = \alpha_l\cdot\frac{1}{B}\sum_{j=1}^B (o_{l}[j]-y[j])$$

# %% [markdown]
# $$\mathbf{h}_l = \tanh(\zeta_l) = \sum_i \underbrace{\tanh\bigl((\zeta_l)_i\bigr)}_{(\mathbf{h}_l)_i}\hat e_i,\text{ where }\zeta_l = W_l\mathbf{h}_{l-1} + \mathbf{b}_l = \sum_{i,j}\Bigl((W_l)_{i,j}(\mathbf{h}_{l-1})_j + (\mathbf{b}_l)_i\Bigr)\hat e_i$$
#
# ($\hat e_i$ is the $i^\text{th}$ unit basis vector, having a single $1$ entry with all other entries being $0$.)

# %% [markdown]
# $$z_l = \mathbf{v}_l^\top\mathbf{h}_{l-1} + c_l$$

# %% [markdown]
# $$\begin{align} \frac{\partial z_{l+1}[j]}{\partial (W_{l})_{i,j}} &= \sum_k \frac{\partial z_{l+1}[j]}{\partial (\mathbf{h}_{l}[j])_k} \frac{\partial (\mathbf{h}_{l}[j])_k}{\partial (W_{l})_{i,j}} = \sum_k (\mathbf{v}_{l+1})_k \cdot \frac{\partial (\mathbf{h}_{l}[j])_k}{\partial (\zeta_l)_k}\frac{\partial (\zeta_l)_k}{\partial (W_{l})_{i,j}} \\ &= \sum_k (\mathbf{v}_{l+1})_k \cdot \underbrace{\tanh'\bigl((\zeta_l)_k\bigr)}_{1 - {(\mathbf{h}_l)_k}^2} \cdot \delta_{i,k}(\mathbf{h}_{l-1})_j \\ &= (\mathbf{v}_{l+1})_i \cdot (1 - {(\mathbf{h}_l)_i}^2) \cdot (\mathbf{h}_{l-1})_j \end{align}$$

# %% [markdown]
# $$\frac{\partial\mathcal L}{\partial (W_{l})_{i,j}} = \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{l+1}[k]}\frac{\partial z_{l+1}[k]}{\partial (W_{l})_{i,j}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{i,j}}}_{2\lambda(W_{l})_{i,j}} = \sum_{k=1}^B \underbrace{\frac{\partial\mathcal L}{\partial z_{l+1}[k]}}_{\frac{\alpha_{l+1}}{B}(o_{l+1}[k]-y[k])} \cdot (\mathbf{v}_{l+1})_i \cdot (1 - {(\mathbf{h}_l[k])_i}^2) \cdot (\mathbf{h}_{l-1}[k])_j + 2\lambda(W_{l})_{i,j}$$

# %% [markdown]
# $$\left(\frac{\partial\mathcal L}{\partial z_{l+1}} (\mathbf{v}_{l+1})_i + \sum_{m}(\delta_{l+1})_m (W_{l+1})_{m,i}\right)$$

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
r['edges1']

# %%
edges0 = np.array([
    [i, i//3]
    for i in range(len(r['w0']))
])
edges0

# %%
edges0[:7, :]

# %%
heads_L2_coeffs[2-1]*r['v2']

# %%
list(range(num_layers)[::-1])

# %%
B = r['batch'].size

def get_delta_values():
    delta_vals = [None]*num_layers
    for l in range(num_layers)[::-1]:
        # print((o_list[l+1 - 1]-y)[:,None].shape, r[f'v{l+1}'].shape)
        term_1 = (alpha[l]/B) * (o_list[l+1 - 1]-y)[:,None] * r[f'v{l+1}']
        print(term_1.shape)
        term_2 = 0
        if l != num_layers-1:
            # term_2 = delta_vals[l+1]*r[f'w{l+1}']
            term_2 = delta_vals[l+1] @ W_list[l+1]
            print(delta_vals[l+1].shape, W_list[l+1].shape, term_2.shape)
        delta_vals[l] = (term_1+term_2) * (1 - h_list[l]**2)
    return delta_vals

delta_vals = get_delta_values()


# %%
def dLdv(l):
    return alpha[l-1] * np.mean((o_list[l-1]-y)[:,None] * h_list[l-1], axis=0) + 2*heads_L2_coeffs[l-1]*r[f'v{l}']
def dLdc(l):
    return alpha[l-1] * np.mean(o_list[l-1]-y)
def dLdW(l):
    j, i = r[f'edges{l}'].T if l != 0 else edges0.T
    # _ = alpha[l+1 - 1]
    # _ = o_list[l-1]
    # _ = r[f'v{l+1}'][i]
    h0_index = 0
    # _ = h_list[h0_index+l][:,i]
    h_l_minus_1 = h_list[h0_index+l-1] if l != 0 else r['x'][r['batch']]
    # return alpha[l+1 - 1] * np.mean((o_list[l+1 - 1]-y)[:,None] * r[f'v{l+1}'][i] * (1 - h_list[h0_index+l][:,i]**2)*h_l_minus_1[:,j], axis=0) + 2*layers_L2_coeff*r[f'w{l}']
    δ_l = delta_vals[l]
    return np.sum(δ_l[:, i] * h_l_minus_1[:, j] + 2*layers_L2_coeff*r[f'w{l}'], axis=0)
def dLdb(l):
    h0_index = 0
    δ_l = delta_vals[l]
    # return alpha[l+1 - 1] * np.mean((o_list[l+1 - 1]-y)[:,None] * r[f'v{l+1}'][i] * (1 - h_list[h0_index+l]**2), axis=0)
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
dLdW(5)

# %%
r['grad_w5']

# %%
h_list[0][:,_].shape

# %%
h_list[1].shape

# %%
r['v2'].shape

# %%
_, __ = r[f'edges{2}'].T
_.shape, __.shape

# %%
W_list[5][W_list[5]!=0].shape

# %%
r['grad_w5'].shape

# %%
dLdv(6)

# %%
r['grad_v6']

# %%
dLdc(6)

# %%
r['grad_c6']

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

# %%

# %%
import torch
from torch import nn

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Define model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)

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
