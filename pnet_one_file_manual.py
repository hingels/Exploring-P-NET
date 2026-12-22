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
y = r['y'][r['batch']]

# %%
# # class Index:
# #     def __init__(self, )
# class OffsetArray:
#     '''
#     Simple class for representing both 0-indexed and 1-indexed arrays
#     '''
#     def __init__(self, data, first_index = 0):
#         self.data = np.asarray(data)
#         self.first_index = first_index
#     def __call__(self, *indices):
#         indices = np.asarray(indices)
#         indices = indices - 1
#         assert np.all(indices >= 0)
#         return self.data[*indices]

# _someMatrix = np.array([
#     [1,2,3],
#     [4,5,6]
# ])
# _something = OffsetArray(_someMatrix, first_index=1)

# _something(2,3)

# %%
n_layers = 6


# %%
# import xarray as xr
# from dataclasses import dataclass
# from numpy.typing import NDArray

# @dataclass
# class Index:
#     symbol: str
#     dimension_name: str
#     possible_values: NDArray[np.int_]
    
#     def __post_init__(self):
#         self.possible_values = np.asarray(self.possible_values, dtype=int)

# def DA(data, *indices: Index):
#     dims = []
#     coords = dict()
#     for index in indices:
#         dimname = index.dimension_name
#         dims.append(dimname)
#         coords[index.symbol] = (dimname, index.possible_values)
#     return xr.DataArray(data, dims = dims, coords = coords)

# l_Index = Index('l', 'layer', np.arange(n_layers))
# m_Index = Index('m', 'head', l_Index.possible_values+1)

# alpha = DA([2,7,20,54,148,400], m_Index)
# # N = DA([9229, 1387, 1066, 447, 147, 26], )

# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def frobenius_norm(W):
    return np.sum(W.flatten()**2)


# %%
l_range = range(n_layers)
m_range = range(1, n_layers+1)

# # def OffsetList(_list, first_index):
# def make_l_indexed(_list):
    


alpha_values = np.array([2, 7, 20, 54, 148, 400])
def alpha(m: int): # Loss coefficient for head m=1,2,…
    return alpha_values[m-1]
N_values = np.array([9229, 1387, 1066, 447, 147, 26])
def N(l: int): # Number of nodes (N_l) for layer l=0,1,…
    return N_values[l]



# w_values = [r[f'w{l}'] for l in l_range]
def w(l: int):
    # return w_values[l]
    return r[f'w{l}']
# b_values = [r[f'b{l}'] for l in l_range]
def b(l: int):
    # return b_values[l]
    return r[f'b{l}']

# v_values = [r[f'v{m}'] for m in m_range]
def v(m: int):
    # return v_values[m-1]
    return r[f'v{m}']
# c_values = [r[f'c{m}'] for m in m_range]
def c(m: int):
    # return c_values[m-1]
    return r[f'c{m}']


# %%
def Q(l: int):
    return r[f'edges{l}']


# %%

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
z0 = get_z0(x_batch, w(0), b(0), print_shapes=True)
h0 = np.tanh(z0)

# %%
zo1 = (h0 * v(1)).sum(axis=1) + c(1)
o1 = sigmoid(zo1)

# %%
W_list = [w(0)]
h_list = [h0]
o_list = [o1]
for l, N_l in enumerate(N_values):
    if l == 0: continue
    print(l, N_l)
    size_lMinus1, h_lMinus1 = N(l-1), h_list[l-1]
    W_l = np.zeros(shape = (N_l, size_lMinus1))
    W_l.T[*Q(l).T] = w(l)
    W_list.append(W_l)
    
    zeta_l = np.einsum('jl,kl', W_l, h_lMinus1).T + b(l)
    h_l = np.tanh(zeta_l)
    
    m = l+1
    z_m = (h_l * v(m)).sum(axis=1) + c(m)
    o_m = sigmoid(z_m)
    
    h_list.append(h_l)
    o_list.append(o_m)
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

layers_L2_coeff = 0.001
heads_L2_coeffs = [0.005] + [0.01]*5
def mu(head: int):
    return heads_L2_coeffs[head-1]

L2_penalty = layers_L2_coeff*np.sum([frobenius_norm(_W) for _W in W_list]) + np.sum([head_L2_coeff*frobenius_norm(r[f'v{m}']) for m, head_L2_coeff in enumerate(heads_L2_coeffs, start=1)])
print(f'{L2_penalty=};\t{r['loss_l2']=}')
losses = np.array([
    np.mean([
        nn.functional.binary_cross_entropy(torch.Tensor(o_m), torch.Tensor(y), reduction = 'none')
    ])
    for o_m in o_list
])
print(f'{losses=};\t{r['loss_heads']=}')
loss = (alpha_values*losses).sum() + L2_penalty
print(f'{loss=};\t{r['loss_total']=}')

# %% [markdown]
# $$\mathcal L = \sum_{m=1}^6 \left[ \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B\Bigl(-y[k]\log o_{m}[k]-(1-y[k])\log(1-o_{m}[k])\Bigr)\right] + \Omega$$
#
# $$\begin{align}\Omega &= \lambda\sum_{l=0}^5 \|W_l\|^2 + \sum_{m=1}^6 \mu_m \|\mathbf{v}_m\|^2\\ &= \lambda\sum_{l=0}^5 \sum_{p_l,i_{l-1}} {(W_l)_{p_l,i_{l-1}}}^2 + \sum_{m=1}^6 \mu_m \sum_{i_{m-1}} {(\mathbf{v}_m)_{i_{m-1}}}^2\end{align}$$
#
# Here, $\|\cdots\|$ is the Frobenius norm.

# %% [markdown]
# $$z_m = \mathbf{v}_m^\top\mathbf{h}_{m-1} + c_m = \sum_{i_{m-1}}\Bigl((\mathbf{v}_m)_{i_{m-1}}(\mathbf{h}_{m-1})_{i_{m-1}}\Bigr) + c_m$$
#
# $$o_m = \sigma(z_m)$$

# %% [markdown]
# <!-- $$\mathbf{h}_l = \tanh(\boldsymbol{\zeta}_l) = \sum_{i_l} \underbrace{\tanh\bigl((\boldsymbol{\zeta}_l)_{i_l}\bigr)}_{(\mathbf{h}_l)_{i_l}}\hat{\mathbf e}_{i_l},\text{ where }\boldsymbol{\zeta}_l = W_l\mathbf{h}_{l-1} + \mathbf{b}_l = \sum_{j_l,i_{l-1}}\Bigl((W_l)_{j_l,i_{l-1}}(\mathbf{h}_{l-1})_{i_{l-1}} + (\mathbf{b}_l)_{j_l}\Bigr)\hat{\mathbf e}_{j_l}$$
#
# ($\hat{\mathbf e}_i$ is the $i^\text{th}$ unit basis vector, having a single $1$ entry with all other entries being $0$.) -->
#
# $$(\boldsymbol{\zeta}_l)_{j_l} = (W_l\mathbf{h}_{l-1} + \mathbf{b}_l)_{j_l} = \sum_{i_{l-1}}\Bigl((W_l)_{j_l,i_{l-1}}(\mathbf{h}_{l-1})_{i_{l-1}}\Bigr) + (\mathbf{b}_l)_{j_l}$$
#
# $$(\mathbf{h}_l)_{i_l} = \tanh\bigl((\boldsymbol{\zeta}_l)_{i_l}\bigr)$$

# %% [markdown]
# $$\sigma'(z_m) = \frac{e^{-z_m}}{(1+e^{-z_m})^2} = \bigl(1-\sigma(z_m)\bigr)\sigma(z_m) = (1-o_m)o_m$$

# %% [markdown]
# $$\tanh'\bigl((\boldsymbol{\zeta}_l)_{j_l}\bigr) = 1 - \Bigl(\tanh\bigl((\boldsymbol{\zeta}_l)_{j_l}\bigr)\Bigr)^2 = 1 - {(\mathbf{h}_l)_{j_l}}^2$$

# %% [markdown]
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial o_{m}[k]} &= \sum_{m'=1}^6 \left[ \alpha_{m'}\cdot\frac{1}{B} \sum_{k'=1}^B\Bigl(\frac{-y[k']}{o_{m'}[k']}[m'=m][k'=k]+\frac{1-y[k']}{1-o_{m'}[k']}[m'=m][k'=k]\Bigr)\right] \\ &= \frac{\alpha_m}{B}\cdot\frac{-y[k](1-o_{m}[k]) + o_{m}[k](1-y[k])}{(1-o_{m}[k])\ o_{m}[k]}\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{(1-o_{m}[k])\ o_{m}[k]}\right) \end{aligned}$$

# %% [markdown]
# <!-- $$\mathcal L = \mathcal L\Bigl(\Bigl\{o_m\bigl(z_m(\mathbf{h}_{m-1}(\cdots), \mathbf{v}_m, c_m)\bigr)\Bigr\}, \Omega\bigl(\{W_l\}, \{\mathbf{v}_m\}\bigr)\Bigr)$$ -->
#
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial z_{m}[k]} &= \frac{\partial\mathcal L}{\partial o_{m}[k]} \cdot \frac{\partial o_{m}[k]}{\partial z_{m}[k]}\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{(1-o_{m}[k])o_{m}[k]}\right)\cdot\sigma'(z_m[k])\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{\cancel{(1-o_{m}[k])o_{m}[k]}}\right)\cdot\cancel{(1-o_m[k])o_m[k]}\\ &= \frac{\alpha_m}{B}(o_{m}[k]-y[k]) \end{aligned}$$

# %% [markdown]
# $$\overbrace{\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}}}^{\text{loss dependence on layer }l} = \frac{\partial\mathcal L}{\partial z_{l+1}} \overbrace{\frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_{i_l}}}^{\text{head }l+1\text{ dependence on layer }l} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}\overbrace{\frac{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}{\partial (\mathbf{h}_l)_{i_l}}}^{\text{layer }l+1\text{ dependence on layer }l}$$
#
# $$\begin{aligned} (\boldsymbol{\delta}_l)_{j_l} \equiv \frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_l)_{j_l}} &= \sum_{i_l}\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}} \cdot \frac{\partial(\mathbf{h}_l)_{i_l}}{\partial(\boldsymbol{\zeta}_l)_{j_l}}\\ &= \sum_{i_l}\left(\frac{\partial\mathcal L}{\partial z_{l+1}} \cdot \frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_{i_l}} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}} \frac{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}{\partial (\mathbf{h}_l)_{i_l}}\right) \cdot \underbrace{[i_l{=}j_l]\,\tanh'\bigl((\boldsymbol{\zeta}_l)_{j_l}\bigr)}_{[i_l{=}j_l]\,(1 - {(\mathbf{h}_l)_{i_l}}^2)}\\ &= \left(\frac{\alpha_{l+1}}{B}(o_{l+1}-y) \cdot (\mathbf{v}_{l+1})_{j_l} + \sum_{j_{l+1}}(\boldsymbol{\delta}_{l+1})_{j_{l+1}} (W_{l+1})_{j_{l+1},j_l}\right) \cdot (1 - {(\mathbf{h}_l)_{j_l}}^2) \end{aligned}$$
#
# $$(\mathbf{h}_{0-1}[k])_{i_{0-1}} = (\mathbf{h}_{-1}[k])_{i_{-1}} \equiv (\mathbf x[k])_{i_{-1}}$$

# %% [markdown]
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial (\mathbf{v}_m)_{i_{m-1}}} &= \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{m}[k]}\underbrace{\frac{\partial z_{m}[k]}{\partial (\mathbf{v}_m)_{i_{m-1}}}}_{(\mathbf{h}_{m-1}[k])_{i_{m-1}}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{v}_m)_{i_{m-1}}}}_{2\mu_m(\mathbf{v}_m)_{i_{m-1}}}\\ &= \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B (o_{m}[k]-y[k])(\mathbf{h}_{m-1}[k])_{i_{m-1}} + 2\mu_m(\mathbf{v}_m)_{i_{m-1}}
# \\ \frac{\partial\mathcal L}{\partial c_m} &= \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{m}[k]}\underbrace{\frac{\partial z_{m}[k]}{\partial c_m}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial c_m}}_{0}\\ &= \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B (o_{m}[k]-y[k])
# \\ \frac{\partial\mathcal L}{\partial (W_{l})_{p_l,i_{l-1}}} &= \sum_{k=1}^B \sum_{j_l}\underbrace{\frac{\partial\mathcal L}{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}}_{(\boldsymbol{\delta}_l[k])_{j_l}}\underbrace{\frac{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}{\partial (W_{l})_{p_l,i_{l-1}}}}_{[j_l{=}p_l]\,(\mathbf{h}_{l-1}[k])_{i_{l-1}}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{p_l,i_{l-1}}}}_{2\lambda(W_{l})_{p_l,i_{l-1}}}\\ &= \sum_{k=1}^B (\boldsymbol{\delta}_l[k])_{p_l} (\mathbf{h}_{l-1}[k])_{i_{l-1}} + 2\lambda(W_{l})_{p_l,i_{l-1}}
# \\ \frac{\partial\mathcal L}{\partial (\mathbf{b}_{l})_{p_l}} &= \sum_{k=1}^B \sum_{j_l}\underbrace{\frac{\partial\mathcal L}{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}}_{(\boldsymbol{\delta}_l[k])_{j_l}}\underbrace{\frac{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}{\partial (\mathbf{b}_{l})_{p_l}}}_{[j_l{=}p_l]} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{b}_{l})_{p_l}}}_{0}\\ &= \sum_{k=1}^B (\boldsymbol{\delta}_l[k])_{p_l} \end{aligned}$$
#
# (Here, $p_l$ indexes nodes, not edges. $[a{=}b]$ is $1$ if $a=b$ and $0$ otherwise: the Kronecker delta, written as a bracket so it isn't confused with $\boldsymbol{\delta}_l$.)

# %%
B = r['batch'].size

def get_delta_values():
    delta_vals = [None]*n_layers
    for l in range(n_layers)[::-1]: # For n_layers=6, this is [5, 4, 3, 2, 1, 0]. Fills in delta_vals backward.
        term_1 = (alpha(l+1)/B) * (o(l+1)-y)[:,None] * v(l+1)
        print(term_1.shape)
        term_2 = 0
        if l != n_layers-1:
            term_2 = delta_vals[l+1] @ W_list[l+1]
            print(delta_vals[l+1].shape, W_list[l+1].shape, term_2.shape)
        delta_vals[l] = (term_1+term_2) * (1 - h_list[l]**2)
    return delta_vals

delta_vals = get_delta_values()

# %%
Q0 = np.array([
    [i, i//3]
    for i in range(len(w(0)))
])

def dLdv(m):
    return alpha(m) * np.mean((o(m)-y)[:,None] * h_list[m-1], axis=0) + 2*mu(m)*v(m)
def dLdc(m):
    return alpha(m) * np.mean(o(m)-y)
def dLdW(l):
    j, i = Q(l).T if l != 0 else Q0.T
    h_l_minus_1 = h_list[l-1] if l != 0 else x_batch
    δ_l = delta_vals[l]
    return np.sum(δ_l[:, i] * h_l_minus_1[:, j], axis=0) + 2*layers_L2_coeff*w(l)
def dLdb(l):
    δ_l = delta_vals[l]
    return np.sum(δ_l, axis=0)


# %%
import numbers

class SimpleAdam:
    def __init__(self, params, learning_rate = 1e-3, decay_rates = (0.9, 0.999), epsilon = 1e-8):
        self.params = self._flatten_params(params)
        self.learning_rate = learning_rate
        self.β1, self.β2 = decay_rates
        self.epsilon = epsilon # Tiny number to prevent numerical issues
        self.t = 0 # "Time" step
        self.m = [np.zeros(p.size, dtype=p.dtype) for p in self.params] # First moment, analogous to momentum. Uses p.size to match the flattened gradient size used to update m.
        self.v = [np.zeros(p.size, dtype=p.dtype) for p in self.params] # Second moment

    def _flatten_params(self, nested):
        if isinstance(nested, np.ndarray) or isinstance(nested, numbers.Number):
            return [nested]
        flattened = []
        for item in nested:
            flattened.extend(self._flatten_params(item))
        return flattened

    def step(self, grads):
        flat_grads = self._flatten_params(grads)
        assert len(flat_grads) == len(self.params)

        β1, β2 = self.β1, self.β2
        
        self.t += 1
        bias_corr1 = 1 - β1 ** self.t
        bias_corr2 = 1 - β2 ** self.t

        for i, (p, g) in enumerate(zip(self.params, flat_grads)):
            g_flat = np.ravel(g) # Gradient of loss w.r.t. parameter p; flattened for simple element-wise calculations.

            self.m[i] = β1 * self.m[i] + (1 - β1) * g_flat
            self.v[i] = β2 * self.v[i] + (1 - β2) * (g_flat ** 2)

            m_hat = self.m[i] / bias_corr1
            v_hat = self.v[i] / bias_corr2

            update = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            p[...] -= update.reshape(p.shape)

params = [[w(l), v(l+1), b(l), c(l+1)] for l in range(n_layers)]
grads = [[dLdW(l), dLdv(l+1), dLdb(l), dLdc(l+1)] for l in range(n_layers)]

print(params[0][0])

optimizer = SimpleAdam(params, learning_rate = 0.001)
optimizer.step(grads)

print(params[0][0])

print(r['step_w0'])

# %%
from scipy import stats

fig, axs = plt.subplots(n_layers,2)
fig.set_figwidth(fig.get_figheight()*2)
fig.set_figheight(fig.get_figheight()*n_layers)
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
