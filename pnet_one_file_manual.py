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

# %% [markdown]
# $$(W_l)_{p_l, i_{l-1}} = \sum_{q_l=1}^{E_l} (\mathbf{w}_l)_{q_l}[(Q_l)_{q_l} = (i_{l-1}, p_l)]$$

# %% [markdown]
# $$\mathcal L = \sum_{m=1}^{n_\text{layers}} \left[ \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B\Bigl(-y[k]\log o_{m}[k]-(1-y[k])\log(1-o_{m}[k])\Bigr)\right] + \Omega$$
#
# $$\begin{align}
# \Omega &= \lambda\sum_{l=0}^{n_\text{layers}-1} \|W_l\|^2 + \sum_{m=1}^{n_\text{layers}} \mu_m \|\mathbf{v}_m\|^2
# \\ &= \lambda\sum_{l=0}^{n_\text{layers}-1} \|\mathbf{w}_l\|^2 + \sum_{m=1}^{n_\text{layers}} \mu_m \|\mathbf{v}_m\|^2
# \\ &= \lambda\sum_{l=0}^{n_\text{layers}-1} \sum_{q_l=1}^{E_l} {(\mathbf{w}_l)_{q_l}}^2 + \sum_{m=1}^{n_\text{layers}} \mu_m \sum_{i_{m-1}=1}^{N_{m-1}} {(\mathbf{v}_m)_{i_{m-1}}}^2
# \end{align}$$
#
# Here, $\|\cdots\|$ is the Frobenius norm.
#
# (Note: $\|W_l\|=\|\mathbf{w}_l\|$.)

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
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial o_{m}[k]} &= \sum_{m'=1}^{n_\text{layers}} \left[ \alpha_{m'}\cdot\frac{1}{B} \sum_{k'=1}^B\Bigl(\frac{-y[k']}{o_{m'}[k']}[m'=m][k'=k]+\frac{1-y[k']}{1-o_{m'}[k']}[m'=m][k'=k]\Bigr)\right] \\ &= \frac{\alpha_m}{B}\cdot\frac{-y[k](1-o_{m}[k]) + o_{m}[k](1-y[k])}{(1-o_{m}[k])\ o_{m}[k]}\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{(1-o_{m}[k])\ o_{m}[k]}\right) \end{aligned}$$

# %% [markdown]
# <!-- $$\mathcal L = \mathcal L\Bigl(\Bigl\{o_m\bigl(z_m(\mathbf{h}_{m-1}(\cdots), \mathbf{v}_m, c_m)\bigr)\Bigr\}, \Omega\bigl(\{W_l\}, \{\mathbf{v}_m\}\bigr)\Bigr)$$ -->
#
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial z_{m}[k]} &= \frac{\partial\mathcal L}{\partial o_{m}[k]} \cdot \frac{\partial o_{m}[k]}{\partial z_{m}[k]}\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{(1-o_{m}[k])o_{m}[k]}\right)\cdot\sigma'(z_m[k])\\ &= \frac{\alpha_m}{B}\left(\frac{o_{m}[k]-y[k]}{\cancel{(1-o_{m}[k])o_{m}[k]}}\right)\cdot\cancel{(1-o_m[k])o_m[k]}\\ &= \frac{\alpha_m}{B}(o_{m}[k]-y[k]) \end{aligned}$$

# %% [markdown]
# <!-- $$\overbrace{\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}}}^{\text{loss dependence on layer }l} = \frac{\partial\mathcal L}{\partial z_{l+1}} \overbrace{\frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_{i_l}}}^{\text{head }l+1\text{ dependence on layer }l} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}\overbrace{\frac{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}{\partial (\mathbf{h}_l)_{i_l}}}^{\text{layer }l+1\text{ dependence on layer }l} = \frac{\alpha_{l+1}}{B}(o_{l+1}-y) \cdot (\mathbf{v}_{l+1})_{i_l} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}} (W_{l+1})_{j_{l+1},i_l}$$ -->
#
# $$\begin{aligned}
# \frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}} &= \frac{\partial\mathcal L}{\partial z_{l+1}} \frac{\partial z_{l+1}}{\partial(\mathbf{h}_l)_{i_l}} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}\frac{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}}{\partial (\mathbf{h}_l)_{i_l}}
# \\ &= \frac{\alpha_{l+1}}{B}(o_{l+1}-y) \cdot (\mathbf{v}_{l+1})_{i_l} + \sum_{j_{l+1}}\frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_{l+1})_{j_{l+1}}} (W_{l+1})_{j_{l+1},i_l}
# \end{aligned}$$

# %% [markdown]
# $$\begin{aligned}
# (\boldsymbol{\delta}_l)_{j_l} \equiv \frac{\partial\mathcal L}{\partial(\boldsymbol{\zeta}_l)_{j_l}} &= \sum_{i_l}\frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{i_l}} \cdot \overbrace{\frac{\partial(\mathbf{h}_l)_{i_l}}{\partial(\boldsymbol{\zeta}_l)_{j_l}}}^{[i_l{=}j_l]\, \tanh'\bigl((\boldsymbol{\zeta}_l)_{j_l}\bigr)}\\
# &= \frac{\partial\mathcal L}{\partial(\mathbf{h}_l)_{j_l}} \cdot \tanh'\bigl((\boldsymbol{\zeta}_l)_{j_l}\bigr)\\
# &= \left(\frac{\alpha_{l+1}}{B}(o_{l+1}-y) \cdot (\mathbf{v}_{l+1})_{j_l} + \sum_{j_{l+1}}(\boldsymbol{\delta}_{l+1})_{j_{l+1}} (W_{l+1})_{j_{l+1},j_l}\right) \cdot (1 - {(\mathbf{h}_l)_{j_l}}^2)
# \end{aligned}$$
#
# <!-- $$(W_{l+1})_{j_{l+1}, j_{l}} = \sum_{q_{l+1}=1}^{E_{l+1}} (\mathbf{w}_{l+1})_{q_{l+1}}[(Q_{l+1})_{q_{l+1}} = (j_{l}, j_{l+1})]$$ -->

# %% [markdown]
# $$(\mathbf{h}_{0-1}[k])_{i_{0-1}} = (\mathbf{h}_{-1}[k])_{i_{-1}} \equiv (\mathbf x[k])_{i_{-1}}$$

# %% [markdown]
# $$\begin{aligned} \frac{\partial\mathcal L}{\partial (\mathbf{v}_m)_{i_{m-1}}} &= \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{m}[k]}\underbrace{\frac{\partial z_{m}[k]}{\partial (\mathbf{v}_m)_{i_{m-1}}}}_{(\mathbf{h}_{m-1}[k])_{i_{m-1}}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{v}_m)_{i_{m-1}}}}_{2\mu_m(\mathbf{v}_m)_{i_{m-1}}}\\ &= \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B (o_{m}[k]-y[k])(\mathbf{h}_{m-1}[k])_{i_{m-1}} + 2\mu_m(\mathbf{v}_m)_{i_{m-1}}
# \\ \frac{\partial\mathcal L}{\partial c_m} &= \sum_{k=1}^B \frac{\partial\mathcal L}{\partial z_{m}[k]}\underbrace{\frac{\partial z_{m}[k]}{\partial c_m}}_{1} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial c_m}}_{0}\\ &= \alpha_m\cdot\frac{1}{B}\sum_{k=1}^B (o_{m}[k]-y[k])
# \\ \frac{\partial\mathcal L}{\partial (W_{l})_{p_l,i_{l-1}}} &= \sum_{k=1}^B \sum_{j_l}\underbrace{\frac{\partial\mathcal L}{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}}_{(\boldsymbol{\delta}_l[k])_{j_l}}\underbrace{\frac{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}{\partial (W_{l})_{p_l,i_{l-1}}}}_{[j_l{=}p_l]\,(\mathbf{h}_{l-1}[k])_{i_{l-1}}} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (W_{l})_{p_l,i_{l-1}}}}_{2\lambda(W_{l})_{p_l,i_{l-1}}}\\ &= \sum_{k=1}^B (\boldsymbol{\delta}_l[k])_{p_l} (\mathbf{h}_{l-1}[k])_{i_{l-1}} + 2\lambda(W_{l})_{p_l,i_{l-1}}
# \\ \frac{\partial\mathcal L}{\partial (\mathbf{b}_{l})_{p_l}} &= \sum_{k=1}^B \sum_{j_l}\underbrace{\frac{\partial\mathcal L}{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}}_{(\boldsymbol{\delta}_l[k])_{j_l}}\underbrace{\frac{\partial (\boldsymbol{\zeta}_l[k])_{j_l}}{\partial (\mathbf{b}_{l})_{p_l}}}_{[j_l{=}p_l]} + \underbrace{\frac{\partial\mathcal L}{\partial \Omega}\frac{\partial \Omega}{\partial (\mathbf{b}_{l})_{p_l}}}_{0}\\ &= \sum_{k=1}^B (\boldsymbol{\delta}_l[k])_{p_l} \end{aligned}$$
#
# (Here, $p_l$ indexes nodes, not edges. $[a{=}b]$ is $1$ if $a=b$ and $0$ otherwise: the Kronecker delta, written as a bracket so it isn't confused with $\boldsymbol{\delta}_l$.)

# %%
import numpy as np
from matplotlib import pyplot as plt


# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# %%
import numbers

class SimpleAdam:
    def __init__(self, params, learning_rate = 1e-3, decay_rates = (0.9, 0.999), epsilon = 1e-7):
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


# %%
n_layers = 6

alpha_values = np.array([2, 7, 20, 54, 148, 400])
def alpha(m: int):
    '''Loss coefficient for head m=1,2,…'''
    return alpha_values[m-1]

N_values = np.array([9229, 1387, 1066, 447, 147, 26])
def N(l: int):
    '''Number of nodes (N_l) for layer l=0,1,…'''
    if l < 0:
        assert l == -1
        return N_values[0]*3
    return N_values[l]

λ = 0.001
μ_values = [0.005] + [0.01]*5
def μ(m: int):
    return μ_values[m-1]


# %%
r = np.load('_reference/pnet_reference.npz')

# %%
B = r['batch'].size


# %%
def w(l: int):
    return r[f'w{l}']
def b(l: int):
    return r[f'b{l}']

def v(m: int):
    return r[f'v{m}']
def c(m: int):
    return r[f'c{m}']

Q0 = np.array([
    [i, i//3]
    for i in range(N(-1))
])
def Q(l: int):
    if l == 0:
        return Q0
    return r[f'edges{l}']


# %%
def pnet(x, y, get_prediction = False):
    W_list, h_list, o_list = [], [], []
    for l, N_l in enumerate(N_values):
        size_lMinus1 = N(l-1)
        if l == 0:
            h_lMinus1 = x
        else:
            h_lMinus1 = h_list[l-1]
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
    
    if get_prediction:
        return np.mean(o_list, axis=0)

    def o(head: int):
        return o_list[head-1]

    def get_delta_values():
        delta_vals = [None]*n_layers
        for l in range(n_layers)[::-1]: # For n_layers=6, this is [5, 4, 3, 2, 1, 0]. Fills in delta_vals backward.
            term_1 = (alpha(l+1)/B) * (o(l+1)-y)[:,None] * v(l+1) # Shape [B, N_l]
            term_2 = 0
            if l != n_layers-1:
                term_2 = delta_vals[l+1] @ W_list[l+1] # Shape [B, N_{l+1}] @ [N_{l+1}, N_l] = [B, N_l]
            delta_vals[l] = (term_1+term_2) * (1 - h_list[l]**2)
        return delta_vals
    
    delta_vals = get_delta_values()

    def dLdv(m):
        return alpha(m) * np.mean((o(m)-y)[:,None] * h_list[m-1], axis=0) + 2*μ(m)*v(m)
    def dLdc(m):
        return alpha(m) * np.mean(o(m)-y)
    def dLdW(l):
        j, i = Q(l).T
        h_l_minus_1 = h_list[l-1] if l != 0 else x
        δ_l = delta_vals[l]
        return np.sum(δ_l[:, i] * h_l_minus_1[:, j], axis=0) + 2*λ*w(l)
    def dLdb(l):
        δ_l = delta_vals[l]
        return np.sum(δ_l, axis=0)

    params = [[w(l), v(l+1), b(l), c(l+1)] for l in range(n_layers)]
    grads = [[dLdW(l), dLdv(l+1), dLdb(l), dLdc(l+1)] for l in range(n_layers)]
    
    print(params[0][0])
    
    optimizer = SimpleAdam(params, learning_rate = 0.001)
    optimizer.step(grads)
    
    print(params[0][0])
    
    print(r['step_w0'])

x_full = r['x'].astype('float32')
# x_batch = x_full[r['batch']]
x = x_full[r['batch']]
y = r['y'][r['batch']]

pnet(x, y)

# %%
pnet(x_full, r['y'], get_prediction = True)

# %%
r['prediction_all']

# %%
r['out_prediction'].shape

# %% [markdown]
# # Optional

# %%
import torch
from torch import nn

def print_loss():
    L2_penalty = λ*np.sum([(w(l)**2).sum() for l in range(n_layers)]) + np.sum([μ_m*(v(m)**2).sum() for m, μ_m in enumerate(μ_values, start=1)])
    print(f'{L2_penalty=};\t{r['loss_l2']=}')
    y_tensor = torch.Tensor(y)
    losses = np.array([
        np.mean([
            nn.functional.binary_cross_entropy(torch.Tensor(o_m), y_tensor, reduction = 'none')
        ])
        for o_m in o_list
    ])
    print(f'{losses=};\t{r['loss_heads']=}')
    loss = (alpha_values*losses).sum() + L2_penalty
    print(f'{loss=};\t{r['loss_total']=}')
print_loss()

# %% [markdown]
# # Checking answers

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
