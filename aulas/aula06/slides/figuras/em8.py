####################################################################################################
#  Aula 06 - EM à mão: 8 vozes, 2 grupos, passo a passo (figuras dos slides)
#  Uso: python em8.py   (também chamado ao final de gera_figuras.py)
####################################################################################################

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'
PASTA = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    'figure.facecolor': PRETO, 'axes.facecolor': PRETO, 'savefig.facecolor': PRETO,
    'axes.edgecolor': CINZA, 'axes.labelcolor': BRANCO, 'text.color': BRANCO,
    'xtick.color': BRANCO, 'ytick.color': BRANCO, 'axes.grid': True,
    'grid.color': '#333333', 'grid.linewidth': 0.6, 'font.family': 'sans-serif',
    'font.sans-serif': ['Nimbus Sans', 'TeX Gyre Heros', 'DejaVu Sans'],
    'font.size': 11, 'axes.titlesize': 11, 'legend.frameon': False,
    'mathtext.fontset': 'cm', 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
})

def salva(fig, nome):
    fig.savefig(os.path.join(PASTA, nome + '.pdf'), bbox_inches='tight')
    plt.close(fig)

####### Dados e chute inicial

x  = np.array([100, 115, 125, 160, 195, 210, 225, 250.0])
pi0, mu0, sd0 = np.array([0.5, 0.5]), np.array([140.0, 170.0]), np.array([30.0, 30.0])
g  = np.linspace(60, 290, 500)
CORES = [AZUL, ROSA]

def passoE(pi, mu, sd):
    d = pi * stats.norm.pdf(x[:, None], mu, sd)
    return d, d / d.sum(1, keepdims=True)

def passoM(r):
    N = r.sum(0); mu = (r * x[:, None]).sum(0) / N
    return N / len(x), mu, np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / N), N

def logL(pi, mu, sd):
    return np.log((pi * stats.norm.pdf(x[:, None], mu, sd)).sum(1)).sum()

hist = [(pi0, mu0, sd0, None)]
pi, mu, sd = pi0, mu0, sd0
for _ in range(15):
    _, r = passoE(pi, mu, sd)
    pi, mu, sd, _ = passoM(r)
    hist.append((pi, mu, sd, r))

def cor_mistura(r1):
    a, b = np.array(matplotlib.colors.to_rgb(AZUL)), np.array(matplotlib.colors.to_rgb(ROSA))
    return r1 * a + (1 - r1) * b

def curvas(ax, pi, mu, sd, ls='-', lw=2, alpha=1.0):
    for k in range(2):
        ax.plot(g, pi[k] * stats.norm.pdf(g, mu[k], sd[k]) * 1e3, color=CORES[k], ls=ls, lw=lw, alpha=alpha)

def pontos(ax, r1=None, y=-0.25):
    for i, xi in enumerate(x):
        c = BRANCO if r1 is None else cor_mistura(r1[i])
        ax.scatter(xi, y, s=110, color=c, edgecolor=BRANCO if r1 is not None else CINZA, zorder=5, clip_on=False)

def eixo(ax):
    ax.set_xlim(60, 290); ax.set_xlabel('$f_0$ (Hz)'); ax.set_yticks([]); ax.set_ylim(-0.6, None)

####### 1. Os dados

fig, ax = plt.subplots(figsize=(9, 1.9))
pontos(ax, y=0)
for i, xi in enumerate(x):
    ax.text(xi, 0.35, f'{xi:.0f}', ha='center', fontsize=10, color=LARANJA if xi == 160 else BRANCO)
ax.annotate('?', (160, 0), (160, -0.55), ha='center', fontsize=18, color=LARANJA)
ax.set_xlim(60, 290); ax.set_ylim(-0.8, 0.8); ax.set_yticks([]); ax.set_xlabel('$f_0$ (Hz)')
ax.grid(False); ax.spines['left'].set_visible(False)
salva(fig, 'fig_em8_dados')

####### 2. Passo 0: o chute

fig, ax = plt.subplots(figsize=(9, 2.7))
curvas(ax, pi0, mu0, sd0); pontos(ax); eixo(ax)
ax.text(mu0[0] - 4, 7.2, 'grupo 1 (grave?)', color=AZUL, ha='right', fontsize=10)
ax.text(mu0[1] + 4, 7.2, 'grupo 2 (agudo?)', color=ROSA, ha='left', fontsize=10)
ax.set_ylabel(r'$\pi_k\,\mathcal{N}$ ($\times 10^{-3}$)', fontsize=9)
salva(fig, 'fig_em8_passo0')

####### 3. Passo E da iteração 1: barras de responsabilidade

def barras(ax, r, titulo):
    ypos = np.arange(len(x))[::-1]
    ax.barh(ypos, r[:, 0], color=AZUL, height=0.7)
    ax.barh(ypos, r[:, 1], left=r[:, 0], color=ROSA, height=0.7)
    for yi, (a, b) in zip(ypos, r):
        if a > 0.08: ax.text(a / 2, yi, f'{a:.2f}', ha='center', va='center', fontsize=8, color=PRETO)
        if b > 0.08: ax.text(a + b / 2, yi, f'{b:.2f}', ha='center', va='center', fontsize=8, color=PRETO)
    ax.set_yticks(ypos); ax.set_yticklabels([f'{v:.0f} Hz' for v in x], fontsize=9)
    for lab in ax.get_yticklabels():
        if lab.get_text() == '160 Hz': lab.set_color(LARANJA)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.grid(False); ax.set_title(titulo, fontsize=10)

_, r1 = passoE(pi0, mu0, sd0)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
barras(ax, r1, r'$r_{i1}$ (azul) e $r_{i2}$ (rosa)')
salva(fig, 'fig_em8_E1')

####### 4. Passo M da iteração 1: as curvas andam

pi1, mu1, sd1, _ = hist[1]
fig, ax = plt.subplots(figsize=(9, 2.7))
curvas(ax, pi0, mu0, sd0, ls='--', lw=1.2, alpha=0.6)
curvas(ax, pi1, mu1, sd1)
pontos(ax, r1[:, 0]); eixo(ax)
for k in range(2):
    ax.annotate('', (mu1[k], 1.5 + k * 0.6), (mu0[k], 1.5 + k * 0.6),
                arrowprops=dict(arrowstyle='->', color=CORES[k], lw=2))
ax.set_ylabel(r'$\pi_k\,\mathcal{N}$ ($\times 10^{-3}$)', fontsize=9)
salva(fig, 'fig_em8_M1')

####### 5. Iteração 2: E e M de novo

_, r2 = passoE(pi1, mu1, sd1)
pi2, mu2, sd2, _ = hist[2]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 2.9), gridspec_kw={'width_ratios': [1, 1.7]})
barras(axs[0], r2, 'Passo E: responsabilidades')
curvas(axs[1], pi1, mu1, sd1, ls='--', lw=1.2, alpha=0.6); curvas(axs[1], pi2, mu2, sd2)
pontos(axs[1], r2[:, 0]); eixo(axs[1]); axs[1].set_title('Passo M: novas gaussianas', fontsize=10)
fig.tight_layout()
salva(fig, 'fig_em8_it2')

####### 6. Até convergir

its = np.arange(len(hist))
L = [logL(p, m, s) for p, m, s, _ in hist]
r160 = [passoE(p, m, s)[1][3, 0] for p, m, s, _ in hist]
fig, axs = plt.subplots(1, 3, figsize=(11, 2.7))
for k in range(2):
    axs[0].plot(its, [h[1][k] for h in hist], 'o-', ms=3, color=CORES[k])
axs[0].set_title(r'médias $\mu_1$, $\mu_2$ (Hz)', fontsize=10)
axs[1].plot(its, r160, 'o-', ms=3, color=LARANJA); axs[1].axhline(0.5, color=CINZA, ls=':')
axs[1].set_title('P(grupo 1 | 160 Hz)', fontsize=10); axs[1].set_ylim(-0.03, 0.6)
axs[2].plot(its, L, 'o-', ms=3, color=VERDE); axs[2].set_title(r'$\log \mathcal{L}$', fontsize=10)
for ax in axs: ax.set_xlabel('Iteração')
fig.tight_layout()
salva(fig, 'fig_em8_trajetoria')

####### 7. A decisão

g = np.linspace(40, 290, 600)

pif, muf, sdf, _ = hist[-1]
dens = pif * stats.norm.pdf(g[:, None], muf, sdf)
post = dens[:, 0] / dens.sum(1)
cortes = g[np.where(np.diff(np.sign(post - 0.5)))[0]]
_, rf = passoE(pif, muf, sdf)
fig, axs = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})
curvas(axs[0], pif, muf, sdf); pontos(axs[0], rf[:, 0]); axs[0].set_ylim(-0.8, None); axs[0].set_yticks([])
axs[1].plot(g, post, color=AZUL, lw=2); axs[1].plot(g, 1 - post, color=ROSA, lw=2)
axs[1].axhline(0.5, color=CINZA, ls=':')
for c in cortes:
    for ax in axs: ax.axvline(c, color=LARANJA, ls='--', lw=1)
    axs[1].text(c + 2, 0.82, f'{c:.0f} Hz', color=LARANJA, fontsize=9)
axs[1].set_ylabel('posteriori', fontsize=9); axs[1].set_xlabel('$f_0$ (Hz)'); axs[1].set_xlim(40, 290)
fig.tight_layout()
salva(fig, 'fig_em8_decisao')

####### Números usados nos slides

print('logL inicial', round(L[0], 2), ' it1', round(L[1], 2), ' final', round(L[-1], 2))
print('E1, 160 Hz: dens', (passoE(pi0, mu0, sd0)[0][3]).round(6), ' r', r1[3].round(3))
print('M1: N', r1.sum(0).round(2), ' pi', pi1.round(3), ' mu', mu1.round(1), ' sd', sd1.round(1))
print('E2 r160', r2[3].round(3), '  M2 mu', mu2.round(1), ' sd', sd2.round(1))
print('final pi', pif.round(2), ' mu', muf.round(1), ' sd', sdf.round(1), ' cortes', cortes.round(1))
print('r160 por iteração', np.round(r160, 2))
for xn in [130, 145, 170, 50]:
    d = pif * stats.norm.pdf(xn, muf, sdf); print('nova voz', xn, (d / d.sum()).round(3))
print('soma r*x grupo 1:', (r1[:, 0] * x).sum().round(1))
