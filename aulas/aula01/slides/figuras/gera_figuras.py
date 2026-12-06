####################################################################################################
#  Aula 01 - Pensamento probabilístico
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

####### Paleta da apresentação

PRETO   = '#000000'
CINZA   = '#8c8c8c'
BRANCO  = '#ffffff'
ROSA    = '#ff5ca8'
AZUL    = '#1fa2ff'
LARANJA = '#ffa31a'
VERDE   = '#6cc04a'

CRENCAS = {   # nome: (a, b, cor)
    'Uniforme  Beta(1,1)'    : (1, 1, AZUL),
    'Confiante  Beta(30,30)' : (30, 30, LARANJA),
    'Desconfiada  Beta(2,6)' : (2, 6, ROSA),
}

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

theta = np.linspace(0, 1, 2001)
rng   = np.random.default_rng(2026)

####### 1. Frequência relativa converge (lei dos grandes números)

fig, ax = plt.subplots(figsize=(6, 3.2))
N = 2000
for cor in [AZUL, LARANJA, ROSA]:
    pares = rng.integers(1, 7, N) % 2 == 0
    freq  = np.cumsum(pares) / np.arange(1, N + 1)
    ax.plot(np.arange(1, N + 1), freq, color=cor, lw=1.6)
ax.axhline(0.5, color=BRANCO, ls='--', lw=1)
ax.set_xscale('log'); ax.set_ylim(0, 1)
ax.set_xlabel('Número de lançamentos'); ax.set_ylabel('Frequência de faces pares')
salva(fig, 'fig_frequencia')

####### 2. Três crenças iniciais

fig, ax = plt.subplots(figsize=(6, 3.2))
for nome, (a, b, cor) in CRENCAS.items():
    ax.plot(theta, stats.beta.pdf(theta, a, b), color=cor, lw=2.2, label=nome)
ax.axvline(0.5, color=BRANCO, ls='--', lw=1)
ax.set_xlabel(r'$\theta$ = probabilidade de sair face par'); ax.set_ylabel('Densidade de crença')
ax.legend(loc='upper right')
salva(fig, 'fig_crencas')

####### 3. Atualização: as três crenças convergem

dados = rng.integers(1, 7, 2000) % 2 == 0
etapas = [0, 5, 20, 100, 500, 2000]
fig, axs = plt.subplots(2, 3, figsize=(8, 4.2), sharex=True)
for ax, n in zip(axs.ravel(), etapas):
    k = dados[:n].sum()
    for nome, (a, b, cor) in CRENCAS.items():
        ax.plot(theta, stats.beta.pdf(theta, a + k, b + n - k), color=cor, lw=1.8)
    ax.axvline(0.5, color=BRANCO, ls='--', lw=0.8)
    ax.set_title(f'N = {n},  pares = {k}')
    ax.set_yticks([])
for ax in axs[1]:
    ax.set_xlabel(r'$\theta$')
fig.tight_layout()
salva(fig, 'fig_atualizacao')

####### 4. Com muitos dados a posterior se aproxima de uma gaussiana

n, k = 500, dados[:500].sum()
a, b = 1, 1
fig, ax = plt.subplots(figsize=(6, 3.2))
z = np.linspace(0.38, 0.62, 800)
p = stats.beta.pdf(z, a + k, b + n - k)
m = k / n; s = np.sqrt(m * (1 - m) / n)
ax.fill_between(z, p, color=AZUL, alpha=0.35, label=f'Posterior Beta({a + k},{b + n - k})')
ax.plot(z, stats.norm.pdf(z, m, s), color=LARANJA, lw=2, ls='--',
        label=r'Gaussiana $\mathcal{N}(\hat\theta,\ \hat\theta(1-\hat\theta)/N)$')
ax.set_xlabel(r'$\theta$'); ax.set_yticks([]); ax.legend(loc='upper left', fontsize=9)
salva(fig, 'fig_gaussiana')

####### 5. Largura da crença cai com 1/sqrt(N)

ns = np.unique(np.logspace(0, np.log10(2000), 60).astype(int))
fig, ax = plt.subplots(figsize=(6, 3.2))
for nome, (a, b, cor) in CRENCAS.items():
    dp = [stats.beta.std(a + dados[:n].sum(), b + n - dados[:n].sum()) for n in ns]
    ax.loglog(ns, dp, color=cor, lw=2, label=nome)
ax.loglog(ns, 0.5 / np.sqrt(ns), color=BRANCO, ls='--', lw=1, label=r'$0{,}5/\sqrt{N}$')
ax.set_xlabel('Número de lançamentos N'); ax.set_ylabel('Desvio padrão da crença')
ax.legend(fontsize=9)
salva(fig, 'fig_largura')

####### 6. Peso da crença inicial na média da posterior

fig, ax = plt.subplots(figsize=(6, 3.0))
nn = np.arange(0, 2001)
for nome, (a, b, cor) in CRENCAS.items():
    ax.plot(nn, (a + b) / (a + b + nn), color=cor, lw=2, label=nome)
ax.set_xscale('symlog', linthresh=1); ax.set_ylim(0, 1.02)
ax.set_xlabel('Número de lançamentos N'); ax.set_ylabel(r'Peso da crença $w$')
ax.legend(fontsize=9)
salva(fig, 'fig_peso')

####### 7. Regra de Cromwell: crença fechada não aprende

def posterior_grade(prior, k, n):
    log_v = k * np.log(np.clip(theta, 1e-300, 1)) + (n - k) * np.log(np.clip(1 - theta, 1e-300, 1))
    post  = prior * np.exp(log_v - log_v.max())
    return post / np.trapezoid(post, theta)

prior_aberta  = np.ones_like(theta)
prior_fechada = ((theta >= 0.6) & (theta <= 0.9)).astype(float)
fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), sharey=False)
for ax, n in zip(axs, [0, 50, 1000]):
    k = dados[:n].sum()
    pa = posterior_grade(prior_aberta, k, n); pf = posterior_grade(prior_fechada, k, n)
    ax.plot(theta, pa / pa.max(), color=AZUL, lw=2, label='Aberta: uniforme em [0, 1]')
    ax.plot(theta, pf / pf.max(), color=ROSA, lw=2, label='Fechada: uniforme em [0,6; 0,9]')
    ax.axvline(0.5, color=BRANCO, ls='--', lw=0.8)
    ax.set_title(f'N = {n}'); ax.set_yticks([]); ax.set_xlabel(r'$\theta$')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=9, loc='upper center', ncol=2)
fig.tight_layout(rect=[0, 0, 1, 0.86])
salva(fig, 'fig_cromwell')

####### 9. Os dados de Weldon (1894)

w = pd.read_csv(os.path.join(PASTA, '..', '..', '..', '..', 'dados', 'weldon_dados.csv'))
n_w = 12 * w['frequencia'].sum()
k_w = (w['sucessos'] * w['frequencia']).sum()
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
esperado = stats.binom.pmf(w['sucessos'], 12, 1 / 3) * w['frequencia'].sum()
axs[0].bar(w['sucessos'] - 0.2, w['frequencia'], width=0.4, color=AZUL, label='Observado')
axs[0].bar(w['sucessos'] + 0.2, esperado, width=0.4, color=CINZA, label='Dado honesto')
axs[0].set_xticks(range(0, 13, 2)); axs[0].set_xlabel('Dados com 5 ou 6 (de 12)'); axs[0].set_ylabel('Lançamentos'); axs[0].legend(fontsize=9)
z = np.linspace(0.33, 0.345, 800)
axs[1].fill_between(z, stats.beta.pdf(z, 1 + k_w, 1 + n_w - k_w), color=LARANJA, alpha=0.5)
axs[1].axvline(1 / 3, color=BRANCO, ls='--', lw=1)
axs[1].text(1 / 3, axs[1].get_ylim()[1] * 0.9, ' 1/3', fontsize=9)
axs[1].set_xticks([0.330, 0.335, 0.340, 0.345]); axs[1].set_xlabel(r'$\theta$ = P(5 ou 6)'); axs[1].set_yticks([])
fig.tight_layout()
salva(fig, 'fig_weldon')

####### 10. Uma ação como um dado

Z1, Z2 = stats.norm.ppf(2 / 3), stats.norm.ppf(5 / 6)    # limites que tornam as 6 faces equiprováveis

def gera_acao(n=2520, mu=0.0006, omega=5e-6, alfa=0.09, beta=0.89, gl=5, semente=6):
    gerador = np.random.default_rng(semente)
    eps = gerador.standard_t(gl, n) / np.sqrt(gl / (gl - 2))
    s2  = omega / (1 - alfa - beta)
    r   = np.empty(n)
    for t in range(n):
        r[t] = mu + np.sqrt(s2) * eps[t]
        s2   = omega + alfa * (r[t] - mu) ** 2 + beta * s2
    return r

def faces_da_acao(r, sigma):
    a = np.abs(r) / sigma
    nivel = np.where(a < Z1, 0, np.where(a < Z2, 1, 2))      # 0 fraco, 1 médio, 2 forte
    return np.where(r > 0, 2 + 2 * nivel, 1 + 2 * nivel)       # pares: alta, ímpares: queda

r_acao = gera_acao()
preco  = 100 * np.exp(np.cumsum(r_acao))
cal, tst = r_acao[:1260], r_acao[1260:]
sigma_cal = cal.std()
faces = faces_da_acao(tst, sigma_cal)
CORES_FACE = {1: '#ffb3d1', 3: '#ff80b8', 5: ROSA, 2: '#9fd6ff', 4: '#5cbcff', 6: AZUL}

fig, axs = plt.subplots(2, 1, figsize=(7.5, 4), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
dias = np.arange(len(r_acao))
axs[0].plot(dias, preco, color=BRANCO, lw=1)
axs[0].axvspan(0, 1260, color=CINZA, alpha=0.15)
axs[0].text(630, preco.max() * 0.95, 'calibração', ha='center', fontsize=9, color=CINZA)
axs[0].text(1890, preco.max() * 0.95, 'teste: os lançamentos do dado', ha='center', fontsize=9, color=CINZA)
axs[0].set_ylabel('Preço')
axs[1].bar(dias[1260:], tst * 100, color=[CORES_FACE[f] for f in faces], width=1.0)
axs[1].bar(dias[:1260], cal * 100, color=CINZA, width=1.0)
axs[1].set_ylabel('Retorno diário (%)'); axs[1].set_xlabel('Dia útil')
fig.tight_layout()
salva(fig, 'fig_acao_serie')

####### 10b. Os lançamentos no tempo e a crença sendo atualizada

N_MOSTRA = 60
fig, ax = plt.subplots(figsize=(8, 2.3))
for d in range(N_MOSTRA):
    f = faces[d]
    ax.add_patch(plt.Rectangle((d - 0.42, f - 0.42), 0.84, 0.84, color=CORES_FACE[f], lw=0))
    ax.text(d, f, str(f), ha='center', va='center', fontsize=6.5, color=PRETO, fontweight='bold')
ax.plot(range(N_MOSTRA), faces[:N_MOSTRA], color=CINZA, lw=0.5, zorder=0)
ax.axhline(3.5, color=CINZA, lw=0.6, ls=':')
ax.text(N_MOSTRA + 0.5, 5, 'alta\n(pares)', color=AZUL, fontsize=8, va='center')
ax.text(N_MOSTRA + 0.5, 2, 'queda\n(ímpares)', color=ROSA, fontsize=8, va='center')
ax.set_xlim(-1, N_MOSTRA + 4); ax.set_ylim(0.3, 6.7)
ax.set_yticks(range(1, 7)); ax.set_xlabel('Dia útil do período de teste'); ax.set_ylabel('Face')
ax.grid(False)
fig.tight_layout()
salva(fig, 'fig_acao_lancamentos')

####### 10c. Slide inteiro: 120 dias como dados de verdade

PIPS = {1: [(0, 0)], 2: [(-1, 1), (1, -1)], 3: [(-1, 1), (0, 0), (1, -1)],
        4: [(-1, 1), (1, 1), (-1, -1), (1, -1)], 5: [(-1, 1), (1, 1), (0, 0), (-1, -1), (1, -1)],
        6: [(-1, 1), (1, 1), (-1, 0), (1, 0), (-1, -1), (1, -1)]}
from matplotlib.patches import FancyBboxPatch
LIN, COL = 8, 15
fig, ax = plt.subplots(figsize=(10, 6.6))
for d in range(LIN * COL):
    f = faces[d]
    cx, cy = d % COL, -(d // COL)
    cor = AZUL if f % 2 == 0 else ROSA
    ax.add_patch(FancyBboxPatch((cx - 0.4, cy - 0.4), 0.8, 0.8, boxstyle='round,pad=0,rounding_size=0.14',
                                facecolor=cor, edgecolor='none', alpha=0.35 + 0.2 * ((f - 1) // 2)))
    for px, py in PIPS[f]:
        ax.add_patch(plt.Circle((cx + 0.22 * px, cy + 0.22 * py), 0.075, color=BRANCO))
for i in range(LIN):
    ax.text(-0.8, -i, f'{i * COL + 1}', ha='right', va='center', fontsize=8, color=CINZA)
ax.set_xlim(-1.4, COL - 0.4); ax.set_ylim(-LIN + 0.4, 0.6); ax.set_aspect('equal'); ax.axis('off')
fig.tight_layout()
salva(fig, 'fig_acao_dados')
print('Dados 120 dias: altas =', int((faces[:LIN * COL] % 2 == 0).sum()))

alta   = (faces % 2 == 0).astype(int)
n_acum = np.arange(1, len(alta) + 1)
k_acum = np.cumsum(alta)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={'width_ratios': [1.6, 1]})
for nome, (a, b, cor) in CRENCAS.items():
    A, B = a + k_acum, b + n_acum - k_acum
    axs[0].plot(n_acum, A / (A + B), color=cor, lw=1.6, label=nome.split()[0])
    axs[0].fill_between(n_acum, stats.beta.ppf(0.025, A, B), stats.beta.ppf(0.975, A, B), color=cor, alpha=0.15)
axs[0].axhline(0.5, color=BRANCO, ls='--', lw=0.8)
axs[0].set_xscale('log'); axs[0].set_ylim(0.15, 0.85)
axs[0].set_xlabel('Dias observados (escala log)'); axs[0].set_ylabel(r'Crença sobre $\theta$ = P(alta)')
axs[0].legend(fontsize=8, loc='lower right')
n_lan = len(alta)
p_maior = [stats.beta.sf(0.5, 1 + k_acum[n - 1], 1 + n - k_acum[n - 1]) for n in n_acum]
axs[1].plot(n_acum / 252, p_maior, color=AZUL, lw=1.6)
axs[1].axhline(0.5, color=CINZA, ls=':', lw=0.8); axs[1].axhline(0.95, color=VERDE, ls='--', lw=0.8)
axs[1].text(0.1, 0.965, 'certeza de 95%', color=VERDE, fontsize=8)
axs[1].set_ylim(0, 1.05); axs[1].set_xlabel('Anos observados')
axs[1].set_ylabel(r'$P(\theta > 0{,}5 \mid D)$')
fig.tight_layout()
salva(fig, 'fig_acao_crenca')
print('Crença: P(theta>0,5) ao fim de cada ano =', [round(p_maior[252 * i - 1], 2) for i in range(1, 6)])

N_t   = len(faces)
cont  = np.bincount(faces, minlength=7)[1:]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
rotulos = ['1\nqueda\nfraca', '2\nalta\nfraca', '3\nqueda\nmédia', '4\nalta\nmédia', '5\nqueda\nforte', '6\nalta\nforte']
inf_f = stats.beta.ppf(0.025, 1 + cont, 5 + N_t - cont)
sup_f = stats.beta.ppf(0.975, 1 + cont, 5 + N_t - cont)
med_f = (1 + cont) / (6 + N_t)
axs[0].bar(range(1, 7), med_f, color=[CORES_FACE[f] for f in range(1, 7)])
axs[0].errorbar(range(1, 7), med_f, yerr=[med_f - inf_f, sup_f - med_f], fmt='none', ecolor=BRANCO, capsize=3)
axs[0].axhline(1 / 6, color=BRANCO, ls='--', lw=1)
axs[0].set_xticks(range(1, 7)); axs[0].set_xticklabels(rotulos, fontsize=7)
axs[0].set_ylabel('P(face)')
k_alta = (faces % 2 == 0).sum()
zz = np.linspace(0.44, 0.60, 800)
axs[1].fill_between(zz, stats.beta.pdf(zz, 1 + k_alta, 1 + N_t - k_alta), color=AZUL, alpha=0.5)
axs[1].axvline(0.5, color=BRANCO, ls='--', lw=1)
axs[1].set_xlabel(r'$\theta$ = P(alta)'); axs[1].set_yticks([])
fig.tight_layout()
salva(fig, 'fig_acao_faces')

def matriz_transicao(f):
    M = np.zeros((6, 6))
    for de, para in zip(f[:-1], f[1:]):
        M[de - 1, para - 1] += 1
    return M / M.sum(axis=1, keepdims=True)

def matriz_intensidade(f):
    nivel = (f - 1) // 2                                       # 0 fraco, 1 médio, 2 forte
    M = np.zeros((3, 3))
    for de, para in zip(nivel[:-1], nivel[1:]):
        M[de, para] += 1
    return M / M.sum(axis=1, keepdims=True)

embaralhadas = np.random.default_rng(1).permutation(faces)
NOMES = ['fraco', 'médio', 'forte']
fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
for ax, f, tit in [(axs[0], faces, 'Ação: ordem real'), (axs[1], embaralhadas, 'Mesmos dias, embaralhados')]:
    M = matriz_intensidade(f)
    ax.imshow(M, cmap='magma', vmin=0.15, vmax=0.5)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=10,
                    color=PRETO if M[i, j] > 0.38 else BRANCO)
    ax.set_xticks(range(3)); ax.set_xticklabels(NOMES); ax.set_yticks(range(3)); ax.set_yticklabels(NOMES)
    ax.set_xlabel('Movimento de hoje'); ax.set_ylabel('Movimento de ontem'); ax.set_title(tit); ax.grid(False)
fig.tight_layout()
salva(fig, 'fig_acao_memoria')

forte = np.isin(faces, [5, 6])
print('Ação: P(alta) =', k_alta / N_t, ' faces =', cont,
      ' P(forte) =', forte.mean(), ' P(forte | forte ontem) =', forte[1:][forte[:-1]].mean(),
      ' P(theta > 0,5) =', stats.beta.sf(0.5, 1 + k_alta, 1 + N_t - k_alta))

####### 11. O dado muda com o tempo: P(alta) ano a ano

anos = len(r_acao) // 252
fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
for a in range(anos):
    x = r_acao[a * 252:(a + 1) * 252]
    k = (x > 0).sum(); n = len(x)
    lo, hi = stats.beta.ppf([0.025, 0.975], 1 + k, 1 + n - k)
    axs[0].plot([a + 1, a + 1], [lo, hi], color=LARANJA, lw=3)
    axs[0].plot(a + 1, (1 + k) / (2 + n), 'o', color=BRANCO, ms=4)
    axs[1].bar(a + 1, x.std() * np.sqrt(252) * 100, color=ROSA)
k = (r_acao > 0).sum(); n = len(r_acao)
lo, hi = stats.beta.ppf([0.025, 0.975], 1 + k, 1 + n - k)
axs[0].axhspan(lo, hi, color=AZUL, alpha=0.25)
axs[0].axhline(0.5, color=BRANCO, ls='--', lw=1)
axs[0].set_xlabel('Ano'); axs[0].set_ylabel('P(alta): intervalo de 95%'); axs[0].set_xticks(range(1, anos + 1))
axs[1].set_xlabel('Ano'); axs[1].set_ylabel('Volatilidade anual (%)'); axs[1].set_xticks(range(1, anos + 1))
fig.tight_layout()
salva(fig, 'fig_acao_anos')

print('Figuras geradas em', PASTA)
print('Weldon: N =', n_w, ' k =', k_w, ' theta_hat =', k_w / n_w,
      ' P(theta > 1/3) =', stats.beta.sf(1 / 3, 1 + k_w, 1 + n_w - k_w))
