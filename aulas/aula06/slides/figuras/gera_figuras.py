####################################################################################################
#  Aula 06 - Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

####### Paleta da apresentação

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'
CORES10 = ['#1fa2ff', '#ffa31a', '#6cc04a', '#ff5ca8', '#b388ff', '#ffe066', '#4dd0e1', '#ff7043', '#aed581', '#f48fb1']

PASTA = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(PASTA, '..', '..', '..', '..', 'dados')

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

vogais = pd.read_csv(os.path.join(DADOS, 'vogais_peterson_barney.csv'))
f0 = vogais['f0'].values.astype(float)
TIPOS = [('homem', AZUL), ('mulher', ROSA), ('crianca', LARANJA)]
NOME_TIPO = {'homem': 'homens', 'mulher': 'mulheres', 'crianca': 'crianças'}

####### 1. A frequência fundamental: três grupos escondidos?

b = np.arange(80, 360, 6)
fig, axs = plt.subplots(1, 2, figsize=(8.8, 2.8), sharey=True)
axs[0].hist(f0, bins=b, color=CINZA)
axs[0].set_title('O que o algoritmo vê', fontsize=10); axs[0].set_xlabel('$f_0$ (Hz)'); axs[0].set_ylabel('Gravações')
axs[1].hist([f0[vogais['tipo'] == t] for t, _ in TIPOS], bins=b, color=[c for _, c in TIPOS], stacked=True,
            label=[NOME_TIPO[t] for t, _ in TIPOS])
axs[1].set_title('O que está escondido', fontsize=10); axs[1].set_xlabel('$f_0$ (Hz)'); axs[1].legend(fontsize=8)
fig.tight_layout()
salva(fig, 'fig_f0')

####### 2. EM em 1D, passo a passo

def em_1d(x, pi, mu, sd, iteracoes):
    hist = [(pi.copy(), mu.copy(), sd.copy())]
    for _ in range(iteracoes):
        dens = pi * stats.norm.pdf(x[:, None], mu, sd)            # E: n x K
        r = dens / dens.sum(axis=1, keepdims=True)
        Nk = r.sum(axis=0)                                          # M
        pi = Nk / len(x); mu = (r * x[:, None]).sum(0) / Nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / Nk)
        hist.append((pi.copy(), mu.copy(), sd.copy()))
    return hist

hist = em_1d(f0, np.array([1 / 3] * 3), np.array([100.0, 180.0, 300.0]), np.array([40.0] * 3), 200)
g = np.linspace(70, 370, 400)
fig, axs = plt.subplots(1, 4, figsize=(10.5, 2.6), sharey=True)
for ax, it in zip(axs, [0, 1, 5, 200]):
    pi, mu, sd = hist[it]
    ax.hist(f0, bins=b, density=True, color='#333333')
    for k, cor in enumerate([AZUL, ROSA, LARANJA]):
        ax.plot(g, pi[k] * stats.norm.pdf(g, mu[k], sd[k]), color=cor, lw=1.6)
    ax.plot(g, (pi * stats.norm.pdf(g[:, None], mu, sd)).sum(1), color=BRANCO, lw=1, ls='--')
    ax.set_title(f'iteração {it}', fontsize=9); ax.set_xlabel('$f_0$ (Hz)'); ax.set_yticks([])
fig.tight_layout()
salva(fig, 'fig_em_passos')
pi, mu, sd = hist[-1]
print('EM K=3: pi', pi.round(3), ' mu', mu.round(1), ' sd', sd.round(1))
for t, _ in TIPOS:
    x = f0[vogais['tipo'] == t]; print('  real', t, round(np.mean(vogais['tipo'] == t), 3), round(x.mean(), 1), round(x.std(), 1))

####### 3. AIC e BIC: quantos grupos?

Ks = range(1, 7)
mods = [GaussianMixture(k, n_init=5, random_state=0).fit(f0[:, None]) for k in Ks]
aic = [m.aic(f0[:, None]) for m in mods]; bic = [m.bic(f0[:, None]) for m in mods]
print('AIC', np.round(aic, 1), ' BIC', np.round(bic, 1))
fig, axs = plt.subplots(1, 2, figsize=(8.8, 2.8), gridspec_kw={'width_ratios': [1, 1.25]})
axs[0].plot(Ks, aic, 'o-', color=LARANJA, label='AIC'); axs[0].plot(Ks, bic, 'o-', color=AZUL, label='BIC')
axs[0].plot(Ks[int(np.argmin(aic))], min(aic), 'o', color=LARANJA, ms=11, mfc='none')
axs[0].plot(Ks[int(np.argmin(bic))], min(bic), 'o', color=AZUL, ms=11, mfc='none')
axs[0].set_xlabel('Número de componentes $K$'); axs[0].set_ylabel('Critério (menor é melhor)'); axs[0].legend(fontsize=9)
axs[1].hist(f0, bins=b, density=True, color='#333333')
for k, cor, est in [(2, AZUL, '-'), (3, LARANJA, '--')]:
    m = mods[k - 1]
    axs[1].plot(g, np.exp(m.score_samples(g[:, None])), color=cor, lw=2, ls=est, label=f'K = {k}')
axs[1].set_xlabel('$f_0$ (Hz)'); axs[1].set_yticks([]); axs[1].legend(fontsize=9)
fig.tight_layout()
salva(fig, 'fig_aic_bic')

####### 4. GMM como classificador em 1D: uma gaussiana por classe + Bayes

fal = vogais['falante'].unique()
teste_fal = set(np.random.default_rng(2026).choice(fal, int(0.25 * len(fal)), replace=False))
eh_teste = vogais['falante'].isin(teste_fal).values
tr, te = vogais[~eh_teste], vogais[eh_teste]
par = {t: (tr.loc[tr.tipo == t, 'f0'].mean(), tr.loc[tr.tipo == t, 'f0'].std(ddof=0), np.mean(tr.tipo == t)) for t, _ in TIPOS}
fig, axs = plt.subplots(1, 2, figsize=(8.8, 2.8))
dens = np.array([par[t][2] * stats.norm.pdf(g, par[t][0], par[t][1]) for t, _ in TIPOS])
for k, (t, cor) in enumerate(TIPOS):
    axs[0].plot(g, dens[k], color=cor, lw=2, label=NOME_TIPO[t])
    axs[1].plot(g, dens[k] / dens.sum(0), color=cor, lw=2)
axs[0].set_xlabel('$f_0$ (Hz)'); axs[0].set_title(r'$P(c)\, p(f_0 \mid c)$', fontsize=10); axs[0].set_yticks([]); axs[0].legend(fontsize=8)
axs[1].set_xlabel('$f_0$ (Hz)'); axs[1].set_title(r'$P(c \mid f_0)$', fontsize=10); axs[1].set_ylim(0, 1.03)
fig.tight_layout()
salva(fig, 'fig_classificador_1d')
L = np.array([np.log(par[t][2]) + stats.norm.logpdf(te['f0'], par[t][0], par[t][1]) for t, _ in TIPOS])
pred = np.array([t for t, _ in TIPOS])[L.argmax(0)]
print('Classificador f0: acurácia', np.mean(pred == te['tipo'].values))
print(pd.crosstab(te['tipo'], pred))

####### 5. Vogais no plano F1 x F2

ORDEM = ['i', 'I', 'E', '{', 'V', 'A', 'O', 'U', 'u', '3']
PAL = dict(zip(vogais['vogal'], vogais['palavra']))

def elipse(ax, mu, cov, cor, n=2.0, **kw):
    val, vec = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * n * np.sqrt(val[1]), 2 * n * np.sqrt(val[0]), angle=ang, fill=False, color=cor, lw=1.5, **kw))

fig, ax = plt.subplots(figsize=(6.6, 4.2))
for v, cor in zip(ORDEM, CORES10):
    s = vogais[vogais['vogal'] == v]
    ax.scatter(s['f2'], s['f1'], s=3, color=cor, alpha=0.45)
    mu = s[['f2', 'f1']].mean().values; cov = np.cov(s[['f2', 'f1']].values.T)
    elipse(ax, mu, cov, cor, n=1.5)
    ax.text(mu[0], mu[1], PAL[v], color=PRETO, fontsize=8, ha='center', va='center', fontweight='bold', zorder=5,
            bbox=dict(boxstyle='round,pad=0.15', fc=cor, ec='none'))
ax.invert_xaxis(); ax.invert_yaxis()
ax.set_xlabel('$F_2$ (Hz)'); ax.set_ylabel('$F_1$ (Hz)')
fig.tight_layout()
salva(fig, 'fig_vogais')

def classifica_vogais(tr, te, cols):
    ms = {v: GaussianMixture(1, covariance_type='full').fit(np.log(tr.loc[tr.vogal == v, cols].values)) for v in ORDEM}
    L = np.array([ms[v].score_samples(np.log(te[cols].values)) + np.log(np.mean(tr.vogal == v)) for v in ORDEM])
    return np.mean(np.array(ORDEM)[L.argmax(0)] == te['vogal'].values)

for cols in [['f1', 'f2'], ['f0', 'f1', 'f2', 'f3']]:
    print('Vogais', cols, 'separando falantes', classifica_vogais(tr, te, cols))
tr_a, te_a = train_test_split(vogais, test_size=0.25, random_state=2026)
print('Vogais 4 atributos, separação aleatória (mesmo falante nos dois lados)', classifica_vogais(tr_a, te_a, ['f0', 'f1', 'f2', 'f3']))

####### 6. Dígitos: amostra, PCA, reconstrução

dig = pd.read_csv(os.path.join(DADOS, 'digitos_8x8.csv'))
Xd, yd = dig.drop(columns='digito').values.astype(float), dig['digito'].values
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.25, stratify=yd, random_state=2026)

fig, axs = plt.subplots(2, 10, figsize=(8, 1.9))
for c in range(10):
    for lin in range(2):
        axs[lin, c].imshow(Xd_tr[yd_tr == c][lin].reshape(8, 8), cmap='gray', vmin=0, vmax=16)
        axs[lin, c].axis('off')
fig.tight_layout()
salva(fig, 'fig_digitos')

pca = PCA().fit(Xd_tr)
acum = np.cumsum(pca.explained_variance_ratio_)
Z2 = pca.transform(Xd_tr)[:, :2]
fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw={'width_ratios': [1, 1.15]})
axs[0].plot(range(1, 65), acum, color=AZUL, lw=2)
for k in [10, 20, 30]:
    axs[0].plot(k, acum[k - 1], 'o', color=LARANJA); axs[0].text(k + 1.5, acum[k - 1] - 0.06, f'{k}: {acum[k - 1]:.0%}', fontsize=8, color=LARANJA)
axs[0].set_xlabel('Número de componentes'); axs[0].set_ylabel('Variância explicada acumulada'); axs[0].set_ylim(0, 1.02)
for c in range(10):
    axs[1].scatter(Z2[yd_tr == c, 0], Z2[yd_tr == c, 1], s=4, color=CORES10[c], alpha=0.6)
    axs[1].text(*np.median(Z2[yd_tr == c], axis=0), str(c), color=PRETO, fontsize=10, fontweight='bold', ha='center', va='center', zorder=5,
                bbox=dict(boxstyle='circle,pad=0.2', fc=CORES10[c], ec='none'))
axs[1].set_xlabel('PC 1'); axs[1].set_ylabel('PC 2'); axs[1].set_title('64 dimensões vistas em 2', fontsize=10)
fig.tight_layout()
salva(fig, 'fig_pca')
print('Variância explicada 10/20/30/40:', acum[[9, 19, 29, 39]].round(3))

fig, axs = plt.subplots(3, 6, figsize=(6.4, 3.4))
for lin, i in enumerate([0, 5, 11]):
    x = Xd_te[i]
    axs[lin, 0].imshow(x.reshape(8, 8), cmap='gray', vmin=0, vmax=16)
    for j, k in enumerate([2, 5, 10, 20, 40]):
        p = PCA(k).fit(Xd_tr)
        axs[lin, j + 1].imshow(p.inverse_transform(p.transform(x[None]))[0].reshape(8, 8), cmap='gray', vmin=0, vmax=16)
for j, t in enumerate(['original', '2', '5', '10', '20', '40']):
    axs[0, j].set_title(t, fontsize=9)
for a in axs.ravel():
    a.axis('off')
fig.tight_layout()
salva(fig, 'fig_reconstrucao')

####### 7. Classificador GMM nos dígitos: dimensão x componentes

dims, Ks2 = [5, 10, 20, 30, 40], [1, 2, 3, 5]
Acc = np.zeros((len(dims), len(Ks2)))
for i, dm in enumerate(dims):
    p = PCA(dm).fit(Xd_tr); Ztr, Zte = p.transform(Xd_tr), p.transform(Xd_te)
    for j, K in enumerate(Ks2):
        ms = [GaussianMixture(K, covariance_type='full', random_state=0, reg_covar=1e-3).fit(Ztr[yd_tr == c]) for c in range(10)]
        Lg = np.array([m.score_samples(Zte) + np.log(np.mean(yd_tr == c)) for c, m in enumerate(ms)])
        Acc[i, j] = np.mean(Lg.argmax(0) == yd_te)
print('Acurácias (dim x K):'); print(pd.DataFrame(Acc, index=dims, columns=Ks2).round(3))
n_por_classe = np.bincount(yd_tr).min()
fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.0), gridspec_kw={'width_ratios': [1, 1.1]})
im = axs[0].imshow(Acc, cmap='viridis', vmin=0.6, vmax=1, aspect='auto')
for i in range(len(dims)):
    for j in range(len(Ks2)):
        axs[0].text(j, i, f'{Acc[i, j]:.2f}', ha='center', va='center', fontsize=9, color=PRETO if Acc[i, j] > 0.85 else BRANCO)
axs[0].set_xticks(range(len(Ks2))); axs[0].set_xticklabels(Ks2); axs[0].set_yticks(range(len(dims))); axs[0].set_yticklabels(dims)
axs[0].set_xlabel('Componentes por dígito $K$'); axs[0].set_ylabel('Dimensões (PCA)'); axs[0].grid(False)
axs[0].set_title('Acurácia no teste', fontsize=10)
dd = np.arange(1, 65)
for K, cor in [(1, AZUL), (3, LARANJA), (5, ROSA)]:
    axs[1].plot(dd, K - 1 + K * dd + K * dd * (dd + 1) / 2, color=cor, lw=2, label=f'K = {K}')
axs[1].axhline(n_por_classe, color=BRANCO, ls='--', lw=1)
axs[1].text(2, n_por_classe * 1.3, f'exemplos por dígito: ~{n_por_classe}', fontsize=8)
axs[1].set_yscale('log'); axs[1].set_xlabel('Dimensão $d$'); axs[1].set_ylabel('Parâmetros por dígito'); axs[1].legend(fontsize=8)
fig.tight_layout()
salva(fig, 'fig_dimensao')

####### 8. O modelo gerativo imagina dígitos

p20 = PCA(20).fit(Xd_tr); Z20 = p20.transform(Xd_tr)
fig, axs = plt.subplots(3, 10, figsize=(8, 2.7))
for c in range(10):
    m = GaussianMixture(2, covariance_type='full', random_state=0, reg_covar=1e-3).fit(Z20[yd_tr == c])
    amostras = p20.inverse_transform(m.sample(3)[0])
    for lin in range(3):
        axs[lin, c].imshow(np.clip(amostras[lin], 0, 16).reshape(8, 8), cmap='gray', vmin=0, vmax=16); axs[lin, c].axis('off')
fig.tight_layout()
salva(fig, 'fig_gerados')

####### 9. BIC escolhe K por dígito (dimensão 20)

bic_k = {}
for c in range(10):
    bics = [GaussianMixture(K, covariance_type='full', random_state=0, reg_covar=1e-3).fit(Z20[yd_tr == c]).bic(Z20[yd_tr == c]) for K in range(1, 5)]
    bic_k[c] = int(np.argmin(bics)) + 1
print('K escolhido pelo BIC por dígito (d=20):', bic_k)
print('Figuras geradas em', PASTA)

####### EM à mão (8 vozes): figuras em em8.py
exec(open(os.path.join(PASTA, 'em8.py')).read())

####### K-means x GMM: figuras em kmeans_gmm.py
exec(open(os.path.join(PASTA, 'kmeans_gmm.py')).read())
