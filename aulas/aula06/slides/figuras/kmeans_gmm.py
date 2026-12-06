####################################################################################################
#  Aula 06 - K-means x GMM: círculos contra elipses (figuras dos slides)
#  Uso: python kmeans_gmm.py   (também chamado ao final de gera_figuras.py)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'
CORES = [AZUL, ROSA, LARANJA, VERDE]
PASTA = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(PASTA, '..', '..', '..', '..', 'dados')

plt.rcParams.update({
    'figure.facecolor': PRETO, 'axes.facecolor': PRETO, 'savefig.facecolor': PRETO,
    'axes.edgecolor': CINZA, 'axes.labelcolor': BRANCO, 'text.color': BRANCO,
    'xtick.color': BRANCO, 'ytick.color': BRANCO, 'axes.grid': False,
    'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'TeX Gyre Heros', 'DejaVu Sans'],
    'font.size': 10, 'axes.titlesize': 10, 'legend.frameon': False,
    'mathtext.fontset': 'cm', 'axes.spines.top': False, 'axes.spines.right': False,
})

def salva(fig, nome):
    fig.savefig(os.path.join(PASTA, nome + '.pdf'), bbox_inches='tight')
    plt.close(fig)

####### Acurácia de um agrupamento: os nomes dos grupos são arbitrários, casamos grupo e classe

def casa(y, grupos):
    t = pd.crosstab(y, grupos)
    lin, col = linear_sum_assignment(-t.values)
    mapa = {t.columns[c]: t.index[l] for l, c in zip(lin, col)}
    return np.array([mapa[g] for g in grupos]), t.values[lin, col].sum() / len(y)

def ajusta(X, K):
    km = KMeans(K, n_init=20, random_state=0).fit(X)
    gm = GaussianMixture(K, n_init=10, random_state=0).fit(X)
    return km, gm

def elipse(ax, m, S, cor, n=2.0):
    w, V = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(m, 2 * n * np.sqrt(w[1]), 2 * n * np.sqrt(w[0]), angle=ang, fill=False, color=cor, lw=2))

def painel(ax, X, y, rotulos, titulo, modelo=None, tipo=None):
    K = len(np.unique(y))
    x0, x1 = X[:, 0].min() - 0.3 * X[:, 0].std(), X[:, 0].max() + 0.3 * X[:, 0].std()
    y0, y1 = X[:, 1].min() - 0.3 * X[:, 1].std(), X[:, 1].max() + 0.3 * X[:, 1].std()
    if modelo is not None:
        gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
        G = np.c_[gx.ravel(), gy.ravel()]
        pred_g = modelo.predict(G)
        # mesma correspondência grupo -> classe usada nos pontos
        reg = np.array([MAPA[p] for p in pred_g]).reshape(gx.shape)
        ax.contourf(gx, gy, reg, levels=np.arange(-0.5, K), colors=CORES[:K], alpha=0.13)
    certo = rotulos == y
    for k in range(K):
        s = (rotulos == k) & certo
        ax.scatter(X[s, 0], X[s, 1], s=6, color=CORES[k], alpha=0.7)
    ax.scatter(X[~certo, 0], X[~certo, 1], s=22, marker='x', color=BRANCO, lw=1)
    if tipo == 'km':
        for c, cen in enumerate(modelo.cluster_centers_):
            membros = X[modelo.labels_ == c]
            raio = np.sqrt(((membros - cen) ** 2).sum(1).mean())
            ax.add_patch(Circle(cen, raio, fill=False, color=CORES[MAPA[c]], lw=2))
            ax.scatter(*cen, marker='+', s=120, color=BRANCO)
    if tipo == 'gm':
        for c in range(K):
            elipse(ax, modelo.means_[c], modelo.covariances_[c], CORES[MAPA[c]])
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_title(titulo)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')

def compara(X, y, nome, rotulos_eixos=None, inverte=False, figsize=(11, 3.6), nomes=None):
    global MAPA
    K = len(np.unique(y))
    km, gm = ajusta(X, K)
    fig, axs = plt.subplots(1, 3, figsize=figsize)
    painel(axs[0], X, y, y, 'A verdade (que o algoritmo não vê)')
    if nomes:
        for k, nm in enumerate(nomes):
            mx, my = X[y == k].mean(0)
            axs[0].text(mx, my, nm, color=BRANCO, fontsize=9, ha='center', va='center', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', fc=PRETO, ec=CORES[k], alpha=0.85))
    acc = {}
    for ax, m, tipo, rot in [(axs[1], km, 'km', 'K-means: círculos'), (axs[2], gm, 'gm', 'GMM: elipses')]:
        grupos = m.predict(X)
        rotulos, a = casa(y, grupos)
        MAPA = dict(zip(grupos, rotulos))
        for g_ in range(K): MAPA.setdefault(g_, g_)
        painel(ax, X, y, rotulos, f'{rot}  (acerto {a:.0%})', m, tipo)
        acc[tipo] = a
    if rotulos_eixos:
        for ax in axs:
            ax.set_xlabel(rotulos_eixos[0]); ax.set_ylabel(rotulos_eixos[1])
            if inverte: ax.invert_xaxis(); ax.invert_yaxis()
    fig.tight_layout()
    salva(fig, nome)
    return acc

####### 1. Grupos alongados (simulados)

rng = np.random.default_rng(2026)
R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
S = R(0.6) @ np.diag([6, 0.25]) @ R(0.6).T
Xs = np.vstack([rng.multivariate_normal(m, S, 200) for m in [[0, 0], [0, 2.2], [0, 4.4]]])
ys = np.repeat([0, 1, 2], 200)
acc_sim = compara(Xs, ys, 'fig_km_gmm_simulado')

####### 2. Vogais reais: heed, head, hod, who'd, todos os falantes, log dos formantes

v = pd.read_csv(os.path.join(DADOS, 'vogais_peterson_barney.csv'))
VOG = ['i', 'E', 'A', 'u']
d = v[v.vogal.isin(VOG)]
Xv = np.log(d[['f2', 'f1']].values.astype(float))
yv = d.vogal.map({c: i for i, c in enumerate(VOG)}).values
acc_vog = compara(Xv, yv, 'fig_km_gmm_vogais', ('log $F_2$', 'log $F_1$'), inverte=True,
                  nomes=['heed', 'head', 'hod', "who'd"])

####### 3. Placar em vários casos

casos = [('simulado: 3 grupos alongados', Xs, ys)]
for vs, nome in [(['i', 'A', 'u'], 'heed, hod, who\'d'), (['i', 'E', 'A', 'u'], 'heed, head, hod, who\'d'),
                 (['i', 'A', 'u', '3'], 'heed, hod, who\'d, heard'), (['i', 'I', 'E', '{'], 'heed, hid, head, had')]:
    dd = v[v.vogal.isin(vs)]
    casos.append((nome, np.log(dd[['f2', 'f1']].values.astype(float)), dd.vogal.values))
casos.append(('homem, mulher, criança ($f_0$, $F_3$)', np.log(v[['f0', 'f3']].values.astype(float)), v.tipo.values))
placar = []
for nome, X, y in casos:
    km, gm = ajusta(X, len(np.unique(y)))
    placar.append((nome, casa(y, km.predict(X))[1], casa(y, gm.predict(X))[1]))
for p in placar: print(f'{p[0]:45s} K-means {p[1]:.3f}   GMM {p[2]:.3f}')
print('figuras:', acc_sim, acc_vog)
