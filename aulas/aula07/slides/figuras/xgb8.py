####################################################################################################
#  Aula 07 - XGBoost à mão: 8 vinhos, 1 atributo, árvores de 1 corte (figuras dos slides)
#  Uso: python xgb8.py   (também chamado ao final de gera_figuras.py)
####################################################################################################

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb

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

####### Dados e hiperparâmetros

x = np.array([9.4, 9.8, 10.2, 10.5, 11.0, 11.6, 12.2, 12.8])
y = np.array([0, 0, 0, 1, 0, 0, 1, 1.0])
LAM, ETA = 1.0, 0.5
cortes = (x[:-1] + x[1:]) / 2
sig = lambda z: 1 / (1 + np.exp(-z))
cor_y = [ROSA if v else AZUL for v in y]

def rodada(F):
    p = sig(F); g = p - y; h = p * (1 - p); G, H = g.sum(), h.sum()
    tab = []
    for k in range(1, 8):
        GL, HL = g[:k].sum(), h[:k].sum(); GR, HR = G - GL, H - HL
        tab.append((cortes[k - 1], GL, HL, GR, HR, 0.5 * (GL ** 2 / (HL + LAM) + GR ** 2 / (HR + LAM) - G ** 2 / (H + LAM))))
    k = int(np.argmax([t[-1] for t in tab])) + 1
    wL, wR = -g[:k].sum() / (h[:k].sum() + LAM), -g[k:].sum() / (h[k:].sum() + LAM)
    return dict(p=p, g=g, h=h, tab=tab, k=k, wL=wL, wR=wR, F_novo=F + ETA * np.where(np.arange(8) < k, wL, wR))

ll = lambda F: -(y * np.log(sig(F)) + (1 - y) * np.log(1 - sig(F))).mean()
F = np.zeros(8); R = []
for t in range(3):
    r = rodada(F); R.append(r); F = r['F_novo']

####### Imprime os números dos slides

F0 = np.zeros(8)
for t, r in enumerate(R, 1):
    print(f'=== árvore {t}  log-loss antes {ll(F0):.3f}')
    print('  p', r['p'].round(3), '\n  g', r['g'].round(3), '\n  h', r['h'].round(3), '  G', r['g'].sum().round(3), ' H', r['h'].sum().round(3))
    for c, GL, HL, GR, HR, ga in r['tab']:
        print(f'  corte {c:.2f}: GL {GL:+.3f} HL {HL:.3f} | GR {GR:+.3f} HR {HR:.3f} | ganho {ga:+.3f}')
    print(f"  melhor {cortes[r['k'] - 1]:.2f}  wL {r['wL']:.3f}  wR {r['wR']:.3f}  F {r['F_novo'].round(3)}  p {sig(r['F_novo']).round(3)}  log-loss {ll(r['F_novo']):.3f}")
    F0 = r['F_novo']

lib = xgb.XGBClassifier(n_estimators=3, max_depth=1, learning_rate=ETA, reg_lambda=LAM, min_child_weight=0,
                        tree_method='exact', base_score=0.5).fit(x[:, None], y)
print('xgboost margens', lib.predict(x[:, None], output_margin=True).round(4), ' nossas', F.round(4))
print(lib.get_booster().trees_to_dataframe()[['Tree', 'Split', 'Gain']].dropna())

####### 1. Os dados

fig, ax = plt.subplots(figsize=(9, 1.8))
ax.scatter(x, np.zeros(8), s=160, color=cor_y, edgecolor=BRANCO, zorder=5)
for xi, yi in zip(x, y):
    ax.text(xi, 0.45, f'{xi:.1f}', ha='center', fontsize=10)
    ax.text(xi, -0.6, 'bom' if yi else 'ruim', ha='center', fontsize=9, color=ROSA if yi else AZUL)
ax.set_xlim(9.1, 13.1); ax.set_ylim(-1, 0.9); ax.set_yticks([]); ax.set_xlabel('álcool (%)')
ax.grid(False); ax.spines['left'].set_visible(False)
salva(fig, 'fig_xgb8_dados')

####### 2. Gradientes e hessianas de uma rodada

def fig_gh(r, nome):
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.6))
    axs[0].bar(range(8), r['g'], color=cor_y); axs[0].axhline(0, color=CINZA, lw=0.8)
    axs[0].set_title('$g_i = p_i - y_i$', fontsize=11); axs[0].set_ylim(-0.75, 0.75)
    axs[1].bar(range(8), r['h'], color=CINZA); axs[1].set_title('$h_i = p_i(1 - p_i)$', fontsize=11); axs[1].set_ylim(0, 0.3)
    for ax in axs:
        ax.set_xticks(range(8)); ax.set_xticklabels([f'{v:.1f}' for v in x], fontsize=8); ax.set_xlabel('álcool (%)')
    for k, v in enumerate(r['g']):
        axs[0].text(k, v + (0.05 if v > 0 else -0.05), f'{v:+.2f}', ha='center', va='bottom' if v > 0 else 'top', fontsize=8)
    fig.tight_layout(); salva(fig, nome)

fig_gh(R[0], 'fig_xgb8_gh1')
fig_gh(R[1], 'fig_xgb8_gh2')

####### 3. Ganho de cada corte, nas três rodadas

fig, ax = plt.subplots(figsize=(9, 2.8))
for t, (r, cor) in enumerate(zip(R, [AZUL, LARANJA, VERDE]), 1):
    ga = [tt[-1] for tt in r['tab']]
    ax.plot(cortes, ga, 'o-', color=cor, lw=2, label=f'árvore {t}')
    ax.scatter(cortes[r['k'] - 1], ga[r['k'] - 1], s=180, facecolor='none', edgecolor=cor, lw=2)
for xi, yi in zip(x, y): ax.axvline(xi, color=ROSA if yi else AZUL, alpha=0.25, lw=4)
ax.set_xlabel('ponto de corte no álcool (%)'); ax.set_ylabel('ganho'); ax.legend(fontsize=9, loc='upper left')
salva(fig, 'fig_xgb8_ganhos')

####### 4. O modelo depois de cada árvore

fig, axs = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
gx = np.linspace(9.1, 13.1, 801)
Fg = np.zeros_like(gx)
for t, ax in enumerate(axs):
    r = R[t]; c = cortes[r['k'] - 1]
    Fg = Fg + ETA * np.where(gx < c, r['wL'], r['wR'])
    ax.plot(gx, sig(Fg), color=LARANJA, lw=2.5)
    ax.scatter(x, y, s=60, color=cor_y, edgecolor=BRANCO, zorder=5)
    ax.axvline(c, color=VERDE, ls='--', lw=1.2)
    ax.axhline(0.5, color=CINZA, ls=':', lw=0.8)
    ax.set_title(f'depois da árvore {t + 1} (log-loss {ll(r["F_novo"]):.3f})', fontsize=10)
    ax.set_xlabel('álcool (%)'); ax.set_ylim(-0.08, 1.08)
axs[0].set_ylabel('P(bom)')
fig.tight_layout(); salva(fig, 'fig_xgb8_modelo')

####### 5. Muitas árvores: o modelo começa a decorar

Ts = np.unique(np.round(np.geomspace(1, 300, 40)).astype(int))
P = np.array([xgb.XGBClassifier(n_estimators=T, max_depth=1, learning_rate=ETA, reg_lambda=LAM, min_child_weight=0,
                                tree_method='exact', base_score=0.5).fit(x[:, None], y).predict_proba(x[:, None])[:, 1] for T in Ts])
fig, axs = plt.subplots(1, 2, figsize=(10.5, 2.9), gridspec_kw={'width_ratios': [1.6, 1]})
for k in range(8):
    destaque = x[k] == 10.5
    axs[0].plot(Ts, P[:, k], color=LARANJA if destaque else (ROSA if y[k] else AZUL), lw=2.5 if destaque else 1.2,
                alpha=1 if destaque else 0.7)
axs[0].text(Ts[-1] * 1.05, P[-1, 3], 'o bom de\n10,5%', color=LARANJA, fontsize=9, va='center')
axs[0].set_xscale('log'); axs[0].set_xlabel('número de árvores'); axs[0].set_ylabel('P(bom) no treino')
LL = [-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean() for p in P]
axs[1].plot(Ts, LL, color=VERDE, lw=2); axs[1].set_xscale('log'); axs[1].set_xlabel('número de árvores'); axs[1].set_title('log-loss no treino', fontsize=10)
fig.tight_layout(); salva(fig, 'fig_xgb8_muitas')
for T in (3, 10, 50, 200):
    j = int(np.where(Ts == T)[0][0]) if T in Ts else None
    if j is not None: print(T, 'árvores: P', P[j].round(2), ' log-loss', round(LL[j], 3))
