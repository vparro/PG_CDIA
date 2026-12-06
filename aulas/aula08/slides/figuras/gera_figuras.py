####################################################################################################
#  Aula 08 - Apresentação e defesa
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn import metrics

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'
PASTA = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(PASTA, '..', '..', '..', '..', 'dados')
SEMENTE = 2026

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

####### Dados: vinho tinto sem duplicatas (Aula 7); previsões fora da amostra

d = pd.read_csv(os.path.join(DADOS, 'vinho_tinto.csv')).drop_duplicates().reset_index(drop=True)
COLS = list(d.columns[:-1]); X, y = d[COLS], (d['qualidade'] >= 7).astype(int).values
cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)
modelos = {'logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
           'xgboost': xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                        colsample_bytree=0.8, min_child_weight=2, random_state=0)}
P = {k: cross_val_predict(m, X, y, cv=cv, method='predict_proba')[:, 1] for k, m in modelos.items()}
for k, p in P.items():
    print(f'{k:10s} AUC {metrics.roc_auc_score(y, p):.3f}  Brier {metrics.brier_score_loss(y, p):.4f}')
print('Brier de prever sempre a prevalência', round(metrics.brier_score_loss(y, np.full(len(y), y.mean())), 4), ' prevalência', round(y.mean(), 3))

####### 1. Um número sem intervalo: AUC com intervalo bootstrap pareado

rng = np.random.default_rng(SEMENTE); B = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    B.append([metrics.roc_auc_score(y[i], P[k][i]) for k in P])
B = np.array(B); dif = B[:, 1] - B[:, 0]
ic = np.percentile(B, [2.5, 97.5], axis=0)
print('IC AUC', dict(zip(P, ic.T.round(3))), ' diferença xgb - log', np.percentile(dif, [2.5, 50, 97.5]).round(3), ' P(xgb>log)', np.mean(dif > 0))
fig, axs = plt.subplots(1, 2, figsize=(10, 2.6), gridspec_kw={'width_ratios': [1, 1.2]})
for k, (nome, cor) in enumerate(zip(P, [AZUL, ROSA])):
    auc = metrics.roc_auc_score(y, P[nome])
    axs[0].errorbar(auc, k, xerr=[[auc - ic[0, k]], [ic[1, k] - auc]], fmt='o', color=cor, ms=8, capsize=4, lw=2)
    axs[0].text(ic[0, k], k + 0.3, f'{auc:.3f}  [{ic[0, k]:.3f}; {ic[1, k]:.3f}]', va='center', fontsize=9, color=cor)
axs[0].set_yticks([0, 1]); axs[0].set_yticklabels(list(P)); axs[0].set_ylim(-0.6, 1.6); axs[0].set_xlim(0.84, 0.95)
axs[0].set_xlabel('AUC e intervalo de 95%')
axs[1].hist(dif, bins=50, color=CINZA); axs[1].axvline(0, color=BRANCO, ls=':')
axs[1].axvline(np.median(dif), color=VERDE, lw=2)
axs[1].set_xlabel('AUC(xgboost) - AUC(logística)'); axs[1].set_yticks([])
axs[1].set_title(f'xgboost melhor em {np.mean(dif > 0):.0%} das reamostras', fontsize=10)
fig.tight_layout(); salva(fig, 'fig_ic_modelos')

####### 2. Traduzir para o negócio: lucro por limiar (números ilustrativos)

GANHO, CUSTO = 30.0, 20.0         # R$ por vinho bom vendido como premium; R$ por vinho ruim vendido como premium
lim = np.linspace(0.01, 0.95, 189)
fig, ax = plt.subplots(figsize=(9, 2.9))
res_lucro = {}
for nome, cor in zip(P, [AZUL, ROSA]):
    p = P[nome]
    lucro = np.array([GANHO * np.sum((p >= t) & (y == 1)) - CUSTO * np.sum((p >= t) & (y == 0)) for t in lim])
    k = int(np.argmax(lucro)); res_lucro[nome] = (lim[k], lucro[k], lucro[np.argmin(np.abs(lim - 0.5))])
    ax.plot(lim, lucro, color=cor, lw=2, label=nome)
    ax.scatter(lim[k], lucro[k], color=cor, s=60, zorder=5)
ax.set_ylim(-1200, 1900)
ax.axvline(0.5, color=CINZA, ls=':'); ax.text(0.505, -1050, 'limiar 0,5', fontsize=9, color=CINZA)
ax.axvline(GANHO and CUSTO / (GANHO + CUSTO), color=VERDE, ls='--', lw=1)
ax.text(CUSTO / (GANHO + CUSTO) - 0.005, 1700, 'custo/(ganho+custo) = 0,4', fontsize=9, color=VERDE, ha='right')
ax.axhline(0, color=CINZA, lw=0.8)
ax.set_xlabel('limiar: vender como premium se P(bom) ≥ limiar'); ax.set_ylabel('lucro (R$)'); ax.legend(fontsize=9, loc='lower right')
salva(fig, 'fig_lucro_limiar')
tudo = GANHO * y.sum() - CUSTO * (len(y) - y.sum())
print('lucro: (limiar ótimo, lucro ótimo, lucro em 0,5)', {k: (round(a, 3), round(b), round(c)) for k, (a, b, c) in res_lucro.items()},
      ' vender tudo', round(tudo), ' oráculo', GANHO * y.sum())

####### 3. Calibração

fig, axs = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw={'width_ratios': [1, 1]})
bordas = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
for nome, cor in zip(P, [AZUL, ROSA]):
    p = P[nome]; idx = np.digitize(p, bordas[1:-1])
    pm = [p[idx == b].mean() for b in range(len(bordas) - 1) if np.sum(idx == b) >= 10]
    om = [y[idx == b].mean() for b in range(len(bordas) - 1) if np.sum(idx == b) >= 10]
    nn = [np.sum(idx == b) for b in range(len(bordas) - 1) if np.sum(idx == b) >= 10]
    axs[0].plot(pm, om, 'o-', color=cor, lw=2, label=nome)
    print('calibração', nome, list(zip(np.round(pm, 2), np.round(om, 2), nn)))
axs[0].plot([0, 1], [0, 1], color=CINZA, ls=':'); axs[0].set_xlim(0, 1); axs[0].set_ylim(0, 1)
axs[0].set_xlabel('probabilidade prevista'); axs[0].set_ylabel('fração de bons observada'); axs[0].legend(fontsize=9)
axs[1].hist([P['logística'], P['xgboost']], bins=20, color=[AZUL, ROSA], label=list(P)); axs[1].set_yscale('log')
axs[1].set_xlabel('probabilidade prevista'); axs[1].set_ylabel('vinhos (log)')
fig.tight_layout(); salva(fig, 'fig_calibracao')

####### 4. Um gráfico, uma mensagem (antes e depois)

final = modelos['xgboost'].fit(X, y)
sv = shap.TreeExplainer(final).shap_values(X)
imp = pd.Series(np.abs(sv).mean(0), index=COLS)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={'width_ratios': [1, 1.1]})
with plt.style.context('default'):
    pass
ax = axs[0]
ax.set_facecolor('#dddddd'); ax.grid(True, color='white')
ax.bar(range(len(COLS)), imp.values, color=plt.cm.rainbow(np.linspace(0, 1, len(COLS))), edgecolor='k')
ax.set_xticks(range(len(COLS))); ax.set_xticklabels(COLS, rotation=60, fontsize=7, color=BRANCO)
ax.set_title('feature importance (mean |SHAP value|)', fontsize=9, family='monospace'); ax.tick_params(colors=BRANCO)
ordem = imp.sort_values().index
ax = axs[1]
cores = [ROSA if c in ('alcool', 'sulfatos') else '#444444' for c in ordem]
ax.barh(range(len(ordem)), imp[ordem], color=cores)
ax.set_yticks(range(len(ordem))); ax.set_yticklabels([c.replace('_', ' ') for c in ordem], fontsize=9)
for k, c in enumerate(ordem):
    if c in ('alcool', 'sulfatos'): ax.text(imp[c] + 0.02, k, f'{imp[c]:.2f}', va='center', fontsize=9, color=ROSA)
ax.set_title(f'Álcool e sulfatos: {(imp["alcool"] + imp["sulfatos"]) / imp.sum():.0%} do efeito, em 2 de 11 atributos'.replace('%', '%'), fontsize=10, loc='left', color=BRANCO)
ax.set_xlabel('efeito médio na previsão (|SHAP|, log-chance)'); ax.grid(False); ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.tight_layout(); salva(fig, 'fig_um_grafico')
print('importância relativa álcool+sulfatos', round((imp['alcool'] + imp['sulfatos']) / imp.sum(), 3))
