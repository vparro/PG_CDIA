####################################################################################################
#  Aula 04 - Florestas: bootstrap, votação e a sabedoria das multidões
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn import metrics

####### Paleta da apresentação

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'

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

rng = np.random.default_rng(2026)

####### 1. Condorcet: maioria de n votantes independentes

def p_maioria(n, p):
    k = np.arange(n // 2 + 1, n + 1)
    return stats.binom.pmf(k, n, p).sum()

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ns = np.arange(1, 102, 2)
for p, cor in [(0.70, VERDE), (0.60, AZUL), (0.55, LARANJA), (0.45, ROSA)]:
    ax.plot(ns, [p_maioria(n, p) for n in ns], color=cor, lw=2, label=f'p = {p:.2f}')
ax.axhline(0.5, color=CINZA, ls=':', lw=1)
ax.set_xlabel('Número de votantes $n$ (ímpar)'); ax.set_ylabel('P(maioria acerta)'); ax.set_ylim(0, 1.02)
ax.legend(fontsize=9, loc='center right')
fig.tight_layout()
salva(fig, 'fig_condorcet')
print('Condorcet: n=11 p=0.6 ->', p_maioria(11, 0.6), '  n=101 p=0.6 ->', p_maioria(101, 0.6), '  n=11 p=0.45 ->', p_maioria(11, 0.45))

####### 2. Votantes correlacionados: simulação

def simula_correlacionados(n, p, rho, reps=20000):
    # cada votante acerta se Z_i < z_p, com Z_i = sqrt(rho) C + sqrt(1-rho) E_i  (correlação rho entre os Z)
    zp = stats.norm.ppf(p)
    C = rng.standard_normal((reps, 1))
    E = rng.standard_normal((reps, n))
    acertos = (np.sqrt(rho) * C + np.sqrt(1 - rho) * E) < zp
    return np.mean(acertos.sum(axis=1) > n / 2)

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ns2 = [1, 3, 5, 11, 21, 51, 101]
for rho, cor in [(0.0, AZUL), (0.2, VERDE), (0.5, LARANJA), (0.9, ROSA)]:
    ax.plot(ns2, [simula_correlacionados(n, 0.6, rho) for n in ns2], 'o-', color=cor, lw=1.8, ms=4, label=fr'$\rho$ = {rho}')
ax.set_xscale('log'); ax.set_xlabel('Número de votantes $n$'); ax.set_ylabel('P(maioria acerta)')
ax.set_ylim(0.5, 1.02); ax.legend(fontsize=9, title='p = 0,60', title_fontsize=9)
fig.tight_layout()
salva(fig, 'fig_correlacao')

####### 3. Bootstrap: quantos exemplos distintos?

fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw={'width_ratios': [1.25, 1]})
n_demo = 20
amostra = np.sort(rng.integers(0, n_demo, n_demo))
cont = np.bincount(amostra, minlength=n_demo)
axs[0].bar(range(1, n_demo + 1), cont, color=[AZUL if c > 0 else ROSA for c in cont])
for i, c in enumerate(cont):
    if c == 0:
        axs[0].text(i + 1, 0.1, 'OOB', rotation=90, ha='center', va='bottom', fontsize=7, color=ROSA)
axs[0].set_xticks(range(1, n_demo + 1)); axs[0].tick_params(axis='x', labelsize=7)
axs[0].set_xlabel('Exemplo original'); axs[0].set_ylabel('Vezes sorteado')
axs[0].set_title(f'Uma reamostragem de {n_demo}: {np.sum(cont > 0)} distintos, {np.sum(cont == 0)} de fora', fontsize=9)
nn = np.unique(np.geomspace(1, 1000, 60).astype(int))
axs[1].plot(nn, 1 - (1 - 1 / nn) ** nn, color=AZUL, lw=2)
axs[1].axhline(1 - np.exp(-1), color=VERDE, ls='--', lw=1)
axs[1].text(1.5, 1 - np.exp(-1) + 0.03, r'$1 - 1/e \approx 0{,}632$', color=VERDE, fontsize=9)
axs[1].set_xscale('log'); axs[1].set_ylim(0.5, 1.02)
axs[1].set_xlabel('Tamanho $n$'); axs[1].set_ylabel('Fração de distintos')
fig.tight_layout()
salva(fig, 'fig_bootstrap')

####### 4. Pima: dados e zeros que são faltantes

pima = pd.read_csv(os.path.join(DADOS, 'diabetes_pima.csv'))
zeros = (pima[['Glicose', 'PressaoArterial', 'DobraCutanea', 'Insulina', 'IMC']] == 0).mean().sort_values()
fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.8), gridspec_kw={'width_ratios': [1, 1.1]})
axs[0].barh(range(len(zeros)), zeros.values, color=[LARANJA if v > 0.1 else CINZA for v in zeros.values])
axs[0].set_yticks(range(len(zeros))); axs[0].set_yticklabels(['Glicose', 'IMC', 'Pressão arterial', 'Dobra cutânea', 'Insulina'][::1] if False else zeros.index, fontsize=9)
for i, v in enumerate(zeros.values):
    axs[0].text(v + 0.01, i, f'{v:.0%}', va='center', fontsize=9)
axs[0].set_xlabel('Fração de valores iguais a zero'); axs[0].set_xlim(0, 0.6)
axs[1].hist(pima['PressaoArterial'], bins=40, color=AZUL)
axs[1].annotate('35 pacientes\ncom pressão 0', (2, 35), (20, 70), color=LARANJA, fontsize=9, arrowprops=dict(arrowstyle='->', color=LARANJA))
axs[1].set_xlabel('Pressão arterial diastólica (mm Hg)'); axs[1].set_ylabel('Pacientes')
fig.tight_layout()
salva(fig, 'fig_zeros')

####### 5. Bagging à mão e floresta aleatória

X = pima.drop(columns='Diag')
y = pima['Diag'].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=2026)

####### zeros impossíveis viram faltantes, imputados com a mediana do treino

FALTANTES = ['Glicose', 'PressaoArterial', 'DobraCutanea', 'Insulina', 'IMC']
X_tr, X_te = X_tr.copy(), X_te.copy()
X_tr[FALTANTES] = X_tr[FALTANTES].replace(0, np.nan)
X_te[FALTANTES] = X_te[FALTANTES].replace(0, np.nan)
mediana = X_tr.median()
X_tr, X_te = X_tr.fillna(mediana).values, X_te.fillna(mediana).values

def floresta(X, y, B, max_features, semente):
    g = np.random.default_rng(semente)
    arvores, oob = [], []
    for b in range(B):
        i = g.integers(0, len(X), len(X))
        arv = DecisionTreeClassifier(max_features=max_features, random_state=int(g.integers(1e9))).fit(X[i], y[i])
        arvores.append(arv); oob.append(np.setdiff1d(np.arange(len(X)), i))
    return arvores, oob

B = 300
arv_bag, oob_bag = floresta(X_tr, y_tr, B, None, 1)
arv_rf,  oob_rf  = floresta(X_tr, y_tr, B, 'sqrt', 2)
P_bag = np.array([a.predict_proba(X_te)[:, 1] for a in arv_bag])
P_rf  = np.array([a.predict_proba(X_te)[:, 1] for a in arv_rf])
acc_bag = [np.mean((P_bag[:b].mean(0) > 0.5) == y_te) for b in range(1, B + 1)]
acc_rf  = [np.mean((P_rf[:b].mean(0) > 0.5) == y_te) for b in range(1, B + 1)]
acc_uma = np.array([np.mean((P_bag[b] > 0.5) == y_te) for b in range(B)])

####### OOB do bagging: cada exemplo do treino é avaliado só pelas árvores que não o viram

def erro_oob(arvores, oob, X, y):
    soma, n = np.zeros(len(X)), np.zeros(len(X))
    for a, o in zip(arvores, oob):
        soma[o] += a.predict_proba(X[o])[:, 1]; n[o] += 1
    ok = n > 0
    return np.mean(((soma[ok] / n[ok]) > 0.5) == y[ok])

print('OOB bagging', erro_oob(arv_bag, oob_bag, X_tr, y_tr), ' OOB RF', erro_oob(arv_rf, oob_rf, X_tr, y_tr))

fig, ax = plt.subplots(figsize=(6.6, 3.0))
bb = np.arange(1, B + 1)
ax.axhspan(np.percentile(acc_uma, 5), np.percentile(acc_uma, 95), color=CINZA, alpha=0.25)
ax.axhline(acc_uma.mean(), color=CINZA, lw=1)
ax.text(B * 0.6, acc_uma.mean() - 0.012, 'uma árvore funda (média e 90% delas)', color=CINZA, fontsize=8)
ax.plot(bb, acc_bag, color=LARANJA, lw=1.6, label='bagging')
ax.plot(bb, acc_rf, color=VERDE, lw=1.6, label='floresta aleatória')
ax.set_xscale('log'); ax.set_xlabel('Número de árvores $B$'); ax.set_ylabel('Acurácia no teste'); ax.legend(fontsize=9, loc='lower right')
fig.tight_layout()
salva(fig, 'fig_numero_arvores')
print('Uma árvore média', acc_uma.mean(), ' bagging 300', acc_bag[-1], ' RF 300', acc_rf[-1], ' linha de base', 1 - y_te.mean())

####### 6. Correlação entre árvores: bagging vs. floresta aleatória

def corr_media(P):
    C = np.corrcoef(P)
    return C[np.triu_indices_from(C, 1)].mean()
rho_bag, rho_rf = corr_media(P_bag), corr_media(P_rf)
var_uma_bag, var_uma_rf = P_bag.var(axis=1).mean(), P_rf.var(axis=1).mean()
print('Correlação média entre árvores: bagging', rho_bag, ' RF', rho_rf)

fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.9))
i, j = 0, 1
jit = lambda v: v + rng.normal(0, 0.03, len(v))
for ax, P, nome, cor, rho in [(axs[0], P_bag, 'bagging', LARANJA, rho_bag), (axs[1], P_rf, 'floresta aleatória', VERDE, rho_rf)]:
    C = np.corrcoef(P)[np.triu_indices(B, 1)]
    ax.hist(C, bins=np.linspace(-0.2, 1, 49), color=cor)
    ax.axvline(rho, color=BRANCO, ls='--', lw=1)
    ax.set_title(fr'{nome}: $\bar\rho$ = {rho:.2f}', fontsize=10)
    ax.set_xlabel('Correlação entre duas árvores')
axs[0].set_ylabel('Pares de árvores')
fig.tight_layout()
salva(fig, 'fig_correlacao_arvores')

####### 7. ROC: uma árvore rasa, uma árvore funda e a floresta

rasa = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
fig, ax = plt.subplots(figsize=(4.4, 3.6))
for nome, s, cor in [('Árvore (prof. 3)', rasa.predict_proba(X_te)[:, 1], LARANJA),
                     ('Árvore funda', P_rf[0] if False else DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1], ROSA),
                     ('Floresta (300 árvores)', P_rf.mean(0), VERDE)]:
    f, t, _ = metrics.roc_curve(y_te, s)
    ax.plot(f, t, color=cor, lw=2, label=f'{nome}: {metrics.roc_auc_score(y_te, s):.3f}')
    print('AUC', nome, metrics.roc_auc_score(y_te, s))
ax.plot([0, 1], [0, 1], ':', color=CINZA)
ax.set_xlabel('Taxa de falsos positivos'); ax.set_ylabel('Taxa de verdadeiros positivos'); ax.legend(fontsize=7.5, loc='lower right')
fig.tight_layout()
salva(fig, 'fig_roc_floresta')

####### 8. Importância: impureza vs. permutação (com uma coluna de ruído)

Xr_tr = np.c_[X_tr, rng.normal(size=len(X_tr))]
Xr_te = np.c_[X_te, rng.normal(size=len(X_te))]
nomes = list(X.columns) + ['Ruído']
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xr_tr, y_tr)
imp = pd.Series(rf.feature_importances_, nomes)
perm = pd.Series(permutation_importance(rf, Xr_te, y_te, n_repeats=30, random_state=0, scoring='roc_auc').importances_mean, nomes)
ordem = perm.sort_values().index
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
axs[0].barh(range(len(ordem)), imp[ordem], color=[ROSA if n == 'Ruído' else AZUL for n in ordem])
axs[0].set_title('Impureza (no treino)', fontsize=10)
axs[1].barh(range(len(ordem)), perm[ordem], color=[ROSA if n == 'Ruído' else VERDE for n in ordem])
axs[1].set_title('Permutação (queda da AUC no teste)', fontsize=10)
axs[0].set_yticks(range(len(ordem))); axs[0].set_yticklabels(ordem, fontsize=8)
fig.tight_layout()
salva(fig, 'fig_importancia')
print('Importância ruído: impureza', imp['Ruído'], 'rank', list(imp.sort_values(ascending=False).index).index('Ruído') + 1,
      ' permutação', perm['Ruído'])
print('Figuras geradas em', PASTA)

####### 9. Bootstrap também mede incerteza: intervalo para a acurácia no teste

acertos_rf  = ((P_rf.mean(0) > 0.5) == y_te).astype(float)
acertos_uma = ((rasa.predict_proba(X_te)[:, 1] > 0.5) == y_te).astype(float)
g = np.random.default_rng(7)
boot = np.array([[acertos_rf[i].mean(), acertos_uma[i].mean()] for i in (g.integers(0, len(y_te), len(y_te)) for _ in range(5000))])
print('IC 95% acurácia RF', np.percentile(boot[:, 0], [2.5, 97.5]), ' árvore prof 3', np.percentile(boot[:, 1], [2.5, 97.5]),
      ' P(RF > árvore)', np.mean(boot[:, 0] > boot[:, 1]), ' acc árvore 3', acertos_uma.mean())


####### a mesma pergunta para a AUC

s_rf, s_rasa = P_rf.mean(0), rasa.predict_proba(X_te)[:, 1]
auc_boot = []
for _ in range(2000):
    i = g.integers(0, len(y_te), len(y_te))
    if y_te[i].min() == y_te[i].max():
        continue
    auc_boot.append([metrics.roc_auc_score(y_te[i], s_rf[i]), metrics.roc_auc_score(y_te[i], s_rasa[i])])
auc_boot = np.array(auc_boot)
print('IC AUC RF', np.percentile(auc_boot[:, 0], [2.5, 97.5]), ' árvore', np.percentile(auc_boot[:, 1], [2.5, 97.5]),
      ' P(AUC RF > árvore)', np.mean(auc_boot[:, 0] > auc_boot[:, 1]))

fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.7))
for ax, D, b, tit in [(axs[0], boot, np.linspace(0.6, 0.82, 40), 'Acurácia (limiar 0,5)'),
                      (axs[1], auc_boot, np.linspace(0.58, 0.88, 40), 'AUC')]:
    ax.hist(D[:, 1], bins=b, color=LARANJA, alpha=0.7, label='árvore (prof. 3)')
    ax.hist(D[:, 0], bins=b, color=VERDE, alpha=0.7, label='floresta')
    ax.set_title(f'{tit}: floresta melhor em {np.mean(D[:, 0] > D[:, 1]):.0%}', fontsize=10)
axs[0].axvline(1 - y_te.mean(), color=BRANCO, ls=':', lw=1)
axs[0].set_ylabel('Reamostragens do teste'); axs[0].legend(fontsize=8, loc='upper left')
fig.tight_layout()
salva(fig, 'fig_bootstrap_incerteza')
