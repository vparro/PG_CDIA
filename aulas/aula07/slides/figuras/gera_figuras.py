####################################################################################################
#  Aula 07 - Boosting: XGBoost e SHAP
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os, itertools, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance

####### Paleta da apresentação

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

####### Dados: vinho tinto, "bom" = nota >= 7

vinho = pd.read_csv(os.path.join(DADOS, 'vinho_tinto.csv'))
COLS = list(vinho.columns[:-1])
print('linhas', len(vinho), ' duplicadas', vinho.duplicated().sum())

####### 1. Boosting em 1D: cada árvore aprende o resíduo (exemplo didático)

rng = np.random.default_rng(SEMENTE)
x = np.sort(rng.uniform(0, 10, 120)); yv = np.sin(x) + 0.3 * x + rng.normal(0, 0.25, len(x))
g = np.linspace(0, 10, 500)
F, Fg, eta, hist = np.full(len(x), yv.mean()), np.full(len(g), yv.mean()), 0.3, {}
for t in range(1, 101):
    res = yv - F
    arv = DecisionTreeRegressor(max_depth=2).fit(x[:, None], res)
    if t in (1, 3, 10, 100): hist[t] = (Fg.copy(), res.copy(), arv.predict(g[:, None]))
    F += eta * arv.predict(x[:, None]); Fg += eta * arv.predict(g[:, None])
fig, axs = plt.subplots(2, 4, figsize=(11, 4.2), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
for c, t in enumerate((1, 3, 10, 100)):
    Fa, res, h = hist[t]
    axs[0, c].scatter(x, yv, s=6, color=CINZA); axs[0, c].plot(g, Fa, color=AZUL, lw=2)
    axs[0, c].set_title(f'antes da árvore {t}', fontsize=10)
    axs[1, c].scatter(x, res, s=6, color=LARANJA); axs[1, c].plot(g, h, color=ROSA, lw=2)
    axs[1, c].axhline(0, color=CINZA, lw=0.8); axs[1, c].set_ylim(-2.2, 2.2)
axs[0, 0].set_ylabel('modelo $F_{t-1}$'); axs[1, 0].set_ylabel('resíduo e árvore $f_t$')
fig.tight_layout()
salva(fig, 'fig_boost_1d')

####### 2. Duplicatas: o vazamento escondido no vinho

def modelos():
    return {'logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            'floresta': RandomForestClassifier(300, random_state=0, n_jobs=-1),
            'xgboost padrão': xgb.XGBClassifier(n_jobs=4),
            'xgboost devagar': xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                                 colsample_bytree=0.8, min_child_weight=2, n_jobs=4)}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEMENTE)
res_cv = {}
for nome, d in [('com duplicatas', vinho), ('sem duplicatas', vinho.drop_duplicates())]:
    Xd, yd = d[COLS], (d.qualidade >= 7).astype(int)
    for m, mod in modelos().items():
        res_cv[(nome, m)] = cross_val_score(mod, Xd, yd, cv=cv, scoring='roc_auc')
        print(f'{nome:15s} {m:16s} AUC {res_cv[(nome, m)].mean():.3f} ± {res_cv[(nome, m)].std():.3f}')

Xtr0, Xte0 = train_test_split(vinho[COLS], test_size=0.25, random_state=SEMENTE)
gemeos = np.mean([tuple(r) in set(map(tuple, Xtr0.values)) for r in Xte0.values])
print('fração do teste com gêmeo no treino:', round(gemeos, 3))

nomes = list(modelos())
fig, ax = plt.subplots(figsize=(8.5, 2.9))
pos = np.arange(len(nomes))
for k, (nome, cor) in enumerate([('com duplicatas', CINZA), ('sem duplicatas', AZUL)]):
    med = np.array([res_cv[(nome, m)].mean() for m in nomes]); dp = np.array([res_cv[(nome, m)].std() for m in nomes])
    yy = pos + (-0.15 if k == 0 else 0.15)
    ax.errorbar(med, yy, xerr=dp, fmt='o', color=cor, ms=8, capsize=3, lw=1.5, label=nome)
    for yi, mm, ss in zip(yy, med, dp): ax.text(mm + ss + 0.003, yi, f'{mm:.3f}', va='center', fontsize=9, color=cor)
ax.set_yticks(pos); ax.set_yticklabels(nomes); ax.set_xlim(0.84, 0.96); ax.set_ylim(len(nomes) - 0.5, -0.6)
ax.set_xlabel('AUC (validação cruzada 5 x 5, média e desvio)'); ax.legend(loc='upper right', fontsize=9)
salva(fig, 'fig_duplicatas')

####### A partir daqui: sem duplicatas

d = vinho.drop_duplicates().reset_index(drop=True)
X, y = d[COLS], (d.qualidade >= 7).astype(int)
print('sem duplicatas:', len(d), ' bons:', y.sum(), f'({y.mean():.3f})')
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)
Xa, Xv, ya, yv_ = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=SEMENTE)

####### 3. Curvas de aprendizado e parada antecipada

fig, axs = plt.subplots(1, 2, figsize=(10, 3.0), sharey=True)
for ax, eta_, cor in [(axs[0], 0.3, LARANJA), (axs[1], 0.03, AZUL)]:
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=eta_, max_depth=4, eval_metric='logloss', n_jobs=4)
    m.fit(Xa, ya, eval_set=[(Xa, ya), (Xv, yv_)], verbose=False)
    ev = m.evals_result(); tr_, va_ = ev['validation_0']['logloss'], ev['validation_1']['logloss']
    b = int(np.argmin(va_))
    ax.plot(tr_, color=CINZA, lw=1.5, label='treino'); ax.plot(va_, color=cor, lw=2, label='validação')
    ax.axvline(b, color=BRANCO, ls=':', lw=1); ax.scatter(b, va_[b], color=BRANCO, zorder=5)
    ax.text(b + 10, va_[b] + 0.05, f'melhor: {b + 1} árvores\nlog-loss {va_[b]:.3f}', fontsize=9)
    ax.set_title(f'$\\eta = {eta_}$', fontsize=10); ax.set_xlabel('Número de árvores')
    print(f'eta {eta_}: melhor {b + 1} árvores, val {va_[b]:.3f}, val final {va_[-1]:.3f}, treino final {tr_[-1]:.3f}')
axs[0].set_ylabel('log-loss'); axs[0].legend(fontsize=9); axs[0].set_ylim(0, 0.45)
fig.tight_layout()
salva(fig, 'fig_aprendizado')

####### 4. O modelo final e SHAP

final = xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=2, n_jobs=4, random_state=0).fit(Xtr, ytr)
ex = shap.TreeExplainer(final)
sv = ex.shap_values(Xte); base = float(np.ravel(ex.expected_value)[0])
margem = final.predict(Xte, output_margin=True)
print('SHAP: base', round(base, 3), ' erro máx. da soma', np.abs(base + sv.sum(1) - margem).max())

####### 4a. Cascata para um vinho

p = final.predict_proba(Xte)[:, 1]
i = int(np.argsort(p)[-3])
ordem = np.argsort(-np.abs(sv[i]))[:7]
resto = sv[i].sum() - sv[i][ordem].sum()
itens = [(f'{COLS[j]} = {Xte.iloc[i, j]:g}', sv[i][j]) for j in ordem] + [('outros 4 atributos', resto)]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
acum = base
for k, (rot, val) in enumerate(itens):
    ax.barh(k, val, left=acum, color=ROSA if val > 0 else AZUL, height=0.6)
    ax.text(acum + val + (0.04 if val > 0 else -0.04), k, f'{val:+.2f}', va='center', ha='left' if val > 0 else 'right', fontsize=9)
    acum += val
ax.axvline(base, color=CINZA, ls=':'); ax.axvline(acum, color=BRANCO, ls=':')
ax.set_yticks(range(len(itens))); ax.set_yticklabels([r for r, _ in itens], fontsize=9)
ax.set_xlabel('log-chance de ser bom')
ax.text(base + 0.05, -0.9, f'média dos vinhos: {base:.2f} (P = {1 / (1 + np.exp(-base)):.0%})', ha='left', fontsize=9, color=CINZA)
ax.text(acum, len(itens) + 0.1, f'este vinho: {acum:.2f} (P = {1 / (1 + np.exp(-acum)):.0%})', ha='right', va='top', fontsize=9)
ax.set_ylim(len(itens) + 0.6, -1.4); ax.set_xlim(base - 0.4, max(acum, base + sv[i][sv[i] > 0].sum()) + 0.6)
salva(fig, 'fig_shap_cascata')
print('itens', [(r, round(v_, 2)) for r, v_ in itens]); print('vinho', i, 'nota', d.loc[Xte.index[i], 'qualidade'], 'P', round(p[i], 3), 'margem', round(acum, 3))

####### 4b. Enxame: todos os vinhos de teste

ordem_g = np.argsort(np.abs(sv).mean(0))[::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for k, j in enumerate(ordem_g):
    vals = Xte.iloc[:, j].values; cor = (vals - np.percentile(vals, 5)) / (np.percentile(vals, 95) - np.percentile(vals, 5) + 1e-12)
    jit = np.random.default_rng(k).normal(0, 0.12, len(vals))
    sc = ax.scatter(sv[:, j], k + jit, c=np.clip(cor, 0, 1), cmap='cool', s=6, alpha=0.8)
ax.set_yticks(range(len(COLS))); ax.set_yticklabels([COLS[j] for j in ordem_g], fontsize=9); ax.invert_yaxis()
ax.axvline(0, color=CINZA, lw=0.8); ax.set_xlabel('valor SHAP (log-chance)')
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_ticks([0, 1]); cb.set_ticklabels(['baixo', 'alto']); cb.set_label('valor do atributo')
salva(fig, 'fig_shap_enxame')

####### 4c. Dependência: álcool

ja, js = COLS.index('alcool'), COLS.index('sulfatos')
fig, ax = plt.subplots(figsize=(8, 3.0))
sc = ax.scatter(Xte.iloc[:, ja], sv[:, ja], c=Xte.iloc[:, js], cmap='cool', s=10, vmin=0.4, vmax=1.0)
ax.axhline(0, color=CINZA, lw=0.8); ax.set_xlabel('álcool (%)'); ax.set_ylabel('SHAP do álcool')
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label('sulfatos')
salva(fig, 'fig_shap_alcool')

####### 4d. Três importâncias, três rankings

ganho = pd.Series(final.get_booster().get_score(importance_type='gain')).reindex(COLS).fillna(0)
perm = permutation_importance(final, Xte, yte, scoring='roc_auc', n_repeats=30, random_state=0).importances_mean
imp = pd.DataFrame({'ganho médio': ganho.values, '|SHAP| médio': np.abs(sv).mean(0), 'permutação (AUC)': perm}, index=COLS)
print(imp.round(3).sort_values('|SHAP| médio', ascending=False))
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
ordem_s = imp['|SHAP| médio'].sort_values().index
for ax, c, cor in zip(axs, imp.columns, [CINZA, ROSA, AZUL]):
    ax.barh(range(len(COLS)), imp.loc[ordem_s, c], color=cor)
    rk = imp[c].rank(ascending=False).astype(int)
    for k, nm in enumerate(ordem_s):
        ax.text(imp.loc[nm, c], k, f' {rk[nm]}º', va='center', fontsize=8)
    ax.set_title(c, fontsize=10)
axs[0].set_yticks(range(len(COLS))); axs[0].set_yticklabels(ordem_s, fontsize=9)
fig.tight_layout()
salva(fig, 'fig_importancias')

####### 5. Shapley à mão: 3 atributos, 8 coalizões

C3 = ['alcool', 'sulfatos', 'acidez_volatil']
m3 = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, n_jobs=4, random_state=0).fit(Xtr[C3], ytr)
fundo = Xtr[C3].sample(100, random_state=0).values
x0 = Xte[C3].iloc[i].values
def v(S):
    Z = fundo.copy(); Z[:, list(S)] = x0[list(S)]
    return m3.predict(Z, output_margin=True).mean()
coal = {S: v(S) for r in range(4) for S in itertools.combinations(range(3), r)}
for S, val in coal.items(): print('v', [C3[j] for j in S], round(val, 3))
phi = np.zeros(3)
for j in range(3):
    for S, val in coal.items():
        if j in S: continue
        Sj = tuple(sorted(S + (j,)))
        phi[j] += math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3) * (coal[Sj] - val)
ref = shap.TreeExplainer(m3, data=fundo, feature_perturbation='interventional').shap_values(x0[None, :])[0]
print('x0', dict(zip(C3, x0)), ' phi', phi.round(3), ' shap', np.round(ref, 3), ' soma', round(coal[()] + phi.sum(), 3), round(coal[(0, 1, 2)], 3))

####### XGBoost à mão (8 vinhos): figuras em xgb8.py
exec(open(os.path.join(PASTA, 'xgb8.py')).read())
