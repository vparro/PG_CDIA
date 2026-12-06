####################################################################################################
#  Aula 03 - Entropia, árvores de decisão e curva ROC
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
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

def entropia(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                    # convenção 0 log 0 = 0
    p = p / p.sum()
    return float(abs(-np.sum(p * np.log2(p))))

####### 0. O slide inteiro com os 120 dias do dado da ação vem da Aula 1

import shutil
_origem = os.path.join(PASTA, '..', '..', '..', 'aula01', 'slides', 'figuras', 'fig_acao_dados.pdf')
if os.path.exists(_origem):
    shutil.copy(_origem, os.path.join(PASTA, 'fig_acao_dados.pdf'))

####### 1. Entropia: moeda e dado

fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={'width_ratios': [1.3, 1]})
p = np.linspace(0.0005, 0.9995, 999)
axs[0].plot(p, -p * np.log2(p) - (1 - p) * np.log2(1 - p), color=AZUL, lw=2.2)
for x, nome, cor, dy in [(0.5, 'moeda honesta', BRANCO, 0.06), (1 / 3, 'Weldon: 5 ou 6', LARANJA, -0.16),
                         (0.05, 'quase certo', ROSA, 0.06)]:
    h = entropia([x, 1 - x])
    axs[0].plot(x, h, 'o', color=cor, ms=7)
    axs[0].annotate(f'{nome}\n{h:.2f} bit', (x, h), (x + 0.04, h + dy), color=cor, fontsize=8)
axs[0].set_xlabel('$p$'); axs[0].set_ylabel('$H(p)$  [bits]'); axs[0].set_ylim(0, 1.15)
faces_acao = np.array([266, 260, 179, 217, 165, 173])     # aula 01
casos = {'dado honesto': np.ones(6), 'dado da ação': faces_acao, 'viciado no 6': [1, 1, 1, 1, 1, 15], 'sempre 6': [0, 0, 0, 0, 0, 1]}
hs = [entropia(v) for v in casos.values()]
axs[1].barh(range(4), hs, color=[BRANCO, AZUL, LARANJA, ROSA])
for i, h in enumerate(hs):
    axs[1].text(h + 0.05, i, f'{h:.2f}', va='center', fontsize=9)
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(list(casos.keys()), fontsize=9)
axs[1].invert_yaxis(); axs[1].set_xlim(0, 3.2); axs[1].set_xlabel('$H$  [bits]')
axs[1].axvline(np.log2(6), color=CINZA, ls=':', lw=1)
fig.tight_layout()
salva(fig, 'fig_entropia')
print('Entropia dado da ação:', entropia(faces_acao), ' log2(6)=', np.log2(6))

####### 2. Ganho de informação no jogar tênis

tenis = pd.read_csv(os.path.join(DADOS, 'jogar_tenis.csv'))
def ganho(df, atributo, alvo='Jogar'):
    H0 = entropia(df[alvo].value_counts().values)
    Hc = sum(len(g) / len(df) * entropia(g[alvo].value_counts().values) for _, g in df.groupby(atributo))
    return H0 - Hc
atrib = ['Tempo', 'Umidade', 'Vento', 'Temperatura']
gs = [ganho(tenis, a) for a in atrib]
print('Ganhos:', dict(zip(atrib, np.round(gs, 3))), ' H0 =', entropia([9, 5]))
fig, ax = plt.subplots(figsize=(5.2, 2.4))
ax.barh(range(4), gs, color=[VERDE, CINZA, CINZA, CINZA])
for i, g in enumerate(gs):
    ax.text(g + 0.005, i, f'{g:.3f}', va='center', fontsize=9)
ax.set_yticks(range(4)); ax.set_yticklabels(atrib); ax.invert_yaxis()
ax.set_xlabel('Ganho de informação [bits]'); ax.set_xlim(0, 0.3)
fig.tight_layout()
salva(fig, 'fig_ganho_tenis')

####### 3. Cortes em atributo contínuo (BCW)

bcw = pd.read_csv(os.path.join(DADOS, 'bcw.csv'))
y = (bcw['diagnostico'] == 'M').astype(int).values
X = bcw.drop(columns='diagnostico')
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=2026)

def melhor_corte(x, y):
    xs = np.unique(x)
    cortes = (xs[:-1] + xs[1:]) / 2
    H0 = entropia(np.bincount(y))
    g = []
    for c in cortes:
        esq, dir_ = y[x <= c], y[x > c]
        g.append(H0 - (len(esq) * entropia(np.bincount(esq, minlength=2)) + len(dir_) * entropia(np.bincount(dir_, minlength=2))) / len(y))
    g = np.array(g)
    return cortes, g

atr = 'worst_concave_points'
x = X_tr[atr].values
cortes, g = melhor_corte(x, y_tr)
c_otimo = cortes[g.argmax()]
print('Melhor corte', atr, c_otimo, ' ganho', g.max())
fig, axs = plt.subplots(2, 1, figsize=(7.5, 3.6), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})
bins = np.linspace(0, x.max(), 40)
axs[0].hist(x[y_tr == 0], bins=bins, color=AZUL, alpha=0.75, label='benigno')
axs[0].hist(x[y_tr == 1], bins=bins, color=ROSA, alpha=0.75, label='maligno')
axs[0].axvline(c_otimo, color=VERDE, ls='--'); axs[0].legend(fontsize=9); axs[0].set_ylabel('Casos')
axs[1].plot(cortes, g, color=BRANCO, lw=1.6)
axs[1].axvline(c_otimo, color=VERDE, ls='--')
axs[1].text(c_otimo + 0.03, g.max() * 0.75, f'corte = {c_otimo:.3f}\nganho = {g.max():.2f} bit', color=VERDE, fontsize=9)
axs[1].set_ylabel('Ganho [bits]'); axs[1].set_xlabel('Pontos côncavos (pior valor)')
fig.tight_layout()
salva(fig, 'fig_corte')

####### 4. Fronteira de decisão e profundidade

a1, a2 = 'worst_concave_points', 'worst_area'
Z = X_tr[[a1, a2]].values
xx, yy = np.meshgrid(np.linspace(0, 0.3, 300), np.linspace(0, 4500, 300))
fundo = ListedColormap(['#0b3a5c', '#5c1238'])
fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
for ax, prof in zip(axs, [1, 3, None]):
    arv = DecisionTreeClassifier(criterion='entropy', max_depth=prof, random_state=0).fit(Z, y_tr)
    ax.contourf(xx, yy, arv.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape), cmap=fundo, alpha=0.9)
    ax.scatter(Z[y_tr == 0, 0], Z[y_tr == 0, 1], s=6, color=AZUL)
    ax.scatter(Z[y_tr == 1, 0], Z[y_tr == 1, 1], s=6, color=ROSA)
    acc_te = arv.score(X_te[[a1, a2]].values, y_te)
    ax.set_title(f'profundidade {prof if prof else arv.get_depth()}: {arv.get_n_leaves()} folhas\ntreino {arv.score(Z, y_tr):.2f}   teste {acc_te:.2f}', fontsize=9)
    ax.set_xlabel('Pontos côncavos'); ax.grid(False)
axs[0].set_ylabel('Área (pior valor)')
fig.tight_layout()
salva(fig, 'fig_fronteira')

profs = range(1, 13)
cv = StratifiedKFold(5, shuffle=True, random_state=2026)
tr_acc, cv_acc, cv_dp = [], [], []
for pr in profs:
    arv = DecisionTreeClassifier(criterion='entropy', max_depth=pr, random_state=0)
    tr_acc.append(arv.fit(X_tr, y_tr).score(X_tr, y_tr))
    s = cross_val_score(arv, X_tr, y_tr, cv=cv)
    cv_acc.append(s.mean()); cv_dp.append(s.std())
cv_acc, cv_dp = np.array(cv_acc), np.array(cv_dp)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(profs, tr_acc, 'o-', color=LARANJA, label='treino')
ax.plot(profs, cv_acc, 'o-', color=AZUL, label='validação cruzada (5 partes)')
ax.fill_between(profs, cv_acc - cv_dp, cv_acc + cv_dp, color=AZUL, alpha=0.2)
ax.set_xlabel('Profundidade máxima'); ax.set_ylabel('Acurácia'); ax.legend(fontsize=9); ax.set_ylim(0.85, 1.01)
fig.tight_layout()
salva(fig, 'fig_profundidade')
print('CV por profundidade:', np.round(cv_acc, 3), ' melhor', list(profs)[cv_acc.argmax()])

####### 5. Curva ROC: construção e comparação

modelos = {
    'Árvore (prof. 3)'   : (DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=0), LARANJA),
    'Naive Bayes gaussiano': (GaussianNB(), VERDE),
    'Regressão logística': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), AZUL),
}
escores = {}
for nome, (m, cor) in modelos.items():
    escores[nome] = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

####### construção com um único atributo, para as classes se sobreporem

textura = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr[['mean_texture']], y_tr)
s = textura.predict_proba(X_te[['mean_texture']])[:, 1]
escores['Logística só com textura'] = s
modelos['Logística só com textura'] = (textura, ROSA)
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={'width_ratios': [1.2, 1]})
b = np.linspace(0, 1, 26)
axs[0].hist(s[y_te == 0], bins=b, color=AZUL, alpha=0.7, label='benigno')
axs[0].hist(s[y_te == 1], bins=b, color=ROSA, alpha=0.7, label='maligno')
axs[0].set_xlabel('Escore: $P$(maligno | textura)'); axs[0].set_ylabel('Casos'); axs[0].legend(fontsize=8)
fpr, tpr, lim = metrics.roc_curve(y_te, s)
axs[1].plot(fpr, tpr, color=BRANCO, lw=2)
for L, cor in [(0.6, LARANJA), (0.4, VERDE), (0.25, AZUL)]:
    axs[0].axvline(L, color=cor, ls='--', lw=1.2)
    fp = np.mean(s[y_te == 0] >= L); vp = np.mean(s[y_te == 1] >= L)
    axs[1].plot(fp, vp, 'o', color=cor, ms=8)
    axs[1].annotate(f'limiar {L}', (fp, vp), (fp + 0.06, vp - 0.1), color=cor, fontsize=8)
    print(f'Limiar {L}: FPR {fp:.2f} TPR {vp:.2f}')
axs[1].plot([0, 1], [0, 1], color=CINZA, ls=':')
axs[1].set_xlabel('Taxa de falsos positivos'); axs[1].set_ylabel('Taxa de verdadeiros positivos')
fig.tight_layout()
salva(fig, 'fig_roc_construcao')

fig, ax = plt.subplots(figsize=(4.4, 3.6))
for nome, (m, cor) in modelos.items():
    fpr, tpr, _ = metrics.roc_curve(y_te, escores[nome])
    ax.plot(fpr, tpr, color=cor, lw=2, label=f'{nome}: AUC {metrics.roc_auc_score(y_te, escores[nome]):.3f}', drawstyle='default')
    print(nome, 'AUC', metrics.roc_auc_score(y_te, escores[nome]), ' n limiares', len(np.unique(escores[nome])))
ax.plot([0, 1], [0, 1], color=CINZA, ls=':', label='sorteio: AUC 0,5')
ax.set_xlabel('Taxa de falsos positivos'); ax.set_ylabel('Taxa de verdadeiros positivos'); ax.legend(fontsize=7.5, loc='lower right')
fig.tight_layout()
salva(fig, 'fig_roc_modelos')

arv3 = modelos['Árvore (prof. 3)'][0]
print('Árvore prof 3 teste', arv3.score(X_te, y_te), ' folhas', arv3.get_n_leaves())
print('Matriz lógica 0.5:', metrics.confusion_matrix(y_te, escores['Regressão logística'] >= 0.5, labels=[1, 0]).tolist())
print('Proporção M no teste', y_te.mean(), len(y_te))
print('Figuras geradas em', PASTA)

####### 6. Instabilidade: a mesma receita, amostras um pouco diferentes

rng = np.random.default_rng(2026)
raizes, accs, segundos = [], [], []
for _ in range(200):
    i = rng.integers(0, len(X_tr), len(X_tr))
    arv = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=0).fit(X_tr.iloc[i], y_tr[i])
    raizes.append(X.columns[arv.tree_.feature[0]])
    accs.append(arv.score(X_te, y_te))
cont = pd.Series(raizes).value_counts()
NOMES_PT = {'worst_concave_points': 'pontos côncavos (pior)', 'worst_perimeter': 'perímetro (pior)', 'worst_radius': 'raio (pior)',
            'worst_area': 'área (pior)', 'mean_concave_points': 'pontos côncavos (média)', 'mean_concavity': 'concavidade (média)',
            'mean_perimeter': 'perímetro (média)', 'mean_area': 'área (média)', 'mean_radius': 'raio (média)'}
fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.8), gridspec_kw={'width_ratios': [1.3, 1]})
axs[0].barh(range(len(cont)), cont.values / 200, color=LARANJA)
axs[0].set_yticks(range(len(cont))); axs[0].set_yticklabels([NOMES_PT.get(c, c) for c in cont.index], fontsize=8)
axs[0].invert_yaxis(); axs[0].set_xlabel('Fração das 200 árvores'); axs[0].set_title('Pergunta da raiz', fontsize=10)
axs[1].hist(accs, bins=np.arange(0.86, 0.99, 0.007), color=AZUL)
axs[1].set_xlabel('Acurácia no teste'); axs[1].set_ylabel('Árvores'); axs[1].set_title('Desempenho', fontsize=10)
fig.tight_layout()
salva(fig, 'fig_instabilidade')
print('Raízes:', (cont / 200).round(2).to_dict(), ' acurácia: min', min(accs), 'max', max(accs), 'média', np.mean(accs))
