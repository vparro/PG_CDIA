####################################################################################################
#  Gera os notebooks da Aula 07 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula07.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula07', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula07/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 07 - Boosting: XGBoost e SHAP**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Calcular o **gradiente** e a **hessiana** da log-loss, ponto a ponto.
2.   Achar o **valor ótimo de uma folha** e o **ganho de um corte**.
3.   Escrever o **XGBoost do zero** e conferir com a biblioteca.
4.   Encontrar o **vazamento por duplicatas** nos dados de vinho e escolher o número de árvores com **parada antecipada**.
5.   Calcular **valores de Shapley à mão**, com todas as coalizões, e conferir com o `shap`.
6.   Comparar **três importâncias**: ganho, SHAP e permutação.

As células marcadas com **Exercício** têm uma lacuna e um `assert` que confirma se a resposta está correta.
""")

md("# **Bibliotecas e instalações**")

cod("""
###################################################################################################
#  Instalações (o Colab já costuma ter as duas)

try:
  import xgboost, shap
except ImportError:
  !pip install -q xgboost shap
""")

cod("""
###################################################################################################
#  Bibliotecas gerais

import math, itertools
import numpy as np
import pandas as pd

###################################################################################################
#  Bibliotecas gráficas

import matplotlib.pyplot as plt

###################################################################################################
#  Bibliotecas específicas

import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn import metrics
""")

cod("""
###################################################################################################
#  Padrão visual dos gráficos

AZUL, LARANJA, ROSA, VERDE, CINZA = '#1f77d0', '#f28e1c', '#e0457b', '#3a9d23', '#7f7f7f'

plt.rcParams.update({
    'figure.figsize'    : (8, 4),
    'figure.dpi'        : 110,
    'axes.grid'         : True,
    'axes.axisbelow'    : True,
    'grid.alpha'        : 0.3,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'font.size'         : 11,
    'legend.frameon'    : False,
})

SEMENTE = 2026
""")

md("# **Funções proprietárias**")

md("## **Dados**")

cod("""
###################################################################################################
#  Leitura dos dados do curso
#  1. tenta a pasta local 'dados' do repositório (quando o repositório foi clonado);
#  2. tenta o GitHub do curso.

REPO_DADOS = 'https://raw.githubusercontent.com/""" + REPO + """/main/dados/'

def CarregaDados(Arquivo):

  for caminho in ['dados/', '../../../dados/', REPO_DADOS]:
    try:
      return pd.read_csv(caminho + Arquivo)
    except Exception:
      pass

  raise FileNotFoundError(f'Não encontrei {Arquivo}: confira a pasta dados/ ou o endereço do repositório.')
""")

cod("""
###################################################################################################
#  Sigmoide (Aula 5)

def Sigmoide(z):
  return 1 / (1 + np.exp(-z))
""")

####################################################################################################

md("# **Dados: vinho tinto**")

md("""
1599 vinhos tintos portugueses (*vinho verde*), 11 medidas físico-químicas e a nota de especialistas. Como na Aula 5, um vinho é **bom** quando a nota é 7 ou mais.

**Fonte:** P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4):547-553, 2009. UCI Machine Learning Repository, licença CC BY 4.0, https://doi.org/10.24432/C56S3T
""")

cod("""
vinho = CarregaDados('vinho_tinto.csv')
COLS = list(vinho.columns[:-1])
print(vinho.shape)
vinho.head()
""")

md("""
## **Exercício 5 (adiantado): há linhas repetidas?**

Antes de qualquer modelo, uma pergunta simples. Se o mesmo vinho aparece duas vezes, uma cópia pode cair no treino e a outra no teste: o modelo **reconhece** o vinho em vez de **prever** a nota.
""")

ex(sol="""
###################################################################################################
#  Exercício 5: duplicatas e gêmeos entre treino e teste

n_duplicadas = vinho.duplicated().sum()

X0_tr, X0_te = train_test_split(vinho[COLS], test_size=0.25, random_state=SEMENTE)
linhas_treino = set(map(tuple, X0_tr.values))
fracao_gemeos = np.mean([tuple(linha) in linhas_treino for linha in X0_te.values])
""", lacuna="""
###################################################################################################
#  Exercício 5: duplicatas e gêmeos entre treino e teste

n_duplicadas = ...   # COMPLETE AQUI: quantas linhas são cópias exatas de uma linha anterior? (pandas)

X0_tr, X0_te = train_test_split(vinho[COLS], test_size=0.25, random_state=SEMENTE)
linhas_treino = set(map(tuple, X0_tr.values))
fracao_gemeos = ...  # COMPLETE AQUI: fração das linhas de teste que estão em linhas_treino
""")

cod("""
assert n_duplicadas == 240 and 0.2 < fracao_gemeos < 0.25
print(f'{n_duplicadas} vinhos duplicados ({n_duplicadas / len(vinho):.0%}).  {fracao_gemeos:.1%} do teste tem um gêmeo no treino.')
""")

cod("""
###################################################################################################
#  O efeito na comparação de modelos (validação cruzada 5 x 5; leva cerca de 1 minuto)

def Modelos():
  return {'logística'       : make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          'floresta'        : RandomForestClassifier(300, random_state=0, n_jobs=-1),
          'xgboost padrão'  : xgb.XGBClassifier(),
          'xgboost devagar' : xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                                colsample_bytree=0.8, min_child_weight=2)}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEMENTE)
tabela = {}
for nome, d in [('com duplicatas', vinho), ('sem duplicatas', vinho.drop_duplicates())]:
  for m, modelo in Modelos().items():
    auc = cross_val_score(modelo, d[COLS], (d['qualidade'] >= 7).astype(int), cv=cv, scoring='roc_auc')
    tabela[(m, nome)] = f'{auc.mean():.3f} ± {auc.std():.3f}'
print(pd.Series(tabela).unstack())
""")

md("""
**Para pensar:** a floresta cai de cerca de 0,92 para 0,88 quando tiramos as duplicatas; a logística quase não muda. Quem decora mais se beneficia mais do vazamento. Sem duplicatas, os quatro modelos ficam dentro de um desvio-padrão.

**Daqui em diante, usamos os vinhos sem duplicatas.**
""")

cod("""
d = vinho.drop_duplicates().reset_index(drop=True)
X, y = d[COLS], (d['qualidade'] >= 7).astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)
print(f'{len(d)} vinhos, {y.sum()} bons ({y.mean():.1%}).  Treino: {len(X_tr)}  Teste: {len(X_te)}')
""")

####################################################################################################

md("# **A matemática do XGBoost**")

md(r"""
Na rodada $t$, a nova árvore $f_t$ minimiza a perda mais um regularizador **da árvore** ($T$ folhas com valores $w_j$):

\begin{equation}
J^{(t)} = \sum_{i=1}^{n} \ell\big(y_i,\ \hat y_i^{(t-1)} + f_t(\mathbf{x}_i)\big) + \gamma T + \tfrac12 \lambda \sum_{j=1}^{T} w_j^2
\end{equation}

Com Taylor de segunda ordem:

\begin{equation}
J^{(t)} \approx \sum_{i} \Big[ g_i\, f_t(\mathbf{x}_i) + \tfrac12\, h_i\, f_t(\mathbf{x}_i)^2 \Big] + \Omega(f_t),
\qquad
g_i = \frac{\partial \ell}{\partial \hat y_i},\quad
h_i = \frac{\partial^2 \ell}{\partial \hat y_i^{\,2}}
\end{equation}

Para a log-loss $\ell = -y\log p - (1-y)\log(1-p)$ com $p = \sigma(\hat y)$:

\begin{equation}
g_i = p_i - y_i, \qquad h_i = p_i\,(1 - p_i)
\end{equation}

O notebook antigo escrevia o regularizador como $\sum_k f_k(x_i)$ (uma soma de **previsões**) e a hessiana sem o quadrado no denominador. As duas coisas estão corrigidas aqui.
""")

ex(sol="""
###################################################################################################
#  Exercício 1: gradiente e hessiana da log-loss em relação à margem F (log-chance)

def LogLoss(y, F):
  p = Sigmoide(F)
  return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def GradHess(y, F):
  p = Sigmoide(F)
  return p - y, p * (1 - p)
""", lacuna="""
###################################################################################################
#  Exercício 1: gradiente e hessiana da log-loss em relação à margem F (log-chance)

def LogLoss(y, F):
  p = Sigmoide(F)
  return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def GradHess(y, F):
  p = Sigmoide(F)
  return ..., ...   # COMPLETE AQUI: g e h
""")

cod("""
####### Conferência por diferenças finitas (Aula 5)

yy, FF, eps = np.array([0, 1, 1, 0]), np.array([-1.0, 0.3, 2.0, 0.5]), 1e-4
g, h = GradHess(yy, FF)
g_num = (LogLoss(yy, FF + eps) - LogLoss(yy, FF - eps)) / (2 * eps)
h_num = (LogLoss(yy, FF + eps) - 2 * LogLoss(yy, FF) + LogLoss(yy, FF - eps)) / eps ** 2
assert np.allclose(g, g_num, atol=1e-6) and np.allclose(h, h_num, atol=1e-4)
print('g =', g.round(4), '   h =', h.round(4))
""")

md(r"""
## **O valor ótimo de uma folha**

Os pontos que caem na folha $j$ recebem o mesmo valor $w_j$. Com $G_j = \sum_{i \in j} g_i$ e $H_j = \sum_{i \in j} h_i$, o objetivo é uma parábola em $w_j$:

\begin{equation}
G_j\, w_j + \tfrac12 (H_j + \lambda)\, w_j^2
\quad\Longrightarrow\quad
w_j^\star = -\frac{G_j}{H_j + \lambda},
\qquad
\text{melhor valor} = -\frac12\, \frac{G_j^2}{H_j + \lambda}
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 2: peso ótimo da folha

def PesoFolha(G, H, lam):
  return -G / (H + lam)
""", lacuna="""
###################################################################################################
#  Exercício 2: peso ótimo da folha

def PesoFolha(G, H, lam):
  return ...   # COMPLETE AQUI
""")

cod("""
####### O exemplo dos slides: 4 vinhos, modelo em F = 0, três bons e um ruim

g4, h4 = GradHess(np.array([1, 1, 0, 1]), np.zeros(4))
for lam in [0, 1, 10]:
  print(f'lambda = {lam:2d}:  w* = {PesoFolha(g4.sum(), h4.sum(), lam):.3f}')
assert math.isclose(PesoFolha(g4.sum(), h4.sum(), 1), 0.5)
""")

md(r"""
## **O ganho de um corte**

Dividir uma folha em esquerda (L) e direita (R) melhora o objetivo em

\begin{equation}
\text{Ganho} = \frac12 \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
\end{equation}

Para um atributo: ordene os valores, acumule $G_L$ e $H_L$ com `np.cumsum`, e teste todos os cortes entre valores diferentes. O parâmetro `min_child_weight` exige $H_L$ e $H_R$ mínimos.
""")

ex(sol="""
###################################################################################################
#  Exercício 3: melhor corte de um atributo

def MelhorCorte(x, g, h, lam=1.0, gamma=0.0, mcw=1.0):
  o = np.argsort(x, kind='stable')
  xs, G, H = x[o], g.sum(), h.sum()
  GL, HL = np.cumsum(g[o])[:-1], np.cumsum(h[o])[:-1]
  GR, HR = G - GL, H - HL
  ganho = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)) - gamma
  valido = (xs[1:] > xs[:-1]) & (HL >= mcw) & (HR >= mcw)
  ganho[~valido] = -np.inf
  k = np.argmax(ganho)
  return ganho[k], (xs[k] + xs[k + 1]) / 2
""", lacuna="""
###################################################################################################
#  Exercício 3: melhor corte de um atributo

def MelhorCorte(x, g, h, lam=1.0, gamma=0.0, mcw=1.0):
  o = np.argsort(x, kind='stable')
  xs, G, H = x[o], g.sum(), h.sum()
  GL, HL = np.cumsum(g[o])[:-1], np.cumsum(h[o])[:-1]
  GR, HR = G - GL, H - HL
  ganho = ...   # COMPLETE AQUI: a fórmula do ganho, para todos os cortes de uma vez
  valido = (xs[1:] > xs[:-1]) & (HL >= mcw) & (HR >= mcw)
  ganho[~valido] = -np.inf
  k = np.argmax(ganho)
  return ganho[k], (xs[k] + xs[k + 1]) / 2
""")

cod("""
####### O primeiro corte do XGBoost: o mesmo que o nosso?

g0, h0 = GradHess(y_tr.values, np.zeros(len(y_tr)))            # modelo inicial em F = 0 (p = 0,5)
cortes = pd.DataFrame([MelhorCorte(X_tr[c].values, g0, h0) for c in COLS], index=COLS, columns=['ganho', 'corte'])
print(cortes.sort_values('ganho', ascending=False).round(3).head(5))

toco = xgb.XGBClassifier(n_estimators=1, max_depth=1, learning_rate=0.3, reg_lambda=1, tree_method='exact', base_score=0.5).fit(X_tr, y_tr)
raiz = toco.get_booster().trees_to_dataframe().iloc[0]
print(f"xgboost: {raiz['Feature']} < {raiz['Split']}  ganho reportado {raiz['Gain']:.3f}")
melhor = cortes['ganho'].idxmax()
assert melhor == raiz['Feature'] and math.isclose(cortes.loc[melhor, 'corte'], raiz['Split'], rel_tol=1e-4)
assert math.isclose(2 * cortes.loc[melhor, 'ganho'], raiz['Gain'], rel_tol=1e-3)     # a biblioteca omite o 1/2
""")

####################################################################################################

md("""
## **O XGBoost à mão: 8 vinhos, 1 atributo**

O mesmo exemplo dos slides. Três árvores de um corte, $\\eta = 0{,}5$, $\\lambda = 1$, `min_child_weight = 0`, partindo de $F = 0$. Em cada árvore, os três passos: **gradientes**, **cortes**, **folhas**. Repare no vinho bom de 10,5%.
""")

cod("""
###################################################################################################
#  Três árvores à mão, com as suas funções GradHess, MelhorCorte e PesoFolha

x8 = np.array([9.4, 9.8, 10.2, 10.5, 11.0, 11.6, 12.2, 12.8])
y8 = np.array([0, 0, 0, 1, 0, 0, 1, 1.0])
eta8, lam8 = 0.5, 1.0
F8 = np.zeros(8)

for t in range(1, 4):
  g8, h8 = GradHess(y8, F8)                                        # passo 1
  ganho8, corte8 = MelhorCorte(x8, g8, h8, lam8, 0.0, mcw=0.0)     # passo 2
  esq = x8 < corte8
  wL, wR = PesoFolha(g8[esq].sum(), h8[esq].sum(), lam8), PesoFolha(g8[~esq].sum(), h8[~esq].sum(), lam8)   # passo 3
  F8 = F8 + eta8 * np.where(esq, wL, wR)
  print(f'---------- árvore {t}')
  print(pd.DataFrame({'alcool': x8, 'bom': y8.astype(int), 'g': g8, 'h': h8}).round(3).to_string(index=False))
  print(f'corte em {corte8:.2f} (ganho {ganho8:.3f})   folhas: {wL:+.3f} e {wR:+.3f}   log-loss: {LogLoss(y8, F8).mean():.3f}')

lib8 = xgb.XGBClassifier(n_estimators=3, max_depth=1, learning_rate=eta8, reg_lambda=lam8, min_child_weight=0,
                         tree_method='exact', base_score=0.5).fit(x8[:, None], y8)
print('\\nnossas margens:   ', F8.round(4))
print('margens da lib:   ', lib8.predict(x8[:, None], output_margin=True).round(4))
assert np.allclose(F8, lib8.predict(x8[:, None], output_margin=True), atol=1e-4)
""")

md("""
**Para pensar:** rode o mesmo exemplo com 200 árvores (`n_estimators=200` na biblioteca). O que acontece com a probabilidade do vinho bom de 10,5%? É um padrão ou um vinho só?
""")

md("# **XGBoost do zero**")

md("""
Uma árvore é construída recursivamente: em cada nó, testamos todos os atributos com `MelhorCorte`, ficamos com o maior ganho, e dividimos. Nas folhas, usamos `PesoFolha`. O boosting soma as árvores, cada uma multiplicada por $\\eta$:

$$F_t(\\mathbf{x}) = F_{t-1}(\\mathbf{x}) + \\eta\\, f_t(\\mathbf{x})$$
""")

cod("""
###################################################################################################
#  Árvore de regressão sobre (g, h), com profundidade máxima

def Arvore(X, g, h, prof, lam=1.0, mcw=1.0):
  if prof > 0:
    resultados = [MelhorCorte(X[:, j], g, h, lam, 0.0, mcw) for j in range(X.shape[1])]
    j = int(np.argmax([r[0] for r in resultados]))
    ganho, corte = resultados[j]
    if ganho > 0:
      esq = X[:, j] < corte
      return {'j': j, 'corte': corte,
              'esq': Arvore(X[esq], g[esq], h[esq], prof - 1, lam, mcw),
              'dir': Arvore(X[~esq], g[~esq], h[~esq], prof - 1, lam, mcw)}
  return {'w': PesoFolha(g.sum(), h.sum(), lam)}

def PrevArvore(no, X):
  if 'w' in no:
    return np.full(len(X), no['w'])
  esq = X[:, no['j']] < no['corte']
  saida = np.empty(len(X))
  saida[esq], saida[~esq] = PrevArvore(no['esq'], X[esq]), PrevArvore(no['dir'], X[~esq])
  return saida
""")

ex(sol="""
###################################################################################################
#  Exercício 4: o laço do boosting

def XGBoostZero(X, y, n_arvores=30, eta=0.3, prof=2, lam=1.0, mcw=1.0):
  F, arvores = np.zeros(len(y)), []
  for t in range(n_arvores):
    g, h = GradHess(y, F)
    arv = Arvore(X, g, h, prof, lam, mcw)
    F = F + eta * PrevArvore(arv, X)
    arvores.append(arv)
  return arvores

def MargemZero(arvores, X, eta=0.3):
  return eta * sum(PrevArvore(a, X) for a in arvores)
""", lacuna="""
###################################################################################################
#  Exercício 4: o laço do boosting

def XGBoostZero(X, y, n_arvores=30, eta=0.3, prof=2, lam=1.0, mcw=1.0):
  F, arvores = np.zeros(len(y)), []
  for t in range(n_arvores):
    g, h = ...                         # COMPLETE AQUI: gradiente e hessiana no modelo atual
    arv = Arvore(X, g, h, prof, lam, mcw)
    F = ...                            # COMPLETE AQUI: o passo do boosting
    arvores.append(arv)
  return arvores

def MargemZero(arvores, X, eta=0.3):
  return eta * sum(PrevArvore(a, X) for a in arvores)
""")

cod("""
arvores = XGBoostZero(X_tr.values, y_tr.values)
F_zero = MargemZero(arvores, X_te.values)

lib = xgb.XGBClassifier(n_estimators=30, learning_rate=0.3, max_depth=2, reg_lambda=1, min_child_weight=1,
                        tree_method='exact', base_score=0.5).fit(X_tr, y_tr)
F_lib = lib.predict(X_te, output_margin=True)

print(f'Diferença máxima entre as margens: {np.abs(F_zero - F_lib).max():.1e}')
print(f'AUC do nosso: {metrics.roc_auc_score(y_te, F_zero):.4f}   da biblioteca: {metrics.roc_auc_score(y_te, F_lib):.4f}')
assert np.abs(F_zero - F_lib).max() < 1e-4
""")

md("""
**Para pensar:** a diferença fica na casa de $10^{-6}$, que é a precisão do `float32` que a biblioteca usa. Três fórmulas ($g$ e $h$, $w^\\star$, ganho) e uma recursão: isso é o XGBoost. O resto da biblioteca é engenharia para ser rápido em milhões de linhas.
""")

####################################################################################################

md("# **Parada antecipada**")

cod("""
###################################################################################################
#  Separamos uma validação dentro do treino e acompanhamos a log-loss árvore a árvore

X_a, X_v, y_a, y_v = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=SEMENTE)

fig, axs = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, eta in zip(axs, [0.3, 0.03]):
  m = xgb.XGBClassifier(n_estimators=600, learning_rate=eta, max_depth=4, eval_metric='logloss')
  m.fit(X_a, y_a, eval_set=[(X_a, y_a), (X_v, y_v)], verbose=False)
  tr, va = m.evals_result()['validation_0']['logloss'], m.evals_result()['validation_1']['logloss']
  melhor = int(np.argmin(va))
  ax.plot(tr, color=CINZA, label='treino'); ax.plot(va, color=AZUL, lw=2, label='validação')
  ax.axvline(melhor, color='k', ls=':')
  ax.set_title(f'eta = {eta}: melhor com {melhor + 1} árvores (log-loss {va[melhor]:.3f})')
  ax.set_xlabel('Número de árvores')
axs[0].set_ylabel('log-loss'); axs[0].legend(); axs[0].set_ylim(0, 0.45)
plt.show()

####### A biblioteca faz isso sozinha com early_stopping_rounds

m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, eval_metric='logloss', early_stopping_rounds=100)
m.fit(X_a, y_a, eval_set=[(X_v, y_v)], verbose=False)
print('early_stopping_rounds=100 escolheu', m.best_iteration + 1, 'árvores')
""")

####################################################################################################

md("# **SHAP: por que este vinho?**")

md(r"""
Valor de Shapley do atributo $j$: a média da sua contribuição marginal sobre todas as coalizões $S$ dos outros atributos.

\begin{equation}
\phi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{|S|!\,(|N| - |S| - 1)!}{|N|!}\,\Big[ v(S \cup \{j\}) - v(S) \Big],
\qquad
v(S) = \mathbb{E}_{\text{referência}}\big[ f(\mathbf{x}_S, \mathbf{X}_{\bar S}) \big]
\end{equation}

$v(S)$ é a previsão média quando os atributos de $S$ têm os valores do vinho explicado e os outros vêm de vinhos de referência.
""")

cod("""
###################################################################################################
#  Um modelo pequeno, com 3 atributos, para fazer as contas à mão

C3 = ['alcool', 'sulfatos', 'acidez_volatil']
m3 = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0).fit(X_tr[C3], y_tr)
fundo = X_tr[C3].sample(100, random_state=0).values           # vinhos de referência

def ValorCoalizao(modelo, x, S, fundo):
  Z = fundo.copy()
  Z[:, list(S)] = x[list(S)]
  return modelo.predict(Z, output_margin=True).mean()
""")

ex(sol="""
###################################################################################################
#  Exercício 6: Shapley exato por força bruta

def ShapleyExato(modelo, x, fundo):
  d = len(x)
  v = {S: ValorCoalizao(modelo, x, S, fundo) for r in range(d + 1) for S in itertools.combinations(range(d), r)}
  phi = np.zeros(d)
  for j in range(d):
    for S, vS in v.items():
      if j in S:
        continue
      peso = math.factorial(len(S)) * math.factorial(d - len(S) - 1) / math.factorial(d)
      phi[j] += peso * (v[tuple(sorted(S + (j,)))] - vS)
  return phi, v
""", lacuna="""
###################################################################################################
#  Exercício 6: Shapley exato por força bruta

def ShapleyExato(modelo, x, fundo):
  d = len(x)
  v = {S: ValorCoalizao(modelo, x, S, fundo) for r in range(d + 1) for S in itertools.combinations(range(d), r)}
  phi = np.zeros(d)
  for j in range(d):
    for S, vS in v.items():
      if j in S:
        continue
      peso = ...   # COMPLETE AQUI: |S|! (d - |S| - 1)! / d!
      phi[j] += peso * (v[tuple(sorted(S + (j,)))] - vS)
  return phi, v
""")

cod("""
x0 = X_te[C3].iloc[41].values
phi, v = ShapleyExato(m3, x0, fundo)

for S, vS in v.items():
  print(f'v({[C3[j] for j in S]}) = {vS:.3f}')
print('\\nphi =', dict(zip(C3, phi.round(3))))
print(f'Eficiência: v(vazio) + soma(phi) = {v[()] + phi.sum():.3f}   v(todos) = {v[(0, 1, 2)]:.3f}')

ref = shap.TreeExplainer(m3, data=fundo, feature_perturbation='interventional').shap_values(x0[None, :])[0]
print('shap:', ref.round(3))
assert np.allclose(phi, ref, atol=1e-3) and math.isclose(v[()] + phi.sum(), v[(0, 1, 2)], rel_tol=1e-6)
""")

md("""
## **O modelo final e as explicações**

Com 11 atributos haveria $2^{11} = 2048$ coalizões por vinho. O **TreeSHAP** calcula os valores exatos para árvores sem enumerar tudo. Usamos o XGBoost "devagar" da comparação.
""")

cod("""
final = xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=2, random_state=0).fit(X_tr, y_tr)
p_final = final.predict_proba(X_te)[:, 1]
print(f'AUC no teste: {metrics.roc_auc_score(y_te, p_final):.3f}   PR-AUC: {metrics.average_precision_score(y_te, p_final):.3f}')

explicador = shap.TreeExplainer(final)
explicacao = explicador(X_te)
sv, base = explicacao.values, float(np.ravel(explicador.expected_value)[0])
print(f'Eficiência: erro máximo de base + soma(SHAP) - margem = {np.abs(base + sv.sum(1) - final.predict(X_te, output_margin=True)).max():.1e}')

shap.plots.waterfall(explicacao[41], max_display=8)
""")

cod("""
shap.plots.beeswarm(explicacao, max_display=11)
shap.plots.scatter(explicacao[:, 'alcool'], color=explicacao[:, 'sulfatos'])
""")

ex(sol="""
###################################################################################################
#  Exercício 7: três importâncias

ganho = pd.Series(final.get_booster().get_score(importance_type='gain')).reindex(COLS).fillna(0)
imp_shap = np.abs(sv).mean(axis=0)
perm = permutation_importance(final, X_te, y_te, scoring='roc_auc', n_repeats=30, random_state=0).importances_mean
""", lacuna="""
###################################################################################################
#  Exercício 7: três importâncias

ganho = pd.Series(final.get_booster().get_score(importance_type='gain')).reindex(COLS).fillna(0)
imp_shap = ...   # COMPLETE AQUI: média do valor absoluto do SHAP de cada atributo
perm = permutation_importance(final, X_te, y_te, scoring='roc_auc', n_repeats=30, random_state=0).importances_mean
""")

cod("""
imp = pd.DataFrame({'ganho médio': ganho.values, '|SHAP| médio': imp_shap, 'permutação (AUC)': perm}, index=COLS)
ranks = imp.rank(ascending=False).astype(int).add_suffix(' (posição)')
print(pd.concat([imp.round(3), ranks], axis=1).sort_values('|SHAP| médio', ascending=False))
assert imp['|SHAP| médio'].idxmax() == 'alcool'

fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
ordem = imp['|SHAP| médio'].sort_values().index
for ax, c, cor in zip(axs, imp.columns, [CINZA, ROSA, AZUL]):
  ax.barh(ordem, imp.loc[ordem, c], color=cor); ax.set_title(c)
plt.show()
""")

md("""
**Para pensar:** a densidade aparece entre as primeiras pelo ganho médio e entre as últimas pelo SHAP. O ganho mede **onde** as árvores cortaram; o SHAP mede **quanto** a previsão se moveu; a permutação mede **o que se perde** no teste. São três perguntas diferentes.

## **Os limites do boosting e do SHAP**

| Limite | O que fazer |
|---|---|
| boosting decora com árvores demais | parada antecipada, $\\eta$ pequeno, validação |
| muitos hiperparâmetros | poucos de cada vez, sempre com validação cruzada |
| SHAP explica o **modelo**, não o mundo | causa pede experimento ou desenho causal |
| atributos correlacionados dividem o crédito | agrupar atributos, olhar as correlações |
| o resultado depende da referência | dizer qual referência foi usada |
| explicação convincente de um modelo ruim | primeiro valide, depois explique |
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Vinho branco.** Repita a comparação com o vinho branco (4898 vinhos, `winequality-white.csv` no mesmo repositório da UCI). Confira as duplicatas primeiro. O XGBoost se separa da floresta quando há mais dados?
2.   **Referência.** Troque `fundo` por só vinhos bons e depois por só vinhos ruins. O que muda em $\\phi$ para o mesmo vinho? A eficiência continua valendo?
3.   **Atributo duplicado.** Acrescente `alcool_2 = alcool + ruído pequeno` e treine de novo. Como o SHAP divide o crédito entre as duas cópias?
4.   **Restrição monotônica.** Use `monotone_constraints` para obrigar o efeito do álcool a ser crescente. A AUC muda? E o gráfico de dependência?
5.   **Projeto integrador (marco 7).** Procurem duplicatas nos dados do grupo. Treinem um XGBoost com parada antecipada, comparem com o melhor modelo até agora (validação cruzada e intervalo), e expliquem três previsões com SHAP: uma certa, uma errada e uma na dúvida.
""")

md("# **Referências**")

md("""
J. Friedman. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 2001.

T. Chen, C. Guestrin. XGBoost: a scalable tree boosting system. *KDD*, 2016.

L. S. Shapley. A value for n-person games. *Contributions to the Theory of Games II*, 1953.

S. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *NeurIPS*, 2017.

S. Lundberg et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 2020.

C. Molnar. *Interpretable Machine Learning*, 2.ª ed., 2022. https://christophm.github.io/interpretable-ml-book/

https://xgboost.readthedocs.io/en/stable/tutorials/model.html

https://shap.readthedocs.io/
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula07_{versao}.ipynb'
  cells = []
  for c in C:
    if c[0] == 'md':
      cells.append(nbf.v4.new_markdown_cell(c[1].replace('NOME_NOTEBOOK', nome)))
    elif c[0] == 'code':
      cells.append(nbf.v4.new_code_cell(c[1]))
    else:
      cells.append(nbf.v4.new_code_cell(c[1] if versao == 'professor' else c[2]))
  nb['cells'] = cells
  nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                    'language_info': {'name': 'python'}, 'colab': {'provenance': []}}
  os.makedirs(SAIDA, exist_ok=True)
  nbf.write(nb, os.path.join(SAIDA, nome))
  return nome

for v in ['professor', 'aluno']:
  print('Gerado:', monta(v))
