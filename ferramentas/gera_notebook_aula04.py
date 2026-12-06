####################################################################################################
#  Gera os notebooks da Aula 04 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula04.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula04', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula04/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 04 - Florestas: bootstrap, votação e a sabedoria das multidões**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Modelar a **votação** como um problema de probabilidade: o teorema do júri de Condorcet.
2.   Ver por **simulação** o que acontece quando os votantes são **correlacionados**.
3.   Implementar a **maioria**, a **maioria ponderada** e a **média das probabilidades**, e corrigir um erro do material anterior.
4.   Escrever o **bootstrap do zero** e usá-lo para criar diversidade e para medir incerteza.
5.   Tratar **zeros que são dados faltantes** nos dados de diabetes dos Pima.
6.   Construir uma **floresta aleatória do zero**, com estimativa *out-of-bag*.
7.   Medir a **importância por permutação** e desconfiar da importância por impureza.

As células marcadas com **Exercício** têm uma lacuna e um `assert` que confirma se a resposta está correta.
""")

md("# **Bibliotecas e instalações**")

cod("""
###################################################################################################
#  Bibliotecas gerais

import math
import numpy as np
import pandas as pd
from scipy import stats

###################################################################################################
#  Bibliotecas gráficas

import matplotlib.pyplot as plt

###################################################################################################
#  Bibliotecas específicas - usadas como blocos e para conferir o que fazemos do zero

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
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
rng = np.random.default_rng(SEMENTE)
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

####################################################################################################

md("# **Sistemas de votação e sua modelagem**")

md(r"""
Desejamos prever uma variável aleatória $y \in \{\pm 1\}$ a partir dos votos $X_i \in \{\pm 1\}$ de $n$ sistemas especialistas.
Cada especialista acerta com probabilidade $p$: $P(X_i = y) = p$.

Duas hipóteses simplificadoras:

1.   As variáveis aleatórias $\{X_i : i = 1, \dots, n\}$ são **mutuamente independentes** quando condicionadas ao valor verdadeiro de $y$.
2.   O sistema é **balanceado**: $P(y = +1) = P(y = -1) = \frac{1}{2}$.

Com $n$ ímpar, a maioria acerta quando pelo menos $(n+1)/2$ especialistas acertam. O número de acertos $K$ é **binomial**:

\begin{equation}
P(\text{maioria acerta}) = P\Big(K \ge \tfrac{n+1}{2}\Big) = \sum_{k=(n+1)/2}^{n} \binom{n}{k} p^k (1-p)^{n-k}
\end{equation}

Este é o **teorema do júri** de Condorcet (1785): se $p > 0{,}5$, essa probabilidade tende a 1 quando $n$ cresce.
""")

ex(sol="""
###################################################################################################
#  Exercício 1: probabilidade de a maioria acertar

def ProbMaioria(n, p):

  return sum(math.comb(n, k) * p**k * (1 - p)**(n - k) for k in range((n + 1) // 2, n + 1))
""", lacuna="""
###################################################################################################
#  Exercício 1: probabilidade de a maioria acertar
#  Dica: math.comb(n, k) calcula o coeficiente binomial

def ProbMaioria(n, p):

  return sum(...   # COMPLETE AQUI: termo da binomial
             for k in range((n + 1) // 2, n + 1))
""")

cod("""
assert math.isclose(ProbMaioria(1, 0.6), 0.6)
assert math.isclose(ProbMaioria(11, 0.6), 0.7535, abs_tol=1e-4)
assert math.isclose(ProbMaioria(11, 0.6), stats.binom.sf(5, 11, 0.6))

print('Especialista de 70%:                ', 0.70)
print(f'Maioria de 11 palpiteiros de 60%:     {ProbMaioria(11, 0.6):.3f}')
print(f'Maioria de 101 palpiteiros de 60%:    {ProbMaioria(101, 0.6):.3f}')
print(f'Maioria de 11 palpiteiros de 45%:     {ProbMaioria(11, 0.45):.3f}')
""")

md("""
## **Conferindo por simulação**

A fórmula depende das hipóteses. Uma simulação permite conferir a fórmula e, depois, **quebrar** as hipóteses para ver o que acontece.
""")

cod("""
###################################################################################################
#  Simulação de n votantes independentes

def SimulaVotacao(n, p, repeticoes=20000):
  acertos = rng.random((repeticoes, n)) < p          # cada linha: uma votação
  return np.mean(acertos.sum(axis=1) > n / 2)

for n in [1, 5, 11, 51]:
  print(f'n = {n:3d}   fórmula {ProbMaioria(n, 0.6):.3f}   simulação {SimulaVotacao(n, 0.6):.3f}')
""")

md(r"""
## **Quando os votantes não são independentes**

Para criar votantes com correlação $\rho$, cada um observa um **fator comum** $C$ (a mesma informação, os mesmos dados) e um **fator próprio** $E_i$:

\begin{equation}
Z_i = \sqrt{\rho}\, C + \sqrt{1 - \rho}\, E_i, \qquad C, E_i \sim \mathcal{N}(0, 1)\ \text{independentes}
\end{equation}

O votante $i$ acerta quando $Z_i < \Phi^{-1}(p)$. Assim cada um continua acertando com probabilidade $p$, mas os erros andam juntos. Para a média de $B$ modelos com variância $\sigma^2$ cada:

\begin{equation}
\operatorname{Var}\big(\bar f\big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2
\end{equation}
""")

cod("""
###################################################################################################
#  Votantes correlacionados

def SimulaCorrelacionados(n, p, rho, repeticoes=20000):
  C = rng.standard_normal((repeticoes, 1))
  E = rng.standard_normal((repeticoes, n))
  acertos = (np.sqrt(rho) * C + np.sqrt(1 - rho) * E) < stats.norm.ppf(p)
  return np.mean(acertos.sum(axis=1) > n / 2)

ns = [1, 3, 5, 11, 21, 51, 101]
for rho, cor in [(0.0, AZUL), (0.2, VERDE), (0.5, LARANJA), (0.9, ROSA)]:
  plt.plot(ns, [SimulaCorrelacionados(n, 0.6, rho) for n in ns], 'o-', color=cor, label=f'rho = {rho}')
plt.xscale('log'); plt.xlabel('Número de votantes'); plt.ylabel('P(maioria acerta)')
plt.title('Votantes de 60% com correlação rho'); plt.legend()
plt.show()
""")

md("""
**Para pensar:** com $\\rho = 0{,}5$, cem votantes valem pouco mais que um. A multidão só é sábia quando cada um **pensa sozinho**. Para construir uma floresta, o desafio é criar árvores **diferentes** a partir de **um único** conjunto de dados.
""")

####################################################################################################

md("# **Três formas de votar**")

md(r"""
Para $J$ classificadores, com pesos $w_j$:

*   **Maioria** (*hard voting*): $\hat y = \operatorname{moda}\{C_1(\mathbf{x}), \dots, C_J(\mathbf{x})\}$
*   **Maioria ponderada**: $\hat y = \arg\max_c \sum_j w_j\, \mathbb{1}\big(C_j(\mathbf{x}) = c\big)$
*   **Média das probabilidades** (*soft voting*): $\hat y = \arg\max_c \dfrac{\sum_j w_j\, P_j(c \mid \mathbf{x})}{\sum_j w_j}$

Com duas classes (0 e 1), a maioria ponderada decide 1 quando $\sum_j w_j C_j(\mathbf{x}) > \frac{1}{2}\sum_j w_j$, e a média decide 1 quando a probabilidade média passa de 0,5.
""")

ex(sol="""
###################################################################################################
#  Exercício 2: maioria ponderada e média das probabilidades (duas classes, 0 e 1)
#  votos: matriz (classificadores x exemplos) de 0 e 1; probs: matriz de P(classe 1)

def MaioriaPonderada(votos, pesos=None):
  votos = np.asarray(votos)
  pesos = np.ones(len(votos)) if pesos is None else np.asarray(pesos, dtype=float)
  return (pesos @ votos > pesos.sum() / 2).astype(int)

def MediaProbabilidades(probs, pesos=None):
  probs = np.asarray(probs)
  pesos = np.ones(len(probs)) if pesos is None else np.asarray(pesos, dtype=float)
  return ((pesos @ probs) / pesos.sum() > 0.5).astype(int)
""", lacuna="""
###################################################################################################
#  Exercício 2: maioria ponderada e média das probabilidades (duas classes, 0 e 1)
#  votos: matriz (classificadores x exemplos) de 0 e 1; probs: matriz de P(classe 1)

def MaioriaPonderada(votos, pesos=None):
  votos = np.asarray(votos)
  pesos = np.ones(len(votos)) if pesos is None else np.asarray(pesos, dtype=float)
  return ...   # COMPLETE AQUI: 1 quando a soma ponderada dos votos passa da metade da soma dos pesos

def MediaProbabilidades(probs, pesos=None):
  probs = np.asarray(probs)
  pesos = np.ones(len(probs)) if pesos is None else np.asarray(pesos, dtype=float)
  return ...   # COMPLETE AQUI: 1 quando a média ponderada das probabilidades passa de 0,5
""")

cod("""
####### O exemplo do slide: probabilidades 0,9; 0,45; 0,45 para a classe 1

probs = np.array([[0.9], [0.45], [0.45]])
votos = (probs > 0.5).astype(int)
print('Maioria:', MaioriaPonderada(votos)[0], '   Média das probabilidades:', MediaProbabilidades(probs)[0])
assert MaioriaPonderada(votos)[0] == 0 and MediaProbabilidades(probs)[0] == 1
""")

####################################################################################################

md("# **Dados reais: diabetes entre os Pima**")

md("""
768 mulheres de ascendência Pima, com 21 anos ou mais, do Arizona (EUA). O alvo `Diag` indica diabetes diagnosticado em até 5 anos.

| Coluna | Descrição |
|---|---|
| Gestacoes | número de gestações |
| Glicose | glicose plasmática 2 h após teste oral de tolerância |
| PressaoArterial | pressão diastólica (mm Hg) |
| DobraCutanea | dobra cutânea do tríceps (mm) |
| Insulina | insulina sérica 2 h (μU/ml) |
| IMC | índice de massa corporal (kg/m²) |
| HistoricoFamiliar | função de histórico familiar de diabetes |
| Idade | anos |

**Fonte:** J. W. Smith et al. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. Symposium on Computer Applications in Medical Care*, 1988. Dados do National Institute of Diabetes and Digestive and Kidney Diseases (EUA).
""")

cod("""
pima = CarregaDados('diabetes_pima.csv')
print(pima.shape, '  positivas:', pima['Diag'].sum())
pima.describe().T[['min', '50%', 'max']]
""")

md("""
## **Zeros que não são zeros**

Olhe a coluna `min`: há pacientes com **pressão arterial 0**, **IMC 0** e **glicose 0**. Ninguém vivo tem esses valores. Eles são **dados faltantes** registrados como zero.

O material anterior usava esses zeros como medidas reais, e também descartava a última paciente com `df.iloc[:-1]`.
""")

cod("""
FALTANTES = ['Glicose', 'PressaoArterial', 'DobraCutanea', 'Insulina', 'IMC']

zeros = (pima[FALTANTES] == 0).mean().sort_values()
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
zeros.plot.barh(ax=axs[0], color=LARANJA); axs[0].set_xlabel('Fração de zeros')
axs[1].hist(pima['PressaoArterial'], bins=40, color=AZUL); axs[1].set_xlabel('Pressão arterial diastólica (mm Hg)')
plt.show()
""")

md("""
Separamos treino e teste **antes** de qualquer tratamento. Os zeros viram `NaN` e são preenchidos com a **mediana do treino**. Usar a mediana calculada com o teste junto seria vazamento.
""")

ex(sol="""
###################################################################################################
#  Exercício 3: separação e imputação com a mediana do treino

X = pima.drop(columns='Diag')
y = pima['Diag'].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)

X_tr, X_te = X_tr.copy(), X_te.copy()
X_tr[FALTANTES] = X_tr[FALTANTES].replace(0, np.nan)
X_te[FALTANTES] = X_te[FALTANTES].replace(0, np.nan)

mediana = X_tr.median()                     # só o treino
X_tr, X_te = X_tr.fillna(mediana), X_te.fillna(mediana)
""", lacuna="""
###################################################################################################
#  Exercício 3: separação e imputação com a mediana do treino

X = pima.drop(columns='Diag')
y = pima['Diag'].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)

X_tr, X_te = X_tr.copy(), X_te.copy()
X_tr[FALTANTES] = X_tr[FALTANTES].replace(0, np.nan)
X_te[FALTANTES] = X_te[FALTANTES].replace(0, np.nan)

mediana = ...   # COMPLETE AQUI: a mediana de cada coluna, calculada com qual conjunto?
X_tr, X_te = X_tr.fillna(mediana), X_te.fillna(mediana)
""")

cod("""
assert X_tr.isna().sum().sum() == 0 and X_te.isna().sum().sum() == 0
assert math.isclose(mediana['Insulina'], X.loc[X_tr.index, 'Insulina'].replace(0, np.nan).median())
print(f'Treino: {len(X_tr)}   Teste: {len(X_te)}   Linha de base (sempre 0): {1 - y_te.mean():.3f}')
print('Medianas usadas na imputação:'); print(mediana[FALTANTES])
""")

md("""
## **Votação entre três classificadores diferentes**

O material anterior combinava uma árvore, um KNN e um SVM. Vamos usar uma árvore, um KNN e a regressão logística, e comparar as formas de votar com o "soft voting" antigo, que usava divisão inteira.
""")

cod("""
###################################################################################################
#  Três classificadores

classificadores = {
  'Árvore'   : DecisionTreeClassifier(max_depth=4, random_state=0),
  'KNN'      : make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
  'Logística': make_pipeline(StandardScaler(), LogisticRegression()),
}
probs = np.array([c.fit(X_tr, y_tr).predict_proba(X_te)[:, 1] for c in classificadores.values()])
votos = (probs > 0.5).astype(int)

for nome, v in zip(classificadores, votos):
  print(f'{nome:28s} {np.mean(v == y_te):.3f}')

antigo = votos.sum(axis=0) // 3                       # o código do material anterior
print(f'{"Divisão inteira (antigo)":28s} {np.mean(antigo == y_te):.3f}   -> só diz 1 quando os três dizem 1')
print(f'{"Maioria":28s} {np.mean(MaioriaPonderada(votos) == y_te):.3f}')
print(f'{"Maioria com pesos [2, 1, 2]":28s} {np.mean(MaioriaPonderada(votos, [2, 1, 2]) == y_te):.3f}')
print(f'{"Média das probabilidades":28s} {np.mean(MediaProbabilidades(probs) == y_te):.3f}')

assert np.array_equal(antigo, votos.min(axis=0))                                  # unanimidade
assert np.array_equal(MaioriaPonderada(votos, [2, 1, 2]), MaioriaPonderada(votos))  # pesos inúteis
""")

md("""
**Os dois `assert` acima provam:**

*   A divisão inteira por 3 é a **unanimidade**: o mínimo dos três votos.
*   Os pesos [2, 1, 2] dão **exatamente** a maioria simples. Com três votantes, quando os dois de peso 2 concordam eles vencem; quando discordam, o de peso 1 desempata, como faria na maioria simples.
""")

####################################################################################################

md("# **Bootstrap**")

md(r"""
Como criar votantes diferentes com um só conjunto de dados? O **bootstrap** (Efron, 1979) sorteia $n$ exemplos **com reposição** entre os $n$ originais. A chance de um exemplo ficar de fora é

\begin{equation}
\Big(1 - \frac{1}{n}\Big)^n \xrightarrow{\;n \to \infty\;} e^{-1} \approx 0{,}368
\end{equation}

Cada reamostragem tem cerca de 63,2% de exemplos distintos. Os que ficaram de fora são chamados de *out-of-bag* (OOB).
""")

ex(sol="""
###################################################################################################
#  Exercício 4: índices de uma reamostragem bootstrap e os que ficaram de fora

def Bootstrap(n, gerador):
  dentro = gerador.integers(0, n, n)                  # n sorteios com reposição
  fora   = np.setdiff1d(np.arange(n), dentro)         # out-of-bag
  return dentro, fora
""", lacuna="""
###################################################################################################
#  Exercício 4: índices de uma reamostragem bootstrap e os que ficaram de fora

def Bootstrap(n, gerador):
  dentro = ...   # COMPLETE AQUI: n sorteios com reposição entre 0 e n-1
  fora   = ...   # COMPLETE AQUI: os índices que não foram sorteados
  return dentro, fora
""")

cod("""
fracao = [len(np.unique(Bootstrap(len(X_tr), rng)[0])) / len(X_tr) for _ in range(2000)]
print(f'Fração média de distintos: {np.mean(fracao):.4f}   teoria: {1 - (1 - 1 / len(X_tr))**len(X_tr):.4f}   limite: {1 - math.exp(-1):.4f}')
assert abs(np.mean(fracao) - (1 - math.exp(-1))) < 0.005
""")

####################################################################################################

md("# **Floresta aleatória do zero**")

md(r"""
**Bagging** (Breiman, 1996): treine $B$ árvores **fundas**, cada uma numa reamostragem bootstrap, e faça a média:

\begin{equation}
\hat P(y = 1 \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} f_b(\mathbf{x})
\end{equation}

**Floresta aleatória** (Breiman, 2001): em cada nó, a árvore só pode escolher entre $m$ atributos sorteados (tipicamente $m = \sqrt{p}$). Isso reduz a correlação $\rho$ entre as árvores. No scikit-learn, uma árvore faz esse sorteio com `max_features`.

**Estimativa OOB:** cada exemplo do treino é avaliado só pelas árvores que **não** o viram. É uma validação de graça.
""")

ex(sol="""
###################################################################################################
#  Exercício 5: floresta aleatória do zero

class Floresta:

  def __init__(self, B=300, max_features='sqrt', semente=0):
    self.B, self.max_features, self.semente = B, max_features, semente

  def fit(self, X, y):
    X, y = np.asarray(X), np.asarray(y)
    g = np.random.default_rng(self.semente)
    self.arvores, self.fora = [], []
    for b in range(self.B):
      dentro, fora = Bootstrap(len(X), g)
      arv = DecisionTreeClassifier(max_features=self.max_features, random_state=int(g.integers(1e9)))
      self.arvores.append(arv.fit(X[dentro], y[dentro]))
      self.fora.append(fora)
    return self

  def probs_individuais(self, X):
    return np.array([a.predict_proba(np.asarray(X))[:, 1] for a in self.arvores])

  def predict_proba(self, X):
    return self.probs_individuais(X).mean(axis=0)

  def oob(self, X, y):
    X, y = np.asarray(X), np.asarray(y)
    soma, conta = np.zeros(len(X)), np.zeros(len(X))
    for arv, fora in zip(self.arvores, self.fora):
      soma[fora]  += arv.predict_proba(X[fora])[:, 1]
      conta[fora] += 1
    ok = conta > 0
    return np.mean((soma[ok] / conta[ok] > 0.5) == y[ok])
""", lacuna="""
###################################################################################################
#  Exercício 5: floresta aleatória do zero

class Floresta:

  def __init__(self, B=300, max_features='sqrt', semente=0):
    self.B, self.max_features, self.semente = B, max_features, semente

  def fit(self, X, y):
    X, y = np.asarray(X), np.asarray(y)
    g = np.random.default_rng(self.semente)
    self.arvores, self.fora = [], []
    for b in range(self.B):
      dentro, fora = ...   # COMPLETE AQUI: uma reamostragem bootstrap
      arv = DecisionTreeClassifier(max_features=self.max_features, random_state=int(g.integers(1e9)))
      self.arvores.append(...)   # COMPLETE AQUI: treine a árvore só com os exemplos sorteados
      self.fora.append(fora)
    return self

  def probs_individuais(self, X):
    return np.array([a.predict_proba(np.asarray(X))[:, 1] for a in self.arvores])

  def predict_proba(self, X):
    return ...   # COMPLETE AQUI: a média das probabilidades das árvores

  def oob(self, X, y):
    X, y = np.asarray(X), np.asarray(y)
    soma, conta = np.zeros(len(X)), np.zeros(len(X))
    for arv, fora in zip(self.arvores, self.fora):
      soma[fora]  += arv.predict_proba(X[fora])[:, 1]
      conta[fora] += 1
    ok = conta > 0
    return np.mean((soma[ok] / conta[ok] > 0.5) == y[ok])
""")

cod("""
###################################################################################################
#  Bagging (todos os atributos) e floresta aleatória (sqrt dos atributos)

bagging  = Floresta(B=300, max_features=None,   semente=1).fit(X_tr, y_tr)
floresta = Floresta(B=300, max_features='sqrt', semente=2).fit(X_tr, y_tr)
rf_sk    = RandomForestClassifier(n_estimators=300, random_state=0, oob_score=True).fit(X_tr, y_tr)

print(f'{"modelo":22s} {"OOB":>6s} {"teste":>6s} {"AUC":>6s}')
for nome, m in [('Bagging do zero', bagging), ('Floresta do zero', floresta)]:
  s = m.predict_proba(X_te)
  print(f'{nome:22s} {m.oob(X_tr, y_tr):6.3f} {np.mean((s > 0.5) == y_te):6.3f} {metrics.roc_auc_score(y_te, s):6.3f}')
s = rf_sk.predict_proba(X_te)[:, 1]
print(f'{"RandomForest sklearn":22s} {rf_sk.oob_score_:6.3f} {np.mean((s > 0.5) == y_te):6.3f} {metrics.roc_auc_score(y_te, s):6.3f}')

assert metrics.roc_auc_score(y_te, floresta.predict_proba(X_te)) > 0.74
""")

cod("""
###################################################################################################
#  Quantas árvores? E quão correlacionadas elas são?

P_bag, P_rf = bagging.probs_individuais(X_te), floresta.probs_individuais(X_te)
B  = np.arange(1, 301)
acc_bag = [np.mean((P_bag[:b].mean(0) > 0.5) == y_te) for b in B]
acc_rf  = [np.mean((P_rf[:b].mean(0) > 0.5) == y_te) for b in B]
acc_uma = [np.mean((p > 0.5) == y_te) for p in P_bag]

def CorrelacaoMedia(P):
  C = np.corrcoef(P)
  return C[np.triu_indices_from(C, 1)].mean()

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].axhline(np.mean(acc_uma), color=CINZA, label='uma árvore funda (média)')
axs[0].axhline(1 - y_te.mean(), color='k', ls=':', label='linha de base')
axs[0].plot(B, acc_bag, color=LARANJA, label='bagging'); axs[0].plot(B, acc_rf, color=VERDE, label='floresta')
axs[0].set_xscale('log'); axs[0].set_xlabel('Número de árvores'); axs[0].set_ylabel('Acurácia no teste'); axs[0].legend()

for P, cor, nome in [(P_bag, LARANJA, 'bagging'), (P_rf, VERDE, 'floresta')]:
  C = np.corrcoef(P)[np.triu_indices(len(P), 1)]
  axs[1].hist(C, bins=50, color=cor, alpha=0.6, label=f'{nome}: média {C.mean():.2f}')
axs[1].set_xlabel('Correlação entre duas árvores'); axs[1].legend()
fig.tight_layout()
plt.show()
""")

####################################################################################################

md("# **O bootstrap também mede incerteza**")

md("""
O conjunto de teste tem só 192 pacientes. Se fossem outras 192, as métricas mudariam. Reamostrando o **teste** com reposição, vemos o quanto elas poderiam variar, sem treinar nada de novo.

Usamos as **mesmas** reamostragens para os dois modelos (amostras pareadas), para comparar de forma justa.
""")

ex(sol="""
###################################################################################################
#  Exercício 6: distribuição bootstrap de uma métrica para dois modelos, com reamostragens pareadas

def BootstrapMetrica(y, s1, s2, metrica, R=2000, semente=7):
  g = np.random.default_rng(semente)
  saida = []
  for _ in range(R):
    i = g.integers(0, len(y), len(y))
    if y[i].min() == y[i].max():                      # a AUC precisa das duas classes
      continue
    saida.append([metrica(y[i], s1[i]), metrica(y[i], s2[i])])
  return np.array(saida)
""", lacuna="""
###################################################################################################
#  Exercício 6: distribuição bootstrap de uma métrica para dois modelos, com reamostragens pareadas

def BootstrapMetrica(y, s1, s2, metrica, R=2000, semente=7):
  g = np.random.default_rng(semente)
  saida = []
  for _ in range(R):
    i = ...   # COMPLETE AQUI: uma reamostragem com reposição dos índices do teste
    if y[i].min() == y[i].max():                      # a AUC precisa das duas classes
      continue
    saida.append([metrica(y[i], s1[i]), metrica(y[i], s2[i])])
  return np.array(saida)
""")

cod("""
rasa   = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_tr, y_tr)
s_rasa = rasa.predict_proba(X_te)[:, 1]
s_rf   = floresta.predict_proba(X_te)

acuracia = lambda y, s: np.mean((s > 0.5) == y)
D_acc = BootstrapMetrica(y_te, s_rf, s_rasa, acuracia)
D_auc = BootstrapMetrica(y_te, s_rf, s_rasa, metrics.roc_auc_score)

fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, D, nome in [(axs[0], D_acc, 'Acurácia'), (axs[1], D_auc, 'AUC')]:
  ax.hist(D[:, 1], bins=40, color=LARANJA, alpha=0.6, label='árvore (prof. 3)')
  ax.hist(D[:, 0], bins=40, color=VERDE, alpha=0.6, label='floresta')
  ax.set_title(f'{nome}: floresta melhor em {np.mean(D[:, 0] > D[:, 1]):.0%} das reamostragens'); ax.legend()
  ic_rf, ic_ar = np.percentile(D[:, 0], [2.5, 97.5]), np.percentile(D[:, 1], [2.5, 97.5])
  print(f'{nome:9s} floresta IC95% [{ic_rf[0]:.2f}, {ic_rf[1]:.2f}]   árvore IC95% [{ic_ar[0]:.2f}, {ic_ar[1]:.2f}]')
plt.show()

assert np.mean(D_auc[:, 0] > D_auc[:, 1]) > 0.95
""")

md("""
**Para pensar:** na acurácia com limiar 0,5, floresta e árvore rasa empatam. Na AUC, a floresta vence em praticamente todas as reamostragens. A floresta **ordena** melhor os pacientes por risco, e isso só aparece com a métrica certa.
""")

####################################################################################################

md("# **Importância dos atributos**")

md(r"""
A importância por **impureza** (`feature_importances_`) soma quanto cada atributo reduziu a impureza nos nós da floresta, **no treino**. Ela favorece atributos contínuos, que oferecem muitos cortes possíveis.

A importância por **permutação** embaralha uma coluna do **teste** e mede quanto a métrica cai:

\begin{equation}
I_j = \text{AUC}(\mathbf{X}) - \text{AUC}\big(\mathbf{X} \text{ com a coluna } j \text{ embaralhada}\big)
\end{equation}

Para testar as duas, acrescentamos uma coluna de **ruído puro**, que não tem nada a ver com diabetes.
""")

ex(sol="""
###################################################################################################
#  Exercício 7: importância por permutação

def ImportanciaPermutacao(modelo, X, y, repeticoes=30, semente=0):
  g = np.random.default_rng(semente)
  X = np.asarray(X, dtype=float)
  base = metrics.roc_auc_score(y, modelo.predict_proba(X)[:, 1])
  imp = np.zeros(X.shape[1])
  for j in range(X.shape[1]):
    quedas = []
    for _ in range(repeticoes):
      Xp = X.copy()
      Xp[:, j] = g.permutation(Xp[:, j])               # quebra a relação da coluna j com o alvo
      quedas.append(base - metrics.roc_auc_score(y, modelo.predict_proba(Xp)[:, 1]))
    imp[j] = np.mean(quedas)
  return imp
""", lacuna="""
###################################################################################################
#  Exercício 7: importância por permutação

def ImportanciaPermutacao(modelo, X, y, repeticoes=30, semente=0):
  g = np.random.default_rng(semente)
  X = np.asarray(X, dtype=float)
  base = metrics.roc_auc_score(y, modelo.predict_proba(X)[:, 1])
  imp = np.zeros(X.shape[1])
  for j in range(X.shape[1]):
    quedas = []
    for _ in range(repeticoes):
      Xp = X.copy()
      Xp[:, j] = ...   # COMPLETE AQUI: embaralhe só a coluna j
      quedas.append(base - metrics.roc_auc_score(y, modelo.predict_proba(Xp)[:, 1]))
    imp[j] = np.mean(quedas)
  return imp
""")

cod("""
###################################################################################################
#  Floresta com uma coluna de ruído

g = np.random.default_rng(SEMENTE)
Xr_tr = np.c_[X_tr.values, g.normal(size=len(X_tr))]
Xr_te = np.c_[X_te.values, g.normal(size=len(X_te))]
nomes = list(X.columns) + ['Ruído']

rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xr_tr, y_tr)
impureza   = pd.Series(rf.feature_importances_, nomes)
permutacao = pd.Series(ImportanciaPermutacao(rf, Xr_te, y_te), nomes)

####### conferência com o scikit-learn

sk = permutation_importance(rf, Xr_te, y_te, n_repeats=30, random_state=0, scoring='roc_auc').importances_mean
print('Correlação com sklearn.inspection.permutation_importance:', np.corrcoef(permutacao, sk)[0, 1].round(3))

ordem = permutacao.sort_values().index
fig, axs = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
axs[0].barh(ordem, impureza[ordem], color=[ROSA if n == 'Ruído' else AZUL for n in ordem]); axs[0].set_title('Impureza (treino)')
axs[1].barh(ordem, permutacao[ordem], color=[ROSA if n == 'Ruído' else VERDE for n in ordem]); axs[1].set_title('Permutação (queda da AUC no teste)')
fig.tight_layout()
plt.show()

print('Posição do ruído pela impureza:  ', list(impureza.sort_values(ascending=False).index).index('Ruído') + 1, 'de', len(nomes))
print('Posição do ruído pela permutação:', list(permutacao.sort_values(ascending=False).index).index('Ruído') + 1, 'de', len(nomes))
""")

md("""
## **Os limites de uma floresta**

| A floresta ganha | A floresta perde |
|---|---|
| variância menor que a de uma árvore | a árvore que cabe num slide |
| escores finos, boa ordenação (AUC) | explicação direta para o decisor |
| validação OOB de graça | tempo e memória: 300 árvores |

E os **dados limitam tudo**: 768 mulheres Pima do Arizona. O modelo vale para outras populações? Só dados delas responderiam, e coletá-los custa tempo e dinheiro.

Na **Aula 7**, as árvores deixam de votar em paralelo e passam a trabalhar em **sequência**, cada uma corrigindo os erros da anterior: o *boosting*.
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Votantes desiguais.** Simule votantes com acertos (0,9; 0,6; 0,6; 0,6; 0,6). A maioria simples ainda é a melhor regra? Teste pesos proporcionais a $\\log\\frac{p}{1-p}$, a regra ótima para votantes independentes.
2.   **Os zeros importam?** Treine a floresta **sem** tratar os zeros. A diferença de AUC está dentro do intervalo bootstrap?
3.   **max_features.** Varie `max_features` de 1 a 8 e registre a acurácia OOB e a correlação média entre as árvores.
4.   **Projeto integrador (marco 4).** Auditoria dos dados do grupo (faltantes disfarçados, duplicatas, unidades, datas impossíveis), uma floresta comparada com a árvore do marco 3 e com a linha de base, com intervalo bootstrap para cada métrica, e a importância por permutação discutida com alguém do domínio.
""")

md("# **Referências**")

md("""
F. Galton. Vox populi. *Nature*, 75:450-451, 1907.

B. Efron. Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1979.

L. Breiman. Bagging predictors. *Machine Learning*, 24:123-140, 1996.

L. Breiman. Random forests. *Machine Learning*, 45:5-32, 2001.

C. Strobl et al. Bias in random forest variable importance measures. *BMC Bioinformatics*, 8:25, 2007.

https://scikit-learn.org/stable/modules/ensemble.html

https://scikit-learn.org/stable/modules/permutation_importance.html
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula04_{versao}.ipynb'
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
