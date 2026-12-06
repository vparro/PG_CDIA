####################################################################################################
#  Gera os notebooks da Aula 05 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula05.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula05', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula05/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 05 - Gradiente: o que é uma máquina aprender**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Escrever o custo da regressão logística a partir da **verossimilhança**.
2.   Derivar o **gradiente** à mão e conferi-lo por **diferenças finitas**.
3.   **Ver** a descida do gradiente no plano $(w, b)$, com três taxas de aprendizado.
4.   Entender por que a **escala** dos atributos muda a montanha, e usar **mini-lotes**.
5.   Treinar uma **regressão logística completa do zero** e conferir com o scikit-learn.
6.   Tratar **classes desbalanceadas**: pesos, limiar e calibração.

As células marcadas com **Exercício** têm uma lacuna e um `assert` que confirma se a resposta está correta.
""")

md("# **Bibliotecas e instalações**")

cod("""
###################################################################################################
#  Bibliotecas gerais

import math
import numpy as np
import pandas as pd

###################################################################################################
#  Bibliotecas gráficas

import matplotlib.pyplot as plt

###################################################################################################
#  Bibliotecas específicas - usadas para conferir o que fazemos do zero

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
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

md("## **Curvas de nível**")

cod("""
###################################################################################################
#  Desenha as curvas de nível de um custo J(w, b) numa grade

def CurvasDeNivel(custo, W, B, ax=None, n=16):
  ax = ax or plt.gca()
  WW, BB = np.meshgrid(W, B)
  J = np.array([[custo(w, b) for w in W] for b in B])
  niveis = J.min() + np.geomspace(0.002, J.max() - J.min(), n)
  ax.contour(WW, BB, J, levels=niveis, cmap='viridis', linewidths=0.8)
  ax.set_xlabel('w'); ax.set_ylabel('b'); ax.grid(False)
  return J
""")

####################################################################################################

md("# **Dados: vinho tinto**")

md("""
1599 vinhos tintos portugueses (*vinho verde*), com 11 medidas físico-químicas e a nota mediana de pelo menos três especialistas (0 a 10). Chamamos de **bom** o vinho com nota 7 ou mais.

**Fonte:** P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4):547-553, 2009. UCI Machine Learning Repository, licença CC BY 4.0. https://doi.org/10.24432/C56S3T
""")

cod("""
vinho = CarregaDados('vinho_tinto.csv')
y = (vinho['qualidade'] >= 7).astype(int).values
X = vinho.drop(columns='qualidade')

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)
print(f'Treino: {len(X_tr)}   Teste: {len(X_te)}   Bons: {y.mean():.1%}')
vinho.groupby(vinho['qualidade'] >= 7)['alcool'].describe()
""")

####################################################################################################

md("# **Da verossimilhança ao custo**")

md(r"""
Com um atributo, o teor alcoólico $x$, o modelo tem dois parâmetros:

\begin{equation}
\hat p_i = \sigma(w x_i + b) = \frac{1}{1 + e^{-(w x_i + b)}}
\end{equation}

Cada vinho é um lançamento de moeda com probabilidade $\hat p_i$ de ser bom (Aula 1). A verossimilhança é $\mathcal{L}(w, b) = \prod_i \hat p_i^{\,y_i} (1 - \hat p_i)^{1 - y_i}$, e maximizá-la é minimizar a **entropia cruzada** (Aula 3):

\begin{equation}
J(w, b) = -\frac{1}{n} \log \mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}\Big[ y_i \log \hat p_i + (1 - y_i)\log(1 - \hat p_i) \Big]
\end{equation}

**Cuidado numérico:** se $\hat p_i$ for exatamente 0 ou 1, o logaritmo explode. Limitamos $\hat p_i$ ao intervalo $[10^{-12},\, 1 - 10^{-12}]$.
""")

ex(sol="""
###################################################################################################
#  Exercício 1: sigmoide e entropia cruzada (com pesos opcionais, que usaremos no fim)

def Sigmoide(z):
  return 1 / (1 + np.exp(-z))

def Custo(theta, X, y, pesos=None):
  p = np.clip(Sigmoide(X @ theta), 1e-12, 1 - 1e-12)
  perda = -(y * np.log(p) + (1 - y) * np.log(1 - p))
  return np.mean(perda) if pesos is None else np.mean(pesos * perda)
""", lacuna="""
###################################################################################################
#  Exercício 1: sigmoide e entropia cruzada (com pesos opcionais, que usaremos no fim)

def Sigmoide(z):
  return ...   # COMPLETE AQUI

def Custo(theta, X, y, pesos=None):
  p = np.clip(Sigmoide(X @ theta), 1e-12, 1 - 1e-12)
  perda = ...   # COMPLETE AQUI: a perda de cada exemplo
  return np.mean(perda) if pesos is None else np.mean(pesos * perda)
""")

md(r"""
Para escrever tudo com matrizes, acrescentamos uma coluna de uns à matriz de atributos: $\mathbf{X} = [\,\mathbf{x} \;\; \mathbf{1}\,]$ e $\boldsymbol{\theta} = (w, b)$. Assim $z_i = \mathbf{x}_i^\top \boldsymbol{\theta}$.
""")

cod("""
###################################################################################################
#  Um atributo: álcool padronizado com a média e o desvio DO TREINO

media_alc, desvio_alc = X_tr['alcool'].mean(), X_tr['alcool'].std(ddof=0)
x1 = ((X_tr['alcool'] - media_alc) / desvio_alc).values
X1 = np.c_[x1, np.ones(len(x1))]

assert math.isclose(Sigmoide(0.0), 0.5)
assert math.isclose(Custo(np.zeros(2), X1, y_tr), math.log(2))        # palpite 0,5 para todos
print(f'Custo de chutar 0,5 para todos: {Custo(np.zeros(2), X1, y_tr):.4f} = log 2')
""")

md(r"""
## **O gradiente**

Pela regra da cadeia, com $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, a derivada da perda de um exemplo em relação a $z_i$ é simplesmente $\hat p_i - y_i$. Então

\begin{equation}
\nabla J(\boldsymbol{\theta}) = \frac{1}{n}\, \mathbf{X}^\top (\hat{\mathbf{p}} - \mathbf{y})
\qquad\Longleftrightarrow\qquad
\frac{\partial J}{\partial w} = \frac{1}{n}\sum_i (\hat p_i - y_i) x_i,
\quad
\frac{\partial J}{\partial b} = \frac{1}{n}\sum_i (\hat p_i - y_i)
\end{equation}

O gradiente é o **erro** ponderado pela entrada.
""")

ex(sol="""
###################################################################################################
#  Exercício 2: gradiente analítico

def Gradiente(theta, X, y, pesos=None):
  erro = Sigmoide(X @ theta) - y
  if pesos is not None:
    erro = pesos * erro
  return X.T @ erro / len(y)
""", lacuna="""
###################################################################################################
#  Exercício 2: gradiente analítico

def Gradiente(theta, X, y, pesos=None):
  erro = ...   # COMPLETE AQUI: p chapéu menos y
  if pesos is not None:
    erro = pesos * erro
  return ...   # COMPLETE AQUI: X transposta vezes o erro, dividido por n
""")

md(r"""
## **Conferindo o gradiente: diferenças finitas**

Toda derivada feita à mão merece uma conferência numérica. A **diferença central** tem erro da ordem de $h^2$:

\begin{equation}
\frac{\partial J}{\partial \theta_j} \approx \frac{J(\boldsymbol{\theta} + h\,\mathbf{e}_j) - J(\boldsymbol{\theta} - h\,\mathbf{e}_j)}{2h}
\end{equation}

onde $\mathbf{e}_j$ é o vetor com 1 na posição $j$ e 0 nas outras.
""")

ex(sol="""
###################################################################################################
#  Exercício 3: gradiente numérico

def GradienteNumerico(custo, theta, h=1e-6):
  g = np.zeros_like(theta, dtype=float)
  for j in range(len(theta)):
    e = np.zeros_like(theta, dtype=float); e[j] = h
    g[j] = (custo(theta + e) - custo(theta - e)) / (2 * h)
  return g
""", lacuna="""
###################################################################################################
#  Exercício 3: gradiente numérico

def GradienteNumerico(custo, theta, h=1e-6):
  g = np.zeros_like(theta, dtype=float)
  for j in range(len(theta)):
    e = np.zeros_like(theta, dtype=float); e[j] = h
    g[j] = ...   # COMPLETE AQUI: diferença central
  return g
""")

cod("""
for theta in [np.array([0.0, 0.0]), np.array([1.5, -3.0]), np.array([-0.7, 0.4])]:
  analitico = Gradiente(theta, X1, y_tr)
  numerico  = GradienteNumerico(lambda t: Custo(t, X1, y_tr), theta)
  print(f'theta = {theta}   analítico = {analitico.round(6)}   numérico = {numerico.round(6)}')
  assert np.allclose(analitico, numerico, atol=1e-6)
print('O gradiente confere.')
""")

####################################################################################################

md("# **A superfície de custo**")

cod("""
###################################################################################################
#  A montanha inteira: superfície em 3D e curvas de nível com as setas de -gradiente

W, B = np.linspace(-1, 3.5, 120), np.linspace(-4.5, 0.5, 120)
WW, BB = np.meshgrid(W, B)
J = np.array([[Custo(np.array([w, b]), X1, y_tr) for w in W] for b in B])

fig = plt.figure(figsize=(14, 5))
ax3 = fig.add_subplot(1, 2, 1, projection='3d')
ax3.plot_surface(WW, BB, J, cmap='viridis', alpha=0.9)
ax3.set_xlabel('w'); ax3.set_ylabel('b'); ax3.set_zlabel('J'); ax3.view_init(28, -125)

ax = fig.add_subplot(1, 2, 2)
CurvasDeNivel(lambda w, b: Custo(np.array([w, b]), X1, y_tr), W, B, ax)
Wq, Bq = np.meshgrid(np.linspace(-0.8, 3.3, 12), np.linspace(-4.2, 0.3, 12))
G = np.array([Gradiente(np.array([w, b]), X1, y_tr) for w, b in zip(Wq.ravel(), Bq.ravel())])
ax.quiver(Wq, Bq, -G[:, 0].reshape(Wq.shape), -G[:, 1].reshape(Wq.shape), color=AZUL, alpha=0.7)
ax.set_title('Curvas de nível e -gradiente')
plt.show()
""")

####################################################################################################

md("# **Descida do gradiente**")

md(r"""
\begin{equation}
\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k - \eta\, \nabla J(\boldsymbol{\theta}_k)
\end{equation}

A função devolve o **caminho** inteiro, para podermos desenhá-lo.
""")

ex(sol="""
###################################################################################################
#  Exercício 4: descida do gradiente

def DescidaGradiente(theta0, X, y, eta, passos, pesos=None):
  theta = np.array(theta0, dtype=float)
  caminho = [theta.copy()]
  for _ in range(passos):
    theta = theta - eta * Gradiente(theta, X, y, pesos)
    caminho.append(theta.copy())
  return np.array(caminho)
""", lacuna="""
###################################################################################################
#  Exercício 4: descida do gradiente

def DescidaGradiente(theta0, X, y, eta, passos, pesos=None):
  theta = np.array(theta0, dtype=float)
  caminho = [theta.copy()]
  for _ in range(passos):
    theta = ...   # COMPLETE AQUI: um passo contra o gradiente
    caminho.append(theta.copy())
  return np.array(caminho)
""")

cod("""
###################################################################################################
#  Conferência com o scikit-learn (C = infinito: sem regularização)

ref = LogisticRegression(C=np.inf).fit(x1[:, None], y_tr)
theta_ref = np.array([ref.coef_[0, 0], ref.intercept_[0]])
caminho = DescidaGradiente([0, 0], X1, y_tr, eta=3.0, passos=500)
print('Descida do gradiente:', caminho[-1].round(4), '   scikit-learn:', theta_ref.round(4))
assert np.allclose(caminho[-1], theta_ref, atol=1e-3)
""")

md("## **O tamanho do passo**")

cod("""
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
custo1 = lambda w, b: Custo(np.array([w, b]), X1, y_tr)
for ax, eta in zip(axs, [0.3, 3.0, 12.0]):
  CurvasDeNivel(custo1, W, B, ax)
  cam = DescidaGradiente([-0.5, 0.0], X1, y_tr, eta, 40)
  ax.plot(cam[:, 0], cam[:, 1], 'o-', color=ROSA, ms=3)
  ax.plot(*theta_ref, '*', color=VERDE, ms=14)
  ax.set_xlim(-1, 3.5); ax.set_ylim(-4.5, 0.5)
  ax.set_title(f'eta = {eta}: J final = {Custo(cam[-1], X1, y_tr):.4f}')
plt.show()
""")

md(r"""
**Para pensar:** com $\eta = 12$ o caminho passa do vale e volta. Para custos suaves, a descida é estável quando $\eta < 2/\lambda_{\max}$, onde $\lambda_{\max}$ é o maior autovalor da **hessiana** $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top \operatorname{diag}\big(\hat p_i(1 - \hat p_i)\big)\mathbf{X}$. Vamos calcular:
""")

cod("""
p_ref = Sigmoide(X1 @ theta_ref)
H = X1.T @ (X1 * (p_ref * (1 - p_ref))[:, None]) / len(y_tr)
lam = np.linalg.eigvalsh(H)
print(f'Autovalores da hessiana no mínimo: {lam.round(4)}')
print(f'Limite de estabilidade perto do mínimo: eta < 2 / {lam.max():.4f} = {2 / lam.max():.1f}')
""")

####################################################################################################

md("# **A escala dos atributos muda a montanha**")

md("""
Com o álcool em % (de 8 a 15), $w$ e $b$ se compensam e o vale vira uma **calha** estreita e comprida. O maior passo estável é pequeno demais para andar ao longo dela.

O material anterior padronizava **antes** de separar o teste (`StandardScaler().fit_transform(X)` e depois `train_test_split`): a média e o desvio do teste vazavam para o treino. Aqui a média e o desvio vêm **só do treino**.
""")

cod("""
###################################################################################################
#  Álcool em % vs. álcool padronizado

xb = X_tr['alcool'].values
Xb = np.c_[xb, np.ones(len(xb))]
ref_b = LogisticRegression(C=np.inf, max_iter=10000).fit(xb[:, None], y_tr)

for nome, Xm in [('álcool em %', Xb), ('álcool padronizado', X1)]:
  autoval = np.linalg.eigvalsh(Xm.T @ Xm / len(Xm))
  print(f'{nome:20s} razão entre o maior e o menor autovalor de XtX/n: {autoval.max() / autoval.min():10.1f}')

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
cam_b = DescidaGradiente([0, 0], Xb, y_tr, eta=0.1, passos=300)
CurvasDeNivel(lambda w, b: Custo(np.array([w, b]), Xb, y_tr), np.linspace(-0.5, 2, 120), np.linspace(-22, 4, 120), axs[0], n=20)
axs[0].plot(cam_b[:, 0], cam_b[:, 1], color=ROSA); axs[0].plot(ref_b.coef_[0, 0], ref_b.intercept_[0], '*', color=VERDE, ms=14)
axs[0].set_title(f'Álcool em %: 300 passos, J = {Custo(cam_b[-1], Xb, y_tr):.3f}')

cam_s = DescidaGradiente([0, 0], X1, y_tr, eta=3.0, passos=300)
CurvasDeNivel(custo1, W, B, axs[1])
axs[1].plot(cam_s[:, 0], cam_s[:, 1], color=ROSA); axs[1].plot(*theta_ref, '*', color=VERDE, ms=14)
axs[1].set_title(f'Álcool padronizado: 300 passos, J = {Custo(cam_s[-1], X1, y_tr):.3f}')
plt.show()
""")

####################################################################################################

md("# **Mini-lotes: o gradiente estocástico**")

md(r"""
Em vez de usar todos os $n$ exemplos a cada passo, usamos um **mini-lote** sorteado de $m$ exemplos. O gradiente do mini-lote é uma estimativa **sem viés** do gradiente completo, só que ruidosa:

\begin{equation}
\mathbb{E}\Big[\frac{1}{m}\mathbf{X}_{\mathcal{B}}^\top(\hat{\mathbf{p}}_{\mathcal{B}} - \mathbf{y}_{\mathcal{B}})\Big] = \nabla J(\boldsymbol{\theta})
\end{equation}

Uma **época** é uma passada completa pelos dados.
""")

cod("""
###################################################################################################
#  Descida com mini-lotes

def DescidaMiniLotes(theta0, X, y, eta, epocas, tamanho=32, semente=1):
  g = np.random.default_rng(semente)
  theta = np.array(theta0, dtype=float); caminho = [theta.copy()]
  for _ in range(epocas):
    ordem = g.permutation(len(y))
    for k in range(0, len(y), tamanho):
      i = ordem[k:k + tamanho]
      theta = theta - eta * Gradiente(theta, X[i], y[i])
      caminho.append(theta.copy())
  return np.array(caminho)

cam_m = DescidaMiniLotes([-0.5, 0], X1, y_tr, eta=0.5, epocas=8)
cam_c = DescidaGradiente([-0.5, 0], X1, y_tr, eta=3.0, passos=8)

fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
CurvasDeNivel(custo1, W, B, axs[0])
axs[0].plot(cam_m[:, 0], cam_m[:, 1], color=LARANJA, lw=0.8, label='mini-lotes de 32')
axs[0].plot(cam_c[:, 0], cam_c[:, 1], 'o-', color=AZUL, label='lote completo'); axs[0].legend()
passos_por_epoca = math.ceil(len(y_tr) / 32)
axs[1].plot(np.arange(len(cam_m)) / passos_por_epoca, [Custo(t, X1, y_tr) for t in cam_m], color=LARANJA, label='mini-lotes de 32')
axs[1].plot(range(len(cam_c)), [Custo(t, X1, y_tr) for t in cam_c], 'o-', color=AZUL, label='lote completo')
axs[1].set_xlabel('Épocas'); axs[1].set_ylabel('J'); axs[1].legend()
plt.show()
""")

####################################################################################################

md("# **Regressão logística completa do zero**")

md("""
Agora com os **11 atributos**, padronizados com a média e o desvio do treino. O mesmo código serve: o gradiente $\\frac{1}{n}\\mathbf{X}^\\top(\\hat{\\mathbf{p}} - \\mathbf{y})$ não sabe quantas colunas $\\mathbf{X}$ tem.
""")

ex(sol="""
###################################################################################################
#  Exercício 5: padronização com o treino e o modelo completo

media, desvio = X_tr.mean(), X_tr.std(ddof=0)
Z_tr = np.c_[((X_tr - media) / desvio).values, np.ones(len(X_tr))]
Z_te = np.c_[((X_te - media) / desvio).values, np.ones(len(X_te))]
""", lacuna="""
###################################################################################################
#  Exercício 5: padronização com o treino e o modelo completo

media, desvio = ...   # COMPLETE AQUI: média e desvio (ddof=0) de cada coluna, de qual conjunto?
Z_tr = np.c_[((X_tr - media) / desvio).values, np.ones(len(X_tr))]
Z_te = np.c_[((X_te - media) / desvio).values, np.ones(len(X_te))]
""")

cod("""
cam = DescidaGradiente(np.zeros(Z_tr.shape[1]), Z_tr, y_tr, eta=2.0, passos=20000)
theta_nos = cam[-1]
sk = LogisticRegression(C=np.inf, max_iter=10000).fit(Z_tr[:, :-1], y_tr)
theta_sk = np.r_[sk.coef_[0], sk.intercept_]

print(f'Maior diferença entre os coeficientes: {np.abs(theta_nos - theta_sk).max():.4f}')
assert np.allclose(theta_nos, theta_sk, atol=0.02)

coef = pd.Series(theta_nos[:-1], X.columns).sort_values()
coef.plot.barh(color=[ROSA if c < 0 else AZUL for c in coef]); plt.title('Coeficientes (atributos padronizados)')
plt.show()
""")

####################################################################################################

md("# **Classes desbalanceadas**")

md(r"""
Só 13,6% dos vinhos são bons. Com o limiar 0,5, o modelo acha poucos deles. Uma correção comum é dar **pesos** às classes, multiplicando o custo de cada exemplo pela raridade da sua classe:

\begin{equation}
J_{\text{pesos}} = -\frac{1}{n}\sum_i \omega_{y_i}\Big[y_i \log \hat p_i + (1 - y_i)\log(1 - \hat p_i)\Big],
\qquad
\omega_c = \frac{n}{2\, n_c}
\end{equation}

O gradiente tem a mesma forma, com os pesos multiplicando o erro. As nossas funções `Custo` e `Gradiente` já aceitam `pesos`.
""")

ex(sol="""
###################################################################################################
#  Exercício 6: pesos balanceados e o modelo com pesos

n1, n0 = y_tr.sum(), len(y_tr) - y_tr.sum()
omega  = np.where(y_tr == 1, len(y_tr) / (2 * n1), len(y_tr) / (2 * n0))

theta_pesos = DescidaGradiente(np.zeros(Z_tr.shape[1]), Z_tr, y_tr, eta=2.0, passos=20000, pesos=omega)[-1]
""", lacuna="""
###################################################################################################
#  Exercício 6: pesos balanceados e o modelo com pesos

n1, n0 = y_tr.sum(), len(y_tr) - y_tr.sum()
omega  = ...   # COMPLETE AQUI: n/(2 n1) para os bons e n/(2 n0) para os outros

theta_pesos = DescidaGradiente(np.zeros(Z_tr.shape[1]), Z_tr, y_tr, eta=2.0, passos=20000, pesos=omega)[-1]
""")

cod("""
sk_pesos = LogisticRegression(C=np.inf, max_iter=10000, class_weight='balanced').fit(Z_tr[:, :-1], y_tr)
assert np.allclose(theta_pesos, np.r_[sk_pesos.coef_[0], sk_pesos.intercept_], atol=0.02)

p_sem, p_com = Sigmoide(Z_te @ theta_nos), Sigmoide(Z_te @ theta_pesos)

def Resumo(nome, p, limiar=0.5):
  pred = (p > limiar).astype(int)
  print(f'{nome:28s} acurácia {np.mean(pred == y_te):.3f}  revocação {metrics.recall_score(y_te, pred):.2f}  '
        f'precisão {metrics.precision_score(y_te, pred):.2f}  AUC {metrics.roc_auc_score(y_te, p):.3f}  P média {p.mean():.3f}')

print(f'Linha de base: {1 - y_te.mean():.3f}   taxa real de bons no teste: {y_te.mean():.3f}')
Resumo('Sem pesos, limiar 0,5', p_sem)
Resumo('Com pesos, limiar 0,5', p_com)
""")

md(r"""
## **Pesos ou limiar? Bayes responde**

As AUCs são quase iguais: os pesos **não trazem informação nova**, só mudam onde o modelo põe a fronteira. Pelo teorema de Bayes (Aula 2), as chances *a posteriori* são a razão de verossimilhanças vezes as chances *a priori*:

\begin{equation}
\frac{P(1 \mid \mathbf{x})}{P(0 \mid \mathbf{x})} = \frac{p(\mathbf{x} \mid 1)}{p(\mathbf{x} \mid 0)} \cdot \frac{P(1)}{P(0)}
\quad\Longrightarrow\quad
\log\text{-chances} = \underbrace{\mathbf{w}^\top\mathbf{x}}_{\text{dados}} + \underbrace{b}_{\text{inclui a priori}}
\end{equation}

Os pesos fazem o modelo agir como se a priori fosse $\omega_1 n_1 / (\omega_0 n_0) = 1$, ou seja, multiplicam as chances *a priori* por $n_0 / n_1$. Esperamos

\begin{equation}
b_{\text{pesos}} \approx b + \log\frac{n_0}{n_1}
\end{equation}

e o mesmo efeito se obtém **sem pesos**, baixando o limiar para $n_1 / (n_0 + n_1)$.
""")

ex(sol="""
###################################################################################################
#  Exercício 7: deslocamento do intercepto e limiar equivalente

deslocamento = theta_pesos[-1] - theta_nos[-1]
previsto     = np.log(n0 / n1)
limiar_equiv = n1 / (n0 + n1)
""", lacuna="""
###################################################################################################
#  Exercício 7: deslocamento do intercepto e limiar equivalente

deslocamento = ...   # COMPLETE AQUI: intercepto com pesos menos intercepto sem pesos
previsto     = ...   # COMPLETE AQUI: log(n0/n1)
limiar_equiv = ...   # COMPLETE AQUI: a fração de bons no treino
""")

cod("""
print(f'Deslocamento do intercepto: medido {deslocamento:.2f}, previsto {previsto:.2f}')
Resumo(f'Sem pesos, limiar {limiar_equiv:.3f}', p_sem, limiar_equiv)
concorda = np.mean((p_sem > limiar_equiv) == (p_com > 0.5))
print(f'Concordância entre "sem pesos com limiar {limiar_equiv:.3f}" e "com pesos com limiar 0,5": {concorda:.1%}')
assert abs(deslocamento - previsto) < 0.3 and concorda > 0.95
""")

md("""
## **Calibração: as probabilidades ainda são probabilidades?**

Agrupamos os vinhos do teste por faixa de probabilidade prevista e comparamos com a fração real de bons em cada faixa. Um modelo **calibrado** fica sobre a diagonal.
""")

cod("""
fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
b = np.linspace(0, 1, 26)
for ax, p, nome in [(axs[0], p_sem, 'Sem pesos'), (axs[1], p_com, 'Com pesos')]:
  ax.hist(p[y_te == 0], bins=b, color=ROSA, alpha=0.6, label='não bom')
  ax.hist(p[y_te == 1], bins=b, color=AZUL, alpha=0.8, label='bom')
  ax.axvline(0.5, color='k', ls='--'); ax.set_title(nome); ax.set_xlabel('p chapéu'); ax.legend()

for p, cor, nome in [(p_sem, LARANJA, 'sem pesos'), (p_com, VERDE, 'com pesos'),
                     (Sigmoide(Z_te @ (theta_pesos - np.r_[np.zeros(11), previsto])), AZUL, 'com pesos, intercepto corrigido')]:
  q = np.quantile(p, np.linspace(0, 1, 9)); k = np.clip(np.digitize(p, q[1:-1]), 0, 7)
  axs[2].plot([p[k == i].mean() for i in range(8)], [y_te[k == i].mean() for i in range(8)], 'o-', color=cor, label=nome)
axs[2].plot([0, 1], [0, 1], ':', color=CINZA); axs[2].set_xlabel('Probabilidade prevista'); axs[2].set_ylabel('Fração real de bons')
axs[2].legend(); axs[2].set_title('Calibração')
plt.show()
""")

md("""
**O que fazer com classes desbalanceadas:**

1.   Escolha a **métrica** antes do modelo (Aula 2).
2.   Treine o modelo **normal**, com probabilidades calibradas.
3.   Escolha o **limiar pelo custo do erro**, na validação (Aulas 2 e 3).
4.   Pesos, sobreamostragem e SMOTE **descalibram** as probabilidades. Se a decisão usa o risco, corrija o intercepto ou evite.

## **Os limites da descida do gradiente**

*   Ela só vê o chão sob os pés: em custos **não convexos** (redes neurais), o ponto de partida decide o vale.
*   Taxa, tamanho do lote e número de passos são **hiperparâmetros** que precisam de validação.
*   Ela minimiza o custo que você **escreveu**, não o que você queria. O custo precisa refletir o custo do erro do negócio.
*   Na **Aula 7**, o *gradient boosting* usa o mesmo gradiente, mas em vez de mover parâmetros, cada nova árvore aprende $-\\nabla J$.
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Dois atributos.** Com álcool e sulfatos, o custo tem três parâmetros ($w_1, w_2, b$). Fixe $b$ no ótimo e desenhe as curvas de nível em $(w_1, w_2)$ com a trajetória da descida.
2.   **Momento.** Implemente $\\mathbf{v}_{k+1} = \\beta \\mathbf{v}_k + \\nabla J$, $\\boldsymbol{\\theta}_{k+1} = \\boldsymbol{\\theta}_k - \\eta \\mathbf{v}_{k+1}$, com $\\beta = 0{,}9$. Ele ajuda na calha do álcool em %?
3.   **Regularização.** Acrescente $\\frac{\\lambda}{2}\\|\\mathbf{w}\\|^2$ ao custo (sem penalizar $b$). Como fica o gradiente? O que acontece com os coeficientes quando $\\lambda$ cresce?
4.   **Projeto integrador (marco 5).** Qual custo o modelo do grupo minimiza, e ele reflete o custo do erro do marco 2? Se as classes forem desbalanceadas, comparem o modelo normal com limiar escolhido pelo custo e o modelo com pesos, e mostrem a curva de calibração.
""")

md("# **Referências**")

md("""
P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4), 2009.

L. Bottou, F. Curtis, J. Nocedal. Optimization methods for large-scale machine learning. *SIAM Review*, 60(2), 2018.

R. van den Goorbergh, M. van Smeden, D. Timmerman, B. Van Calster. The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9), 2022.

C. Elkan. The foundations of cost-sensitive learning. *IJCAI*, 2001.

https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

https://scikit-learn.org/stable/modules/calibration.html
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula05_{versao}.ipynb'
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
