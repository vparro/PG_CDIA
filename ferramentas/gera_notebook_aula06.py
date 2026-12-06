####################################################################################################
#  Gera os notebooks da Aula 06 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula06.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula06', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula06/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 06 - Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Modelar a altura da voz como uma **mistura de gaussianas** com um grupo escondido.
2.   Escrever o algoritmo **EM do zero**: o passo E é o teorema de Bayes, o passo M é uma média ponderada.
3.   Escolher o número de grupos com **AIC** e **BIC**, contando os parâmetros à mão.
4.   Usar gaussianas como **classificador gerativo** das vogais, separando treino e teste **por falante**.
5.   Escrever o **PCA do zero** com autovetores.
6.   Classificar **dígitos** com uma mistura por classe e ver a **maldição da dimensionalidade**.
7.   Fazer o modelo **imaginar** dígitos novos.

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
from matplotlib.patches import Ellipse

###################################################################################################
#  Bibliotecas específicas - usadas para conferir o que fazemos do zero

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
""")

cod("""
###################################################################################################
#  Padrão visual dos gráficos

AZUL, LARANJA, ROSA, VERDE, CINZA = '#1f77d0', '#f28e1c', '#e0457b', '#3a9d23', '#7f7f7f'
CORES10 = plt.cm.tab10.colors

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

md("## **Elipses de uma covariância**")

md(r"""
A covariância $\boldsymbol{\Sigma}$ de uma gaussiana em 2D é uma elipse. Pela decomposição $\boldsymbol{\Sigma} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$, os **autovetores** dão as direções dos eixos e as raízes dos **autovalores** dão os desvios em cada direção.

O notebook antigo chamava `plot_gmm` sem defini-la, e passava o ângulo da elipse por posição, o que não funciona nas versões atuais do Matplotlib (é preciso `angle=`).
""")

cod("""
###################################################################################################
#  Elipse de n desvios a partir da média e da covariância

def DesenhaElipse(media, cov, ax=None, n=2.0, **kwargs):
  ax = ax or plt.gca()
  autovalores, autovetores = np.linalg.eigh(cov)                     # ordem crescente
  angulo = np.degrees(np.arctan2(autovetores[1, 1], autovetores[0, 1]))
  ax.add_patch(Ellipse(media, 2 * n * np.sqrt(autovalores[1]), 2 * n * np.sqrt(autovalores[0]),
                       angle=angulo, fill=False, **kwargs))
""")

####################################################################################################

md("# **Dados: as vogais de Peterson e Barney**")

md("""
76 falantes do inglês americano (33 homens, 28 mulheres, 15 crianças), cada um dizendo 10 palavras do tipo h_d (*heed, hid, head, had, hud, hod, hawed, hood, who'd, heard*) duas vezes. Para cada gravação: a frequência fundamental `f0` (a altura da voz) e os formantes `f1`, `f2`, `f3` (as ressonâncias do trato vocal), em Hz.

**Fonte:** G. E. Peterson, H. L. Barney. Control methods used in a study of the vowels. *Journal of the Acoustical Society of America*, 24(2):175-184, 1952. Distribuído no pacote R `phonTools` (S. Barreda), licença BSD.
""")

cod("""
vogais = CarregaDados('vogais_peterson_barney.csv')
f0 = vogais['f0'].values.astype(float)
print(vogais.shape)
print(vogais.groupby('tipo')['falante'].nunique())
vogais.head()
""")

cod("""
###################################################################################################
#  O que o algoritmo vê e o que está escondido

b = np.arange(80, 360, 6)
fig, axs = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
axs[0].hist(f0, bins=b, color=CINZA); axs[0].set_title('O que o algoritmo vê'); axs[0].set_xlabel('f0 (Hz)')
TIPOS = [('homem', AZUL), ('mulher', ROSA), ('crianca', LARANJA)]
axs[1].hist([f0[vogais['tipo'] == t] for t, _ in TIPOS], bins=b, stacked=True, color=[c for _, c in TIPOS], label=[t for t, _ in TIPOS])
axs[1].set_title('O que está escondido'); axs[1].set_xlabel('f0 (Hz)'); axs[1].legend()
plt.show()
""")

####################################################################################################

md("# **O modelo de mistura e o algoritmo EM**")

md(r"""
Uma história de como os dados nasceram: sorteie o grupo $z$ com probabilidades $\pi_1, \dots, \pi_K$ (um dado viciado de $K$ faces, como na Aula 1); dado o grupo, sorteie a voz de $\mathcal{N}(\mu_k, \sigma_k^2)$. Somando sobre o grupo que não vemos:

\begin{equation}
p(x) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x \mid \mu_k, \sigma_k^2),
\qquad
\log \mathcal{L} = \sum_{i=1}^{n} \log \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)
\end{equation}

O **log de uma soma** não tem máximo em fórmula fechada. O **EM** alterna dois problemas fáceis:

**Passo E**: a responsabilidade do grupo $k$ pelo ponto $i$ é a posteriori de Bayes (Aula 2):

\begin{equation}
r_{ik} = P(z_i = k \mid x_i) = \frac{\pi_k\, \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)}{\sum_{j} \pi_j\, \mathcal{N}(x_i \mid \mu_j, \sigma_j^2)}
\end{equation}

**Passo M**: médias e variâncias ponderadas pelas responsabilidades:

\begin{equation}
N_k = \sum_i r_{ik},\qquad
\pi_k = \frac{N_k}{n},\qquad
\mu_k = \frac{1}{N_k}\sum_i r_{ik}\, x_i,\qquad
\sigma_k^2 = \frac{1}{N_k}\sum_i r_{ik}\, (x_i - \mu_k)^2
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 1: passo E - responsabilidades (n x K)

def PassoE(x, pi, mu, sd):
  dens = pi * stats.norm.pdf(x[:, None], mu, sd)        # pi_k N(x_i | mu_k, sd_k)
  return dens / dens.sum(axis=1, keepdims=True)
""", lacuna="""
###################################################################################################
#  Exercício 1: passo E - responsabilidades (n x K)

def PassoE(x, pi, mu, sd):
  dens = ...   # COMPLETE AQUI: matriz n x K com pi_k N(x_i | mu_k, sd_k)  (dica: x[:, None])
  return ...   # COMPLETE AQUI: normalize cada linha para somar 1
""")

cod("""
r = PassoE(np.array([100.0, 300.0]), np.array([0.5, 0.5]), np.array([100.0, 300.0]), np.array([20.0, 20.0]))
assert np.allclose(r.sum(axis=1), 1) and r[0, 0] > 0.99 and r[1, 1] > 0.99
print(r.round(4))
""")

ex(sol="""
###################################################################################################
#  Exercício 2: passo M - estimativas ponderadas

def PassoM(x, r):
  Nk = r.sum(axis=0)
  pi = Nk / len(x)
  mu = (r * x[:, None]).sum(axis=0) / Nk
  sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(axis=0) / Nk)
  return pi, mu, sd
""", lacuna="""
###################################################################################################
#  Exercício 2: passo M - estimativas ponderadas

def PassoM(x, r):
  Nk = r.sum(axis=0)
  pi = ...   # COMPLETE AQUI
  mu = ...   # COMPLETE AQUI: média ponderada por r
  sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(axis=0) / Nk)
  return pi, mu, sd
""")

cod("""
####### Com responsabilidades 0/1, o passo M é a média e o desvio de cada grupo

x_teste = np.array([1.0, 2.0, 3.0, 10.0, 12.0])
r_teste = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
pi_t, mu_t, sd_t = PassoM(x_teste, r_teste)
assert np.allclose(pi_t, [0.6, 0.4]) and np.allclose(mu_t, [2, 11]) and np.allclose(sd_t, [np.std([1, 2, 3]), 1])
print('Passo M: ok')
""")

md(r"""
## **O EM à mão: 8 vozes, 2 grupos**

O mesmo exemplo dos slides. Oito alturas de voz, dois grupos escondidos e um chute ruim de propósito: $\mu = (140, 170)$, $\sigma = (30, 30)$, $\pi = (0{,}5;\ 0{,}5)$. Acompanhe, iteração por iteração, como a voz de **160 Hz** muda de grupo.
""")

cod("""
###################################################################################################
#  EM à mão com as suas funções PassoE e PassoM

x8 = np.array([100, 115, 125, 160, 195, 210, 225, 250.0])
pi8, mu8, sd8 = np.array([0.5, 0.5]), np.array([140.0, 170.0]), np.array([30.0, 30.0])

for it in range(1, 11):
  r8 = PassoE(x8, pi8, mu8, sd8)
  pi8, mu8, sd8 = PassoM(x8, r8)
  if it in (1, 2, 5, 10):
    print(f'---------- iteração {it}')
    print(pd.DataFrame({'f0': x8, 'r_grupo1': r8[:, 0], 'r_grupo2': r8[:, 1]}).round(3).to_string(index=False))
    print(f'mu = {mu8.round(1)}   sd = {sd8.round(1)}   pi = {pi8.round(3)}')

####### A decisão: posteriori do grupo 1 para vozes novas

for nova in [130, 145, 170]:
  print(f'voz nova de {nova} Hz: P(grupo 1) = {PassoE(np.array([nova]), pi8, mu8, sd8)[0, 0]:.2f}')
""")

ex(sol="""
###################################################################################################
#  Exercício 3: EM completo, guardando a log-verossimilhança

def LogVeross(x, pi, mu, sd):
  return np.sum(np.log((pi * stats.norm.pdf(x[:, None], mu, sd)).sum(axis=1)))

def EM(x, pi, mu, sd, iteracoes=300, tol=1e-8):
  historico = [LogVeross(x, pi, mu, sd)]
  for _ in range(iteracoes):
    r = PassoE(x, pi, mu, sd)
    pi, mu, sd = PassoM(x, r)
    historico.append(LogVeross(x, pi, mu, sd))
    if historico[-1] - historico[-2] < tol:
      break
  return pi, mu, sd, np.array(historico)
""", lacuna="""
###################################################################################################
#  Exercício 3: EM completo, guardando a log-verossimilhança

def LogVeross(x, pi, mu, sd):
  return np.sum(np.log((pi * stats.norm.pdf(x[:, None], mu, sd)).sum(axis=1)))

def EM(x, pi, mu, sd, iteracoes=300, tol=1e-8):
  historico = [LogVeross(x, pi, mu, sd)]
  for _ in range(iteracoes):
    r = ...                    # COMPLETE AQUI: passo E
    pi, mu, sd = ...           # COMPLETE AQUI: passo M
    historico.append(LogVeross(x, pi, mu, sd))
    if historico[-1] - historico[-2] < tol:
      break
  return pi, mu, sd, np.array(historico)
""")

cod("""
pi, mu, sd, hist = EM(f0, np.array([1/3, 1/3, 1/3]), np.array([100.0, 180.0, 300.0]), np.array([40.0, 40.0, 40.0]))

assert np.all(np.diff(hist) > -1e-9)                                  # EM nunca diminui log L
sk = GaussianMixture(3, n_init=5, random_state=0).fit(f0[:, None])
logL_sk = sk.score(f0[:, None]) * len(f0)
assert hist[-1] >= logL_sk - 1.0                                      # pelo menos tão bom quanto o sklearn
print(f'log L nosso: {hist[-1]:.1f}   log L do sklearn: {logL_sk:.1f}   médias do sklearn: {np.sort(sk.means_.ravel()).round(1)}')

print(f'Parou após {len(hist) - 1} iterações (ganho na última: {hist[-1] - hist[-2]:.1e}).  log L = {hist[-1]:.1f}')
real = vogais.groupby('tipo')['f0'].agg(['mean', 'std', 'size'])
for k in np.argsort(mu):
  print(f'componente: média {mu[k]:6.1f} Hz  desvio {sd[k]:5.1f}  peso {pi[k]:.2f}')
print(real.assign(peso=real['size'] / len(f0)).round(2))

g = np.linspace(70, 370, 400)
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
axs[0].plot(hist, 'o-', ms=2); axs[0].set_xlabel('Iteração'); axs[0].set_ylabel('log L')
axs[1].hist(f0, bins=b, density=True, color='lightgray')
for k, cor in zip(np.argsort(mu), [AZUL, ROSA, LARANJA]):
  axs[1].plot(g, pi[k] * stats.norm.pdf(g, mu[k], sd[k]), color=cor, lw=2)
axs[1].plot(g, (pi * stats.norm.pdf(g[:, None], mu, sd)).sum(1), 'k--')
axs[1].set_xlabel('f0 (Hz)')
plt.show()
""")

md("""
**Para pensar:** o EM recuperou médias próximas das reais **sem nunca ver os rótulos**. Repare no peso das crianças: o modelo dá a elas mais gravações do que de fato têm, porque não consegue separar bem crianças de mulheres agudas.

**Superfície plana:** o scikit-learn para mais cedo (tolerância padrão de `1e-3` na média por ponto) e chega a médias diferentes com log L quase igual. Quando soluções bem diferentes explicam os dados quase igualmente bem, os parâmetros individuais **não são bem determinados**: é o mesmo recado do BIC logo abaixo.

**Experimente:** rode o `EM` com `iteracoes=3000`. Ele ainda sobe um pouco o log L (para cerca de -8080.7), mas a terceira componente vira uma gaussiana estreita em 213 Hz com peso 0.09, e outra larga engole mulheres e crianças. Mais verossimilhança não quer dizer grupos mais significativos.

**O K-means** é um caso particular do EM: variâncias iguais e esféricas, pesos iguais e responsabilidades duras (0 ou 1).
""")

####################################################################################################

md("# **Quantos grupos? AIC e BIC**")

md(r"""
Mais componentes sempre aumentam $\log \mathcal{L}$. Cobramos pelos $p$ parâmetros:

\begin{equation}
\text{AIC} = 2p - 2\log\hat{\mathcal{L}},
\qquad
\text{BIC} = p\log n - 2\log\hat{\mathcal{L}}
\end{equation}

Em 1D, cada componente tem uma média e um desvio, e os $K$ pesos somam 1: $p = K + K + (K - 1) = 3K - 1$. O BIC aproxima $-2\log$ da **evidência** $p(\text{dados} \mid K)$ do teorema de Bayes.
""")

ex(sol="""
###################################################################################################
#  Exercício 4: AIC e BIC à mão

def AIC_BIC(logL, K, n):
  p = 3 * K - 1
  return 2 * p - 2 * logL, p * np.log(n) - 2 * logL
""", lacuna="""
###################################################################################################
#  Exercício 4: AIC e BIC à mão

def AIC_BIC(logL, K, n):
  p = ...   # COMPLETE AQUI: número de parâmetros de uma mistura 1D com K componentes
  return 2 * p - 2 * logL, p * np.log(n) - 2 * logL
""")

cod("""
Ks = range(1, 7)
tabela = []
for K in Ks:
  m = GaussianMixture(K, n_init=5, random_state=0).fit(f0[:, None])
  logL = m.score(f0[:, None]) * len(f0)                   # score é a média por ponto
  aic, bic = AIC_BIC(logL, K, len(f0))
  assert math.isclose(aic, m.aic(f0[:, None]), rel_tol=1e-6) and math.isclose(bic, m.bic(f0[:, None]), rel_tol=1e-6)
  tabela.append((K, logL, aic, bic))
tabela = pd.DataFrame(tabela, columns=['K', 'logL', 'AIC', 'BIC']).set_index('K')
print(tabela.round(1))
print('AIC escolhe K =', tabela['AIC'].idxmin(), '   BIC escolhe K =', tabela['BIC'].idxmin())
""")

md("""
**Para pensar:** o BIC escolhe 2 e o AIC escolhe 4; a resposta "verdadeira" é 3. Nenhum está errado: com só $f_0$, mulheres e crianças são quase um grupo. Os critérios medem o que os dados **conseguem sustentar**, não a verdade. Para separar crianças, é preciso **outra medida**.
""")

####################################################################################################

md("# **Gaussianas como classificador: as vogais**")

md(r"""
Com rótulos, ajustamos **uma gaussiana por classe** e classificamos por Bayes, como no Naive Bayes (Aula 2), agora sem a hipótese ingênua:

\begin{equation}
\hat c = \underset{c}{\arg\max}\; \log P(c) + \log \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_c, \boldsymbol{\Sigma}_c)
\end{equation}

**Separação por falante:** as 20 gravações de um falante vão todas para o treino ou todas para o teste. Assim o teste mede o que importa: reconhecer a vogal de **alguém que o modelo nunca ouviu**.
""")

cod("""
###################################################################################################
#  Treino e teste por falante

falantes = vogais['falante'].unique()
falantes_teste = np.random.default_rng(SEMENTE).choice(falantes, int(0.25 * len(falantes)), replace=False)
teste = vogais['falante'].isin(falantes_teste)
tr, te = vogais[~teste], vogais[teste]
print(f'Falantes no treino: {tr.falante.nunique()}   no teste: {te.falante.nunique()}   em comum: {len(set(tr.falante) & set(te.falante))}')

####### Carta das vogais (eixos invertidos, como na fonética)

ORDEM = ['i', 'I', 'E', '{', 'V', 'A', 'O', 'U', 'u', '3']
fig, ax = plt.subplots(figsize=(9, 6))
for v, cor in zip(ORDEM, CORES10):
  s = tr[tr.vogal == v]
  ax.scatter(s.f2, s.f1, s=5, color=cor, alpha=0.4)
  DesenhaElipse(s[['f2', 'f1']].mean().values, np.cov(s[['f2', 'f1']].values.T), ax, n=1.5, color=cor, lw=2)
  ax.text(s.f2.mean(), s.f1.mean(), s.palavra.iloc[0], ha='center', fontweight='bold', color=cor)
ax.invert_xaxis(); ax.invert_yaxis(); ax.set_xlabel('F2 (Hz)'); ax.set_ylabel('F1 (Hz)')
plt.show()
""")

md(r"""
## **K-means contra GMM: círculos contra elipses**

Agrupamos as vogais *heed, head, hod, who'd* **sem rótulos**, com os dois métodos. Os nomes dos grupos são arbitrários: para contar acertos, casamos cada grupo com uma classe pela atribuição ótima (algoritmo húngaro, `linear_sum_assignment`). O K-means vê círculos; o GMM vê elipses.
""")

cod("""
###################################################################################################
#  K-means x GMM nas vogais (sem rótulos), e em grupos alongados simulados

from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

def AcertoAgrupamento(y, grupos):
  t = pd.crosstab(y, grupos)
  lin, col = linear_sum_assignment(-t.values)          # maximiza os acertos
  return t.values[lin, col].sum() / len(y)

def Compara(X, y, titulo):
  K = len(np.unique(y))
  km = KMeans(K, n_init=20, random_state=0).fit(X)
  gm = GaussianMixture(K, n_init=10, random_state=0).fit(X)
  fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
  for ax, m, nome in [(axs[0], km, 'K-means'), (axs[1], gm, 'GMM')]:
    g = m.predict(X)
    ax.scatter(X[:, 0], X[:, 1], c=[CORES10[i] for i in g], s=6)
    for k in range(K):
      if nome == 'K-means':
        raio = np.sqrt(((X[g == k] - m.cluster_centers_[k]) ** 2).sum(1).mean())
        ax.add_patch(plt.Circle(m.cluster_centers_[k], raio, fill=False, color=CORES10[k], lw=2))
      else:
        DesenhaElipse(m.means_[k], m.covariances_[k], ax, n=2, color=CORES10[k], lw=2)
    ax.set_aspect('equal'); ax.set_title(f'{titulo} - {nome}: acerto {AcertoAgrupamento(y, g):.1%}')
  plt.show()

d4 = vogais[vogais.vogal.isin(['i', 'E', 'A', 'u'])]
Compara(np.log(d4[['f2', 'f1']].values), d4['vogal'].values, 'Vogais')

rng = np.random.default_rng(SEMENTE)
rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
S = rot(0.6) @ np.diag([6, 0.25]) @ rot(0.6).T
Xsim = np.vstack([rng.multivariate_normal(m, S, 200) for m in [[0, 0], [0, 2.2], [0, 4.4]]])
Compara(Xsim, np.repeat([0, 1, 2], 200), 'Alongados')
""")

md("""
**Para pensar:** troque as vogais por *heed, hid, head, had* (`['i', 'I', 'E', '{']`). Agora o K-means acerta mais (72% contra 62%). Por quê? Quando os grupos se sobrepõem, qual dos dois modelos tem mais liberdade para errar?
""")

ex(sol="""
###################################################################################################
#  Exercício 5: classificador gaussiano (uma gaussiana por classe + Bayes)

def TreinaGaussianas(X, y):
  return {c: (X[y == c].mean(axis=0), np.cov(X[y == c].T), np.mean(y == c)) for c in np.unique(y)}

def ClassificaGaussianas(modelo, X):
  classes = list(modelo)
  L = np.array([np.log(prior) + stats.multivariate_normal.logpdf(X, media, cov)
                for media, cov, prior in modelo.values()])
  return np.array(classes)[L.argmax(axis=0)]
""", lacuna="""
###################################################################################################
#  Exercício 5: classificador gaussiano (uma gaussiana por classe + Bayes)

def TreinaGaussianas(X, y):
  return {c: (X[y == c].mean(axis=0), np.cov(X[y == c].T), np.mean(y == c)) for c in np.unique(y)}

def ClassificaGaussianas(modelo, X):
  classes = list(modelo)
  L = np.array([...   # COMPLETE AQUI: log da priori + log da densidade normal multivariada
                for media, cov, prior in modelo.values()])
  return np.array(classes)[L.argmax(axis=0)]
""")

cod("""
for cols in [['f1', 'f2'], ['f0', 'f1', 'f2', 'f3']]:
  modelo = TreinaGaussianas(np.log(tr[cols].values), tr['vogal'].values)
  pred = ClassificaGaussianas(modelo, np.log(te[cols].values))
  acc = np.mean(pred == te['vogal'].values)
  print(f'{str(cols):24s} acurácia em falantes novos: {acc:.3f}')
assert acc > 0.85

print(pd.crosstab(te['palavra'], pd.Series(pred, index=te.index).map(dict(zip(vogais.vogal, vogais.palavra))),
                  rownames=['real'], colnames=['previsto']))
""")

####################################################################################################

md("# **Muitas dimensões: dígitos escritos à mão**")

md("""
1797 dígitos, cada um uma imagem de 8 x 8 pixels com tons de 0 a 16: **64 dimensões**.

**Fonte:** E. Alpaydin, C. Kaynak. *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository, 1998. Licença CC BY 4.0. https://doi.org/10.24432/C50P49 (o mesmo conjunto de `sklearn.datasets.load_digits`).
""")

cod("""
digitos = CarregaDados('digitos_8x8.csv')
Xd, yd = digitos.drop(columns='digito').values.astype(float), digitos['digito'].values
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.25, stratify=yd, random_state=SEMENTE)

fig, axs = plt.subplots(2, 10, figsize=(12, 2.6))
for c in range(10):
  for lin in range(2):
    axs[lin, c].imshow(Xd_tr[yd_tr == c][lin].reshape(8, 8), cmap='gray_r'); axs[lin, c].axis('off')
plt.show()

d, n_c = 64, np.bincount(yd_tr).min()
print(f'Uma gaussiana em {d} dimensões tem {d + d * (d + 1) // 2} parâmetros. Há só {n_c} a {np.bincount(yd_tr).max()} exemplos por dígito.')
""")

md(r"""
## **PCA do zero**

Procuramos as direções de maior variância. Com a covariância do treino $\mathbf{S}$:

\begin{equation}
\max_{\|\mathbf{v}\| = 1} \mathbf{v}^\top \mathbf{S}\,\mathbf{v}
\quad\Longrightarrow\quad
\mathbf{S}\,\mathbf{v} = \lambda\,\mathbf{v}
\end{equation}

As direções são os **autovetores** de $\mathbf{S}$, ordenados pelo **autovalor** (a variância em cada direção). Projeção: $\mathbf{z} = \mathbf{V}_k^\top(\mathbf{x} - \bar{\mathbf{x}})$. Reconstrução: $\hat{\mathbf{x}} = \bar{\mathbf{x}} + \mathbf{V}_k\mathbf{z}$.
""")

ex(sol="""
###################################################################################################
#  Exercício 6: PCA com autovetores da covariância

def PCA_Zero(X, k):
  media = X.mean(axis=0)
  S = np.cov(X - media, rowvar=False, bias=True)
  autovalores, autovetores = np.linalg.eigh(S)            # ordem crescente
  ordem = np.argsort(autovalores)[::-1]                   # do maior para o menor
  autovalores, autovetores = autovalores[ordem], autovetores[:, ordem]
  return media, autovetores[:, :k], autovalores
""", lacuna="""
###################################################################################################
#  Exercício 6: PCA com autovetores da covariância

def PCA_Zero(X, k):
  media = X.mean(axis=0)
  S = np.cov(X - media, rowvar=False, bias=True)
  autovalores, autovetores = ...   # COMPLETE AQUI: decomposição de S (matriz simétrica)
  ordem = ...                      # COMPLETE AQUI: índices do maior para o menor autovalor
  autovalores, autovetores = autovalores[ordem], autovetores[:, ordem]
  return media, autovetores[:, :k], autovalores
""")

cod("""
media_d, V, lam = PCA_Zero(Xd_tr, 20)
sk_pca = PCA(20).fit(Xd_tr)

assert np.allclose(lam[:20] / lam.sum(), sk_pca.explained_variance_ratio_, atol=1e-8)
assert np.allclose(np.abs(V), np.abs(sk_pca.components_.T), atol=1e-6)    # iguais a menos do sinal
print('PCA confere com o scikit-learn (os autovetores podem trocar de sinal).')

acum = np.cumsum(lam) / lam.sum()
Z2 = (Xd_tr - media_d) @ V[:, :2]
fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
axs[0].plot(range(1, 65), acum); axs[0].set_xlabel('Componentes'); axs[0].set_ylabel('Variância acumulada')
for c in range(10):
  axs[1].scatter(Z2[yd_tr == c, 0], Z2[yd_tr == c, 1], s=5, color=CORES10[c], label=str(c))
axs[1].legend(markerscale=3, ncol=2, fontsize=8); axs[1].set_title('64 dimensões vistas em 2')
x = Xd_te[0]
for j, k in enumerate([2, 5, 10, 20]):
  z = (x - media_d) @ V[:, :k]
  axs[2].imshow((media_d + V[:, :k] @ z).reshape(8, 8), cmap='gray_r', extent=(9 * j, 9 * j + 8, 0, 8))
axs[2].imshow(x.reshape(8, 8), cmap='gray_r', extent=(36, 44, 0, 8))
axs[2].set_xlim(0, 44); axs[2].set_xticks([4, 13, 22, 31, 40]); axs[2].set_xticklabels(['k=2', '5', '10', '20', 'original'])
axs[2].set_yticks([]); axs[2].grid(False); axs[2].set_title('Reconstrução')
plt.show()
print('Variância explicada com 10, 20, 30 componentes:', acum[[9, 19, 29]].round(3))
""")

md(r"""
## **Uma mistura por dígito: dimensão versus componentes**

Para cada dígito, ajustamos uma mistura de $K$ gaussianas no espaço do PCA com $d$ dimensões, e classificamos por Bayes. O número de parâmetros por dígito é

\begin{equation}
p = (K - 1) + K d + K\,\frac{d(d+1)}{2}
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 7: classificador por misturas, no espaço do PCA

def ClassificadorMisturas(Z_tr, y_tr, Z_te, K):
  classes = np.unique(y_tr)
  modelos = [GaussianMixture(K, covariance_type='full', reg_covar=1e-3, random_state=0).fit(Z_tr[y_tr == c]) for c in classes]
  L = np.array([m.score_samples(Z_te) + np.log(np.mean(y_tr == c)) for c, m in zip(classes, modelos)])
  return classes[L.argmax(axis=0)], modelos
""", lacuna="""
###################################################################################################
#  Exercício 7: classificador por misturas, no espaço do PCA

def ClassificadorMisturas(Z_tr, y_tr, Z_te, K):
  classes = np.unique(y_tr)
  modelos = [GaussianMixture(K, covariance_type='full', reg_covar=1e-3, random_state=0).fit(Z_tr[y_tr == c]) for c in classes]
  L = np.array([...   # COMPLETE AQUI: log p(z | c) (score_samples) + log P(c)
                for c, m in zip(classes, modelos)])
  return classes[L.argmax(axis=0)], modelos
""")

cod("""
dims, Ks2 = [5, 10, 20, 30, 40], [1, 2, 3, 5]
Acc = pd.DataFrame(index=dims, columns=Ks2, dtype=float)
for dm in dims:
  media_d, V, _ = PCA_Zero(Xd_tr, dm)
  Z_tr, Z_te = (Xd_tr - media_d) @ V, (Xd_te - media_d) @ V
  for K in Ks2:
    pred, _ = ClassificadorMisturas(Z_tr, yd_tr, Z_te, K)
    Acc.loc[dm, K] = np.mean(pred == yd_te)

print('Acurácia no teste (linhas: dimensões do PCA; colunas: componentes por dígito)')
print(Acc.round(3))
assert Acc.loc[20, 1] > 0.95 and Acc.loc[40, 5] < Acc.loc[20, 1]
""")

md("""
**Para pensar:** com 40 dimensões e 5 componentes, cada dígito teria mais de 4 mil parâmetros para cerca de 134 exemplos. O modelo decora o treino e erra no teste. Reduzir a dimensão **melhora** o classificador, porque a maior parte do que fica de fora é ruído de escrita.
""")

cod("""
###################################################################################################
#  O modelo gerativo imagina dígitos: sorteia no espaço do PCA e volta para os pixels

media_d, V, _ = PCA_Zero(Xd_tr, 20)
Z_tr = (Xd_tr - media_d) @ V
_, modelos = ClassificadorMisturas(Z_tr, yd_tr, Z_tr[:5], K=2)

fig, axs = plt.subplots(3, 10, figsize=(12, 3.8))
for c, m in enumerate(modelos):
  imagens = media_d + m.sample(3)[0] @ V.T
  for lin in range(3):
    axs[lin, c].imshow(np.clip(imagens[lin], 0, 16).reshape(8, 8), cmap='gray_r'); axs[lin, c].axis('off')
plt.suptitle('Dígitos que não existem nos dados')
plt.show()

####### Quantas componentes por dígito o BIC escolhe?

for c in range(10):
  bics = [GaussianMixture(K, covariance_type='full', reg_covar=1e-3, random_state=0).fit(Z_tr[yd_tr == c]).bic(Z_tr[yd_tr == c]) for K in range(1, 5)]
  print(f'dígito {c}: BIC escolhe K = {int(np.argmin(bics)) + 1}')
""")

md("""
## **Os limites das misturas e do PCA**

| Limite | O que fazer |
|---|---|
| gaussianas são elipses; grupos em banana ou anel pedem muitas componentes | mais componentes, outra família, ou transformar os dados (log, por exemplo) |
| o EM acha máximos locais | vários pontos de partida (`n_init`) |
| AIC e BIC não acham a verdade, só o que os dados sustentam | outra medida, mais dados, conhecimento do domínio |
| o PCA não olha os rótulos e é linear | conferir se a redução não apaga o que separa as classes |
| covariâncias completas custam muitos dados | reduzir a dimensão, ou usar covariância diagonal ou compartilhada |
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Escala logarítmica.** Ajuste a mistura em $\\log f_0$ em vez de $f_0$. O BIC muda de ideia?
2.   **Outra medida.** Use $f_0$ e $F_3$ juntos (2D) para separar mulheres e crianças. A mistura encontra 3 grupos agora? Desenhe as elipses.
3.   **Covariância diagonal.** Troque `covariance_type='full'` por `'diag'` nos dígitos com 40 dimensões. Quantos parâmetros são agora, e o que acontece com a acurácia?
4.   **Projeto integrador (marco 6).** Há grupos escondidos nos dados do grupo (clientes, regiões, períodos)? Ajustem uma mistura, usem o BIC e deem nomes aos grupos com alguém do domínio. Conferam que a separação treino/teste respeita as unidades (mesmo cliente, mesmo paciente: sempre do mesmo lado).
""")

md("# **Referências**")

md("""
G. E. Peterson, H. L. Barney. Control methods used in a study of the vowels. *JASA*, 24(2), 1952.

A. Dempster, N. Laird, D. Rubin. Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39(1), 1977.

H. Akaike. A new look at the statistical model identification. *IEEE Trans. Automatic Control*, 19(6), 1974.

G. Schwarz. Estimating the dimension of a model. *Annals of Statistics*, 6(2), 1978.

C. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006, cap. 9 e 12.

https://jakevdp.github.io/PythonDataScienceHandbook/05.12-gaussian-mixtures.html

https://www.fon.hum.uva.nl/praat/

https://scikit-learn.org/stable/modules/mixture.html
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula06_{versao}.ipynb'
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
