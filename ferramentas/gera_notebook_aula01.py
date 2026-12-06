####################################################################################################
#  Gera os notebooks da Aula 01 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula01.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula01', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula01/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 01 - Pensamento probabilístico**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Comparar as duas leituras da probabilidade: **frequência** e **crença**.
2.   Aplicar o **teorema de Bayes** ao exame de mamografia, à mão e por simulação.
3.   Verificar que eventos **disjuntos não são independentes**.
4.   Implementar do zero a distribuição **Beta** e a **atualização da crença** no problema do dado honesto.
5.   Ver as crenças **convergirem** para uma gaussiana cada vez mais estreita.
6.   Entender a **regra de Cromwell**: crença fechada não aprende.
7.   Aplicar tudo a **dados reais**: os 26 306 lançamentos de Weldon (1894).
8.   Modelar **uma ação como um dado** e discutir o que é probabilístico, o que é viés e quais são os limites do modelo.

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
from matplotlib import animation
from IPython.display import HTML

###################################################################################################
#  Bibliotecas específicas - usadas apenas para conferir o que fazemos do zero

from scipy import stats
""")

cod("""
###################################################################################################
#  Padrão visual dos gráficos

AZUL, LARANJA, ROSA, VERDE, CINZA = '#1f77d0', '#f28e1c', '#e0457b', '#3a9d23', '#7f7f7f'

plt.rcParams.update({
    'figure.figsize'    : (8, 4),
    'figure.dpi'        : 110,
    'axes.grid'         : True,
    'grid.alpha'        : 0.3,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'font.size'         : 11,
    'legend.frameon'    : False,
})

####### Semente fixa: todos obtêm os mesmos números

rng = np.random.default_rng(2026)
""")

md("# **Funções proprietárias**")

md("## **Dados**")

cod("""
###################################################################################################
#  Leitura dos dados do curso
#  1. tenta a pasta local 'dados' do repositório (quando o repositório foi clonado);
#  2. tenta o GitHub do curso;

REPO_DADOS = 'https://raw.githubusercontent.com/""" + REPO + """/main/dados/'

def CarregaDados(Arquivo):

  for caminho in ['dados/', '../../../dados/', REPO_DADOS]:
    try:
      return pd.read_csv(caminho + Arquivo)
    except Exception:
      pass

  raise FileNotFoundError(f'Não encontrei {Arquivo}: confira a pasta dados/ ou o endereço do repositório.')
""")

md("## **Distribuição Beta**")

md(r"""
A distribuição **Beta** descreve a crença sobre uma probabilidade $\theta \in [0,1]$:

\begin{equation}
\mathrm{Beta}(\theta \mid a, b) = \frac{\theta^{a-1}(1-\theta)^{b-1}}{B(a,b)},
\qquad
B(a,b) = \frac{\Gamma(a)\,\Gamma(b)}{\Gamma(a+b)}
\end{equation}

Para evitar números enormes, calculamos tudo em **logaritmo** e só no fim aplicamos a exponencial. A função `math.lgamma` devolve $\ln \Gamma(x)$.
""")

ex(sol="""
###################################################################################################
#  Exercício 1: densidade Beta do zero

def beta_pdf(theta, a, b):

  theta = np.asarray(theta, dtype=float)

  ####### logaritmo da função Beta B(a,b)

  log_B = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

  ####### logaritmo da densidade (limitado para evitar log(0) nas bordas)

  t = np.clip(theta, 1e-12, 1 - 1e-12)
  log_p = (a - 1) * np.log(t) + (b - 1) * np.log(1 - t) - log_B

  return np.exp(log_p)
""", lacuna="""
###################################################################################################
#  Exercício 1: densidade Beta do zero

def beta_pdf(theta, a, b):

  theta = np.asarray(theta, dtype=float)

  ####### logaritmo da função Beta B(a,b) - use math.lgamma

  log_B = ...   # COMPLETE AQUI

  ####### logaritmo da densidade (limitado para evitar log(0) nas bordas)

  t = np.clip(theta, 1e-12, 1 - 1e-12)
  log_p = ...   # COMPLETE AQUI

  return np.exp(log_p)
""")

cod("""
###################################################################################################
#  Conferência com o SciPy

theta = np.linspace(0.001, 0.999, 999)

for a, b in [(1, 1), (30, 30), (2, 6), (0.5, 0.5)]:
  assert np.allclose(beta_pdf(theta, a, b), stats.beta.pdf(theta, a, b), rtol=1e-6), (a, b)

print('beta_pdf confere com scipy.stats.beta para todos os casos.')
""")

md("## **Atualização da crença**")

md(r"""
Com priori $\mathrm{Beta}(a,b)$ e $k$ faces pares em $N$ lançamentos, a posteriori é:

\begin{equation}
p(\theta \mid k) = \mathrm{Beta}(\theta \mid a + k,\; b + N - k)
\end{equation}

Atualizar é somar: $a$ recebe os pares e $b$ recebe os ímpares.
""")

ex(sol="""
###################################################################################################
#  Exercício 2: atualização conjugada

def atualiza(a, b, pares, impares):
  return a + pares, b + impares
""", lacuna="""
###################################################################################################
#  Exercício 2: atualização conjugada

def atualiza(a, b, pares, impares):
  return ...   # COMPLETE AQUI
""")

cod("""
assert atualiza(1, 1, 3, 2) == (4, 3)
assert atualiza(30, 30, 0, 10) == (30, 40)
print('atualiza: ok')
""")

####################################################################################################

md("# **Probabilidade: frequência e crença**")

md(r"""
Na leitura **frequentista**, a probabilidade é o limite da frequência relativa quando repetimos o experimento:

\begin{equation}
P(\text{par}) = \lim_{N \to \infty} \frac{N_{\text{par}}}{N}
\end{equation}

Vamos ver esse limite acontecer com três sequências de lançamentos simulados.
""")

cod("""
###################################################################################################
#  Frequência relativa de faces pares em três sequências

N = 5000

fig, ax = plt.subplots()

for cor in [AZUL, LARANJA, ROSA]:

  lancamentos = rng.integers(1, 7, N)          # faces de 1 a 6
  pares       = (lancamentos % 2 == 0)
  frequencia  = np.cumsum(pares) / np.arange(1, N + 1)

  ax.plot(np.arange(1, N + 1), frequencia, color=cor, lw=1.4)

ax.axhline(0.5, color='k', ls='--', lw=1, label='0,5')
ax.set_xscale('log')
ax.set_ylim(0, 1)
ax.set_xlabel('Número de lançamentos')
ax.set_ylabel('Frequência de faces pares')
ax.set_title('A frequência oscila e se estabiliza')
ax.legend()
plt.show()
""")

md("""
**Para pensar:** a frase *"este dado é honesto"* não se repete: ela é verdadeira ou falsa. Mesmo assim, temos um **grau de crença** sobre ela. É essa leitura que o teorema de Bayes formaliza.
""")

####################################################################################################

md("# **Teorema de Bayes**")

md(r"""
Da regra do produto, $P(A \cap B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$, obtemos:

\begin{equation}
\underbrace{P(\theta \mid D)}_{\text{posteriori}}
=
\frac{\overbrace{P(D \mid \theta)}^{\text{verossimilhança}}\;\overbrace{P(\theta)}^{\text{priori}}}
     {\underbrace{P(D)}_{\text{evidência}}},
\qquad
P(D) = \sum_{\theta} P(D \mid \theta)\,P(\theta)
\end{equation}
""")

md("## **O exame de mamografia**")

md(r"""
*   1% das mulheres examinadas têm câncer: $P(C) = 0{,}01$.
*   O exame detecta 80% dos casos: $P(+ \mid C) = 0{,}80$.
*   O exame dá positivo em 9,6% das mulheres sem câncer: $P(+ \mid \bar C) = 0{,}096$.

**Antes de calcular, anote seu palpite:** se o exame deu positivo, qual a chance de câncer?

\begin{equation}
P(C \mid +) = \frac{P(+ \mid C)\,P(C)}{P(+ \mid C)\,P(C) + P(+ \mid \bar C)\,P(\bar C)}
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 3: Bayes à mão

def bayes(priori, sensibilidade, falso_positivo):

  evidencia = sensibilidade * priori + falso_positivo * (1 - priori)

  return sensibilidade * priori / evidencia

p_cancer_positivo = bayes(0.01, 0.80, 0.096)
print(f'P(câncer | positivo) = {p_cancer_positivo:.4f}')
""", lacuna="""
###################################################################################################
#  Exercício 3: Bayes à mão

def bayes(priori, sensibilidade, falso_positivo):

  evidencia = ...   # COMPLETE AQUI

  return ...        # COMPLETE AQUI

p_cancer_positivo = bayes(0.01, 0.80, 0.096)
print(f'P(câncer | positivo) = {p_cancer_positivo:.4f}')
""")

cod("""
assert abs(p_cancer_positivo - 0.0776) < 1e-3
print('ok')
""")

md("""
Vamos conferir **simulando um milhão de pacientes**. A simulação não usa o teorema de Bayes: só conta.
""")

cod("""
###################################################################################################
#  Simulação de 1 milhão de pacientes

n_pacientes = 1_000_000

cancer   = rng.random(n_pacientes) < 0.01
positivo = np.where(cancer,
                    rng.random(n_pacientes) < 0.80,      # doentes: detecta 80%
                    rng.random(n_pacientes) < 0.096)     # saudáveis: 9,6% de falso positivo

print(f'Positivos:                      {positivo.sum():>8d}')
print(f'Positivos com câncer:           {(positivo & cancer).sum():>8d}')
print(f'P(câncer | positivo) simulada:  {cancer[positivo].mean():.4f}')
print(f'P(câncer | positivo) por Bayes: {p_cancer_positivo:.4f}')
""")

md("""
**Um segundo exame positivo.** A posteriori de hoje é a priori de amanhã. Supondo os dois exames independentes dado o diagnóstico:
""")

cod("""
segundo = bayes(p_cancer_positivo, 0.80, 0.096)
print(f'Após dois exames positivos: P(câncer) = {segundo:.3f}')

####### Como a posteriori depende da prevalência

prevalencia = np.logspace(-4, -0.3, 200)

fig, ax = plt.subplots()
ax.semilogx(prevalencia, bayes(prevalencia, 0.80, 0.096), color=AZUL, lw=2, label='um exame positivo')
ax.semilogx(prevalencia, bayes(bayes(prevalencia, 0.80, 0.096), 0.80, 0.096), color=LARANJA, lw=2, label='dois exames positivos')
ax.axvline(0.01, color='k', ls='--', lw=1)
ax.set_xlabel('Prevalência (priori)')
ax.set_ylabel('P(câncer | positivo)')
ax.set_title('O mesmo exame, populações diferentes')
ax.legend()
plt.show()
""")

md("## **Disjuntos não são independentes**")

md(r"""
Dois eventos são **independentes** quando $P(A \cap B) = P(A)\,P(B)$. São **disjuntos** quando $A \cap B = \emptyset$.

Um erro comum é achar que disjunto implica independente. Vamos verificar por **enumeração** com um dado.
""")

cod("""
###################################################################################################
#  Espaço amostral de um dado

S = {1, 2, 3, 4, 5, 6}

def P(E):
  return len(E & S) / len(S)

def independentes(A, B):
  return math.isclose(P(A & B), P(A) * P(B))

par    = {2, 4, 6}
impar  = {1, 3, 5}
um_dois = {1, 2}

print('par e ímpar     disjuntos?', len(par & impar) == 0, ' independentes?', independentes(par, impar))
print('par e {1,2}     disjuntos?', len(par & um_dois) == 0, ' independentes?', independentes(par, um_dois))
""")

md("""
Saber que saiu par dá **certeza** de que não saiu ímpar: a informação muda tudo. Eventos disjuntos com probabilidade positiva são sempre **dependentes**.
""")

####################################################################################################

md("# **O problema do dado honesto**")

md(r"""
Queremos saber $\theta = P(\text{face par})$. Num dado honesto, $\theta = 0{,}5$.

Em $N$ lançamentos com $k$ pares, a **verossimilhança** é binomial:

\begin{equation}
P(k \mid \theta, N) = \binom{N}{k}\,\theta^{k}\,(1-\theta)^{N-k}
\end{equation}

Três pessoas começam com crenças diferentes, todas do tipo Beta:

| Pessoa | Priori | Média | Leitura |
|---|---|---|---|
| Uniforme | Beta(1, 1) | 0,50 | não sei nada |
| Confiante | Beta(30, 30) | 0,50 | dados costumam ser honestos |
| Desconfiada | Beta(2, 6) | 0,25 | acho que este favorece ímpares |
""")

cod("""
###################################################################################################
#  As três crenças iniciais

CRENCAS = {
    'Uniforme Beta(1,1)'    : (1, 1, AZUL),
    'Confiante Beta(30,30)' : (30, 30, LARANJA),
    'Desconfiada Beta(2,6)' : (2, 6, ROSA),
}

theta = np.linspace(0, 1, 1001)

fig, ax = plt.subplots()

for nome, (a, b, cor) in CRENCAS.items():
  ax.plot(theta, beta_pdf(theta, a, b), color=cor, lw=2.2, label=nome)

ax.axvline(0.5, color='k', ls='--', lw=1)
ax.set_xlabel(r'$\\theta$ = probabilidade de face par')
ax.set_ylabel('Densidade de crença')
ax.set_title('Antes dos dados')
ax.legend()
plt.show()
""")

md(r"""
## **Atualizando com os dados**

Multiplicando verossimilhança e priori:

\begin{equation}
p(\theta \mid k) \;\propto\; \theta^{k}(1-\theta)^{N-k}\cdot\theta^{a-1}(1-\theta)^{b-1}
= \theta^{\,a+k-1}(1-\theta)^{\,b+N-k-1}
\end{equation}

que é, de novo, uma Beta: $\mathrm{Beta}(a+k,\; b+N-k)$. A Beta é a **priori conjugada** da binomial.
""")

cod("""
###################################################################################################
#  Os mesmos lançamentos para as três pessoas

N_TOTAL = 2000
dado    = rng.integers(1, 7, N_TOTAL)
par_    = (dado % 2 == 0)

etapas = [0, 5, 20, 100, 500, 2000]

fig, axs = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)

for ax, n in zip(axs.ravel(), etapas):

  k = par_[:n].sum()

  for nome, (a, b, cor) in CRENCAS.items():
    a_n, b_n = atualiza(a, b, k, n - k)
    ax.plot(theta, beta_pdf(theta, a_n, b_n), color=cor, lw=1.8, label=nome)

  ax.axvline(0.5, color='k', ls='--', lw=0.8)
  ax.set_title(f'N = {n}   pares = {k}')
  ax.set_yticks([])

axs[0, 0].legend(fontsize=8)
for ax in axs[1]:
  ax.set_xlabel(r'$\\theta$')

fig.suptitle('As três crenças convergem')
fig.tight_layout()
plt.show()
""")

md("## **Animação lançamento a lançamento**")

cod("""
###################################################################################################
#  Animação: cada quadro acrescenta lançamentos

quadros = np.unique(np.r_[np.arange(0, 20), np.geomspace(20, N_TOTAL, 40).astype(int)])

fig, ax = plt.subplots(figsize=(7, 3.5), dpi=72)
linhas = {nome: ax.plot([], [], color=cor, lw=2, label=nome)[0] for nome, (a, b, cor) in CRENCAS.items()}
ax.axvline(0.5, color='k', ls='--', lw=0.8)
ax.set_xlim(0, 1); ax.set_ylim(0, 40)
ax.set_xlabel(r'$\\theta$'); ax.set_ylabel('Densidade')
ax.legend(loc='upper left')
titulo = ax.set_title('')

def quadro(i):
  n = quadros[i]
  k = par_[:n].sum()
  for nome, (a, b, cor) in CRENCAS.items():
    linhas[nome].set_data(theta, beta_pdf(theta, a + k, b + n - k))
  titulo.set_text(f'N = {n}   pares = {k}')
  return list(linhas.values()) + [titulo]

anim = animation.FuncAnimation(fig, quadro, frames=len(quadros), interval=120, blit=True)
plt.close(fig)
HTML(anim.to_jshtml())
""")

md(r"""
## **Por que convergem: o peso da priori**

A média da posteriori é uma **média ponderada** entre a média da priori e a frequência observada:

\begin{equation}
\mathbb{E}[\theta \mid k] = \frac{a+k}{a+b+N}
= w\,\frac{a}{a+b} + (1-w)\,\frac{k}{N},
\qquad
w = \frac{a+b}{a+b+N}
\end{equation}

Os parâmetros $a$ e $b$ funcionam como **pseudo-observações**: a crença confiante "vale" 60 lançamentos.
""")

ex(sol="""
###################################################################################################
#  Exercício 4: peso da priori

def peso_priori(a, b, N):
  return (a + b) / (a + b + N)
""", lacuna="""
###################################################################################################
#  Exercício 4: peso da priori

def peso_priori(a, b, N):
  return ...   # COMPLETE AQUI
""")

cod("""
assert math.isclose(peso_priori(30, 30, 60), 0.5)
assert peso_priori(30, 30, 2000) < 0.03

####### Conferindo a identidade da média ponderada

a, b, N, k = 2, 6, 100, 47
w = peso_priori(a, b, N)
assert math.isclose((a + k) / (a + b + N), w * a / (a + b) + (1 - w) * k / N)
print('ok')

N_ = np.arange(0, 2001)
fig, ax = plt.subplots()
for nome, (a, b, cor) in CRENCAS.items():
  ax.plot(N_, peso_priori(a, b, N_), color=cor, lw=2, label=nome)
ax.set_xscale('symlog', linthresh=1)
ax.set_xlabel('Número de lançamentos N')
ax.set_ylabel('Peso da priori w')
ax.legend()
plt.show()
""")

md(r"""
## **Por que vira uma gaussiana cada vez mais estreita**

A variância da posteriori é

\begin{equation}
\mathrm{Var}[\theta \mid k] = \frac{(a+k)(b+N-k)}{(a+b+N)^2\,(a+b+N+1)} \;\approx\; \frac{\hat\theta(1-\hat\theta)}{N},
\qquad \hat\theta = \frac{k}{N}
\end{equation}

e, para $N$ grande, a posteriori se aproxima de $\mathcal{N}\big(\hat\theta,\ \hat\theta(1-\hat\theta)/N\big)$ (teorema de Bernstein-von Mises). A largura cai com $1/\sqrt{N}$.
""")

cod("""
###################################################################################################
#  Posteriori e aproximação gaussiana para N = 500

n = 500
k = par_[:n].sum()
a_n, b_n = 1 + k, 1 + n - k

theta_hat = k / n
sigma     = np.sqrt(theta_hat * (1 - theta_hat) / n)

z = np.linspace(theta_hat - 5 * sigma, theta_hat + 5 * sigma, 500)
gauss = np.exp(-0.5 * ((z - theta_hat) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

fig, axs = plt.subplots(1, 2, figsize=(11, 4))

axs[0].fill_between(z, beta_pdf(z, a_n, b_n), color=AZUL, alpha=0.35, label=f'Beta({a_n},{b_n})')
axs[0].plot(z, gauss, color=LARANJA, lw=2, ls='--', label='Gaussiana')
axs[0].set_xlabel(r'$\\theta$'); axs[0].set_title(f'N = {n}'); axs[0].legend()

####### Desvio padrão da posteriori em função de N

ns = np.unique(np.geomspace(1, N_TOTAL, 60).astype(int))
for nome, (a, b, cor) in CRENCAS.items():
  dp = []
  for n_ in ns:
    k_ = par_[:n_].sum()
    A, B = a + k_, b + n_ - k_
    dp.append(np.sqrt(A * B / ((A + B) ** 2 * (A + B + 1))))
  axs[1].loglog(ns, dp, color=cor, lw=2, label=nome)
axs[1].loglog(ns, 0.5 / np.sqrt(ns), 'k--', lw=1, label=r'$0{,}5/\\sqrt{N}$')
axs[1].set_xlabel('N'); axs[1].set_ylabel('Desvio padrão da crença'); axs[1].legend(fontsize=8)

fig.tight_layout()
plt.show()
""")

####################################################################################################

md("# **Atualização numérica em grade**")

md(r"""
A conta fechada só funciona porque a priori é Beta. Para **qualquer** priori, podemos discretizar $\theta$ numa grade e aplicar Bayes ponto a ponto:

\begin{equation}
p(\theta_i \mid k) = \frac{P(k \mid \theta_i)\,p(\theta_i)}{\sum_j P(k \mid \theta_j)\,p(\theta_j)\,\Delta\theta}
\end{equation}

Esse é o algoritmo mais simples de inferência bayesiana, e o ponto de partida de métodos como o MCMC.
""")

ex(sol="""
###################################################################################################
#  Exercício 5: Bayes em grade

def posteriori_grade(theta, priori, k, N):

  dtheta = theta[1] - theta[0]
  t      = np.clip(theta, 1e-300, 1)
  u      = np.clip(1 - theta, 1e-300, 1)

  ####### log-verossimilhança (a constante binomial se cancela na normalização)

  log_v = k * np.log(t) + (N - k) * np.log(u)

  ####### priori x verossimilhança, subtraindo o máximo para evitar underflow

  nao_normalizada = priori * np.exp(log_v - log_v.max())

  return nao_normalizada / (nao_normalizada.sum() * dtheta)
""", lacuna="""
###################################################################################################
#  Exercício 5: Bayes em grade

def posteriori_grade(theta, priori, k, N):

  dtheta = theta[1] - theta[0]
  t      = np.clip(theta, 1e-300, 1)
  u      = np.clip(1 - theta, 1e-300, 1)

  ####### log-verossimilhança (a constante binomial se cancela na normalização)

  log_v = ...   # COMPLETE AQUI

  ####### priori x verossimilhança, subtraindo o máximo para evitar underflow

  nao_normalizada = ...   # COMPLETE AQUI

  return nao_normalizada / (nao_normalizada.sum() * dtheta)
""")

cod("""
###################################################################################################
#  A grade deve reproduzir a solução conjugada

grade = np.linspace(0, 1, 2001)
k, n  = par_[:200].sum(), 200

p_grade = posteriori_grade(grade, beta_pdf(grade, 2, 6), k, n)
p_exata = beta_pdf(grade, 2 + k, 6 + n - k)

assert np.allclose(p_grade, p_exata, atol=1e-2)
print('A grade reproduz a posteriori Beta.')
""")

####################################################################################################

md("# **Respeitando a crença: a regra de Cromwell**")

md(r"""
Se a priori atribui probabilidade **zero** a um valor, a posteriori também atribui, sejam quais forem os dados:

\begin{equation}
p(\theta) = 0 \;\Rightarrow\; p(\theta \mid D) \propto P(D \mid \theta)\cdot 0 = 0
\end{equation}

Uma quarta pessoa tem certeza de que $\theta$ está entre 0,6 e 0,9. Vamos ver o que os dados fazem com ela.

> *"Eu vos imploro, pelas entranhas de Cristo, considerai ser possível que estejais enganados."* Oliver Cromwell, 1650
""")

cod("""
###################################################################################################
#  Priori aberta e priori fechada

priori_aberta  = np.ones_like(grade)
priori_fechada = ((grade >= 0.6) & (grade <= 0.9)).astype(float)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))

for ax, n in zip(axs, [0, 50, 1000]):

  k = par_[:n].sum()

  for priori, cor, nome in [(priori_aberta, AZUL, 'aberta [0, 1]'), (priori_fechada, ROSA, 'fechada [0,6; 0,9]')]:
    post = posteriori_grade(grade, priori, k, n)
    ax.plot(grade, post / post.max(), color=cor, lw=2, label=nome)

  ax.axvline(0.5, color='k', ls='--', lw=0.8)
  ax.set_title(f'N = {n}'); ax.set_yticks([]); ax.set_xlabel(r'$\\theta$')

axs[0].legend(fontsize=8, loc='lower left')
fig.tight_layout()
plt.show()

post_fechada = posteriori_grade(grade, priori_fechada, par_.sum(), N_TOTAL)
print(f'Com {N_TOTAL} lançamentos, a moda da crença fechada é {grade[post_fechada.argmax()]:.3f}: presa na borda.')
""")

md("""
**Para o projeto:** toda equipe chega com crenças. O que não se pode é tratá-las como certeza: uma crença pode ser forte, mas não pode ser fechada.
""")

####################################################################################################

md("# **Quanto resta de incerteza**")

md(r"""
O **intervalo de credibilidade de 95%** vai do quantil 2,5% ao 97,5% da posteriori. Lê-se de forma direta: *há 95% de probabilidade de $\theta$ estar aqui, dado o que vimos.*

Perguntas de decisão viram áreas sob a posteriori, por exemplo $P(\theta > 0{,}5 \mid D)$. Vamos calcular as duas coisas **numericamente**, acumulando a densidade da grade.
""")

ex(sol="""
###################################################################################################
#  Exercício 6: intervalo de credibilidade pela grade

def intervalo_credibilidade(theta, densidade, massa=0.95):

  dtheta     = theta[1] - theta[0]
  acumulada  = np.cumsum(densidade) * dtheta
  cauda      = (1 - massa) / 2

  inferior = theta[np.searchsorted(acumulada, cauda)]
  superior = theta[np.searchsorted(acumulada, 1 - cauda)]

  return inferior, superior
""", lacuna="""
###################################################################################################
#  Exercício 6: intervalo de credibilidade pela grade

def intervalo_credibilidade(theta, densidade, massa=0.95):

  dtheta     = theta[1] - theta[0]
  acumulada  = ...   # COMPLETE AQUI: distribuição acumulada
  cauda      = (1 - massa) / 2

  inferior = theta[np.searchsorted(acumulada, cauda)]
  superior = ...     # COMPLETE AQUI

  return inferior, superior
""")

cod("""
k, n = par_[:500].sum(), 500
post = posteriori_grade(grade, priori_aberta, k, n)
inf, sup = intervalo_credibilidade(grade, post)

ref = stats.beta.ppf([0.025, 0.975], 1 + k, 1 + n - k)
assert abs(inf - ref[0]) < 2e-3 and abs(sup - ref[1]) < 2e-3
print(f'Intervalo de 95% após {n} lançamentos: [{inf:.3f}; {sup:.3f}]')
""")

md("# **Dados reais: os dados de Weldon (1894)**")

md(r"""
O biólogo W.F.R. Weldon lançou **12 dados** de uma vez, **26 306 vezes**, e anotou em cada lançamento quantos dados mostravam **5 ou 6**. Karl Pearson usou esses números em 1900 no artigo que criou o teste qui-quadrado.

Num dado honesto, $\theta = P(5 \text{ ou } 6) = 1/3$. Os dados de Weldon eram honestos?

**Fonte:** K. Pearson, *Philosophical Magazine*, 50:157-175, 1900; reproduzido em J. Labby, *Chance*, 22(4):6-13, 2009. Arquivo: `dados/weldon_dados.csv` no repositório do curso.
""")

cod("""
###################################################################################################
#  Leitura dos dados

weldon = CarregaDados('weldon_dados.csv')
weldon
""")

ex(sol="""
###################################################################################################
#  Exercício 7: total de dados lançados (N) e total de 5 ou 6 (k)

N_w = 12 * weldon['frequencia'].sum()
k_w = (weldon['sucessos'] * weldon['frequencia']).sum()

print(f'N = {N_w}   k = {k_w}   frequência = {k_w / N_w:.4f}')
""", lacuna="""
###################################################################################################
#  Exercício 7: total de dados lançados (N) e total de 5 ou 6 (k)

N_w = ...   # COMPLETE AQUI
k_w = ...   # COMPLETE AQUI

print(f'N = {N_w}   k = {k_w}   frequência = {k_w / N_w:.4f}')
""")

cod("""
assert N_w == 315672 and k_w == 106602
print('ok')
""")

cod("""
###################################################################################################
#  Comparação com o esperado para um dado honesto (binomial com 12 dados e theta = 1/3)

n_lanc   = weldon['frequencia'].sum()
esperado = [math.comb(12, s) * (1/3) ** s * (2/3) ** (12 - s) * n_lanc for s in weldon['sucessos']]

####### Posteriori com priori uniforme

z    = np.linspace(0.330, 0.346, 2001)
post = beta_pdf(z, 1 + k_w, 1 + N_w - k_w)
inf, sup = intervalo_credibilidade(z, post / (post.sum() * (z[1] - z[0])))
p_maior  = stats.beta.sf(1/3, 1 + k_w, 1 + N_w - k_w)

fig, axs = plt.subplots(1, 2, figsize=(12, 4))

axs[0].bar(weldon['sucessos'] - 0.2, weldon['frequencia'], width=0.4, color=AZUL, label='Observado (Weldon)')
axs[0].bar(weldon['sucessos'] + 0.2, esperado, width=0.4, color=CINZA, label='Dado honesto')
axs[0].set_xlabel('Dados com 5 ou 6 (de 12)'); axs[0].set_ylabel('Lançamentos'); axs[0].legend()

axs[1].fill_between(z, post, color=LARANJA, alpha=0.5, label='Posteriori')
axs[1].axvline(1/3, color='k', ls='--', lw=1, label='1/3 (honesto)')
axs[1].axvspan(inf, sup, color=LARANJA, alpha=0.15, label='Intervalo de 95%')
axs[1].set_xlabel(r'$\\theta$ = P(5 ou 6)'); axs[1].set_yticks([]); axs[1].set_ylim(bottom=0); axs[1].set_xlim(z[0], z[-1]); axs[1].legend(fontsize=8)

fig.tight_layout()
plt.show()

print(f'Intervalo de 95%: [{inf:.4f}; {sup:.4f}]')
print(f'P(theta > 1/3 | dados) = {p_maior:.7f}')
""")

md("""
**Conclusão:** o intervalo de 95% não contém 1/3, e a probabilidade de $\\theta$ ser maior que 1/3 passa de 99,99%. Os dados de Weldon favoreciam levemente o 5 e o 6. Uma explicação comum: nos dados da época, os furos das faces com mais pontos tiram mais material, deslocando o centro de massa.

Note também a escala: a diferença é de **4 milésimos**. Ela só aparece porque há mais de 300 mil dados lançados.
""")

####################################################################################################

md("# **Uma ação como um dado**")

md(r"""
Cada dia útil de uma ação é um lançamento. O retorno diário $r_t$ vira uma face conforme o **sentido** e a **intensidade**:

| | fraco: $\lvert r_t \rvert < z_1\sigma$ | médio: $z_1\sigma \le \lvert r_t \rvert < z_2\sigma$ | forte: $\lvert r_t \rvert \ge z_2\sigma$ |
|---|---|---|---|
| **Alta** (par) | 2 | 4 | 6 |
| **Queda** (ímpar) | 1 | 3 | 5 |

Os limites são escolhidos para que, **se** os retornos fossem gaussianos, simétricos e sem memória, as seis faces tivessem probabilidade 1/6:

\begin{equation}
z_1 = \Phi^{-1}\left(\tfrac{2}{3}\right) \approx 0{,}43,
\qquad
z_2 = \Phi^{-1}\left(\tfrac{5}{6}\right) \approx 0{,}97
\end{equation}

Tudo o que fizer o dado deixar de ser honesto é **viés**: tendência, caudas pesadas ou memória.
""")

md("## **Uma ação artificial**")

md(r"""
Para saber a resposta certa, vamos **sintetizar** a ação com um modelo conhecido, o GARCH(1,1) com ruído $t$ de Student:

\begin{equation}
r_t = \mu + \sigma_t\,\varepsilon_t,
\qquad
\sigma_t^2 = \omega + \alpha\,(r_{t-1}-\mu)^2 + \beta\,\sigma_{t-1}^2
\end{equation}

*   $\mu > 0$: uma pequena tendência de alta.
*   $\sigma_t$ depende do dia anterior: um dia agitado deixa o seguinte mais agitado (memória de volatilidade).
*   $\varepsilon_t$ com $t$ de Student: dias extremos mais frequentes que na gaussiana (caudas pesadas).

Não precisamos dominar o GARCH agora: ele é o "dado viciado" que vamos tentar descobrir só olhando as faces.
""")

cod("""
###################################################################################################
#  Ação artificial: 10 anos de dias úteis

def GeraAcao(n=2520, mu=0.0006, omega=5e-6, alfa=0.09, beta=0.89, gl=5, semente=6):

  gerador = np.random.default_rng(semente)

  ####### ruído t de Student com variância 1

  eps = gerador.standard_t(gl, n) / np.sqrt(gl / (gl - 2))

  ####### recursão do GARCH(1,1)

  s2 = omega / (1 - alfa - beta)            # variância de longo prazo
  r  = np.empty(n)

  for t in range(n):
    r[t] = mu + np.sqrt(s2) * eps[t]
    s2   = omega + alfa * (r[t] - mu) ** 2 + beta * s2

  return r

retornos = GeraAcao()
preco    = 100 * np.exp(np.cumsum(retornos))

fig, axs = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
axs[0].plot(preco, color='k', lw=1)
axs[0].axvspan(0, 1260, color=CINZA, alpha=0.15, label='calibração')
axs[0].set_ylabel('Preço'); axs[0].legend(loc='upper left')
axs[1].bar(np.arange(len(retornos)), 100 * retornos, width=1.0, color=np.where(retornos > 0, AZUL, ROSA))
axs[1].set_ylabel('Retorno diário (%)'); axs[1].set_xlabel('Dia útil')
fig.tight_layout()
plt.show()
""")

md(r"""
## **Do retorno à face**

O desvio padrão $\sigma$ é estimado nos **5 primeiros anos** (calibração) e o dado é lançado nos **5 seguintes** (teste).

**Por que separar?** Se os limites fossem calculados com os mesmos dias que vamos testar, cada intensidade teria exatamente um terço dos dias, e o dado sairia honesto por construção. Essa é a primeira forma de **vazamento** que vamos encontrar no curso.
""")

ex(sol="""
###################################################################################################
#  Exercício 8: converter retornos em faces

Z1 = stats.norm.ppf(2 / 3)
Z2 = stats.norm.ppf(5 / 6)

def FacesDaAcao(r, sigma):

  intensidade = np.abs(r) / sigma

  ####### 0 fraco, 1 médio, 2 forte

  nivel = np.where(intensidade < Z1, 0, np.where(intensidade < Z2, 1, 2))

  ####### pares para alta (2, 4, 6) e ímpares para queda (1, 3, 5)

  return np.where(r > 0, 2 + 2 * nivel, 1 + 2 * nivel)
""", lacuna="""
###################################################################################################
#  Exercício 8: converter retornos em faces

Z1 = stats.norm.ppf(2 / 3)
Z2 = stats.norm.ppf(5 / 6)

def FacesDaAcao(r, sigma):

  intensidade = np.abs(r) / sigma

  ####### 0 fraco, 1 médio, 2 forte

  nivel = ...   # COMPLETE AQUI (use np.where duas vezes)

  ####### pares para alta (2, 4, 6) e ímpares para queda (1, 3, 5)

  return ...    # COMPLETE AQUI
""")

cod("""
assert list(FacesDaAcao(np.array([0.001, -0.001, 0.01, -0.01, 0.03, -0.03]), 0.02)) == [2, 1, 4, 3, 6, 5]

calibracao, teste = retornos[:1260], retornos[1260:]
sigma_cal = calibracao.std()
faces     = FacesDaAcao(teste, sigma_cal)

print(f'sigma da calibração: {100 * sigma_cal:.2f}% ao dia')
print('Primeiros 20 lançamentos:', faces[:20])
""")

md("""
## **Os lançamentos no tempo**

Antes de qualquer conta, **olhe a sequência**. Cada dia é um lançamento; as faces pares (alta) ficam acima da linha pontilhada.

**Pergunta para a turma:** você vê um padrão? Anote a sua crença inicial: a ação tende a subir?
""")

cod("""
###################################################################################################
#  Os 60 primeiros lançamentos do período de teste

CORES_FACE = {1: '#f7a8c8', 3: '#ee6fa3', 5: ROSA, 2: '#9cc9f0', 4: '#4f9be0', 6: AZUL}

fig, ax = plt.subplots(figsize=(11, 3))
for d in range(60):
  ax.add_patch(plt.Rectangle((d - 0.42, faces[d] - 0.42), 0.84, 0.84, color=CORES_FACE[faces[d]]))
  ax.text(d, faces[d], str(faces[d]), ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax.plot(range(60), faces[:60], color=CINZA, lw=0.5, zorder=0)
ax.axhline(3.5, color=CINZA, ls=':')
ax.set_xlim(-1, 60); ax.set_ylim(0.3, 6.7); ax.set_yticks(range(1, 7)); ax.grid(False)
ax.set_xlabel('Dia útil do período de teste'); ax.set_ylabel('Face')
plt.show()
""")

md(r"""
## **A crença sendo atualizada, dia a dia**

A pergunta "a ação tende a subir?" é a pergunta da moeda: $\theta = P(\text{alta})$. A cada dia somamos um lançamento e atualizamos a Beta, exatamente como na seção do dado honesto:

\begin{equation}
\theta \mid D_n \sim \mathrm{Beta}\big(a + k_n,\; b + n - k_n\big),
\qquad k_n = \text{altas nos } n \text{ primeiros dias}
\end{equation}
""")

cod("""
###################################################################################################
#  Atualização sequencial com as três crenças iniciais

alta   = (faces % 2 == 0).astype(int)
n_acum = np.arange(1, len(alta) + 1)
k_acum = np.cumsum(alta)

CRENCAS_INICIAIS = {'Uniforme Beta(1,1)': (1, 1, AZUL), 'Confiante Beta(30,30)': (30, 30, LARANJA),
                    'Desconfiada Beta(2,6)': (2, 6, ROSA)}

fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'width_ratios': [1.6, 1]})
for nome, (a, b, cor) in CRENCAS_INICIAIS.items():
  A, B = a + k_acum, b + n_acum - k_acum
  axs[0].plot(n_acum, A / (A + B), color=cor, lw=1.6, label=nome)
  axs[0].fill_between(n_acum, stats.beta.ppf(0.025, A, B), stats.beta.ppf(0.975, A, B), color=cor, alpha=0.12)
axs[0].axhline(0.5, color='k', ls='--', lw=0.8)
axs[0].set_xscale('log'); axs[0].set_ylim(0.15, 0.85); axs[0].legend(loc='lower right')
axs[0].set_xlabel('Dias observados (escala log)'); axs[0].set_ylabel(r'Crença sobre $\\theta$ = P(alta)')

####### probabilidade de a ação ter tendência de alta, com a priori uniforme

p_maior = stats.beta.sf(0.5, 1 + k_acum, 1 + n_acum - k_acum)
axs[1].plot(n_acum / 252, p_maior, color=AZUL)
axs[1].axhline(0.95, color=VERDE, ls='--', label='certeza de 95%')
axs[1].set_ylim(0, 1.05); axs[1].set_xlabel('Anos observados'); axs[1].set_ylabel(r'$P(\\theta > 0{,}5 \\mid D)$')
axs[1].legend()
fig.tight_layout()
plt.show()

print('P(theta > 0,5) ao fim de cada ano:', [round(float(p_maior[252 * i - 1]), 2) for i in range(1, 6)])
""")

md("""
**Para discutir:**

*   As três crenças iniciais terminam no mesmo lugar: com dados suficientes, **a evidência vence a priori**.
*   A faixa estreita devagar: a incerteza cai com $1/\\sqrt{n}$.
*   A certeza passa de 95% no terceiro ano e depois **volta a cair**. Quem parasse de observar no momento em que o resultado agradou teria "provado" a tendência. Escolher quando parar é uma forma de **viés**.
""")

md(r"""
## **O dado é honesto?**

Com seis faces, a verossimilhança é **multinomial** e a priori conjugada é a **Dirichlet**, a generalização da Beta:

\begin{equation}
p(\boldsymbol{\theta} \mid \mathbf{n}) = \mathrm{Dir}(1 + n_1, \dots, 1 + n_6),
\qquad
p(\theta_i \mid \mathbf{n}) = \mathrm{Beta}\big(1 + n_i,\; 5 + N - n_i\big)
\end{equation}

Para a **tendência**, basta par contra ímpar: é exatamente o problema do dado honesto da primeira parte.
""")

cod("""
###################################################################################################
#  Frequência de cada face com intervalo de 95% e posteriori de P(alta)

N_t      = len(faces)
contagem = np.bincount(faces, minlength=7)[1:]
media    = (1 + contagem) / (6 + N_t)
inf_     = stats.beta.ppf(0.025, 1 + contagem, 5 + N_t - contagem)
sup_     = stats.beta.ppf(0.975, 1 + contagem, 5 + N_t - contagem)

k_alta   = (faces % 2 == 0).sum()

fig, axs = plt.subplots(1, 2, figsize=(12, 4))

rotulos = ['1 queda\\nfraca', '2 alta\\nfraca', '3 queda\\nmédia', '4 alta\\nmédia', '5 queda\\nforte', '6 alta\\nforte']
axs[0].bar(range(1, 7), media, color=[ROSA, AZUL] * 3, alpha=0.8)
axs[0].errorbar(range(1, 7), media, yerr=[media - inf_, sup_ - media], fmt='none', ecolor='k', capsize=4)
axs[0].axhline(1 / 6, color='k', ls='--', lw=1, label='1/6 (honesto)')
axs[0].set_xticks(range(1, 7)); axs[0].set_xticklabels(rotulos, fontsize=9)
axs[0].set_ylabel('P(face)'); axs[0].legend()

z = np.linspace(0.44, 0.60, 800)
axs[1].fill_between(z, beta_pdf(z, 1 + k_alta, 1 + N_t - k_alta), color=AZUL, alpha=0.4)
axs[1].axvline(0.5, color='k', ls='--', lw=1)
axs[1].set_xlabel(r'$\\theta$ = P(alta)'); axs[1].set_yticks([]); axs[1].set_title('Tendência')

fig.tight_layout()
plt.show()

print('Contagem por face:', dict(zip(range(1, 7), contagem.tolist())))
print(f'P(alta) estimada = {k_alta / N_t:.3f}    P(theta > 0,5 | dados) = {stats.beta.sf(0.5, 1 + k_alta, 1 + N_t - k_alta):.2f}')
""")

md("""
**O que lemos:**

*   Movimentos **fracos** aparecem mais que 1/6 e **médios** menos: os retornos têm caudas pesadas e não são gaussianos.
*   A ação sobe em cerca de 52% dos dias, mas com 5 anos a probabilidade de a tendência ser real fica perto de 87%. Sabemos que ela existe porque fomos nós que a colocamos no modelo; com uma ação real, não saberíamos.
""")

md(r"""
## **O dado tem memória?**

Um dado de verdade não lembra o lançamento anterior. Vamos medir a probabilidade da intensidade de hoje dada a de ontem:

\begin{equation}
P_{ij} = P(\text{hoje} = j \mid \text{ontem} = i) \approx \frac{n_{ij}}{\sum_j n_{ij}}
\end{equation}

Como comparação, **embaralhamos** os mesmos dias: as frequências continuam iguais, mas a ordem, e portanto a memória, desaparece.
""")

ex(sol="""
###################################################################################################
#  Exercício 9: matriz de transição entre intensidades (fraco, médio, forte)

def MatrizTransicao(faces):

  nivel = (faces - 1) // 2                      # 0 fraco, 1 médio, 2 forte
  M     = np.zeros((3, 3))

  for ontem, hoje in zip(nivel[:-1], nivel[1:]):
    M[ontem, hoje] += 1

  return M / M.sum(axis=1, keepdims=True)
""", lacuna="""
###################################################################################################
#  Exercício 9: matriz de transição entre intensidades (fraco, médio, forte)

def MatrizTransicao(faces):

  nivel = (faces - 1) // 2                      # 0 fraco, 1 médio, 2 forte
  M     = np.zeros((3, 3))

  for ontem, hoje in zip(nivel[:-1], nivel[1:]):
    ...   # COMPLETE AQUI: conte a transição

  return ...   # COMPLETE AQUI: normalize cada linha
""")

cod("""
assert np.allclose(MatrizTransicao(np.array([1, 2, 5, 6, 3, 4])), [[0.5, 0, 0.5], [0, 1, 0], [0, 0.5, 0.5]])
assert np.allclose(MatrizTransicao(faces).sum(axis=1), 1)

embaralhadas = np.random.default_rng(1).permutation(faces)
NOMES = ['fraco', 'médio', 'forte']

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, f, titulo in [(axs[0], faces, 'Ação: ordem real'), (axs[1], embaralhadas, 'Mesmos dias, embaralhados')]:
  M = MatrizTransicao(f)
  ax.imshow(M, cmap='Blues', vmin=0.15, vmax=0.5)
  for i in range(3):
    for j in range(3):
      ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=12)
  ax.set_xticks(range(3)); ax.set_xticklabels(NOMES); ax.set_yticks(range(3)); ax.set_yticklabels(NOMES)
  ax.set_xlabel('Hoje'); ax.set_ylabel('Ontem'); ax.set_title(titulo); ax.grid(False)
fig.tight_layout()
plt.show()

forte = np.isin(faces, [5, 6])
print(f'P(forte)              = {forte.mean():.3f}')
print(f'P(forte | forte ontem) = {forte[1:][forte[:-1]].mean():.3f}')
""")

md(r"""
## **O dado muda com o tempo?**

Vamos olhar ano a ano: o intervalo de 95% para $P(\text{alta})$ e a volatilidade anual, $\sigma_{\text{anual}} = \sigma_{\text{diário}}\sqrt{252}$.
""")

cod("""
###################################################################################################
#  Ano a ano

anos = len(retornos) // 252

fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))

for a in range(anos):
  x = retornos[a * 252:(a + 1) * 252]
  k, n = (x > 0).sum(), len(x)
  lo, hi = stats.beta.ppf([0.025, 0.975], 1 + k, 1 + n - k)
  axs[0].plot([a + 1, a + 1], [lo, hi], color=LARANJA, lw=4)
  axs[0].plot(a + 1, (1 + k) / (2 + n), 'ko', ms=4)
  axs[1].bar(a + 1, 100 * x.std() * np.sqrt(252), color=ROSA)

axs[0].axhline(0.5, color='k', ls='--', lw=1)
axs[0].set_xlabel('Ano'); axs[0].set_ylabel('P(alta): intervalo de 95%')
axs[1].set_xlabel('Ano'); axs[1].set_ylabel('Volatilidade anual (%)')
fig.tight_layout()
plt.show()
""")

md("""
Com 252 lançamentos por ano, a tendência some no ruído. Já a volatilidade muda claramente: o "dado" de um ano agitado não é o mesmo de um ano calmo.

## **Os limites do modelo**

> *"Todos os modelos estão errados, mas alguns são úteis."* George Box

| O dado captura | O dado ignora |
|---|---|
| a tendência (par contra ímpar) | a memória entre os dias |
| as caudas pesadas (fraco e forte contra médio) | a mudança de regime |
| a incerteza sobre tudo isso | notícias, volume, juros, outras ações, custos de operar |

Um modelo mais próximo da realidade existe (o próprio GARCH é um passo nessa direção), mas pede mais **tempo** de estudo e validação, mais **dados** (intradiários, notícias, muitas vezes pagos) e mais **computação**. Em um projeto, a pergunta certa não é "qual o modelo mais realista?", e sim **"quanto realismo a decisão precisa, e quanto custa?"**.
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Monty Hall com Bayes.** Você escolhe a porta 1 e o apresentador, que sabe onde está o carro, abre a porta 3. Calcule $P(\\text{carro na 2} \\mid \\text{abriu a 3})$ e confirme por simulação.
2.   Refaça supondo que o apresentador **não** sabe onde está o carro e abriu a porta 3 por sorte (sem revelar o carro). O que muda?
3.   Repita o experimento do dado honesto com uma quarta priori, Beta(0,5; 0,5). Ela converge mais rápido ou mais devagar que a uniforme? Por quê?
4.   **Uma ação real.** Baixe 10 anos de uma ação ou do Ibovespa e repita a análise. O dado dela é honesto? Tem memória? Guarde o CSV com a data da coleta, para que o resultado possa ser reproduzido. Uma forma de baixar:

```python
# !pip install yfinance
import yfinance as yf
serie = yf.download('^BVSP', start='2015-01-01', end='2025-01-01')['Close']
serie.to_csv('ibovespa_2015_2024.csv')
retornos_reais = np.log(serie).diff().dropna().values.ravel()
```

5.   **Projeto integrador:** escreva a pergunta de negócio do grupo e a priori do grupo: o que vocês esperam encontrar, e com que confiança.
""")

md("# **Referências**")

md("""
https://allendowney.github.io/ThinkBayes2/

https://xcelab.net/rm/statistical-rethinking/

https://en.wikipedia.org/wiki/Cromwell%27s_rule

https://en.wikipedia.org/wiki/Bernstein%E2%80%93von_Mises_theorem

K. Pearson. On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling. *Philosophical Magazine*, 50:157-175, 1900.

J. Labby. Weldon's dice, automated. *Chance*, 22(4):6-13, 2009.
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula01_{versao}.ipynb'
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
