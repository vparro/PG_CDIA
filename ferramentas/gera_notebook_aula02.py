####################################################################################################
#  Gera os notebooks da Aula 02 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula02.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula02', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula02/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 02 - Naive Bayes, matriz de confusão e desbalanceamento**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Transformar o teorema de Bayes em um **classificador** de sentimentos.
2.   Resolver **à mão** o exemplo de Jurafsky: *"predictable with no fun"*.
3.   Implementar o **Naive Bayes do zero**: tokenização, contagens, logaritmos e suavização de Laplace.
4.   Treinar com **avaliações reais** de produtos em português (corpus B2W-Reviews01).
5.   Avaliar com **matriz de confusão**, precisão, revocação e F1, calculadas à mão.
6.   Comparar com a **linha de base** e com a **regressão logística**.
7.   **Caçar o erro** de um classificador com 97% de acurácia que não serve para nada.

As células marcadas com **Exercício** têm uma lacuna e um `assert` que confirma se a resposta está correta.
""")

md("# **Bibliotecas e instalações**")

cod("""
###################################################################################################
#  Bibliotecas gerais

import math
import re
import collections
import numpy as np
import pandas as pd

###################################################################################################
#  Bibliotecas gráficas

import matplotlib.pyplot as plt

###################################################################################################
#  Bibliotecas específicas - usadas para conferir o que fazemos do zero

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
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

rng = np.random.default_rng(2026)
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

md("## **Tokenização**")

md(r"""
O Naive Bayes vê o documento como um **saco de palavras**: a ordem é descartada e só importa quais palavras aparecem e quantas vezes.

Nossa tokenização é a mais simples possível: letras minúsculas e sequências de letras (incluindo acentos). Números e pontuação são descartados.
""")

ex(sol="""
###################################################################################################
#  Exercício 1: tokenização

def Tokeniza(texto):
  return re.findall(r'[a-zà-ú]+', texto.lower())
""", lacuna="""
###################################################################################################
#  Exercício 1: tokenização
#  Dica: re.findall com o padrão r'[a-zà-ú]+' sobre o texto em minúsculas

def Tokeniza(texto):
  return ...   # COMPLETE AQUI
""")

cod("""
assert Tokeniza('Não GOSTEI, entrega demorou 15 dias!') == ['não', 'gostei', 'entrega', 'demorou', 'dias']
print(Tokeniza('Produto ótimo, chegou antes do prazo.'))
""")

md("## **O classificador Naive Bayes**")

md(r"""
Para um documento $d$ com palavras $w_1, \dots, w_n$, escolhemos a classe

\begin{equation}
\hat c = \underset{c \in \mathcal{C}}{\arg\max} \Big[ \log P(c) + \sum_{i=1}^{n} \log P(w_i \mid c) \Big]
\end{equation}

com as probabilidades estimadas por contagem no treino e **suavização de Laplace**:

\begin{equation}
\hat P(c) = \frac{N_c}{N_{\text{doc}}},
\qquad
\hat P(w \mid c) = \frac{\operatorname{cont}(w, c) + 1}{\sum_{v \in V} \operatorname{cont}(v, c) + |V|}
\end{equation}

**Atenção a duas correções em relação ao material anterior:**

*   O logaritmo do produto é a **soma dos logaritmos**: $\log \prod_i P(w_i \mid c) = \sum_i \log P(w_i \mid c)$, e não $\log\big(\sum_i \log P(w_i \mid c)\big)$.
*   O denominador de Laplace soma $|V|$, e não 1. Só assim as probabilidades de todas as palavras somam 1.
""")

ex(sol="""
###################################################################################################
#  Exercício 2: treino (contagens) e verossimilhança suavizada

class NaiveBayes:

  def fit(self, textos, y):

    self.classes  = np.unique(y)

    ####### contagem de palavras por classe

    self.contagem = {c: collections.Counter() for c in self.classes}
    for texto, c in zip(textos, y):
      self.contagem[c].update(Tokeniza(texto))

    ####### vocabulário, total de palavras por classe e priori

    self.V          = set().union(*self.contagem.values())
    self.total      = {c: sum(self.contagem[c].values()) for c in self.classes}
    self.log_priori = {c: np.log(np.mean(np.asarray(y) == c)) for c in self.classes}

    return self

  def log_veross(self, w, c):
    return np.log((self.contagem[c][w] + 1) / (self.total[c] + len(self.V)))
""", lacuna="""
###################################################################################################
#  Exercício 2: treino (contagens) e verossimilhança suavizada

class NaiveBayes:

  def fit(self, textos, y):

    self.classes  = np.unique(y)

    ####### contagem de palavras por classe

    self.contagem = {c: collections.Counter() for c in self.classes}
    for texto, c in zip(textos, y):
      ...   # COMPLETE AQUI: atualize a contagem da classe c com os tokens do texto

    ####### vocabulário, total de palavras por classe e priori

    self.V          = set().union(*self.contagem.values())
    self.total      = {c: sum(self.contagem[c].values()) for c in self.classes}
    self.log_priori = {c: np.log(np.mean(np.asarray(y) == c)) for c in self.classes}

    return self

  def log_veross(self, w, c):
    return ...   # COMPLETE AQUI: log da probabilidade suavizada de Laplace
""")

ex(sol="""
###################################################################################################
#  Exercício 3: predição em logaritmos

def LogPosteriori(modelo, texto):

  ####### palavras fora do vocabulário do treino são ignoradas

  palavras = [w for w in Tokeniza(texto) if w in modelo.V]

  return np.array([modelo.log_priori[c] + sum(modelo.log_veross(w, c) for w in palavras)
                   for c in modelo.classes])

def Probabilidades(modelo, textos):

  L = np.array([LogPosteriori(modelo, t) for t in textos])

  ####### normalização estável: subtrai o máximo antes da exponencial

  L = L - L.max(axis=1, keepdims=True)
  P = np.exp(L)

  return P / P.sum(axis=1, keepdims=True)

def Prediz(modelo, textos):
  return modelo.classes[Probabilidades(modelo, textos).argmax(axis=1)]

NaiveBayes.prob    = Probabilidades
NaiveBayes.predict = Prediz
""", lacuna="""
###################################################################################################
#  Exercício 3: predição em logaritmos

def LogPosteriori(modelo, texto):

  ####### palavras fora do vocabulário do treino são ignoradas

  palavras = [w for w in Tokeniza(texto) if w in modelo.V]

  return np.array([...   # COMPLETE AQUI: log priori + soma das log-verossimilhanças
                   for c in modelo.classes])

def Probabilidades(modelo, textos):

  L = np.array([LogPosteriori(modelo, t) for t in textos])

  ####### normalização estável: subtrai o máximo antes da exponencial

  L = L - L.max(axis=1, keepdims=True)
  P = np.exp(L)

  return P / P.sum(axis=1, keepdims=True)

def Prediz(modelo, textos):
  return modelo.classes[Probabilidades(modelo, textos).argmax(axis=1)]

NaiveBayes.prob    = Probabilidades
NaiveBayes.predict = Prediz
""")

md("## **Matriz de confusão e métricas**")

md(r"""
Escolhida uma **classe de interesse** (a "positiva" da métrica), contamos:

| | Predito: interesse | Predito: outra |
|---|---|---|
| **Real: interesse** | VP | FN |
| **Real: outra** | FP | VN |

\begin{equation}
\text{Acurácia} = \frac{VP + VN}{\text{total}},
\quad
\text{Precisão} = \frac{VP}{VP + FP},
\quad
\text{Revocação} = \frac{VP}{VP + FN},
\quad
F_1 = \frac{2\,P\,R}{P + R}
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 4: métricas a partir da matriz de confusão

def Metricas(y_real, y_pred, interesse):

  y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)

  VP = np.sum((y_real == interesse) & (y_pred == interesse))
  FN = np.sum((y_real == interesse) & (y_pred != interesse))
  FP = np.sum((y_real != interesse) & (y_pred == interesse))
  VN = np.sum((y_real != interesse) & (y_pred != interesse))

  precisao  = VP / (VP + FP) if VP + FP > 0 else 0.0
  revocacao = VP / (VP + FN) if VP + FN > 0 else 0.0
  f1        = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao > 0 else 0.0

  return {'VP': int(VP), 'FN': int(FN), 'FP': int(FP), 'VN': int(VN),
          'acuracia': (VP + VN) / len(y_real), 'precisao': precisao, 'revocacao': revocacao, 'f1': f1}
""", lacuna="""
###################################################################################################
#  Exercício 4: métricas a partir da matriz de confusão

def Metricas(y_real, y_pred, interesse):

  y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)

  VP = np.sum((y_real == interesse) & (y_pred == interesse))
  FN = ...   # COMPLETE AQUI
  FP = ...   # COMPLETE AQUI
  VN = np.sum((y_real != interesse) & (y_pred != interesse))

  precisao  = ...   # COMPLETE AQUI (cuidado com divisão por zero)
  revocacao = ...   # COMPLETE AQUI
  f1        = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao > 0 else 0.0

  return {'VP': int(VP), 'FN': int(FN), 'FP': int(FP), 'VN': int(VN),
          'acuracia': (VP + VN) / len(y_real), 'precisao': precisao, 'revocacao': revocacao, 'f1': f1}
""")

cod("""
m = Metricas([1, 1, 1, 0, 0], [1, 0, 1, 1, 0], interesse=1)
assert (m['VP'], m['FN'], m['FP'], m['VN']) == (2, 1, 1, 1)
assert math.isclose(m['precisao'], 2 / 3) and math.isclose(m['revocacao'], 2 / 3)
print('Metricas: ok')

def MostraConfusao(y_real, y_pred, interesse, nomes, ax=None):

  m = Metricas(y_real, y_pred, interesse)
  M = np.array([[m['VP'], m['FN']], [m['FP'], m['VN']]])
  ax = ax or plt.gca()
  ax.imshow(M, cmap='Blues', vmin=0, vmax=M.max() * 1.3)
  rot = [['VP', 'FN'], ['FP', 'VN']]
  for i in range(2):
    for j in range(2):
      ax.text(j, i, f'{rot[i][j]}\\n{M[i, j]}', ha='center', va='center', fontsize=12,
              color='white' if M[i, j] > M.max() * 0.5 else 'black')
  ax.set_xticks([0, 1]); ax.set_xticklabels(nomes); ax.set_yticks([0, 1]); ax.set_yticklabels(nomes)
  ax.set_xlabel('Predito'); ax.set_ylabel('Real'); ax.grid(False)
  return m
""")

####################################################################################################

md("# **O exemplo de Jurafsky à mão**")

md("""
Cinco críticas de cinema, já rotuladas, e uma frase nova: *"predictable with no fun"*. Ela é positiva ou negativa?

Exemplo de D. Jurafsky e J. Martin, *Speech and Language Processing*, capítulo 4.
""")

cod("""
###################################################################################################
#  Corpus mínimo

treino_mini = ['just plain boring',
               'entirely predictable and lacks energy',
               'no surprises and very few laughs',
               'very powerful',
               'the most fun film of the summer']
rotulo_mini = np.array(['-', '-', '-', '+', '+'])

nb_mini = NaiveBayes().fit(treino_mini, rotulo_mini)

print('|V| =', len(nb_mini.V))
print('Palavras por classe:', nb_mini.total)
print('Priori:', {c: round(float(np.exp(v)), 2) for c, v in nb_mini.log_priori.items()})
""")

md(r"""
Pela fórmula, para a classe negativa:

\begin{equation}
P(-)\prod_{w} P(w \mid -) = \frac{3}{5} \cdot \frac{(1+1)}{14+20} \cdot \frac{(1+1)}{14+20} \cdot \frac{(0+1)}{14+20} \approx 6{,}1 \times 10^{-5}
\end{equation}

Complete o cálculo para as duas classes e confira com o modelo.
""")

ex(sol="""
###################################################################################################
#  Exercício 5: o cálculo à mão

frase    = 'predictable with no fun'
palavras = [w for w in Tokeniza(frase) if w in nb_mini.V]     # 'with' fica de fora

produto = {}
for c in nb_mini.classes:
  p = np.exp(nb_mini.log_priori[c])
  for w in palavras:
    p *= (nb_mini.contagem[c][w] + 1) / (nb_mini.total[c] + len(nb_mini.V))
  produto[c] = p

print('Palavras usadas:', palavras)
print({c: f'{v:.2e}' for c, v in produto.items()})
""", lacuna="""
###################################################################################################
#  Exercício 5: o cálculo à mão

frase    = 'predictable with no fun'
palavras = [w for w in Tokeniza(frase) if w in nb_mini.V]     # 'with' fica de fora

produto = {}
for c in nb_mini.classes:
  p = ...   # COMPLETE AQUI: comece pela priori
  for w in palavras:
    p *= ...   # COMPLETE AQUI: multiplique pela probabilidade suavizada de w na classe c
  produto[c] = p

print('Palavras usadas:', palavras)
print({c: f'{v:.2e}' for c, v in produto.items()})
""")

cod("""
assert math.isclose(produto['-'], 3/5 * 2 * 2 * 1 / 34**3)
assert math.isclose(produto['+'], 2/5 * 1 * 1 * 2 / 29**3)

print('Classe prevista pelo modelo:', nb_mini.predict([frase])[0])
print('P(classe | frase):', dict(zip(nb_mini.classes, nb_mini.prob([frase])[0].round(3))))
""")

md("## **Por que logaritmos**")

cod("""
###################################################################################################
#  Produto de muitas probabilidades pequenas: underflow

p = np.full(100, 1e-4)

print('Produto direto:      ', np.prod(p))
print('Soma dos logaritmos: ', np.sum(np.log(p)))
print('Em base 10:           10 ^', np.sum(np.log10(p)))
""")

md("## **Laplace mantém a soma igual a 1**")

cod("""
for c in nb_mini.classes:
  soma = sum(np.exp(nb_mini.log_veross(w, c)) for w in nb_mini.V)
  print(f'Classe {c}: soma de P(w | c) sobre o vocabulário = {soma:.6f}')
  assert math.isclose(soma, 1.0)

####### Com +1 no denominador (erro do material anterior), a soma não fecha

c = '-'
soma_errada = sum((nb_mini.contagem[c][w] + 1) / (nb_mini.total[c] + 1) for w in nb_mini.V)
print(f'Com +1 no denominador, a soma seria {soma_errada:.3f}')
""")

####################################################################################################

md("# **Dados reais: avaliações de produtos**")

md("""
O corpus **B2W-Reviews01** tem 132 373 avaliações de clientes da Americanas.com, escritas entre janeiro e maio de 2018, com nota de 1 a 5 estrelas e a resposta à pergunta "recomendaria a um amigo?".

Usamos uma **amostra de 20 000 avaliações** (sem as de 3 estrelas e sem texto vazio), guardada em `dados/b2w_avaliacoes_amostra.csv.gz`.

**Fonte:** L. Real, M. Oshiro, A. Mafra. *B2W-Reviews01: an open product reviews corpus*. STIL, 2019. https://github.com/americanas-tech/b2w-reviews01. Licença CC BY-NC-SA 4.0, B2W Digital.
""")

cod("""
###################################################################################################
#  Leitura

avaliacoes = CarregaDados('b2w_avaliacoes_amostra.csv.gz')

####### Rótulo: positiva (4 ou 5 estrelas) e negativa (1 ou 2)

avaliacoes['sentimento'] = np.where(avaliacoes['overall_rating'] >= 4, 'positivo', 'negativo')

print(avaliacoes.shape)
avaliacoes[['review_title', 'review_text', 'overall_rating', 'sentimento']].sample(5, random_state=1)
""")

cod("""
###################################################################################################
#  Distribuição das estrelas e das classes

fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))

contagem_estrelas = avaliacoes['overall_rating'].value_counts().sort_index()
axs[0].bar(contagem_estrelas.index, contagem_estrelas.values, color=[ROSA, ROSA, AZUL, AZUL])
axs[0].set_xlabel('Estrelas'); axs[0].set_ylabel('Avaliações'); axs[0].set_xticks(range(1, 6))

classes = avaliacoes['sentimento'].value_counts()
axs[1].bar(classes.index, classes.values, color=[AZUL, ROSA])
for i, v in enumerate(classes.values):
  axs[1].text(i, v + 200, f'{v / len(avaliacoes):.1%}', ha='center')
axs[1].set_ylabel('Avaliações')

fig.tight_layout()
plt.show()
""")

md("""
## **Treino e teste**

Separamos **80% para treino** e **20% para teste**. O teste só é usado no fim: é ele que simula avaliações que o modelo nunca viu.
""")

cod("""
###################################################################################################
#  Divisão treino e teste com semente fixa

indices = rng.permutation(len(avaliacoes))
n_treino = int(0.8 * len(avaliacoes))

treino = avaliacoes.iloc[indices[:n_treino]]
teste  = avaliacoes.iloc[indices[n_treino:]]

X_treino, y_treino = treino['review_text'].values, treino['sentimento'].values
X_teste,  y_teste  = teste['review_text'].values,  teste['sentimento'].values

print(f'Treino: {len(treino)}   Teste: {len(teste)}')
""")

cod("""
###################################################################################################
#  Treino do Naive Bayes do zero

nb = NaiveBayes().fit(X_treino, y_treino)

print(f'Vocabulário: {len(nb.V)} palavras')
print('Palavras mais comuns em cada classe:')
for c in nb.classes:
  print(f'  {c}: {[w for w, _ in nb.contagem[c].most_common(12)]}')
""")

md(r"""
As palavras mais comuns são quase as mesmas nas duas classes. O que separa as classes é a **razão de verossimilhanças**:

\begin{equation}
\log \frac{P(w \mid \text{positivo})}{P(w \mid \text{negativo})}
\end{equation}
""")

cod("""
###################################################################################################
#  Palavras mais indicativas de cada classe

docs  = collections.Counter(w for t in X_treino for w in set(Tokeniza(t)))   # em quantas avaliações aparece
razao = {w: nb.log_veross(w, 'positivo') - nb.log_veross(w, 'negativo')
         for w in nb.V if docs[w] >= 60 and len(w) > 2}

ordem = sorted(razao, key=razao.get)
neg, pos = ordem[:12], ordem[-12:]

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(range(12), [razao[w] for w in neg], color=ROSA)
ax.barh(range(12, 24), [razao[w] for w in pos], color=AZUL)
ax.set_yticks(range(24)); ax.set_yticklabels(neg + pos)
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel('log P(w | positivo) - log P(w | negativo)')
ax.set_title('O que o modelo aprendeu')
plt.show()
""")

md("""
**Para pensar:** as palavras negativas falam de **processo** (devolução, cancelamento, dinheiro, retorno), não só de sentimento. Para a empresa, isso já é uma descoberta que vale mais que o classificador.

**Dados reais são sujos:** procure no vocabulário palavras grudadas como `entregademora`. Elas vêm de textos sem espaço depois da pontuação.
""")

####################################################################################################

md("# **Avaliando o classificador**")

cod("""
###################################################################################################
#  Predição no teste e matriz de confusão

pred_teste = nb.predict(X_teste)

fig, ax = plt.subplots(figsize=(4.5, 4))
m_pos = MostraConfusao(y_teste, pred_teste, 'positivo', ['positivo', 'negativo'], ax)
plt.show()

m_neg = Metricas(y_teste, pred_teste, 'negativo')

print(f'Acurácia: {m_pos["acuracia"]:.3f}')
print(f'{"classe":10s} {"precisão":>9s} {"revocação":>10s} {"F1":>6s}')
for nome, m in [('positivo', m_pos), ('negativo', m_neg)]:
  print(f'{nome:10s} {m["precisao"]:9.3f} {m["revocacao"]:10.3f} {m["f1"]:6.3f}')
""")

cod("""
###################################################################################################
#  Conferência com o scikit-learn

assert math.isclose(m_neg['f1'], metrics.f1_score(y_teste, pred_teste, pos_label='negativo'))
assert math.isclose(m_pos['precisao'], metrics.precision_score(y_teste, pred_teste, pos_label='positivo'))
print('Métricas conferem com sklearn.metrics.')
""")

md("## **A linha de base**")

md("""
Antes de comemorar, compare com o modelo mais simples possível: **sempre prever a classe mais comum do treino**.
""")

ex(sol="""
###################################################################################################
#  Exercício 6: linha de base

classe_comum   = pd.Series(y_treino).value_counts().idxmax()
pred_base      = np.full(len(y_teste), classe_comum)
acuracia_base  = np.mean(pred_base == y_teste)

print(f'Linha de base ("sempre {classe_comum}"): {acuracia_base:.3f}')
print(f'Naive Bayes:                         {m_pos["acuracia"]:.3f}')
""", lacuna="""
###################################################################################################
#  Exercício 6: linha de base

classe_comum   = ...   # COMPLETE AQUI: a classe mais frequente NO TREINO
pred_base      = np.full(len(y_teste), classe_comum)
acuracia_base  = ...   # COMPLETE AQUI

print(f'Linha de base ("sempre {classe_comum}"): {acuracia_base:.3f}')
print(f'Naive Bayes:                         {m_pos["acuracia"]:.3f}')
""")

cod("""
assert classe_comum == 'positivo' and 0.69 < acuracia_base < 0.72
print('ok')
""")

md("## **Conferência com o scikit-learn e comparação com a regressão logística**")

md("""
O `MultinomialNB` faz o mesmo que o nosso código. Note que o `CountVectorizer` é ajustado **só no treino**: o vocabulário do teste não pode influenciar o modelo.

A regressão logística, que vocês já conhecem, é um classificador **discriminativo**: modela direto $P(c \\mid d)$, sem passar por $P(d \\mid c)$.
""")

cod("""
###################################################################################################
#  Mesmo pré-processamento: minúsculas e sequências de letras

vetorizador = CountVectorizer(token_pattern=r'[a-zà-ú]+', lowercase=True)
A_treino = vetorizador.fit_transform(X_treino)     # ajusta o vocabulário só no treino
A_teste  = vetorizador.transform(X_teste)

nb_sk = MultinomialNB(alpha=1.0).fit(A_treino, y_treino)
pred_sk = nb_sk.predict(A_teste)
print(f'Concordância entre o nosso NB e o MultinomialNB: {np.mean(pred_sk == pred_teste):.4f}')

rl = LogisticRegression(max_iter=2000).fit(A_treino, y_treino)
pred_rl = rl.predict(A_teste)

for nome, p in [('Linha de base', pred_base), ('Naive Bayes', pred_teste), ('Regressão logística', pred_rl)]:
  m = Metricas(y_teste, p, 'negativo')
  print(f'{nome:20s} acurácia {m["acuracia"]:.3f}   F1 das negativas {m["f1"]:.3f}')
""")

####################################################################################################

md("# **Caça ao erro: 97% de acurácia**")

md("""
Um colega trabalha num problema parecido, mas em que só **3% das avaliações são negativas**, e o objetivo é **encontrar as reclamações** para o atendimento agir. Ele entregou o código abaixo, gerado com ajuda de uma IA, e comemorou a acurácia.

**Leia o código e liste os problemas antes de rodar a célula seguinte.**
""")

cod("""
###################################################################################################
#  Dados desbalanceados: 3% de negativas no treino e no teste

def Desbalanceia(df, fracao_negativa, semente):
  pos = df[df['sentimento'] == 'positivo']
  neg = df[df['sentimento'] == 'negativo']
  n_neg = int(fracao_negativa / (1 - fracao_negativa) * len(pos))
  return pd.concat([pos, neg.sample(n_neg, random_state=semente)])

treino3 = Desbalanceia(treino, 0.03, 1)
teste3  = Desbalanceia(teste, 0.03, 2)

###################################################################################################
#  Código do colega

vec = CountVectorizer()
vec.fit(pd.concat([treino3, teste3])['review_text'])
modelo = MultinomialNB().fit(vec.transform(treino3['review_text']), treino3['sentimento'])
print('Acurácia:', modelo.score(vec.transform(teste3['review_text']), teste3['sentimento']))
""")

md("""
**Problemas que deveríamos encontrar:**

1.   Nenhuma **linha de base**: com 97% de positivas, o chute "sempre positivo" já acerta 97%.
2.   A métrica não responde à pergunta: o objetivo é **encontrar negativas**, então importa a **revocação** delas.
3.   O vocabulário foi ajustado com o **teste** junto (`vec.fit` em treino e teste): pequeno vazamento.
4.   Não há matriz de confusão: não sabemos onde o modelo erra.

Vamos refazer do jeito certo.
""")

cod("""
###################################################################################################
#  Avaliação correta

nb3 = NaiveBayes().fit(treino3['review_text'].values, treino3['sentimento'].values)
p_neg = nb3.prob(teste3['review_text'].values)[:, list(nb3.classes).index('negativo')]
y3    = teste3['sentimento'].values

pred3 = np.where(p_neg > 0.5, 'negativo', 'positivo')
m3    = Metricas(y3, pred3, 'negativo')

print(f'Linha de base: {np.mean(y3 == "positivo"):.3f}')
print(f'Acurácia:      {m3["acuracia"]:.3f}')
print(f'Revocação das negativas: {m3["revocacao"]:.2f}   precisão: {m3["precisao"]:.2f}')
""")

md(r"""
## **Mover o limiar**

O classificador decide "negativo" quando $P(- \mid d) > 0{,}5$. Nada obriga a usar 0,5: o limiar deve vir do **custo de cada erro**.

Suponha que deixar passar uma reclamação (FN) custe **10 vezes** mais que acionar o atendimento à toa (FP):

\begin{equation}
\text{Custo}(\text{limiar}) = 10 \cdot FN(\text{limiar}) + 1 \cdot FP(\text{limiar})
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 7: custo em função do limiar

limiares = np.geomspace(1e-5, 0.9, 80)
custo, revocacao, precisao = [], [], []

for L in limiares:
  pred_L = np.where(p_neg > L, 'negativo', 'positivo')
  m = Metricas(y3, pred_L, 'negativo')
  custo.append(10 * m['FN'] + 1 * m['FP'])
  revocacao.append(m['revocacao']); precisao.append(m['precisao'])

melhor = limiares[int(np.argmin(custo))]
""", lacuna="""
###################################################################################################
#  Exercício 7: custo em função do limiar

limiares = np.geomspace(1e-5, 0.9, 80)
custo, revocacao, precisao = [], [], []

for L in limiares:
  pred_L = np.where(p_neg > L, 'negativo', 'positivo')
  m = Metricas(y3, pred_L, 'negativo')
  custo.append(...)   # COMPLETE AQUI: 10 * FN + 1 * FP
  revocacao.append(m['revocacao']); precisao.append(m['precisao'])

melhor = ...   # COMPLETE AQUI: o limiar de menor custo
""")

cod("""
assert melhor < 0.5
m_melhor = Metricas(y3, np.where(p_neg > melhor, 'negativo', 'positivo'), 'negativo')

fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].semilogx(limiares, custo, color='k', lw=2)
axs[0].axvline(melhor, color=VERDE, ls='--', label=f'menor custo: {melhor:.4f}')
axs[0].axvline(0.5, color=CINZA, ls=':', label='limiar padrão 0,5')
axs[0].set_xlabel('Limiar'); axs[0].set_ylabel('Custo (10 FN + FP)'); axs[0].legend()

axs[1].semilogx(limiares, revocacao, color=ROSA, lw=2, label='revocação')
axs[1].semilogx(limiares, precisao, color=LARANJA, lw=2, label='precisão')
axs[1].axvline(melhor, color=VERDE, ls='--')
axs[1].set_xlabel('Limiar'); axs[1].set_ylim(0, 1.02); axs[1].legend(); axs[1].set_title('Classe negativa')

fig.tight_layout()
plt.show()

print(f'Limiar 0,5:   revocação {m3["revocacao"]:.2f}  precisão {m3["precisao"]:.2f}  custo {10 * m3["FN"] + m3["FP"]}')
print(f'Limiar {melhor:.4f}: revocação {m_melhor["revocacao"]:.2f}  precisão {m_melhor["precisao"]:.2f}  custo {10 * m_melhor["FN"] + m_melhor["FP"]}')
""")

md("""
**Lição:** o mesmo modelo, com outro limiar, passa a servir para o negócio. Quem define o limiar não é o algoritmo: é o **custo do erro**, que vem do documento de requisitos do projeto. Na Aula 3, essa varredura de limiares vira a **curva ROC**.

## **Os limites do modelo**

| O Naive Bayes captura | O Naive Bayes ignora |
|---|---|
| quais palavras indicam cada classe | a ordem das palavras e as negações ("não é bom") |
| a proporção das classes (priori) | ironia e contexto |
| muito, com custo quase zero | palavras novas, gírias e erros de digitação |

Modelos melhores existem (bigramas, regressão logística, modelos de linguagem), mas pedem mais dados rotulados, mais computação e mais tempo. A pergunta do projeto é: **quanto a decisão melhora, e quanto custa?**
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Bigramas.** Inclua pares de palavras como atributos (`CountVectorizer(ngram_range=(1, 2))`). "não gostei" passa a ser um atributo. O F1 das negativas melhora?
2.   **Outro rótulo.** Use a coluna `recommend_to_a_friend` como rótulo. As avaliações de 3 estrelas podem entrar agora? O que muda?
3.   **Enganando o modelo.** Escreva três avaliações que o seu modelo classifique errado. O que elas têm em comum?
4.   **Projeto integrador (marco 2).** Documento de requisitos: decisão, quem decide, métrica de sucesso, **custo de cada tipo de erro** e **linha de base** calculada nos dados do grupo.
""")

md("# **Referências**")

md("""
https://web.stanford.edu/~jurafsky/slp3/4.pdf

https://github.com/americanas-tech/b2w-reviews01

https://scikit-learn.org/stable/modules/naive_bayes.html

https://scikit-learn.org/stable/modules/model_evaluation.html

A. Ng, M. Jordan. On discriminative vs. generative classifiers: a comparison of logistic regression and naive Bayes. *NeurIPS*, 2001.

H. He, E. Garcia. Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 2009.
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula02_{versao}.ipynb'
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
