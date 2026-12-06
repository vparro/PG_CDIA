####################################################################################################
#  Gera os notebooks da Aula 03 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula03.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula03', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula03/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 03 - Entropia, árvores de decisão e curva ROC**

**Projetos em Ciência de Dados** - V.C.Parro

Neste notebook vamos:

1.   Medir incerteza em **bits**: informação e entropia, do dado honesto ao dado da ação da Aula 1.
2.   Calcular o **ganho de informação** e escrever o algoritmo **ID3 do zero** no clássico "jogar tênis".
3.   Encontrar o **melhor corte** de um atributo contínuo nos dados de **câncer de mama de Wisconsin**.
4.   Ver o **sobreajuste** acontecer e escolher a profundidade com **validação cruzada**.
5.   Construir a **curva ROC à mão** e calcular a **AUC** de duas formas.
6.   Escolher o **limiar pelo custo do erro**, sem tocar no teste.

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
from matplotlib.colors import ListedColormap

###################################################################################################
#  Bibliotecas específicas - usadas para conferir o que fazemos do zero

from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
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

md("## **Entropia**")

md(r"""
A informação de um evento de probabilidade $p$ é a sua **surpresa**, $I(p) = -\log_2 p$ bits. A **entropia** é a surpresa média:

\begin{equation}
H(X) = -\sum_{i} p_i \log_2 p_i, \qquad 0 \log_2 0 \equiv 0
\end{equation}

A convenção $0 \log 0 = 0$ vem do limite $\lim_{p \to 0^+} p \log p = 0$. **Atenção:** no material anterior, `-P*np.log2(P)` com `P = 0` dava `nan`, e justamente um nó puro, o caso mais importante, quebrava a conta.

A função recebe **contagens** (por exemplo, 9 dias de "Sim" e 5 de "Não") e converte em proporções.
""")

ex(sol="""
###################################################################################################
#  Exercício 1: entropia a partir de contagens

def Entropia(contagens):

  c = np.asarray(contagens, dtype=float)
  p = c[c > 0] / c.sum()                     # descarta as classes vazias: 0 log 0 = 0

  return float(-np.sum(p * np.log2(p))) + 0.0
""", lacuna="""
###################################################################################################
#  Exercício 1: entropia a partir de contagens

def Entropia(contagens):

  c = np.asarray(contagens, dtype=float)
  p = ...   # COMPLETE AQUI: proporções apenas das classes com contagem > 0

  return float(...) + 0.0   # COMPLETE AQUI: -soma de p log2 p
""")

cod("""
assert math.isclose(Entropia([1, 1]), 1.0)
assert math.isclose(Entropia([1] * 6), math.log2(6))
assert Entropia([7, 0]) == 0.0
assert math.isclose(Entropia([9, 5]), 0.9403, abs_tol=1e-4)
print('Entropia: ok')
""")

cod("""
###################################################################################################
#  Da moeda ao dado da ação (Aula 1)

fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'width_ratios': [1.3, 1]})

p = np.linspace(0.001, 0.999, 999)
axs[0].plot(p, [Entropia([q, 1 - q]) for q in p], color=AZUL, lw=2.5)
for q, nome in [(0.5, 'moeda honesta'), (1 / 3, 'Weldon: 5 ou 6'), (0.05, 'quase certo')]:
  axs[0].plot(q, Entropia([q, 1 - q]), 'o', color=LARANJA)
  axs[0].annotate(f'{nome}: {Entropia([q, 1 - q]):.2f} bit', (q, Entropia([q, 1 - q])), (q + 0.04, Entropia([q, 1 - q]) - 0.08))
axs[0].set_xlabel('p'); axs[0].set_ylabel('H(p) [bits]')

dados = {'dado honesto': [1] * 6, 'dado da ação (Aula 1)': [266, 260, 179, 217, 165, 173],
         'viciado no 6': [1, 1, 1, 1, 1, 15], 'sempre 6': [0, 0, 0, 0, 0, 1]}
H = [Entropia(v) for v in dados.values()]
axs[1].barh(list(dados.keys()), H, color=[CINZA, AZUL, LARANJA, ROSA])
axs[1].axvline(math.log2(6), color='k', ls=':', label='log2(6)')
axs[1].invert_yaxis(); axs[1].set_xlabel('H [bits]'); axs[1].legend()
for i, h in enumerate(H):
  axs[1].text(h + 0.03, i, f'{h:.3f}', va='center')

fig.tight_layout()
plt.show()
""")

md(r"""
## **Qual manchete traz mais informação?**

| Manchete | $p$ antes da notícia | $-\log_2 p$ |
|---|---|---|
| "O sol nasceu hoje" | $\approx 1$ | $\approx 0$ bit |
| "Estados Unidos invadem a Venezuela" | $1/20$ | 4,3 bits |
| "Venezuela invade os Estados Unidos" | $1/1\,000\,000$ | 19,9 bits |

As duas últimas manchetes têm as mesmas palavras; o que muda é a **probabilidade**. Informação, para Shannon, não é o significado da mensagem: é o quanto ela **reduz a nossa incerteza**. (Probabilidades ilustrativas, para discussão.)
""")

cod("""
for manchete, p in [('O sol nasceu hoje', 0.999999), ('EUA invadem a Venezuela', 1 / 20), ('Venezuela invade os EUA', 1e-6)]:
  print(f'{manchete:28s} p = {p:<10.6g}  informação = {-math.log2(p):5.1f} bits')
""")

md(r"""
## **A entropia é a base da teoria da informação**

Em 1948, C. Shannon definiu informação como redução de incerteza, e a entropia virou a grandeza central de uma teoria nova:

*   **Compressão:** nenhum código sem perdas usa, em média, menos que $H$ bits por símbolo (teorema da codificação de fonte).
*   **Comunicação:** a capacidade de um canal com ruído, $C = \max I(X;Y)$, é escrita com entropias.
*   **Aprendizado de máquina:** o ganho de informação das árvores é a **informação mútua** $I(Y;A) = H(Y) - H(Y \mid A)$; a **entropia cruzada** $-\sum_i y_i \log \hat p_i$ é a função de perda da regressão logística e das redes neurais; a **divergência KL** mede a distância entre duas distribuições.
""")

md("""
**Para pensar:** o dado da ação tem 2,558 bits, quase o máximo de 2,585. Saber as frequências das faces quase não ajuda a prever a face de amanhã.

Na abertura da aula, o jogo das perguntas precisou de 2,67 perguntas em média para achar a face de um dado honesto. Shannon mostrou que nenhuma estratégia de perguntas de sim ou não faz melhor que $H$ = 2,58 em média.
""")

####################################################################################################

md("# **Árvores de decisão: jogamos tênis hoje?**")

md("""
O conjunto clássico de J. R. Quinlan (1986), reproduzido na tabela 3.2 de T. Mitchell, *Machine Learning* (1997). São 14 dias com o clima e a decisão de jogar ou não.
""")

cod("""
tenis = CarregaDados('jogar_tenis.csv')
tenis
""")

md(r"""
## **Ganho de informação**

A melhor pergunta é a que mais **reduz a entropia** do alvo:

\begin{equation}
G(S, A) = H(S) - \sum_{v \in \text{valores}(A)} \frac{|S_v|}{|S|}\, H(S_v)
\end{equation}

onde $S_v$ são os exemplos em que o atributo $A$ vale $v$.
""")

ex(sol="""
###################################################################################################
#  Exercício 2: ganho de informação de um atributo

def GanhoInformacao(df, atributo, alvo):

  H_antes  = Entropia(df[alvo].value_counts().values)

  H_depois = 0.0
  for valor, grupo in df.groupby(atributo):
    H_depois += len(grupo) / len(df) * Entropia(grupo[alvo].value_counts().values)

  return H_antes - H_depois
""", lacuna="""
###################################################################################################
#  Exercício 2: ganho de informação de um atributo

def GanhoInformacao(df, atributo, alvo):

  H_antes  = Entropia(df[alvo].value_counts().values)

  H_depois = 0.0
  for valor, grupo in df.groupby(atributo):
    H_depois += ...   # COMPLETE AQUI: peso do grupo vezes a entropia do alvo dentro do grupo

  return H_antes - H_depois
""")

cod("""
ganhos = {a: GanhoInformacao(tenis, a, 'Jogar') for a in ['Tempo', 'Temperatura', 'Umidade', 'Vento']}
for a, g in sorted(ganhos.items(), key=lambda t: -t[1]):
  print(f'{a:12s} {g:.3f} bits')

assert math.isclose(ganhos['Tempo'], 0.2467, abs_tol=1e-4)
assert max(ganhos, key=ganhos.get) == 'Tempo'
""")

md(r"""
## **O algoritmo ID3**

**ID3**$(S, \text{atributos})$:

1.   Se todos os exemplos de $S$ têm a mesma classe, devolva uma **folha** com essa classe.
2.   Se não sobram atributos, devolva uma folha com a **classe mais comum**.
3.   Escolha $A^* = \arg\max_A G(S, A)$.
4.   Para cada valor $v$ de $A^*$, crie um ramo com ID3$(S_v, \text{atributos} - \{A^*\})$.

A árvore fica guardada como um **dicionário**: `{atributo: {valor: subárvore}}`. Uma folha é só o nome da classe.
""")

ex(sol="""
###################################################################################################
#  Exercício 3: ID3 recursivo

def ID3(df, atributos, alvo):

  classes = df[alvo].value_counts()

  ####### casos de parada

  if len(classes) == 1:
    return classes.index[0]
  if len(atributos) == 0:
    return classes.idxmax()

  ####### melhor pergunta e recursão em cada ramo

  melhor = max(atributos, key=lambda a: GanhoInformacao(df, a, alvo))
  resto  = [a for a in atributos if a != melhor]

  return {melhor: {valor: ID3(grupo, resto, alvo) for valor, grupo in df.groupby(melhor)}}
""", lacuna="""
###################################################################################################
#  Exercício 3: ID3 recursivo

def ID3(df, atributos, alvo):

  classes = df[alvo].value_counts()

  ####### casos de parada

  if len(classes) == 1:
    return classes.index[0]
  if len(atributos) == 0:
    return classes.idxmax()

  ####### melhor pergunta e recursão em cada ramo

  melhor = ...   # COMPLETE AQUI: o atributo de maior ganho de informação
  resto  = [a for a in atributos if a != melhor]

  return {melhor: {valor: ... for valor, grupo in df.groupby(melhor)}}   # COMPLETE AQUI: a recursão
""")

cod("""
###################################################################################################
#  Mostrar e usar a árvore

def MostraArvore(arvore, nivel=0):
  if not isinstance(arvore, dict):
    print('    ' * nivel + '-> ' + str(arvore))
    return
  atributo, ramos = next(iter(arvore.items()))
  for valor, sub in ramos.items():
    print('    ' * nivel + f'{atributo} = {valor}')
    MostraArvore(sub, nivel + 1)

def Classifica(arvore, exemplo):
  while isinstance(arvore, dict):
    atributo, ramos = next(iter(arvore.items()))
    arvore = ramos[exemplo[atributo]]
  return arvore

arvore_tenis = ID3(tenis, ['Tempo', 'Temperatura', 'Umidade', 'Vento'], 'Jogar')
MostraArvore(arvore_tenis)

previsto = [Classifica(arvore_tenis, linha) for _, linha in tenis.iterrows()]
assert list(arvore_tenis) == ['Tempo']
assert previsto == list(tenis['Jogar'])
print('\\nA árvore acerta os 14 dias de treino. A temperatura nunca é usada.')
""")

md("""
## **Um erro do material anterior: categorias viram números**

O notebook antigo usava `LabelEncoder` em todas as colunas. Tempo virava {Chuvoso: 0, Ensolarado: 1, Nublado: 2}, e a árvore do scikit-learn, que só faz perguntas do tipo "atributo <= valor", passava a supor uma **ordem** entre climas que não existe.

A forma correta no scikit-learn é criar uma coluna 0/1 por valor (`pd.get_dummies`). Compare as perguntas das duas árvores:
""")

cod("""
###################################################################################################
#  Codificação ordinal (errada para categorias sem ordem) vs. uma coluna por valor

X_ordinal = tenis[['Tempo', 'Temperatura', 'Umidade', 'Vento']].apply(lambda col: col.astype('category').cat.codes)
X_dummies = pd.get_dummies(tenis[['Tempo', 'Temperatura', 'Umidade', 'Vento']], dtype=int)

for nome, Xc in [('Ordinal', X_ordinal), ('Uma coluna por valor', X_dummies)]:
  arv = DecisionTreeClassifier(criterion='entropy', random_state=0).fit(Xc, tenis['Jogar'])
  print(f'===== {nome}')
  print(export_text(arv, feature_names=list(Xc.columns)))
""")

####################################################################################################

md("# **Dados reais: câncer de mama de Wisconsin**")

md("""
569 biópsias por aspiração com agulha fina. Para cada imagem, 30 atributos dos núcleos celulares (raio, textura, perímetro, área, concavidade...), cada um como **média**, **erro padrão** e **pior valor**. O diagnóstico é **M** (maligno) ou **B** (benigno).

**Fonte:** W. Wolberg, O. Mangasarian, N. Street, W. Street. *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository, 1995. Licença CC BY 4.0. https://doi.org/10.24432/C5DW2B
""")

cod("""
###################################################################################################
#  Leitura e separação treino / teste estratificada

bcw = CarregaDados('bcw.csv')
y   = (bcw['diagnostico'] == 'M').astype(int).values         # 1 = maligno
X   = bcw.drop(columns='diagnostico')

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)

print(f'Treino: {len(X_tr)} ({y_tr.mean():.1%} malignos)   Teste: {len(X_te)} ({y_te.mean():.1%} malignos)')
X_tr.iloc[:5, :8]
""")

md(r"""
## **Onde cortar um atributo contínuo?**

Testamos os **pontos médios** entre valores consecutivos e ficamos com o de maior ganho:

\begin{equation}
c^* = \underset{c}{\arg\max}\; H(S) - \frac{|S_{\le c}|}{|S|} H(S_{\le c}) - \frac{|S_{> c}|}{|S|} H(S_{> c})
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 4: melhor corte de um atributo contínuo

def MelhorCorte(x, y):

  x, y   = np.asarray(x), np.asarray(y)
  valores = np.unique(x)
  cortes  = (valores[:-1] + valores[1:]) / 2                 # pontos médios
  H0      = Entropia(np.bincount(y))

  ganhos = []
  for c in cortes:
    esq, dire = y[x <= c], y[x > c]
    H_depois  = (len(esq) * Entropia(np.bincount(esq, minlength=2)) +
                 len(dire) * Entropia(np.bincount(dire, minlength=2))) / len(y)
    ganhos.append(H0 - H_depois)

  ganhos = np.array(ganhos)
  return cortes[ganhos.argmax()], ganhos.max(), cortes, ganhos
""", lacuna="""
###################################################################################################
#  Exercício 4: melhor corte de um atributo contínuo

def MelhorCorte(x, y):

  x, y   = np.asarray(x), np.asarray(y)
  valores = np.unique(x)
  cortes  = ...   # COMPLETE AQUI: pontos médios entre valores consecutivos
  H0      = Entropia(np.bincount(y))

  ganhos = []
  for c in cortes:
    esq, dire = y[x <= c], y[x > c]
    H_depois  = ...   # COMPLETE AQUI: média das entropias dos dois lados, ponderada pelo tamanho
    ganhos.append(H0 - H_depois)

  ganhos = np.array(ganhos)
  return cortes[ganhos.argmax()], ganhos.max(), cortes, ganhos
""")

cod("""
corte, ganho, cortes, ganhos = MelhorCorte(X_tr['worst_concave_points'], y_tr)
print(f'Melhor corte: {corte:.4f}   ganho: {ganho:.3f} bits')
assert math.isclose(corte, 0.1436, abs_tol=1e-3) and math.isclose(ganho, 0.548, abs_tol=1e-3)

x = X_tr['worst_concave_points'].values
fig, axs = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
b = np.linspace(0, x.max(), 40)
axs[0].hist(x[y_tr == 0], bins=b, color=AZUL, alpha=0.7, label='benigno')
axs[0].hist(x[y_tr == 1], bins=b, color=ROSA, alpha=0.7, label='maligno')
axs[0].axvline(corte, color=VERDE, ls='--'); axs[0].legend(); axs[0].set_ylabel('Casos')
axs[1].plot(cortes, ganhos, color='k'); axs[1].axvline(corte, color=VERDE, ls='--')
axs[1].set_xlabel('worst_concave_points'); axs[1].set_ylabel('Ganho [bits]')
plt.show()
""")

md("""
A raiz da árvore é o atributo de maior ganho entre **todos os 30**. Vamos conferir que o nosso cálculo escolhe a mesma pergunta que o scikit-learn:
""")

cod("""
###################################################################################################
#  Melhor pergunta entre todos os atributos

resultado = {a: MelhorCorte(X_tr[a], y_tr)[:2] for a in X_tr.columns}
ranking   = sorted(resultado.items(), key=lambda t: -t[1][1])
for a, (c, g) in ranking[:5]:
  print(f'{a:25s} corte {c:9.4f}   ganho {g:.3f}')

arv_sk = DecisionTreeClassifier(criterion='entropy', max_depth=1).fit(X_tr, y_tr)
raiz   = X_tr.columns[arv_sk.tree_.feature[0]]
print(f'\\nRaiz do scikit-learn: {raiz} <= {arv_sk.tree_.threshold[0]:.4f}')
assert raiz == ranking[0][0]
""")

####################################################################################################

md("# **Profundidade e sobreajuste**")

md("""
Cada nível a mais divide o espaço em retângulos menores. Com dois atributos dá para **ver** o que acontece:
""")

cod("""
###################################################################################################
#  Fronteira de decisão com 2 atributos e 3 profundidades

a1, a2 = 'worst_concave_points', 'worst_area'
Z_tr, Z_te = X_tr[[a1, a2]].values, X_te[[a1, a2]].values
xx, yy = np.meshgrid(np.linspace(0, 0.3, 300), np.linspace(0, 4500, 300))

fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, prof in zip(axs, [1, 3, None]):
  arv = DecisionTreeClassifier(criterion='entropy', max_depth=prof, random_state=0).fit(Z_tr, y_tr)
  ax.contourf(xx, yy, arv.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape),
              cmap=ListedColormap(['#d6e6f5', '#f7d4e1']))
  ax.scatter(Z_tr[:, 0], Z_tr[:, 1], c=np.where(y_tr == 1, ROSA, AZUL), s=8)
  ax.set_title(f'profundidade {arv.get_depth()} ({arv.get_n_leaves()} folhas)\\n'
               f'treino {arv.score(Z_tr, y_tr):.2f}   teste {arv.score(Z_te, y_te):.2f}')
  ax.set_xlabel(a1); ax.grid(False)
axs[0].set_ylabel(a2)
fig.tight_layout()
plt.show()
""")

md(r"""
## **Validação cruzada**

Para escolher a profundidade **sem olhar o teste**, dividimos o treino em $K = 5$ partes. Cada parte valida o modelo treinado nas outras quatro:

\begin{equation}
\widehat{\text{acc}}_{CV} = \frac{1}{K}\sum_{k=1}^{K} \text{acc}_k
\end{equation}

O teste continua guardado. Escolher a profundidade olhando o teste é **vazamento**, o mesmo erro de calibrar o dado da ação com os dias que íamos testar.
""")

cod("""
###################################################################################################
#  Acurácia de treino e de validação cruzada em função da profundidade

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
profundidades = range(1, 13)
treino_acc, cv_media, cv_dp = [], [], []

for prof in profundidades:
  arv = DecisionTreeClassifier(criterion='entropy', max_depth=prof, random_state=0)
  treino_acc.append(arv.fit(X_tr, y_tr).score(X_tr, y_tr))
  s = cross_val_score(arv, X_tr, y_tr, cv=cv)
  cv_media.append(s.mean()); cv_dp.append(s.std())

cv_media, cv_dp = np.array(cv_media), np.array(cv_dp)
plt.plot(profundidades, treino_acc, 'o-', color=LARANJA, label='treino')
plt.plot(profundidades, cv_media, 'o-', color=AZUL, label='validação cruzada')
plt.fill_between(profundidades, cv_media - cv_dp, cv_media + cv_dp, color=AZUL, alpha=0.2)
plt.xlabel('Profundidade máxima'); plt.ylabel('Acurácia'); plt.legend()
plt.show()

print('Validação cruzada:', np.round(cv_media, 3))
""")

md("""
A validação para de melhorar em 3 ou 4 níveis, e a diferença entre eles está dentro do desvio. Na dúvida, ficamos com a árvore **mais simples**: profundidade 3. Ela cabe em um slide e um médico consegue lê-la.
""")

cod("""
###################################################################################################
#  A árvore escolhida

arvore = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=0).fit(X_tr, y_tr)

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(arvore, feature_names=list(X.columns), class_names=['benigno', 'maligno'],
          filled=True, rounded=True, impurity=True, fontsize=9, ax=ax)
plt.show()

print(f'Acurácia no teste: {arvore.score(X_te, y_te):.3f}')
""")

####################################################################################################

md("# **A curva ROC**")

md(r"""
O classificador entrega um **escore** $s(\mathbf{x})$, uma estimativa de $P(\text{maligno} \mid \mathbf{x})$. Na árvore, é a fração de malignos na folha. Para cada limiar $L$:

\begin{equation}
\text{TVP}(L) = \frac{VP}{VP + FN},
\qquad
\text{TFP}(L) = \frac{FP}{FP + VN}
\end{equation}

A curva ROC liga os pontos $(\text{TFP}, \text{TVP})$ de **todos os limiares**. Para construí-la, basta testar como limiar cada escore distinto, do maior para o menor.

Para ver a curva com calma, começamos com um modelo fraco de propósito: regressão logística usando **só a textura**.
""")

cod("""
###################################################################################################
#  Escores de quatro modelos no teste

modelos = {
  'Logística só com textura' : (make_pipeline(StandardScaler(), LogisticRegression()), ['mean_texture']),
  'Árvore (profundidade 3)'  : (DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=0), list(X.columns)),
  'Naive Bayes gaussiano'    : (GaussianNB(), list(X.columns)),
  'Regressão logística'      : (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), list(X.columns)),
}

escores = {nome: m.fit(X_tr[cols], y_tr).predict_proba(X_te[cols])[:, 1] for nome, (m, cols) in modelos.items()}
""")

ex(sol="""
###################################################################################################
#  Exercício 5: curva ROC à mão

def CurvaROC(y, s):

  y, s = np.asarray(y), np.asarray(s)
  P, N = (y == 1).sum(), (y == 0).sum()

  tfp, tvp = [0.0], [0.0]
  for L in np.unique(s)[::-1]:                 # do maior escore para o menor
    pred = s >= L
    tvp.append(np.sum(pred & (y == 1)) / P)
    tfp.append(np.sum(pred & (y == 0)) / N)

  return np.array(tfp), np.array(tvp)
""", lacuna="""
###################################################################################################
#  Exercício 5: curva ROC à mão

def CurvaROC(y, s):

  y, s = np.asarray(y), np.asarray(s)
  P, N = (y == 1).sum(), (y == 0).sum()

  tfp, tvp = [0.0], [0.0]
  for L in np.unique(s)[::-1]:                 # do maior escore para o menor
    pred = s >= L
    tvp.append(...)   # COMPLETE AQUI
    tfp.append(...)   # COMPLETE AQUI

  return np.array(tfp), np.array(tvp)
""")

cod("""
s = escores['Logística só com textura']
tfp, tvp = CurvaROC(y_te, s)

####### conferência com o scikit-learn: ele descarta pontos colineares, então cada ponto dele deve estar entre os nossos

tfp_sk, tvp_sk, _ = metrics.roc_curve(y_te, s)
nossos = set(zip(np.round(tfp, 10), np.round(tvp, 10)))
assert all(ponto in nossos for ponto in zip(np.round(tfp_sk, 10), np.round(tvp_sk, 10)))
print('Curva ROC confere com sklearn.metrics.roc_curve')

fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
b = np.linspace(0, 1, 26)
axs[0].hist(s[y_te == 0], bins=b, color=AZUL, alpha=0.6, label='benigno')
axs[0].hist(s[y_te == 1], bins=b, color=ROSA, alpha=0.6, label='maligno')
axs[1].plot(tfp, tvp, color='k', lw=2, drawstyle='steps-post')
for L, cor in [(0.6, LARANJA), (0.4, VERDE), (0.25, AZUL)]:
  axs[0].axvline(L, color=cor, ls='--')
  axs[1].plot(np.mean(s[y_te == 0] >= L), np.mean(s[y_te == 1] >= L), 'o', color=cor, ms=9, label=f'limiar {L}')
axs[0].set_xlabel('Escore'); axs[0].set_ylabel('Casos'); axs[0].legend()
axs[1].plot([0, 1], [0, 1], ':', color=CINZA)
axs[1].set_xlabel('Taxa de falsos positivos'); axs[1].set_ylabel('Taxa de verdadeiros positivos'); axs[1].legend()
fig.tight_layout()
plt.show()
""")

md(r"""
## **A AUC é uma probabilidade**

A área sob a curva pode ser calculada de duas formas que, surpreendentemente, dão o mesmo número:

*   **Pela área**, somando trapézios: $\text{AUC} = \sum_k (\text{TFP}_{k} - \text{TFP}_{k-1}) \frac{\text{TVP}_{k} + \text{TVP}_{k-1}}{2}$.
*   **Pelos pares**: sorteie um maligno e um benigno; a AUC é a chance de o maligno ter o escore maior (empates valem meio).

\begin{equation}
\text{AUC} = P\big(s(\mathbf{x}^{+}) > s(\mathbf{x}^{-})\big)
= \frac{1}{n_+ n_-} \sum_{i \in +}\sum_{j \in -} \Big[\mathbb{1}(s_i > s_j) + \tfrac{1}{2}\mathbb{1}(s_i = s_j)\Big]
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 6: AUC pela área e pelos pares

def AUC_Area(tfp, tvp):
  return float(np.sum(np.diff(tfp) * (tvp[1:] + tvp[:-1]) / 2))

def AUC_Pares(y, s):
  y, s = np.asarray(y), np.asarray(s)
  pos, neg = s[y == 1], s[y == 0]
  maior  = (pos[:, None] > neg[None, :]).sum()
  empate = (pos[:, None] == neg[None, :]).sum()
  return (maior + 0.5 * empate) / (len(pos) * len(neg))
""", lacuna="""
###################################################################################################
#  Exercício 6: AUC pela área e pelos pares

def AUC_Area(tfp, tvp):
  return float(...)   # COMPLETE AQUI: soma dos trapézios

def AUC_Pares(y, s):
  y, s = np.asarray(y), np.asarray(s)
  pos, neg = s[y == 1], s[y == 0]
  maior  = ...   # COMPLETE AQUI: quantos pares (maligno, benigno) têm o maligno com escore maior
  empate = (pos[:, None] == neg[None, :]).sum()
  return (maior + 0.5 * empate) / (len(pos) * len(neg))
""")

cod("""
print(f'{"modelo":28s} {"área":>7s} {"pares":>7s} {"sklearn":>8s} {"escores distintos":>18s}')
fig, ax = plt.subplots(figsize=(6, 5.5))
for (nome, s), cor in zip(escores.items(), [ROSA, LARANJA, VERDE, AZUL]):
  tfp, tvp = CurvaROC(y_te, s)
  a, p, k = AUC_Area(tfp, tvp), AUC_Pares(y_te, s), metrics.roc_auc_score(y_te, s)
  assert math.isclose(a, k) and math.isclose(p, k)
  print(f'{nome:28s} {a:7.3f} {p:7.3f} {k:8.3f} {len(np.unique(s)):18d}')
  ax.plot(tfp, tvp, color=cor, lw=2, label=f'{nome}: {k:.3f}')
ax.plot([0, 1], [0, 1], ':', color=CINZA, label='sorteio: 0,5')
ax.set_xlabel('Taxa de falsos positivos'); ax.set_ylabel('Taxa de verdadeiros positivos'); ax.legend(fontsize=9)
plt.show()
""")

md("""
**Para pensar:** a árvore de profundidade 3 tem poucos escores distintos (um por folha, e várias folhas puras dão 0 ou 1). Por isso a curva dela tem poucos degraus. Na Aula 4, uma floresta de árvores vai produzir escores muito mais finos.
""")

md(r"""
## **Escolhendo o limiar pelo custo, sem olhar o teste**

Num rastreamento de câncer, deixar passar um maligno (FN) é muito pior que pedir um exame a mais (FP). Suponha $C_{FN} = 10$ e $C_{FP} = 1$:

\begin{equation}
\text{Custo}(L) = 10 \cdot FN(L) + 1 \cdot FP(L)
\end{equation}

O limiar é um **parâmetro do modelo** e precisa ser escolhido **sem o teste**. Usamos `cross_val_predict`: cada exemplo do treino recebe o escore de um modelo que não o viu. Só depois conferimos no teste.
""")

ex(sol="""
###################################################################################################
#  Exercício 7: limiar de menor custo, escolhido na validação cruzada

logistica = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
s_val = cross_val_predict(logistica, X_tr, y_tr, cv=cv, method='predict_proba')[:, 1]

limiares = np.linspace(0.01, 0.99, 99)
custo = []
for L in limiares:
  FN = np.sum((s_val < L) & (y_tr == 1))
  FP = np.sum((s_val >= L) & (y_tr == 0))
  custo.append(10 * FN + 1 * FP)

L_otimo = limiares[int(np.argmin(custo))]
""", lacuna="""
###################################################################################################
#  Exercício 7: limiar de menor custo, escolhido na validação cruzada

logistica = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
s_val = cross_val_predict(logistica, X_tr, y_tr, cv=cv, method='predict_proba')[:, 1]

limiares = np.linspace(0.01, 0.99, 99)
custo = []
for L in limiares:
  FN = ...   # COMPLETE AQUI: malignos com escore abaixo do limiar
  FP = ...   # COMPLETE AQUI: benignos com escore no limiar ou acima
  custo.append(10 * FN + 1 * FP)

L_otimo = ...   # COMPLETE AQUI: o limiar de menor custo
""")

cod("""
assert L_otimo < 0.5
print(f'Limiar escolhido na validação: {L_otimo:.2f}')

####### Só agora, uma única vez, o teste

s_teste = logistica.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
for L in [0.5, L_otimo]:
  pred = s_teste >= L
  VP, FN = np.sum(pred & (y_te == 1)), np.sum(~pred & (y_te == 1))
  FP, VN = np.sum(pred & (y_te == 0)), np.sum(~pred & (y_te == 0))
  print(f'Limiar {L:.2f}: VP {VP:3d}  FN {FN:2d}  FP {FP:2d}  VN {VN:3d}   custo {10 * FN + FP}')

plt.plot(limiares, custo, color='k')
plt.axvline(L_otimo, color=VERDE, ls='--', label=f'menor custo: {L_otimo:.2f}')
plt.axvline(0.5, color=CINZA, ls=':', label='limiar padrão 0,5')
plt.xlabel('Limiar'); plt.ylabel('Custo na validação (10 FN + FP)'); plt.legend()
plt.show()
""")

####################################################################################################

md("# **Os limites de uma árvore**")

md("""
Uma árvore é fácil de explicar. Mas ela é **estável**? Vamos treinar 200 árvores de profundidade 3, cada uma numa **reamostragem com reposição** do mesmo treino, e ver qual pergunta cada uma faz na raiz.
""")

cod("""
###################################################################################################
#  200 árvores em reamostragens do treino

rng = np.random.default_rng(SEMENTE)
raizes, acuracias = [], []
for _ in range(200):
  i = rng.integers(0, len(X_tr), len(X_tr))
  arv = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=0).fit(X_tr.iloc[i], y_tr[i])
  raizes.append(X.columns[arv.tree_.feature[0]])
  acuracias.append(arv.score(X_te, y_te))

fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
pd.Series(raizes).value_counts(normalize=True).plot.barh(ax=axs[0], color=LARANJA)
axs[0].invert_yaxis(); axs[0].set_xlabel('Fração das árvores'); axs[0].set_title('Pergunta da raiz')
axs[1].hist(acuracias, bins=15, color=AZUL); axs[1].set_xlabel('Acurácia no teste'); axs[1].set_title('Desempenho')
fig.tight_layout()
plt.show()
""")

md("""
A pergunta da raiz muda de uma reamostragem para outra, e a acurácia varia vários pontos. Uma árvore é **instável**: pequenas mudanças nos dados mudam a árvore inteira.

Na **Aula 4** vamos usar essa instabilidade a nosso favor: se cada árvore erra de um jeito diferente, muitas árvores votando erram menos.

| A árvore captura | A árvore não captura bem |
|---|---|
| interações ("se A e depois B") sem precisar especificá-las | relações suaves e lineares (vira uma escada) |
| atributos de escalas diferentes, sem normalizar | estabilidade: mudou o dado, mudou a árvore |
| uma explicação que cabe em um slide | escores finos para a curva ROC |
""")

####################################################################################################

md("# **Para casa**")

md("""
1.   **Uma pergunta inútil.** Calcule o ganho de informação da coluna `Dia` (D1, D2, ...) no "jogar tênis". Ele é o maior de todos. Por que essa pergunta é inútil? Leia sobre a **razão de ganho** do C4.5 e implemente-a.
2.   **Gini.** Refaça a árvore do câncer de mama com `criterion='gini'`. As perguntas mudam? E a AUC?
3.   **ROC da Aula 2.** Construa a curva ROC do Naive Bayes nas avaliações da B2W com a sua função `CurvaROC`. Qual a AUC?
4.   **Projeto integrador (marco 3).** O primeiro modelo do grupo: uma árvore rasa, profundidade escolhida por validação cruzada, comparação com a linha de base do marco 2 e, se for classificação, a curva ROC e o limiar escolhido pelo custo.
""")

md("# **Referências**")

md("""
C. E. Shannon. A mathematical theory of communication. *Bell System Technical Journal*, 27, 1948.

T. Cover, J. Thomas. *Elements of Information Theory*. 2.ª ed., Wiley, 2006.

J. R. Quinlan. Induction of decision trees. *Machine Learning*, 1(1):81-106, 1986.

T. Mitchell. *Machine Learning*. McGraw-Hill, 1997, cap. 3.

https://doi.org/10.24432/C5DW2B

T. Fawcett. An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 2006.

https://scikit-learn.org/stable/modules/tree.html

https://scikit-learn.org/stable/modules/cross_validation.html
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula03_{versao}.ipynb'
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
