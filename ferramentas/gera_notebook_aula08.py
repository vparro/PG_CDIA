####################################################################################################
#  Gera os notebooks da Aula 08 (versão do professor e versão do aluno)
#  Uso: python ferramentas/gera_notebook_aula08.py
#  Células do tipo 'ex' têm solução (professor) e lacuna com assert (aluno).
####################################################################################################

import os
import nbformat as nbf

RAIZ  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAIDA = os.path.join(RAIZ, 'aulas', 'aula08', 'notebooks')
REPO  = 'vparro/PG_CDIA'

C = []
def md(t):  C.append(('md', t.strip('\n')))
def cod(t): C.append(('code', t.strip('\n')))
def ex(sol, lacuna): C.append(('ex', sol.strip('\n'), lacuna.strip('\n')))

####################################################################################################

md(f"""
<a href="https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula08/notebooks/NOME_NOTEBOOK" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"/></a>

# **Aula 08 - Apresentação e defesa: auditoria do projeto**

**Projetos em Ciência de Dados** - V.C.Parro

Este notebook transforma a lista de verificação do curso em funções. Primeiro aplicamos tudo ao vinho tinto (Aula 7); depois, cada grupo roda as mesmas funções nos seus dados.

1.   **Duplicatas** e gêmeos entre treino e teste.
2.   **Unidades** dos dois lados da divisão (o mesmo falante, cliente, paciente).
3.   **Linha de base**: o que acontece sem modelo.
4.   **Bootstrap pareado**: o modelo novo é melhor mesmo?
5.   **Limiar por custo**: traduzir a métrica para dinheiro.
6.   **Calibração**: quando o modelo diz 80%, acontece 80%?
7.   **Model card**: a bula do modelo, gerada com os números calculados.

As células marcadas com **Exercício** têm uma lacuna e um `assert` que confirma se a resposta está correta.
""")

md("# **Bibliotecas e instalações**")

cod("""
###################################################################################################
#  Instalações (o Colab já costuma ter)

try:
  import xgboost
except ImportError:
  !pip install -q xgboost
""")

cod("""
###################################################################################################
#  Bibliotecas gerais

import numpy as np
import pandas as pd
from IPython.display import Markdown, display

###################################################################################################
#  Bibliotecas gráficas

import matplotlib.pyplot as plt

###################################################################################################
#  Bibliotecas específicas

import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, GroupShuffleSplit, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import calibration_curve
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

####################################################################################################

md("# **1. Duplicatas**")

ex(sol="""
###################################################################################################
#  Exercício 1: duplicatas no arquivo e gêmeos entre treino e teste

def ContaDuplicatas(df, colunas):
  return int(df.duplicated(subset=colunas).sum())

def FracaoGemeos(X_treino, X_teste):
  linhas_treino = set(map(tuple, np.asarray(X_treino)))
  return float(np.mean([tuple(linha) in linhas_treino for linha in np.asarray(X_teste)]))
""", lacuna="""
###################################################################################################
#  Exercício 1: duplicatas no arquivo e gêmeos entre treino e teste

def ContaDuplicatas(df, colunas):
  return ...   # COMPLETE AQUI: linhas repetidas considerando só as colunas dadas

def FracaoGemeos(X_treino, X_teste):
  linhas_treino = set(map(tuple, np.asarray(X_treino)))
  return ...   # COMPLETE AQUI: fração das linhas de teste que aparecem no treino
""")

cod("""
vinho = CarregaDados('vinho_tinto.csv')
COLS = list(vinho.columns[:-1])

####### Daqui em diante, usamos os vinhos sem duplicatas

d = vinho.drop_duplicates().reset_index(drop=True)
X, y = d[COLS], (d['qualidade'] >= 7).astype(int).values
print(f'{len(vinho)} linhas no arquivo; {len(d)} vinhos distintos, {y.sum()} bons ({y.mean():.1%}).')
""")

cod("""
n_dup = ContaDuplicatas(vinho, COLS)
X0_tr, X0_te = train_test_split(vinho[COLS], test_size=0.25, random_state=SEMENTE)
gemeos = FracaoGemeos(X0_tr, X0_te)
assert n_dup == 240 and 0.2 < gemeos < 0.25
print(f'{n_dup} linhas duplicadas; {gemeos:.1%} do teste tem um gêmeo no treino.')
""")

####################################################################################################

md("""
# **2. A mesma unidade dos dois lados**

Nas vogais (Aula 6), cada falante gravou 20 vezes. Numa divisão aleatória, o mesmo falante aparece no treino e no teste, e o modelo pode reconhecer a **voz** em vez da **vogal**. A divisão por grupo (`GroupShuffleSplit`, `GroupKFold`) põe cada falante inteiro de um lado só.
""")

ex(sol="""
###################################################################################################
#  Exercício 2: unidades presentes no treino e no teste

def UnidadesEmComum(grupos_treino, grupos_teste):
  return len(set(grupos_treino) & set(grupos_teste))
""", lacuna="""
###################################################################################################
#  Exercício 2: unidades presentes no treino e no teste

def UnidadesEmComum(grupos_treino, grupos_teste):
  return ...   # COMPLETE AQUI: quantas unidades aparecem dos dois lados (dica: interseção de conjuntos)
""")

cod("""
vogais = CarregaDados('vogais_peterson_barney.csv')

tr_a, te_a = train_test_split(vogais, test_size=0.25, random_state=SEMENTE)
print('Divisão aleatória: falantes dos dois lados =', UnidadesEmComum(tr_a['falante'], te_a['falante']), 'de', vogais['falante'].nunique())

i_tr, i_te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEMENTE).split(vogais, groups=vogais['falante']))
print('Divisão por falante: falantes dos dois lados =', UnidadesEmComum(vogais['falante'].iloc[i_tr], vogais['falante'].iloc[i_te]))
assert UnidadesEmComum(vogais['falante'].iloc[i_tr], vogais['falante'].iloc[i_te]) == 0
""")

####################################################################################################

md(r"""
# **3. Linha de base**

Sem modelo, o melhor que dá para fazer é prever sempre a classe mais comum (acurácia) e prever sempre a prevalência $\bar y$ (escore de Brier):

\begin{equation}
\text{Brier} = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)^2,
\qquad
\text{Brier da linha de base} = \bar y\,(1 - \bar y)
\end{equation}
""")

ex(sol="""
###################################################################################################
#  Exercício 3: linha de base de um problema binário

def LinhaDeBase(y):
  prev = np.mean(y)
  return {'prevalência': prev, 'acurácia (classe comum)': max(prev, 1 - prev), 'Brier (prevalência)': prev * (1 - prev), 'AUC': 0.5}
""", lacuna="""
###################################################################################################
#  Exercício 3: linha de base de um problema binário

def LinhaDeBase(y):
  prev = np.mean(y)
  return {'prevalência': prev,
          'acurácia (classe comum)': ...,   # COMPLETE AQUI
          'Brier (prevalência)': ...,       # COMPLETE AQUI
          'AUC': 0.5}
""")

cod("""
base = LinhaDeBase(y)
print(pd.Series(base).round(4))
assert np.isclose(base['Brier (prevalência)'], metrics.brier_score_loss(y, np.full(len(y), y.mean())))
""")

####################################################################################################

md("""
# **4. O modelo novo é melhor mesmo?**

Previsões **fora da amostra** para todos os vinhos (validação cruzada), para dois modelos. No bootstrap **pareado**, cada reamostra usa os mesmos vinhos para os dois modelos: comparamos as diferenças, não as médias.
""")

cod("""
cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)
modelos = {'logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
           'xgboost'  : xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                                          colsample_bytree=0.8, min_child_weight=2, random_state=0)}
P = {k: cross_val_predict(m, X, y, cv=cv, method='predict_proba')[:, 1] for k, m in modelos.items()}
for k, p in P.items():
  print(f'{k:10s} AUC {metrics.roc_auc_score(y, p):.3f}   Brier {metrics.brier_score_loss(y, p):.4f}')
""")

ex(sol="""
###################################################################################################
#  Exercício 4: bootstrap pareado da diferença de uma métrica

def BootstrapPareado(y, p1, p2, metrica=metrics.roc_auc_score, B=2000, semente=SEMENTE):
  rng = np.random.default_rng(semente)
  dif = np.empty(B)
  for b in range(B):
    i = rng.integers(0, len(y), len(y))
    dif[b] = metrica(y[i], p2[i]) - metrica(y[i], p1[i])
  return dif
""", lacuna="""
###################################################################################################
#  Exercício 4: bootstrap pareado da diferença de uma métrica

def BootstrapPareado(y, p1, p2, metrica=metrics.roc_auc_score, B=2000, semente=SEMENTE):
  rng = np.random.default_rng(semente)
  dif = np.empty(B)
  for b in range(B):
    i = ...        # COMPLETE AQUI: índices sorteados com reposição (os mesmos para os dois modelos)
    dif[b] = ...   # COMPLETE AQUI: métrica do modelo 2 menos métrica do modelo 1
  return dif
""")

cod("""
dif = BootstrapPareado(y, P['logística'], P['xgboost'])
ic = np.percentile(dif, [2.5, 97.5])
print(f'AUC(xgboost) - AUC(logística): {np.median(dif):+.3f}, IC 95% [{ic[0]:+.3f}; {ic[1]:+.3f}]; xgboost melhor em {np.mean(dif > 0):.0%}')
assert 0.6 < np.mean(dif > 0) < 0.995   # o xgboost costuma vencer, mas não em todas as reamostras

plt.hist(dif, bins=50, color=CINZA); plt.axvline(0, color='k', ls=':')
plt.xlabel('AUC(xgboost) - AUC(logística)'); plt.show()
""")

####################################################################################################

md(r"""
# **5. Limiar por custo**

Cenário **ilustrativo**: um distribuidor vende como premium os vinhos com $P(\text{bom}) \geq$ limiar. Ganha R\$ 30 por vinho bom vendido como premium e perde R\$ 20 por vinho ruim vendido como premium.

\begin{equation}
\text{lucro}(t) = \text{ganho} \cdot \text{VP}(t) - \text{custo} \cdot \text{FP}(t)
\end{equation}

Com probabilidades perfeitas, vale vender quando $p \cdot \text{ganho} > (1 - p) \cdot \text{custo}$, isto é, $p > \frac{\text{custo}}{\text{ganho} + \text{custo}} = 0{,}4$.
""")

ex(sol="""
###################################################################################################
#  Exercício 5: lucro para cada limiar

def LucroPorLimiar(y, p, ganho, custo, limiares):
  return np.array([ganho * np.sum((p >= t) & (y == 1)) - custo * np.sum((p >= t) & (y == 0)) for t in limiares])
""", lacuna="""
###################################################################################################
#  Exercício 5: lucro para cada limiar

def LucroPorLimiar(y, p, ganho, custo, limiares):
  return np.array([... for t in limiares])   # COMPLETE AQUI: ganho * VP(t) - custo * FP(t)
""")

cod("""
limiares = np.linspace(0.05, 0.95, 181)
for nome, cor in zip(P, [AZUL, ROSA]):
  lucro = LucroPorLimiar(y, P[nome], 30, 20, limiares)
  k = np.argmax(lucro)
  plt.plot(limiares, lucro, color=cor, label=f'{nome}: melhor limiar {limiares[k]:.2f}, R$ {lucro[k]:,.0f}')
plt.axvline(0.4, color=VERDE, ls='--'); plt.axvline(0.5, color=CINZA, ls=':'); plt.axhline(0, color='k', lw=0.8)
plt.ylim(-1200, 1900); plt.xlabel('limiar'); plt.ylabel('lucro (R$)'); plt.legend(); plt.show()

tudo = LucroPorLimiar(y, P['xgboost'], 30, 20, [0.0])[0]
print(f'Vender tudo como premium: R$ {tudo:,.0f}.   Oráculo (só os bons): R$ {30 * y.sum():,.0f}')
assert tudo == 30 * y.sum() - 20 * (len(y) - y.sum())
""")

####################################################################################################

md("""
# **6. Calibração**

Agrupamos os vinhos pela probabilidade prevista e comparamos com a fração de bons observada em cada grupo. Um modelo calibrado fica sobre a diagonal.
""")

ex(sol="""
###################################################################################################
#  Exercício 6: tabela de confiabilidade

def TabelaCalibracao(y, p, bordas):
  faixa = pd.cut(p, bordas, include_lowest=True)
  return pd.DataFrame({'prevista': p, 'observada': y, 'faixa': faixa}).groupby('faixa', observed=True).agg(
      prevista=('prevista', 'mean'), observada=('observada', 'mean'), n=('observada', 'size'))
""", lacuna="""
###################################################################################################
#  Exercício 6: tabela de confiabilidade

def TabelaCalibracao(y, p, bordas):
  faixa = pd.cut(p, bordas, include_lowest=True)
  return pd.DataFrame({'prevista': p, 'observada': y, 'faixa': faixa}).groupby('faixa', observed=True).agg(
      prevista=('prevista', ...), observada=(..., 'mean'), n=('observada', 'size'))   # COMPLETE AQUI
""")

cod("""
bordas = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
fig, ax = plt.subplots(figsize=(6, 5))
for nome, cor in zip(P, [AZUL, ROSA]):
  tab = TabelaCalibracao(y, P[nome], bordas)
  tab = tab[tab['n'] >= 10]
  print(nome); print(tab.round(3))
  ax.plot(tab['prevista'], tab['observada'], 'o-', color=cor, label=nome)
ax.plot([0, 1], [0, 1], 'k:'); ax.set_xlabel('probabilidade prevista'); ax.set_ylabel('fração observada'); ax.legend()
plt.show()

####### Conferência com o scikit-learn (faixas iguais de largura 0,1)
obs, prev = calibration_curve(y, P['logística'], n_bins=10)
tab10 = TabelaCalibracao(y, P['logística'], np.linspace(0, 1, 11))
assert np.allclose(tab10['observada'].values, obs) and np.allclose(tab10['prevista'].values, prev)
""")

md("""
**Para pensar:** a logística fica sobre a diagonal; o XGBoost diz 0,6 e acontecem cerca de 0,46. Ele **ordena** melhor (AUC maior), mas **exagera** as probabilidades altas. Se a decisão usa a probabilidade, calibrem (`CalibratedClassifierCV`) e confiram de novo.
""")

####################################################################################################

md("# **7. Model card**")

ex(sol="""
###################################################################################################
#  Exercício 7: model card em Markdown, a partir de um dicionário

SECOES = ['Uso pretendido', 'Onde não usar', 'Dados', 'Métricas', 'Limites e riscos', 'Monitoramento']

def ModelCard(titulo, info):
  faltando = [s for s in SECOES if s not in info]
  if faltando:
    raise ValueError(f'Faltam seções: {faltando}')
  texto = f'## Model card: {titulo}\\n\\n'
  for s in SECOES:
    texto += f'**{s}.** {info[s]}\\n\\n'
  return texto
""", lacuna="""
###################################################################################################
#  Exercício 7: model card em Markdown, a partir de um dicionário

SECOES = ['Uso pretendido', 'Onde não usar', 'Dados', 'Métricas', 'Limites e riscos', 'Monitoramento']

def ModelCard(titulo, info):
  faltando = ...   # COMPLETE AQUI: seções de SECOES que não estão em info
  if faltando:
    raise ValueError(f'Faltam seções: {faltando}')
  texto = f'## Model card: {titulo}\\n\\n'
  for s in SECOES:
    texto += f'**{s}.** {info[s]}\\n\\n'
  return texto
""")

cod("""
auc = metrics.roc_auc_score(y, P['xgboost'])
lucro = LucroPorLimiar(y, P['xgboost'], 30, 20, limiares); t_otimo = limiares[np.argmax(lucro)]
info = {
  'Uso pretendido'   : 'triagem de lotes de vinho tinto para a linha premium, antes da prova do enólogo.',
  'Onde não usar'    : 'vinhos brancos, outras regiões, ou como substituto da prova sensorial.',
  'Dados'            : f'{len(d)} vinhos tintos portugueses distintos ({n_dup} duplicatas removidas), {y.mean():.1%} com nota 7 ou mais. Cortez et al., 2009 (UCI, CC BY 4.0).',
  'Métricas'         : f'AUC {auc:.3f} fora da amostra (validação cruzada 5 vezes); vantagem sobre a logística {np.median(dif):+.3f} [{ic[0]:+.3f}; {ic[1]:+.3f}]. Limiar {t_otimo:.2f} no cenário ilustrativo de R$ 30 / R$ 20.',
  'Limites e riscos' : 'as probabilidades altas exageram (calibrar antes de usar como probabilidade); a nota é subjetiva; o SHAP mostra o que o modelo usa, não o que causa a qualidade.',
  'Monitoramento'    : 'fração de vinhos vendidos como premium que são devolvidos; distribuição de álcool e sulfatos dos lotes novos.',
}
card = ModelCard('vinho premium (XGBoost)', info)
display(Markdown(card))
assert all(s in card for s in SECOES)
""")

####################################################################################################

md("""
# **Agora no seu projeto**

Troquem as células abaixo pelos dados e pelo modelo do grupo. Cada função vem de um erro que vimos no curso.

| Verificação | Função | Aula |
|---|---|---|
| duplicatas e gêmeos | `ContaDuplicatas`, `FracaoGemeos` | 7 |
| mesma unidade dos dois lados | `UnidadesEmComum` | 6 |
| linha de base | `LinhaDeBase` | 2 |
| a melhoria é real? | `BootstrapPareado` | 4 |
| limiar pelo negócio | `LucroPorLimiar` | 2, 5 |
| probabilidades confiáveis? | `TabelaCalibracao` | 5 |
| documentação | `ModelCard` | 8 |
""")

cod("""
###################################################################################################
#  Projeto do grupo: preencham

# dados = pd.read_csv('...')
# COLS_GRUPO = [...]          # atributos
# ALVO = '...'                # coluna alvo (0/1)
# UNIDADE = '...'             # cliente, paciente, loja... (ou None)

# print('duplicatas:', ContaDuplicatas(dados, COLS_GRUPO))
# print(pd.Series(LinhaDeBase(dados[ALVO].values)))
""")

md("""
# **Para a defesa**

1.   Oito slides: decisão, dados, linha de base, modelo e validação, resultado com intervalo, o que o modelo aprendeu, recomendação, limites.
2.   No apêndice: matriz de confusão no limiar escolhido, curva de calibração, resultado com e sem a limpeza principal, um exemplo de erro do modelo.
3.   Entregar antes da apresentação: link do repositório, slides em PDF e o model card.
""")

md("# **Referências**")

md("""
C. N. Knaflic. *Storytelling with Data*. Wiley, 2015.

C. O. Wilke. *Fundamentals of Data Visualization*. O'Reilly, 2019. https://clauswilke.com/dataviz/

M. Mitchell et al. Model cards for model reporting. *FAccT*, 2019.

T. Gebru et al. Datasheets for datasets. *Communications of the ACM*, 64(12), 2021.

S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 2023.

G. W. Brier. Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1950.

A. Niculescu-Mizil, R. Caruana. Predicting good probabilities with supervised learning. *ICML*, 2005.
""")

####################################################################################################

def monta(versao):
  nb = nbf.v4.new_notebook()
  nome = f'aula08_{versao}.ipynb'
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
