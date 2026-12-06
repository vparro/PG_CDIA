####################################################################################################
#  Gera o README.md de cada aula a partir dos slides (.tex) e de uma descrição escrita à mão
#  Uso: python ferramentas/gera_readmes.py
#  Os quadros "Questão da aula", "Objetivos", "Roteiro", "Co-coding", "Projeto integrador" e
#  "Para casa" vêm direto do .tex: assim o README nunca fica diferente dos slides.
####################################################################################################

import os, re

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = 'vparro/PG_CDIA'

####################################################################################################
#  Descrição de cada aula (o que não está num quadro único dos slides)

AULAS = {
 1: dict(
  titulo='Pensamento probabilístico',
  resumo='Probabilidade como grau de crença. Do teorema de Bayes no exame de mamografia ao problema do dado honesto: '
         'três pessoas com crenças diferentes (prioris Beta) atualizam suas opiniões lançamento a lançamento e convergem. '
         'A regra de Cromwell mostra por que uma crença fechada nunca aprende. Os dados reais são os 26 306 lançamentos de '
         'Weldon (1894), e uma ação artificial é modelada como um dado que se lança a cada dia.',
  dados=['`weldon_dados.csv`: 26 306 lançamentos de 12 dados (Pearson, 1900; Labby, 2009).'],
  resultados=['Weldon: 33,77% de faces 5 ou 6 contra 1/3 esperado; o intervalo de 95% da posteriori não contém 1/3.',
              'Ação artificial: as três prioris convergem; P(θ > 0,5 | dados) passa de 0,95 no 3.º ano e cai para 0,87 no 5.º, '
              'o que abre a discussão sobre parar de observar quando o resultado agrada.'],
  erros=['A afirmação de que eventos disjuntos são independentes. Eventos disjuntos com probabilidade positiva são sempre '
         'dependentes; a aula tem um slide e um exercício de verificação por enumeração.'],
 ),
 2: dict(
  titulo='Naive Bayes, matriz de confusão e desbalanceamento',
  resumo='O teorema de Bayes vira classificador. A hipótese ingênua, os logaritmos e a suavização de Laplace são feitos à mão '
         'na frase de Jurafsky e depois em código, em 20 mil avaliações de produtos em português. A avaliação começa pela '
         'linha de base: um classificador com 97% de acurácia que não encontra as reclamações.',
  dados=['`b2w_avaliacoes_amostra.csv.gz`: 20 000 avaliações da B2W-Reviews01 (Real et al., 2019; CC BY-NC-SA 4.0).'],
  resultados=['Naive Bayes do zero: acurácia 0,924, idêntico ao `MultinomialNB`; linha de base 0,702; regressão logística 0,934.',
              'Com 3% de negativas: acurácia 0,972 contra 0,970 do chute, revocação de 16%. Com o limiar pelo custo do erro, '
              'revocação de 71% e precisão de 26%.'],
  erros=['O logaritmo do produto era escrito como log da soma dos logaritmos; o correto é a soma dos logaritmos.',
         'O denominador de Laplace somava 1 em vez de |V|; com +1 as probabilidades das palavras não somam 1.',
         'Um notebook antigo de tweets concluía que o modelo funcionava com acurácia de 82,4%, abaixo da classe majoritária (cerca de 83%).'],
 ),
 3: dict(
  titulo='Entropia, árvores de decisão e ROC',
  resumo='Quantas perguntas de sim ou não são precisas para descobrir a face de um dado? Daí vêm informação, entropia e a '
         'árvore de decisão como sequência de perguntas. O ID3 é escrito do zero no clássico "jogar tênis" de Quinlan; '
         'a busca de cortes contínuos, a profundidade por validação cruzada e a curva ROC à mão usam o câncer de mama de Wisconsin.',
  dados=['`jogar_tenis.csv`: 14 dias (Quinlan, 1986).', '`bcw.csv`: 569 biópsias, 30 atributos (Wolberg et al., UCI; CC BY 4.0).'],
  resultados=['Jogar tênis: ganho de 0,247 bit para Tempo, a mesma árvore do livro de Mitchell.',
              'Câncer de mama: profundidade 3 ou 4 por validação cruzada (0,939); AUC da árvore 0,941, da logística 0,984.',
              'Em 200 árvores treinadas em reamostragens, a pergunta da raiz muda em 58% delas.'],
  erros=['`LabelEncoder` nos atributos criava uma ordem falsa entre climas; a correção usa uma coluna 0/1 por valor ou o ID3 com categorias.',
         'A entropia dava `nan` em nó puro (0 · log 0); a correção usa a convenção 0 log 0 = 0.',
         'A seção de ROC do notebook do câncer de mama estava vazia; agora a curva e a AUC são feitas à mão.',
         'No notebook antigo do câncer de mama, um laço de demonstração do `StratifiedKFold` sobrescrevia `X_test`: as métricas seguintes eram calculadas sobre parte do treino.'],
 ),
 4: dict(
  titulo='Florestas, bootstrap e votação',
  questao='Você precisa de um diagnóstico. Quem você consulta? **Um especialista** que acerta **70%** das vezes, ou **11 palpiteiros** que acertam **60%** cada um, e você fica com a maioria? Faça a sua aposta. E o que precisaria ser verdade sobre os 11 para a sua aposta valer?',
  resumo='Um especialista que acerta 70% ou onze palpiteiros que acertam 60%? O teorema do júri de Condorcet, o boi de Galton '
         'e o que acontece quando os votantes não são independentes. O bootstrap cria diversidade (bagging, floresta aleatória '
         'com OOB, ambos do zero) e mede a incerteza das métricas. Dados reais de diabetes, com zeros que são dados faltantes.',
  dados=['`diabetes_pima.csv`: 768 mulheres Pima (Smith et al., 1988).'],
  resultados=['Condorcet: 11 votantes de 60% acertam 75,3%.',
              'Uma árvore funda 0,67; bagging 0,71; floresta 0,71; linha de base 0,65. Na AUC, a floresta vence a árvore rasa em 100% das reamostras (0,78 contra 0,70).',
              'Uma coluna de ruído fica em 5.º lugar pela importância por impureza e em último pela permutação.'],
  erros=['`(DT + KNN + SVC)//3` era chamado de soft voting, mas é unanimidade.',
         'Pesos [2, 1, 2] em três votantes dão exatamente a maioria simples.',
         '`df.iloc[:-1]` descartava a última paciente.',
         'Zeros na insulina (49%), na dobra cutânea (30%) e na pressão (5%) eram tratados como medidas.'],
 ),
 5: dict(
  titulo='Gradiente: o que é uma máquina aprender',
  resumo='Aprender é minimizar um custo. O custo da regressão logística sai da verossimilhança, o gradiente é derivado à mão e '
         'conferido por diferenças finitas, e a descida aparece nas curvas de nível do plano (w, b). Taxa de aprendizado, escala, '
         'mini-lotes e não convexidade. Na segunda parte, classes desbalanceadas: o que pesos e limiares fazem com as probabilidades.',
  dados=['`vinho_tinto.csv`: 1599 vinhos (Cortez et al., 2009; CC BY 4.0). "Bom" = nota ≥ 7.'],
  resultados=['Limite de estabilidade da taxa: 2/λ_max = 10,3; razão entre autovalores 10 667 sem padronizar e 1 padronizado.',
              'Pesos de classe deslocam o intercepto em 1,75, perto de log(n0/n1) = 1,85; o limiar equivalente concorda em 98,2% das decisões.',
              'AUC praticamente igual com e sem pesos (0,912 e 0,913); os pesos estragam a calibração.'],
  erros=['`StandardScaler` ajustado antes da divisão treino/teste (vazamento).',
         '`KFold(n_splits=10, random_state=1)` sem `shuffle=True`, que é erro nas versões atuais do scikit-learn.',
         'A seção "Balanceamento dos dados" só contava as classes.'],
 ),
 6: dict(
  titulo='Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade',
  resumo='Um dado escondido escolhe quem fala. A mistura de gaussianas é ajustada com o algoritmo EM, primeiro à mão com 8 vozes, '
         'um slide por passo, depois com 1520 gravações. K-means e GMM são comparados (círculos contra elipses). AIC e BIC '
         'escolhem o número de grupos. Gaussianas viram classificador das vogais, com separação por falante, e o PCA do zero '
         'leva aos dígitos escritos à mão e à maldição da dimensionalidade.',
  dados=['`vogais_peterson_barney.csv`: 1520 gravações de 76 falantes (Peterson e Barney, 1952; phonTools, BSD).',
         '`digitos_8x8.csv`: 1797 dígitos (Alpaydin e Kaynak, UCI; CC BY 4.0).'],
  resultados=['EM com 3 grupos: médias 129/216/260 Hz contra 131/223/264 reais. O BIC escolhe 2 grupos e o AIC, 4.',
              'K-means contra GMM: 52% contra 91% em grupos alongados; nas vogais reais, 97% contra 98%; com grupos sobrepostos o K-means vence.',
              'Vogais em falantes novos: 0,758 com F1 e F2; 0,887 com f0 a F3.',
              'Dígitos: 0,98 com 20 componentes do PCA e uma gaussiana por classe; 0,62 com 40 dimensões e 5 componentes.'],
  erros=['`plot_gmm` era chamada sem ter sido definida.',
         '`scaler.fit(X)` usava uma variável inexistente.',
         'K-means em dados padronizados e GMM em Hz eram comparados como se fossem a mesma coisa.',
         '`Ellipse(position, w, h, angle)` sem `angle=` quebra nas versões atuais do Matplotlib.',
         'Uma mistura de 5 componentes só com homens e as 10 vogais misturadas não correspondia a nenhuma pergunta.'],
 ),
 7: dict(
  titulo='Boosting: XGBoost e SHAP',
  resumo='Árvores em fila, cada uma aprendendo o erro das anteriores: boosting como descida de gradiente no espaço das funções. '
         'A matemática do XGBoost (gradiente, hessiana, peso da folha, ganho de um corte) é feita à mão com 8 vinhos, um slide '
         'por passo, e depois escrita do zero e conferida com a biblioteca. A comparação de modelos encontra 240 vinhos duplicados. '
         'Valores de Shapley à mão com 8 coalizões, e o SHAP para explicar as previsões.',
  dados=['`vinho_tinto.csv` sem duplicatas: 1359 vinhos, 184 bons (13,5%).'],
  resultados=['XGBoost do zero = biblioteca até 10⁻⁶ nas margens.',
              'Duplicatas: 23% do teste tem um gêmeo no treino. A floresta cai de AUC 0,918 para 0,876 sem duplicatas; a logística não muda (0,874 e 0,875).',
              'Sem duplicatas os modelos ficam dentro de um desvio-padrão; XGBoost com η = 0,03: 0,883.',
              'Shapley à mão (3 atributos): 3,00; 0,92; 1,06, iguais ao `shap`.'],
  erros=['O regularizador era escrito como soma das previsões, Σ f_k(x_i); o correto é Ω(f) = γT + ½λΣw².',
         'g e h sem índice de ponto, e a hessiana sem o quadrado no denominador.',
         '`StandardScaler` antes da divisão, e árvores não precisam de padronização.',
         '`KFold` com `random_state` sem `shuffle=True`.',
         'Modelos comparados por acurácia com 13,6% de positivos: o chute "todos ruins" acerta 88,75% no teste, e árvore, gradient boosting e XGBoost empatavam com ele.',
         'As 240 duplicatas do arquivo não eram tratadas.',
         'Importâncias por impureza (floresta) e por ganho (XGBoost) comparadas como se fossem a mesma medida.'],
 ),
 8: dict(
  titulo='Apresentação e defesa: auditoria do projeto',
  resumo='Um modelo só vale pela decisão que melhora. As cinco perguntas de toda defesa, um roteiro de oito slides, números com '
         'intervalo, a métrica traduzida em lucro, calibração, "um gráfico, uma mensagem" e o model card. O co-coding é a '
         'auditoria do projeto do grupo com as funções que transformam em código os erros vistos ao longo do curso. '
         'A segunda metade da aula são as defesas.',
  dados=['`vinho_tinto.csv` sem duplicatas, como exemplo; depois, os dados de cada grupo.',
         '`vogais_peterson_barney.csv`, para a verificação de unidades dos dois lados da divisão.'],
  resultados=['Bootstrap pareado: o XGBoost supera a logística em 92% das reamostras, por 0,01 de AUC [-0,005; +0,025].',
              'Cenário ilustrativo (R$ 30 / R$ 20): vender tudo como premium dá prejuízo de R$ 18 mil; o XGBoost no melhor limiar, R$ 1,4 mil.',
              'Calibração: a logística fica sobre a diagonal; o XGBoost diz 0,81 e acontecem 0,70.'],
  erros=['Aula nova: não havia material anterior. Os erros das aulas 1 a 7 viram a lista de verificação do projeto.'],
 ),
}

####################################################################################################
#  Conversão mínima de LaTeX (dos quadros) para Markdown

def tex2md(t):
  t = re.sub(r'(?<!\\)%.*', '', t)
  t = re.sub(r'\\color\{\w+\}', '', t)
  t = re.sub(r'\\(begin|end)\{(center|flushright|columns|column|block|tikzpicture)\}(\[[^\]]*\])?(\{[^}]*\})*', '', t)
  t = re.sub(r'\\column\{[^}]*\}', '', t)
  t = re.sub(r'\\figura\{[^}]*\}\{[^}]*\}', '', t)
  t = re.sub(r'\\(small|footnotesize|scriptsize|normalsize|large|Large|centering|itshape|upshape|color\{\w+\}|raggedright|arraybackslash)\b', '', t)
  t = re.sub(r'\\vspace\{[^}]*\}', '', t)
  t = re.sub(r'\\\\\[[^\]]*\]', '\n', t)
  t = t.replace('\\\\', '\n')
  for _ in range(3):
    t = re.sub(r'\\textbf\{([^{}]*)\}', r'**\1**', t)
    t = re.sub(r'\\emph\{([^{}]*)\}', r'*\1*', t)
    t = re.sub(r'\\texttt\{([^{}]*)\}', r'`\1`', t)
    t = re.sub(r'\\(az|la|rs|ve)\{([^{}]*)\}', r'\2', t)
  t = t.replace('\\_', '_').replace('\\%', '%').replace('\\$', '$').replace('\\&', '&').replace('~', ' ')
  t = t.replace("``", '"').replace("''", '"').replace('\\ldots', '...').replace('--', '–')
  t = re.sub(r'\{,\}', ',', t)
  return t

def lista(corpo):
  numerada = '\\begin{enumerate}' in corpo
  itens = re.split(r'\\item\s*', re.sub(r'\\(begin|end)\{(itemize|enumerate)\}', '', corpo))
  saida = []
  for k, it in enumerate([i for i in itens[1:] if i.strip()], 1):
    linha = ' '.join(tex2md(it).split())
    saida.append(f'{k}. {linha}' if numerada else f'- {linha}')
  return '\n'.join(saida)

def tabela_roteiro(corpo):
  linhas = []
  for l in corpo.split('\n'):
    if '&' in l and 'Tempo' not in l:
      c = [tex2md(x).strip().rstrip('\\').strip() for x in l.split('&')]
      linhas.append(f'| {c[0]} min | {c[1]} | {c[2]} |')
  return '| Tempo | Bloco | Conteúdo |\n|---|---|---|\n' + '\n'.join(linhas)

def quadros(tex):
  return {m.group(1): m.group(2) for m in re.finditer(r'\\begin\{frame\}(?:\[[^\]]*\])?\{(.*?)\}\n(.*?)\\end\{frame\}', tex, re.S)}

def acha(q, prefixo):
  for k, v in q.items():
    if k.startswith(prefixo):
      return v
  return None

####################################################################################################

def readme(n):
  a = AULAS[n]
  nn = f'{n:02d}'
  tex = open(os.path.join(RAIZ, 'aulas', f'aula{nn}', 'slides', f'aula{nn}.tex'), encoding='utf-8').read()
  q = quadros(tex)
  secoes = re.findall(r'\\section\{(.*?)\}\n', tex)
  paginas = None
  colab = lambda v: f'https://colab.research.google.com/github/{REPO}/blob/main/aulas/aula{nn}/notebooks/aula{nn}_{v}.ipynb'

  questao = ' '.join(tex2md(acha(q, 'Questão da aula')).split())
  questao = re.sub(r'\s*Exemplo de D\. Jurafsky.*', '', questao)
  questao = a.get('questao', questao)

  partes = [f'# Aula {nn} – {a["titulo"]}', '',
            f'**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro', '',
            f'> {questao}', '',
            a['resumo'], '',
            '## Material', '',
            '| | Arquivo | Abrir |', '|---|---|---|',
            f'| Slides | [`slides/aula{nn}.pdf`](slides/aula{nn}.pdf) | fonte em [`slides/aula{nn}.tex`](slides/aula{nn}.tex), figuras em [`slides/figuras/`](slides/figuras/) |',
            f'| Notebook do aluno | [`notebooks/aula{nn}_aluno.ipynb`](notebooks/aula{nn}_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab("aluno")}) |',
            f'| Notebook do professor | [`notebooks/aula{nn}_professor.ipynb`](notebooks/aula{nn}_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab("professor")}) |',
            f'| Gerador dos notebooks | [`ferramentas/gera_notebook_aula{nn}.py`](../../ferramentas/gera_notebook_aula{nn}.py) | gera as duas versões de uma fonte única |', '',
            '## Objetivos', '', lista(acha(q, 'Objetivos')), '',
            '## Roteiro dos 200 minutos', '', tabela_roteiro(acha(q, 'Roteiro')), '',
            '## Seções dos slides', '', '\n'.join(f'{k}. {tex2md(s)}' for k, s in enumerate(secoes, 1)), '',
            '## Co-coding: os 7 exercícios do notebook', '', lista(acha(q, 'Co-coding')), '',
            'Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.', '',
            '## Dados', '', '\n'.join(f'- {d}' for d in a['dados']), '',
            '## Resultados de referência', '', '\n'.join(f'- {r}' for r in a['resultados']), '',
            '## Correções em relação ao material anterior', '', '\n'.join(f'- {e}' for e in a['erros']), '',
            'O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).', '']
  marco = acha(q, 'Projeto integrador')
  if marco:
    partes += [f'## Projeto integrador: marco {n}', '', lista(marco), '']
  casa = acha(q, 'Para casa')
  if casa:
    partes += ['## Para casa', '', lista(casa), '']
  partes += ['## Como compilar', '', '```bash', f'cd aulas/aula{nn}/slides', 'python figuras/gera_figuras.py      # figuras no estilo escuro dos slides',
             f'xelatex aula{nn}.tex && xelatex aula{nn}.tex', f'python ../../../ferramentas/gera_notebook_aula{nn}.py   # notebooks do aluno e do professor', '```', '',
             f'[← Voltar ao início](../../README.md)', '']
  open(os.path.join(RAIZ, 'aulas', f'aula{nn}', 'README.md'), 'w', encoding='utf-8').write('\n'.join(partes))

if __name__ == '__main__':
  for n in AULAS:
    readme(n)
    print('README da aula', n)

####################################################################################################
#  docs/descritivo_aulas.md: as oito aulas num só documento

def descritivo():
  partes = ['# Descritivo aula a aula', '',
            '**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro', '',
            'Oito encontros de 200 minutos, cada um com metade de teoria e metade de codificação conjunta. '
            'Este documento é gerado a partir dos slides por `ferramentas/gera_readmes.py`; o detalhe de cada aula está no README da pasta.', '',
            '| Aula | Tema |', '|---|---|']
  partes += [f'| [{n:02d}](#aula-{n:02d}) | {AULAS[n]["titulo"]} |' for n in AULAS]
  partes.append('')
  for n, a in AULAS.items():
    nn = f'{n:02d}'
    tex = open(os.path.join(RAIZ, 'aulas', f'aula{nn}', 'slides', f'aula{nn}.tex'), encoding='utf-8').read()
    q = quadros(tex)
    questao = a.get('questao', re.sub(r'\s*Exemplo de D\. Jurafsky.*', '', ' '.join(tex2md(acha(q, 'Questão da aula')).split())))
    secoes = [tex2md(s) for s in re.findall(r'\\section\{(.*?)\}\n', tex)]
    refs = acha(q, 'Referências')
    partes += ['---', '', f'## Aula {nn}', '', f'### {a["titulo"]}', '',
               f'**Pergunta de abertura.** {questao}', '',
               f'**Descrição.** {a["resumo"]}', '',
               '**Objetivos.**', '', lista(acha(q, 'Objetivos')), '',
               '**Roteiro.**', '', tabela_roteiro(acha(q, 'Roteiro')), '',
               '**Conteúdos.** ' + '; '.join(secoes) + '.', '',
               '**Atividade prática (notebook).**', '', lista(acha(q, 'Co-coding')), '',
               '**Dados.** ' + ' '.join(a['dados']), '']
    marco = acha(q, 'Projeto integrador')
    if marco:
      partes += [f'**Projeto integrador, marco {n}.**', '', lista(marco), '']
    casa = acha(q, 'Para casa')
    if casa:
      partes += ['**Para casa.**', '', lista(casa), '']
    if refs:
      r = re.sub(r'\\url\{([^}]*)\}', r'\1', refs)
      r = r.replace('\\textasciitilde ', 'TIL').replace('\\textsuperscript{a}', 'ª').replace('\\dots', '...').replace('\\ ', ' ').replace('\\&', '&')
      r = re.sub(r"\\'\{?e\}?", 'é', r)
      partes += ['**Referências.**', '', lista(r).replace('TIL', '~'), '']
    partes += [f'Material: [slides](../aulas/aula{nn}/slides/aula{nn}.pdf) · [notebook do aluno](../aulas/aula{nn}/notebooks/aula{nn}_aluno.ipynb) · '
               f'[notebook do professor](../aulas/aula{nn}/notebooks/aula{nn}_professor.ipynb) · [README](../aulas/aula{nn}/README.md)', '']
  open(os.path.join(RAIZ, 'docs', 'descritivo_aulas.md'), 'w', encoding='utf-8').write('\n'.join(partes))
  print('descritivo')

if __name__ == '__main__':
  descritivo()
