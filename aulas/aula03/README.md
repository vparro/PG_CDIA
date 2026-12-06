# Aula 03 – Entropia, árvores de decisão e ROC

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Eu lancei um dado honesto e escondi o resultado. Quantas perguntas de sim ou não você precisa fazer, **em média**, para descobrir a face? E se o dado fosse viciado? E se, em vez de um dado, fosse um diagnóstico?

Quantas perguntas de sim ou não são precisas para descobrir a face de um dado? Daí vêm informação, entropia e a árvore de decisão como sequência de perguntas. O ID3 é escrito do zero no clássico "jogar tênis" de Quinlan; a busca de cortes contínuos, a profundidade por validação cruzada e a curva ROC à mão usam o câncer de mama de Wisconsin.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula03.pdf`](slides/aula03.pdf) | fonte em [`slides/aula03.tex`](slides/aula03.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula03_aluno.ipynb`](notebooks/aula03_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula03/notebooks/aula03_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula03_professor.ipynb`](notebooks/aula03_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula03/notebooks/aula03_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula03.py`](../../ferramentas/gera_notebook_aula03.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Medir **incerteza** em bits: informação e entropia, a base da teoria da informação.
2. Construir uma **árvore de decisão** escolhendo a pergunta de maior ganho de informação.
3. Implementar o ID3 e a busca de cortes **do zero**.
4. Entender o **sobreajuste** e escolher a profundidade com validação cruzada.
5. Construir a **curva ROC** à mão e interpretar a AUC como uma probabilidade.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | O jogo das perguntas com o dado |
| 10–55 min | Teoria 1 | Informação, entropia, ganho de informação, ID3 |
| 55–105 min | Co-coding 1 | Entropia, ganho e ID3 do zero no "jogar tênis" |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Cortes contínuos, sobreajuste, validação cruzada, ROC |
| 150–190 min | Co-coding 2 | Câncer de mama: profundidade, ROC e AUC à mão |
| 190–200 min | Fechamento | Marco 3: o primeiro modelo do grupo |

## Seções dos slides

1. Entropia
2. Árvores de decisão
3. Profundidade e sobreajuste
4. A curva ROC
5. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **Entropia** com a convenção $0 \log 0 = 0$, conferida no dado honesto e no dado da ação.
2. **Ganho de informação** no "jogar tênis", conferido com a conta do slide.
3. **ID3 do zero**: a árvore recursiva como dicionário.
4. **Melhor corte** em um atributo contínuo.
5. **Profundidade** por validação cruzada no câncer de mama.
6. **Curva ROC à mão** e AUC pela área e pelos pares.
7. **Limiar pelo custo**, escolhido na validação.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `jogar_tenis.csv`: 14 dias (Quinlan, 1986).
- `bcw.csv`: 569 biópsias, 30 atributos (Wolberg et al., UCI; CC BY 4.0).

## Resultados de referência

- Jogar tênis: ganho de 0,247 bit para Tempo, a mesma árvore do livro de Mitchell.
- Câncer de mama: profundidade 3 ou 4 por validação cruzada (0,939); AUC da árvore 0,941, da logística 0,984.
- Em 200 árvores treinadas em reamostragens, a pergunta da raiz muda em 58% delas.

## Correções em relação ao material anterior

- `LabelEncoder` nos atributos criava uma ordem falsa entre climas; a correção usa uma coluna 0/1 por valor ou o ID3 com categorias.
- A entropia dava `nan` em nó puro (0 · log 0); a correção usa a convenção 0 log 0 = 0.
- A seção de ROC do notebook do câncer de mama estava vazia; agora a curva e a AUC são feitas à mão.
- No notebook antigo do câncer de mama, um laço de demonstração do `StratifiedKFold` sobrescrevia `X_test`: as métricas seguintes eram calculadas sobre parte do treino.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 3

- O **primeiro modelo** do grupo: uma árvore rasa, que dá para desenhar e explicar.
- Profundidade escolhida por **validação cruzada**; teste separado desde o início.
- Comparação com a **linha de base** do marco 2.
- Se o problema for de classificação: curva ROC e o **limiar** escolhido pelo custo do erro.
- Uma frase para o decisor: quais perguntas a árvore faz, e quais dados elas usam?

## Para casa

- Calcule o ganho de informação de `Dia` (D1, D2, ...) no "jogar tênis". Ele é o maior de todos. Por que essa pergunta é inútil? (Leia sobre a *razão de ganho* do C4.5.)
- Refaça a árvore do câncer de mama com `criterion='gini'`. As perguntas mudam?
- Construa a curva ROC do Naive Bayes da Aula 2 nas avaliações da B2W. Qual a AUC?

## Como compilar

```bash
cd aulas/aula03/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula03.tex && xelatex aula03.tex
python ../../../ferramentas/gera_notebook_aula03.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
