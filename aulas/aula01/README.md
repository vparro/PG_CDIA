# Aula 01 – Pensamento probabilístico

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Um dado é honesto? Três pessoas acreditam em coisas diferentes. Quantos lançamentos são precisos para elas concordarem? E se uma delas se recusar a mudar de ideia?

Probabilidade como grau de crença. Do teorema de Bayes no exame de mamografia ao problema do dado honesto: três pessoas com crenças diferentes (prioris Beta) atualizam suas opiniões lançamento a lançamento e convergem. A regra de Cromwell mostra por que uma crença fechada nunca aprende. Os dados reais são os 26 306 lançamentos de Weldon (1894), e uma ação artificial é modelada como um dado que se lança a cada dia.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula01.pdf`](slides/aula01.pdf) | fonte em [`slides/aula01.tex`](slides/aula01.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula01_aluno.ipynb`](notebooks/aula01_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula01/notebooks/aula01_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula01_professor.ipynb`](notebooks/aula01_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula01/notebooks/aula01_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula01.py`](../../ferramentas/gera_notebook_aula01.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Ler probabilidade como **grau de crença**, e não só como frequência.
2. Nomear e calcular **priori**, **verossimilhança**, **evidência** e **posteriori**.
3. **Atualizar** uma crença com dados, à mão e em código.
4. Entender por que crenças diferentes **convergem** e quando **não** convergem.
5. Medir a **incerteza** que sobra depois dos dados.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | A questão do dado e o projeto integrador |
| 10–55 min | Teoria 1 | Probabilidade, condicional e Bayes |
| 55–105 min | Co-coding 1 | Mamografia e o dado honesto, do zero |
| 105–115 min | Intervalo |  |
| 115–160 min | Teoria 2 | Conjugação, convergência e Cromwell |
| 160–190 min | Co-coding 2 | Weldon (1894) e uma ação como um dado |
| 190–200 min | Fechamento | Marco 1 do projeto integrador |

## Seções dos slides

1. Probabilidade
2. Teorema de Bayes
3. O problema do dado honesto
4. Dados reais
5. Uma ação como um dado
6. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **Mamografia**: Bayes à mão e por simulação de 1 milhão de pacientes.
2. **Disjuntos e independentes**: verificação por enumeração do dado.
3. **Beta do zero**: densidade com `math.lgamma`, comparada com o SciPy.
4. **Atualização**: as três crenças, lançamento a lançamento, com animação.
5. **Grade**: atualização numérica para qualquer priori, inclusive a fechada.
6. **Weldon**: posteriori, intervalo de 95% e $P(\theta > 1/3)$.
7. **Ação como dado**: faces, Dirichlet, matriz de transição e os limites do modelo. Cada lacuna tem um `assert` que confirma a resposta. A IA pode ajudar com gráficos e pandas; o núcleo do algoritmo deve ser explicado em voz alta.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `weldon_dados.csv`: 26 306 lançamentos de 12 dados (Pearson, 1900; Labby, 2009).

## Resultados de referência

- Weldon: 33,77% de faces 5 ou 6 contra 1/3 esperado; o intervalo de 95% da posteriori não contém 1/3.
- Ação artificial: as três prioris convergem; P(θ > 0,5 | dados) passa de 0,95 no 3.º ano e cai para 0,87 no 5.º, o que abre a discussão sobre parar de observar quando o resultado agrada.

## Correções em relação ao material anterior

- A afirmação de que eventos disjuntos são independentes. Eventos disjuntos com probabilidade positiva são sempre dependentes; a aula tem um slide e um exercício de verificação por enumeração.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 1

- Formar os grupos.
- Escolher o problema e os dados (públicos ou de um demandante real).
- Escrever a **pergunta de negócio** em uma frase.
- Dizer **quem decide** e **qual decisão** muda com a resposta.
- Registrar a priori do grupo: o que vocês esperam encontrar, e com que confiança.

## Para casa

- **Monty Hall com Bayes**: três portas, um carro. Você escolhe a porta 1 e o apresentador, que sabe onde está o carro, abre a porta 3. Calcule $P(\text{carro na 2} \mid \text{abriu a 3})$.
- Refaça o cálculo supondo que o apresentador **não** sabe onde está o carro e abriu a porta 3 por sorte. O que muda e por quê?
- Mamografia: qual seria a posteriori com prevalência de 10%?
- **Uma ação real**: baixe 10 anos de uma ação ou do Ibovespa (por exemplo, com `yfinance`), guarde o CSV com a data da coleta e repita a análise. O dado dela é honesto? Tem memória?

## Como compilar

```bash
cd aulas/aula01/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula01.tex && xelatex aula01.tex
python ../../../ferramentas/gera_notebook_aula01.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
