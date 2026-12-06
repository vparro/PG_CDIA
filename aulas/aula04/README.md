# Aula 04 – Florestas, bootstrap e votação

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Você precisa de um diagnóstico. Quem você consulta? **Um especialista** que acerta **70%** das vezes, ou **11 palpiteiros** que acertam **60%** cada um, e você fica com a maioria? Faça a sua aposta. E o que precisaria ser verdade sobre os 11 para a sua aposta valer?

Um especialista que acerta 70% ou onze palpiteiros que acertam 60%? O teorema do júri de Condorcet, o boi de Galton e o que acontece quando os votantes não são independentes. O bootstrap cria diversidade (bagging, floresta aleatória com OOB, ambos do zero) e mede a incerteza das métricas. Dados reais de diabetes, com zeros que são dados faltantes.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula04.pdf`](slides/aula04.pdf) | fonte em [`slides/aula04.tex`](slides/aula04.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula04_aluno.ipynb`](notebooks/aula04_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula04/notebooks/aula04_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula04_professor.ipynb`](notebooks/aula04_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula04/notebooks/aula04_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula04.py`](../../ferramentas/gera_notebook_aula04.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Modelar a **votação** como um problema de probabilidade: o teorema do júri de Condorcet.
2. Entender por que a **independência** entre votantes é o que faz a multidão acertar.
3. Usar o **bootstrap** para criar diversidade e para medir a incerteza das métricas.
4. Construir **bagging** e **floresta aleatória** do zero, com estimativa *out-of-bag*.
5. Ler a **importância** dos atributos sem cair em armadilhas.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | Especialista ou multidão? O boi de Galton |
| 10–55 min | Teoria 1 | Condorcet, correlação, tipos de votação, bootstrap |
| 55–105 min | Co-coding 1 | Votação simulada e bootstrap do zero |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Bagging, floresta aleatória, OOB, importância |
| 150–190 min | Co-coding 2 | Diabetes: dados faltantes, floresta do zero, incerteza |
| 190–200 min | Fechamento | Marco 4: qualidade dos dados e o modelo do grupo |

## Seções dos slides

1. A sabedoria das multidões
2. Formas de votar
3. Bootstrap
4. Dados reais: diabetes
5. Bagging e floresta aleatória
6. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **Condorcet**: a fórmula binomial, conferida por simulação.
2. **Votantes correlacionados**: até onde a multidão ajuda?
3. **Maioria, ponderada e média**: e o erro da divisão inteira.
4. **Bootstrap do zero**: a fração de distintos e o intervalo da acurácia.
5. **Zeros que são faltantes**: imputação só com o treino.
6. **Floresta do zero**: reamostragem, sorteio de atributos, votação e OOB.
7. **Importância por permutação**, com uma coluna de ruído.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `diabetes_pima.csv`: 768 mulheres Pima (Smith et al., 1988).

## Resultados de referência

- Condorcet: 11 votantes de 60% acertam 75,3%.
- Uma árvore funda 0,67; bagging 0,71; floresta 0,71; linha de base 0,65. Na AUC, a floresta vence a árvore rasa em 100% das reamostras (0,78 contra 0,70).
- Uma coluna de ruído fica em 5.º lugar pela importância por impureza e em último pela permutação.

## Correções em relação ao material anterior

- `(DT + KNN + SVC)//3` era chamado de soft voting, mas é unanimidade.
- Pesos [2, 1, 2] em três votantes dão exatamente a maioria simples.
- `df.iloc[:-1]` descartava a última paciente.
- Zeros na insulina (49%), na dobra cutânea (30%) e na pressão (5%) eram tratados como medidas.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 4

- **Auditoria dos dados**: faltantes disfarçados (zeros, "-1", "999"), duplicatas, unidades, datas impossíveis.
- Uma floresta comparada à árvore do marco 3 e à linha de base, com **intervalo bootstrap** para cada métrica.
- Importância por **permutação**: os atributos mais importantes fazem sentido para o especialista do domínio?
- A população dos dados é a mesma em que o modelo vai ser usado?

## Para casa

- Repita a análise de Condorcet com votantes de qualidade diferente (0,9; 0,6; 0,6; 0,6; 0,6). A maioria simples ainda é a melhor regra? Que pesos você daria?
- Treine a floresta **sem** tratar os zeros e compare com a versão tratada. A diferença está dentro do intervalo bootstrap?
- Varie `max_features` de 1 a 8 e registre a acurácia OOB e a correlação média entre as árvores.

## Como compilar

```bash
cd aulas/aula04/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula04.tex && xelatex aula04.tex
python ../../../ferramentas/gera_notebook_aula04.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
