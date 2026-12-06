# Aula 02 – Naive Bayes, matriz de confusão e desbalanceamento

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> "predictable with no fun" Esta frase transmite uma sensação positiva ou negativa? E como ensinar uma máquina a responder, a partir de exemplos?

O teorema de Bayes vira classificador. A hipótese ingênua, os logaritmos e a suavização de Laplace são feitos à mão na frase de Jurafsky e depois em código, em 20 mil avaliações de produtos em português. A avaliação começa pela linha de base: um classificador com 97% de acurácia que não encontra as reclamações.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula02.pdf`](slides/aula02.pdf) | fonte em [`slides/aula02.tex`](slides/aula02.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula02_aluno.ipynb`](notebooks/aula02_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula02/notebooks/aula02_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula02_professor.ipynb`](notebooks/aula02_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula02/notebooks/aula02_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula02.py`](../../ferramentas/gera_notebook_aula02.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Transformar o teorema de Bayes em um **classificador**.
2. Entender a hipótese **ingênua** e por que ela funciona mesmo sendo falsa.
3. Implementar o Naive Bayes **do zero**: contagens, logaritmos e suavização de Laplace.
4. Avaliar com **matriz de confusão**, precisão, revocação e F1.
5. Desconfiar da **acurácia**: linha de base e dados desbalanceados.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | A frase de Jurafsky e os grupos do projeto |
| 10–55 min | Teoria 1 | Bayes como classificador, hipótese ingênua, Laplace |
| 55–105 min | Co-coding 1 | Naive Bayes do zero em avaliações de produtos |
| 105–115 min | Intervalo |  |
| 115–160 min | Teoria 2 | Matriz de confusão, métricas e linha de base |
| 160–190 min | Co-coding 2 | Caça ao erro: 97% de acurácia que não valem nada |
| 190–200 min | Fechamento | Marco 2: requisitos, custo do erro e linha de base |

## Seções dos slides

1. Bayes vira classificador
2. Dados reais: avaliações de produtos
3. Avaliando um classificador
4. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **A frase de Jurafsky**: contagens, Laplace e posteriori à mão.
2. **Tokenização**: do texto ao saco de palavras.
3. **Naive Bayes do zero**: treino por contagem e predição em logaritmos.
4. **Conferência**: o mesmo resultado com `MultinomialNB` do scikit-learn.
5. **Matriz de confusão e métricas** calculadas à mão.
6. **Linha de base** e comparação com a regressão logística.
7. **Caça ao erro**: 3% de negativas, limiar e revocação.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `b2w_avaliacoes_amostra.csv.gz`: 20 000 avaliações da B2W-Reviews01 (Real et al., 2019; CC BY-NC-SA 4.0).

## Resultados de referência

- Naive Bayes do zero: acurácia 0,924, idêntico ao `MultinomialNB`; linha de base 0,702; regressão logística 0,934.
- Com 3% de negativas: acurácia 0,972 contra 0,970 do chute, revocação de 16%. Com o limiar pelo custo do erro, revocação de 71% e precisão de 26%.

## Correções em relação ao material anterior

- O logaritmo do produto era escrito como log da soma dos logaritmos; o correto é a soma dos logaritmos.
- O denominador de Laplace somava 1 em vez de |V|; com +1 as probabilidades das palavras não somam 1.
- Um notebook antigo de tweets concluía que o modelo funcionava com acurácia de 82,4%, abaixo da classe majoritária (cerca de 83%).

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 2

- **Documento de requisitos**: decisão, quem decide e métrica de sucesso.
- **Custo do erro**: o que custa um falso positivo? E um falso negativo?
- **Linha de base** calculada nos dados do grupo, antes de qualquer modelo.
- As classes do problema são desbalanceadas? Qual métrica vocês vão usar?

## Para casa

- Use **bigramas** (pares de palavras) além das palavras isoladas. "não gostei" passa a ser um atributo. O desempenho melhora?
- Troque o rótulo pela coluna `recommend_to_a_friend`. As avaliações de 3 estrelas podem entrar agora?
- Escreva três avaliações que enganem o seu modelo. O que elas têm em comum?

## Como compilar

```bash
cd aulas/aula02/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula02.tex && xelatex aula02.tex
python ../../../ferramentas/gera_notebook_aula02.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
