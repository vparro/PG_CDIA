# Aula 08 – Apresentação e defesa: auditoria do projeto

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Seu modelo tem AUC de 0,88. **E daí?** Que decisão muda por causa dele? Quanto ela vale? E quanto você confia nisso? Na banca, ninguém pergunta qual biblioteca vocês usaram. Perguntam o que fazer na segunda-feira.

Um modelo só vale pela decisão que melhora. As cinco perguntas de toda defesa, um roteiro de oito slides, números com intervalo, a métrica traduzida em lucro, calibração, "um gráfico, uma mensagem" e o model card. O co-coding é a auditoria do projeto do grupo com as funções que transformam em código os erros vistos ao longo do curso. A segunda metade da aula são as defesas.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula08.pdf`](slides/aula08.pdf) | fonte em [`slides/aula08.tex`](slides/aula08.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula08_aluno.ipynb`](notebooks/aula08_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula08/notebooks/aula08_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula08_professor.ipynb`](notebooks/aula08_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula08/notebooks/aula08_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula08.py`](../../ferramentas/gera_notebook_aula08.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Organizar a apresentação em torno de uma **decisão**, não de um algoritmo.
2. Mostrar números com **incerteza** e traduzi-los para o **negócio**.
3. Conferir se as probabilidades do modelo merecem confiança (**calibração**).
4. Fazer a **auditoria** do projeto com os erros que vimos ao longo do curso.
5. Documentar o modelo num **model card** e defender o trabalho diante da banca.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | AUC 0,88. E daí? |
| 10–50 min | Teoria | Decisão, incerteza, lucro, calibração, model card |
| 50–100 min | Co-coding | Auditoria do projeto do grupo |
| 100–110 min | Intervalo |  |
| 110–190 min | Defesas | 10 + 5 minutos por grupo |
| 190–200 min | Fechamento | O que levar do curso |

## Seções dos slides

1. O que a banca quer saber
2. Números com honestidade
3. Auditoria: os erros que vimos no curso
4. Documentar e defender
5. Mão no código
6. O que levar do curso

## Co-coding: os 7 exercícios do notebook

1. **Duplicatas** e gêmeos entre treino e teste.
2. **Unidades** dos dois lados da divisão, e a divisão por grupo.
3. **Linha de base**: prevalência, acurácia e Brier de não ter modelo.
4. **Bootstrap pareado**: o modelo novo é melhor mesmo?
5. **Limiar por custo**: o lucro de cada limiar.
6. **Calibração**: tabela de confiabilidade e escore de Brier.
7. **Model card** gerado a partir dos números calculados.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `vinho_tinto.csv` sem duplicatas, como exemplo; depois, os dados de cada grupo.
- `vogais_peterson_barney.csv`, para a verificação de unidades dos dois lados da divisão.

## Resultados de referência

- Bootstrap pareado: o XGBoost supera a logística em 92% das reamostras, por 0,01 de AUC [-0,005; +0,025].
- Cenário ilustrativo (R$ 30 / R$ 20): vender tudo como premium dá prejuízo de R$ 18 mil; o XGBoost no melhor limiar, R$ 1,4 mil.
- Calibração: a logística fica sobre a diagonal; o XGBoost diz 0,81 e acontecem 0,70.

## Correções em relação ao material anterior

- Aula nova: não havia material anterior. Os erros das aulas 1 a 7 viram a lista de verificação do projeto.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Como compilar

```bash
cd aulas/aula08/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula08.tex && xelatex aula08.tex
python ../../../ferramentas/gera_notebook_aula08.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
