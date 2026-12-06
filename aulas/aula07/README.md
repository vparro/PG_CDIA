# Aula 07 – Boosting: XGBoost e SHAP

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Uma árvore rasa erra. E se a próxima árvore estudasse **só os erros** da anterior? E, quando o modelo disser que um vinho é bom: **por quê**? Na Aula 4, muitas árvores votavam lado a lado. Hoje elas trabalham em fila.

Árvores em fila, cada uma aprendendo o erro das anteriores: boosting como descida de gradiente no espaço das funções. A matemática do XGBoost (gradiente, hessiana, peso da folha, ganho de um corte) é feita à mão com 8 vinhos, um slide por passo, e depois escrita do zero e conferida com a biblioteca. A comparação de modelos encontra 240 vinhos duplicados. Valores de Shapley à mão com 8 coalizões, e o SHAP para explicar as previsões.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula07.pdf`](slides/aula07.pdf) | fonte em [`slides/aula07.tex`](slides/aula07.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula07_aluno.ipynb`](notebooks/aula07_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula07/notebooks/aula07_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula07_professor.ipynb`](notebooks/aula07_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula07/notebooks/aula07_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula07.py`](../../ferramentas/gera_notebook_aula07.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Entender o **boosting** como descida de gradiente no espaço das funções (Aula 5).
2. Deduzir a matemática do **XGBoost**: gradiente, hessiana, peso da folha e ganho de um corte.
3. Escrever o XGBoost **do zero** e conferir com a biblioteca.
4. Comparar modelos com honestidade: **vazamento** por duplicatas, validação cruzada, parada antecipada.
5. Explicar previsões com **valores de Shapley** (SHAP), e saber o que eles não dizem.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | Árvores em fila |
| 10–55 min | Teoria 1 | Boosting, gradiente, hessiana, ganho |
| 55–105 min | Co-coding 1 | XGBoost do zero, conferido com a biblioteca |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Duplicatas, comparação honesta, Shapley e SHAP |
| 150–190 min | Co-coding 2 | Parada antecipada, Shapley, importâncias |
| 190–200 min | Fechamento | Marco 7: explicar o modelo |

## Seções dos slides

1. Do bagging ao boosting
2. A matemática do XGBoost
3. O XGBoost à mão: oito vinhos
4. Uma comparação honesta
5. Por que este vinho? SHAP
6. Erros e limites
7. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **Gradiente e hessiana** da log-loss, conferidos por diferenças finitas.
2. **Peso ótimo da folha** e o efeito de $\lambda$.
3. **Ganho de um corte**: o melhor corte de um atributo.
4. **XGBoost do zero**, conferido com a biblioteca.
5. **Duplicatas e parada antecipada**: quantas árvores?
6. **Shapley à mão** com 8 coalizões, conferido com o `shap`.
7. **Três importâncias**: ganho, SHAP e permutação.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `vinho_tinto.csv` sem duplicatas: 1359 vinhos, 184 bons (13,5%).

## Resultados de referência

- XGBoost do zero = biblioteca até 10⁻⁶ nas margens.
- Duplicatas: 23% do teste tem um gêmeo no treino. A floresta cai de AUC 0,918 para 0,876 sem duplicatas; a logística não muda (0,874 e 0,875).
- Sem duplicatas os modelos ficam dentro de um desvio-padrão; XGBoost com η = 0,03: 0,883.
- Shapley à mão (3 atributos): 3,00; 0,92; 1,06, iguais ao `shap`.

## Correções em relação ao material anterior

- O regularizador era escrito como soma das previsões, Σ f_k(x_i); o correto é Ω(f) = γT + ½λΣw².
- g e h sem índice de ponto, e a hessiana sem o quadrado no denominador.
- `StandardScaler` antes da divisão, e árvores não precisam de padronização.
- `KFold` com `random_state` sem `shuffle=True`.
- Modelos comparados por acurácia com 13,6% de positivos: o chute "todos ruins" acerta 88,75% no teste, e árvore, gradient boosting e XGBoost empatavam com ele.
- As 240 duplicatas do arquivo não eram tratadas.
- Importâncias por impureza (floresta) e por ganho (XGBoost) comparadas como se fossem a mesma medida.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 7

- Procurem **linhas duplicadas** e quase duplicadas nos dados do grupo. Elas cruzam a divisão treino/teste?
- Treinem um XGBoost com parada antecipada e comparem com o melhor modelo até agora, com validação cruzada e intervalo.
- Expliquem **três previsões** com SHAP: uma certa, uma errada e uma na dúvida. A explicação faz sentido para alguém do domínio?
- Preparem o slide "o que o modelo aprendeu" para a defesa da Aula 8.

## Para casa

1. Repita a comparação com o **vinho branco** (4898 vinhos). O XGBoost se separa da floresta quando há mais dados?
2. Troque a referência do SHAP (todos os vinhos, só os bons, só os ruins). O que muda na cascata do mesmo vinho?
3. Crie uma cópia do álcool com um pouco de ruído e treine de novo. Como o SHAP divide o crédito entre as duas cópias?
4. Teste `monotone_constraints` para obrigar o efeito do álcool a ser crescente. A AUC muda?

## Como compilar

```bash
cd aulas/aula07/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula07.tex && xelatex aula07.tex
python ../../../ferramentas/gera_notebook_aula07.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
