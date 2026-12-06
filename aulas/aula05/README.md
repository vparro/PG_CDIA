# Aula 05 – Gradiente: o que é uma máquina aprender

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Você está numa montanha, no meio de um **nevoeiro**, e precisa chegar ao vale. Não enxerga nada. Só sente a **inclinação** do chão sob os pés. Qual é a sua estratégia? Que tamanho de passo você dá? E se o vale for estreito e comprido? E se houver mais de um vale?

Aprender é minimizar um custo. O custo da regressão logística sai da verossimilhança, o gradiente é derivado à mão e conferido por diferenças finitas, e a descida aparece nas curvas de nível do plano (w, b). Taxa de aprendizado, escala, mini-lotes e não convexidade. Na segunda parte, classes desbalanceadas: o que pesos e limiares fazem com as probabilidades.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula05.pdf`](slides/aula05.pdf) | fonte em [`slides/aula05.tex`](slides/aula05.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula05_aluno.ipynb`](notebooks/aula05_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula05/notebooks/aula05_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula05_professor.ipynb`](notebooks/aula05_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula05/notebooks/aula05_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula05.py`](../../ferramentas/gera_notebook_aula05.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Entender **aprender** como **minimizar uma função de custo**.
2. Derivar o custo da regressão logística a partir da **verossimilhança**.
3. Calcular o **gradiente** à mão, conferi-lo numericamente e **ver** a descida no plano $(w, b)$.
4. Entender o papel da **taxa de aprendizado**, da **escala** e dos **mini-lotes**.
5. Tratar **classes desbalanceadas** sabendo o que pesos e limiares fazem com as probabilidades.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | A montanha no nevoeiro |
| 10–55 min | Teoria 1 | Verossimilhança, custo, derivada, gradiente |
| 55–105 min | Co-coding 1 | Custo, gradiente e descida do zero no vinho |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Taxa, escala, mini-lotes, não convexidade, desbalanceamento |
| 150–190 min | Co-coding 2 | Vinhos bons são raros: pesos, limiar e calibração |
| 190–200 min | Fechamento | Marco 5: o que o modelo do grupo otimiza? |

## Seções dos slides

1. Aprender é minimizar
2. Na prática
3. Classes desbalanceadas
4. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **Sigmoide e entropia cruzada**, numericamente estáveis.
2. **Gradiente analítico**, conferido por diferenças finitas.
3. **Descida do gradiente** desenhada nas curvas de nível; três taxas de aprendizado.
4. **Padronização** com a média e o desvio do treino.
5. **Mini-lotes** e o custo por época.
6. **Regressão logística completa do zero**, conferida com o scikit-learn.
7. **Pesos e limiar**: revocação, calibração e o deslocamento do intercepto.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `vinho_tinto.csv`: 1599 vinhos (Cortez et al., 2009; CC BY 4.0). "Bom" = nota ≥ 7.

## Resultados de referência

- Limite de estabilidade da taxa: 2/λ_max = 10,3; razão entre autovalores 10 667 sem padronizar e 1 padronizado.
- Pesos de classe deslocam o intercepto em 1,75, perto de log(n0/n1) = 1,85; o limiar equivalente concorda em 98,2% das decisões.
- AUC praticamente igual com e sem pesos (0,912 e 0,913); os pesos estragam a calibração.

## Correções em relação ao material anterior

- `StandardScaler` ajustado antes da divisão treino/teste (vazamento).
- `KFold(n_splits=10, random_state=1)` sem `shuffle=True`, que é erro nas versões atuais do scikit-learn.
- A seção "Balanceamento dos dados" só contava as classes.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 5

- Qual **custo** o modelo do grupo minimiza? Ele reflete o custo do erro definido no marco 2?
- As classes são desbalanceadas? Comparem: modelo normal com limiar escolhido pelo custo vs.\ modelo com pesos.
- A decisão usa a **probabilidade** ou só a classe? Se usa a probabilidade, mostrem a curva de calibração.
- Toda transformação (padronização, imputação) ajustada **só no treino**, dentro de um `Pipeline`.

## Para casa

- Com dois atributos (álcool e sulfatos), o custo vive em 3 dimensões ($w_1, w_2, b$). Desenhe o corte $b$ fixo e a trajetória da descida.
- Implemente o **momento**: $\mathbf{v}_{k+1} = \beta \mathbf{v}_k + \nabla J$, $\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k - \eta\, \mathbf{v}_{k+1}$. Ele ajuda na calha do álcool em %?
- Corrija as probabilidades do modelo com pesos subtraindo $\log(n_0/n_1)$ do intercepto. A calibração volta?

## Como compilar

```bash
cd aulas/aula05/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula05.tex && xelatex aula05.tex
python ../../../ferramentas/gera_notebook_aula05.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
