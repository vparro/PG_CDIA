# Aula 06 – Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

> Você recebe 1520 gravações de vozes, mas só pode medir a **altura** de cada uma. Ninguém diz quem falou. Você consegue descobrir **quantos grupos** de falantes existem? E a que grupo pertence cada gravação? Uma pista: na Aula 1, um dado escondia a ação. Aqui, um dado escondido escolhe quem fala.

Um dado escondido escolhe quem fala. A mistura de gaussianas é ajustada com o algoritmo EM, primeiro à mão com 8 vozes, um slide por passo, depois com 1520 gravações. K-means e GMM são comparados (círculos contra elipses). AIC e BIC escolhem o número de grupos. Gaussianas viram classificador das vogais, com separação por falante, e o PCA do zero leva aos dígitos escritos à mão e à maldição da dimensionalidade.

## Material

| | Arquivo | Abrir |
|---|---|---|
| Slides | [`slides/aula06.pdf`](slides/aula06.pdf) | fonte em [`slides/aula06.tex`](slides/aula06.tex), figuras em [`slides/figuras/`](slides/figuras/) |
| Notebook do aluno | [`notebooks/aula06_aluno.ipynb`](notebooks/aula06_aluno.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula06/notebooks/aula06_aluno.ipynb) |
| Notebook do professor | [`notebooks/aula06_professor.ipynb`](notebooks/aula06_professor.ipynb) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vparro/PG_CDIA/blob/main/aulas/aula06/notebooks/aula06_professor.ipynb) |
| Gerador dos notebooks | [`ferramentas/gera_notebook_aula06.py`](../../ferramentas/gera_notebook_aula06.py) | gera as duas versões de uma fonte única |

## Objetivos

1. Modelar dados como uma **mistura** de gaussianas com um grupo escondido.
2. Ajustar a mistura com o algoritmo **EM**, escrito do zero, e ver Bayes no passo E.
3. Escolher o número de grupos com **AIC** e **BIC**, e entender o que eles não dizem.
4. Usar gaussianas como **classificador gerativo**: da altura da voz aos dígitos escritos à mão.
5. Reduzir a **dimensão** com PCA, e ver por que isso é necessário.

## Roteiro dos 200 minutos

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | Quantos grupos de vozes? |
| 10–55 min | Teoria 1 | Mistura, verossimilhança, EM, AIC e BIC |
| 55–105 min | Co-coding 1 | EM do zero na altura da voz; vogais |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Classificador gerativo, dimensão, PCA |
| 150–190 min | Co-coding 2 | Dígitos: PCA do zero e GMM por classe |
| 190–200 min | Fechamento | Marco 6: grupos escondidos nos dados |

## Seções dos slides

1. Uma mistura escondida
2. O algoritmo EM
3. O EM à mão: oito vozes
4. Quantos grupos?
5. Gaussianas como classificador
6. Muitas dimensões
7. Mão no código

## Co-coding: os 7 exercícios do notebook

1. **Passo E**: responsabilidades pelo teorema de Bayes.
2. **Passo M**: pesos, médias e variâncias ponderadas.
3. **EM completo** na altura da voz, conferido com o scikit-learn.
4. **AIC e BIC** à mão, contando os parâmetros.
5. **Classificador gaussiano** das vogais, separando por falante.
6. **PCA do zero** com autovetores, conferido com o scikit-learn.
7. **Dígitos**: GMM por classe, dimensão vs.\ componentes, dígitos gerados.

Cada exercício tem uma lacuna na versão do aluno e um `assert` que confirma a resposta. A versão do professor traz as soluções e já está executada.

## Dados

- `vogais_peterson_barney.csv`: 1520 gravações de 76 falantes (Peterson e Barney, 1952; phonTools, BSD).
- `digitos_8x8.csv`: 1797 dígitos (Alpaydin e Kaynak, UCI; CC BY 4.0).

## Resultados de referência

- EM com 3 grupos: médias 129/216/260 Hz contra 131/223/264 reais. O BIC escolhe 2 grupos e o AIC, 4.
- K-means contra GMM: 52% contra 91% em grupos alongados; nas vogais reais, 97% contra 98%; com grupos sobrepostos o K-means vence.
- Vogais em falantes novos: 0,758 com F1 e F2; 0,887 com f0 a F3.
- Dígitos: 0,98 com 20 componentes do PCA e uma gaussiana por classe; 0,62 com 40 dimensões e 5 componentes.

## Correções em relação ao material anterior

- `plot_gmm` era chamada sem ter sido definida.
- `scaler.fit(X)` usava uma variável inexistente.
- K-means em dados padronizados e GMM em Hz eram comparados como se fossem a mesma coisa.
- `Ellipse(position, w, h, angle)` sem `angle=` quebra nas versões atuais do Matplotlib.
- Uma mistura de 5 componentes só com homens e as 10 vogais misturadas não correspondia a nenhuma pergunta.

O relatório completo está em [`docs/relatorio_correcoes.md`](../../docs/relatorio_correcoes.md).

## Projeto integrador: marco 6

- Há **grupos escondidos** nos dados do grupo (clientes, regiões, períodos)? Ajustem uma mistura e usem o BIC.
- Os grupos encontrados fazem sentido para alguém do domínio? Deem nomes a eles.
- Quantos atributos o modelo usa, e quantos exemplos há? Se a conta não fecha, PCA ou seleção de atributos.
- Separação treino/teste respeita as **unidades**? (Mesmo cliente, mesmo falante, mesmo paciente: sempre do mesmo lado.)

## Para casa

- Ajuste a mistura em $\log f_0$ em vez de $f_0$. O BIC muda de ideia?
- Use $f_0$ e $F_3$ juntos (2D) para separar mulheres e crianças. A mistura encontra 3 grupos agora?
- Troque a covariância completa por `covariance_type='diag'` nos dígitos com 40 dimensões. Quantos parâmetros são agora, e o que acontece com a acurácia?

## Como compilar

```bash
cd aulas/aula06/slides
python figuras/gera_figuras.py      # figuras no estilo escuro dos slides
xelatex aula06.tex && xelatex aula06.tex
python ../../../ferramentas/gera_notebook_aula06.py   # notebooks do aluno e do professor
```

[← Voltar ao início](../../README.md)
