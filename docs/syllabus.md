# Syllabus: Projetos em Ciência de Dados

| | |
|---|---|
| **Curso** | Especialização em Ciência de Dados e Inteligência Artificial (Instituto Mauá de Tecnologia) |
| **Disciplina** | Projetos em Ciência de Dados, Módulo I |
| **Carga horária** | 32 horas-aula: 8 encontros de 200 minutos |
| **Professor** | Prof. V.C.Parro |
| **Formato** | metade teoria, metade codificação conjunta (co-coding) entre professor e estudantes |
| **Material** | https://github.com/vparro/PG_CDIA |

## Ementa (do projeto pedagógico do curso)

> Esta disciplina apresenta a interseção entre a Análise Estatística de Dados, Mineração de Dados, Aprendizado de Máquina e Inteligência de Negócios. Esses conhecimentos serão utilizados para o entendimento do problema e levantamento de requisitos de análise de dados. Adicionalmente, serão aprendidos os principais algoritmos de Aprendizado de Máquina como XGBoost, Decision Tree e Random Forest. Desta forma, os alunos estarão aptos a realizar uma análise descritiva e diagnóstica utilizando as ferramentas de análise estatística e aplicar modelos de predição utilizando dados. O aluno deverá ser capaz de apresentar suas descobertas e insights de maneira convincente e visual, tendo em vista as características do negócio em estudo.

## Como a ementa é coberta

| Item da ementa | Onde |
|---|---|
| Entendimento do problema e levantamento de requisitos | Marcos 1 e 2 do projeto; Aula 2 (custo do erro, linha de base); Aula 8 (as cinco perguntas da defesa) |
| Análise estatística, descritiva e diagnóstica | Aula 1 (Bayes, intervalos), Aula 4 (bootstrap, faltantes), Aula 6 (misturas, AIC/BIC), Aula 7 (duplicatas) |
| Decision Tree | Aula 3 (entropia, ID3 do zero, ROC) |
| Random Forest | Aula 4 (bagging e floresta do zero, OOB, importância por permutação) |
| XGBoost | Aula 7 (matemática passo a passo, XGBoost do zero, SHAP) |
| Mineração de dados | Aula 6 (grupos escondidos, EM, PCA); auditoria de dados nas Aulas 4, 7 e 8 |
| Inteligência de negócios | métrica traduzida em lucro, limiar pelo custo do erro (Aulas 2, 3, 5 e 8) |
| Apresentar descobertas de maneira convincente e visual | Aula 8 (roteiro de oito slides, "um gráfico, uma mensagem", model card) e defesa do projeto |

## Objetivos de aprendizagem

Ao final da disciplina, o estudante será capaz de:

1. **Formular** um problema de dados como uma decisão de negócio, com quem decide, o custo de cada erro e uma linha de base.
2. **Raciocinar com probabilidade**: atualizar crenças com dados (Bayes) e expressar resultados com intervalos.
3. **Implementar do zero** e conferir com a biblioteca os algoritmos centrais: Naive Bayes, árvore de decisão (ID3), floresta aleatória, regressão logística por descida de gradiente, mistura gaussiana (EM), PCA e XGBoost.
4. **Avaliar** modelos de forma honesta: validação cruzada, linha de base, ROC e AUC, intervalos bootstrap, calibração, desbalanceamento.
5. **Auditar** dados e pipelines contra vazamento, duplicatas, faltantes disfarçados e unidades repetidas entre treino e teste.
6. **Interpretar** modelos com importância por permutação e valores de Shapley (SHAP).
7. **Comunicar** resultados para um decisor: métrica em valor de negócio, gráficos com uma mensagem, model card e defesa oral.

## Pré-requisitos

Python e pandas no nível de "Análise Estatística de Dados"; probabilidade e estatística básicas. As derivações usam cálculo de uma variável (derivada, regra da cadeia) e notação de somatório. Não é preciso saber álgebra linear além de produto de vetores; o PCA é apresentado com a matriz de covariância.

## Programação

| Aula | Tema | Pergunta de abertura | Algoritmos do zero | Dados | Marco do projeto |
|---|---|---|---|---|---|
| 1 | Pensamento probabilístico | Quantos lançamentos são precisos para três pessoas concordarem sobre um dado? | Bayes com priori Beta | Dados de Weldon (1894) | Grupo, problema, pergunta de negócio, priori |
| 2 | Naive Bayes, matriz de confusão e desbalanceamento | "predictable with no fun" é positiva ou negativa? | Naive Bayes multinomial | 20 mil avaliações B2W | Requisitos, custo do erro, linha de base |
| 3 | Entropia, árvores de decisão e ROC | Quantas perguntas de sim ou não para descobrir a face de um dado? | Entropia, ID3, melhor corte, ROC e AUC | Jogar tênis; câncer de mama de Wisconsin | Primeiro modelo: árvore rasa |
| 4 | Florestas, bootstrap e votação | Um especialista de 70% ou onze palpiteiros de 60%? | Condorcet, bootstrap, bagging, floresta com OOB | Diabetes Pima | Auditoria dos dados, floresta com intervalos |
| 5 | Gradiente: o que é uma máquina aprender | Como descer uma montanha no nevoeiro? | Regressão logística por descida de gradiente, mini-lotes | Vinho tinto | Custo minimizado, pesos e limiar, Pipeline |
| 6 | Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade | Quantos grupos de falantes há em 1520 vozes? | EM à mão e em código, classificador gaussiano, PCA | Vogais de Peterson e Barney; dígitos 8×8 | Grupos escondidos, dimensões, unidades na divisão |
| 7 | Boosting: XGBoost e SHAP | E se a próxima árvore estudasse só os erros da anterior? | XGBoost (gradiente, hessiana, peso, ganho), Shapley exato | Vinho tinto sem duplicatas | Duplicatas, XGBoost, três previsões explicadas |
| 8 | Apresentação e defesa: auditoria do projeto | AUC de 0,88. E daí? | Bootstrap pareado, lucro por limiar, calibração | Vinho tinto; dados dos grupos | Defesa |

O descritivo de cada aula está em [`descritivo_aulas.md`](descritivo_aulas.md) e no README de cada pasta `aulas/aulaNN/`.

## Metodologia

Cada encontro de 200 minutos segue o mesmo desenho:

| Bloco | Tempo | O que acontece |
|---|---|---|
| Abertura | 10 min | uma pergunta concreta, sem resposta, para os estudantes apostarem |
| Teoria 1 | ~45 min | conceito e equações, com exemplo pequeno resolvido à mão |
| Co-coding 1 | ~50 min | professor e estudantes escrevem o algoritmo do zero no notebook |
| Intervalo | 10 min | |
| Teoria 2 | ~35 min | o que muda com dados reais: escala, validação, armadilhas |
| Co-coding 2 | ~40 min | dados reais, comparação com a biblioteca e com a linha de base |
| Fechamento | 10 min | marco do projeto integrador e tarefa para casa |

**Notebooks em duas versões.** A versão do aluno tem lacunas; cada lacuna é seguida de um `assert` que confirma a resposta, de modo que o estudante sabe na hora se acertou. A versão do professor traz as soluções e é executada automaticamente no GitHub a cada alteração e uma vez por mês.

**Algoritmo do zero antes da biblioteca.** Cada algoritmo é escrito em poucas linhas, com as equações ao lado do código, e depois conferido com a biblioteca (scikit-learn, xgboost, shap). O objetivo não é substituir a biblioteca, e sim saber o que ela faz e reconhecer quando o resultado está errado.

**Erros como conteúdo.** Cada aula tem um slide com erros do material anterior da disciplina. Os erros mais caros (vazamento, ausência de linha de base, duplicatas) são reproduzidos em exercícios e viram, na Aula 8, uma lista de verificação aplicada ao projeto de cada grupo.

**Uso de IA generativa.** Assistentes de código são permitidos. A disciplina parte do princípio de que eles tornam mais fácil escrever código que roda e produz um número errado; por isso a ênfase em verificação (`assert`, linha de base, auditoria) e na defesa oral, em que todo integrante deve explicar qualquer parte do trabalho.

## Projeto integrador

Os grupos (tamanho definido pelo professor) escolhem um problema com dados públicos ou de um demandante real. A cada aula há um marco:

1. Pergunta de negócio em uma frase, quem decide e qual decisão muda; priori do grupo.
2. Documento de requisitos, custo de cada tipo de erro, linha de base nos dados do grupo.
3. Primeiro modelo (árvore rasa), profundidade por validação cruzada, ROC e limiar pelo custo.
4. Auditoria dos dados (faltantes disfarçados, duplicatas, unidades, datas); floresta com intervalo bootstrap; importância por permutação.
5. Custo minimizado pelo modelo; pesos de classe contra limiar; calibração; transformações dentro de um `Pipeline`.
6. Grupos escondidos (mistura e BIC); número de atributos contra número de exemplos; separação treino/teste por unidade.
7. Duplicatas que cruzam a divisão; XGBoost com parada antecipada; três previsões explicadas com SHAP.
8. Defesa: 10 minutos de apresentação, 5 de perguntas; entrega do repositório, dos slides em PDF e do model card.

## Avaliação

A nota da disciplina é a nota do projeto integrador, atribuída na defesa da Aula 8 pelos critérios abaixo.

| Critério | Peso | O que a banca procura |
|---|---|---|
| Pergunta e decisão | 15% | problema claro, decisão e valor definidos |
| Dados e qualidade | 20% | origem citada, limpeza justificada, sem vazamento |
| Modelagem e validação | 25% | linha de base, validação adequada, intervalos |
| Interpretação | 15% | o que o modelo aprendeu, em linguagem do negócio |
| Comunicação | 15% | oito slides, uma mensagem por slide, tempo respeitado |
| Reprodutibilidade | 10% | repositório organizado, notebook roda do início ao fim |

Os outros grupos fazem uma pergunta cada a quem apresenta, e a melhor pergunta também conta. Sugestão: os notebooks semanais não recebem nota; os `assert` dão o retorno imediato e servem de preparação para o projeto. Frequência mínima e nota mínima seguem o regulamento do curso.

## Ferramentas

Python 3.11 ou superior, Jupyter ou Google Colab, numpy, pandas, matplotlib, scikit-learn, scipy, xgboost e shap (ver `requirements.txt`). Os notebooks abrem no Colab sem instalação e leem os dados deste repositório.

## Bibliografia

**Básica**

- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2.ª ed. Springer, 2009. Disponível gratuitamente.
- C. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006.
- A. Downey. *Think Bayes*, 2.ª ed. O'Reilly, 2021. Disponível gratuitamente.
- C. Molnar. *Interpretable Machine Learning*, 2.ª ed., 2022. Disponível gratuitamente.

**Complementar**

- R. McElreath. *Statistical Rethinking*, 2.ª ed. CRC Press, 2020.
- T. Mitchell. *Machine Learning*. McGraw-Hill, 1997.
- D. Jurafsky, J. H. Martin. *Speech and Language Processing*, 3.ª ed. (rascunho), cap. 4.
- J. VanderPlas. *Python Data Science Handbook*. O'Reilly, 2016.
- C. N. Knaflic. *Storytelling with Data*. Wiley, 2015.
- C. O. Wilke. *Fundamentals of Data Visualization*. O'Reilly, 2019.

**Artigos discutidos em aula**

- C. E. Shannon. A mathematical theory of communication. *Bell System Technical Journal*, 27, 1948.
- J. R. Quinlan. Induction of decision trees. *Machine Learning*, 1(1), 1986.
- B. Efron. Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1979.
- L. Breiman. Bagging predictors. *Machine Learning*, 24, 1996; Random forests. *Machine Learning*, 45, 2001.
- A. Dempster, N. Laird, D. Rubin. Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39(1), 1977.
- J. Friedman. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 2001.
- T. Chen, C. Guestrin. XGBoost: a scalable tree boosting system. *KDD*, 2016.
- S. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *NeurIPS*, 2017.
- T. Fawcett. An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 2006.
- H. He, E. Garcia. Learning from imbalanced data. *IEEE TKDE*, 21(9), 2009.
- R. van den Goorbergh et al. The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9), 2022.
- M. Mitchell et al. Model cards for model reporting. *FAccT*, 2019.
- S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 2023.

As referências de cada aula estão no último slide da aula.
