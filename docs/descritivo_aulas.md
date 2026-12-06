# Descritivo aula a aula

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

Oito encontros de 200 minutos, cada um com metade de teoria e metade de codificação conjunta. Este documento é gerado a partir dos slides por `ferramentas/gera_readmes.py`; o detalhe de cada aula está no README da pasta.

| Aula | Tema |
|---|---|
| [01](#aula-01) | Pensamento probabilístico |
| [02](#aula-02) | Naive Bayes, matriz de confusão e desbalanceamento |
| [03](#aula-03) | Entropia, árvores de decisão e ROC |
| [04](#aula-04) | Florestas, bootstrap e votação |
| [05](#aula-05) | Gradiente: o que é uma máquina aprender |
| [06](#aula-06) | Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade |
| [07](#aula-07) | Boosting: XGBoost e SHAP |
| [08](#aula-08) | Apresentação e defesa: auditoria do projeto |

---

## Aula 01

### Pensamento probabilístico

**Pergunta de abertura.** Um dado é honesto? Três pessoas acreditam em coisas diferentes. Quantos lançamentos são precisos para elas concordarem? E se uma delas se recusar a mudar de ideia?

**Descrição.** Probabilidade como grau de crença. Do teorema de Bayes no exame de mamografia ao problema do dado honesto: três pessoas com crenças diferentes (prioris Beta) atualizam suas opiniões lançamento a lançamento e convergem. A regra de Cromwell mostra por que uma crença fechada nunca aprende. Os dados reais são os 26 306 lançamentos de Weldon (1894), e uma ação artificial é modelada como um dado que se lança a cada dia.

**Objetivos.**

1. Ler probabilidade como **grau de crença**, e não só como frequência.
2. Nomear e calcular **priori**, **verossimilhança**, **evidência** e **posteriori**.
3. **Atualizar** uma crença com dados, à mão e em código.
4. Entender por que crenças diferentes **convergem** e quando **não** convergem.
5. Medir a **incerteza** que sobra depois dos dados.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | A questão do dado e o projeto integrador |
| 10–55 min | Teoria 1 | Probabilidade, condicional e Bayes |
| 55–105 min | Co-coding 1 | Mamografia e o dado honesto, do zero |
| 105–115 min | Intervalo |  |
| 115–160 min | Teoria 2 | Conjugação, convergência e Cromwell |
| 160–190 min | Co-coding 2 | Weldon (1894) e uma ação como um dado |
| 190–200 min | Fechamento | Marco 1 do projeto integrador |

**Conteúdos.** Probabilidade; Teorema de Bayes; O problema do dado honesto; Dados reais; Uma ação como um dado; Mão no código.

**Atividade prática (notebook).**

1. **Mamografia**: Bayes à mão e por simulação de 1 milhão de pacientes.
2. **Disjuntos e independentes**: verificação por enumeração do dado.
3. **Beta do zero**: densidade com `math.lgamma`, comparada com o SciPy.
4. **Atualização**: as três crenças, lançamento a lançamento, com animação.
5. **Grade**: atualização numérica para qualquer priori, inclusive a fechada.
6. **Weldon**: posteriori, intervalo de 95% e $P(\theta > 1/3)$.
7. **Ação como dado**: faces, Dirichlet, matriz de transição e os limites do modelo. Cada lacuna tem um `assert` que confirma a resposta. A IA pode ajudar com gráficos e pandas; o núcleo do algoritmo deve ser explicado em voz alta.

**Dados.** `weldon_dados.csv`: 26 306 lançamentos de 12 dados (Pearson, 1900; Labby, 2009).

**Projeto integrador, marco 1.**

- Formar os grupos.
- Escolher o problema e os dados (públicos ou de um demandante real).
- Escrever a **pergunta de negócio** em uma frase.
- Dizer **quem decide** e **qual decisão** muda com a resposta.
- Registrar a priori do grupo: o que vocês esperam encontrar, e com que confiança.

**Para casa.**

- **Monty Hall com Bayes**: três portas, um carro. Você escolhe a porta 1 e o apresentador, que sabe onde está o carro, abre a porta 3. Calcule $P(\text{carro na 2} \mid \text{abriu a 3})$.
- Refaça o cálculo supondo que o apresentador **não** sabe onde está o carro e abriu a porta 3 por sorte. O que muda e por quê?
- Mamografia: qual seria a posteriori com prevalência de 10%?
- **Uma ação real**: baixe 10 anos de uma ação ou do Ibovespa (por exemplo, com `yfinance`), guarde o CSV com a data da coleta e repita a análise. O dado dela é honesto? Tem memória?

**Referências.**

- A. Downey. *Think Bayes*, 2.ª ed. O'Reilly, 2021. `allendowney.github.io/ThinkBayes2`
- R. McElreath. *Statistical Rethinking*, 2.ª ed. CRC Press, 2020.
- D. Sivia, J. Skilling. *Data Analysis: A Bayesian Tutorial*. Oxford, 2006.
- K. Pearson. On the criterion that a given system of deviations... *Philosophical Magazine*, 50:157–175, 1900.
- J. Labby. Weldon's dice, automated. *Chance*, 22(4):6–13, 2009.
- D. Lindley. *Making Decisions*, 2.ª ed. Wiley, 1985 (regra de Cromwell).

Material: [slides](../aulas/aula01/slides/aula01.pdf) · [notebook do aluno](../aulas/aula01/notebooks/aula01_aluno.ipynb) · [notebook do professor](../aulas/aula01/notebooks/aula01_professor.ipynb) · [README](../aulas/aula01/README.md)

---

## Aula 02

### Naive Bayes, matriz de confusão e desbalanceamento

**Pergunta de abertura.** "predictable with no fun" Esta frase transmite uma sensação positiva ou negativa? E como ensinar uma máquina a responder, a partir de exemplos?

**Descrição.** O teorema de Bayes vira classificador. A hipótese ingênua, os logaritmos e a suavização de Laplace são feitos à mão na frase de Jurafsky e depois em código, em 20 mil avaliações de produtos em português. A avaliação começa pela linha de base: um classificador com 97% de acurácia que não encontra as reclamações.

**Objetivos.**

1. Transformar o teorema de Bayes em um **classificador**.
2. Entender a hipótese **ingênua** e por que ela funciona mesmo sendo falsa.
3. Implementar o Naive Bayes **do zero**: contagens, logaritmos e suavização de Laplace.
4. Avaliar com **matriz de confusão**, precisão, revocação e F1.
5. Desconfiar da **acurácia**: linha de base e dados desbalanceados.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | A frase de Jurafsky e os grupos do projeto |
| 10–55 min | Teoria 1 | Bayes como classificador, hipótese ingênua, Laplace |
| 55–105 min | Co-coding 1 | Naive Bayes do zero em avaliações de produtos |
| 105–115 min | Intervalo |  |
| 115–160 min | Teoria 2 | Matriz de confusão, métricas e linha de base |
| 160–190 min | Co-coding 2 | Caça ao erro: 97% de acurácia que não valem nada |
| 190–200 min | Fechamento | Marco 2: requisitos, custo do erro e linha de base |

**Conteúdos.** Bayes vira classificador; Dados reais: avaliações de produtos; Avaliando um classificador; Mão no código.

**Atividade prática (notebook).**

1. **A frase de Jurafsky**: contagens, Laplace e posteriori à mão.
2. **Tokenização**: do texto ao saco de palavras.
3. **Naive Bayes do zero**: treino por contagem e predição em logaritmos.
4. **Conferência**: o mesmo resultado com `MultinomialNB` do scikit-learn.
5. **Matriz de confusão e métricas** calculadas à mão.
6. **Linha de base** e comparação com a regressão logística.
7. **Caça ao erro**: 3% de negativas, limiar e revocação.

**Dados.** `b2w_avaliacoes_amostra.csv.gz`: 20 000 avaliações da B2W-Reviews01 (Real et al., 2019; CC BY-NC-SA 4.0).

**Projeto integrador, marco 2.**

- **Documento de requisitos**: decisão, quem decide e métrica de sucesso.
- **Custo do erro**: o que custa um falso positivo? E um falso negativo?
- **Linha de base** calculada nos dados do grupo, antes de qualquer modelo.
- As classes do problema são desbalanceadas? Qual métrica vocês vão usar?

**Para casa.**

- Use **bigramas** (pares de palavras) além das palavras isoladas. "não gostei" passa a ser um atributo. O desempenho melhora?
- Troque o rótulo pela coluna `recommend_to_a_friend`. As avaliações de 3 estrelas podem entrar agora?
- Escreva três avaliações que enganem o seu modelo. O que elas têm em comum?

**Referências.**

- D. Jurafsky, J. H. Martin. *Speech and Language Processing*, 3.ª ed. (rascunho), cap. 4. `web.stanford.edu/~jurafsky/slp3`
- L. Real, M. Oshiro, A. Mafra. B2W-Reviews01: an open product reviews corpus. *S~*, 2019. `github.com/americanas-tech/b2w-reviews01`
- A. Ng, M. Jordan. On discriminative vs. generative classifiers. *NeurIPS*, 2001.
- H. He, E. Garcia. Learning from imbalanced data. *IEEE TKDE*, 21(9), 2009.

Material: [slides](../aulas/aula02/slides/aula02.pdf) · [notebook do aluno](../aulas/aula02/notebooks/aula02_aluno.ipynb) · [notebook do professor](../aulas/aula02/notebooks/aula02_professor.ipynb) · [README](../aulas/aula02/README.md)

---

## Aula 03

### Entropia, árvores de decisão e ROC

**Pergunta de abertura.** Eu lancei um dado honesto e escondi o resultado. Quantas perguntas de sim ou não você precisa fazer, **em média**, para descobrir a face? E se o dado fosse viciado? E se, em vez de um dado, fosse um diagnóstico?

**Descrição.** Quantas perguntas de sim ou não são precisas para descobrir a face de um dado? Daí vêm informação, entropia e a árvore de decisão como sequência de perguntas. O ID3 é escrito do zero no clássico "jogar tênis" de Quinlan; a busca de cortes contínuos, a profundidade por validação cruzada e a curva ROC à mão usam o câncer de mama de Wisconsin.

**Objetivos.**

1. Medir **incerteza** em bits: informação e entropia, a base da teoria da informação.
2. Construir uma **árvore de decisão** escolhendo a pergunta de maior ganho de informação.
3. Implementar o ID3 e a busca de cortes **do zero**.
4. Entender o **sobreajuste** e escolher a profundidade com validação cruzada.
5. Construir a **curva ROC** à mão e interpretar a AUC como uma probabilidade.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | O jogo das perguntas com o dado |
| 10–55 min | Teoria 1 | Informação, entropia, ganho de informação, ID3 |
| 55–105 min | Co-coding 1 | Entropia, ganho e ID3 do zero no "jogar tênis" |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Cortes contínuos, sobreajuste, validação cruzada, ROC |
| 150–190 min | Co-coding 2 | Câncer de mama: profundidade, ROC e AUC à mão |
| 190–200 min | Fechamento | Marco 3: o primeiro modelo do grupo |

**Conteúdos.** Entropia; Árvores de decisão; Profundidade e sobreajuste; A curva ROC; Mão no código.

**Atividade prática (notebook).**

1. **Entropia** com a convenção $0 \log 0 = 0$, conferida no dado honesto e no dado da ação.
2. **Ganho de informação** no "jogar tênis", conferido com a conta do slide.
3. **ID3 do zero**: a árvore recursiva como dicionário.
4. **Melhor corte** em um atributo contínuo.
5. **Profundidade** por validação cruzada no câncer de mama.
6. **Curva ROC à mão** e AUC pela área e pelos pares.
7. **Limiar pelo custo**, escolhido na validação.

**Dados.** `jogar_tenis.csv`: 14 dias (Quinlan, 1986). `bcw.csv`: 569 biópsias, 30 atributos (Wolberg et al., UCI; CC BY 4.0).

**Projeto integrador, marco 3.**

- O **primeiro modelo** do grupo: uma árvore rasa, que dá para desenhar e explicar.
- Profundidade escolhida por **validação cruzada**; teste separado desde o início.
- Comparação com a **linha de base** do marco 2.
- Se o problema for de classificação: curva ROC e o **limiar** escolhido pelo custo do erro.
- Uma frase para o decisor: quais perguntas a árvore faz, e quais dados elas usam?

**Para casa.**

- Calcule o ganho de informação de `Dia` (D1, D2, ...) no "jogar tênis". Ele é o maior de todos. Por que essa pergunta é inútil? (Leia sobre a *razão de ganho* do C4.5.)
- Refaça a árvore do câncer de mama com `criterion='gini'`. As perguntas mudam?
- Construa a curva ROC do Naive Bayes da Aula 2 nas avaliações da B2W. Qual a AUC?

**Referências.**

- C. E. Shannon. A mathematical theory of communication. *Bell System Technical Journal*, 27, 1948.
- J. R. Quinlan. Induction of decision trees. *Machine Learning*, 1(1):81–106, 1986.
- T. Mitchell. *Machine Learning*. McGraw-Hill, 1997, cap. 3.
- W. Street, W. Wolberg, O. Mangasarian. Nuclear feature extraction for breast tumor diagnosis. *SPIE*, 1993.
- T. Fawcett. An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 2006.
- M. Tribus, E. C. McIrvine. Energy and information. *Scientific American*, 225(3), 1971.
- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2.ª ed., cap. 9.2.

Material: [slides](../aulas/aula03/slides/aula03.pdf) · [notebook do aluno](../aulas/aula03/notebooks/aula03_aluno.ipynb) · [notebook do professor](../aulas/aula03/notebooks/aula03_professor.ipynb) · [README](../aulas/aula03/README.md)

---

## Aula 04

### Florestas, bootstrap e votação

**Pergunta de abertura.** Você precisa de um diagnóstico. Quem você consulta? **Um especialista** que acerta **70%** das vezes, ou **11 palpiteiros** que acertam **60%** cada um, e você fica com a maioria? Faça a sua aposta. E o que precisaria ser verdade sobre os 11 para a sua aposta valer?

**Descrição.** Um especialista que acerta 70% ou onze palpiteiros que acertam 60%? O teorema do júri de Condorcet, o boi de Galton e o que acontece quando os votantes não são independentes. O bootstrap cria diversidade (bagging, floresta aleatória com OOB, ambos do zero) e mede a incerteza das métricas. Dados reais de diabetes, com zeros que são dados faltantes.

**Objetivos.**

1. Modelar a **votação** como um problema de probabilidade: o teorema do júri de Condorcet.
2. Entender por que a **independência** entre votantes é o que faz a multidão acertar.
3. Usar o **bootstrap** para criar diversidade e para medir a incerteza das métricas.
4. Construir **bagging** e **floresta aleatória** do zero, com estimativa *out-of-bag*.
5. Ler a **importância** dos atributos sem cair em armadilhas.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | Especialista ou multidão? O boi de Galton |
| 10–55 min | Teoria 1 | Condorcet, correlação, tipos de votação, bootstrap |
| 55–105 min | Co-coding 1 | Votação simulada e bootstrap do zero |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Bagging, floresta aleatória, OOB, importância |
| 150–190 min | Co-coding 2 | Diabetes: dados faltantes, floresta do zero, incerteza |
| 190–200 min | Fechamento | Marco 4: qualidade dos dados e o modelo do grupo |

**Conteúdos.** A sabedoria das multidões; Formas de votar; Bootstrap; Dados reais: diabetes; Bagging e floresta aleatória; Mão no código.

**Atividade prática (notebook).**

1. **Condorcet**: a fórmula binomial, conferida por simulação.
2. **Votantes correlacionados**: até onde a multidão ajuda?
3. **Maioria, ponderada e média**: e o erro da divisão inteira.
4. **Bootstrap do zero**: a fração de distintos e o intervalo da acurácia.
5. **Zeros que são faltantes**: imputação só com o treino.
6. **Floresta do zero**: reamostragem, sorteio de atributos, votação e OOB.
7. **Importância por permutação**, com uma coluna de ruído.

**Dados.** `diabetes_pima.csv`: 768 mulheres Pima (Smith et al., 1988).

**Projeto integrador, marco 4.**

- **Auditoria dos dados**: faltantes disfarçados (zeros, "-1", "999"), duplicatas, unidades, datas impossíveis.
- Uma floresta comparada à árvore do marco 3 e à linha de base, com **intervalo bootstrap** para cada métrica.
- Importância por **permutação**: os atributos mais importantes fazem sentido para o especialista do domínio?
- A população dos dados é a mesma em que o modelo vai ser usado?

**Para casa.**

- Repita a análise de Condorcet com votantes de qualidade diferente (0,9; 0,6; 0,6; 0,6; 0,6). A maioria simples ainda é a melhor regra? Que pesos você daria?
- Treine a floresta **sem** tratar os zeros e compare com a versão tratada. A diferença está dentro do intervalo bootstrap?
- Varie `max_features` de 1 a 8 e registre a acurácia OOB e a correlação média entre as árvores.

**Referências.**

- F. Galton. Vox populi. *Nature*, 75:450–451, 1907.
- B. Efron. Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1979.
- L. Breiman. Bagging predictors. *Machine Learning*, 24:123–140, 1996.
- L. Breiman. Random forests. *Machine Learning*, 45:5–32, 2001.
- C. Strobl et al. Bias in random forest variable importance measures. *BMC Bioinformatics*, 8:25, 2007.
- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2.ª ed., cap. 8.7 e 15.
- J. W. Smith et al. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *SCAMC*, 1988.

Material: [slides](../aulas/aula04/slides/aula04.pdf) · [notebook do aluno](../aulas/aula04/notebooks/aula04_aluno.ipynb) · [notebook do professor](../aulas/aula04/notebooks/aula04_professor.ipynb) · [README](../aulas/aula04/README.md)

---

## Aula 05

### Gradiente: o que é uma máquina aprender

**Pergunta de abertura.** Você está numa montanha, no meio de um **nevoeiro**, e precisa chegar ao vale. Não enxerga nada. Só sente a **inclinação** do chão sob os pés. Qual é a sua estratégia? Que tamanho de passo você dá? E se o vale for estreito e comprido? E se houver mais de um vale?

**Descrição.** Aprender é minimizar um custo. O custo da regressão logística sai da verossimilhança, o gradiente é derivado à mão e conferido por diferenças finitas, e a descida aparece nas curvas de nível do plano (w, b). Taxa de aprendizado, escala, mini-lotes e não convexidade. Na segunda parte, classes desbalanceadas: o que pesos e limiares fazem com as probabilidades.

**Objetivos.**

1. Entender **aprender** como **minimizar uma função de custo**.
2. Derivar o custo da regressão logística a partir da **verossimilhança**.
3. Calcular o **gradiente** à mão, conferi-lo numericamente e **ver** a descida no plano $(w, b)$.
4. Entender o papel da **taxa de aprendizado**, da **escala** e dos **mini-lotes**.
5. Tratar **classes desbalanceadas** sabendo o que pesos e limiares fazem com as probabilidades.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | A montanha no nevoeiro |
| 10–55 min | Teoria 1 | Verossimilhança, custo, derivada, gradiente |
| 55–105 min | Co-coding 1 | Custo, gradiente e descida do zero no vinho |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Taxa, escala, mini-lotes, não convexidade, desbalanceamento |
| 150–190 min | Co-coding 2 | Vinhos bons são raros: pesos, limiar e calibração |
| 190–200 min | Fechamento | Marco 5: o que o modelo do grupo otimiza? |

**Conteúdos.** Aprender é minimizar; Na prática; Classes desbalanceadas; Mão no código.

**Atividade prática (notebook).**

1. **Sigmoide e entropia cruzada**, numericamente estáveis.
2. **Gradiente analítico**, conferido por diferenças finitas.
3. **Descida do gradiente** desenhada nas curvas de nível; três taxas de aprendizado.
4. **Padronização** com a média e o desvio do treino.
5. **Mini-lotes** e o custo por época.
6. **Regressão logística completa do zero**, conferida com o scikit-learn.
7. **Pesos e limiar**: revocação, calibração e o deslocamento do intercepto.

**Dados.** `vinho_tinto.csv`: 1599 vinhos (Cortez et al., 2009; CC BY 4.0). "Bom" = nota ≥ 7.

**Projeto integrador, marco 5.**

- Qual **custo** o modelo do grupo minimiza? Ele reflete o custo do erro definido no marco 2?
- As classes são desbalanceadas? Comparem: modelo normal com limiar escolhido pelo custo vs.\ modelo com pesos.
- A decisão usa a **probabilidade** ou só a classe? Se usa a probabilidade, mostrem a curva de calibração.
- Toda transformação (padronização, imputação) ajustada **só no treino**, dentro de um `Pipeline`.

**Para casa.**

- Com dois atributos (álcool e sulfatos), o custo vive em 3 dimensões ($w_1, w_2, b$). Desenhe o corte $b$ fixo e a trajetória da descida.
- Implemente o **momento**: $\mathbf{v}_{k+1} = \beta \mathbf{v}_k + \nabla J$, $\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k - \eta\, \mathbf{v}_{k+1}$. Ele ajuda na calha do álcool em %?
- Corrija as probabilidades do modelo com pesos subtraindo $\log(n_0/n_1)$ do intercepto. A calibração volta?

**Referências.**

- P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4), 2009.
- A. Cauchy. Méthode générale pour la résolution des systèmes d'équations simultanées. *Comptes Rendus*, 25, 1847.
- L. Bottou, F. Curtis, J. Nocedal. Optimization methods for large-scale machine learning. *SIAM Review*, 60(2), 2018.
- R. van den Goorbergh et al. The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9), 2022.
- C. Elkan. The foundations of cost-sensitive learning. *IJCAI*, 2001.
- T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2.ª ed., cap. 4.4.

Material: [slides](../aulas/aula05/slides/aula05.pdf) · [notebook do aluno](../aulas/aula05/notebooks/aula05_aluno.ipynb) · [notebook do professor](../aulas/aula05/notebooks/aula05_professor.ipynb) · [README](../aulas/aula05/README.md)

---

## Aula 06

### Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade

**Pergunta de abertura.** Você recebe 1520 gravações de vozes, mas só pode medir a **altura** de cada uma. Ninguém diz quem falou. Você consegue descobrir **quantos grupos** de falantes existem? E a que grupo pertence cada gravação? Uma pista: na Aula 1, um dado escondia a ação. Aqui, um dado escondido escolhe quem fala.

**Descrição.** Um dado escondido escolhe quem fala. A mistura de gaussianas é ajustada com o algoritmo EM, primeiro à mão com 8 vozes, um slide por passo, depois com 1520 gravações. K-means e GMM são comparados (círculos contra elipses). AIC e BIC escolhem o número de grupos. Gaussianas viram classificador das vogais, com separação por falante, e o PCA do zero leva aos dígitos escritos à mão e à maldição da dimensionalidade.

**Objetivos.**

1. Modelar dados como uma **mistura** de gaussianas com um grupo escondido.
2. Ajustar a mistura com o algoritmo **EM**, escrito do zero, e ver Bayes no passo E.
3. Escolher o número de grupos com **AIC** e **BIC**, e entender o que eles não dizem.
4. Usar gaussianas como **classificador gerativo**: da altura da voz aos dígitos escritos à mão.
5. Reduzir a **dimensão** com PCA, e ver por que isso é necessário.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | Quantos grupos de vozes? |
| 10–55 min | Teoria 1 | Mistura, verossimilhança, EM, AIC e BIC |
| 55–105 min | Co-coding 1 | EM do zero na altura da voz; vogais |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Classificador gerativo, dimensão, PCA |
| 150–190 min | Co-coding 2 | Dígitos: PCA do zero e GMM por classe |
| 190–200 min | Fechamento | Marco 6: grupos escondidos nos dados |

**Conteúdos.** Uma mistura escondida; O algoritmo EM; O EM à mão: oito vozes; Quantos grupos?; Gaussianas como classificador; Muitas dimensões; Mão no código.

**Atividade prática (notebook).**

1. **Passo E**: responsabilidades pelo teorema de Bayes.
2. **Passo M**: pesos, médias e variâncias ponderadas.
3. **EM completo** na altura da voz, conferido com o scikit-learn.
4. **AIC e BIC** à mão, contando os parâmetros.
5. **Classificador gaussiano** das vogais, separando por falante.
6. **PCA do zero** com autovetores, conferido com o scikit-learn.
7. **Dígitos**: GMM por classe, dimensão vs.\ componentes, dígitos gerados.

**Dados.** `vogais_peterson_barney.csv`: 1520 gravações de 76 falantes (Peterson e Barney, 1952; phonTools, BSD). `digitos_8x8.csv`: 1797 dígitos (Alpaydin e Kaynak, UCI; CC BY 4.0).

**Projeto integrador, marco 6.**

- Há **grupos escondidos** nos dados do grupo (clientes, regiões, períodos)? Ajustem uma mistura e usem o BIC.
- Os grupos encontrados fazem sentido para alguém do domínio? Deem nomes a eles.
- Quantos atributos o modelo usa, e quantos exemplos há? Se a conta não fecha, PCA ou seleção de atributos.
- Separação treino/teste respeita as **unidades**? (Mesmo cliente, mesmo falante, mesmo paciente: sempre do mesmo lado.)

**Para casa.**

- Ajuste a mistura em $\log f_0$ em vez de $f_0$. O BIC muda de ideia?
- Use $f_0$ e $F_3$ juntos (2D) para separar mulheres e crianças. A mistura encontra 3 grupos agora?
- Troque a covariância completa por `covariance_type='diag'` nos dígitos com 40 dimensões. Quantos parâmetros são agora, e o que acontece com a acurácia?

**Referências.**

- G. E. Peterson, H. L. Barney. Control methods used in a study of the vowels. *JASA*, 24(2), 1952.
- A. Dempster, N. Laird, D. Rubin. Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39(1), 1977.
- H. Akaike. A new look at the statistical model identification. *IEEE Trans. Automatic Control*, 19(6), 1974.
- G. Schwarz. Estimating the dimension of a model. *Annals of Statistics*, 6(2), 1978.
- K. Pearson. On lines and planes of closest fit to systems of points in space. *Phil. Mag.*, 2(11), 1901.
- C. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006, cap. 9 e 12.
- J. VanderPlas. *Python Data Science Handbook*, cap. 5 ("In Depth: Gaussian Mixture Models").

Material: [slides](../aulas/aula06/slides/aula06.pdf) · [notebook do aluno](../aulas/aula06/notebooks/aula06_aluno.ipynb) · [notebook do professor](../aulas/aula06/notebooks/aula06_professor.ipynb) · [README](../aulas/aula06/README.md)

---

## Aula 07

### Boosting: XGBoost e SHAP

**Pergunta de abertura.** Uma árvore rasa erra. E se a próxima árvore estudasse **só os erros** da anterior? E, quando o modelo disser que um vinho é bom: **por quê**? Na Aula 4, muitas árvores votavam lado a lado. Hoje elas trabalham em fila.

**Descrição.** Árvores em fila, cada uma aprendendo o erro das anteriores: boosting como descida de gradiente no espaço das funções. A matemática do XGBoost (gradiente, hessiana, peso da folha, ganho de um corte) é feita à mão com 8 vinhos, um slide por passo, e depois escrita do zero e conferida com a biblioteca. A comparação de modelos encontra 240 vinhos duplicados. Valores de Shapley à mão com 8 coalizões, e o SHAP para explicar as previsões.

**Objetivos.**

1. Entender o **boosting** como descida de gradiente no espaço das funções (Aula 5).
2. Deduzir a matemática do **XGBoost**: gradiente, hessiana, peso da folha e ganho de um corte.
3. Escrever o XGBoost **do zero** e conferir com a biblioteca.
4. Comparar modelos com honestidade: **vazamento** por duplicatas, validação cruzada, parada antecipada.
5. Explicar previsões com **valores de Shapley** (SHAP), e saber o que eles não dizem.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | Árvores em fila |
| 10–55 min | Teoria 1 | Boosting, gradiente, hessiana, ganho |
| 55–105 min | Co-coding 1 | XGBoost do zero, conferido com a biblioteca |
| 105–115 min | Intervalo |  |
| 115–150 min | Teoria 2 | Duplicatas, comparação honesta, Shapley e SHAP |
| 150–190 min | Co-coding 2 | Parada antecipada, Shapley, importâncias |
| 190–200 min | Fechamento | Marco 7: explicar o modelo |

**Conteúdos.** Do bagging ao boosting; A matemática do XGBoost; O XGBoost à mão: oito vinhos; Uma comparação honesta; Por que este vinho? SHAP; Erros e limites; Mão no código.

**Atividade prática (notebook).**

1. **Gradiente e hessiana** da log-loss, conferidos por diferenças finitas.
2. **Peso ótimo da folha** e o efeito de $\lambda$.
3. **Ganho de um corte**: o melhor corte de um atributo.
4. **XGBoost do zero**, conferido com a biblioteca.
5. **Duplicatas e parada antecipada**: quantas árvores?
6. **Shapley à mão** com 8 coalizões, conferido com o `shap`.
7. **Três importâncias**: ganho, SHAP e permutação.

**Dados.** `vinho_tinto.csv` sem duplicatas: 1359 vinhos, 184 bons (13,5%).

**Projeto integrador, marco 7.**

- Procurem **linhas duplicadas** e quase duplicadas nos dados do grupo. Elas cruzam a divisão treino/teste?
- Treinem um XGBoost com parada antecipada e comparem com o melhor modelo até agora, com validação cruzada e intervalo.
- Expliquem **três previsões** com SHAP: uma certa, uma errada e uma na dúvida. A explicação faz sentido para alguém do domínio?
- Preparem o slide "o que o modelo aprendeu" para a defesa da Aula 8.

**Para casa.**

1. Repita a comparação com o **vinho branco** (4898 vinhos). O XGBoost se separa da floresta quando há mais dados?
2. Troque a referência do SHAP (todos os vinhos, só os bons, só os ruins). O que muda na cascata do mesmo vinho?
3. Crie uma cópia do álcool com um pouco de ruído e treine de novo. Como o SHAP divide o crédito entre as duas cópias?
4. Teste `monotone_constraints` para obrigar o efeito do álcool a ser crescente. A AUC muda?

**Referências.**

- J. Friedman. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 2001.
- T. Chen, C. Guestrin. XGBoost: a scalable tree boosting system. *KDD*, 2016.
- L. S. Shapley. A value for n-person games. *Contributions to the Theory of Games II*, 1953.
- S. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *NeurIPS*, 2017.
- S. Lundberg et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2020.
- C. Molnar. *Interpretable Machine Learning*, 2.ª ed., 2022. https://christophm.github.io/interpretable-ml-book/
- P. Cortez et al. Modeling wine preferences by data mining. *Decision Support Systems*, 47(4), 2009.
- https://xgboost.readthedocs.io/en/stable/tutorials/model.html

Material: [slides](../aulas/aula07/slides/aula07.pdf) · [notebook do aluno](../aulas/aula07/notebooks/aula07_aluno.ipynb) · [notebook do professor](../aulas/aula07/notebooks/aula07_professor.ipynb) · [README](../aulas/aula07/README.md)

---

## Aula 08

### Apresentação e defesa: auditoria do projeto

**Pergunta de abertura.** Seu modelo tem AUC de 0,88. **E daí?** Que decisão muda por causa dele? Quanto ela vale? E quanto você confia nisso? Na banca, ninguém pergunta qual biblioteca vocês usaram. Perguntam o que fazer na segunda-feira.

**Descrição.** Um modelo só vale pela decisão que melhora. As cinco perguntas de toda defesa, um roteiro de oito slides, números com intervalo, a métrica traduzida em lucro, calibração, "um gráfico, uma mensagem" e o model card. O co-coding é a auditoria do projeto do grupo com as funções que transformam em código os erros vistos ao longo do curso. A segunda metade da aula são as defesas.

**Objetivos.**

1. Organizar a apresentação em torno de uma **decisão**, não de um algoritmo.
2. Mostrar números com **incerteza** e traduzi-los para o **negócio**.
3. Conferir se as probabilidades do modelo merecem confiança (**calibração**).
4. Fazer a **auditoria** do projeto com os erros que vimos ao longo do curso.
5. Documentar o modelo num **model card** e defender o trabalho diante da banca.

**Roteiro.**

| Tempo | Bloco | Conteúdo |
|---|---|---|
| 0–10 min | Abertura | AUC 0,88. E daí? |
| 10–50 min | Teoria | Decisão, incerteza, lucro, calibração, model card |
| 50–100 min | Co-coding | Auditoria do projeto do grupo |
| 100–110 min | Intervalo |  |
| 110–190 min | Defesas | 10 + 5 minutos por grupo |
| 190–200 min | Fechamento | O que levar do curso |

**Conteúdos.** O que a banca quer saber; Números com honestidade; Auditoria: os erros que vimos no curso; Documentar e defender; Mão no código; O que levar do curso.

**Atividade prática (notebook).**

1. **Duplicatas** e gêmeos entre treino e teste.
2. **Unidades** dos dois lados da divisão, e a divisão por grupo.
3. **Linha de base**: prevalência, acurácia e Brier de não ter modelo.
4. **Bootstrap pareado**: o modelo novo é melhor mesmo?
5. **Limiar por custo**: o lucro de cada limiar.
6. **Calibração**: tabela de confiabilidade e escore de Brier.
7. **Model card** gerado a partir dos números calculados.

**Dados.** `vinho_tinto.csv` sem duplicatas, como exemplo; depois, os dados de cada grupo. `vogais_peterson_barney.csv`, para a verificação de unidades dos dois lados da divisão.

**Referências.**

- C. N. Knaflic. *Storytelling with Data*. Wiley, 2015.
- C. O. Wilke. *Fundamentals of Data Visualization*. O'Reilly, 2019. https://clauswilke.com/dataviz/
- M. Mitchell et al. Model cards for model reporting. *FAccT*, 2019.
- T. Gebru et al. Datasheets for datasets. *Communications of the ACM*, 64(12), 2021.
- S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 2023.
- G. W. Brier. Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1950.
- A. Niculescu-Mizil, R. Caruana. Predicting good probabilities with supervised learning. *ICML*, 2005.
- P. Cortez et al. Modeling wine preferences by data mining. *Decision Support Systems*, 47(4), 2009.

Material: [slides](../aulas/aula08/slides/aula08.pdf) · [notebook do aluno](../aulas/aula08/notebooks/aula08_aluno.ipynb) · [notebook do professor](../aulas/aula08/notebooks/aula08_professor.ipynb) · [README](../aulas/aula08/README.md)
