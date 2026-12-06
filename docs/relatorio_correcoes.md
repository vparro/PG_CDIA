# Relatório de correções do material anterior

**Projetos em Ciência de Dados** · Especialização em Ciência de Dados e Inteligência Artificial · Prof. V.C.Parro

Este relatório lista o que foi encontrado de errado nos slides e notebooks da versão anterior da disciplina e o que mudou na versão atual. Cada erro tem quatro partes: o que estava escrito, por que está errado, o efeito no resultado e onde a correção aparece no material novo. Em todas as aulas os erros também viraram material didático: cada aula tem um slide "Erros do material anterior" e, quando cabe, um exercício que mostra o efeito do erro.

## Resumo

| Aula | Erros corrigidos | Tipo principal |
|---|---|---|
| 01 | 1 | conceito de probabilidade |
| 02 | 3 | fórmula, suavização, avaliação sem linha de base |
| 03 | 5 | codificação de categorias, entropia, ROC, vazamento entre treino e teste |
| 04 | 4 | regra de votação, pesos, descarte de dados, faltantes |
| 05 | 3 | vazamento, API desatualizada, seção vazia |
| 06 | 5 | código que não roda, comparação inválida, pergunta mal definida |
| 07 | 9 | fórmulas do XGBoost, vazamento, métrica, duplicatas, importâncias |
| 08 | aula nova | os erros das aulas anteriores viram a lista de verificação do projeto |

São **30 erros** no total. Eles se agrupam em cinco famílias:

1. **Vazamento entre treino e teste** (aulas 3, 5 e 7): padronização antes da divisão, laço que sobrescreve o conjunto de teste e duplicatas que cruzam a divisão. Os três fazem o modelo parecer melhor do que é.
2. **Avaliação sem linha de base** (aulas 2 e 7): acurácia relatada sem compará-la com o chute da classe majoritária. Em dois casos o modelo empatava com o chute ou ficava abaixo dele.
3. **Fórmulas erradas** (aulas 2 e 7): log do produto, denominador de Laplace, regularizador e hessiana do XGBoost.
4. **Código que não roda nas versões atuais** (aulas 3, 5, 6 e 7): `scipy.interp`, `KFold` com `random_state` sem `shuffle`, `Ellipse` sem `angle=`, funções e variáveis não definidas.
5. **Dados tratados sem auditoria** (aulas 4 e 7): zeros que são dados faltantes e 240 linhas duplicadas.

As famílias 1, 2 e 5 são as mais graves, porque o código roda e o número parece bom. Com código gerado por IA esse tipo de erro fica mais fácil de cometer. Por isso a Aula 8 transforma cada um em uma função de auditoria aplicada ao projeto dos grupos.

---

## Aula 01: Pensamento probabilístico

**1. "Eventos disjuntos são independentes".**
- *Por que está errado:* se A e B são disjuntos e têm probabilidade positiva, P(A ∩ B) = 0, mas P(A)·P(B) > 0. Saber que A ocorreu garante que B não ocorreu, o que é o oposto de independência.
- *Efeito:* confusão conceitual que reaparece em Naive Bayes (Aula 2), onde a hipótese de independência é central.
- *Correção:* slide "Cuidado: disjuntos *não* são independentes", com o exemplo da moeda (independentes, não disjuntos) e do dado (disjuntos, dependentes). O exercício "Disjuntos e independentes" verifica as duas propriedades por enumeração.

## Aula 02: Naive Bayes, matriz de confusão e desbalanceamento

**1. Logaritmo do produto.** O material escrevia log(Σ log P(wᵢ|c)).
- *Por que está errado:* log ∏ P(wᵢ|c) = Σ log P(wᵢ|c). Aplicar o log de novo sobre a soma é outra função, e nem está definida quando a soma é negativa (sempre é).
- *Correção:* a derivação aparece no slide, passo a passo, e o exercício "Treina/Classifica" confere o Naive Bayes do zero com o `MultinomialNB` (acurácia 0,924 nos dois).

**2. Suavização de Laplace com +1 no denominador.**
- *Por que está errado:* o correto é P(w|c) = (n(w,c) + 1) / (Σ n(·,c) + |V|). Com +1 no denominador as probabilidades das palavras não somam 1.
- *Correção:* nota no slide da suavização e verificação no notebook de que as probabilidades somam 1.

**3. Notebook de tweets sem linha de base.** O notebook concluía que o modelo funcionava com acurácia de 82,4% e F1 de 0,45.
- *Por que está errado:* a classe majoritária era cerca de 83% dos tweets. O chute "sempre a classe majoritária" acertava mais que o modelo.
- *Correção:* seção "Caça ao erro: 97% de acurácia" com 3% de avaliações negativas. O classificador acerta 97,2% contra 97,0% do chute e encontra só 16% das reclamações. Com o limiar escolhido pelo custo do erro a revocação vai a 71%. O slide "O mesmo erro em uma aula antiga" mostra o caso dos tweets.

## Aula 03: Entropia, árvores de decisão e ROC

**1. `LabelEncoder` nos atributos categóricos.**
- *Por que está errado:* Tempo vira {Chuvoso: 0, Ensolarado: 1, Nublado: 2} e a árvore pergunta "Tempo ≤ 0,5?", como se houvesse ordem entre climas. A árvore depende da ordem alfabética dos rótulos.
- *Correção:* `pd.get_dummies` (uma coluna 0/1 por valor) ou o ID3 com categorias, escrito do zero no notebook.

**2. Entropia com p = 0.** `-P*np.log2(P)` dá `nan` quando P = 0.
- *Por que está errado:* 0 · (−∞) é indefinido em ponto flutuante. Um nó puro, o caso mais importante, quebra a conta.
- *Correção:* convenção 0 log 0 = 0, que é o limite de p log p quando p → 0⁺. O exercício "Entropia" testa o caso.

**3. Seção de ROC vazia** no notebook do câncer de mama.
- *Correção:* a curva ROC é construída à mão, ordenando os escores, e a AUC é calculada de dois jeitos: pela área e pela fração de pares (maligno, benigno) bem ordenados. AUC da árvore 0,941, da logística 0,984.

**4. Laço do `StratifiedKFold` sobrescrevia `X_test`.**
- *Por que está errado:* um laço de demonstração reatribuía `X_train, X_test` a cada dobra. Depois do laço, `X_test` era a última dobra de validação, que fazia parte do treino do modelo avaliado em seguida.
- *Efeito:* as métricas eram calculadas em dados que o modelo já tinha visto (vazamento).
- *Correção:* o conjunto de teste é separado uma vez no início e nunca é reatribuído. A validação cruzada usa `cross_val_score` só no treino.

**5. `scipy.interp`** para interpolar a curva ROC.
- *Por que está errado:* era só um apelido de `numpy.interp` e foi removida das versões atuais do SciPy. O código não roda.
- *Correção:* `np.interp`, e a curva ROC à mão dispensa a interpolação.

## Aula 04: Florestas, bootstrap e votação

**1. "Soft voting" com divisão inteira.** `(DT_pred + KNN_pred + SVC_pred)//3`.
- *Por que está errado:* com três votos 0/1, a divisão inteira por 3 só dá 1 quando os três votam 1. Isso é unanimidade, não maioria nem média.
- *Correção:* maioria é `soma >= 2`. Soft voting é a média de `predict_proba`. O teorema do júri de Condorcet mostra quando a maioria ajuda (11 votantes de 60% acertam 75,3%).

**2. Pesos [2, 1, 2] em três votantes.**
- *Por que está errado:* quando os dois votantes de peso 2 concordam, vencem; quando discordam, o de peso 1 desempata. O resultado é idêntico ao da maioria simples. Os pesos não fazem nada.
- *Correção:* slide com a tabela das 8 combinações de votos e exercício para casa com votantes de qualidade diferente.

**3. `df.iloc[:-1]`** descartava a última paciente sem motivo.
- *Correção:* removido; os 768 registros são usados.

**4. Zeros como medidas reais.** Insulina (49% de zeros), dobra cutânea (30%) e pressão arterial (5%).
- *Por que está errado:* pressão arterial zero é uma pessoa morta. Os zeros são dados faltantes codificados como número.
- *Correção:* seção sobre faltantes disfarçados, imputação ajustada só no treino e comparação com e sem tratamento. O marco 4 do projeto pede a auditoria de faltantes disfarçados ("0", "-1", "999").

## Aula 05: Gradiente

**1. Padronizar antes de separar.** `StandardScaler().fit_transform(X)` e depois `train_test_split`.
- *Por que está errado:* a média e o desvio do conjunto de teste entram na transformação do treino (vazamento).
- *Correção:* `StandardScaler` ajustado só no treino, dentro de um `Pipeline`.

**2. `KFold(n_splits=10, random_state=1)` sem `shuffle=True`.**
- *Por que está errado:* o `random_state` não tem efeito sem embaralhamento, e as versões atuais do scikit-learn levantam erro.
- *Correção:* `KFold(n_splits=10, shuffle=True, random_state=1)` ou `StratifiedKFold`.

**3. Seção "Balanceamento dos dados" que só contava as classes.**
- *Correção:* a segunda parte da aula trata desbalanceamento: o que pesos de classe fazem com o intercepto (deslocam em 1,75, perto de log(n₀/n₁) = 1,85), a equivalência com mudar o limiar (98,2% das decisões iguais), a AUC que não muda e a calibração que piora.

## Aula 06: Misturas gaussianas

**1. `plot_gmm` chamada mas nunca definida.** Só existia `plot_kmeans`. O notebook não rodava.

**2. `scaler.fit(X)` com um `X` inexistente.** Os dados estavam na variável `Freq`.

**3. K-means em dados padronizados e GMM em Hz.**
- *Por que está errado:* as duas análises usavam escalas diferentes e não eram comparáveis.
- *Correção:* nova seção "K-means contra GMM" com os mesmos dados: círculos contra elipses. Em grupos alongados, 52% contra 91% de acerto; nas vogais reais, 97% contra 98%; com grupos sobrepostos o K-means vence.

**4. `Ellipse(position, w, h, angle)`.** Nas versões atuais do Matplotlib o ângulo é argumento nomeado (`angle=`).

**5. Mistura de 5 componentes só com homens e as 10 vogais misturadas.**
- *Por que está errado:* o número de grupos não correspondia a nenhuma pergunta.
- *Correção:* uma pergunta por análise. "Quantos grupos de falantes?" usa f₀, com EM e BIC. "Qual vogal?" usa os formantes, com uma gaussiana por vogal e separação treino/teste por falante. O EM também é feito à mão com 8 vozes, um slide por passo.

## Aula 07: Boosting, XGBoost e SHAP

**1. Regularizador como soma das previsões.** J(θ) = Σ(yᵢ − ŷᵢ)² + Σₖ fₖ(xᵢ).
- *Por que está errado:* o regularizador pune a complexidade da árvore, não as previsões. O correto é Ω(f) = γT + ½λ Σⱼ wⱼ².
- *Correção:* derivação completa, feita à mão com 8 vinhos, um slide por passo, e conferida com a biblioteca (margens iguais até 10⁻⁶).

**2. Gradiente e hessiana sem índice de ponto, hessiana sem o quadrado.**
- *Correção:* gᵢ = ∂ℓ/∂ŷᵢ e hᵢ = ∂²ℓ/∂ŷᵢ², um valor por exemplo. Para a perda logística, gᵢ = pᵢ − yᵢ e hᵢ = pᵢ(1 − pᵢ).

**3. `StandardScaler` antes da divisão.** Vazamento (como na Aula 5), e árvores não precisam de padronização.

**4. `KFold` com `random_state` sem `shuffle=True`.** Erro nas versões atuais do scikit-learn.

**5. Comparação por acurácia com 13,6% de vinhos bons.**
- *Por que está errado:* o chute "todos ruins" acerta 88,75% no conjunto de teste do notebook antigo. A árvore, o gradient boosting e o XGBoost empatavam com esse chute.
- *Correção:* AUC com validação cruzada repetida e intervalo; comparação sempre com a linha de base.

**6. As 240 linhas duplicadas não eram tratadas.**
- *Por que está errado:* 23% do conjunto de teste tinha um gêmeo exato no treino. Modelos que memorizam (floresta) se beneficiam; modelos lineares não.
- *Efeito:* a floresta cai de AUC 0,918 para 0,876 sem duplicatas; a logística fica igual (0,874 e 0,875).
- *Correção:* seção dedicada, com exercício que conta duplicatas e gêmeos entre treino e teste. Sem duplicatas, os modelos ficam dentro de um desvio-padrão uns dos outros.

**7. Importâncias por impureza e por ganho comparadas como se fossem a mesma medida.**
- *Correção:* comparação com importância por permutação e com SHAP. Valores de Shapley calculados à mão (8 coalizões) e conferidos com a biblioteca `shap`.

**8. Relatórios do AdaBoost e da floresta idênticos até a terceira casa decimal** no notebook antigo.
- *Por que é suspeito:* dois algoritmos diferentes não produzem a mesma matriz de confusão por acaso. O mais provável é que uma célula imprimisse o resultado de outro modelo.
- *Correção:* todos os modelos são criados por uma única função (`Modelos()`) e avaliados no mesmo laço, com a mesma validação cruzada.

**9. XGBoost antigo empatado com o chute da classe majoritária** (88,75%), relatado como resultado positivo. É o caso particular do erro 5 que foi para os slides de conclusão.

## Aula 08: Apresentação e defesa

Aula nova, sem material anterior. As famílias de erro acima viraram a **lista de verificação do projeto** e funções do notebook de auditoria: `ContaDuplicatas` e `FracaoGemeos` (duplicatas), `UnidadesEmComum` (mesma unidade dos dois lados da divisão), `LinhaDeBase`, `BootstrapPareado` (diferença entre modelos com intervalo), `LucroPorLimiar` (métrica em valor), `TabelaCalibracao` e `ModelCard`.

---

## Mudanças estruturais (além dos erros)

- **Fonte única para aluno e professor.** Os notebooks são gerados por `ferramentas/gera_notebook_aulaNN.py`. A versão do aluno tem lacunas e `assert`; a do professor, as soluções já executadas. As duas não podem ficar diferentes.
- **Execução automática.** `.github/workflows/notebooks.yml` executa todos os notebooks do professor a cada alteração e uma vez por mês, para detectar quebras causadas por novas versões das bibliotecas.
- **Dados reais e citados.** Oito conjuntos públicos, com referência e licença no README principal.
- **Algoritmos do zero antes da biblioteca,** sempre conferidos com a biblioteca por `assert`: Bayes, Naive Bayes, ID3, ROC, bagging, floresta, descida de gradiente, EM, PCA, XGBoost e Shapley.
- **Projeto integrador com um marco por aula,** que termina na defesa da Aula 8.
