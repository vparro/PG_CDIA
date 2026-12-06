# Projetos em Ciência de Dados

Material da disciplina **Projetos em Ciência de Dados** da Especialização em Ciência de Dados e Inteligência Artificial (Mauá). Prof. V.C.Parro.

São 8 aulas de 200 minutos: metade teoria, metade codificação conjunta entre professor e estudantes. Os algoritmos centrais são implementados do zero, intercalando equações e código, antes de usar as bibliotecas.

## Documentos da disciplina

- [Syllabus](docs/syllabus.md): ementa, objetivos, metodologia, projeto integrador, avaliação e bibliografia.
- [Descritivo aula a aula](docs/descritivo_aulas.md): pergunta, objetivos, roteiro, conteúdos, atividades e referências de cada encontro.
- [Relatório de correções](docs/relatorio_correcoes.md): os 30 erros encontrados no material anterior e como foram corrigidos.

## Aulas

Cada aula tem um README com objetivos, roteiro, exercícios, dados, resultados de referência e links para abrir os notebooks no Colab.

| Aula | Tema | Slides | Notebook |
|---|---|---|---|
| [01](aulas/aula01/README.md) | Pensamento probabilístico | [PDF](aulas/aula01/slides/aula01.pdf) | [aluno](aulas/aula01/notebooks/aula01_aluno.ipynb) · [professor](aulas/aula01/notebooks/aula01_professor.ipynb) |
| [02](aulas/aula02/README.md) | Naive Bayes, matriz de confusão e desbalanceamento | [PDF](aulas/aula02/slides/aula02.pdf) | [aluno](aulas/aula02/notebooks/aula02_aluno.ipynb) · [professor](aulas/aula02/notebooks/aula02_professor.ipynb) |
| [03](aulas/aula03/README.md) | Entropia, árvores de decisão e ROC | [PDF](aulas/aula03/slides/aula03.pdf) | [aluno](aulas/aula03/notebooks/aula03_aluno.ipynb) · [professor](aulas/aula03/notebooks/aula03_professor.ipynb) |
| [04](aulas/aula04/README.md) | Florestas, bootstrap e votação | [PDF](aulas/aula04/slides/aula04.pdf) | [aluno](aulas/aula04/notebooks/aula04_aluno.ipynb) · [professor](aulas/aula04/notebooks/aula04_professor.ipynb) |
| [05](aulas/aula05/README.md) | Gradiente: o que é uma máquina aprender | [PDF](aulas/aula05/slides/aula05.pdf) | [aluno](aulas/aula05/notebooks/aula05_aluno.ipynb) · [professor](aulas/aula05/notebooks/aula05_professor.ipynb) |
| [06](aulas/aula06/README.md) | Misturas gaussianas: EM, AIC/BIC e redução de dimensionalidade | [PDF](aulas/aula06/slides/aula06.pdf) | [aluno](aulas/aula06/notebooks/aula06_aluno.ipynb) · [professor](aulas/aula06/notebooks/aula06_professor.ipynb) |
| [07](aulas/aula07/README.md) | Boosting: XGBoost e SHAP | [PDF](aulas/aula07/slides/aula07.pdf) | [aluno](aulas/aula07/notebooks/aula07_aluno.ipynb) · [professor](aulas/aula07/notebooks/aula07_professor.ipynb) |
| [08](aulas/aula08/README.md) | Apresentação e defesa: auditoria do projeto | [PDF](aulas/aula08/slides/aula08.pdf) | [aluno](aulas/aula08/notebooks/aula08_aluno.ipynb) · [professor](aulas/aula08/notebooks/aula08_professor.ipynb) |

## Como usar

**No Colab:** abra o notebook pelo botão "Abrir no Colab" no topo de cada notebook. Os dados são lidos deste repositório.

**Na sua máquina ou no JupyterHub:**

```bash
git clone https://github.com/vparro/PG_CDIA.git
cd PG_CDIA
pip install -r requirements.txt
jupyter lab
```

## Organização

```
dados/                      conjuntos de dados pequenos, com a fonte documentada abaixo
aulas/aulaNN/slides/        apresentação em Beamer (XeLaTeX) e figuras
aulas/aulaNN/notebooks/     versão do aluno (com lacunas e assert) e do professor (com soluções)
docs/                       syllabus, descritivo aula a aula e relatório de correções
ferramentas/                scripts que geram os notebooks das duas versões e os READMEs
.github/workflows/          execução automática dos notebooks a cada alteração e uma vez por mês
```

## Dados

| Arquivo | Descrição | Fonte |
|---|---|---|
| `weldon_dados.csv` | 26 306 lançamentos de 12 dados; quantos mostraram 5 ou 6 | K. Pearson, *Philosophical Magazine* 50:157-175, 1900; J. Labby, *Chance* 22(4), 2009 |
| `b2w_avaliacoes_amostra.csv.gz` | 20 000 avaliações de produtos em português (sem 3 estrelas), com nota e recomendação | L. Real, M. Oshiro, A. Mafra, *B2W-Reviews01*, STIL 2019; B2W Digital, licença CC BY-NC-SA 4.0, https://github.com/americanas-tech/b2w-reviews01 |
| `jogar_tenis.csv` | 14 dias com clima e decisão de jogar tênis | J. R. Quinlan, *Machine Learning* 1(1), 1986; T. Mitchell, *Machine Learning*, 1997, tab. 3.2 |
| `bcw.csv` | 569 biópsias de mama, 30 atributos dos núcleos celulares e diagnóstico (M/B) | W. Wolberg, O. Mangasarian, N. Street, W. Street, UCI Machine Learning Repository, 1995, licença CC BY 4.0, https://doi.org/10.24432/C5DW2B |
| `diabetes_pima.csv` | 768 mulheres Pima (Arizona), 8 atributos clínicos e diagnóstico de diabetes em até 5 anos; zeros indicam dados faltantes | J. W. Smith et al., *Proc. SCAMC*, 1988; National Institute of Diabetes and Digestive and Kidney Diseases (EUA) |
| `vinho_tinto.csv` | 1599 vinhos tintos portugueses, 11 medidas físico-químicas e nota de especialistas | P. Cortez et al., *Decision Support Systems* 47(4), 2009; UCI Machine Learning Repository, licença CC BY 4.0, https://doi.org/10.24432/C56S3T. Atenção: 240 linhas são duplicadas (ver Aula 07) |
| `vogais_peterson_barney.csv` | 1520 gravações de 76 falantes (homens, mulheres, crianças), 10 vogais do inglês, f0 e formantes F1 a F3 | G. E. Peterson, H. L. Barney, *JASA* 24(2), 1952; distribuído no pacote R `phonTools` (S. Barreda), licença BSD |
| `digitos_8x8.csv` | 1797 dígitos escritos à mão, imagens 8 x 8 com tons de 0 a 16 | E. Alpaydin, C. Kaynak, UCI Machine Learning Repository, 1998, licença CC BY 4.0, https://doi.org/10.24432/C50P49 |

Conjuntos maiores das próximas aulas (UCI, OpenML) são baixados direto da fonte oficial, sem cópia aqui.

## Para o professor

- **Slides:** `cd aulas/aulaNN/slides && python figuras/gera_figuras.py && xelatex aulaNN.tex && xelatex aulaNN.tex`
- **Notebooks:** edite `ferramentas/gera_notebook_aulaNN.py` e rode `python ferramentas/gera_notebook_aulaNN.py`. Ele gera as duas versões a partir de uma única fonte, o que evita que aluno e professor fiquem diferentes.
- **READMEs e descritivo:** `python ferramentas/gera_readmes.py` refaz os READMEs das aulas e `docs/descritivo_aulas.md` a partir dos slides.
