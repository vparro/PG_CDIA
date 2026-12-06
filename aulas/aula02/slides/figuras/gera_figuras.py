####################################################################################################
#  Aula 02 - Naive Bayes, matriz de confusão e desbalanceamento
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import re
import collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

####### Paleta da apresentação

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'

PASTA = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(PASTA, '..', '..', '..', '..', 'dados', 'b2w_avaliacoes_amostra.csv.gz')

plt.rcParams.update({
    'figure.facecolor': PRETO, 'axes.facecolor': PRETO, 'savefig.facecolor': PRETO,
    'axes.edgecolor': CINZA, 'axes.labelcolor': BRANCO, 'text.color': BRANCO,
    'xtick.color': BRANCO, 'ytick.color': BRANCO, 'axes.grid': True, 'axes.axisbelow': True,
    'grid.color': '#333333', 'grid.linewidth': 0.6, 'font.family': 'sans-serif',
    'font.sans-serif': ['Nimbus Sans', 'TeX Gyre Heros', 'DejaVu Sans'],
    'font.size': 11, 'legend.frameon': False, 'mathtext.fontset': 'cm',
    'axes.spines.top': False, 'axes.spines.right': False,
})

def salva(fig, nome):
    fig.savefig(os.path.join(PASTA, nome + '.pdf'), bbox_inches='tight')
    plt.close(fig)

####### Dados e Naive Bayes do zero (o mesmo do notebook)

def tokens(texto):
    return re.findall(r'[a-zà-ú]+', texto.lower())

class NaiveBayes:
    def fit(self, textos, y):
        self.classes = np.unique(y)
        self.contagem = {c: collections.Counter() for c in self.classes}
        for t, c in zip(textos, y):
            self.contagem[c].update(tokens(t))
        self.V = set().union(*self.contagem.values())
        self.total = {c: sum(self.contagem[c].values()) for c in self.classes}
        self.log_priori = {c: np.log(np.mean(y == c)) for c in self.classes}
        return self
    def log_veross(self, w, c):
        return np.log((self.contagem[c][w] + 1) / (self.total[c] + len(self.V)))
    def log_posteriori(self, texto):
        ws = [w for w in tokens(texto) if w in self.V]
        return np.array([self.log_priori[c] + sum(self.log_veross(w, c) for w in ws) for c in self.classes])
    def prob(self, textos):
        L = np.array([self.log_posteriori(t) for t in textos])
        L = L - L.max(axis=1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(axis=1, keepdims=True)

dados = pd.read_csv(DADOS)
dados['y'] = (dados['overall_rating'] >= 4).astype(int)
rng = np.random.default_rng(2026)
idx = rng.permutation(len(dados)); n_tr = int(0.8 * len(dados))
treino, teste = dados.iloc[idx[:n_tr]], dados.iloc[idx[n_tr:]]

####### 1. Distribuição das estrelas

b2w_total = {1: 27369, 2: 8389, 3: 16315, 4: 32345, 5: 47955}       # corpus completo (132 373 avaliações)
fig, ax = plt.subplots(figsize=(6, 2.8))
cores = [ROSA, ROSA, CINZA, AZUL, AZUL]
ax.bar(list(b2w_total), list(b2w_total.values()), color=cores)
for k, v in b2w_total.items():
    ax.text(k, v + 800, f'{v / sum(b2w_total.values()):.0%}', ha='center', fontsize=9)
ax.set_xlabel('Estrelas'); ax.set_ylabel('Avaliações')
ax.set_xticks(range(1, 6))
salva(fig, 'fig_estrelas')

####### 2. Palavras mais indicativas de cada classe

nb = NaiveBayes().fit(treino['review_text'].values, treino['y'].values)
docs = collections.Counter(w for t in treino['review_text'] for w in set(tokens(t)))    # em quantas avaliações a palavra aparece
razao = {w: nb.log_veross(w, 1) - nb.log_veross(w, 0) for w in nb.V if docs[w] >= 60 and len(w) > 2}
ordem = sorted(razao, key=razao.get)
neg, pos = ordem[:10], ordem[-10:]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh(range(10), [razao[w] for w in neg], color=ROSA)
ax.barh(range(10, 20), [razao[w] for w in pos], color=AZUL)
ax.set_yticks(range(20)); ax.set_yticklabels(neg + pos, fontsize=8)
ax.axvline(0, color=BRANCO, lw=0.8)
ax.set_xlabel(r'$\log P(w \mid +) - \log P(w \mid -)$')
salva(fig, 'fig_palavras')

####### 3. Matriz de confusão no teste

P = nb.prob(teste['review_text'].values)
pred = nb.classes[P.argmax(axis=1)]
yt = teste['y'].values
M = np.array([[((yt == r) & (pred == p)).sum() for p in (1, 0)] for r in (1, 0)])
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(M, cmap='Blues', vmin=0, vmax=M.max() * 1.3)
nomes = [['VP', 'FN'], ['FP', 'VN']]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{nomes[i][j]}\n{M[i, j]}', ha='center', va='center', fontsize=12,
                color=BRANCO if M[i, j] > M.max() * 0.5 else PRETO)
ax.set_xticks([0, 1]); ax.set_xticklabels(['positivo', 'negativo'])
ax.set_yticks([0, 1]); ax.set_yticklabels(['positivo', 'negativo'])
ax.set_xlabel('Predito'); ax.set_ylabel('Real'); ax.grid(False)
salva(fig, 'fig_confusao')
acuracia = (pred == yt).mean()

####### 4. Desbalanceamento: só 3% de negativas

def desbalanceia(df, frac, semente):
    pos, neg = df[df['y'] == 1], df[df['y'] == 0]
    n_neg = int(frac / (1 - frac) * len(pos))
    return pd.concat([pos, neg.sample(n_neg, random_state=semente)])

tr3, te3 = desbalanceia(treino, 0.03, 1), desbalanceia(teste, 0.03, 2)
nb3 = NaiveBayes().fit(tr3['review_text'].values, tr3['y'].values)
p_neg = nb3.prob(te3['review_text'].values)[:, 0]
y3 = te3['y'].values
limiares = np.r_[np.geomspace(1e-4, 0.5, 40)]
rev, pre, acc = [], [], []
for L in limiares:
    pn = p_neg > L
    vp = (pn & (y3 == 0)).sum()
    rev.append(vp / (y3 == 0).sum()); pre.append(vp / max(pn.sum(), 1)); acc.append(((~pn).astype(int) == y3).mean())
base = y3.mean()
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
acc05 = acc[-1]
axs[0].bar([0, 1], [base, acc05], color=[CINZA, AZUL])
for x, v in zip([0, 1], [base, acc05]):
    axs[0].text(x, v + 0.003, f'{v:.1%}', ha='center')
axs[0].set_xticks([0, 1]); axs[0].set_xticklabels(['sempre "positivo"', 'Naive Bayes'])
axs[0].set_ylim(0.9, 1.0); axs[0].set_ylabel('Acurácia')
axs[1].semilogx(limiares, rev, color=ROSA, lw=2, label='revocação (negativas)')
axs[1].semilogx(limiares, pre, color=LARANJA, lw=2, label='precisão (negativas)')
axs[1].axvline(0.5, color=BRANCO, ls='--', lw=0.8)
axs[1].set_xlabel(r'Limiar: decide "negativo" se $P(- \mid d) >$ limiar'); axs[1].set_ylim(0, 1.02)
axs[1].legend(fontsize=8, loc='lower left')
fig.tight_layout()
salva(fig, 'fig_desbalanceado')

print(f'Treino {len(treino)}  teste {len(teste)}  vocabulário {len(nb.V)}')
print(f'Acurácia {acuracia:.3f}  linha de base {yt.mean():.3f}  matriz [[VP FN][FP VN]] = {M.tolist()}')
print(f'Desbalanceado: base {base:.3f}  acurácia {acc05:.3f}  revocação neg {rev[-1]:.2f}  precisão neg {pre[-1]:.2f}')
i = int(np.argmin(np.abs(limiares - 0.01)))
print(f'  limiar {limiares[i]:.4f}: revocação {rev[i]:.2f} precisão {pre[i]:.2f} acurácia {acc[i]:.3f}')
print('Palavras negativas:', neg); print('Palavras positivas:', pos)
