####################################################################################################
#  Aula 05 - Gradiente: o que é uma máquina aprender (e dados desbalanceados)
#  Gera as figuras dos slides no estilo escuro da apresentação
#  Uso: python gera_figuras.py   (gera os PDFs nesta mesma pasta)
####################################################################################################

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

####### Paleta da apresentação

PRETO, CINZA, BRANCO = '#000000', '#8c8c8c', '#ffffff'
ROSA, AZUL, LARANJA, VERDE = '#ff5ca8', '#1fa2ff', '#ffa31a', '#6cc04a'

PASTA = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(PASTA, '..', '..', '..', '..', 'dados')

plt.rcParams.update({
    'figure.facecolor': PRETO, 'axes.facecolor': PRETO, 'savefig.facecolor': PRETO,
    'axes.edgecolor': CINZA, 'axes.labelcolor': BRANCO, 'text.color': BRANCO,
    'xtick.color': BRANCO, 'ytick.color': BRANCO, 'axes.grid': True,
    'grid.color': '#333333', 'grid.linewidth': 0.6, 'font.family': 'sans-serif',
    'font.sans-serif': ['Nimbus Sans', 'TeX Gyre Heros', 'DejaVu Sans'],
    'font.size': 11, 'axes.titlesize': 11, 'legend.frameon': False,
    'mathtext.fontset': 'cm', 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
})

def salva(fig, nome):
    fig.savefig(os.path.join(PASTA, nome + '.pdf'), bbox_inches='tight')
    plt.close(fig)

####### Dados: vinho tinto, "bom" = nota 7 ou mais

vinho = pd.read_csv(os.path.join(DADOS, 'vinho_tinto.csv'))
X = vinho.drop(columns='qualidade')
y = (vinho['qualidade'] >= 7).astype(int).values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=2026)
print('Bons no treino:', y_tr.mean(), ' n treino', len(y_tr))

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def custo(w, b, x, y, peso=None):
    p = np.clip(sigmoide(w * x + b), 1e-12, 1 - 1e-12)
    l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.average(l, weights=peso)

def gradiente(w, b, x, y):
    e = sigmoide(w * x + b) - y
    return np.array([np.mean(e * x), np.mean(e)])

def descida(theta0, eta, passos, x, y):
    th = np.array(theta0, dtype=float); cam = [th.copy()]
    for _ in range(passos):
        th = th - eta * gradiente(th[0], th[1], x, y); cam.append(th.copy())
    return np.array(cam)

def niveis(J, n=16):
    return J.min() + np.geomspace(0.002, J.max() - J.min(), n)

def grade(x, y, W, Bb):
    return np.array([[custo(w, b, x, y) for w in W] for b in Bb])

xa = X_tr['alcool'].values
mu, dp = xa.mean(), xa.std()
xs = (xa - mu) / dp

####### 1. Dados e a sigmoide ajustada

ref = LogisticRegression(C=np.inf).fit(xs[:, None], y_tr)
w_ot, b_ot = ref.coef_[0, 0], ref.intercept_[0]
print('Ótimo padronizado w, b =', w_ot, b_ot)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
jit = np.random.default_rng(0).normal(0, 0.03, len(xa))
ax.scatter(xa, y_tr + jit, s=6, c=np.where(y_tr == 1, AZUL, ROSA), alpha=0.6)
g = np.linspace(8, 15, 300)
ax.plot(g, sigmoide(w_ot * (g - mu) / dp + b_ot), color=LARANJA, lw=2.2, label=r'$\hat p = \sigma(w x + b)$')
ax.set_xlabel('Teor alcoólico (%)'); ax.set_ylabel('Bom (1) ou não (0)'); ax.legend(fontsize=9, loc='center left')
fig.tight_layout()
salva(fig, 'fig_dados_sigmoide')

####### 2. Superfície de custo e gradiente

W = np.linspace(-1, 3.5, 140); Bb = np.linspace(-4.5, 0.5, 140)
J = grade(xs, y_tr, W, Bb)
fig = plt.figure(figsize=(9, 3.6))
ax3 = fig.add_subplot(1, 2, 1, projection='3d')
WW, BB = np.meshgrid(W, Bb)
ax3.plot_surface(WW, BB, J, cmap='magma', linewidth=0, antialiased=True, alpha=0.95)
ax3.set_xlabel('$w$'); ax3.set_ylabel('$b$'); ax3.set_zlabel('$J$')
ax3.set_facecolor(PRETO); ax3.view_init(28, -125)
for eixo in [ax3.xaxis, ax3.yaxis, ax3.zaxis]:
    eixo.set_pane_color((0, 0, 0, 1)); eixo.label.set_color(BRANCO)
ax = fig.add_subplot(1, 2, 2)
cs = ax.contour(WW, BB, J, levels=niveis(J), cmap='plasma')
Wq, Bq = np.meshgrid(np.linspace(-0.8, 3.3, 11), np.linspace(-4.2, 0.3, 11))
G = np.array([gradiente(w, b, xs, y_tr) for w, b in zip(Wq.ravel(), Bq.ravel())])
ax.quiver(Wq, Bq, -G[:, 0].reshape(Wq.shape), -G[:, 1].reshape(Wq.shape), color=AZUL, alpha=0.8, scale=3.5)
ax.plot(w_ot, b_ot, '*', color=VERDE, ms=13)
ax.set_xlabel('$w$'); ax.set_ylabel('$b$'); ax.set_title(r'Curvas de nível e $-\nabla J$', fontsize=10)
fig.tight_layout()
salva(fig, 'fig_superficie')

####### 3. Taxa de aprendizado

fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, eta, nome in zip(axs, [0.3, 3.0, 12.0], ['pequena', 'adequada', 'grande demais']):
    cam = descida([-0.5, 0.0], eta, 40, xs, y_tr)
    ax.contour(WW, BB, J, levels=niveis(J), cmap='plasma', linewidths=0.8)
    ax.plot(cam[:, 0], cam[:, 1], 'o-', color=AZUL, ms=3, lw=1.2)
    ax.plot(w_ot, b_ot, '*', color=VERDE, ms=12)
    ax.set_xlim(-1, 3.5); ax.set_ylim(-4.5, 0.5)
    ax.set_title(fr'$\eta$ = {eta}: {nome}' + f'\n40 passos, J = {custo(cam[-1, 0], cam[-1, 1], xs, y_tr):.3f}', fontsize=9)
    ax.set_xlabel('$w$'); ax.grid(False)
    print('eta', eta, 'final', cam[-1], 'J', custo(cam[-1, 0], cam[-1, 1], xs, y_tr))
axs[0].set_ylabel('$b$')
fig.tight_layout()
salva(fig, 'fig_taxa')
print('J mínimo', custo(w_ot, b_ot, xs, y_tr))

####### 4. Escala: álcool em % vs. álcool padronizado

ref_bruto = LogisticRegression(C=np.inf, max_iter=10000).fit(xa[:, None], y_tr)
wb, bb = ref_bruto.coef_[0, 0], ref_bruto.intercept_[0]
print('Ótimo bruto w, b =', wb, bb)
Wr = np.linspace(-0.5, 2.0, 160); Br = np.linspace(-22, 4, 160)
Jr = grade(xa, y_tr, Wr, Br)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
cam_r = descida([0.0, 0.0], 0.1, 300, xa, y_tr)
axs[0].contour(*np.meshgrid(Wr, Br), Jr, levels=niveis(Jr, 20), cmap='plasma', linewidths=0.8)
axs[0].plot(cam_r[:, 0], cam_r[:, 1], '-', color=AZUL, lw=1)
axs[0].plot(wb, bb, '*', color=VERDE, ms=12)
axs[0].set_title(f'Álcool em %: 300 passos, J = {custo(cam_r[-1, 0], cam_r[-1, 1], xa, y_tr):.3f}', fontsize=9)
axs[0].set_xlabel('$w$'); axs[0].set_ylabel('$b$'); axs[0].grid(False)
cam_s = descida([0.0, 0.0], 3.0, 300, xs, y_tr)
axs[1].contour(WW, BB, J, levels=niveis(J), cmap='plasma', linewidths=0.8)
axs[1].plot(cam_s[:, 0], cam_s[:, 1], '-', color=AZUL, lw=1)
axs[1].plot(w_ot, b_ot, '*', color=VERDE, ms=12)
axs[1].set_title(f'Álcool padronizado: 300 passos, J = {custo(cam_s[-1, 0], cam_s[-1, 1], xs, y_tr):.3f}', fontsize=9)
axs[1].set_xlabel('$w$'); axs[1].grid(False)
fig.tight_layout()
salva(fig, 'fig_escala')
print('Bruto final', cam_r[-1], ' J', custo(cam_r[-1, 0], cam_r[-1, 1], xa, y_tr), ' ótimo J', custo(wb, bb, xa, y_tr))

####### 5. Gradiente estocástico (mini-lotes)

g = np.random.default_rng(1)
th = np.array([-0.5, 0.0]); cam_m = [th.copy()]; J_m = []
for ep in range(8):
    ordem = g.permutation(len(xs))
    for k in range(0, len(xs), 32):
        i = ordem[k:k + 32]
        th = th - 0.5 * gradiente(th[0], th[1], xs[i], y_tr[i]); cam_m.append(th.copy())
cam_m = np.array(cam_m)
cam_c = descida([-0.5, 0.0], 3.0, 40, xs, y_tr)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
axs[0].contour(WW, BB, J, levels=niveis(J), cmap='plasma', linewidths=0.8)
axs[0].plot(cam_m[:, 0], cam_m[:, 1], '-', color=LARANJA, lw=0.7, label='mini-lotes de 32')
axs[0].plot(cam_c[:, 0], cam_c[:, 1], 'o-', color=AZUL, ms=2, lw=1, label='lote completo')
axs[0].plot(w_ot, b_ot, '*', color=VERDE, ms=12)
axs[0].set_xlim(-1, 3.5); axs[0].set_ylim(-4.5, 0.5); axs[0].legend(fontsize=8, loc='upper right'); axs[0].grid(False)
axs[0].set_xlabel('$w$'); axs[0].set_ylabel('$b$')
axs[1].plot(np.arange(len(cam_m)) * 32 / len(xs), [custo(a, c, xs, y_tr) for a, c in cam_m], color=LARANJA, lw=1, label='mini-lotes de 32')
axs[1].plot(np.arange(len(cam_c)), [custo(a, c, xs, y_tr) for a, c in cam_c], color=AZUL, lw=1.5, label='lote completo')
axs[1].axhline(custo(w_ot, b_ot, xs, y_tr), color=VERDE, ls='--', lw=1)
axs[1].set_xlabel('Passadas pelos dados (épocas)'); axs[1].set_ylabel('$J$'); axs[1].set_xlim(0, 8); axs[1].legend(fontsize=8)
fig.tight_layout()
salva(fig, 'fig_estocastico')

####### 6. Não convexo: onde você começa importa

def f(a, b):
    return 0.5 * (a**2 + b**2) / 4 - 1.2 * np.exp(-((a - 1.5)**2 + (b - 1)**2)) - 1.8 * np.exp(-((a + 1.5)**2 + (b + 1.2)**2) / 1.5)
def gf(a, b, h=1e-5):
    return np.array([(f(a + h, b) - f(a - h, b)) / (2 * h), (f(a, b + h) - f(a, b - h)) / (2 * h)])
A, Bm = np.meshgrid(np.linspace(-3.5, 3.5, 200), np.linspace(-3.5, 3.5, 200))
fig, ax = plt.subplots(figsize=(4.4, 3.6))
ax.contourf(A, Bm, f(A, Bm), levels=30, cmap='magma')
for ini, cor in [((2.8, 2.5), AZUL), ((0.6, 2.9), VERDE), ((-0.5, -3.0), LARANJA), ((3.0, -1.0), ROSA)]:
    th = np.array(ini, dtype=float); cam = [th.copy()]
    for _ in range(150):
        th = th - 0.4 * gf(*th); cam.append(th.copy())
    cam = np.array(cam)
    ax.plot(cam[:, 0], cam[:, 1], '-', color=cor, lw=1.6); ax.plot(*ini, 'o', color=cor, ms=5)
    ax.plot(*cam[-1], 'x', color=BRANCO, ms=7)
ax.set_xlabel(r'$\theta_1$'); ax.set_ylabel(r'$\theta_2$'); ax.grid(False)
fig.tight_layout()
salva(fig, 'fig_nao_convexo')

####### 7. Desbalanceamento: todos os atributos, com e sem pesos

media, desvio = X_tr.mean(), X_tr.std(ddof=0)
Z_tr, Z_te = ((X_tr - media) / desvio).values, ((X_te - media) / desvio).values
sem  = LogisticRegression(C=np.inf, max_iter=5000).fit(Z_tr, y_tr)
com  = LogisticRegression(C=np.inf, max_iter=5000, class_weight='balanced').fit(Z_tr, y_tr)
p_sem, p_com = sem.predict_proba(Z_te)[:, 1], com.predict_proba(Z_te)[:, 1]
n1, n0 = y_tr.sum(), len(y_tr) - y_tr.sum()
print('Deslocamento do intercepto', com.intercept_[0] - sem.intercept_[0], ' log(n0/n1) =', np.log(n0 / n1))
print('Correlação entre coeficientes', np.corrcoef(sem.coef_[0], com.coef_[0])[0, 1])
for nome, p in [('sem pesos', p_sem), ('com pesos', p_com)]:
    pred = p > 0.5
    print(nome, 'AUC', metrics.roc_auc_score(y_te, p), ' acc', np.mean(pred == y_te), ' revocação', metrics.recall_score(y_te, pred),
          ' precisão', metrics.precision_score(y_te, pred), ' prob média', p.mean(), ' taxa real', y_te.mean())
print('Linha de base', 1 - y_te.mean())
L_eq = sigmoide(np.log(sigmoide(0) / 1) * 0)  # placeholder
# limiar do modelo sem pesos que reproduz a decisão do modelo com pesos
L_equiv = 1 / (1 + n0 / n1)
pred_L = p_sem > L_equiv
print('Sem pesos com limiar', L_equiv, ': revocação', metrics.recall_score(y_te, pred_L), ' precisão', metrics.precision_score(y_te, pred_L),
      ' concordância com o modelo com pesos', np.mean(pred_L == (p_com > 0.5)))

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1))
b = np.linspace(0, 1, 26)
axs[0].hist(p_sem[y_te == 0], bins=b, color=ROSA, alpha=0.6, label='não bom')
axs[0].hist(p_sem[y_te == 1], bins=b, color=AZUL, alpha=0.8, label='bom')
axs[0].axvline(0.5, color=BRANCO, ls='--', lw=1); axs[0].set_title('Sem pesos', fontsize=10)
axs[0].set_xlabel(r'$\hat p$'); axs[0].set_ylabel('Vinhos'); axs[0].legend(fontsize=8)
axs[1].hist(p_com[y_te == 0], bins=b, color=ROSA, alpha=0.6)
axs[1].hist(p_com[y_te == 1], bins=b, color=AZUL, alpha=0.8)
axs[1].axvline(0.5, color=BRANCO, ls='--', lw=1); axs[1].set_title('Com pesos balanceados', fontsize=10); axs[1].set_xlabel(r'$\hat p$')
for nome, p, cor in [('sem pesos', p_sem, LARANJA), ('com pesos', p_com, VERDE)]:
    bins_c = np.quantile(p, np.linspace(0, 1, 9))
    idx = np.clip(np.digitize(p, bins_c[1:-1]), 0, 7)
    axs[2].plot([p[idx == k].mean() for k in range(8)], [y_te[idx == k].mean() for k in range(8)], 'o-', color=cor, label=nome, ms=4)
axs[2].plot([0, 1], [0, 1], ':', color=CINZA)
axs[2].set_xlabel('Probabilidade prevista'); axs[2].set_ylabel('Fração real de bons'); axs[2].set_title('Calibração', fontsize=10)
axs[2].legend(fontsize=8)
fig.tight_layout()
salva(fig, 'fig_desbalanceado')

fig, ax = plt.subplots(figsize=(4.4, 3.4))
for nome, p, cor, est in [('sem pesos', p_sem, LARANJA, '-'), ('com pesos', p_com, VERDE, '--')]:
    fpr, tpr, _ = metrics.roc_curve(y_te, p)
    ax.plot(fpr, tpr, est, color=cor, lw=2, label=f'{nome}: AUC {metrics.roc_auc_score(y_te, p):.3f}')
for p, L, cor in [(p_sem, 0.5, LARANJA), (p_com, 0.5, VERDE), (p_sem, L_equiv, BRANCO)]:
    ax.plot(np.mean(p[y_te == 0] > L), np.mean(p[y_te == 1] > L), 'o', color=cor, ms=8, mfc='none' if cor == BRANCO else cor)
ax.plot([0, 1], [0, 1], ':', color=CINZA)
ax.set_xlabel('Taxa de falsos positivos'); ax.set_ylabel('Taxa de verdadeiros positivos'); ax.legend(fontsize=8, loc='lower right')
fig.tight_layout()
salva(fig, 'fig_roc_pesos')
print('Figuras geradas em', PASTA)
