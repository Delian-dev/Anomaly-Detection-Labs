import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
contamination = 0.1

# date 3D + plot
mu = [5, 10, 2]
Sigma = [[3, 2, 2], [2, 10, 1], [2, 1, 2]]
X = np.random.multivariate_normal(mu, Sigma, 500)

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=10)
ax.set_title('Date originale')

# PCA:
Xc = X - X.mean(axis=0)
cov = Xc.T @ Xc / len(Xc)
vals, vecs = np.linalg.eigh(cov)

# eigh da valorile crescator -> sortam descrescator (si vectorii la fel)
idx = np.argsort(vals)[::-1]
vals = vals[idx]
vecs = vecs[:, idx]

# varianta cumulata (step) + individuala (bar)
plt.figure()
plt.bar(range(1, 4), vals, label='varianta individuala')
plt.step(range(1, 4), np.cumsum(vals), where='mid', label='varianta cumulata')
plt.xticks([1, 2, 3])
plt.xlabel('componenta principala')
plt.ylabel('varianta')
plt.legend()

#proiectie in spatiul nou
Xp = Xc @ vecs

def plot_anomalii(y_pred, titlu):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(X[y_pred == 0, 0], X[y_pred == 0, 1], X[y_pred == 0, 2],
               c='blue', s=10, label='inlieri')
    ax.scatter(X[y_pred == 1, 0], X[y_pred == 1, 1], X[y_pred == 1, 2],
               c='red', s=10, label='anomalii')
    ax.set_title(titlu)
    ax.legend()


# deviatia pe componenta k fata de media componentei
for k, nume in [(2, 'a 3-a'), (1, 'a 2-a')]:
    dev = np.abs(Xp[:, k] - Xp[:, k].mean())
    prag = np.quantile(dev, 1 - contamination)
    y_pred = (dev > prag).astype(int)
    plot_anomalii(y_pred, f'Anomalii pe {nume} componenta principala')

# distanta normalizata pe toate componentele
Xn = Xp / np.sqrt(vals)                      # impartire la deviatia standard
scor = np.sum((Xn - Xn.mean(axis=0)) ** 2, axis=1)   # distanta euclidiana la patrat
prag = np.quantile(scor, 1 - contamination)
y_pred = (scor > prag).astype(int)
plot_anomalii(y_pred, 'Anomalii - distanta normalizata (toate componentele)')

plt.show()