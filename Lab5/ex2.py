import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from pyod.utils.utility import standardizer
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA


def calcul_BA(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return (tpr + tnr) / 2



data = loadmat('Lab5/shuttle.mat')
X = data['X']
y = data['y'].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6, random_state=42)
X_train, X_test = standardizer(X_train, X_test)

contamination = y_train.sum() / len(y_train)   # rata reala din train


def evalueaza(model, nume):
    model.fit(X_train)
    ba_train = calcul_BA(y_train, model.predict(X_train))
    ba_test = calcul_BA(y_test, model.predict(X_test))
    print(f"{nume}: BA train={ba_train:.3f}, BA test={ba_test:.3f}")


# PCA
pca = PCA(contamination=contamination)
evalueaza(pca, 'PCA')

# grafic: varianta individuala (bar) + cumulata (step)
var = pca.explained_variance_
plt.bar(range(1, len(var) + 1), var, label='varianta individuala')
plt.step(range(1, len(var) + 1), np.cumsum(var), where='mid', label='varianta cumulata')
plt.xlabel('componenta principala')
plt.ylabel('varianta')
plt.legend()

# KPCA
evalueaza(KPCA(contamination=contamination), 'KPCA')

plt.show()