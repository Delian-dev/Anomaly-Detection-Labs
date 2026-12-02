import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

contamination = 0.15

# 1. date 3D: 300 train, 200 test
X_train, X_test, y_train, y_test = generate_data(
    n_train=300, n_test=200, n_features=3,
    contamination=contamination, random_state=42
)

def calcul_BA(y_true, y_pred): #functia de o tot plimb peste tot
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return (tpr + tnr) / 2


def plot3d(ax, X, y, titlu):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], X[y == 0, 2], c='blue', s=15, label='inlieri')
    ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2], c='red', s=15, label='outlieri')
    ax.set_title(titlu)


def ruleaza(model, nume):
    model.fit(X_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    scores = model.decision_function(X_test)

    ba = calcul_BA(y_test, y_test_pred)
    auc = roc_auc_score(y_test, scores)
    print(f"{nume}: BA test={ba:.2f}, ROC AUC test={auc:.2f}")

    fig = plt.figure(figsize=(12, 10))
    date = [(X_train, y_train, 'Train - ground truth'),
            (X_train, y_train_pred, 'Train - predicted'),
            (X_test, y_test, 'Test - ground truth'),
            (X_test, y_test_pred, 'Test - predicted')]
    
    for i, (X, y, titlu) in enumerate(date):
        ax = fig.add_subplot(2, 2, i + 1, projection='3d')
        plot3d(ax, X, y, titlu)

    fig.axes[0].legend()
    fig.suptitle(nume)
    plt.tight_layout()


# OCSVM cu kernel linear, apoi 4. rbf
ruleaza(OCSVM(kernel='linear', contamination=contamination), 'OCSVM linear')
ruleaza(OCSVM(kernel='rbf', contamination=contamination), 'OCSVM rbf')

# DeepSVDD
ruleaza(DeepSVDD(n_features=3, contamination=contamination, epochs=50, verbose=0),
        'DeepSVDD')

plt.show()