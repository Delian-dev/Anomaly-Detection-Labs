import numpy as np
import warnings
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score
from pyod.utils.utility import standardizer
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

warnings.filterwarnings("ignore", category=UserWarning)


def calcul_BA(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return (tpr + tnr) / 2


data = loadmat('Lab4/shuttle.mat')
X = data['X']
y = data['y'].ravel()
contamination = y.sum() / len(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
X_train, X_test = standardizer(X_train, X_test)

n_features = X_train.shape[1]


def evaluate(model, nume):
    model.fit(X_train)
    y_pred = model.predict(X_test)
    scores = model.decision_function(X_test)
    ba = calcul_BA(y_test, y_pred)
    auc = roc_auc_score(y_test, scores)
    print(f"{nume}: BA={ba:.3f}, ROC AUC={auc:.3f}")


# OCSVM
for g in ['scale', 0.01, 0.1]:
    evaluate(OCSVM(kernel='rbf', gamma=g, nu=0.1, contamination=contamination),
             f'OCSVM rbf gamma={g}')

# 2 + 3 - DeepSVDD cu arhitecturi/setari diferite
configuratii = [
    dict(hidden_neurons=[32, 16]),
    dict(hidden_neurons=[64, 32]),
    dict(hidden_neurons=[128, 64, 32]),
    # cu autoencoder: neuroni <= n_features (9)
    dict(hidden_neurons=[9, 6], use_ae=True),
    dict(hidden_neurons=[9, 6, 3], use_ae=True),
    dict(hidden_neurons=[8, 4], use_ae=True),
    dict(hidden_neurons=[9, 6, 3], use_ae=True, l2_regularizer=0.001)
]

for cfg in configuratii:
    model = DeepSVDD(n_features=n_features, contamination=contamination,
                     epochs=100, batch_size=256, verbose=0, random_state=42, **cfg)
    evaluate(model, f'DeepSVDD {cfg}')