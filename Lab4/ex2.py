import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score

# incarcare date (etichete pyod: 0 = inlier, 1 = outlier)
data = loadmat('Lab4/cardio.mat')
X = data['X']
y = data['y'].ravel()

# 40% train, 60% test
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4, random_state=42)

# punctul 5: conversie ground truth din pyod in sklearn: 0 -> 1 (inlier), 1 -> -1 (outlier)
y_train = 1 - 2 * y_train
y_test = 1 - 2 * y_test

contamination = np.mean(y_train == -1)   # rata de contaminare din train

# pipeline: standardizare + OneClassSVM
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('ocsvm', OneClassSVM())
])

# 2. grid de parametri (cate un dictionar per kernel, ca sa nu se repete combinatii imposibile)
nus = [0.05, contamination, 0.2, 0.3, 0.5]
param_grid = [
    {'ocsvm__kernel': ['linear'], 'ocsvm__nu': nus},
    {'ocsvm__kernel': ['rbf', 'sigmoid'], 'ocsvm__gamma': ['scale', 0.001, 0.01, 0.1], 'ocsvm__nu': nus},
    {'ocsvm__kernel': ['poly'], 'ocsvm__gamma': ['scale', 0.01, 0.1], 'ocsvm__degree': [2, 3], 'ocsvm__nu': nus},
]

# grid-search cu balanced accuracy
grid = GridSearchCV(pipe, param_grid, scoring='balanced_accuracy', cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

# afisare rezultate
print("Cei mai buni parametri:", grid.best_params_)
print(f"BA cross-validation (train): {grid.best_score_:.3f}")

# best_estimator_ e deja reantrenat pe tot setul de train
y_pred = grid.predict(X_test)
print(f"BA pe test: {balanced_accuracy_score(y_test, y_pred):.3f}")


import pandas as pd
#afisare top 10 combinatii de parametri dupa scorul mediu
rez = pd.DataFrame(grid.cv_results_)
rez = rez[['param_ocsvm__kernel', 'param_ocsvm__nu', 'param_ocsvm__gamma', 'mean_test_score']]
print(rez.sort_values('mean_test_score', ascending=False).head(10))