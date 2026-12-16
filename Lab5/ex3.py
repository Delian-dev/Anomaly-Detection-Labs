import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers


def calcul_BA(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return (tpr + tnr) / 2


# 1. incarcare, split 50% test, min-max (ajustat pe train)
data = loadmat('Lab5/shuttle.mat')
X = data['X']
y = data['y'].ravel()
contamination = y.sum() / len(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 2. autoencoder: encoder [8, 5, 3], decoder [5, 8, 9]
class Autoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            layers.Dense(8, activation='relu'),
            layers.Dense(5, activation='relu'),
            layers.Dense(3, activation='relu'),
        ])
        self.decoder = keras.Sequential([
            layers.Dense(5, activation='relu'),
            layers.Dense(8, activation='relu'),
            layers.Dense(9, activation='sigmoid'),
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


# 3. compilare si antrenare
model = Autoencoder()
model.compile(optimizer='adam', loss='mse')
history = model.fit(X_train, X_train, epochs=100, batch_size=1024,
                    validation_data=(X_test, X_test), verbose=0)

plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='validation loss')
plt.xlabel('epoca')
plt.ylabel('mse')
plt.legend()
plt.show()


# 4. scoruri = eroarea de reconstructie pe fiecare esantion
def scoruri(X):
    X_rec = model.predict(X, verbose=0)
    return np.mean((X - X_rec) ** 2, axis=1)


scor_train = scoruri(X_train)
scor_test = scoruri(X_test)

# pragul din scorurile de train, aplicat pe ambele seturi
prag = np.quantile(scor_train, 1 - contamination)
y_train_pred = (scor_train > prag).astype(int)
y_test_pred = (scor_test > prag).astype(int)

print(f"BA train={calcul_BA(y_train, y_train_pred):.3f}")
print(f"BA test={calcul_BA(y_test, y_test_pred):.3f}")