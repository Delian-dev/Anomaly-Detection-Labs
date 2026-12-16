import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist

# 1. incarcare, normalizare, zgomot
(x_train, _), (x_test, _) = mnist.load_data()
x_train = (x_train / 255.0).astype('float32')[..., np.newaxis]   # (N, 28, 28, 1)
x_test = (x_test / 255.0).astype('float32')[..., np.newaxis]

noise = 0.35
x_train_noisy = tf.clip_by_value(x_train + noise * tf.random.normal(x_train.shape), 0.0, 1.0).numpy()
x_test_noisy = tf.clip_by_value(x_test + noise * tf.random.normal(x_test.shape), 0.0, 1.0).numpy()


# 2. autoencoder convolutional
class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            layers.Conv2D(8, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2D(4, (3, 3), activation='relu', strides=2, padding='same'),
        ])
        self.decoder = keras.Sequential([
            layers.Conv2DTranspose(4, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2DTranspose(8, (3, 3), activation='relu', strides=2, padding='same'),
            layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same'),
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


def eroare(model, x):
    x_rec = model.predict(x, verbose=0)
    return np.mean((x - x_rec) ** 2, axis=(1, 2, 3))


def figura(model, titlu):
    rec = model.predict(x_test[:5], verbose=0)
    rec_noisy = model.predict(x_test_noisy[:5], verbose=0)
    randuri = [(x_test[:5], 'original'), (x_test_noisy[:5], 'cu zgomot'),
               (rec, 'reconstruit (orig.)'), (rec_noisy, 'reconstruit (zgomot)')]
    fig, axs = plt.subplots(4, 5, figsize=(10, 8))
    for r, (imgs, nume) in enumerate(randuri):
        for c in range(5):
            axs[r, c].imshow(imgs[c].squeeze(), cmap='gray')
            axs[r, c].axis('off')
        axs[r, 0].set_title(nume, fontsize=9, loc='left')
    fig.suptitle(titlu)
    plt.tight_layout()


def ruleaza(titlu, x_in, x_target):
    model = ConvAutoencoder()
    model.compile(optimizer='adam', loss='mse')
    model.fit(x_in, x_target, epochs=10, batch_size=64,
              validation_data=(x_test, x_test), verbose=2)

    # prag = media + std a erorilor de reconstructie pe train (imagini originale)
    err_train = eroare(model, x_train)
    prag = err_train.mean() + err_train.std()

    # clasificare: eroare > prag => anomalie (1)
    pred_orig = (eroare(model, x_test) > prag).astype(int)
    pred_noisy = (eroare(model, x_test_noisy) > prag).astype(int)

    # etichete reale: originale = normale (0), cu zgomot = anomalii (1)
    acc_orig = np.mean(pred_orig == 0)
    acc_noisy = np.mean(pred_noisy == 1)
    acc_total = (acc_orig + acc_noisy) / 2
    print(f"{titlu}: acc originale={acc_orig:.3f}, acc zgomotoase={acc_noisy:.3f}, acc totala={acc_total:.3f}")

    figura(model, titlu)


# 3 + 4. autoencoder clasic: intrare = tinta = imagini originale
ruleaza('Autoencoder clasic', x_train, x_train)

# 5. denoising: intrare = imagini cu zgomot, tinta = imagini curate
ruleaza('Denoising autoencoder', x_train_noisy, x_train)

plt.show()