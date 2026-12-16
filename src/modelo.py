import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import layers


def crear_modelo(canales=3):

    modelo = keras.Sequential([
        layers.Input(shape=(32, 32, canales)),

        # Bloque convolucional 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Bloque convolucional 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),

        # Bloque convolucional 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),

        # Clasificación
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(100, activation="softmax")
    ])

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return modelo


if __name__ == "__main__":

    print("MODELO A: RGB")
    modelo_a = crear_modelo(canales=3)
    modelo_a.summary()

    print("\nMODELO B: RGB + SOBEL")
    modelo_b = crear_modelo(canales=4)
    modelo_b.summary()

    print("\nParámetros entrenables A:", modelo_a.count_params())
    print("Parámetros entrenables B:", modelo_b.count_params())