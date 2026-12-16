
import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np

from cargar_datos import cargar_cifar100
from rasgos_sobel import extraer_sobel
from modelo import crear_modelo


SEMILLA = 42
EPOCAS = 30
BATCH_SIZE = 128


def entrenar_modelo(nombre, x_train, y_train, canales):

    print(f"\n{'=' * 50}")
    print(f"ENTRENANDO {nombre}")
    print(f"{'=' * 50}")

    keras.utils.set_random_seed(SEMILLA)

    modelo = crear_modelo(canales=canales)

    historial = modelo.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCAS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1
    )

    os.makedirs("resultados", exist_ok=True)

    modelo.save(f"resultados/{nombre}.keras")

    np.save(
        f"resultados/historial_{nombre}.npy",
        historial.history
    )

    print(f"\n{nombre} terminado.")
    print("Parámetros:", modelo.count_params())

    return historial


if __name__ == "__main__":

    print("Cargando CIFAR-100...")
    x_train, y_train, x_test, y_test = cargar_cifar100()

    print("\nPreparando datos del Modelo A...")
    historial_a = entrenar_modelo(
        "modelo_a_rgb",
        x_train,
        y_train,
        canales=3
    )

    print("\nPreparando datos del Modelo B...")
    sobel_train = np.load(
        "data/processed/x_train_sobel.npy",
        mmap_mode="r"
    )

    x_train_b = np.concatenate(
        [x_train, sobel_train],
        axis=-1
    )

    historial_b = entrenar_modelo(
        "modelo_b_rgb_sobel",
        x_train_b,
        y_train,
        canales=4
    )

    print("\nENTRENAMIENTO DE AMBOS MODELOS FINALIZADO")
