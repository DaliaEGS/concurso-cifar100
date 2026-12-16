import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np


def cargar_cifar100():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar100.load_data(
        label_mode="fine"
    )

    # Normalizar imágenes
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    print("Datos cargados correctamente")
    print("Imágenes de entrenamiento:", x_train.shape)
    print("Etiquetas de entrenamiento:", y_train.shape)
    print("Imágenes de prueba:", x_test.shape)
    print("Etiquetas de prueba:", y_test.shape)

    return x_train, y_train, x_test, y_test

def visualizar_imagenes(x_train, y_train):
    import matplotlib.pyplot as plt

    from rasgos_sobel import extraer_sobel

    imagenes = x_train[:5]
    bordes = extraer_sobel(imagenes)

    plt.figure(figsize=(12, 5))

    for i in range(5):
        plt.subplot(2, 5, i + 1)
        plt.imshow(imagenes[i])
        plt.title("Original")
        plt.axis("off")

        plt.subplot(2, 5, i + 6)
        plt.imshow(bordes[i, :, :, 0], cmap="gray")
        plt.title("Sobel")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    x_train, y_train, x_test, y_test = cargar_cifar100()

    visualizar_imagenes(x_train, y_train)

    from rasgos_sobel import extraer_sobel

    sobel = extraer_sobel(x_train[:10])

    print("Forma de las características Sobel:", sobel.shape)
    print("Valor mínimo:", sobel.min())
    print("Valor máximo:", sobel.max())