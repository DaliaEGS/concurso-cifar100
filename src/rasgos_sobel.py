
import numpy as np
from skimage.color import rgb2gray
from skimage.filters import sobel


def extraer_sobel(imagenes):
    caracteristicas = []

    for imagen in imagenes:
        gris = rgb2gray(imagen)
        bordes = sobel(gris)
        caracteristicas.append(bordes)

    caracteristicas = np.array(
        caracteristicas, dtype=np.float32
    )

    return caracteristicas[..., np.newaxis]


def procesar_dataset(x_train, x_test):
    print("Calculando características Sobel de entrenamiento...")
    sobel_train = extraer_sobel(x_train)

    print("Calculando características Sobel de prueba...")
    sobel_test = extraer_sobel(x_test)

    x_train_b = np.concatenate(
        [x_train, sobel_train], axis=-1
    )

    x_test_b = np.concatenate(
        [x_test, sobel_test], axis=-1
    )

    print("Procesamiento terminado")
    print("Modelo A:", x_train.shape, x_test.shape)
    print("Modelo B:", x_train_b.shape, x_test_b.shape)

    return x_train_b, x_test_b


def guardar_caracteristicas(x_train, x_test, batch_size=500):
    import os

    os.makedirs("data/processed", exist_ok=True)

    train_sobel = np.lib.format.open_memmap(
        "data/processed/x_train_sobel.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(x_train), 32, 32, 1)
    )

    test_sobel = np.lib.format.open_memmap(
        "data/processed/x_test_sobel.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(x_test), 32, 32, 1)
    )

    for inicio in range(0, len(x_train), batch_size):
        fin = min(inicio + batch_size, len(x_train))
        train_sobel[inicio:fin] = extraer_sobel(
            x_train[inicio:fin]
        )
        print(f"Entrenamiento: {fin}/{len(x_train)}")

    for inicio in range(0, len(x_test), batch_size):
        fin = min(inicio + batch_size, len(x_test))
        test_sobel[inicio:fin] = extraer_sobel(
            x_test[inicio:fin]
        )
        print(f"Prueba: {fin}/{len(x_test)}")

    train_sobel.flush()
    test_sobel.flush()

    print("Características Sobel guardadas correctamente.")
