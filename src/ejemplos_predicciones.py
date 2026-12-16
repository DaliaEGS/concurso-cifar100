import os
import json
import numpy as np
import matplotlib.pyplot as plt

os.environ["KERAS_BACKEND"] = "torch"

import keras


def cargar_datos():
    print("Cargando imágenes de CIFAR-100...")

    (x_train, y_train), (x_test, y_test) = (
        keras.datasets.cifar100.load_data(label_mode="fine")
    )

    ruta = "resultados/predicciones"

    y_guardado = np.load(os.path.join(ruta, "y_test.npy"))
    pred_a = np.load(os.path.join(ruta, "predicciones_a.npy"))
    pred_b = np.load(os.path.join(ruta, "predicciones_b.npy"))

    return (
        x_test,
        y_guardado.flatten(),
        pred_a.flatten(),
        pred_b.flatten()
    )


def cargar_clases():
    with open(
        "data/processed/clases_cifar100.json",
        "r",
        encoding="utf-8"
    ) as archivo:
        datos = json.load(archivo)

    return datos["fine_label_names"]


def seleccionar_ejemplos(y_real, predicciones, correctas, cantidad=5):
    indices = np.where(
        (y_real == predicciones) if correctas
        else (y_real != predicciones)
    )[0]

    if len(indices) == 0:
        return []

    return np.random.default_rng(42).choice(
        indices,
        size=min(cantidad, len(indices)),
        replace=False
    )


def generar_grafica(
    imagenes,
    y_real,
    predicciones,
    nombres_clases,
    nombre_modelo,
    correctas,
    cantidad=5
):
    indices = seleccionar_ejemplos(
        y_real,
        predicciones,
        correctas,
        cantidad
    )

    if len(indices) == 0:
        print("No se encontraron ejemplos.")
        return

    estado = "correctas" if correctas else "incorrectas"

    fig, ejes = plt.subplots(
        1,
        len(indices),
        figsize=(3 * len(indices), 4)
    )

    if len(indices) == 1:
        ejes = [ejes]

    for eje, indice in zip(ejes, indices):

        imagen = imagenes[indice]
        real = int(y_real[indice])
        predicha = int(predicciones[indice])

        eje.imshow(imagen)
        eje.axis("off")

        eje.set_title(
            f"Real: {nombres_clases[real]}\n"
            f"Predicción: {nombres_clases[predicha]}",
            fontsize=9
        )

    fig.suptitle(
        f"{nombre_modelo} - Predicciones {estado}",
        fontsize=13
    )

    plt.tight_layout()

    carpeta = "resultados/analisis/ejemplos"
    os.makedirs(carpeta, exist_ok=True)

    archivo = (
        f"{carpeta}/{nombre_modelo}_{estado}.png"
    )

    plt.savefig(
        archivo,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Imagen guardada: {archivo}")


if __name__ == "__main__":

    np.random.seed(42)

    imagenes, y_test, pred_a, pred_b = cargar_datos()
    nombres = cargar_clases()

    print("\nGenerando ejemplos del Modelo A...")

    generar_grafica(
        imagenes,
        y_test,
        pred_a,
        nombres,
        "modelo_a_rgb",
        correctas=True
    )

    generar_grafica(
        imagenes,
        y_test,
        pred_a,
        nombres,
        "modelo_a_rgb",
        correctas=False
    )

    print("\nGenerando ejemplos del Modelo B...")

    generar_grafica(
        imagenes,
        y_test,
        pred_b,
        nombres,
        "modelo_b_rgb_sobel",
        correctas=True
    )

    generar_grafica(
        imagenes,
        y_test,
        pred_b,
        nombres,
        "modelo_b_rgb_sobel",
        correctas=False
    )

    print("\nEjemplos visuales generados correctamente.")