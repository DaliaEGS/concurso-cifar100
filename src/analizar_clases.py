import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


# Rutas
RUTA_DATOS = "data/processed"
RUTA_RESULTADOS = "resultados"
RUTA_ANALISIS = os.path.join(RUTA_RESULTADOS, "analisis")


def cargar_nombres_clases():
    with open(
        os.path.join(RUTA_DATOS, "clases_cifar100.json"),
        "r",
        encoding="utf-8"
    ) as archivo:
        datos = json.load(archivo)

    return datos["fine_label_names"]


def cargar_predicciones():
    ruta = os.path.join(RUTA_RESULTADOS, "predicciones")

    y_test = np.load(os.path.join(ruta, "y_test.npy"))
    predicciones_a = np.load(
        os.path.join(ruta, "predicciones_a.npy")
    )
    predicciones_b = np.load(
        os.path.join(ruta, "predicciones_b.npy")
    )

    return (
        y_test.flatten(),
        predicciones_a.flatten(),
        predicciones_b.flatten()
    )


def analizar_modelo(nombre, y_test, predicciones, nombres_clases):

    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=np.arange(100),
        normalize="true"
    )

    # La diagonal de la matriz normalizada representa el recall.
    recall_clase = np.diag(matriz)

    # Ordenar clases por recall.
    indices_ordenados = np.argsort(recall_clase)

    mejores = indices_ordenados[-5:][::-1]
    peores = indices_ordenados[:5]

    print("\n" + "=" * 60)
    print(f"ANÁLISIS DE {nombre.upper()}")
    print("=" * 60)

    print("\n5 CLASES CON MAYOR RECALL")

    for indice in mejores:
        print(
            f"{nombres_clases[indice]}: "
            f"{recall_clase[indice] * 100:.2f}%"
        )

    print("\n5 CLASES CON MENOR RECALL")

    for indice in peores:
        print(
            f"{nombres_clases[indice]}: "
            f"{recall_clase[indice] * 100:.2f}%"
        )

    # Obtener las confusiones fuera de la diagonal.
    confusiones = []

    for clase_real in range(100):
        for clase_predicha in range(100):

            if clase_real != clase_predicha:

                porcentaje = matriz[
                    clase_real,
                    clase_predicha
                ]

                if porcentaje > 0:
                    confusiones.append(
                        (
                            clase_real,
                            clase_predicha,
                            porcentaje
                        )
                    )

    # Ordenar de mayor a menor porcentaje.
    confusiones.sort(
        key=lambda elemento: elemento[2],
        reverse=True
    )

    print("\n10 CONFUSIONES MÁS FRECUENTES")

    for real, predicha, porcentaje in confusiones[:10]:
        print(
            f"{nombres_clases[real]} -> "
            f"{nombres_clases[predicha]}: "
            f"{porcentaje * 100:.2f}%"
        )

    # Guardar resultados por clase.
    resultados = pd.DataFrame({
        "Clase": nombres_clases,
        "Recall": recall_clase
    })

    resultados["Recall (%)"] = resultados["Recall"] * 100

    resultados = resultados.drop(columns=["Recall"])

    resultados["Modelo"] = nombre

    return resultados


if __name__ == "__main__":

    os.makedirs(RUTA_ANALISIS, exist_ok=True)

    print("Cargando nombres de clases...")
    nombres_clases = cargar_nombres_clases()

    print("Cargando predicciones guardadas...")
    y_test, predicciones_a, predicciones_b = cargar_predicciones()

    resultados_a = analizar_modelo(
        "Modelo A RGB",
        y_test,
        predicciones_a,
        nombres_clases
    )

    resultados_b = analizar_modelo(
        "Modelo B RGB + Sobel",
        y_test,
        predicciones_b,
        nombres_clases
    )

    # Unir resultados de ambos modelos.
    resultados_finales = pd.concat(
        [resultados_a, resultados_b],
        ignore_index=True
    )

    ruta_csv = os.path.join(
        RUTA_ANALISIS,
        "recall_por_clase.csv"
    )

    resultados_finales.to_csv(
        ruta_csv,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("ANÁLISIS TERMINADO")
    print("=" * 60)
    print(f"Archivo guardado: {ruta_csv}")