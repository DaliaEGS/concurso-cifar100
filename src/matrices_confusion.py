
import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Crear carpeta
os.makedirs("resultados/matrices", exist_ok=True)


# Cargar etiquetas reales
y_test = np.load(
    "resultados/predicciones/y_test.npy"
).ravel()

# Cargar predicciones
predicciones_a = np.load(
    "resultados/predicciones/predicciones_a.npy"
).ravel()

predicciones_b = np.load(
    "resultados/predicciones/predicciones_b.npy"
).ravel()


# Verificar dimensiones
assert len(y_test) == 10000
assert len(predicciones_a) == 10000
assert len(predicciones_b) == 10000

# Definir las 100 clases
clases = np.arange(100)


# Modelos
modelos = {
    "modelo_a_rgb": predicciones_a,
    "modelo_b_rgb_sobel": predicciones_b
}


# Generar matrices
for nombre, predicciones in modelos.items():

    cm = confusion_matrix(
        y_test,
        predicciones,
        labels=clases,
        normalize="true"
    )

    # Guardar matriz numérica
    np.save(
        f"resultados/matrices/{nombre}.npy",
        cm
    )

    # Crear gráfica
    fig, ax = plt.subplots(figsize=(20, 18))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=clases
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation="vertical",
        colorbar=True,
        values_format=".2f"
    )

    ax.set_title(
        f"Matriz de confusión normalizada: {nombre}"
    )

    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    plt.tight_layout()

    plt.savefig(
        f"resultados/matrices/{nombre}.png",
        dpi=200
    )

    plt.close()

    print(f"Matriz generada: {nombre}")


print("\nMatrices de confusión terminadas.")
