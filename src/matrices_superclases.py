
import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Cargar etiquetas de superclase del conjunto de prueba
(_, _), (_, y_coarse) = keras.datasets.cifar100.load_data(
    label_mode="coarse"
)

y_coarse = y_coarse.ravel()

# Cargar predicciones ya guardadas
predicciones_a = np.load(
    "resultados/predicciones/predicciones_a.npy"
)
predicciones_b = np.load(
    "resultados/predicciones/predicciones_b.npy"
)

# Cargar etiquetas finas y convertir cada predicción
# a su superclase correspondiente.
(_, _), (_, y_fine) = keras.datasets.cifar100.load_data(
    label_mode="fine"
)
y_fine = y_fine.ravel()

# Obtener la correspondencia entre clase fina y superclase
correspondencia = np.zeros(100, dtype=int)

for clase in range(100):
    indices = np.where(y_fine == clase)[0]
    correspondencia[clase] = np.bincount(
        y_coarse[indices], minlength=20
    ).argmax()

# Convertir predicciones a superclases
pred_a_coarse = correspondencia[predicciones_a]
pred_b_coarse = correspondencia[predicciones_b]

superclases = np.arange(20)

os.makedirs("resultados/matrices", exist_ok=True)

modelos = {
    "modelo_a_rgb": pred_a_coarse,
    "modelo_b_rgb_sobel": pred_b_coarse
}

for nombre, predicciones in modelos.items():

    cm = confusion_matrix(
        y_coarse,
        predicciones,
        labels=superclases,
        normalize="true"
    )

    np.save(
        f"resultados/matrices/{nombre}_superclases.npy",
        cm
    )

    fig, ax = plt.subplots(figsize=(14, 12))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=superclases
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation="vertical",
        values_format=".2f"
    )

    ax.set_title(f"Matriz de confusión por superclase: {nombre}")
    ax.set_xlabel("Superclase predicha")
    ax.set_ylabel("Superclase real")

    plt.tight_layout()

    plt.savefig(
        f"resultados/matrices/{nombre}_superclases.png",
        dpi=200
    )

    plt.close()

    print(f"Matriz por superclase generada: {nombre}")

print("\nProceso terminado.")
