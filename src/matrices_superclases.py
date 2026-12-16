
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import keras

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Cargar nombres oficiales
with open(
    "data/processed/clases_cifar100.json",
    "r",
    encoding="utf-8"
) as archivo:
    nombres = json.load(archivo)

superclases = nombres["coarse_label_names"]

# Cargar etiquetas reales del conjunto de prueba
(_, _), (_, y_coarse) = keras.datasets.cifar100.load_data(
    label_mode="coarse"
)

y_coarse = y_coarse.ravel()

(_, _), (_, y_fine) = keras.datasets.cifar100.load_data(
    label_mode="fine"
)

y_fine = y_fine.ravel()

# Cargar predicciones previamente guardadas
predicciones_a = np.load(
    "resultados/predicciones/predicciones_a.npy"
).ravel()

predicciones_b = np.load(
    "resultados/predicciones/predicciones_b.npy"
).ravel()

# Crear correspondencia entre las 100 clases y las 20 superclases
correspondencia = np.zeros(100, dtype=int)

for clase in range(100):
    indices = np.where(y_fine == clase)[0]

    correspondencia[clase] = np.bincount(
        y_coarse[indices],
        minlength=20
    ).argmax()

# Convertir predicciones finas a superclases
pred_a_coarse = correspondencia[predicciones_a]
pred_b_coarse = correspondencia[predicciones_b]

# Preparar resultados
modelos = {
    "modelo_a_rgb": pred_a_coarse,
    "modelo_b_rgb_sobel": pred_b_coarse
}

os.makedirs("resultados/matrices", exist_ok=True)

# Generar matrices de confusión
for nombre, predicciones in modelos.items():

    cm = confusion_matrix(
        y_coarse,
        predicciones,
        labels=np.arange(20),
        normalize="true"
    )

    np.save(
        f"resultados/matrices/{nombre}_superclases.npy",
        cm
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=superclases
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=True,
        include_values=False
    )

    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)

    ax.set_title(
        f"Matriz de confusión por superclase: {nombre}",
        fontsize=14,
        pad=18
    )

    ax.set_xlabel("Superclase predicha", fontsize=11)
    ax.set_ylabel("Superclase real", fontsize=11)

    plt.tight_layout()

    plt.savefig(
        f"resultados/matrices/{nombre}_superclases.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Matriz por superclase generada: {nombre}")

print("\nMatrices de superclases terminadas.")
