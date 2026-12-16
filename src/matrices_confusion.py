
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# Cargar nombres oficiales
with open(
    "data/processed/clases_cifar100.json",
    "r",
    encoding="utf-8"
) as archivo:
    nombres = json.load(archivo)

clases = nombres["fine_label_names"]
superclases = nombres["coarse_label_names"]

# Cargar orden y correspondencia
with open(
    "data/processed/orden_clases.json",
    "r",
    encoding="utf-8"
) as archivo:
    datos_orden = json.load(archivo)

orden = np.array(datos_orden["orden_clases"])

correspondencia = datos_orden["correspondencia"]

# Cargar etiquetas y predicciones guardadas
y_test = np.load(
    "resultados/predicciones/y_test.npy"
).ravel()

predicciones_a = np.load(
    "resultados/predicciones/predicciones_a.npy"
).ravel()

predicciones_b = np.load(
    "resultados/predicciones/predicciones_b.npy"
).ravel()

assert len(clases) == 100
assert len(superclases) == 20
assert len(orden) == 100
assert len(y_test) == 10000

os.makedirs("resultados/matrices", exist_ok=True)

modelos = {
    "modelo_a_rgb": predicciones_a,
    "modelo_b_rgb_sobel": predicciones_b
}

# Calcular límites de cada superclase
limites = []
posicion = 0

for i in range(20):
    cantidad = sum(
        1 for clase in orden
        if int(correspondencia[str(int(clase))]["superclase_id"]) == i
    )

    limites.append((posicion, posicion + cantidad))
    posicion += cantidad

# Generar matrices agrupadas
for nombre, predicciones in modelos.items():

    cm = confusion_matrix(
        y_test,
        predicciones,
        labels=np.arange(100),
        normalize="true"
    )

    # Reordenar filas y columnas
    cm_ordenada = cm[np.ix_(orden, orden)]

    np.save(
        f"resultados/matrices/{nombre}_agrupada.npy",
        cm_ordenada
    )

    etiquetas = [clases[i] for i in orden]

    fig, ax = plt.subplots(figsize=(25, 23))

    imagen = ax.imshow(
        cm_ordenada,
        interpolation="nearest",
        cmap="Blues",
        aspect="auto"
    )

    fig.colorbar(imagen, ax=ax, label="Proporción")

    # Etiquetas de clases
    posiciones = np.arange(100)

    ax.set_xticks(posiciones)
    ax.set_yticks(posiciones)

    ax.set_xticklabels(
        etiquetas,
        rotation=90,
        fontsize=6
    )

    ax.set_yticklabels(
        etiquetas,
        fontsize=6
    )

    # Separadores y nombres de superclases
    for i, (inicio, fin) in enumerate(limites):

        centro = (inicio + fin - 1) / 2

        ax.axhline(
            fin - 0.5,
            color="red",
            linewidth=0.8
        )

        ax.axvline(
            fin - 0.5,
            color="red",
            linewidth=0.8
        )

        ax.text(
            centro,
            -2.5,
            superclases[i],
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=45
        )

    ax.set_xlim(-0.5, 99.5)
    ax.set_ylim(99.5, -0.5)

    ax.set_title(
        f"Matriz de confusión agrupada por superclases: {nombre}",
        fontsize=14,
        pad=45
    )

    ax.set_xlabel("Clase predicha", fontsize=11)
    ax.set_ylabel("Clase real", fontsize=11)

    plt.tight_layout()

    plt.savefig(
        f"resultados/matrices/{nombre}_agrupada.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Matriz agrupada generada: {nombre}")

print("\nMatrices agrupadas terminadas.")
