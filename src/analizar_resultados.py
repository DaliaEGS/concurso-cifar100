
import numpy as np
import pandas as pd

modelos = {
    "Modelo A - RGB": "resultados/matrices/modelo_a_rgb_superclases.npy",
    "Modelo B - RGB + Sobel": "resultados/matrices/modelo_b_rgb_sobel_superclases.npy"
}

resultados = {}

for nombre, ruta in modelos.items():
    matriz = np.load(ruta)

    accuracy_clase = np.diag(matriz)

    resultados[nombre] = accuracy_clase

    print(f"\n{nombre}")
    print("5 mejores superclases:")
    for i in np.argsort(accuracy_clase)[-5:][::-1]:
        print(f"Superclase {i}: {accuracy_clase[i] * 100:.2f}%")

    print("\n5 peores superclases:")
    for i in np.argsort(accuracy_clase)[:5]:
        print(f"Superclase {i}: {accuracy_clase[i] * 100:.2f}%")

    errores = matriz.copy()
    np.fill_diagonal(errores, 0)

    pares = [
        (errores[i, j], i, j)
        for i in range(20)
        for j in range(20)
        if i != j
    ]

    print("\n5 confusiones más frecuentes:")
    for valor, real, predicha in sorted(pares, reverse=True)[:5]:
        print(
            f"Real: {real} -> Predicha: {predicha}: "
            f"{valor * 100:.2f}%"
        )

# Comparación directa
comparacion = pd.DataFrame(resultados)
comparacion["Diferencia B-A"] = (
    comparacion["Modelo B - RGB + Sobel"]
    - comparacion["Modelo A - RGB"]
)

comparacion.to_csv(
    "resultados/comparacion_superclases.csv",
    index_label="Superclase"
)

print("\nComparación guardada correctamente.")
