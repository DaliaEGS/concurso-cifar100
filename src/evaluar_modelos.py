
import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np

from cargar_datos import cargar_cifar100


# Crear carpeta de resultados
os.makedirs("resultados/predicciones", exist_ok=True)

# Cargar datos de prueba
print("Cargando conjunto de prueba...")
x_train, y_train, x_test, y_test = cargar_cifar100()

# Cargar características Sobel de prueba
print("\nCargando características Sobel...")
sobel_test = np.load(
    "data/processed/x_test_sobel.npy",
    mmap_mode="r"
)

# Preparar entrada del Modelo B
x_test_b = np.concatenate(
    [x_test, sobel_test],
    axis=-1
)

# Cargar modelos entrenados
print("\nCargando modelos...")
modelo_a = keras.models.load_model(
    "resultados/modelo_a_rgb.keras"
)

modelo_b = keras.models.load_model(
    "resultados/modelo_b_rgb_sobel.keras"
)

# Evaluación del Modelo A
print("\nEvaluando Modelo A - RGB...")
loss_a, accuracy_a = modelo_a.evaluate(
    x_test, y_test, verbose=1
)

# Evaluación del Modelo B
print("\nEvaluando Modelo B - RGB + Sobel...")
loss_b, accuracy_b = modelo_b.evaluate(
    x_test_b, y_test, verbose=1
)

# Obtener predicciones
print("\nGenerando predicciones...")
predicciones_a = np.argmax(
    modelo_a.predict(x_test, verbose=1),
    axis=1
)

predicciones_b = np.argmax(
    modelo_b.predict(x_test_b, verbose=1),
    axis=1
)

# Guardar resultados
np.save(
    "resultados/predicciones/y_test.npy",
    y_test
)

np.save(
    "resultados/predicciones/predicciones_a.npy",
    predicciones_a
)

np.save(
    "resultados/predicciones/predicciones_b.npy",
    predicciones_b
)

# Mostrar comparación
print("\n" + "=" * 45)
print("RESULTADOS FINALES EN CONJUNTO DE PRUEBA")
print("=" * 45)

print("\nMODELO A - RGB")
print("Accuracy:", accuracy_a)
print("Loss:", loss_a)

print("\nMODELO B - RGB + SOBEL")
print("Accuracy:", accuracy_b)
print("Loss:", loss_b)

print("\nDiferencia de accuracy:")
print(f"{(accuracy_a - accuracy_b) * 100:.2f} puntos porcentuales")

print("\nEvaluación final terminada.")
