
import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import matplotlib.pyplot as plt


os.makedirs("resultados/graficas", exist_ok=True)


# Cargar historiales
historial_a = np.load(
    "resultados/historial_modelo_a_rgb.npy",
    allow_pickle=True
).item()

historial_b = np.load(
    "resultados/historial_modelo_b_rgb_sobel.npy",
    allow_pickle=True
).item()


# Comparar accuracy
plt.figure(figsize=(10, 5))

plt.plot(historial_a["accuracy"], label="Modelo A - RGB")
plt.plot(historial_a["val_accuracy"], label="Validación A")

plt.plot(historial_b["accuracy"], label="Modelo B - RGB + Sobel")
plt.plot(historial_b["val_accuracy"], label="Validación B")

plt.title("Comparación de Accuracy")
plt.xlabel("Época")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig("resultados/graficas/comparacion_accuracy.png")
plt.show()


# Comparar loss
plt.figure(figsize=(10, 5))

plt.plot(historial_a["loss"], label="Modelo A - RGB")
plt.plot(historial_a["val_loss"], label="Validación A")

plt.plot(historial_b["loss"], label="Modelo B - RGB + Sobel")
plt.plot(historial_b["val_loss"], label="Validación B")

plt.title("Comparación de Loss")
plt.xlabel("Época")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig("resultados/graficas/comparacion_loss.png")
plt.show()


print("\nRESULTADOS FINALES DE VALIDACIÓN")

print("Modelo A:")
print("Accuracy:", historial_a["val_accuracy"][-1])
print("Loss:", historial_a["val_loss"][-1])

print("\nModelo B:")
print("Accuracy:", historial_b["val_accuracy"][-1])
print("Loss:", historial_b["val_loss"][-1])
