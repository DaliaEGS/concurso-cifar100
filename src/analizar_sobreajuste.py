import os
import numpy as np
import matplotlib.pyplot as plt


RUTA = "resultados"
CARPETA_GRAFICAS = "resultados/analisis/sobreajuste"


def cargar_historial(nombre):
    ruta = os.path.join(
        RUTA,
        f"historial_{nombre}.npy"
    )

    historial = np.load(
        ruta,
        allow_pickle=True
    ).item()

    return historial


def analizar_modelo(nombre, historial):

    accuracy = historial["accuracy"]
    val_accuracy = historial["val_accuracy"]

    loss = historial["loss"]
    val_loss = historial["val_loss"]

    epocas = np.arange(1, len(accuracy) + 1)

    # Resultados de la última época
    acc_final = accuracy[-1]
    val_acc_final = val_accuracy[-1]

    loss_final = loss[-1]
    val_loss_final = val_loss[-1]

    # Diferencia entre entrenamiento y validación
    brecha_accuracy = acc_final - val_acc_final
    brecha_loss = val_loss_final - loss_final

    # Mejor época según accuracy de validación
    mejor_epoca_acc = np.argmax(val_accuracy) + 1
    mejor_accuracy = np.max(val_accuracy)

    # Mejor época según loss de validación
    mejor_epoca_loss = np.argmin(val_loss) + 1
    mejor_loss = np.min(val_loss)

    print("\n" + "=" * 60)
    print(f"ANÁLISIS DE SOBREAJUSTE: {nombre.upper()}")
    print("=" * 60)

    print(f"Épocas entrenadas: {len(accuracy)}")

    print("\nRESULTADOS DE LA ÚLTIMA ÉPOCA")
    print(f"Accuracy entrenamiento: {acc_final * 100:.2f}%")
    print(f"Accuracy validación:    {val_acc_final * 100:.2f}%")
    print(f"Loss entrenamiento:    {loss_final:.4f}")
    print(f"Loss validación:       {val_loss_final:.4f}")

    print("\nBRECHAS")
    print(f"Diferencia de accuracy: {brecha_accuracy * 100:.2f} puntos porcentuales")
    print(f"Diferencia de loss:     {brecha_loss:.4f}")

    print("\nMEJORES RESULTADOS DE VALIDACIÓN")
    print(
        f"Mejor accuracy: {mejor_accuracy * 100:.2f}% "
        f"(época {mejor_epoca_acc})"
    )
    print(
        f"Menor loss: {mejor_loss:.4f} "
        f"(época {mejor_epoca_loss})"
    )

    # Gráficas
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))

    ejes[0].plot(
        epocas,
        accuracy,
        label="Entrenamiento"
    )
    ejes[0].plot(
        epocas,
        val_accuracy,
        label="Validación"
    )
    ejes[0].set_title("Accuracy")
    ejes[0].set_xlabel("Época")
    ejes[0].set_ylabel("Accuracy")
    ejes[0].legend()
    ejes[0].grid(True)

    ejes[1].plot(
        epocas,
        loss,
        label="Entrenamiento"
    )
    ejes[1].plot(
        epocas,
        val_loss,
        label="Validación"
    )
    ejes[1].set_title("Loss")
    ejes[1].set_xlabel("Época")
    ejes[1].set_ylabel("Loss")
    ejes[1].legend()
    ejes[1].grid(True)

    fig.suptitle(
        f"Curvas de aprendizaje - {nombre}"
    )

    plt.tight_layout()

    os.makedirs(CARPETA_GRAFICAS, exist_ok=True)

    archivo = os.path.join(
        CARPETA_GRAFICAS,
        f"{nombre}.png"
    )

    plt.savefig(
        archivo,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nGráfica guardada: {archivo}")


if __name__ == "__main__":

    historial_a = cargar_historial("modelo_a_rgb")
    historial_b = cargar_historial("modelo_b_rgb_sobel")

    analizar_modelo(
        "modelo_a_rgb",
        historial_a
    )

    analizar_modelo(
        "modelo_b_rgb_sobel",
        historial_b
    )

    print("\nAnálisis de sobreajuste terminado.")