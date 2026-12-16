def visualizar_imagenes(x_train, y_train):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))

    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i])
        plt.title(f"Clase: {y_train[i][0]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()