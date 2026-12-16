import numpy as np
from skimage.color import rgb2gray
from skimage.filters import sobel


def extraer_sobel(imagenes):
    caracteristicas = []

    for imagen in imagenes:
        gris = rgb2gray(imagen)
        bordes = sobel(gris)
        caracteristicas.append(bordes)

    caracteristicas = np.array(
        caracteristicas, dtype=np.float32
    )

    return caracteristicas[..., np.newaxis]