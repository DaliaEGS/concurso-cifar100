
import json
import tarfile
import pickle
from pathlib import Path

# Localizar metadatos oficiales de CIFAR-100
ruta = (
    Path.home()
    / ".keras"
    / "datasets"
    / "cifar-100-python-target_archive"
)

with tarfile.open(ruta) as archivo:
    meta = pickle.load(
        archivo.extractfile("cifar-100-python/meta"),
        encoding="bytes"
    )

# Obtener nombres oficiales
clases_finas = [
    nombre.decode()
    for nombre in meta[b"fine_label_names"]
]

superclases = [
    nombre.decode()
    for nombre in meta[b"coarse_label_names"]
]

# Cargar etiquetas del conjunto de entrenamiento
with tarfile.open(ruta) as archivo:
    train = pickle.load(
        archivo.extractfile("cifar-100-python/train"),
        encoding="bytes"
    )

etiquetas_finas = train[b"fine_labels"]
etiquetas_coarse = train[b"coarse_labels"]

# Crear correspondencia
correspondencia = {}

for clase in range(100):
    indices = [
        i for i, etiqueta in enumerate(etiquetas_finas)
        if etiqueta == clase
    ]

    etiqueta_coarse = etiquetas_coarse[indices[0]]

    correspondencia[clase] = {
        "clase_fina": clases_finas[clase],
        "superclase_id": etiqueta_coarse,
        "superclase": superclases[etiqueta_coarse]
    }

# Ordenar por superclase y después por clase fina
orden = sorted(
    correspondencia.keys(),
    key=lambda i: (
        correspondencia[i]["superclase_id"],
        correspondencia[i]["clase_fina"]
    )
)

# Guardar correspondencia y orden
resultado = {
    "correspondencia": correspondencia,
    "orden_clases": orden
}

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

with open(
    "data/processed/orden_clases.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(
        resultado,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("Correspondencia creada correctamente.")
print("Clases finas:", len(clases_finas))
print("Superclases:", len(superclases))
print("Orden de clases:", len(orden))
