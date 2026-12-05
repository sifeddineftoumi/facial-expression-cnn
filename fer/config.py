"""Configuration centralisée du projet.

Toutes les valeurs partagées entre les modules (chemins, taille des images,
classes, hyperparamètres du modèle...) sont définies ICI, et uniquement ici.
Aucun autre fichier ne doit redéfinir ces constantes : il doit les importer.

Ce module n'importe ni TensorFlow ni OpenCV : il reste léger et sans effet de
bord (hormis la réduction du bruit des logs TensorFlow, voir plus bas).
"""

from __future__ import annotations

import os
from pathlib import Path

# Réduit les logs C++ de TensorFlow (0 = tout, 2 = sans INFO). `setdefault`
# respecte une valeur déjà définie par l'utilisateur. Doit précéder l'import
# de TensorFlow, ce qui est le cas car tous les modules passent par ce fichier.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# --------------------------------------------------------------------------- #
# Chemins (relatifs à la racine du projet, donc indépendants du dossier courant)
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
FER_DIR: Path = DATA_DIR / "fer2013"
TRAIN_DIR: Path = FER_DIR / "train"
TEST_DIR: Path = FER_DIR / "test"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
IMAGE_HEIGHT: int = 48
IMAGE_WIDTH: int = 48
IMAGE_CHANNELS: int = 1  # niveaux de gris
IMAGE_SIZE: tuple[int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH)
INPUT_SHAPE: tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)

# Extensions acceptées (minuscules, avec le point). Ce sont exactement les
# formats que `tf.io.decode_image` sait lire (JPEG, PNG, BMP).
ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")

# Valeur maximale d'un pixel 8 bits : la normalisation divise par cette valeur,
# les pixels sont donc ramenés dans [0, 1].
PIXEL_MAX: float = 255.0

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
# ORDRE ALPHABÉTIQUE : c'est l'ordre des sous-dossiers de FER-2013 et celui
# qu'utilise Keras (`image_dataset_from_directory`). L'indice d'une classe est
# sa position dans ce tuple. Ne JAMAIS réordonner : le modèle entraîné, la
# matrice de confusion et la démo webcam s'appuient tous sur cet ordre.
CLASS_NAMES: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

# --------------------------------------------------------------------------- #
# Données / entraînement
# --------------------------------------------------------------------------- #
BATCH_SIZE: int = 64
VALIDATION_SPLIT: float = 0.2  # part du dossier train réservée à la validation
RANDOM_SEED: int = 42  # séparation train/val, mélange, initialisation du modèle

# Rapport max/min d'effectifs au-delà duquel le rapport signale un déséquilibre.
IMBALANCE_WARNING_RATIO: float = 5.0

# --------------------------------------------------------------------------- #
# Modèle CNN
# --------------------------------------------------------------------------- #
CONV_FILTERS: tuple[int, ...] = (32, 64, 128, 256)  # un bloc par valeur
CONVS_PER_BLOCK: int = 2  # Conv-BN-ReLU répétés dans chaque bloc
KERNEL_SIZE: int = 3
CONV_DROPOUT: float = 0.25  # Dropout après chaque bloc convolutif
DENSE_UNITS: int = 256
DENSE_DROPOUT: float = 0.5
L2_WEIGHT_DECAY: float = 1e-4
USE_GLOBAL_AVERAGE_POOLING: bool = True  # False -> Flatten
MODEL_NAME: str = "fer_cnn"

LEARNING_RATE: float = 1e-3
LOSS: str = "categorical_crossentropy"  # labels encodés en one-hot
METRICS: tuple[str, ...] = ("accuracy",)
