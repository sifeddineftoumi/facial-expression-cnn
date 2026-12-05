"""Chargement de FER-2013 avec tf.data.

Principes :
    - Le dossier `train/` est la SEULE source de l'entraînement ET de la
      validation (séparation stratifiée, reproductible).
    - Le dossier `test/` n'est lu que par `create_test_dataset`, destinée à
      l'évaluation finale. Aucune fonction d'entraînement n'y touche, et les
      gardes ci-dessous empêchent de les confondre par erreur.
    - L'ordre des classes est celui de `config.CLASS_NAMES` partout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from fer import config
from fer.dataset_check import DatasetError, list_image_files
from fer.preprocessing import encode_labels, load_example

__all__ = [
    "DatasetError",
    "TrainValData",
    "TestData",
    "collect_samples",
    "split_train_validation",
    "assert_no_overlap",
    "compute_class_counts",
    "compute_class_weights",
    "make_tf_dataset",
    "create_train_val_datasets",
    "create_test_dataset",
]


# --------------------------------------------------------------------------- #
# Collecte des échantillons (chemins + labels)
# --------------------------------------------------------------------------- #
def collect_samples(
    split_dir: Path, class_names: Sequence[str] = config.CLASS_NAMES
) -> tuple[list[str], np.ndarray]:
    """Liste les images d'un split et leur indice de classe.

    Le label d'une image est la position de son dossier parent dans
    `class_names` (donc dans `config.CLASS_NAMES` par défaut).

    Returns:
        (chemins, labels) : liste de chemins (str) et tableau int64 de même taille.

    Raises:
        DatasetError: dossier absent, classe manquante ou split sans image.
    """
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise DatasetError(
            f"Dossier introuvable : {split_dir}. Téléchargez FER-2013 (voir README.md) "
            "puis lancez `python check_dataset.py`."
        )
    missing = [name for name in class_names if not (split_dir / name).is_dir()]
    if missing:
        raise DatasetError(f"Classe(s) manquante(s) dans {split_dir} : {', '.join(missing)}")

    paths: list[str] = []
    labels: list[int] = []
    empty: list[str] = []
    for index, name in enumerate(class_names):
        files = list_image_files(split_dir / name)
        if not files:
            empty.append(name)
        paths.extend(str(p) for p in files)
        labels.extend([index] * len(files))
    if empty:
        # Une classe vide fausserait silencieusement l'apprentissage (7 sorties
        # mais seulement 6 classes réellement vues) : on refuse explicitement.
        raise DatasetError(
            f"Aucune image acceptée pour la/les classe(s) : {', '.join(empty)} (dans {split_dir})"
        )
    return paths, np.asarray(labels, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Séparation train / validation
# --------------------------------------------------------------------------- #
def assert_no_overlap(
    first: Sequence[str], second: Sequence[str], first_name: str, second_name: str
) -> None:
    """Lève DatasetError si un même chemin figure dans les deux ensembles."""
    common = set(map(str, first)) & set(map(str, second))
    if common:
        example = sorted(common)[0]
        raise DatasetError(
            f"Fuite de données : {len(common)} fichier(s) présent(s) à la fois dans "
            f"{first_name} et {second_name} (ex. : {example})"
        )


def split_train_validation(
    paths: Sequence[str],
    labels: np.ndarray,
    validation_split: float = config.VALIDATION_SPLIT,
    seed: int = config.RANDOM_SEED,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Sépare (chemins, labels) en entraînement / validation, de façon stratifiée.

    La stratification conserve les proportions de classes dans les deux
    ensembles (important : "disgust" est très minoritaire dans FER-2013).
    La séparation est faite sur les FICHIERS avant tout chargement, avec une
    graine fixe : le résultat est reproductible, et aucun fichier n'apparaît
    des deux côtés (vérifié par `assert_no_overlap`).

    Returns:
        (train_paths, val_paths, train_labels, val_labels)
    """
    if not 0.0 < validation_split < 1.0:
        raise ValueError(f"validation_split doit être dans ]0, 1[, reçu {validation_split}")
    if len(paths) != len(labels):
        raise ValueError(f"{len(paths)} chemins pour {len(labels)} labels")

    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=config.NUM_CLASSES)
    too_small = [config.CLASS_NAMES[i] for i, c in enumerate(counts) if 0 < c < 2]
    if too_small:
        raise DatasetError(
            "Séparation stratifiée impossible : moins de 2 images pour "
            f"{', '.join(too_small)}"
        )

    try:
        train_p, val_p, train_y, val_y = train_test_split(
            list(paths),
            labels,
            test_size=validation_split,
            random_state=seed,
            shuffle=True,
            stratify=labels,
        )
    except ValueError as exc:  # ex. : trop peu d'images pour la stratification
        raise DatasetError(f"Séparation train/validation impossible : {exc}") from exc

    assert_no_overlap(train_p, val_p, "l'entraînement", "la validation")
    return train_p, val_p, np.asarray(train_y), np.asarray(val_y)


# --------------------------------------------------------------------------- #
# Statistiques de classes
# --------------------------------------------------------------------------- #
def compute_class_counts(labels: np.ndarray, num_classes: int = config.NUM_CLASSES) -> np.ndarray:
    """Nombre d'échantillons par classe, dans l'ordre de `config.CLASS_NAMES`."""
    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)


def compute_class_weights(labels: np.ndarray) -> dict[int, float]:
    """Poids « équilibrés » par classe : n_total / (n_classes * n_classe).

    À calculer sur les labels d'ENTRAÎNEMENT uniquement. Utilisable plus tard
    via `model.fit(class_weight=...)` pour compenser le déséquilibre.
    """
    counts = compute_class_counts(labels)
    if np.any(counts == 0):
        empty = [config.CLASS_NAMES[i] for i in np.flatnonzero(counts == 0)]
        raise DatasetError(f"Classe(s) sans échantillon : {', '.join(empty)}")
    total = counts.sum()
    return {i: float(total / (len(counts) * c)) for i, c in enumerate(counts)}


# --------------------------------------------------------------------------- #
# tf.data
# --------------------------------------------------------------------------- #
def make_tf_dataset(
    paths: Sequence[str],
    labels: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    training: bool = False,
    seed: int = config.RANDOM_SEED,
) -> tf.data.Dataset:
    """Construit un `tf.data.Dataset` de lots (images, labels one-hot).

    Images : (batch, 48, 48, 1) float32 dans [0, 1]. Labels : (batch, 7) float32.
    Si `training` est vrai, l'ordre des chemins est mélangé à chaque époque
    AVANT le décodage (peu coûteux en mémoire) ; sinon l'ordre est fixe, ce
    qui rend validation et test déterministes.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size doit être >= 1, reçu {batch_size}")
    if len(paths) != len(labels):
        raise ValueError(f"{len(paths)} chemins pour {len(labels)} labels")
    if len(paths) == 0:
        raise DatasetError("Impossible de construire un dataset sans échantillon")

    one_hot = encode_labels(labels)
    dataset = tf.data.Dataset.from_tensor_slices((list(map(str, paths)), one_hot))
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True
        )
    dataset = dataset.map(load_example, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    return dataset.prefetch(tf.data.AUTOTUNE)


@dataclass(frozen=True)
class TrainValData:
    """Ensembles d'entraînement et de validation issus du dossier `train/`."""

    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    train_paths: list[str]
    val_paths: list[str]
    train_labels: np.ndarray
    val_labels: np.ndarray

    @property
    def class_weights(self) -> dict[int, float]:
        """Poids de classe calculés sur l'entraînement seul."""
        return compute_class_weights(self.train_labels)


@dataclass(frozen=True)
class TestData:
    """Ensemble de test (dossier `test/`), réservé à l'évaluation finale."""

    __test__ = False  # empêche pytest de collecter cette classe comme un test

    test_ds: tf.data.Dataset
    test_paths: list[str]
    test_labels: np.ndarray


def _same_location(first: Path, second: Path) -> bool:
    return Path(first).resolve() == Path(second).resolve()


def create_train_val_datasets(
    train_dir: Path = config.TRAIN_DIR,
    batch_size: int = config.BATCH_SIZE,
    validation_split: float = config.VALIDATION_SPLIT,
    seed: int = config.RANDOM_SEED,
) -> TrainValData:
    """Crée les datasets d'entraînement et de validation depuis `train/` UNIQUEMENT.

    Raises:
        DatasetError: si `train_dir` est le dossier de test, est absent ou incomplet.
    """
    if _same_location(train_dir, config.TEST_DIR):
        raise DatasetError(
            "Le dossier de test ne peut pas servir à l'entraînement ou à la validation."
        )
    paths, labels = collect_samples(train_dir)
    train_p, val_p, train_y, val_y = split_train_validation(
        paths, labels, validation_split=validation_split, seed=seed
    )
    return TrainValData(
        train_ds=make_tf_dataset(train_p, train_y, batch_size, training=True, seed=seed),
        val_ds=make_tf_dataset(val_p, val_y, batch_size, training=False),
        train_paths=train_p,
        val_paths=val_p,
        train_labels=train_y,
        val_labels=val_y,
    )


def create_test_dataset(
    test_dir: Path = config.TEST_DIR,
    batch_size: int = config.BATCH_SIZE,
) -> TestData:
    """Crée le dataset de test depuis `test/`, sans mélange (évaluation finale).

    À n'utiliser que pour mesurer le modèle final : jamais pour entraîner,
    choisir des hyperparamètres ni arrêter l'entraînement.

    Raises:
        DatasetError: si `test_dir` est le dossier d'entraînement, est absent ou incomplet.
    """
    if _same_location(test_dir, config.TRAIN_DIR):
        raise DatasetError("Le dossier d'entraînement ne peut pas servir de jeu de test.")
    paths, labels = collect_samples(test_dir)
    return TestData(
        test_ds=make_tf_dataset(paths, labels, batch_size, training=False),
        test_paths=paths,
        test_labels=labels,
    )
