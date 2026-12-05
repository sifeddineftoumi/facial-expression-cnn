"""Prétraitement des images : source de vérité UNIQUE de la normalisation.

Contrat d'entrée du modèle (voir fer/model.py) :
    tenseur float32 de forme (batch, 48, 48, 1), valeurs dans [0, 1].

Deux chemins mènent à ce contrat et DOIVENT rester équivalents :
    - `load_image(path)`        : fichier -> tenseur (pipeline tf.data, entraînement) ;
    - `preprocess_array(array)` : tableau NumPy -> tableau (tests, démo webcam).
Les deux passent par les mêmes fonctions `to_grayscale`/`resize_image` de
TensorFlow et par `normalize_pixels` ; un test vérifie leur équivalence.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from fer import config


def normalize_pixels(image: tf.Tensor) -> tf.Tensor:
    """Convertit des pixels 0..255 en float32 dans [0, 1].

    C'est la SEULE normalisation du projet : le modèle ne contient pas de
    couche de mise à l'échelle, pour ne pas normaliser deux fois.
    """
    return tf.cast(image, tf.float32) / config.PIXEL_MAX


def resize_image(image: tf.Tensor) -> tf.Tensor:
    """Redimensionne à `config.IMAGE_SIZE` (bilinéaire, anti-crénelage activé).

    Pour une image déjà en 48x48 (cas de FER-2013), l'opération est neutre
    (vérifié par un test). L'anti-crénelage améliore la qualité lorsqu'on
    réduit fortement une image (recadrage de visage webcam, par exemple).
    """
    return tf.image.resize(
        tf.cast(image, tf.float32), config.IMAGE_SIZE, method="bilinear", antialias=True
    )


def load_image(path: tf.Tensor) -> tf.Tensor:
    """Lit un fichier image et retourne un tenseur (48, 48, 1) float32 dans [0, 1].

    Compatible `tf.data` (opérations de graphe uniquement). Les images couleur
    sont converties en niveaux de gris par le décodeur (channels=1).
    """
    contents = tf.io.read_file(path)
    image = tf.io.decode_image(contents, channels=1, expand_animations=False)
    image.set_shape([None, None, config.IMAGE_CHANNELS])  # hauteur/largeur inconnues
    image = resize_image(image)
    image = tf.ensure_shape(image, config.INPUT_SHAPE)
    return normalize_pixels(image)


def load_example(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Fonction `map` de tf.data : (chemin, label one-hot) -> (image, label)."""
    return load_image(path), label


def encode_labels(labels: np.ndarray, num_classes: int = config.NUM_CLASSES) -> np.ndarray:
    """Encode des indices entiers en vecteurs one-hot float32 (n, num_classes)."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError(f"labels doit être un vecteur 1D, reçu une forme {labels.shape}")
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(
            f"indices de classe hors de [0, {num_classes - 1}] : "
            f"min={labels.min()}, max={labels.max()}"
        )
    return np.eye(num_classes, dtype=np.float32)[labels.astype(np.int64)]


def preprocess_array(image: np.ndarray, channel_order: str = "rgb") -> np.ndarray:
    """Prétraite UNE image NumPy et retourne un tableau (48, 48, 1) float32 dans [0, 1].

    Args:
        image: tableau (H, W), (H, W, 1), (H, W, 3) ou (H, W, 4) de pixels
            dans [0, 255] (uint8 ou flottants). Un canal alpha éventuel est ignoré.
        channel_order: "rgb" ou "bgr" pour les images couleur. OpenCV (webcam)
            fournit du BGR ; passer "bgr" dans ce cas.

    Raises:
        ValueError: forme invalide, image vide, valeurs hors [0, 255],
            ou `channel_order` inconnu.
    """
    if channel_order not in ("rgb", "bgr"):
        raise ValueError(f"channel_order doit valoir 'rgb' ou 'bgr', reçu {channel_order!r}")
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image vide")
    if array.ndim == 2:
        array = array[..., np.newaxis]
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        raise ValueError(
            "forme d'image non supportée : attendu (H, W), (H, W, 1), (H, W, 3) ou "
            f"(H, W, 4), reçu {array.shape}"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"type de pixels non numérique : {array.dtype}")
    if not np.all(np.isfinite(array)) or array.min() < 0 or array.max() > config.PIXEL_MAX:
        raise ValueError(f"les pixels doivent être finis et dans [0, {config.PIXEL_MAX:g}]")

    tensor = tf.convert_to_tensor(array, dtype=tf.float32)
    channels = array.shape[-1]
    if channels == 4:
        tensor = tensor[..., :3]  # ignore alpha
        channels = 3
    if channels == 3:
        if channel_order == "bgr":
            tensor = tf.reverse(tensor, axis=[-1])
        tensor = tf.image.rgb_to_grayscale(tensor)
    tensor = resize_image(tensor)
    tensor = tf.ensure_shape(tensor, config.INPUT_SHAPE)
    return normalize_pixels(tensor).numpy()


def add_batch_dimension(image: np.ndarray) -> np.ndarray:
    """(48, 48, 1) -> (1, 48, 48, 1), la forme attendue par `model.predict`."""
    if image.shape != config.INPUT_SHAPE:
        raise ValueError(f"forme attendue {config.INPUT_SHAPE}, reçue {image.shape}")
    return image[np.newaxis, ...]
