"""Modèle CNN pour la classification des expressions faciales (FER-2013).

Contrat :
    entrée  : (batch, 48, 48, 1) float32, pixels DÉJÀ normalisés dans [0, 1]
              par fer.preprocessing (le modèle ne re-normalise pas) ;
    sortie  : (batch, 7) probabilités (softmax), dans l'ordre de config.CLASS_NAMES.

Architecture (4 blocs, 1 242 919 paramètres avec les valeurs par défaut) :

    Entrée 48x48x1
    Bloc 1 : [Conv 3x3 (32)  -> BN -> ReLU] x2 -> MaxPool 2x2 -> Dropout   -> 24x24
    Bloc 2 : [Conv 3x3 (64)  -> BN -> ReLU] x2 -> MaxPool 2x2 -> Dropout   -> 12x12
    Bloc 3 : [Conv 3x3 (128) -> BN -> ReLU] x2 -> MaxPool 2x2 -> Dropout   ->  6x6
    Bloc 4 : [Conv 3x3 (256) -> BN -> ReLU] x2 -> MaxPool 2x2 -> Dropout   ->  3x3
    GlobalAveragePooling2D (ou Flatten)
    Dense (256) -> BN -> ReLU -> Dropout
    Dense (7, softmax)
"""

from __future__ import annotations

from typing import Sequence

import keras
from keras import layers, regularizers

from fer import config


def set_global_seed(seed: int = config.RANDOM_SEED) -> None:
    """Fixe les graines Python, NumPy et TensorFlow (initialisation, dropout...)."""
    keras.utils.set_random_seed(seed)


def _conv_bn_relu(
    x, filters: int, kernel_size: int, l2_weight_decay: float, name: str
):
    """Conv2D -> BatchNormalization -> ReLU.

    - Conv2D (padding "same") : extrait des motifs locaux (bords, yeux, bouche) sans
      réduire la taille ; `use_bias=False` car BatchNormalization ajoute son propre
      décalage (le biais serait redondant).
    - BatchNormalization : stabilise et accélère l'apprentissage, régularise un peu.
    - ReLU : non-linéarité simple et efficace.
    - Initialisation He (adaptée à ReLU) et régularisation L2 légère sur les poids.
    """
    x = layers.Conv2D(
        filters,
        kernel_size,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(l2_weight_decay),
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.Activation("relu", name=f"{name}_relu")(x)


def _validate_arguments(
    input_shape: Sequence[int],
    num_classes: int,
    conv_filters: Sequence[int],
    convs_per_block: int,
    kernel_size: int,
    conv_dropout: float,
    dense_units: int,
    dense_dropout: float,
    l2_weight_decay: float,
) -> None:
    if len(input_shape) != 3 or any(int(d) < 1 for d in input_shape):
        raise ValueError(f"input_shape doit être (hauteur, largeur, canaux) > 0, reçu {input_shape}")
    if num_classes < 2:
        raise ValueError(f"num_classes doit être >= 2, reçu {num_classes}")
    if len(conv_filters) == 0 or any(int(f) < 1 for f in conv_filters):
        raise ValueError(f"conv_filters doit contenir des entiers > 0, reçu {conv_filters}")
    if convs_per_block < 1 or kernel_size < 1 or dense_units < 1:
        raise ValueError("convs_per_block, kernel_size et dense_units doivent être >= 1")
    for name, rate in (("conv_dropout", conv_dropout), ("dense_dropout", dense_dropout)):
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"{name} doit être dans [0, 1[, reçu {rate}")
    if l2_weight_decay < 0:
        raise ValueError(f"l2_weight_decay doit être >= 0, reçu {l2_weight_decay}")
    reduction = 2 ** len(conv_filters)
    if min(input_shape[0], input_shape[1]) < reduction:
        raise ValueError(
            f"Image {input_shape[:2]} trop petite pour {len(conv_filters)} blocs "
            f"(chaque bloc divise la taille par 2 ; minimum {reduction} pixels)"
        )


def build_cnn(
    input_shape: Sequence[int] = config.INPUT_SHAPE,
    num_classes: int = config.NUM_CLASSES,
    conv_filters: Sequence[int] = config.CONV_FILTERS,
    convs_per_block: int = config.CONVS_PER_BLOCK,
    kernel_size: int = config.KERNEL_SIZE,
    conv_dropout: float = config.CONV_DROPOUT,
    dense_units: int = config.DENSE_UNITS,
    dense_dropout: float = config.DENSE_DROPOUT,
    l2_weight_decay: float = config.L2_WEIGHT_DECAY,
    use_global_average_pooling: bool = config.USE_GLOBAL_AVERAGE_POOLING,
    name: str = config.MODEL_NAME,
) -> keras.Model:
    """Construit (sans compiler) le CNN décrit dans la docstring du module.

    Choix architecturaux :
      - Blocs de deux convolutions 3x3 : deux 3x3 empilées couvrent un champ
        récepteur 5x5 avec moins de paramètres qu'une 5x5 et une non-linéarité
        de plus (principe VGG).
      - Filtres croissants (32 -> 256) pendant que la résolution diminue : on passe
        de motifs simples (contours) à des motifs complexes (parties du visage).
      - MaxPooling 2x2 : réduit la résolution et apporte une tolérance aux petits
        décalages ; le Dropout après chaque bloc limite le sur-apprentissage
        (FER-2013 est petit et bruité).
      - GlobalAveragePooling2D plutôt que Flatten (par défaut) : beaucoup moins de
        paramètres (256 au lieu de 3x3x256 = 2304 entrées pour la couche dense) donc
        moins de sur-apprentissage. `use_global_average_pooling=False` donne Flatten.
      - Dense 256 + BN + Dropout 0,5 : combine les caractéristiques avant la décision.
      - Softmax à 7 sorties : distribution de probabilités sur les 7 expressions.
    """
    _validate_arguments(
        input_shape, num_classes, conv_filters, convs_per_block, kernel_size,
        conv_dropout, dense_units, dense_dropout, l2_weight_decay,
    )

    inputs = keras.Input(shape=tuple(input_shape), name="image")
    x = inputs
    for block, filters in enumerate(conv_filters, start=1):
        for conv in range(1, convs_per_block + 1):
            x = _conv_bn_relu(
                x, filters, kernel_size, l2_weight_decay, name=f"block{block}_{conv}"
            )
        x = layers.MaxPooling2D(pool_size=2, name=f"block{block}_pool")(x)
        if conv_dropout > 0:
            x = layers.Dropout(conv_dropout, name=f"block{block}_dropout")(x)

    if use_global_average_pooling:
        x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    else:
        x = layers.Flatten(name="flatten")(x)

    x = layers.Dense(
        dense_units,
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(l2_weight_decay),
        name="dense",
    )(x)
    x = layers.BatchNormalization(name="dense_bn")(x)
    x = layers.Activation("relu", name="dense_relu")(x)
    if dense_dropout > 0:
        x = layers.Dropout(dense_dropout, name="dense_dropout")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)


def compile_model(
    model: keras.Model, learning_rate: float = config.LEARNING_RATE
) -> keras.Model:
    """Compile le modèle : Adam + entropie croisée catégorielle + exactitude.

    `categorical_crossentropy` correspond à des labels one-hot et à une sortie
    softmax, ce que produisent respectivement fer.dataset et build_cnn.
    """
    if learning_rate <= 0:
        raise ValueError(f"learning_rate doit être > 0, reçu {learning_rate}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=config.LOSS,
        metrics=list(config.METRICS),
    )
    return model


def build_compiled_model(**kwargs) -> keras.Model:
    """Raccourci : `compile_model(build_cnn(**kwargs))`."""
    learning_rate = kwargs.pop("learning_rate", config.LEARNING_RATE)
    return compile_model(build_cnn(**kwargs), learning_rate=learning_rate)


if __name__ == "__main__":  # python -m fer.model : affiche le résumé du modèle
    build_compiled_model().summary()
