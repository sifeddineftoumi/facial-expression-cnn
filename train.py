"""Script d'entraînement du CNN FER-2013.

Usage (depuis la racine du projet, environnement virtuel activé) :

    python .\\train.py --epochs 1            # test rapide (1 époque)
    python .\\train.py --epochs 50 --batch-size 64

Ce script ne contient AUCUNE logique de données ni de modèle : il assemble les
briques déjà écrites et testées.

    fer.config   -> chemins, graine, taille de lot, taux d'apprentissage
    fer.dataset  -> séparation train/validation stratifiée, tf.data, poids de classe
    fer.model    -> architecture CNN + compilation (Adam, entropie croisée)

Règle absolue : le dossier `test/` n'est JAMAIS lu ici. Il est réservé à
l'évaluation finale (future étape `evaluate.py`).
"""

from __future__ import annotations

# `fer.config` doit être importé AVANT TensorFlow/Keras : il règle le niveau de
# logs de TensorFlow (TF_CPP_MIN_LOG_LEVEL) à l'import.
from fer import config  # isort: skip

import argparse
import re
import sys
import time
from pathlib import Path

import keras

from fer.dataset import DatasetError, TrainValData, compute_class_counts, create_train_val_datasets
from fer.model import build_compiled_model, set_global_seed

# --------------------------------------------------------------------------- #
# Réglages propres à l'entraînement (non partagés avec les autres modules)
# --------------------------------------------------------------------------- #
DEFAULT_EPOCHS: int = 50  # plafond : EarlyStopping arrêtera avant si le modèle stagne
DEFAULT_RUN_NAME: str = config.MODEL_NAME  # préfixe des fichiers produits

# Métrique surveillée par les trois callbacks. On choisit la perte de validation
# (val_loss) plutôt que l'exactitude : elle est continue (plus fine, donc plus
# stable d'une époque à l'autre) et mesure aussi la confiance des prédictions.
MONITOR: str = "val_loss"

EARLY_STOPPING_PATIENCE: int = 10  # époques sans amélioration avant arrêt
REDUCE_LR_PATIENCE: int = 4  # < EARLY_STOPPING_PATIENCE : le LR baisse AVANT l'arrêt
REDUCE_LR_FACTOR: float = 0.5  # nouveau LR = ancien LR x 0,5
MIN_LEARNING_RATE: float = 1e-6  # plancher du taux d'apprentissage


# --------------------------------------------------------------------------- #
# Ligne de commande
# --------------------------------------------------------------------------- #
def _positive_int(text: str) -> int:
    """Type argparse : entier >= 1 (message d'erreur clair sinon)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"entier attendu, reçu {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"doit être >= 1, reçu {value}")
    return value


def _run_name(text: str) -> str:
    """Type argparse : nom de fichier simple (pas de chemin, pas d'espace)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
        raise argparse.ArgumentTypeError(
            "lettres, chiffres, '_' et '-' uniquement (ex. : fer_cnn, essai_1)"
        )
    return text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraîne le CNN FER-2013 (données : data/fer2013/train/ uniquement)."
    )
    parser.add_argument(
        "--epochs", type=_positive_int, default=DEFAULT_EPOCHS,
        help=f"nombre maximal d'époques (défaut : {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size", type=_positive_int, default=config.BATCH_SIZE,
        help=f"taille des lots (défaut : {config.BATCH_SIZE})",
    )
    parser.add_argument(
        "--name", type=_run_name, default=DEFAULT_RUN_NAME,
        help="préfixe des fichiers produits : models/<nom>_best.keras et "
             f"results/<nom>_history.csv (défaut : {DEFAULT_RUN_NAME}). "
             "Utile pour ne pas écraser un entraînement précédent.",
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
def build_callbacks(model_path: Path, csv_path: Path) -> list[keras.callbacks.Callback]:
    """Construit la liste des callbacks (fonctions appelées à chaque époque).

    L'ORDRE compte : ReduceLROnPlateau écrit le taux d'apprentissage courant
    dans les logs de l'époque ; il doit donc passer AVANT CSVLogger pour que la
    colonne `learning_rate` figure dans le CSV.
    """
    return [
        # Arrête immédiatement si la perte devient NaN/inf (poids corrompus) :
        # inutile de continuer, et on ne sauvegarde pas un modèle cassé.
        keras.callbacks.TerminateOnNaN(),
        # Si la val_loss stagne REDUCE_LR_PATIENCE époques, divise le LR par 2.
        # Un LR plus petit permet des ajustements plus fins près d'un minimum.
        keras.callbacks.ReduceLROnPlateau(
            monitor=MONITOR,
            mode="min",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1,
        ),
        # Sauvegarde le modèle COMPLET (.keras) uniquement quand la val_loss
        # s'améliore : le fichier final est le meilleur modèle, pas le dernier.
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor=MONITOR,
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        # Stoppe l'entraînement après EARLY_STOPPING_PATIENCE époques sans
        # amélioration (évite le surapprentissage) et remet en mémoire les
        # meilleurs poids.
        keras.callbacks.EarlyStopping(
            monitor=MONITOR,
            mode="min",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        # Écrit une ligne par époque (loss, accuracy, val_*, learning_rate).
        # append=False : le fichier est recréé à chaque entraînement.
        keras.callbacks.CSVLogger(str(csv_path), separator=",", append=False),
    ]


# --------------------------------------------------------------------------- #
# Affichages
# --------------------------------------------------------------------------- #
def print_dataset_summary(data: TrainValData, batch_size: int, epochs: int) -> None:
    """Effectifs, classes et poids de classe (calculés sur l'entraînement seul)."""
    n_train, n_val = len(data.train_paths), len(data.val_paths)
    counts = compute_class_counts(data.train_labels)
    weights = data.class_weights
    print("=" * 78)
    print("DONNÉES (source : dossier train/ uniquement ; test/ n'est pas utilisé)")
    print("=" * 78)
    print(f"Images d'entraînement : {n_train}")
    print(f"Images de validation  : {n_val}  (séparation stratifiée, "
          f"{config.VALIDATION_SPLIT:.0%}, graine {config.RANDOM_SEED})")
    print(f"Total utilisé         : {n_train + n_val}")
    print(f"Nombre de classes     : {config.NUM_CLASSES}")
    print(f"Taille de lot         : {batch_size}  ({-(-n_train // batch_size)} lots/époque)")
    print(f"Époques maximum       : {epochs}")
    print()
    print(f"{'classe':<10}{'images (train)':>16}{'poids':>10}")
    for index, name in enumerate(config.CLASS_NAMES):
        print(f"{name:<10}{int(counts[index]):>16}{weights[index]:>10.3f}")
    print()


def print_training_summary(
    history: keras.callbacks.History, duration_s: float, model_path: Path, csv_path: Path
) -> None:
    """Époques réalisées, meilleures performances de validation, durée, fichiers."""
    logs = history.history
    epochs_done = len(logs["loss"])
    best = min(range(epochs_done), key=lambda i: logs[MONITOR][i])  # meilleure époque
    best_acc = max(range(epochs_done), key=lambda i: logs["val_accuracy"][i])
    minutes, seconds = divmod(int(round(duration_s)), 60)

    print()
    print("=" * 78)
    print("RÉSUMÉ DE L'ENTRAÎNEMENT")
    print("=" * 78)
    print(f"Époques réalisées            : {epochs_done}")
    print(f"Meilleure époque ({MONITOR})  : {best + 1}  "
          f"(val_loss = {logs['val_loss'][best]:.4f}, "
          f"val_accuracy = {logs['val_accuracy'][best]:.4f})")
    print(f"Meilleure val_accuracy       : {logs['val_accuracy'][best_acc]:.4f}  "
          f"(époque {best_acc + 1})")
    print(f"Durée d'entraînement         : {minutes} min {seconds:02d} s ({duration_s:.1f} s)")
    print(f"Meilleur modèle              : {model_path}")
    print(f"Historique CSV               : {csv_path}")
    print("NB : ces scores sont ceux de la VALIDATION. Le jeu test/ n'a pas été utilisé.")


# --------------------------------------------------------------------------- #
# Programme principal
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Les chemins sont lus ICI (et non à l'import) : plus simple à tester.
    models_dir, results_dir = Path(config.MODELS_DIR), Path(config.RESULTS_DIR)
    model_path = models_dir / f"{args.name}_best.keras"
    csv_path = results_dir / f"{args.name}_history.csv"

    # 1. Reproductibilité : graines Python, NumPy et TensorFlow (avant toute
    #    création de modèle : l'initialisation des poids en dépend).
    set_global_seed(config.RANDOM_SEED)

    # 2-4. Données : train/ seulement, séparation stratifiée 80/20, test/ ignoré.
    try:
        data = create_train_val_datasets(
            train_dir=config.TRAIN_DIR,
            batch_size=args.batch_size,
            validation_split=config.VALIDATION_SPLIT,
            seed=config.RANDOM_SEED,
        )
    except DatasetError as error:
        print(f"[ERREUR] {error}", file=sys.stderr)
        return 1

    print_dataset_summary(data, args.batch_size, args.epochs)

    # 5. Poids de classe : les classes rares (ex. disgust) pèsent davantage dans
    #    la perte, ce qui compense le déséquilibre. Calculés sur train seul.
    class_weights = data.class_weights

    # 6. Modèle : architecture et compilation définies dans fer/model.py.
    model = build_compiled_model()
    print(f"Modèle : {model.name}, {model.count_params():,} paramètres".replace(",", " "))

    # Dossiers de sortie + avertissement si un entraînement précédent existe.
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    for path in (model_path, csv_path):
        if path.exists():
            print(f"[ATTENTION] {path} existe déjà et sera ÉCRASÉ "
                  "(utilisez --name pour un autre nom).")
    print()

    # 7-9, 11. Entraînement avec callbacks ; le meilleur modèle (.keras) et
    #    l'historique (CSV) sont écrits par les callbacks pendant le fit.
    start = time.perf_counter()
    history = model.fit(
        data.train_ds,
        validation_data=data.val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=build_callbacks(model_path, csv_path),
        # Le mélange est déjà fait par tf.data (fer.dataset) à chaque époque ;
        # shuffle=False évite l'avertissement Keras "shuffle ignoré".
        shuffle=False,
        verbose=1,
    )
    duration = time.perf_counter() - start

    # 10. Bilan.
    if not model_path.exists():
        # Cas typique : TerminateOnNaN a stoppé avant tout enregistrement.
        print("[ERREUR] Aucun modèle sauvegardé : l'entraînement a été interrompu "
              "(perte NaN ?). Consultez le CSV et les logs ci-dessus.", file=sys.stderr)
        return 1
    print_training_summary(history, duration, model_path, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
