"""Vérification de l'intégrité du dataset FER-2013 sur disque.

Ce module n'utilise PAS TensorFlow (seulement Pillow et NumPy) : la
vérification est donc rapide et peut tourner avant même que TensorFlow soit
installé. Il fournit aussi `list_image_files`, la SEULE fonction qui décide
quels fichiers sont des images : le contrôle et le chargeur d'entraînement
voient donc exactement les mêmes fichiers.

Il vérifie :
    - l'existence des dossiers train/ et test/ ;
    - la présence des sept classes dans chacun ;
    - le nombre d'images par classe ;
    - les extensions (acceptées / ignorées) ;
    - la lisibilité de chaque image (décodage complet) ;
    - la résolution, le mode (niveaux de gris ?) et la plage des pixels ;
    - (optionnel) les images identiques (doublons) au sein d'un split et
      entre train et test.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from fer import config

# Exceptions que Pillow/NumPy peuvent lever sur un fichier image invalide.
_IMAGE_READ_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)

_NO_EXTENSION_LABEL = "(sans extension)"


class DatasetError(RuntimeError):
    """Erreur liée à la structure ou au contenu du dataset."""


# --------------------------------------------------------------------------- #
# Listage des fichiers (source de vérité partagée avec fer.dataset)
# --------------------------------------------------------------------------- #
def list_image_files(class_dir: Path) -> list[Path]:
    """Retourne, triés, les fichiers image d'un dossier de classe.

    Un fichier est retenu si son extension (insensible à la casse) figure dans
    `config.ALLOWED_EXTENSIONS` et s'il n'est pas caché (nom commençant par
    un point). Le tri rend l'ordre déterministe d'une machine à l'autre.
    """
    class_dir = Path(class_dir)
    if not class_dir.is_dir():
        raise DatasetError(f"Dossier de classe introuvable : {class_dir}")
    return sorted(
        p
        for p in class_dir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in config.ALLOWED_EXTENSIONS
    )


# --------------------------------------------------------------------------- #
# Structures de rapport
# --------------------------------------------------------------------------- #
@dataclass
class ClassReport:
    """Résultat de l'inspection d'un dossier de classe."""

    name: str
    path: Path
    exists: bool
    total_files: int = 0  # tous les fichiers du dossier
    accepted_files: int = 0  # extension acceptée
    ignored_extensions: Counter = field(default_factory=Counter)
    inspected: int = 0  # images effectivement décodées
    unreadable: list[str] = field(default_factory=list)
    sizes: Counter = field(default_factory=Counter)  # (largeur, hauteur) -> n
    modes: Counter = field(default_factory=Counter)  # mode PIL -> n
    pixel_min: int | None = None
    pixel_max: int | None = None
    _mean_sum: float = 0.0

    @property
    def readable(self) -> int:
        return self.inspected - len(self.unreadable)

    @property
    def pixel_mean(self) -> float | None:
        return self._mean_sum / self.readable if self.readable else None

    @property
    def ignored_files(self) -> int:
        return sum(self.ignored_extensions.values())


@dataclass
class SplitReport:
    """Résultat de l'inspection d'un split (train ou test)."""

    name: str
    path: Path
    exists: bool
    classes: dict[str, ClassReport] = field(default_factory=dict)
    missing_classes: list[str] = field(default_factory=list)
    unexpected_dirs: list[str] = field(default_factory=list)

    @property
    def total_images(self) -> int:
        return sum(c.accepted_files for c in self.classes.values())

    def counts(self) -> dict[str, int]:
        return {n: c.accepted_files for n, c in self.classes.items()}


@dataclass
class DuplicateReport:
    """Images de contenu identique (comparaison des pixels décodés)."""

    groups: list[list[tuple[str, str, str]]] = field(default_factory=list)
    unreadable_skipped: int = 0

    @staticmethod
    def _splits(group: Sequence[tuple[str, str, str]]) -> set[str]:
        return {split for split, _, _ in group}

    @property
    def cross_split_groups(self) -> list[list[tuple[str, str, str]]]:
        return [g for g in self.groups if len(self._splits(g)) > 1]

    @property
    def within_split_groups(self) -> list[list[tuple[str, str, str]]]:
        return [g for g in self.groups if len(self._splits(g)) == 1]

    @property
    def label_conflicts(self) -> list[list[tuple[str, str, str]]]:
        """Groupes dont le MÊME contenu porte des classes différentes."""
        return [g for g in self.groups if len({c for _, c, _ in g}) > 1]


@dataclass
class DatasetReport:
    root: Path
    root_exists: bool
    splits: dict[str, SplitReport] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duplicates: DuplicateReport | None = None
    partial_inspection: bool = False

    @property
    def ok(self) -> bool:
        """Vrai si aucune erreur bloquante n'a été détectée."""
        return not self.errors


# --------------------------------------------------------------------------- #
# Inspection d'images
# --------------------------------------------------------------------------- #
def inspect_image(path: Path) -> tuple[tuple[int, int], str, int, int, float]:
    """Décode entièrement une image et retourne ses caractéristiques.

    Retourne ((largeur, hauteur), mode PIL, pixel min, pixel max, pixel moyen).
    Les statistiques de pixels sont calculées sur la version en niveaux de gris.
    Lève une exception de `_IMAGE_READ_ERRORS` si l'image est illisible.
    """
    with Image.open(path) as img:
        img.load()  # force le décodage complet (détecte les fichiers tronqués)
        size, mode = img.size, img.mode
        gray = np.asarray(img.convert("L"))
    if gray.size == 0:
        raise ValueError("image vide")
    return size, mode, int(gray.min()), int(gray.max()), float(gray.mean())


def _inspect_class(
    class_name: str, split_dir: Path, max_inspect: int | None
) -> ClassReport:
    class_dir = split_dir / class_name
    report = ClassReport(name=class_name, path=class_dir, exists=class_dir.is_dir())
    if not report.exists:
        return report

    for entry in class_dir.iterdir():
        if not entry.is_file():
            continue
        report.total_files += 1
        extension = entry.suffix.lower()
        if not entry.name.startswith(".") and extension in config.ALLOWED_EXTENSIONS:
            report.accepted_files += 1
        else:
            report.ignored_extensions[extension or _NO_EXTENSION_LABEL] += 1

    to_inspect = list_image_files(class_dir)
    if max_inspect is not None:
        to_inspect = to_inspect[:max_inspect]

    for image_path in to_inspect:
        report.inspected += 1
        try:
            size, mode, p_min, p_max, p_mean = inspect_image(image_path)
        except _IMAGE_READ_ERRORS:
            report.unreadable.append(image_path.name)
            continue
        report.sizes[size] += 1
        report.modes[mode] += 1
        report.pixel_min = p_min if report.pixel_min is None else min(report.pixel_min, p_min)
        report.pixel_max = p_max if report.pixel_max is None else max(report.pixel_max, p_max)
        report._mean_sum += p_mean
    return report


def _inspect_split(
    split_name: str, split_dir: Path, max_inspect: int | None
) -> SplitReport:
    report = SplitReport(name=split_name, path=split_dir, exists=split_dir.is_dir())
    if not report.exists:
        return report
    for class_name in config.CLASS_NAMES:
        class_report = _inspect_class(class_name, split_dir, max_inspect)
        report.classes[class_name] = class_report
        if not class_report.exists:
            report.missing_classes.append(class_name)
    report.unexpected_dirs = sorted(
        p.name
        for p in split_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in config.CLASS_NAMES
    )
    return report


# --------------------------------------------------------------------------- #
# Doublons
# --------------------------------------------------------------------------- #
def hash_image_content(path: Path) -> str:
    """Empreinte du CONTENU décodé (pixels + forme), pas du fichier.

    Deux fichiers de formats ou de métadonnées différents mais de pixels
    identiques ont la même empreinte. (Hash non cryptographique : on cherche
    des doublons, pas à se protéger d'un attaquant.)
    """
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"))
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(gray.shape).encode("ascii"))
    digest.update(gray.tobytes())
    return digest.hexdigest()


def find_duplicate_images(split_dirs: Mapping[str, Path]) -> DuplicateReport:
    """Cherche les images de contenu identique dans et entre les splits.

    `split_dirs` associe un nom de split à son dossier, ex.
    {"train": TRAIN_DIR, "test": TEST_DIR}. Les dossiers ou classes absents
    sont simplement ignorés (le contrôle structurel les signale déjà).
    """
    by_hash: dict[str, list[tuple[str, str, str]]] = {}
    report = DuplicateReport()
    for split_name, split_dir in split_dirs.items():
        for class_name in config.CLASS_NAMES:
            class_dir = Path(split_dir) / class_name
            if not class_dir.is_dir():
                continue
            for image_path in list_image_files(class_dir):
                try:
                    digest = hash_image_content(image_path)
                except _IMAGE_READ_ERRORS:
                    report.unreadable_skipped += 1
                    continue
                by_hash.setdefault(digest, []).append(
                    (split_name, class_name, image_path.name)
                )
    report.groups = [g for g in by_hash.values() if len(g) > 1]
    return report


# --------------------------------------------------------------------------- #
# Vérification globale
# --------------------------------------------------------------------------- #
def check_dataset(
    root: Path = config.FER_DIR,
    max_inspect_per_class: int | None = None,
    check_duplicates: bool = False,
) -> DatasetReport:
    """Inspecte le dataset situé dans `root` (contenant train/ et test/).

    Args:
        root: dossier contenant `train/` et `test/`.
        max_inspect_per_class: si défini, ne décode que les N premières images
            de chaque classe (contrôle rapide). Les effectifs restent exacts.
        check_duplicates: si vrai, cherche aussi les images identiques.

    Retourne un `DatasetReport` ; n'affiche rien et ne lève pas d'exception
    pour un dataset incomplet (les problèmes sont listés dans le rapport).
    """
    root = Path(root)
    report = DatasetReport(
        root=root,
        root_exists=root.is_dir(),
        partial_inspection=max_inspect_per_class is not None,
    )
    if not report.root_exists:
        report.errors.append(
            f"Dossier du dataset introuvable : {root}. "
            "Téléchargez et extrayez FER-2013 (voir README.md)."
        )
        return report

    for split_name in ("train", "test"):
        split_report = _inspect_split(split_name, root / split_name, max_inspect_per_class)
        report.splits[split_name] = split_report
        _collect_split_issues(report, split_report)

    train = report.splits["train"]
    if train.exists and not train.missing_classes:
        _check_imbalance(report, train)

    if check_duplicates:
        report.duplicates = find_duplicate_images(
            {name: root / name for name in ("train", "test")}
        )
        _collect_duplicate_issues(report)
    return report


def _collect_split_issues(report: DatasetReport, split: SplitReport) -> None:
    if not split.exists:
        report.errors.append(f"[{split.name}] dossier introuvable : {split.path}")
        return
    for name in split.missing_classes:
        report.errors.append(f"[{split.name}] classe manquante : '{name}'")
    if split.unexpected_dirs:
        report.warnings.append(
            f"[{split.name}] dossiers inattendus (ignorés) : {', '.join(split.unexpected_dirs)}"
        )
    for name, cls in split.classes.items():
        if not cls.exists:
            continue
        tag = f"[{split.name}/{name}]"
        if cls.accepted_files == 0:
            report.errors.append(f"{tag} aucune image d'extension acceptée")
        if cls.unreadable:
            examples = ", ".join(cls.unreadable[:3])
            report.errors.append(
                f"{tag} {len(cls.unreadable)} image(s) illisible(s) (ex. : {examples})"
            )
        wrong_sizes = {s: n for s, n in cls.sizes.items() if s != (config.IMAGE_WIDTH, config.IMAGE_HEIGHT)}
        if wrong_sizes:
            report.warnings.append(
                f"{tag} résolution différente de {config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT} "
                f"({_format_counter(wrong_sizes)}) : les images seront redimensionnées"
            )
        wrong_modes = {m: n for m, n in cls.modes.items() if m != "L"}
        if wrong_modes:
            report.warnings.append(
                f"{tag} mode différent de niveaux de gris 'L' ({_format_counter(wrong_modes)}) : "
                "conversion automatique en niveaux de gris"
            )
        if cls.ignored_files:
            report.warnings.append(
                f"{tag} {cls.ignored_files} fichier(s) ignoré(s), extensions : "
                f"{_format_counter(cls.ignored_extensions)}"
            )


def _check_imbalance(report: DatasetReport, train: SplitReport) -> None:
    counts = {n: c for n, c in train.counts().items() if c > 0}
    if len(counts) < 2:
        return
    biggest = max(counts, key=counts.get)
    smallest = min(counts, key=counts.get)
    ratio = counts[biggest] / counts[smallest]
    if ratio > config.IMBALANCE_WARNING_RATIO:
        report.warnings.append(
            f"[train] classes déséquilibrées : '{biggest}' ({counts[biggest]}) contre "
            f"'{smallest}' ({counts[smallest]}), rapport {ratio:.1f}:1 "
            "(prévoir des poids de classe : fer.dataset.compute_class_weights)"
        )


def _collect_duplicate_issues(report: DatasetReport) -> None:
    dup = report.duplicates
    if dup is None:
        return
    if dup.cross_split_groups:
        report.warnings.append(
            f"{len(dup.cross_split_groups)} image(s) identique(s) présente(s) à la fois dans "
            "train et test : le score de test serait légèrement optimiste"
        )
    if dup.within_split_groups:
        report.warnings.append(
            f"{len(dup.within_split_groups)} groupe(s) d'images identiques à l'intérieur d'un même "
            "split : un doublon peut se retrouver à la fois en entraînement et en validation"
        )
    if dup.label_conflicts:
        report.warnings.append(
            f"{len(dup.label_conflicts)} groupe(s) d'images identiques avec des classes différentes "
            "(étiquettes contradictoires)"
        )
    if dup.unreadable_skipped:
        report.warnings.append(
            f"{dup.unreadable_skipped} image(s) illisible(s) ignorée(s) par la détection de doublons"
        )


# --------------------------------------------------------------------------- #
# Mise en forme du rapport
# --------------------------------------------------------------------------- #
def _format_counter(counter: Mapping) -> str:
    parts = []
    for key, n in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        label = f"{key[0]}x{key[1]}" if isinstance(key, tuple) else str(key)
        parts.append(f"{label}: {n}")
    return ", ".join(parts)


def format_report(report: DatasetReport) -> str:
    """Construit le rapport lisible (texte) affiché par check_dataset.py."""
    lines: list[str] = []
    bar = "=" * 78
    lines += [bar, "RAPPORT DE VÉRIFICATION DU DATASET FER-2013", bar]
    lines.append(f"Dossier analysé : {report.root}")
    if not report.root_exists:
        lines.append("Le dossier n'existe pas.")
    if report.partial_inspection:
        lines.append(
            "NB : inspection partielle (option --max-par-classe) : les effectifs sont exacts, "
            "mais seules les premières images de chaque classe sont décodées."
        )
    lines.append(f"Classes attendues ({config.NUM_CLASSES}) : {', '.join(config.CLASS_NAMES)}")
    lines.append(f"Extensions acceptées : {', '.join(config.ALLOWED_EXTENSIONS)}")

    for split in report.splits.values():
        lines += ["", f"--- Split « {split.name} » : {split.path} ---"]
        if not split.exists:
            lines.append("  Dossier introuvable.")
            continue
        header = (
            f"  {'classe':<10}{'fichiers':>9}{'acceptés':>9}{'décodées':>9}{'illisibles':>11}"
            f"{'ignorés':>9}  {'résolution(s)':<14}{'mode(s)':<8}{'pixels min/max/moy':>20}"
        )
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for name in config.CLASS_NAMES:
            cls = split.classes.get(name)
            if cls is None or not cls.exists:
                lines.append(f"  {name:<10}{'MANQUANTE':>9}")
                continue
            resolutions = ",".join(f"{w}x{h}" for (w, h) in sorted(cls.sizes)) or "-"
            modes = ",".join(sorted(cls.modes)) or "-"
            if cls.pixel_min is None:
                pixels = "-"
            else:
                pixels = f"{cls.pixel_min}/{cls.pixel_max}/{cls.pixel_mean:.1f}"
            lines.append(
                f"  {name:<10}{cls.total_files:>9}{cls.accepted_files:>9}{cls.inspected:>9}"
                f"{len(cls.unreadable):>11}{cls.ignored_files:>9}  {resolutions:<14}{modes:<8}{pixels:>20}"
            )
        lines.append(f"  Total d'images acceptées : {split.total_images}")

    if report.duplicates is not None:
        dup = report.duplicates
        lines += ["", "--- Doublons (contenu identique) ---"]
        lines.append(
            f"  Groupes d'images identiques : {len(dup.groups)} "
            f"(entre train et test : {len(dup.cross_split_groups)}, "
            f"dans un même split : {len(dup.within_split_groups)}, "
            f"étiquettes contradictoires : {len(dup.label_conflicts)})"
        )
        for group in dup.groups[:5]:
            members = "; ".join(f"{s}/{c}/{f}" for s, c, f in group[:4])
            lines.append(f"    ex. : {members}")

    lines += ["", "--- Synthèse ---"]
    if report.errors:
        lines.append(f"ERREURS ({len(report.errors)}) :")
        lines += [f"  [ERREUR] {e}" for e in report.errors]
    if report.warnings:
        lines.append(f"AVERTISSEMENTS ({len(report.warnings)}) :")
        lines += [f"  [ATTENTION] {w}" for w in report.warnings]
    if report.ok:
        lines.append("RÉSULTAT : [OK] le dataset est utilisable pour l'entraînement.")
    else:
        lines.append("RÉSULTAT : [ÉCHEC] corrigez les erreurs ci-dessus avant d'entraîner.")
    lines.append(bar)
    return "\n".join(lines)
