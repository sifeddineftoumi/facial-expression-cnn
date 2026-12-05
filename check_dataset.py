"""Vérifie le dataset FER-2013 et affiche un rapport.

Usage (depuis la racine du projet, environnement virtuel activé) :

    python check_dataset.py
    python check_dataset.py --check-duplicates
    python check_dataset.py --max-par-classe 200
    python check_dataset.py --root D:\\datasets\\fer2013

Code de sortie : 0 si le dataset est utilisable, 1 s'il contient des erreurs,
2 en cas d'erreur d'utilisation. N'importe pas TensorFlow : s'exécute vite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fer import config
from fer.dataset_check import check_dataset, format_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vérifie la structure et le contenu du dataset FER-2013."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=config.FER_DIR,
        help=f"dossier contenant train/ et test/ (défaut : {config.FER_DIR})",
    )
    parser.add_argument(
        "--max-par-classe",
        type=int,
        default=None,
        metavar="N",
        help="ne décoder que N images par classe (contrôle rapide)",
    )
    parser.add_argument(
        "--check-duplicates",
        action="store_true",
        help="cherche aussi les images identiques (plus lent : lit toutes les images)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.max_par_classe is not None and args.max_par_classe < 1:
        print("Erreur : --max-par-classe doit être un entier >= 1.", file=sys.stderr)
        return 2

    # Les accents du rapport doivent s'afficher même si la sortie est
    # redirigée vers un fichier (encodage cp1252 par défaut sous Windows).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    report = check_dataset(
        root=args.root,
        max_inspect_per_class=args.max_par_classe,
        check_duplicates=args.check_duplicates,
    )
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
