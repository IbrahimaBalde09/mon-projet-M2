"""Trace la mIoU en fonction du niveau de perturbation, pour un ou plusieurs modèles.

Exemple :
    python scripts/plot_robustness.py outputs/robustesse/*.csv --out outputs/robustesse/courbes.png

Une case par perturbation ; une courbe par modèle (moyenne sur les graines,
barres d'erreur = écart-type s'il y a plusieurs graines). La ligne pointillée
rappelle la mIoU sur la scène propre.
"""

import argparse
from pathlib import Path

from segbench.comparison import read_csv
from segbench.figures import robustness_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [r for p in args.csv for r in read_csv(p)]
    try:
        print(f"-> {robustness_curves(rows, args.out)}")
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
