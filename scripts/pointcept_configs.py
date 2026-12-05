"""Génère les configurations Pointcept du banc (à lancer sur le serveur GPU).

Exemple, depuis le dossier du projet :
    python scripts/pointcept_configs.py --pointcept ~/Pointcept

    # GPU unique de 24 Go, essai court, PTv3 sans FlashAttention
    python scripts/pointcept_configs.py --pointcept ~/Pointcept --batch-size 4 --epoch 300 --no-flash

Écrit dans <Pointcept>/configs/segbench/ une configuration par modèle (spunet,
ptv2, ptv3) et par entrée (couleur, sans-couleur), dérivée de la configuration
officielle S3DIS. Entraînement ensuite, depuis le dossier Pointcept :
    sh scripts/train.sh -g 1 -d segbench -c semseg-ptv3-couleur -n ptv3-couleur
"""

import argparse
from pathlib import Path

from segbench.pointcept_cfg import MODELS, write_configs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pointcept", type=Path, required=True, help="dossier du dépôt Pointcept cloné")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--data-root", default="data/s3dis", help="données, relatif au dossier Pointcept")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="taille de lot totale (officiel : 12 sur 4 GPU ; réduire sur un seul GPU)")
    parser.add_argument("--epoch", type=int, default=None, help="officiel : 3000 (S3DIS est parcouru en boucle)")
    parser.add_argument("--num-worker", type=int, default=None,
                        help="processus de chargement des données (officiel : 24 ; 4 sur Kaggle)")
    parser.add_argument("--no-flash", action="store_true", help="PTv3 sans FlashAttention")
    args = parser.parse_args()

    for path in write_configs(args.pointcept, models=args.models, data_root=args.data_root,
                              batch_size=args.batch_size, epoch=args.epoch, flash=not args.no_flash,
                              num_worker=args.num_worker):
        print(f"-> {path}")


if __name__ == "__main__":
    main()
