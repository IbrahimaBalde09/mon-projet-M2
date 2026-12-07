"""Entraîne et évalue la méthode classique (forêt aléatoire sur caractéristiques géométriques).

Exemples :
    python scripts/train_classique.py --data data/processed/s3dis --out outputs/classique
    python scripts/train_classique.py --data data/processed/s3dis --out outputs/classique_sans_couleur --no-color

Tourne sur CPU, sans GPU : une vingtaine de minutes sur S3DIS avec un PC récent.
Entraînement sur toutes les zones sauf --test-area, avec au plus
--voxels-per-room voxels tirés au hasard par pièce ; évaluation sur
--test-area (tous les points, mêmes métriques que les autres méthodes).

Sorties dans --out : model.joblib (à passer en --checkpoint aux scripts
d'évaluation), metrics.json, importances.csv.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from segbench.corruptions import IGNORE_INDEX
from segbench.datasets.s3dis import CLASSES, load_scene
from segbench.models.classique import ClassicSegmenter
from segbench.robustness import evaluate_condition


def room_samples(model, room_dir, max_voxels, seed):
    return model.room_samples(load_scene(room_dir), max_voxels, np.random.default_rng(seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-area", default="Area_5")
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--voxels-per-room", type=int, default=3000)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--max-test-rooms", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=-1, help="processus pour le calcul des caractéristiques")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rooms = sorted(d for d in args.data.glob("Area_*/*") if (d / "segment.npy").exists())
    train_rooms = [d for d in rooms if d.parent.name != args.test_area]
    test_rooms = [d for d in rooms if d.parent.name == args.test_area][: args.max_test_rooms]
    if not train_rooms or not test_rooms:
        parser.error(f"pièces d'entraînement : {len(train_rooms)}, de test : {len(test_rooms)} (vérifier --data)")
    args.out.mkdir(parents=True, exist_ok=True)

    model = ClassicSegmenter(len(CLASSES), use_color=not args.no_color, voxel_size=args.voxel_size,
                             n_estimators=args.trees, min_samples_leaf=args.min_samples_leaf, seed=args.seed)

    start = time.time()
    print(f"Caractéristiques de {len(train_rooms)} pièces d'entraînement...", flush=True)
    samples = Parallel(n_jobs=args.jobs)(delayed(room_samples)(model, d, args.voxels_per_room, args.seed + i)
                                         for i, d in enumerate(train_rooms))
    X = np.concatenate([s[0] for s in samples])
    y = np.concatenate([s[1] for s in samples])
    print(f"  {len(y):,} voxels, {X.shape[1]} caractéristiques ({time.time() - start:.0f} s)", flush=True)

    start = time.time()
    model.fit(X, y)
    train_seconds = time.time() - start
    print(f"Forêt de {args.trees} arbres entraînée ({train_seconds:.0f} s)", flush=True)
    model.save(args.out / "model.joblib")

    start = time.time()
    print(f"Évaluation sur {len(test_rooms)} pièces de {args.test_area}...", flush=True)
    scenes = [load_scene(d) for d in test_rooms]
    row = evaluate_condition(model.predict_scene, scenes, len(CLASSES), class_names=CLASSES)
    print(f"OA {100 * row['oa']:.1f} | mAcc {100 * row['macc']:.1f} | mIoU {100 * row['miou']:.1f} "
          f"({time.time() - start:.0f} s)")
    for c in CLASSES:
        print(f"  {c:<10} IoU {100 * row[f'iou_{c}']:5.1f}")

    importances = sorted(model.feature_importances().items(), key=lambda kv: -kv[1])
    with open(args.out / "importances.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("caracteristique", "importance"), *importances])
    print("Caractéristiques les plus utiles :", ", ".join(f"{n} ({100 * v:.0f} %)" for n, v in importances[:6]))

    metrics = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
    metrics.update(train_voxels=int(len(y)), train_seconds=round(train_seconds), use_color=not args.no_color,
                   ignore_index=IGNORE_INDEX, args={k: str(v) for k, v in vars(args).items()})
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {args.out / 'model.joblib'}")


if __name__ == "__main__":
    main()
