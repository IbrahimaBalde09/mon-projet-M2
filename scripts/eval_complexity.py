"""Axe « complexité des scènes » : la mIoU par pièce dépend-elle de la complexité ?

Exemple :
    python scripts/eval_complexity.py --data data/processed/s3dis \
        --checkpoint outputs/pointnet2/best.pth --name pointnet2 \
        --out outputs/complexite/pointnet2.csv --plot outputs/complexite/pointnet2.png

    # même analyse sur des pièces perturbées (complexité x bruit, par exemple)
    python scripts/eval_complexity.py ... --corruption gaussian_noise --severity 3

Pour chaque pièce de l'Area 5 : ses indicateurs de complexité (stats.room_stats)
et la mIoU du modèle sur cette pièce. Le script affiche ensuite :
    - la corrélation de Spearman entre chaque facteur et la mIoU (avec p-valeur),
    - la mIoU moyenne par tercile du facteur le plus lié (faible / moyenne / forte),
    - la mIoU moyenne par type de pièce (bureau, couloir, salle de conférence...).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from segbench.complexity import FACTORS, add_derived, by_bins, correlations, room_metrics
from segbench.corruptions import IGNORE_INDEX, SEVERITIES, corrupt
from segbench.datasets.s3dis import CLASSES, TEST_AREA, load_scene, room_type
from segbench.models.pointnet2 import pointnet2_predictor
from segbench.stats import room_stats

LABELS = {
    "n_points": "nombre de points",
    "area_m2": "surface (m²)",
    "density_m2": "points par m² au sol",
    "n_objects": "nombre d'objets",
    "objects_per_m2": "objets par m²",
    "n_classes": "nombre de classes",
    "class_entropy": "entropie des classes (bits)",
    "frac_clutter": "part de « clutter »",
}


def plot(rows, corr, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    factors = list(corr)
    ncols = 4
    nrows = -(-len(factors) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.3 * nrows), squeeze=False)
    y = 100 * np.array([r["miou"] for r in rows])
    for ax, f in zip(axes.ravel(), factors):
        x = np.array([r[f] for r in rows])
        ax.scatter(x, y, s=18, alpha=0.7)
        ax.set_xlabel(LABELS.get(f, f))
        ax.set_ylabel("mIoU de la pièce (%)")
        ax.set_title(f"rho = {corr[f]['rho']:+.2f}  (p = {corr[f]['p']:.3f})", fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(factors):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True, help="nom du modèle dans le CSV")
    parser.add_argument("--out", type=Path, required=True, help="CSV, une ligne par pièce")
    parser.add_argument("--plot", type=Path, help="nuages de points facteur / mIoU (PNG)")
    parser.add_argument("--test-area", default=TEST_AREA)
    parser.add_argument("--corruption", choices=list(SEVERITIES), default=None)
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-test-rooms", type=int, default=None)
    parser.add_argument("--num-point", type=int, default=4096)
    parser.add_argument("--block-size", type=float, default=1.0)
    parser.add_argument("--stride", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    room_dirs = sorted(d for d in (args.data / args.test_area).glob("*") if (d / "segment.npy").exists())
    room_dirs = room_dirs[: args.max_test_rooms]
    if len(room_dirs) < 3:
        parser.error(f"il faut au moins 3 pièces dans {args.data / args.test_area}")
    predict = pointnet2_predictor(args.checkpoint, len(CLASSES), args.device, num_point=args.num_point,
                                  block_size=args.block_size, stride=args.stride, batch_size=args.batch_size)

    condition = f"{args.corruption} niveau {args.severity}" if args.corruption else "propre"
    print(f"{len(room_dirs)} pièces, condition : {condition}")
    rows = []
    for i, room_dir in enumerate(room_dirs):
        scene = load_scene(room_dir)
        # la complexité se mesure sur la pièce d'origine, la mIoU sur la pièce évaluée
        stats = add_derived(room_stats(scene, CLASSES))
        if args.corruption:
            scene = corrupt(scene, args.corruption, args.severity, seed=args.seed * 100_003 + i)
        m = room_metrics(predict(scene), scene["segment"], len(CLASSES), IGNORE_INDEX)
        rows.append({"model": args.name, "condition": condition, "room": room_dir.name,
                     "room_type": room_type(room_dir.name), **m, **stats})
        print(f"  {room_dir.name:<22} mIoU {100 * m['miou']:5.1f}  objets {stats.get('n_objects', '-')}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n-> {args.out}")

    corr = correlations(rows, FACTORS)
    print(f"\nCorrélation de Spearman avec la mIoU par pièce ({len(rows)} pièces) :")
    for f, c in sorted(corr.items(), key=lambda kv: -abs(np.nan_to_num(kv[1]["rho"]))):
        mark = "*" if c["p"] < 0.05 else " "
        print(f"  {LABELS.get(f, f):<30} rho {c['rho']:+.2f}   p = {c['p']:.3f} {mark}")
    print("  (* : p < 0,05 ; avec peu de pièces, seules les corrélations fortes sont fiables)")

    valid = {f: c for f, c in corr.items() if not np.isnan(c["rho"])}
    if valid:
        top = max(valid, key=lambda f: abs(valid[f]["rho"]))
        print(f"\nmIoU moyenne par tercile de « {LABELS.get(top, top)} » :")
        for name, b in zip(("faible", "moyen", "fort"), by_bins(rows, top)):
            print(f"  {name:<7} [{b['min']:.3g} ; {b['max']:.3g}]  {b['n']:>3} pièces  mIoU {100 * b['mean']:5.1f}")

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["room_type"]].append(r["miou"])
    print("\nmIoU moyenne par type de pièce :")
    for t, v in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        print(f"  {t:<16} {len(v):>3} pièces  mIoU {100 * np.mean(v):5.1f}")

    if args.plot:
        plot(rows, corr, args.plot, f"{args.name} : mIoU par pièce et complexité ({condition})")
        print(f"\n-> {args.plot}")


if __name__ == "__main__":
    main()
