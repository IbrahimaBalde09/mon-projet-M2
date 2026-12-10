"""Entraîne la tête linéaire d'Utonia sur S3DIS préparé (encodeur pré-entraîné figé).

Exemples :
    # GPU NVIDIA, code d'Utonia cloné et dans PYTHONPATH (voir docs/guide-kaggle.md)
    python scripts/train_utonia.py --data data/processed/s3dis --out outputs/utonia-couleur
    python scripts/train_utonia.py --data data/processed/s3dis --out outputs/utonia-sans-couleur --no-color

Déroulement :
  1. une seule passe de l'encodeur sur chaque pièce d'entraînement ; on garde
     les caractéristiques de --points-per-room points tirés au hasard (en
     mémoire, en float16) ;
  2. la tête linéaire s'entraîne sur ces caractéristiques (--epochs passes,
     quelques secondes chacune). À chaque époque, la mIoU sur des pièces de
     validation (--val-fraction des pièces d'entraînement, mises de côté)
     choisit la meilleure tête. Les pièces de test ne servent jamais à ce
     choix : leur mIoU, affichée à titre indicatif, reste non biaisée ;
  3. évaluation finale sur tous les points des pièces de test.

Sorties dans --out : config.json, log.csv, best.pth (la tête et le nom de
l'encodeur ; c'est le fichier à donner aux scripts d'évaluation).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from segbench.datasets.s3dis import CLASSES, load_scene
from segbench.metrics import SegmentationMetrics
from segbench.models.utonia import (ENCODERS, LinearHead, UtoniaFeatures, checkpoint_dict, load_encoder,
                                    predict_scene)


def class_weights(labels, num_classes):
    """Poids (max_freq / freq)^(1/3), comme pour PointNet++ : favorise un peu les classes rares."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    freq = counts / counts.sum()
    with np.errstate(divide="ignore"):
        w = np.where(freq > 0, (freq.max() / freq) ** (1 / 3), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def sample_features(features, room_dirs, points_per_room, rng, log_every=20):
    """Caractéristiques (float16, sur CPU) et classes de points tirés au hasard dans chaque pièce."""
    feats, labels = [], []
    start = time.time()
    for i, d in enumerate(room_dirs, 1):
        scene = load_scene(d)
        n = len(scene["coord"])
        idx = rng.choice(n, size=min(points_per_room, n), replace=False)
        feats.append(features.gather(scene["coord"], scene.get("color"), idx).cpu())
        labels.append(scene["segment"][idx].astype(np.int64))
        if i % log_every == 0 or i == len(room_dirs):
            print(f"  {i}/{len(room_dirs)} pièces encodées ({time.time() - start:.0f} s)", flush=True)
    return torch.cat(feats), torch.from_numpy(np.concatenate(labels))


def train_epoch(head, optimizer, feats, labels, weights, batch_size, device, generator):
    head.train()
    order = torch.randperm(len(labels), generator=generator)
    total_loss = correct = 0
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        x, y = feats[idx].to(device), labels[idx].to(device)
        logits = head(x)
        loss = F.cross_entropy(logits, y, weight=weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(idx)
        correct += (logits.argmax(1) == y).sum().item()
    return total_loss / len(labels), correct / len(labels)


def sample_metrics(head, feats, labels, device, batch_size=65536):
    head.eval()
    metrics = SegmentationMetrics(len(CLASSES), class_names=CLASSES)
    with torch.no_grad():
        for i in range(0, len(labels), batch_size):
            pred = head(feats[i:i + batch_size].to(device)).argmax(1).cpu().numpy()
            metrics.update(pred, labels[i:i + batch_size].numpy())
    return metrics.compute()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-area", default="Area_5")
    parser.add_argument("--encoder", choices=ENCODERS, default="utonia",
                        help="taille de l'encodeur : utonia (base), utonia_small ou utonia_tiny")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="mise à l'échelle avant la grille de 1 cm d'Utonia (0,5 : cellules de 2 cm)")
    parser.add_argument("--no-color", action="store_true",
                        help="couleur remplacée par des zéros (pour un LiDAR sans RGB)")
    parser.add_argument("--max-voxels", type=int, default=120_000,
                        help="cellules par passage dans l'encodeur (réduire si la mémoire GPU manque)")
    parser.add_argument("--points-per-room", type=int, default=8000,
                        help="points d'entraînement gardés par pièce")
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="part des pièces d'entraînement gardée pour choisir la meilleure époque")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--max-train-rooms", type=int, default=None, help="limiter l'entraînement (essais rapides)")
    parser.add_argument("--max-test-rooms", type=int, default=None, help="limiter le test (essais rapides)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    rooms = sorted(d for d in args.data.glob("Area_*/*") if (d / "segment.npy").exists())
    train_rooms = [d for d in rooms if d.parent.name != args.test_area][: args.max_train_rooms]
    test_rooms = [d for d in rooms if d.parent.name == args.test_area][: args.max_test_rooms]
    if len(train_rooms) < 2 or not test_rooms:
        parser.error(f"pièces d'entraînement : {len(train_rooms)}, de test : {len(test_rooms)} (vérifier --data)")
    n_val = min(len(train_rooms) - 1, max(1, round(args.val_fraction * len(train_rooms))))
    shuffled = [train_rooms[i] for i in rng.permutation(len(train_rooms))]
    val_rooms, train_rooms = sorted(shuffled[:n_val]), sorted(shuffled[n_val:])
    print(f"{len(train_rooms)} pièces d'entraînement, {len(val_rooms)} de validation, "
          f"{len(test_rooms)} de test ({args.test_area}), "
          f"encodeur {args.encoder}, {'sans' if args.no_color else 'avec'} couleur, device={args.device}")

    encoder = load_encoder(args.encoder, args.device)
    features = UtoniaFeatures(encoder, args.device, scale=args.scale, use_color=not args.no_color,
                              max_voxels=args.max_voxels)

    print("Caractéristiques des pièces d'entraînement :")
    train_x, train_y = sample_features(features, train_rooms, args.points_per_room, rng)
    print("Caractéristiques des pièces de validation (choix de la meilleure époque) :")
    val_x, val_y = sample_features(features, val_rooms, args.points_per_room, rng)
    print("Caractéristiques d'un échantillon des pièces de test (suivi seulement) :")
    test_x, test_y = sample_features(features, test_rooms, args.points_per_room, rng)
    print(f"{len(train_y):,} points d'entraînement, {train_x.shape[1]} caractéristiques par point")

    head = LinearHead(train_x.shape[1], len(CLASSES)).to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    weights = None if args.no_class_weights else class_weights(train_y.numpy(), len(CLASSES)).to(args.device)
    generator = torch.Generator().manual_seed(args.seed)

    log_path = args.out / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_miou", "test_sample_miou", "seconds"])
    best_miou, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        loss, acc = train_epoch(head, optimizer, train_x, train_y, weights, args.batch_size, args.device, generator)
        scheduler.step()
        val = sample_metrics(head, val_x, val_y, args.device)["miou"]
        test = sample_metrics(head, test_x, test_y, args.device)["miou"]
        print(f"époque {epoch}/{args.epochs} : perte {loss:.4f}, précision {100 * acc:.1f} %, "
              f"mIoU validation {100 * val:.2f} % (test, pour information : {100 * test:.2f} %)")
        if val > best_miou:
            best_miou, best_epoch = float(val), epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{loss:.4f}", f"{acc:.4f}", f"{val:.4f}", f"{test:.4f}",
                                    f"{time.time() - start:.1f}"])

    head.load_state_dict(best_state)
    print(f"\nÉvaluation de la tête de l'époque {best_epoch} (meilleure en validation) "
          f"sur tous les points de {len(test_rooms)} pièces de test :")
    metrics = SegmentationMetrics(len(CLASSES), class_names=CLASSES)
    for d in test_rooms:
        scene = load_scene(d)
        metrics.update(predict_scene(features, head, scene), scene["segment"])
    print(metrics.summary())
    miou = float(metrics.compute()["miou"])
    torch.save(checkpoint_dict(head, args.encoder, args.scale, not args.no_color, args.max_voxels,
                               miou=miou, val_miou=best_miou, epoch=best_epoch), args.out / "best.pth")
    print(f"\nmIoU sur {args.test_area} : {100 * miou:.2f} %  ->  {args.out / 'best.pth'}")


if __name__ == "__main__":
    main()
