"""Entraîne et évalue PointNet++ sur S3DIS préparé (voir prepare_s3dis.py).

Exemples :
    # entraînement complet (GPU recommandé)
    python scripts/train_pointnet2.py --data data/processed/s3dis --out outputs/pointnet2

    # essai rapide sur CPU
    python scripts/train_pointnet2.py --data data/processed/s3dis --out outputs/essai \
        --epochs 1 --samples-per-epoch 64 --batch-size 4 --max-test-rooms 2

Protocole : entraînement sur toutes les zones sauf --test-area (Area_5 par
défaut), évaluation sur --test-area toutes les --eval-every époques.
Sorties dans --out : config.json, log.csv, best.pth (meilleur mIoU), last.pth.

Sessions limitées (Kaggle, Colab, cluster) : --max-hours arrête proprement
après l'époque en cours quand la durée est atteinte, et --resume repart de
last.pth (poids, optimiseur, planning du taux d'apprentissage, meilleur mIoU).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from segbench.datasets.blocks import RandomBlocks, num_features, predict_room
from segbench.datasets.s3dis import CLASSES, load_scene
from segbench.metrics import SegmentationMetrics
from segbench.models.pointnet2 import PointNet2SemSeg


def class_weights(room_dirs, num_classes):
    """Poids (max_freq / freq)^(1/3) : favorise un peu les classes rares."""
    counts = np.zeros(num_classes)
    for d in room_dirs:
        counts += np.bincount(np.load(d / "segment.npy"), minlength=num_classes)
    freq = counts / counts.sum()
    with np.errstate(divide="ignore"):
        w = np.where(freq > 0, (freq.max() / freq) ** (1 / 3), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def train_one_epoch(model, loader, optimizer, weights, device):
    model.train()
    total_loss = correct = seen = 0
    for xyz, features, target in loader:
        xyz, features, target = xyz.to(device), features.to(device), target.to(device)
        logits = model(xyz, features)
        loss = F.cross_entropy(logits, target, weight=weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(target)
        correct += (logits.argmax(1) == target).sum().item()
        seen += target.numel()
    return total_loss / len(loader.dataset), correct / seen


def evaluate(model, room_dirs, args, device):
    metrics = SegmentationMetrics(len(CLASSES), class_names=CLASSES)
    for d in room_dirs:
        scene = load_scene(d)
        pred = predict_room(model, scene, len(CLASSES), num_point=args.num_point, block_size=args.block_size,
                            stride=args.stride, batch_size=args.batch_size, device=device,
                            use_color=not args.no_color)
        metrics.update(pred, scene["segment"])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-area", default="Area_5")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-point", type=int, default=4096)
    parser.add_argument("--block-size", type=float, default=1.0)
    parser.add_argument("--stride", type=float, default=0.5, help="pas de la grille de test")
    parser.add_argument("--samples-per-epoch", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--max-test-rooms", type=int, default=None, help="limiter le test (essais rapides)")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-color", action="store_true",
                        help="ignorer la couleur (pour appliquer le modèle à un LiDAR sans RGB)")
    parser.add_argument("--resume", action="store_true", help="reprendre depuis --out/last.pth")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="s'arrêter proprement après l'époque qui dépasse cette durée")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    rooms = sorted(d for d in args.data.glob("Area_*/*") if (d / "segment.npy").exists())
    train_rooms = [d for d in rooms if d.parent.name != args.test_area]
    test_rooms = [d for d in rooms if d.parent.name == args.test_area][: args.max_test_rooms]
    if not train_rooms or not test_rooms:
        parser.error(f"pièces d'entraînement : {len(train_rooms)}, de test : {len(test_rooms)} (vérifier --data)")
    print(f"{len(train_rooms)} pièces d'entraînement, {len(test_rooms)} de test ({args.test_area}), device={args.device}")

    dataset = RandomBlocks(train_rooms, num_point=args.num_point, block_size=args.block_size,
                           samples_per_epoch=args.samples_per_epoch, use_color=not args.no_color)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, drop_last=True)
    if len(loader) == 0:
        parser.error("--samples-per-epoch doit être >= --batch-size")

    model = PointNet2SemSeg(len(CLASSES), in_channels=num_features(not args.no_color)).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()):,} paramètres")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.7)
    weights = None if args.no_class_weights else class_weights(train_rooms, len(CLASSES)).to(args.device)

    log_path = args.out / "log.csv"
    best_miou, first_epoch = -1.0, 1
    if args.resume and (args.out / "last.pth").exists():
        state = torch.load(args.out / "last.pth", map_location=args.device, weights_only=True)
        if state.get("use_color", True) != (not args.no_color):
            parser.error("last.pth n'a pas été entraîné avec la même option --no-color")
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        best_miou, first_epoch = state.get("best_miou", -1.0), state["epoch"] + 1
        print(f"reprise après l'époque {state['epoch']} (meilleur mIoU {100 * max(best_miou, 0):.2f} %)")
    elif args.resume:
        print("pas de last.pth : nouvel entraînement")
    if first_epoch == 1:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "oa", "macc", "miou", "seconds"])

    started = time.time()
    for epoch in range(first_epoch, args.epochs + 1):
        start = time.time()
        loss, acc = train_one_epoch(model, loader, optimizer, weights, args.device)
        scheduler.step()
        row = [epoch, f"{loss:.4f}", f"{acc:.4f}", "", "", ""]
        print(f"époque {epoch}/{args.epochs} : perte {loss:.4f}, précision {100 * acc:.1f} %")

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, test_rooms, args, args.device)
            m = metrics.compute()
            row[3:6] = [f"{m['oa']:.4f}", f"{m['macc']:.4f}", f"{m['miou']:.4f}"]
            print(metrics.summary())
            if m["miou"] > best_miou:
                best_miou = float(m["miou"])  # float Python : rechargeable avec weights_only=True
                torch.save({"model": model.state_dict(), "epoch": epoch, "miou": best_miou,
                            "use_color": not args.no_color}, args.out / "best.pth")

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_miou": best_miou,
                    "use_color": not args.no_color}, args.out / "last.pth")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row + [f"{time.time() - start:.0f}"])
        if args.max_hours is not None and time.time() - started > 3600 * args.max_hours and epoch < args.epochs:
            print(f"\nDurée maximale atteinte après l'époque {epoch} : relancer avec --resume pour continuer.")
            break

    print(f"\nMeilleur mIoU sur {args.test_area} : {100 * best_miou:.2f} %")


if __name__ == "__main__":
    main()
