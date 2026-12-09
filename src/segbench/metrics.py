"""Métriques de segmentation sémantique, toutes calculées depuis la matrice de confusion.

    OA      exactitude globale : part des points bien classés
    mAcc    exactitude moyenne par classe (rappel moyen, aussi appelé « balanced accuracy »)
    mIoU    moyenne de l'IoU par classe : TP / (TP + FP + FN) ; métrique principale
    FWIoU   IoU pondérée par la fréquence de chaque classe dans la vérité terrain
    mPrec   précision moyenne par classe : TP / (TP + FP)
    mF1     F1 (ou Dice) moyen par classe : 2 TP / (2 TP + FP + FN)
    kappa   kappa de Cohen : accord prédiction / vérité, corrigé du hasard

Tout repose sur une matrice de confusion accumulée sur l'ensemble du jeu de
test (et non une moyenne de mIoU par scène), comme dans les protocoles
standards de S3DIS et ScanNet.
"""

import numpy as np


def confusion_matrix(pred, target, num_classes, ignore_index=-1):
    """Matrice de confusion C, où C[i, j] = nb de points de classe i prédits j."""
    pred = np.asarray(pred).ravel()
    target = np.asarray(target).ravel()
    if pred.shape != target.shape:
        raise ValueError(f"tailles différentes : pred {pred.shape}, target {target.shape}")
    keep = target != ignore_index
    pred, target = pred[keep], target[keep]
    if target.size and (target.min() < 0 or target.max() >= num_classes):
        raise ValueError("étiquette de vérité terrain hors de [0, num_classes)")
    if pred.size and (pred.min() < 0 or pred.max() >= num_classes):
        raise ValueError("prédiction hors de [0, num_classes)")
    flat = target.astype(np.int64) * num_classes + pred.astype(np.int64)
    return np.bincount(flat, minlength=num_classes**2).reshape(num_classes, num_classes)


def metrics_from_confusion(cm):
    """Calcule OA, mAcc, IoU et mIoU à partir d'une matrice de confusion.

    Une classe absente de la vérité terrain et jamais prédite a un IoU
    indéfini (NaN) et n'entre pas dans les moyennes.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    gt_count = cm.sum(axis=1)
    pred_count = cm.sum(axis=0)
    union = gt_count + pred_count - tp

    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.where(gt_count > 0, tp / gt_count, np.nan)
        iou = np.where(union > 0, tp / union, np.nan)
        precision = np.where(pred_count > 0, tp / pred_count, np.nan)
        # précision indéfinie si la classe n'est jamais prédite : 0 si elle existe dans la vérité
        precision = np.where((pred_count == 0) & (gt_count > 0), 0.0, precision)
        f1 = np.where(gt_count + pred_count > 0, 2 * tp / (gt_count + pred_count), np.nan)

    total = cm.sum()
    oa = tp.sum() / total if total > 0 else np.nan
    if total > 0:
        expected = float((gt_count * pred_count).sum()) / total**2
        kappa = (oa - expected) / (1 - expected) if expected < 1 else np.nan
        freq = gt_count / total
        fwiou = float(np.nansum(freq * np.nan_to_num(iou)))
    else:
        kappa = fwiou = np.nan

    def mean(x):
        return np.nanmean(x) if np.any(~np.isnan(x)) else np.nan

    return {
        "oa": oa,
        "macc": mean(acc),
        "miou": mean(iou),
        "fwiou": fwiou,
        "mprec": mean(precision),
        "mf1": mean(f1),
        "kappa": kappa,
        "acc": acc,
        "iou": iou,
        "precision": precision,
        "f1": f1,
    }


class SegmentationMetrics:
    """Accumule les prédictions scène par scène, puis calcule les métriques."""

    def __init__(self, num_classes, ignore_index=-1, class_names=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.reset()

    def reset(self):
        self.cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred, target):
        self.cm += confusion_matrix(pred, target, self.num_classes, self.ignore_index)

    def compute(self):
        return metrics_from_confusion(self.cm)

    def summary(self):
        """Résumé texte : métriques globales puis IoU par classe (en %)."""
        m = self.compute()
        lines = [f"OA {100 * m['oa']:.2f} | mAcc {100 * m['macc']:.2f} | mIoU {100 * m['miou']:.2f} | "
                 f"FWIoU {100 * m['fwiou']:.2f} | mPrec {100 * m['mprec']:.2f} | mF1 {100 * m['mf1']:.2f} | "
                 f"kappa {m['kappa']:.3f}"]
        for name, iou in zip(self.class_names, m["iou"]):
            lines.append(f"  {name:<12} IoU {100 * iou:6.2f}")
        return "\n".join(lines)
