"""Banc d'évaluation de robustesse : mêmes scènes, mêmes perturbations, pour tous les modèles.

Un modèle est vu comme une fonction ``predict(scene) -> classes par point``.
On peut ainsi comparer PointNet++ (code maison) et les modèles de Pointcept
avec exactement le même protocole.

Protocole :
  - chaque pièce de test est perturbée avant d'être découpée en blocs ;
  - la graine dépend de (graine, numéro de pièce) : toutes les méthodes
    voient exactement les mêmes nuages perturbés ;
  - les métriques sont calculées sur les points de la scène perturbée ; les
    points ajoutés (outliers) n'ont pas de vérité terrain et sont ignorés.

Indicateurs de synthèse (définitions de ModelNet-C et Robo3D) :
  - robustesse relative, ou taux de résilience (RR) : mIoU(perturbé) / mIoU(propre),
    moyenné sur les niveaux ; sa moyenne sur les perturbations est le mRR ;
  - erreur de corruption (CE) d'une perturbation, relative à un modèle de
    référence : somme sur les niveaux de (1 - mIoU), divisée par la même somme
    pour la référence ; sa moyenne est le mCE (< 100 % : plus robuste que la référence) ;
  - erreur de corruption relative (RCE) : même rapport sur la perte par rapport
    au nuage propre (mIoU propre - mIoU perturbé) ; sa moyenne est le RmCE.
    Le mCE mêle précision et robustesse ; le RmCE ne mesure que la chute.

Chaque ligne garde aussi la matrice de confusion (colonne ``confusion``) : toute
autre métrique peut être recalculée plus tard sans refaire l'évaluation.
"""

import numpy as np

from segbench.corruptions import IGNORE_INDEX, SEVERITIES, corrupt
from segbench.metrics import SegmentationMetrics, metrics_from_confusion

CLEAN = "clean"


def evaluate_condition(predict, scenes, num_classes, corruption=CLEAN, severity=0, seed=0, class_names=None):
    """Évalue ``predict`` sur toutes les scènes, pour une perturbation et un niveau."""
    metrics = SegmentationMetrics(num_classes, ignore_index=IGNORE_INDEX, class_names=class_names)
    n_after = 0
    for i, scene in enumerate(scenes):
        if corruption != CLEAN:
            scene = corrupt(scene, corruption, severity, seed=seed * 100_003 + i)
        n_after += len(scene["coord"])
        metrics.update(predict(scene), scene["segment"])
    n_before = sum(len(s["coord"]) for s in scenes)
    m = metrics.compute()
    row = {
        "corruption": corruption,
        "severity": severity,
        "seed": seed,
        **{k: m[k] for k in SCALAR_METRICS},
        "point_ratio": n_after / n_before,
    }
    names = class_names or [str(c) for c in range(num_classes)]
    row.update({f"iou_{n}": v for n, v in zip(names, m["iou"])})
    row.update({f"acc_{n}": v for n, v in zip(names, m["acc"])})
    row["confusion"] = encode_confusion(metrics.cm)
    return row


SCALAR_METRICS = ("oa", "macc", "miou", "fwiou", "mprec", "mf1", "kappa")


def encode_confusion(cm):
    """Matrice de confusion en texte (entiers séparés par des espaces, ligne par ligne) pour un CSV."""
    return " ".join(str(int(v)) for v in np.asarray(cm).ravel())


def decode_confusion(text):
    """Inverse de ``encode_confusion``."""
    values = np.array(str(text).split(), dtype=np.int64)
    n = int(round(np.sqrt(values.size)))
    if n * n != values.size:
        raise ValueError("matrice de confusion mal formée")
    return values.reshape(n, n)


def recompute(row):
    """Toutes les métriques d'une ligne à partir de sa matrice de confusion."""
    return metrics_from_confusion(decode_confusion(row["confusion"]))


def conditions(corruptions=None, severities=None):
    """Liste des conditions (perturbation, niveau), en commençant par la scène propre."""
    out = [(CLEAN, 0)]
    for name in corruptions or SEVERITIES:
        levels = range(1, len(SEVERITIES[name]) + 1)
        out += [(name, s) for s in levels if severities is None or s in severities]
    return out


def _miou_levels(rows):
    """mIoU moyenne sur les graines, par (perturbation, niveau)."""
    acc = {}
    for r in rows:
        acc.setdefault((r["corruption"], r["severity"]), []).append(r["miou"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def corruption_errors(rows, reference_rows):
    """CE et RCE par perturbation, relatifs au modèle de référence (voir l'en-tête du module).

    Seuls les niveaux évalués pour les deux modèles comptent. Renvoie
    ``{perturbation: {"ce": ..., "rce": ...}}`` (rapports, 1 = comme la référence).
    """
    model, ref = _miou_levels(rows), _miou_levels(reference_rows)
    clean, ref_clean = model.get((CLEAN, 0)), ref.get((CLEAN, 0))
    out = {}
    for name in dict.fromkeys(c for c, _ in model if c != CLEAN):
        levels = [k for k in model if k[0] == name and k in ref]
        if not levels:
            continue
        err = sum(1 - model[k] for k in levels)
        ref_err = sum(1 - ref[k] for k in levels)
        ce = err / ref_err if ref_err > 0 else float("nan")
        rce = float("nan")
        if clean is not None and ref_clean is not None:
            drop = sum(clean - model[k] for k in levels)
            ref_drop = sum(ref_clean - ref[k] for k in levels)
            rce = drop / ref_drop if ref_drop > 0 else float("nan")
        out[name] = {"ce": float(ce), "rce": float(rce)}
    return out


def relative_robustness(rows):
    """mIoU perturbé / mIoU propre, moyenné par perturbation (et sur les graines).

    ``rows`` : lignes produites par ``evaluate_condition`` pour un même modèle.
    """
    clean = np.mean([r["miou"] for r in rows if r["corruption"] == CLEAN])
    out = {}
    for name in dict.fromkeys(r["corruption"] for r in rows if r["corruption"] != CLEAN):
        corrupted = np.mean([r["miou"] for r in rows if r["corruption"] == name])
        out[name] = float(corrupted / clean) if clean > 0 else float("nan")
    return out
