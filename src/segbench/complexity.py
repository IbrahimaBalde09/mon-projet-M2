"""Axe « complexité des scènes » : relier la performance par pièce à sa complexité.

    room_metrics     OA, mAcc, mIoU d'une seule pièce
    spearman         corrélation de rang de Spearman (sans scipy)
    permutation_p    p-valeur d'un test de permutation sur cette corrélation
    correlations     corrélation entre chaque facteur de complexité et la mIoU
    by_bins          mIoU moyenne par tranche (faible / moyenne / forte) d'un facteur

Pourquoi Spearman plutôt que Pearson : on cherche si « plus d'objets » va avec
« moins bonne mIoU », sans supposer une relation linéaire, et la corrélation de
rang est peu sensible aux pièces extrêmes (un grand hall, un placard vide).

Attention à l'interprétation : les facteurs sont liés entre eux (une grande
pièce a souvent plus d'objets). Une corrélation n'isole pas une cause ; c'est
le rôle des perturbations contrôlées (corruptions.py) pour la densité et le
bruit. Pour la complexité, qu'on ne peut pas perturber, on s'appuie sur ces
corrélations, avec prudence, sur l'Area 5 (une soixantaine de pièces).
"""

import numpy as np

from segbench.metrics import confusion_matrix, metrics_from_confusion

# Facteurs de complexité étudiés (colonnes produites par stats.room_stats,
# plus la densité d'objets calculée ici).
FACTORS = ("n_points", "area_m2", "density_m2", "n_objects", "objects_per_m2",
           "n_classes", "class_entropy", "frac_clutter")

FACTOR_LABELS = {
    "n_points": "nombre de points",
    "area_m2": "surface (m²)",
    "density_m2": "points par m² au sol",
    "n_objects": "nombre d'objets",
    "objects_per_m2": "objets par m²",
    "n_classes": "nombre de classes",
    "class_entropy": "entropie des classes (bits)",
    "frac_clutter": "part de « clutter »",
}


def room_metrics(pred, target, num_classes, ignore_index=-1):
    """Métriques d'une pièce : la mIoU est la moyenne sur les classes présentes dans la pièce.

    Les erreurs comptent toujours (un point mal classé fait baisser l'IoU de sa
    vraie classe). En revanche, une classe absente de la pièce mais prédite par
    erreur n'entre pas dans la moyenne avec un IoU de 0. Sinon les pièces
    simples (un couloir à 5 classes) seraient pénalisées mécaniquement : sur
    S3DIS, cela créait une fausse corrélation positive entre le nombre de
    classes et la mIoU (rho = +0,71 avec la méthode classique).
    ``miou_toutes`` garde l'ancienne définition, pour comparaison.
    """
    cm = confusion_matrix(pred, target, num_classes, ignore_index)
    m = metrics_from_confusion(cm)
    present = cm.sum(axis=1) > 0
    def on_present(x):
        return float(np.nanmean(x[present])) if present.any() else float("nan")

    return {"oa": float(m["oa"]), "macc": float(m["macc"]),
            "miou": on_present(m["iou"]), "miou_toutes": float(m["miou"]),
            "mprec": on_present(m["precision"]), "mf1": on_present(m["f1"]),
            "fwiou": float(m["fwiou"]), "kappa": float(m["kappa"])}


def add_derived(stats):
    """Ajoute les facteurs dérivés (densité d'objets) à une ligne de room_stats."""
    out = dict(stats)
    if "n_objects" in out and out.get("area_m2", 0) > 0:
        out["objects_per_m2"] = out["n_objects"] / out["area_m2"]
    return out


def _ranks(x):
    """Rangs (à partir de 1), avec rang moyen pour les ex aequo."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tie = x == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks


def spearman(x, y):
    """Corrélation de rang de Spearman ; NaN si une des variables est constante."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    keep = ~(np.isnan(x) | np.isnan(y))
    rx, ry = _ranks(x[keep]), _ranks(y[keep])
    if len(rx) < 3 or rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def permutation_p(x, y, n_perm=10_000, seed=0):
    """p-valeur bilatérale : part des permutations de y donnant |rho| au moins aussi grand."""
    rho = spearman(x, y)
    if np.isnan(rho):
        return float("nan")
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    keep = ~(np.isnan(x) | np.isnan(y))
    rx, ry = _ranks(x[keep]), _ranks(y[keep])
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(ry) for _ in range(n_perm)])
    rx_c = (rx - rx.mean()) / rx.std()
    perms_c = (perms - ry.mean()) / ry.std()
    null = perms_c @ rx_c / len(rx)
    return float((1 + np.sum(np.abs(null) >= abs(rho) - 1e-12)) / (n_perm + 1))


def correlations(rows, factors=FACTORS, target="miou", n_perm=10_000, seed=0):
    """Pour chaque facteur présent dans les lignes : (rho de Spearman, p-valeur, nb de pièces)."""
    out = {}
    y = [r[target] for r in rows]
    for f in factors:
        if not all(f in r for r in rows):
            continue
        x = [r[f] for r in rows]
        out[f] = {"rho": spearman(x, y), "p": permutation_p(x, y, n_perm, seed), "n": len(rows)}
    return out


def by_bins(rows, factor, target="miou", n_bins=3):
    """Découpe les pièces en tranches de même effectif selon ``factor`` (terciles par défaut).

    Renvoie une liste de dicts : bornes de la tranche, nombre de pièces, moyenne de ``target``.
    """
    rows = sorted(rows, key=lambda r: r[factor])
    out = []
    for chunk in np.array_split(np.arange(len(rows)), n_bins):
        if len(chunk) == 0:
            continue
        sub = [rows[i] for i in chunk]
        out.append({"min": sub[0][factor], "max": sub[-1][factor], "n": len(sub),
                    "mean": float(np.mean([r[target] for r in sub]))})
    return out
