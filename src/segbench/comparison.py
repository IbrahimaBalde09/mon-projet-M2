"""Comparaison de plusieurs méthodes à partir de leurs fichiers de résultats.

Trois sources, toutes produites par les scripts du banc :
  - métriques globales (``metrics.json`` ou ligne ``clean`` d'un CSV de robustesse) ;
  - CSV de robustesse (``eval_robustness.py``) ;
  - CSV de complexité par pièce (``eval_complexity.py``).

La comparaison par pièce est appariée : deux méthodes sont jugées sur les
mêmes pièces. On rapporte le gain moyen et la part de pièces gagnées, avec un
test du signe exact, puis on cherche dans quelles pièces le gain est le plus
grand (corrélation de Spearman entre gain et facteurs de complexité).
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

from segbench.complexity import FACTORS, correlations
from segbench.robustness import CLEAN, SCALAR_METRICS, corruption_errors, relative_robustness

TEXT_COLUMNS = ("model", "condition", "room", "room_type", "corruption", "confusion")


def _to_number(key, value):
    if key in TEXT_COLUMNS:
        return value
    try:
        return int(value) if key in ("severity", "seed") else float(value)
    except (TypeError, ValueError):
        return value


def read_csv(path):
    """Lit un CSV du banc en convertissant les colonnes numériques."""
    with open(path, encoding="utf-8") as f:
        return [{k: _to_number(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def read_metrics(path):
    """Lit un ``metrics.json`` (même format qu'une ligne de robustesse)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_model(rows):
    """Regroupe des lignes par valeur de la colonne ``model``, dans l'ordre d'apparition."""
    out = {}
    for r in rows:
        out.setdefault(r["model"], []).append(r)
    return out


def clean_metrics(rows):
    """Moyenne (sur les graines) des lignes ``clean`` d'un banc de robustesse."""
    clean = [r for r in rows if r["corruption"] == CLEAN]
    if not clean:
        return None
    keys = [k for k in clean[0] if k in SCALAR_METRICS or k.startswith(("iou_", "acc_"))]
    return {k: float(np.mean([r[k] for r in clean])) for k in keys if r_is_number(clean, k)}


def r_is_number(rows, key):
    return all(isinstance(r.get(key), (int, float)) for r in rows)


def class_names(metrics):
    """Noms des classes, dans l'ordre des colonnes ``iou_*``."""
    return [k[4:] for k in metrics if k.startswith("iou_")]


# Exclues de la moyenne : une méthode sans couleur ne peut pas être évaluée
# sur ces perturbations, ce qui rendrait les moyennes incomparables.
NOT_IN_MEAN = ("drop_color",)


def robustness_summary(rows):
    """Robustesse relative par perturbation et sa moyenne (``moyenne``), pour un modèle.

    La moyenne porte sur les perturbations géométriques seulement (voir ``NOT_IN_MEAN``).
    """
    rr = relative_robustness(rows)
    geometric = [v for k, v in rr.items() if k not in NOT_IN_MEAN]
    if geometric:
        rr["moyenne"] = float(np.mean(geometric))
    return rr


def corruption_error_summary(rows, reference_rows):
    """CE et RCE par perturbation, puis mCE et RmCE (moyennes sur les perturbations géométriques)."""
    ce = corruption_errors(rows, reference_rows)
    geometric = [v for k, v in ce.items() if k not in NOT_IN_MEAN]
    if geometric:
        ce["moyenne"] = {key: float(np.nanmean([v[key] for v in geometric])) if any(
            not math.isnan(v[key]) for v in geometric) else float("nan") for key in ("ce", "rce")}
    return ce


def robustness_levels(rows):
    """mIoU moyenne (sur les graines) par (perturbation, niveau)."""
    acc = {}
    for r in rows:
        acc.setdefault((r["corruption"], r["severity"]), []).append(r["miou"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def sign_test_p(wins, losses):
    """p-valeur bilatérale exacte du test du signe (les égalités sont écartées)."""
    n = wins + losses
    if n == 0:
        return float("nan")
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def paired_rooms(reference, other, target="miou"):
    """Apparie deux CSV de complexité par pièce ; ``gain`` = autre − référence.

    Les facteurs de complexité sont repris de la référence (ce sont les mêmes
    pièces). Les pièces absentes d'un des deux fichiers sont ignorées.
    """
    ref = {r["room"]: r for r in reference}
    out = []
    for r in other:
        base = ref.get(r["room"])
        if base is None:
            continue
        row = {k: v for k, v in base.items() if k in FACTORS or k in ("room", "room_type")}
        row["reference"] = base[target]
        row["autre"] = r[target]
        row["gain"] = r[target] - base[target]
        out.append(row)
    return out


def bootstrap_ci(values, n_boot=10_000, level=0.95, seed=0, stat=np.mean):
    """Intervalle de confiance percentile de ``stat`` par bootstrap (rééchantillonnage avec remise).

    Ici, les unités rééchantillonnées sont les pièces : l'intervalle dit à quel
    point le résultat dépend des pièces qui composent le jeu de test.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    stats = stat(values[idx], axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def paired_summary(pairs, n_perm=10_000, seed=0):
    """Gain moyen (et son IC à 95 % par bootstrap sur les pièces), gain médian,
    pièces gagnées / perdues, test du signe, lien gain–complexité."""
    gains = np.array([p["gain"] for p in pairs], dtype=np.float64)
    wins, losses = int(np.sum(gains > 0)), int(np.sum(gains < 0))
    low, high = bootstrap_ci(gains, seed=seed)
    return {
        "n": len(pairs),
        "gain_moyen": float(gains.mean()) if len(gains) else float("nan"),
        "ic95": (low, high),
        "gain_median": float(np.median(gains)) if len(gains) else float("nan"),
        "gagnees": wins,
        "perdues": losses,
        "p_signe": sign_test_p(wins, losses),
        "correlations": correlations(pairs, target="gain", n_perm=n_perm, seed=seed) if len(pairs) >= 3 else {},
    }


def fmt(x, digits=1, scale=100):
    """Nombre à la française (virgule décimale) ; tiret si absent."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x * scale:.{digits}f}".replace(".", ",").replace("-", "−")


def fmt_p(p):
    if p is None or math.isnan(p):
        return "–"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def parse_named(values):
    """``nom=chemin`` -> (nom, Path) ; sans ``=``, le nom est celui du dossier parent."""
    out = []
    for v in values:
        name, sep, path = v.partition("=")
        if not sep:
            path, name = name, Path(name).parent.name
        out.append((name, Path(path)))
    return out
