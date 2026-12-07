"""Figures de comparaison entre méthodes (matplotlib, sans affichage)."""

import math
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from segbench.complexity import FACTOR_LABELS

CORRUPTION_TITLES = {
    "random_subsample": "Densité (tirage aléatoire)",
    "voxel_subsample": "Densité (voxels)",
    "gaussian_noise": "Bruit gaussien",
    "add_outliers": "Points aberrants",
    "local_dropout": "Occlusions",
    "drop_color": "Sans couleur",
    "moyenne": "Moyenne",
}

COLORS = plt.cm.tab10.colors


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _grouped_bars(ax, groups, series, values, scale=100):
    """Barres groupées : ``values[serie][groupe]`` ; une couleur par série."""
    width = 0.8 / max(1, len(series))
    x = np.arange(len(groups))
    for k, s in enumerate(series):
        y = [scale * values[s].get(g, np.nan) for g in groups]
        ax.bar(x + (k - (len(series) - 1) / 2) * width, y, width, label=s, color=COLORS[k % 10])
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    return x


def robustness_curves(rows, path):
    """mIoU selon le niveau, une case par perturbation, une courbe par modèle.

    Moyenne sur les graines (barres d'erreur = écart-type). La ligne pointillée
    rappelle la mIoU sur la scène propre.
    """
    models = list(dict.fromkeys(r["model"] for r in rows))
    corruptions = list(dict.fromkeys(r["corruption"] for r in rows if r["corruption"] != "clean"))
    if not corruptions:
        raise ValueError("aucune perturbation dans les lignes")
    values = defaultdict(list)  # (modèle, perturbation, niveau) -> mIoU (%) par graine
    for r in rows:
        values[r["model"], r["corruption"], r["severity"]].append(100 * r["miou"])

    cols = min(3, len(corruptions))
    nrows = math.ceil(len(corruptions) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4.2 * cols, 3.4 * nrows), squeeze=False, sharey=True)
    for ax, corruption in zip(axes.flat, corruptions):
        all_levels = sorted({s for (_, c, s) in values if c == corruption})
        for k, model in enumerate(models):
            levels = sorted(s for (m, c, s) in values if m == model and c == corruption)
            if not levels:
                continue
            mean = [np.mean(values[model, corruption, s]) for s in levels]
            std = [np.std(values[model, corruption, s]) for s in levels]
            ax.errorbar(levels, mean, yerr=std, marker="o", capsize=3, color=COLORS[k % 10], label=model)
            if values.get((model, "clean", 0)):
                ax.axhline(np.mean(values[model, "clean", 0]), ls="--", lw=1, color=COLORS[k % 10], alpha=0.6)
        ax.set_title(CORRUPTION_TITLES.get(corruption, corruption))
        ax.set_xlabel("niveau de sévérité")
        ax.set_xticks(all_levels)
        ax.set_ylim(0, 103)  # même échelle partout ; marge pour voir une courbe à 100 %
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("mIoU (%)")
    for ax in list(axes.flat)[len(corruptions):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    return _save(fig, path)


def iou_per_class(metrics, classes, path):
    """IoU par classe, une barre par méthode. ``metrics[méthode]`` contient les ``iou_*``."""
    methods = list(metrics)
    values = {m: {c: metrics[m].get(f"iou_{c}", np.nan) for c in classes} for m in methods}
    fig, ax = plt.subplots(figsize=(max(7, 0.75 * len(classes) * max(1, len(methods)) ** 0.5), 3.8))
    _grouped_bars(ax, classes, methods, values)
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_ylabel("IoU (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)
    return _save(fig, path)


def relative_robustness_bars(summaries, path):
    """Robustesse relative par perturbation ; ``summaries[méthode][perturbation]``."""
    methods = list(summaries)
    groups = list(dict.fromkeys(k for s in summaries.values() for k in s if k != "moyenne"))
    if any("moyenne" in s for s in summaries.values()):
        groups.append("moyenne")
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(groups)), 3.6))
    _grouped_bars(ax, groups, methods, summaries)
    ax.set_xticklabels([CORRUPTION_TITLES.get(g, g) for g in groups], rotation=20, ha="right")
    ax.axhline(100, color="black", lw=0.8)
    ax.set_ylabel("mIoU perturbée / propre (%)")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8)
    return _save(fig, path)


def complexity_rho_bars(corrs, path):
    """Spearman rho (mIoU par pièce vs facteur) ; ``corrs[méthode][facteur] = {"rho", "p"}``.

    Les barres hachurées ne sont pas significatives (p ≥ 0,05).
    """
    methods = list(corrs)
    factors = list(dict.fromkeys(f for c in corrs.values() for f in c))
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(factors)), 3.8))
    width = 0.8 / max(1, len(methods))
    x = np.arange(len(factors))
    for k, m in enumerate(methods):
        for j, f in enumerate(factors):
            c = corrs[m].get(f)
            if c is None:
                continue
            ax.bar(x[j] + (k - (len(methods) - 1) / 2) * width, c["rho"], width, color=COLORS[k % 10],
                   hatch=None if c["p"] < 0.05 else "//", edgecolor="white", label=m if j == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([FACTOR_LABELS.get(f, f) for f in factors], rotation=30, ha="right")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("ρ de Spearman avec la mIoU")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, title="hachuré : p ≥ 0,05", title_fontsize=7)
    return _save(fig, path)


def paired_scatter(pairs, reference, other, path):
    """mIoU par pièce : référence en abscisse, autre méthode en ordonnée (diagonale = égalité)."""
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    x = [100 * p["reference"] for p in pairs]
    y = [100 * p["autre"] for p in pairs]
    ax.scatter(x, y, s=18, alpha=0.75, color=COLORS[0])
    ax.plot([0, 100], [0, 100], color="black", lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel(f"mIoU par pièce, {reference} (%)")
    ax.set_ylabel(f"mIoU par pièce, {other} (%)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    return _save(fig, path)
