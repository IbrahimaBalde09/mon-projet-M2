"""Compare plusieurs méthodes à partir de leurs fichiers de résultats.

Exemple :
    python scripts/compare_methods.py \
        --metrics classique=outputs/classique/metrics.json \
                  classique_sans_couleur=outputs/classique_sans_couleur/metrics.json \
                  pointnet2=outputs/pointnet2/metrics.json \
        --robustness outputs/robustesse/*.csv \
        --complexity outputs/complexite/*.csv \
        --reference classique \
        --out outputs/comparaison

Chaque source est facultative : le rapport contient les sections pour
lesquelles il y a des données. Les noms de méthodes doivent être les mêmes
partout (colonne ``model`` des CSV, nom donné avant ``=`` pour les métriques).

Sorties dans ``--out`` : ``comparaison.md`` (tableaux prêts à copier dans
docs/resultats.md) et les figures PNG qu'il cite.
"""

import argparse
import re
from pathlib import Path

from segbench.comparison import (
    by_model, class_names, clean_metrics, corruption_error_summary, fmt, fmt_p, markdown_table, paired_rooms, paired_summary,
    parse_named, read_csv, read_metrics, robustness_levels, robustness_summary,
)
from segbench.complexity import FACTOR_LABELS, correlations
from segbench import figures
from segbench.figures import CORRUPTION_TITLES


def slug(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def bold_best(cells, values):
    """Met en gras la (ou les) meilleure(s) valeur(s) d'une ligne, telles qu'affichées.

    Rien en gras si toutes les valeurs affichées sont égales.
    """
    shown = {c for c, v in zip(cells, values) if v is not None}
    if len(shown) < 2:
        return cells
    best = max(v for v in values if v is not None)
    best_cell = fmt(best)
    return [f"**{c}**" if v is not None and c == best_cell else c for c, v in zip(cells, values)]


OVERALL = [("oa", "OA"), ("macc", "mAcc"), ("miou", "mIoU"), ("fwiou", "FWIoU"), ("mprec", "mPrec"),
           ("mf1", "mF1"), ("kappa", "κ")]


def section_overall(metrics, rr):
    keys = [(k, label) for k, label in OVERALL if any(k in v for v in metrics.values())]
    methods = list(metrics)
    columns = []
    for k, _ in keys:
        vals = [metrics[m].get(k) for m in methods]
        columns.append(bold_best([fmt(v) if v is not None else "–" for v in vals], vals))
    mrr = [rr.get(m, {}).get("moyenne") for m in methods]
    columns.append(bold_best([fmt(v) if v is not None else "–" for v in mrr], mrr))
    rows = [[m] + [col[i] for col in columns] for i, m in enumerate(methods)]
    return ["## Tableau d'ensemble", "",
            markdown_table(["Méthode"] + [label for _, label in keys] + ["mRR"], rows), "",
            "*En %, nuage propre (κ : kappa de Cohen × 100). OA : points bien classés ; mAcc : exactitude moyenne "
            "par classe ; mIoU : IoU moyenne par classe (métrique principale) ; FWIoU : IoU pondérée par la "
            "fréquence des classes ; mPrec, mF1 : précision et F1 moyens par classe. mRR : taux de résilience "
            "moyen, mIoU perturbée ÷ mIoU propre, sur les perturbations géométriques (le retrait de la couleur est "
            "à part, car il ne s'applique pas aux méthodes sans couleur).*", ""]


def section_corruption_errors(models, reference):
    lines = ["### Erreur de corruption (mCE, RmCE)", "",
             f"Référence : **{reference}** (100 %). CE : erreur (1 − mIoU) cumulée sur les niveaux, rapportée à "
             "celle de la référence ; RCE : même rapport sur la chute par rapport au nuage propre. "
             "Moins de 100 % : plus robuste que la référence. Le mCE mêle précision et robustesse, le RmCE ne "
             "mesure que la chute (indéfini si la référence ne chute pas).", ""]
    methods = list(models)
    ce = {m: corruption_error_summary(models[m], models[reference]) for m in methods}
    corruptions = [c for c in dict.fromkeys(c for m in methods for c in ce[m]) if c != "moyenne"] + ["moyenne"]
    rows = []
    for c in corruptions:
        cells = []
        for m in methods:
            v = ce[m].get(c)
            cells.append("–" if v is None else f"{fmt(v['ce'])} / {fmt(v['rce'])}")
        label = "**mCE / RmCE**" if c == "moyenne" else CORRUPTION_TITLES.get(c, c)
        rows.append([label] + cells)
    return lines + [markdown_table(["Perturbation (CE / RCE)"] + methods, rows), ""]


def section_classes(metrics, out):
    classes = class_names(next(iter(metrics.values())))
    methods = list(metrics)
    rows = []
    for c in classes:
        vals = [metrics[m].get(f"iou_{c}") for m in methods]
        rows.append([c] + bold_best([fmt(v) for v in vals], vals))
    figures.iou_per_class(metrics, classes, out / "iou_par_classe.png")
    return ["## IoU par classe", "", markdown_table(["Classe"] + methods, rows), "",
            "![IoU par classe](iou_par_classe.png)", ""]


def section_robustness(rob_rows, rr, out, reference=None):
    models = by_model(rob_rows)
    corruptions = list(dict.fromkeys(r["corruption"] for r in rob_rows if r["corruption"] != "clean"))
    methods = list(models)
    rows = []
    for c in corruptions + ["moyenne"]:
        vals = [rr[m].get(c) for m in methods]
        rows.append([CORRUPTION_TITLES.get(c, c)] + bold_best([fmt(v) for v in vals], vals))
    lines = ["## Robustesse", "", "Robustesse relative (mIoU perturbée ÷ mIoU propre, en %). "
             "La moyenne exclut le retrait de la couleur :", "",
             markdown_table(["Perturbation"] + methods, rows), ""]

    levels = {m: robustness_levels(rs) for m, rs in models.items()}
    detail = []
    for c in corruptions:
        sev = sorted({s for m in methods for (cc, s) in levels[m] if cc == c})
        for s in sev:
            vals = [levels[m].get((c, s)) for m in methods]
            detail.append([f"{CORRUPTION_TITLES.get(c, c)}, niveau {s}"] + bold_best([fmt(v) for v in vals], vals))
    lines += ["mIoU par niveau (%) :", "", markdown_table(["Condition"] + methods, detail), ""]

    if reference in models and len(models) > 1:
        lines += section_corruption_errors(models, reference)

    figures.robustness_curves(rob_rows, out / "robustesse_courbes.png")
    figures.relative_robustness_bars(rr, out / "robustesse_relative.png")
    lines += ["![Courbes de robustesse](robustesse_courbes.png)", "",
              "![Robustesse relative](robustesse_relative.png)", ""]
    return lines


def section_complexity(cx, out, n_perm):
    corrs = {m: correlations(rows, n_perm=n_perm) for m, rows in cx.items()}
    methods = list(cx)
    factors = list(dict.fromkeys(f for c in corrs.values() for f in c))
    rows = []
    for f in factors:
        cells = []
        for m in methods:
            c = corrs[m].get(f)
            cells.append("–" if c is None else fmt(c["rho"], 2, 1) + (" *" if c["p"] < 0.05 else ""))
        rows.append([FACTOR_LABELS.get(f, f)] + cells)
    figures.complexity_rho_bars(corrs, out / "complexite_rho.png")
    return ["## Complexité des scènes", "",
            "ρ de Spearman entre la mIoU par pièce et chaque facteur (* : p < 0,05, test de permutation) :", "",
            markdown_table(["Facteur"] + methods, rows), "",
            "![Corrélations avec la complexité](complexite_rho.png)", ""]


def section_paired(cx, reference, out, n_perm):
    lines = ["## Comparaison appariée par pièce", "",
             f"Référence : **{reference}**. Gain = mIoU de la méthode − mIoU de la référence, pièce par pièce "
             "(points de pourcentage). Test du signe exact sur les pièces gagnées et perdues.", ""]
    summary_rows, detail = [], []
    for m, rows in cx.items():
        if m == reference:
            continue
        pairs = paired_rooms(cx[reference], rows)
        if not pairs:
            continue
        s = paired_summary(pairs, n_perm=n_perm)
        summary_rows.append([m, s["n"], fmt(s["gain_moyen"]), f"[{fmt(s['ic95'][0])} ; {fmt(s['ic95'][1])}]",
                             fmt(s["gain_median"]),
                             f"{s['gagnees']} / {s['perdues']}", fmt_p(s["p_signe"])])
        name = f"apparie_{slug(m)}.png"
        figures.paired_scatter(pairs, reference, m, out / name)
        corr_rows = [[FACTOR_LABELS.get(f, f), fmt(c["rho"], 2, 1), fmt_p(c["p"])]
                     for f, c in sorted(s["correlations"].items(), key=lambda kv: -abs(kv[1]["rho"]))]
        detail += [f"### {m} contre {reference}", "",
                   "Dans quelles pièces le gain est-il le plus grand ? ρ de Spearman entre le gain et chaque facteur "
                   "(ρ > 0 : la méthode gagne surtout dans les pièces où le facteur est grand).", "",
                   markdown_table(["Facteur", "ρ", "p"], corr_rows), "", f"![{m} contre {reference}]({name})", ""]
    if not summary_rows:
        return []
    lines += [markdown_table(["Méthode", "Pièces", "Gain moyen", "IC 95 %", "Gain médian", "Gagnées / perdues",
                              "p (signe)"], summary_rows), "",
              "*IC 95 % : intervalle de confiance du gain moyen, par bootstrap sur les pièces (10 000 tirages). "
              "S'il ne contient pas 0, le gain ne tient pas au choix de quelques pièces.*", ""]
    return lines + detail


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", nargs="*", default=[], help="nom=chemin/metrics.json (une par méthode)")
    parser.add_argument("--robustness", nargs="*", type=Path, default=[], help="CSV de eval_robustness.py")
    parser.add_argument("--complexity", nargs="*", type=Path, default=[], help="CSV de eval_complexity.py")
    parser.add_argument("--reference", help="méthode de référence pour la comparaison appariée et le mCE "
                                            "(défaut : la première)")
    parser.add_argument("--n-perm", type=int, default=10_000, help="permutations pour les p-valeurs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.metrics or args.robustness or args.complexity):
        parser.error("aucune source : donner --metrics, --robustness ou --complexity")
    args.out.mkdir(parents=True, exist_ok=True)

    metrics = {name: read_metrics(path) for name, path in parse_named(args.metrics)}
    rob_rows = [r for p in args.robustness for r in read_csv(p)]
    rob = by_model(rob_rows)
    for m, rows in rob.items():  # la ligne « clean » du banc sert de métriques si besoin
        if m not in metrics and (c := clean_metrics(rows)) is not None:
            metrics[m] = c
    rr = {m: robustness_summary(rows) for m, rows in rob.items()}
    cx = by_model([r for p in args.complexity for r in read_csv(p) if r.get("condition", "propre") == "propre"])

    lines = ["# Comparaison des méthodes", "",
             "Généré par `scripts/compare_methods.py`. S3DIS, Area 5.", ""]
    if metrics:
        lines += section_overall(metrics, rr) + section_classes(metrics, args.out)
    if rob_rows:
        lines += section_robustness(rob_rows, rr, args.out, reference=args.reference or next(iter(rob)))
    if cx:
        lines += section_complexity(cx, args.out, args.n_perm)
        reference = args.reference or next(iter(cx))
        if reference not in cx:
            parser.error(f"référence « {reference} » absente des CSV de complexité : {', '.join(cx)}")
        lines += section_paired(cx, reference, args.out, args.n_perm)

    report = args.out / "comparaison.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {report}")
    for p in sorted(args.out.glob("*.png")):
        print(f"-> {p}")


if __name__ == "__main__":
    main()
