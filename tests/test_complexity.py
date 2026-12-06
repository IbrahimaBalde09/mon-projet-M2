import numpy as np
import pytest

from segbench.complexity import add_derived, by_bins, correlations, permutation_p, room_metrics, spearman


def test_spearman_monotone_et_inverse():
    x = np.arange(20)
    assert spearman(x, x**3) == pytest.approx(1.0)          # monotone, non linéaire
    assert spearman(x, -np.exp(x / 5)) == pytest.approx(-1.0)


def test_spearman_ex_aequo_et_constante():
    # valeur de référence : scipy.stats.spearmanr([1, 2, 2, 3], [1, 3, 2, 4]) = 0.9486...
    assert spearman([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(0.948683, abs=1e-6)
    assert np.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4]))


def test_spearman_ignore_les_nan():
    assert spearman([1, 2, np.nan, 3, 4], [2, 4, 0, 6, 8]) == pytest.approx(1.0)


def test_p_valeur_petite_si_lien_fort_grande_sinon():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    assert permutation_p(x, -x + 0.1 * rng.normal(size=40), n_perm=2000) < 0.01
    assert permutation_p(x, rng.normal(size=40), n_perm=2000) > 0.05


def test_correlations_et_terciles():
    # plus d'objets -> moins bonne mIoU
    rows = [{"n_objects": n, "area_m2": 20.0, "miou": 0.8 - 0.02 * n} for n in range(15)]
    corr = correlations(rows, factors=("n_objects", "area_m2", "absent"), n_perm=500)
    assert corr["n_objects"]["rho"] == pytest.approx(-1.0)
    assert np.isnan(corr["area_m2"]["rho"])     # constante
    assert "absent" not in corr
    bins = by_bins(rows, "n_objects")
    assert [b["n"] for b in bins] == [5, 5, 5]
    assert bins[0]["mean"] > bins[1]["mean"] > bins[2]["mean"]
    assert (bins[0]["min"], bins[2]["max"]) == (0, 14)


def test_metriques_par_piece():
    target = np.array([0, 0, 1, 1, -1])
    pred = np.array([0, 0, 1, 2, 2])            # une erreur, le point ignoré ne compte pas
    m = room_metrics(pred, target, num_classes=3)
    assert m["oa"] == pytest.approx(0.75)
    # IoU : classe 0 = 1, classe 1 = 1/2 (l'erreur compte), classe 2 (absente, prédite à tort) hors moyenne
    assert m["miou"] == pytest.approx(0.75)
    assert m["miou_toutes"] == pytest.approx(0.5)    # ancienne définition : classe 2 comptée pour 0


def test_densite_objets():
    assert add_derived({"n_objects": 10, "area_m2": 20.0})["objects_per_m2"] == pytest.approx(0.5)
    assert "objects_per_m2" not in add_derived({"area_m2": 20.0})
