import numpy as np
import pytest

pytest.importorskip("scipy")

from segbench.denoise import denoised_predictor, plane_projection, preprocess, statistical_outlier_removal, voxel_mean


def noisy_floor(n=4000, sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    coord = np.c_[rng.uniform(0, 4, n), rng.uniform(0, 4, n), rng.normal(0, sigma, n)]
    return {"coord": coord, "color": rng.uniform(0, 255, (n, 3)), "segment": np.zeros(n, dtype=np.int64)}


def test_plan_reduit_le_bruit_d_un_sol():
    scene = noisy_floor()
    clean, source = plane_projection(scene, k=16)
    assert np.std(clean["coord"][:, 2]) < 0.4 * np.std(scene["coord"][:, 2])
    np.testing.assert_array_equal(source, np.arange(len(source)))


def test_sor_retire_les_points_isoles_et_rend_une_source_pour_tous():
    scene = noisy_floor(sigma=0.002)
    far = {"coord": np.array([[2.0, 2.0, 3.0], [1.0, 3.0, -2.5]]), "color": np.zeros((2, 3)),
           "segment": np.zeros(2, dtype=np.int64)}
    scene = {k: np.concatenate([scene[k], far[k]]) for k in scene}
    clean, source = statistical_outlier_removal(scene, k=16, ratio=2.0)
    n = len(scene["coord"])
    assert len(clean["coord"]) < n
    assert not np.any(clean["coord"][:, 2] > 1)          # les deux points isolés ont disparu
    assert source.shape == (n,) and source.max() < len(clean["coord"])


def test_voxel_moyenne_et_correspondance():
    scene = {"coord": np.array([[0.001, 0, 0], [0.003, 0, 0], [0.5, 0.5, 0.5]]),
             "color": np.array([[0, 0, 0], [100, 100, 100], [50, 50, 50]], dtype=np.float64),
             "segment": np.array([1, 1, 2])}
    clean, source = voxel_mean(scene, voxel_size=0.02)
    assert len(clean["coord"]) == 2
    assert source[0] == source[1] != source[2]
    np.testing.assert_allclose(clean["color"][source[0]], [50, 50, 50])
    np.testing.assert_allclose(clean["coord"][source[0]], [0.002, 0, 0])


def test_enveloppe_rend_une_classe_par_point_d_origine():
    scene = noisy_floor(n=500)
    seen = {}

    def predict(s):
        seen["n"] = len(s["coord"])
        return (s["coord"][:, 0] > 2).astype(np.int64)

    for method in ("sor", "plan", "voxel", "sor+plan"):
        pred = denoised_predictor(predict, method, voxel_size=0.2)(scene)
        assert pred.shape == (500,)
    assert seen["n"] < 500                               # le voxel a bien réduit le nuage vu par le modèle
    assert denoised_predictor(predict, "aucun") is predict
    with pytest.raises(ValueError):
        preprocess(scene, "inconnu")
