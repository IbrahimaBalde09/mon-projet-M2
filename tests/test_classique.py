import argparse

import numpy as np
import pytest
from scipy.spatial import cKDTree

pytest.importorskip("sklearn")

from segbench.models.classique import (  # noqa: E402
    EIGEN_NAMES,
    ClassicSegmenter,
    eigen_features,
    feature_names,
    scene_features,
    voxel_majority,
    voxelize,
)
from segbench.predictors import build_predictor  # noqa: E402

FEAT = {n: i for i, n in enumerate(EIGEN_NAMES)}


def grid(a, b, step=0.02):
    u, v = np.meshgrid(np.arange(0, a, step), np.arange(0, b, step))
    return u.ravel(), v.ravel()


def features_of(points, k=30):
    f = eigen_features(points, cKDTree(points), k)
    return np.median(f, axis=0)


def test_sol_mur_et_ligne():
    rng = np.random.default_rng(0)
    u, v = grid(1, 1)
    sol = np.stack([u, v, np.zeros_like(u)], 1) + rng.normal(0, 1e-4, (len(u), 3))
    mur = np.stack([u, np.zeros_like(u), v], 1) + rng.normal(0, 1e-4, (len(u), 3))
    t = np.arange(0, 2, 0.01)
    ligne = np.stack([t, np.zeros_like(t), np.zeros_like(t)], 1) + rng.normal(0, 1e-4, (len(t), 3))

    f_sol, f_mur, f_ligne = features_of(sol), features_of(mur), features_of(ligne)
    for f in (f_sol, f_mur):   # plan : planéité dominante (0,875 sur une grille : voisinage pas tout à fait rond)
        assert f[FEAT["planeite"]] > 0.8 > f[FEAT["linearite"]] and f[FEAT["dispersion"]] < 0.01
    assert f_sol[FEAT["verticalite"]] < 0.05          # normale verticale
    assert f_mur[FEAT["verticalite"]] > 0.95          # normale horizontale
    assert f_ligne[FEAT["linearite"]] > 0.95


def test_voxels_et_classe_majoritaire():
    coord = np.array([[0.01, 0.01, 0], [0.02, 0.03, 0], [0.04, 0.01, 0], [0.5, 0.5, 0]])
    inverse, n = voxelize(coord, 0.05)
    assert n == 2 and len(set(inverse[:3])) == 1 and inverse[3] != inverse[0]
    labels = np.array([2, 2, 7, -1])
    maj = voxel_majority(labels, inverse, n, num_classes=13)
    assert maj[inverse[0]] == 2 and maj[inverse[3]] == -1   # voxel sans point annoté


def piece(seed=0, n_box=1):
    """Sol (1), deux murs (2) et des caisses (12) posées au sol, en couleur."""
    rng = np.random.default_rng(seed)
    u, v = grid(4, 3, 0.03)
    parts, labels = [np.stack([u, v, np.zeros_like(u)], 1)], [np.full(len(u), 1)]
    u, v = grid(4, 2.5, 0.03)
    parts.append(np.stack([u, np.zeros_like(u), v], 1))
    labels.append(np.full(len(u), 2))
    u, v = grid(3, 2.5, 0.03)
    parts.append(np.stack([np.zeros_like(u), u, v], 1))
    labels.append(np.full(len(u), 2))
    for _ in range(n_box):
        box = rng.uniform(0, 0.5, (3000, 3)) + [rng.uniform(1, 3), rng.uniform(1, 2), 0]
        parts.append(box)
        labels.append(np.full(len(box), 12))
    coord = np.concatenate(parts) + rng.normal(0, 0.003, (sum(map(len, parts)), 3))
    segment = np.concatenate(labels)
    color = rng.integers(0, 256, (len(coord), 3)).astype(np.uint8)
    return {"coord": coord.astype(np.float32), "color": color, "segment": segment}


@pytest.mark.parametrize("use_color", [True, False])
def test_apprend_une_piece_simple(use_color):
    model = ClassicSegmenter(13, use_color=use_color, n_estimators=20, n_jobs=1)
    samples = [model.room_samples(piece(seed=s, n_box=3), max_voxels=2000) for s in range(3)]
    model.fit(np.concatenate([s[0] for s in samples]), np.concatenate([s[1] for s in samples]))
    test = piece(seed=10, n_box=2)
    pred = model.predict_scene(test)
    assert pred.shape == test["segment"].shape
    assert (pred == test["segment"]).mean() > 0.9
    assert len(model.feature_importances()) == len(feature_names(use_color))


def test_couleur_exigee_et_sauvegarde(tmp_path):
    model = ClassicSegmenter(13, use_color=True, n_estimators=5, n_jobs=1)
    model.fit(*model.room_samples(piece(), max_voxels=1000))
    with pytest.raises(ValueError, match="no-color"):
        model.predict_scene({k: v for k, v in piece().items() if k != "color"})

    model.save(tmp_path / "model.joblib")
    args = argparse.Namespace(checkpoint=tmp_path / "model.joblib", config=None)
    predict = build_predictor(args, 13, "cpu")
    np.testing.assert_array_equal(predict(piece(seed=3)), model.predict_scene(piece(seed=3)))


def test_robuste_aux_points_aberrants():
    """Les hauteurs sont prises entre percentiles : quelques points très hauts ne changent rien."""
    scene = piece()
    X, _, _ = scene_features(scene["coord"], use_color=False)
    far = np.concatenate([scene["coord"], [[2, 2, 50.0]]])
    X2, _, _ = scene_features(far, use_color=False)
    names = feature_names(False)
    for name in ("hauteur_sol", "hauteur_plafond"):   # sans percentiles, hauteur_plafond bondirait de 47 m
        j = names.index(name)
        assert abs(np.median(X2[:, j]) - np.median(X[:, j])) < 0.01


def test_predict_scan_avec_la_methode_classique(tmp_path):
    """Un scan sans couleur, en millimètres et y vers le haut, segmenté par predict_scan.py."""
    import subprocess
    import sys
    from pathlib import Path

    o3d = pytest.importorskip("open3d")
    model = ClassicSegmenter(13, use_color=False, n_estimators=20, n_jobs=1)
    samples = [model.room_samples(piece(seed=s, n_box=3), max_voxels=2000) for s in range(3)]
    model.fit(np.concatenate([s[0] for s in samples]), np.concatenate([s[1] for s in samples]))
    model.save(tmp_path / "model.joblib")

    test = piece(seed=10, n_box=2)
    xyz = test["coord"][:, [0, 2, 1]].astype(np.float64) * 1000   # y vers le haut, en mm
    o3d.io.write_point_cloud(str(tmp_path / "scan.ply"), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz)))

    script = Path(__file__).resolve().parents[1] / "scripts" / "predict_scan.py"
    subprocess.run([sys.executable, str(script), "--checkpoint", str(tmp_path / "model.joblib"),
                    "--input", str(tmp_path / "scan.ply"), "--out", str(tmp_path / "seg.ply"),
                    "--scale", "0.001", "--up", "y", "--voxel-size", "0"], check=True, capture_output=True)
    pred = np.load(tmp_path / "seg.npy")
    assert pred.shape == test["segment"].shape
    assert (pred == test["segment"]).mean() > 0.9
