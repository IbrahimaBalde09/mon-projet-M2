"""Tests de PTv3 pré-entraîné sur S3DIS, sans le vrai réseau (un faux modèle le remplace)."""

import numpy as np
import torch

from segbench.models.ptv3_s3dis import NUM_CLASSES, model_inputs, ptv3_s3dis_predictor, voxel_pass
from segbench.normals import estimate_normals


def plane(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(0, 2, n), rng.uniform(0, 2, n), np.zeros(n)]


def test_normales_d_un_sol_pointent_vers_le_haut():
    sol = plane()
    plafond = sol + [0, 0, 3]
    normals = estimate_normals(np.r_[sol, plafond])
    assert normals.shape == (4000, 3) and normals.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    assert (normals[:2000, 2] > 0.99).all()     # sol : vers le haut (l'intérieur)
    assert (normals[2000:, 2] < -0.99).all()    # plafond : vers le bas


def test_un_point_par_cellule():
    coord = np.array([[0.001, 0, 0], [0.005, 0, 0], [0.5, 0, 0]])
    chosen, inverse, grid = voxel_pass(coord, np.random.default_rng(0))
    assert len(chosen) == 2 and inverse[0] == inverse[1] != inverse[2]
    assert chosen[inverse[2]] == 2 and grid.min() == 0


def test_entrees_du_reseau():
    coord = np.array([[0.0, 0, 0], [2, 4, 1]])
    data = model_inputs(coord, np.array([[0, 0, 0], [255, 255, 255.0]]), np.zeros((2, 3)),
                        np.zeros((2, 3), dtype=np.int64), "cpu")
    np.testing.assert_allclose(data["coord"][:, :2].numpy(), [[-1, -2], [1, 2]])   # centré en x et y
    np.testing.assert_allclose(data["feat"][:, :3].numpy(), [[-1] * 3, [1] * 3])   # couleur dans [-1, 1]
    assert data["offset"].tolist() == [2]


class FakeModel(torch.nn.Module):
    """Classe 1 si le point est au-dessus de 1 m, sinon 0 : vérifie que chaque point reçoit sa classe."""

    def forward(self, data):
        logits = torch.zeros((len(data["coord"]), NUM_CLASSES))
        logits[:, 1] = (data["coord"][:, 2] > 1).float() * 10
        return logits


def test_prediction_par_point_avec_et_sans_tuiles():
    coord = np.r_[plane(), plane(seed=1) + [0, 0, 2]]
    scene = {"coord": coord, "color": None}
    truth = (coord[:, 2] > 1).astype(int)
    for max_voxels in (10**6, 500):          # une seule passe, puis découpage en tuiles
        pred = ptv3_s3dis_predictor("cpu", model=FakeModel(), max_voxels=max_voxels)(scene)
        assert pred.shape == (4000,) and (pred == truth).all()


def test_sorties_de_torch_pointcloud_remises_dans_l_ordre_de_s3dis():
    from segbench.models.ptv3_s3dis import HEAD_ORDER, TorchPointcloudPTv3

    class Inner(torch.nn.Module):   # sortie i = classe HEAD_ORDER[i] : renvoie l'identité
        def forward(self, x, pos_grid, batch, pos=None):
            return torch.eye(NUM_CLASSES)

    data = {"feat": None, "grid_coord": None, "batch": None, "coord": None}
    out = TorchPointcloudPTv3(Inner())(data)
    for i, cls in enumerate(HEAD_ORDER):     # le score de la sortie i doit arriver dans la colonne de sa classe
        assert out[i].argmax() == cls
