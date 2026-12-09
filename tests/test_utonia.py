"""Utonia dans le banc, testé avec un faux encodeur (le vrai demande un GPU NVIDIA et ses poids)."""

import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from segbench.models.utonia import (LinearHead, UtoniaFeatures, checkpoint_dict, install_scatter_shim,
                                    is_utonia_checkpoint, predict_scene, segment_csr, split_tiles,
                                    utonia_predictor)


class FakeFeatures(UtoniaFeatures):
    """Caractéristiques d'une cellule = (x, y, z, rouge) de son premier point ; compte les passages."""

    def __init__(self, **kwargs):
        super().__init__(encoder=None, device="cpu", amp=False, **kwargs)
        self.calls = 0

    def encode(self, point):
        self.calls += 1
        grid = np.floor(point["coord"] * self.scale / 0.01).astype(np.int64)
        _, first, inverse = np.unique(grid, axis=0, return_index=True, return_inverse=True)
        feat = np.c_[point["coord"][first], point["color"][first][:, :1]]
        return torch.tensor(feat, dtype=torch.float32), torch.as_tensor(inverse.ravel())


def scene(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0, 4, size=(n, 3))
    return {"coord": coord, "color": rng.uniform(0, 255, size=(n, 3)), "segment": (coord[:, 0] > 2).astype(np.int16)}


def test_segment_csr_comme_torch_scatter():
    src = torch.tensor([[1.0, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    indptr = torch.tensor([0, 2, 5])
    assert torch.allclose(segment_csr(src, indptr, reduce="sum"), torch.tensor([[4.0, 6], [21, 24]]))
    assert torch.allclose(segment_csr(src, indptr, reduce="mean"), torch.tensor([[2.0, 3], [7, 8]]))
    assert torch.allclose(segment_csr(src, indptr, reduce="max"), torch.tensor([[3.0, 4], [9, 10]]))


def test_remplace_torch_scatter_s_il_manque(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_scatter", None)   # import -> ImportError
    assert install_scatter_shim() is True
    import torch_scatter

    assert torch_scatter.segment_csr is segment_csr


def test_tuiles_partitionnent_la_scene():
    coord = np.random.default_rng(0).uniform(0, 10, size=(1000, 3))
    tiles = split_tiles(coord, 130)
    assert all(len(t) <= 130 for t in tiles)
    assert np.array_equal(np.sort(np.concatenate(tiles)), np.arange(1000))


def test_gather_identique_avec_ou_sans_tuiles():
    s = scene()
    points = np.array([0, 5, 17, 2999, 1234])
    whole = FakeFeatures(max_voxels=10**9)
    tiled = FakeFeatures(max_voxels=500)
    a = whole.gather(s["coord"], s["color"], points)
    b = tiled.gather(s["coord"], s["color"], points)
    assert whole.calls == 1 and tiled.calls > 1
    # une cellule ne peut pas être coupée par une tuile qui la partage : seules les
    # coordonnées du point choisi dans la cellule peuvent différer, de moins d'une cellule
    assert torch.allclose(a[:, :3], b[:, :3], atol=0.02 + 1e-6)
    assert np.allclose(a[:, :3].numpy(), s["coord"][points], atol=0.02 + 1e-6)


def test_sans_couleur_donne_des_zeros():
    s = scene()
    f = FakeFeatures(use_color=False).gather(s["coord"], s["color"], np.arange(10))
    assert torch.all(f[:, 3] == 0)


def tete_entrainee(features, s):
    """Tête apprise sur les caractéristiques de la fausse scène (classe 1 si x > 2)."""
    torch.manual_seed(0)
    x = features.gather(s["coord"], s["color"], np.arange(len(s["coord"]))).float()
    y = torch.as_tensor(s["segment"].astype(np.int64))
    head = LinearHead(x.shape[1], 2)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(head(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


def test_prediction_et_checkpoint(tmp_path):
    s = scene()
    features = FakeFeatures(max_voxels=800)
    head = tete_entrainee(features, s)
    pred = predict_scene(features, head, s)
    assert pred.shape == (len(s["coord"]),)
    assert (pred == s["segment"]).mean() > 0.95

    path = tmp_path / "best.pth"
    torch.save(checkpoint_dict(head, "utonia_tiny", 0.5, True, 800, miou=0.9), path)
    assert is_utonia_checkpoint(path)

    seen = {}

    def factory(state, device):
        seen.update(state)
        return FakeFeatures(scale=state["scale"], use_color=state["use_color"], max_voxels=state["max_voxels"])

    predict = utonia_predictor(path, device="cpu", features_factory=factory)
    assert seen["encoder"] == "utonia_tiny"
    assert np.array_equal(predict(s), pred)


def test_autres_checkpoints_non_reconnus(tmp_path):
    torch.save({"model": {}, "epoch": 3, "use_color": True}, tmp_path / "pointnet2.pth")
    (tmp_path / "model.joblib").write_bytes(b"pas un checkpoint torch")
    assert not is_utonia_checkpoint(tmp_path / "pointnet2.pth")
    assert not is_utonia_checkpoint(tmp_path / "model.joblib")
