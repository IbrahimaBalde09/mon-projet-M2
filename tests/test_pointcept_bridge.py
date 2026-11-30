"""Le pont Pointcept, testé avec un faux Pointcept (le vrai demande un GPU NVIDIA sous Linux)."""

import sys
import types

import numpy as np
import pytest
import torch

from segbench.pointcept_bridge import pointcept_predictor


class AttrDict(dict):
    __getattr__ = dict.__getitem__


def attr(x):
    if isinstance(x, dict):
        return AttrDict({k: attr(v) for k, v in x.items()})
    if isinstance(x, list):
        return [attr(v) for v in x]
    return x


class FakeModel(torch.nn.Module):
    """Classe 1 si x > 0, sinon classe 0 (3 classes)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        x = batch["coord"][:, 0]
        logits = torch.stack([-x, x, torch.full_like(x, -10.0)], dim=1) * 10 + self.w
        return {"seg_logits": logits}


def fake_pointcept(monkeypatch, feat_keys):
    calls = {"fragments": 0}

    def voxelize(data):   # deux fragments : points pairs, points impairs
        n = len(data["coord"])
        out = []
        for idx in (np.arange(0, n, 2), np.arange(1, n, 2)):
            out.append({"coord": data["coord"][idx], "index": idx, **({"color": data["color"][idx]}
                                                                         if "color" in data else {})})
        return out

    def compose(cfg=None):
        def run(d):
            for t in cfg or []:
                if t["type"] == "Collect":
                    calls["fragments"] += 1
                    assert all(k in d for k in t["feat_keys"])
            return d
        return run

    def collate_fn(batch):
        return {k: torch.as_tensor(v) for k, v in batch[0].items()}

    cfg = attr({"model": {}, "data": {"num_classes": 3, "test": {
        "transform": [],
        "test_cfg": {"voxelize": {"type": "GridSample"}, "crop": None,
                     "post_transform": [{"type": "Collect", "keys": ("coord", "index"), "feat_keys": feat_keys}],
                     "aug_transform": [[], []]}}}})

    mods = {
        "pointcept": types.ModuleType("pointcept"),
        "pointcept.datasets": types.SimpleNamespace(collate_fn=collate_fn),
        "pointcept.datasets.transform": types.SimpleNamespace(
            TRANSFORMS=types.SimpleNamespace(build=lambda c: voxelize), Compose=compose),
        "pointcept.models": types.SimpleNamespace(build_model=lambda c: FakeModel()),
        "pointcept.utils": types.ModuleType("pointcept.utils"),
        "pointcept.utils.config": types.SimpleNamespace(
            Config=types.SimpleNamespace(fromfile=lambda p: cfg)),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def checkpoint(tmp_path):
    path = tmp_path / "model_best.pth"
    torch.save({"state_dict": {"module.w": torch.zeros(1)}, "epoch": 1}, path)
    return path


def scene(n=101, color=True):
    coord = np.random.default_rng(0).uniform(-1, 1, (n, 3)).astype(np.float32)
    s = {"coord": coord, "segment": (coord[:, 0] > 0).astype(np.int64)}
    if color:
        s["color"] = np.zeros((n, 3), dtype=np.uint8)
    return s


def test_prediction_assemblee_sur_tous_les_points(monkeypatch, tmp_path):
    calls = fake_pointcept(monkeypatch, ("coord",))
    predict = pointcept_predictor("cfg.py", checkpoint(tmp_path), device="cpu")
    s = scene()
    np.testing.assert_array_equal(predict(s), s["segment"])
    assert calls["fragments"] == 2                       # sans TTA : une passe, deux fragments
    predict_tta = pointcept_predictor("cfg.py", checkpoint(tmp_path), device="cpu", tta=True)
    np.testing.assert_array_equal(predict_tta(s), s["segment"])
    assert calls["fragments"] == 2 + 4                   # TTA : deux passes de deux fragments


def test_modele_couleur_sur_scene_sans_couleur(monkeypatch, tmp_path):
    fake_pointcept(monkeypatch, ("coord", "color"))
    predict = pointcept_predictor("cfg.py", checkpoint(tmp_path), device="cpu")
    assert len(predict(scene(color=True))) == 101
    with pytest.raises(ValueError, match="sans-couleur"):
        predict(scene(color=False))
