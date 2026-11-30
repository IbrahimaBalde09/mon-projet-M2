"""Modèles Pointcept dans le banc : ``predict(scene) -> classes par point``.

La prédiction reproduit le test officiel de Pointcept (SemSegTester) :
transformations de test, découpage de la scène en fragments par GridSample en
mode « test » (chaque point est dans au moins un fragment), somme des
probabilités de chaque fragment, puis classe la plus probable. Les modèles
Pointcept sont ainsi évalués exactement comme dans leurs articles, mais sur
nos scènes perturbées et avec nos métriques.

Nécessite Pointcept (serveur Linux avec GPU NVIDIA), voir docs/guide-serveur-gpu.md.
"""

import numpy as np
import torch
import torch.nn.functional as F


def _collect_uses_color(test_cfg):
    keys = [t.get("feat_keys", ()) for t in test_cfg.post_transform if t.get("type") == "Collect"]
    return any("color" in k for k in keys)


def pointcept_predictor(config, checkpoint, device="cuda", tta=False):
    """Charge un modèle Pointcept entraîné.

    config      : fichier de configuration utilisé pour l'entraînement
    checkpoint  : exp/.../model/model_best.pth
    tta         : augmentations de test officielles (10 passes : échelles et symétries) ;
                  plus précis mais 10 fois plus lent, inutile pour comparer des perturbations.
    """
    from pointcept.datasets import collate_fn
    from pointcept.datasets.transform import TRANSFORMS, Compose
    from pointcept.models import build_model
    from pointcept.utils.config import Config

    cfg = Config.fromfile(str(config))
    model = build_model(cfg.model).to(device).eval()
    state = torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)

    test = cfg.data.test
    num_classes = cfg.data.num_classes
    transform = Compose(test.transform)
    voxelize = TRANSFORMS.build(test.test_cfg.voxelize)
    crop = TRANSFORMS.build(test.test_cfg.crop) if test.test_cfg.get("crop") else None
    post = Compose(test.test_cfg.post_transform)
    augs = [Compose(a) for a in test.test_cfg.aug_transform] if tta else [Compose([])]
    use_color = _collect_uses_color(test.test_cfg)

    def predict(scene):
        n = len(scene["coord"])
        data = {"coord": np.asarray(scene["coord"], dtype=np.float32),
                "segment": np.full(n, -1, dtype=np.int32), "name": "scene"}
        if use_color:
            if scene.get("color") is None:
                raise ValueError("ce modèle utilise la couleur mais la scène n'en a pas : "
                                 "prendre la configuration « sans-couleur »")
            data["color"] = np.asarray(scene["color"], dtype=np.float32)
        data = transform(data)

        prob = torch.zeros((n, num_classes), device=device)
        with torch.no_grad():
            for aug in augs:
                for part in voxelize(aug({k: (v.copy() if isinstance(v, np.ndarray) else v)
                                          for k, v in data.items()})):
                    for frag in (crop(part) if crop else [part]):
                        batch = collate_fn([post(frag)])
                        batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                                 for k, v in batch.items()}
                        logits = model(batch)["seg_logits"]
                        prob.index_add_(0, batch["index"].long(), F.softmax(logits, -1))
        if (prob.sum(1) == 0).any():
            raise RuntimeError("des points n'ont reçu aucune prédiction")
        return prob.argmax(1).cpu().numpy()

    return predict
