"""Utonia dans le banc : encodeur pré-entraîné figé + tête linéaire (« linear probing »).

Référence : Zhang et al., « Utonia: Toward One Encoder for All Point Clouds »,
ICML 2026 (arXiv 2603.03283). Code : https://github.com/Pointcept/Utonia,
poids : https://huggingface.co/Pointcept/Utonia (licence CC BY-NC 4.0).

Utonia est un Point Transformer V3 pré-entraîné sans étiquettes sur des nuages
très variés (intérieur RGB-D, LiDAR extérieur, télédétection, objets). On ne
le ré-entraîne pas : on extrait ses caractéristiques par point, puis on
apprend seulement une couche linéaire qui les relie aux 13 classes de S3DIS.
C'est le protocole « linear probing » de l'article, qui mesure la qualité de
l'encodeur et tient dans un GPU T4 de Kaggle.

Chaîne de traitement d'une scène (celle des démos officielles) :
  1. couleur absente ou ignorée -> zéros, normales -> zéros (S3DIS n'en a pas ;
     Utonia est entraîné à se passer de ces deux modalités) ;
  2. transformation par défaut d'Utonia : mise à l'échelle (``scale``), centrage,
     échantillonnage sur une grille de 1 cm (soit 1 cm / scale dans la scène) ;
  3. encodeur, puis remontée vers la grille fine en concaténant les
     caractéristiques de tous les niveaux ;
  4. chaque point d'origine prend les caractéristiques de sa cellule.

Les grandes pièces sont découpées en tuiles (``max_voxels`` cellules au plus
par passage) pour tenir en mémoire.

Dépendances (GPU NVIDIA) : le code d'Utonia (dépôt cloné, dans PYTHONPATH),
spconv, timm, addict, huggingface_hub. torch_scatter n'a pas toujours de
version pour le PyTorch installé (Kaggle) : ``install_scatter_shim`` le
remplace alors par ``torch.segment_reduce``, qui fait le même calcul.
"""

import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn

ENCODERS = ("utonia", "utonia_small", "utonia_tiny")
REPO_ID = "Pointcept/Utonia"


# ---------------------------------------------------------------- dépendances

def segment_csr(src, indptr, out=None, reduce="sum"):
    """Équivalent de ``torch_scatter.segment_csr`` : réduit ``src`` par segments contigus.

    Le segment i regroupe les lignes ``indptr[i]:indptr[i + 1]``.
    """
    if out is not None:
        raise NotImplementedError("argument out non pris en charge")
    reduce = {"add": "sum"}.get(reduce, reduce)
    lengths = (indptr[1:] - indptr[:-1]).to(torch.long)
    return torch.segment_reduce(src, reduce, lengths=lengths, axis=0)


def install_scatter_shim():
    """Fournit un module ``torch_scatter`` minimal s'il n'est pas installé. Renvoie True si remplacé."""
    try:
        import torch_scatter  # noqa: F401

        return False
    except ImportError:
        module = types.ModuleType("torch_scatter")
        module.segment_csr = segment_csr
        sys.modules["torch_scatter"] = module
        return True


def flash_available(device):
    """FlashAttention demande un GPU Ampere ou plus récent (pas le T4 de Kaggle)."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.get_device_capability()[0] >= 8


def load_encoder(name="utonia", device="cuda", patch_size=1024):
    """Charge l'encodeur pré-entraîné (téléchargé depuis Hugging Face au premier appel), figé."""
    if name not in ENCODERS:
        raise ValueError(f"encodeur inconnu : {name} (choix : {', '.join(ENCODERS)})")
    install_scatter_shim()
    # Sur Kaggle, cumm et spconv se croient installés en mode développement et tentent de se
    # recompiler à l'import (échec : en-têtes absents). On force les versions déjà compilées.
    os.environ.setdefault("CUMM_DISABLE_JIT", "1")
    os.environ.setdefault("SPCONV_DISABLE_JIT", "1")
    import utonia

    ckpt = utonia.load(name, repo_id=REPO_ID, ckpt_only=True)
    config = dict(ckpt["config"])
    if not flash_available(device):
        # attention par patchs en PyTorch standard ; des patchs plus petits limitent la mémoire
        config["enable_flash"] = False
        config["enc_patch_size"] = [min(p, patch_size) for p in config["enc_patch_size"]]
    model = utonia.model.PointTransformerV3(**config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------- découpage

def split_tiles(coord, max_points):
    """Découpe la scène en tuiles (plan xy) de ``max_points`` points au plus.

    Coupe récursivement à la médiane de l'axe le plus long. Renvoie une liste
    d'indices qui partitionne les points.
    """
    tiles, todo = [], [np.arange(len(coord))]
    while todo:
        idx = todo.pop()
        if len(idx) <= max_points:
            tiles.append(idx)
            continue
        xy = coord[idx, :2]
        axis = int(np.argmax(xy.max(0) - xy.min(0)))
        order = np.argsort(xy[:, axis], kind="stable")
        half = len(idx) // 2
        todo += [idx[order[:half]], idx[order[half:]]]
    return tiles


# ---------------------------------------------------------------- caractéristiques

class UtoniaFeatures:
    """Caractéristiques Utonia d'une scène, calculées tuile par tuile (voir ``per_tile`` et ``gather``).

    scale      : facteur appliqué avant la grille de 1 cm d'Utonia (0,5 dans la démo
                 officielle en intérieur, soit des cellules de 2 cm)
    use_color  : False -> couleur remplacée par des zéros (modèle « sans couleur »)
    max_voxels : nombre maximal de cellules par passage dans l'encodeur
    """

    def __init__(self, encoder, device="cuda", scale=0.5, use_color=True, max_voxels=120_000, amp=True):
        self.encoder = encoder
        self.device = device
        self.scale = scale
        self.use_color = use_color
        self.max_voxels = max_voxels
        self.amp = amp and str(device).startswith("cuda")
        self._transform = None

    @property
    def transform(self):
        if self._transform is None:
            import utonia

            self._transform = utonia.transform.default(self.scale)
        return self._transform

    def _inputs(self, coord, color):
        coord = np.asarray(coord, dtype=np.float32)
        if self.use_color and color is not None:
            color = np.asarray(color, dtype=np.float32)
        else:
            color = np.zeros_like(coord)
        return {"coord": coord, "color": color, "normal": np.zeros_like(coord)}

    def encode(self, point):
        """Passe une tuile dans l'encodeur.

        Renvoie les caractéristiques de chaque cellule (V, C) en float16 et, pour
        chaque point de la tuile, l'indice de sa cellule (n,). Les caractéristiques
        par point (n, C) ne sont jamais formées : pour une grande pièce, elles ne
        tiendraient pas en mémoire.
        """
        data = self.transform(point)
        data = {k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in data.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            out = self.encoder(data)
            while "pooling_parent" in out.keys():
                parent = out.pop("pooling_parent")
                inverse = out.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, out.feat[inverse]], dim=-1)
                out = parent
            return out.feat.half(), out.inverse.long()

    def n_voxels(self, coord):
        """Nombre de cellules de la grille d'Utonia occupées par ces points."""
        grid = np.floor(np.asarray(coord) * self.scale / 0.01).astype(np.int64)
        return len(np.unique(grid, axis=0))

    def tiles(self, coord):
        """Indices des points de chaque passage dans l'encodeur (une seule tuile si la pièce est petite)."""
        n, v = len(coord), self.n_voxels(coord)
        if v <= self.max_voxels:
            return [np.arange(n)]
        return split_tiles(np.asarray(coord), max(1, int(n * self.max_voxels / v)))

    def per_tile(self, coord, color):
        """Pour chaque tuile : (indices des points, caractéristiques des cellules, cellule de chaque point)."""
        coord = np.asarray(coord)
        for idx in self.tiles(coord):
            voxel_feat, inverse = self.encode(self._inputs(coord[idx], None if color is None else
                                                           np.asarray(color)[idx]))
            yield idx, voxel_feat, inverse

    def gather(self, coord, color, points):
        """Caractéristiques (len(points), C) des points d'indices ``points``."""
        points = np.asarray(points)
        out = None
        for idx, voxel_feat, inverse in self.per_tile(coord, color):
            local = np.full(len(coord), -1)
            local[idx] = np.arange(len(idx))
            sel = np.flatnonzero(local[points] >= 0)
            if out is None:
                out = torch.empty((len(points), voxel_feat.shape[1]), dtype=voxel_feat.dtype,
                                  device=voxel_feat.device)
            if len(sel):
                cells = inverse[torch.as_tensor(local[points[sel]], device=inverse.device)]
                out[torch.as_tensor(sel, device=out.device)] = voxel_feat[cells]
        return out


# ---------------------------------------------------------------- modèle complet

class LinearHead(nn.Module):
    """La tête du linear probing : une normalisation puis une couche linéaire."""

    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_dim)
        self.linear = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.linear(self.norm(x.float()))


def checkpoint_dict(head, encoder_name, scale, use_color, max_voxels, **extra):
    """Ce que train_utonia.py enregistre : la tête et de quoi reconstruire l'encodeur."""
    return {"kind": "utonia", "encoder": encoder_name, "scale": float(scale), "use_color": bool(use_color),
            "max_voxels": int(max_voxels), "in_dim": int(head.linear.in_features),
            "num_classes": int(head.linear.out_features), "head": head.state_dict(), **extra}


def is_utonia_checkpoint(path):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - autre format (joblib, Pointcept...) : pas Utonia
        return False
    return isinstance(state, dict) and state.get("kind") == "utonia"


def predict_scene(features, head, scene, chunk=200_000):
    """Classe de chaque point d'une scène : la tête classe les cellules, chaque point prend la classe de la sienne."""
    pred = np.empty(len(scene["coord"]), dtype=np.int64)
    head.eval()
    with torch.no_grad():
        for idx, voxel_feat, inverse in features.per_tile(scene["coord"], scene.get("color")):
            labels = torch.cat([head(voxel_feat[i:i + chunk]).argmax(1)
                                for i in range(0, len(voxel_feat), chunk)])
            pred[idx] = labels[inverse].cpu().numpy()
    return pred


def utonia_predictor(checkpoint, device="cuda", features_factory=None):
    """Fonction ``predict(scene) -> classes par point`` pour le banc d'évaluation.

    ``features_factory(state, device)`` remplace l'encodeur réel (tests).
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head = LinearHead(state["in_dim"], state["num_classes"])
    head.load_state_dict(state["head"])
    head = head.to(device).eval()
    if features_factory is None:
        encoder = load_encoder(state["encoder"], device)
        features = UtoniaFeatures(encoder, device, scale=state["scale"], use_color=state["use_color"],
                                  max_voxels=state["max_voxels"])
    else:
        features = features_factory(state, device)

    def predict(scene):
        return predict_scene(features, head, scene)

    return predict
