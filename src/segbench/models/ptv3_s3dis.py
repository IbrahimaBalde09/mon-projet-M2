"""PTv3 pré-entraîné sur S3DIS : les poids officiels de Pointcept, évalués sans ré-entraînement.

Poids : https://huggingface.co/Pointcept/PointTransformerV3 (licence MIT),
dossier s3dis-semseg-pt-v3m1-0-rpe : entraîné sur les Areas 1-4 et 6, 73,6 %
de mIoU annoncée sur l'Area 5, soit exactement notre découpage. Le code du
modèle est celui de la branche « legacy » de Pointcept/PointTransformerV3
(model.py et serialization/), la seule à gérer l'encodage de position relatif
(RPE) de ces poids. On le charge depuis un clone du dépôt, sans installer
Pointcept.

Entrées du modèle : couleur et normales (6 canaux). Les normales sont estimées
à partir des voisins (segbench.normals), sur la scène telle qu'elle arrive,
donc après perturbation, comme le ferait un vrai capteur.

Prédiction (protocole allégé du test de Pointcept) : centrage, grille de 2 cm,
un point par cellule, passage dans le réseau, puis chaque point prend la
classe de sa cellule. Pointcept fait autant de passages qu'il y a de points
dans la cellule la plus pleine et moyenne les probabilités ; ``passes``
permet d'en faire plusieurs, mais un seul suffit pour comparer des
perturbations et coûte des dizaines de fois moins cher. Les grandes pièces
sont découpées en tuiles (``max_voxels``) pour tenir sur un GPU T4.
"""

import importlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from segbench.models.utonia import install_scatter_shim, split_tiles
from segbench.normals import estimate_normals

PRESET = "ptv3_s3dis"
REPO_ID = "Pointcept/PointTransformerV3"
CHECKPOINT = "s3dis-semseg-pt-v3m1-0-rpe/model/model_best.pth"
GRID_SIZE = 0.02
NUM_CLASSES = 13

# Configuration du réseau, recopiée de s3dis-semseg-pt-v3m1-0-rpe/config.py (model.backbone).
BACKBONE = dict(
    in_channels=6, order=("z", "z-trans", "hilbert", "hilbert-trans"), stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2), enc_channels=(32, 64, 128, 256, 512), enc_num_head=(2, 4, 8, 16, 32),
    enc_patch_size=(128, 128, 128, 128, 128), dec_depths=(2, 2, 2, 2), dec_channels=(64, 64, 128, 256),
    dec_num_head=(4, 4, 8, 16), dec_patch_size=(128, 128, 128, 128), mlp_ratio=4, qkv_bias=True,
    qk_scale=None, attn_drop=0.0, proj_drop=0.0, drop_path=0.3, shuffle_orders=True, pre_norm=True,
    enable_rpe=True, enable_flash=False, upcast_attention=True, upcast_softmax=True, cls_mode=False,
    pdnorm_bn=False, pdnorm_ln=False, pdnorm_decouple=True, pdnorm_adaptive=False, pdnorm_affine=True,
    pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
)
BACKBONE_OUT = 64


def import_legacy_model(repo):
    """Importe model.py de la branche legacy (il importe ``.serialization`` : on en fait un paquet)."""
    repo = Path(repo)
    if not (repo / "model.py").exists():
        raise FileNotFoundError(f"model.py introuvable dans {repo} (cloner la branche legacy de "
                                "Pointcept/PointTransformerV3, voir docs/guide-kaggle.md)")
    os.environ.setdefault("CUMM_DISABLE_JIT", "1")
    os.environ.setdefault("SPCONV_DISABLE_JIT", "1")
    install_scatter_shim()
    package = types.ModuleType("ptv3_legacy")
    package.__path__ = [str(repo)]
    sys.modules.setdefault("ptv3_legacy", package)
    model = importlib.import_module("ptv3_legacy.model")
    reproduce_v151_block(model)
    return model


def reproduce_v151_block(model):
    """Remet le comportement de Pointcept v1.5.1, avec lequel ces poids ont été entraînés.

    En v1.5.1, la sortie d'un bloc (après les connexions résiduelles) n'était pas
    recopiée dans le tenseur creux que convolue le CPE du bloc suivant : ce tenseur
    gardait la sortie de la branche MLP seule. La v1.5.2 a corrigé ce défaut (dernière
    ligne de ``Block.forward``), mais les poids publiés sur Hugging Face datent d'avant :
    avec le code corrigé, ils ne donnent qu'environ 20 % de mIoU sur l'Area 5. Voir
    Pointcept/Pointcept#364 (même symptôme sur ScanNet) et l'option ``legacy`` de
    torch-pointcloud, qui reproduit ce défaut pour charger ces poids.
    """
    def forward(self, point):
        shortcut = point.feat
        point = self.cpe(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        if self.pre_norm:
            point = self.norm1(point)
        point = self.drop_path(self.attn(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm:
            point = self.norm1(point)
        shortcut = point.feat
        if self.pre_norm:
            point = self.norm2(point)
        point = self.drop_path(self.mlp(point))
        point.feat = shortcut + point.feat
        if not self.pre_norm:
            point = self.norm2(point)
        return point   # pas de replace_feature : comportement v1.5.1

    model.Block.forward = forward


class PTv3Segmentor(torch.nn.Module):
    """Le DefaultSegmentorV2 de Pointcept : réseau PTv3 puis une couche linéaire."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.seg_head = torch.nn.Linear(BACKBONE_OUT, NUM_CLASSES)

    def forward(self, data):
        point = self.backbone(data)
        return self.seg_head(point.feat)


def load_ptv3_s3dis(device="cuda", repo=None):
    """Télécharge les poids officiels (une fois) et construit le modèle, en mode évaluation."""
    from huggingface_hub import hf_hub_download

    legacy = import_legacy_model(repo or os.environ["SEGBENCH_PTV3_LEGACY"])
    model = PTv3Segmentor(legacy.PointTransformerV3(**BACKBONE))
    path = hf_hub_download(REPO_ID, CHECKPOINT)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()


def voxel_pass(coord, rng, grid_size=GRID_SIZE):
    """Un point tiré au hasard dans chaque cellule de la grille.

    Renvoie (indices des points retenus, cellule de chaque point, coordonnées entières des cellules).
    """
    grid = np.floor(coord / grid_size).astype(np.int64)
    grid -= grid.min(0)
    _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    chosen = order[starts + rng.integers(0, counts)]
    return chosen, inverse, grid[chosen]


def model_inputs(coord, color, normal, grid_coord, device):
    """Entrées du réseau, comme le test de Pointcept : centrage en x et y, couleur dans [-1, 1], normales.

    Couleur : NormalizeColor de Pointcept valait « / 127,5 - 1 » quand ces poids ont
    été entraînés (décembre 2023) ; il est devenu « / 255 » depuis.
    """
    coord = coord - (coord.min(0) + coord.max(0)) / 2 * np.array([1, 1, 0])
    feat = np.concatenate([color / 127.5 - 1, normal], axis=1)
    as_t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    return {"coord": as_t(coord, torch.float32), "grid_coord": as_t(grid_coord, torch.int64),
            "feat": as_t(feat, torch.float32), "offset": torch.tensor([len(coord)], device=device),
            "batch": torch.zeros(len(coord), dtype=torch.int64, device=device)}


def ptv3_s3dis_predictor(device="cuda", passes=1, max_voxels=250_000, seed=0, model=None, amp=False):
    """Fonction ``predict(scene) -> classes par point`` pour le banc d'évaluation.

    ``model`` remplace le réseau réel (tests). Sans couleur dans la scène, on
    met un gris moyen (127,5), comme la perturbation drop_color.

    ``amp`` est désactivé par défaut : en float16 sur un T4, la première
    convolution creuse du code « legacy » de PTv3 échoue dans spconv
    (« can't find suitable algorithm »), probablement parce qu'elle reçoit des
    caractéristiques en float16 avec des poids en float32.
    """
    model = model if model is not None else load_ptv3_s3dis(device)
    amp = amp and str(device).startswith("cuda")

    def predict(scene):
        coord = np.asarray(scene["coord"], dtype=np.float64)
        coord = coord - [0, 0, coord[:, 2].min()]   # CenterShift(apply_z=True) : sol à z = 0
        color = np.asarray(scene["color"], dtype=np.float64) if scene.get("color") is not None \
            else np.full_like(coord, 127.5)
        n = len(coord)
        normal = estimate_normals(coord)
        rng = np.random.default_rng(seed)
        prob = torch.zeros((n, NUM_CLASSES), device=device)
        n_vox = len(np.unique(np.floor(coord / GRID_SIZE).astype(np.int64), axis=0))
        tiles = [np.arange(n)] if n_vox <= max_voxels else split_tiles(coord, max(1, int(n * max_voxels / n_vox)))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            for idx in tiles:
                for _ in range(passes):
                    chosen, inverse, grid = voxel_pass(coord[idx], rng)
                    data = model_inputs(coord[idx][chosen], color[idx][chosen], normal[idx][chosen], grid, device)
                    p = torch.softmax(model(data).float(), dim=-1)
                    prob[torch.as_tensor(idx, device=device)] += p[torch.as_tensor(inverse, device=device)]
        return prob.argmax(1).cpu().numpy()

    return predict
