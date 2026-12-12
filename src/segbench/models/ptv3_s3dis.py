"""PTv3 pré-entraîné sur S3DIS : les poids officiels de Pointcept, évalués sans ré-entraînement.

Poids : ceux de Pointcept (https://huggingface.co/Pointcept/PointTransformerV3,
dossier s3dis-semseg-pt-v3m1-0-rpe, licence MIT), entraînés sur les Areas 1-4 et 6,
73,6 % de mIoU annoncée sur l'Area 5, soit exactement notre découpage. On les
charge par torch-pointcloud (https://github.com/arthurdjn/pytorch-pointcloud,
MIT), qui les distribue convertis (``ptv3-base.s3dis-area5.pointcept``, tenseurs
identiques un à un à ceux de Pointcept).

Pourquoi pas le code de Pointcept : ces poids ont été entraînés avec Pointcept
v1.5.1, dont le bloc PTv3 avait un défaut (la sortie d'un bloc n'était pas
recopiée dans le tenseur creux que convolue le bloc suivant), corrigé en v1.5.2.
Avec le code actuel, y compris la branche « legacy » de PTv3, ils ne donnent
qu'environ 20 % de mIoU (même symptôme sur ScanNet : Pointcept/Pointcept#364).
torch-pointcloud reproduit ce défaut (option ``legacy``, active pour ces poids) :
mêmes poids, mêmes pièces, 21,6 % sans l'option, bien plus avec. Le diagnostic
complet est dans docs/resultats.md.

torch-pointcloud range les classes 7 à 10 dans un autre ordre (chaise, table,
bibliothèque, canapé) : on remet les sorties dans l'ordre de Pointcept et de
S3DIS (``HEAD_ORDER``).

Entrées du modèle : couleur dans [-1, 1] et normales (6 canaux). Les normales
sont estimées à partir des voisins (segbench.normals), sur la scène telle qu'elle
arrive, donc après perturbation, comme le ferait un vrai capteur.

Prédiction (protocole allégé du test de Pointcept) : centrage, grille de 2 cm,
un point par cellule, passage dans le réseau, puis chaque point prend la
classe de sa cellule. Pointcept fait autant de passages qu'il y a de points
dans la cellule la plus pleine et moyenne les probabilités ; ``passes``
permet d'en faire plusieurs, mais un seul suffit pour comparer des
perturbations et coûte des dizaines de fois moins cher. Les grandes pièces
sont découpées en tuiles (``max_voxels``) pour tenir sur un GPU T4.
"""

import os

import numpy as np
import torch

from segbench.models.utonia import split_tiles
from segbench.normals import estimate_normals

PRESET = "ptv3_s3dis"
TP_MODEL = "ptv3-base.s3dis-area5.pointcept"
GRID_SIZE = 0.02
NUM_CLASSES = 13
# sortie i de torch-pointcloud = classe HEAD_ORDER[i] de S3DIS (table/chaise et canapé/bibliothèque échangées)
HEAD_ORDER = [0, 1, 2, 3, 4, 5, 6, 8, 7, 10, 9, 11, 12]


class TorchPointcloudPTv3(torch.nn.Module):
    """Le modèle de torch-pointcloud, appelé avec le dictionnaire d'entrées de Pointcept."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("order", torch.argsort(torch.tensor(HEAD_ORDER)), persistent=False)

    def forward(self, data):
        logits = self.model(data["feat"], data["grid_coord"], data["batch"], pos=data["coord"])
        return logits[:, self.order]


def load_ptv3_s3dis(device="cuda"):
    """Télécharge les poids (une fois) et construit le modèle, en mode évaluation."""
    os.environ.setdefault("CUMM_DISABLE_JIT", "1")
    os.environ.setdefault("SPCONV_DISABLE_JIT", "1")
    import torch_pointcloud as tp

    model = tp.create_model(TP_MODEL, task="semantic-segmentation", pretrained=True)
    if not getattr(model, "legacy", True):
        raise RuntimeError("torch-pointcloud doit charger ces poids avec legacy=True (bloc de Pointcept v1.5.1)")
    return TorchPointcloudPTv3(model).to(device).eval()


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
    convolution creuse de PTv3 échoue dans spconv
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
