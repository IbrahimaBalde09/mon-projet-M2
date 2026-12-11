"""Prétraitements de débruitage appliqués avant un modèle, pour tester s'ils le rendent plus robuste.

Motivation : Utonia s'effondre dès un bruit gaussien de 2 cm (docs/resultats.md).
Un prétraitement classique, sans apprentissage, peut-il lui rendre sa précision ?

Chaque prétraitement prend un nuage et renvoie :
  - le nuage nettoyé, que le modèle segmente ;
  - ``source`` : pour chaque point d'origine, l'indice du point nettoyé dont il
    reprend la classe.
Ainsi, les métriques portent toujours sur **tous** les points de la scène
évaluée, comme sans prétraitement : la comparaison reste équitable.

Prétraitements :
  - ``sor`` (statistical outlier removal) : retire les points dont la distance
    moyenne à leurs k voisins dépasse moyenne + ``ratio`` écarts-types. Un
    point retiré reçoit la classe de son plus proche voisin conservé.
  - ``plan`` : projette chaque point sur le plan ajusté (ACP) à ses k voisins.
    Les scènes intérieures sont faites de surfaces planes : le bruit
    perpendiculaire à la surface disparaît, les arêtes s'émoussent un peu.
  - ``voxel`` : remplace les points de chaque voxel par leur barycentre (le
    bruit se moyenne) ; chaque point reprend la classe de son voxel.
On peut les enchaîner : ``sor+plan``.
"""

import numpy as np

METHODS = ("sor", "plan", "voxel")


def _tree(coord):
    from scipy.spatial import cKDTree

    return cKDTree(coord)


def _select(scene, keep):
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in scene.items()}


def statistical_outlier_removal(scene, k=16, ratio=2.0):
    """Retire les points isolés ; renvoie (scène nettoyée, source)."""
    coord = np.asarray(scene["coord"], dtype=np.float64)
    if len(coord) <= k:
        return scene, np.arange(len(coord))
    tree = _tree(coord)
    dist, _ = tree.query(coord, k=k + 1, workers=-1)
    mean = dist[:, 1:].mean(axis=1)
    keep = mean <= mean.mean() + ratio * mean.std()
    kept = np.flatnonzero(keep)
    source = np.empty(len(coord), dtype=np.int64)
    source[kept] = np.arange(len(kept))
    removed = np.flatnonzero(~keep)
    if len(removed):
        _, nearest = _tree(coord[kept]).query(coord[removed], k=1, workers=-1)
        source[removed] = nearest
    return _select(scene, keep), source


def plane_projection(scene, k=16):
    """Projette chaque point sur le plan de ses k voisins ; renvoie (scène, source identité)."""
    coord = np.asarray(scene["coord"], dtype=np.float64)
    if len(coord) <= 3:
        return scene, np.arange(len(coord))
    k = min(k, len(coord))
    _, idx = _tree(coord).query(coord, k=k, workers=-1)
    neigh = coord[idx]                                   # (N, k, 3)
    center = neigh.mean(axis=1)
    cov = np.einsum("nki,nkj->nij", neigh - center[:, None], neigh - center[:, None]) / k
    _, vecs = np.linalg.eigh(cov)
    normal = vecs[:, :, 0]                               # plus petite valeur propre
    offset = np.einsum("ni,ni->n", coord - center, normal)
    out = dict(scene)
    out["coord"] = (coord - offset[:, None] * normal).astype(np.asarray(scene["coord"]).dtype)
    return out, np.arange(len(coord))


def voxel_mean(scene, voxel_size=0.02):
    """Barycentre (coordonnées et couleur) de chaque voxel ; renvoie (scène, source)."""
    coord = np.asarray(scene["coord"], dtype=np.float64)
    keys = np.floor((coord - coord.min(axis=0)) / voxel_size).astype(np.int64)
    _, first, source = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    source = source.ravel()
    counts = np.bincount(source).astype(np.float64)
    out = _select(scene, first)                          # étiquettes, instances : celles d'un point du voxel
    for key in ("coord", "color", "normal"):
        if key in scene:
            values = np.asarray(scene[key], dtype=np.float64)
            sums = np.zeros((len(first), values.shape[1]))
            np.add.at(sums, source, values)
            out[key] = (sums / counts[:, None]).astype(np.asarray(scene[key]).dtype)
    return out, source


def preprocess(scene, method, k=16, ratio=2.0, voxel_size=0.02):
    """Applique une chaîne de prétraitements (« sor+plan ») ; renvoie (scène, source)."""
    source = np.arange(len(scene["coord"]))
    for step in [s for s in (method or "").split("+") if s and s != "aucun"]:
        if step == "sor":
            scene, s = statistical_outlier_removal(scene, k=k, ratio=ratio)
        elif step == "plan":
            scene, s = plane_projection(scene, k=k)
        elif step == "voxel":
            scene, s = voxel_mean(scene, voxel_size=voxel_size)
        else:
            raise ValueError(f"prétraitement inconnu : {step} (choix : {', '.join(METHODS)})")
        source = s[source]
    return scene, source


def denoised_predictor(predict, method, **params):
    """Enveloppe ``predict(scene)`` : prétraite, prédit, puis rend une classe à chaque point d'origine."""
    if not method or method == "aucun":
        return predict

    def wrapped(scene):
        clean, source = preprocess(scene, method, **params)
        return np.asarray(predict(clean))[source]

    return wrapped
