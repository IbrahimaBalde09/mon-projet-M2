"""Estimation des normales d'un nuage de points (pour les modèles qui en demandent, comme PTv3 sur S3DIS).

S3DIS préparé n'a pas de normales, et un vrai LiDAR n'en fournit pas. On les
estime pour chaque point par analyse en composantes principales de ses k plus
proches voisins : la normale est la direction de plus faible variance.

Le signe d'une normale ainsi estimée est arbitraire. Dans une pièce, les
surfaces sont vues de l'intérieur : on oriente donc chaque normale vers le
centre de la pièce (le sol vers le haut, le plafond vers le bas, les murs vers
l'intérieur). C'est une approximation des normales de Pointcept, tirées du
maillage de S3DIS, à signaler comme limite.
"""

import numpy as np


def estimate_normals(coord, k=16, chunk=200_000):
    """Normales unitaires (N, 3) float32, orientées vers le centre de la scène."""
    from scipy.spatial import cKDTree

    coord = np.asarray(coord, dtype=np.float64)
    n = len(coord)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    k = max(3, min(k, n))
    tree = cKDTree(coord)
    normals = np.empty((n, 3), dtype=np.float64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        _, idx = tree.query(coord[start:stop], k=k)
        nb = coord[idx]                                  # (m, k, 3)
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", nb, nb) / k      # (m, 3, 3)
        _, vecs = np.linalg.eigh(cov)                    # valeurs propres croissantes
        normals[start:stop] = vecs[:, :, 0]
    center = (coord.min(0) + coord.max(0)) / 2
    flip = np.einsum("ni,ni->n", normals, center - coord) < 0
    normals[flip] *= -1
    return normals.astype(np.float32)
