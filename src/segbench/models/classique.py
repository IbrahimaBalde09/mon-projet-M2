"""Méthode classique : forêt aléatoire sur caractéristiques géométriques (sans deep learning).

Référence : Weinmann et al., « Semantic point cloud interpretation based on
optimal neighborhoods, relevant features and efficient classifiers », 2015 ;
Hackel et al., 2016 (voisinages multi-échelles).

Étapes pour une scène :
    1. réduction en voxels de 5 cm (un point moyen par voxel), ce qui rend les
       caractéristiques peu dépendantes de la densité du scanner ;
    2. pour chaque voxel, aux échelles de k = 10, 30 et 100 voisins : valeurs
       propres de la covariance locale -> linéarité, planéité, dispersion,
       omnivariance, anisotropie, entropie propre, variation de courbure, et
       verticalité de la normale ;
    3. contexte : hauteur au-dessus du sol, sous le plafond, distance au bord
       de la pièce (percentiles, pour résister aux points aberrants) ;
    4. couleur (optionnelle) : RVB du voxel et moyenne sur 30 voisins ;
    5. forêt aléatoire ; l'étiquette d'un voxel est donnée à tous ses points.

Elle sert de point de comparaison : que gagne-t-on avec l'apprentissage
profond, et les caractéristiques « faites à la main » sont-elles plus ou moins
robustes au bruit et à la densité que les réseaux ?
"""

import numpy as np
from scipy.spatial import cKDTree

SCALES = (10, 30, 100)
EIGEN_NAMES = ("linearite", "planeite", "dispersion", "omnivariance", "anisotropie",
               "entropie", "courbure", "verticalite")
CONTEXT_NAMES = ("hauteur_sol", "hauteur_plafond", "distance_bord")
COLOR_NAMES = ("r", "g", "b", "r_moy", "g_moy", "b_moy")


def feature_names(use_color=True):
    names = [f"{n}_k{k}" for k in SCALES for n in EIGEN_NAMES] + list(CONTEXT_NAMES)
    return names + list(COLOR_NAMES) if use_color else names


def voxelize(coord, voxel_size=0.05):
    """Un point par voxel occupé. Renvoie (indice du voxel de chaque point, nombre de voxels)."""
    keys = np.floor((coord - coord.min(axis=0)) / voxel_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    return inverse, int(inverse.max()) + 1


def voxel_mean(values, inverse, n):
    """Moyenne de ``values`` (N, d) par voxel."""
    counts = np.bincount(inverse, minlength=n).astype(np.float64)
    out = np.stack([np.bincount(inverse, weights=values[:, j], minlength=n) for j in range(values.shape[1])], 1)
    return out / counts[:, None]


def voxel_majority(labels, inverse, n, num_classes, ignore_index=-1):
    """Classe majoritaire de chaque voxel (ignore_index si aucun point annoté)."""
    keep = labels != ignore_index
    counts = np.bincount(inverse[keep] * num_classes + labels[keep], minlength=n * num_classes)
    counts = counts.reshape(n, num_classes)
    out = counts.argmax(1)
    out[counts.sum(1) == 0] = ignore_index
    return out


def eigen_features(points, tree, k, chunk=50_000):
    """Caractéristiques de covariance locale sur k voisins, par paquets (mémoire bornée)."""
    k = min(k, len(points))
    out = np.empty((len(points), len(EIGEN_NAMES)), dtype=np.float32)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        _, idx = tree.query(p, k=k)
        nb = points[idx.reshape(len(p), k)]
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", nb, nb) / k
        w, v = np.linalg.eigh(cov)                 # valeurs propres croissantes
        w = np.clip(w, 1e-12, None)
        l3, l2, l1 = w[:, 0], w[:, 1], w[:, 2]
        e = w / w.sum(axis=1, keepdims=True)
        normal_z = np.abs(v[:, 2, 0])              # composante z du vecteur propre de l3
        out[start:start + chunk] = np.stack([
            (l1 - l2) / l1,                        # linéarité (arêtes, montants)
            (l2 - l3) / l1,                        # planéité (murs, sol, tables)
            l3 / l1,                               # dispersion (objets en volume)
            np.cbrt(l1 * l2 * l3) / w.sum(axis=1),  # omnivariance
            (l1 - l3) / l1,                        # anisotropie
            -(e * np.log(e)).sum(axis=1),          # entropie propre
            l3 / w.sum(axis=1),                    # variation de courbure
            1 - normal_z,                          # verticalité : 1 pour un mur, 0 pour un sol
        ], axis=1)
    return out


def scene_features(coord, color=None, use_color=True, voxel_size=0.05):
    """Caractéristiques des voxels d'une scène : renvoie (X, inverse, nombre de voxels)."""
    coord = np.asarray(coord, dtype=np.float64)
    inverse, n = voxelize(coord, voxel_size)
    points = voxel_mean(coord, inverse, n)
    tree = cKDTree(points)
    feats = [eigen_features(points, tree, k) for k in SCALES]

    lo, hi = np.percentile(coord, [0.5, 99.5], axis=0)   # robuste aux points aberrants
    z = points[:, 2]
    border = np.minimum.reduce([points[:, 0] - lo[0], hi[0] - points[:, 0],
                                points[:, 1] - lo[1], hi[1] - points[:, 1]])
    feats.append(np.stack([z - lo[2], hi[2] - z, border], axis=1).astype(np.float32))

    if use_color:
        if color is None:
            raise ValueError("ce modèle utilise la couleur mais la scène n'en a pas : entraîner avec --no-color")
        rgb = voxel_mean(np.asarray(color, dtype=np.float64), inverse, n) / 255.0
        _, idx = tree.query(points, k=min(30, n))
        feats.append(np.concatenate([rgb, rgb[idx.reshape(n, -1)].mean(axis=1)], axis=1).astype(np.float32))
    return np.concatenate(feats, axis=1), inverse, n


class ClassicSegmenter:
    """Forêt aléatoire sur caractéristiques géométriques, avec les réglages qui ont servi à l'entraîner."""

    def __init__(self, num_classes, use_color=True, voxel_size=0.05, n_estimators=100, min_samples_leaf=5,
                 n_jobs=-1, seed=0):
        from sklearn.ensemble import RandomForestClassifier

        self.num_classes = num_classes
        self.use_color = use_color
        self.voxel_size = voxel_size
        self.forest = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                             class_weight="balanced_subsample", n_jobs=n_jobs, random_state=seed)

    def room_samples(self, scene, max_voxels=None, rng=None):
        """Voxels annotés d'une pièce pour l'entraînement : (X, y), sous-échantillonnés si demandé."""
        X, inverse, n = scene_features(scene["coord"], scene.get("color"), self.use_color, self.voxel_size)
        y = voxel_majority(np.asarray(scene["segment"]), inverse, n, self.num_classes)
        keep = np.flatnonzero(y >= 0)
        if max_voxels and len(keep) > max_voxels:
            keep = (rng or np.random.default_rng(0)).choice(keep, max_voxels, replace=False)
        return X[keep], y[keep]

    def fit(self, X, y):
        self.forest.fit(X, y)
        return self

    def predict_scene(self, scene):
        X, inverse, _ = scene_features(scene["coord"], scene.get("color"), self.use_color, self.voxel_size)
        voxel_pred = self.forest.classes_[self.forest.predict_proba(X).argmax(axis=1)]
        return voxel_pred[inverse]

    def feature_importances(self):
        return dict(zip(feature_names(self.use_color), self.forest.feature_importances_))

    def save(self, path):
        import joblib

        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        import joblib

        model = joblib.load(path)   # fichier produit par train_classique.py (format pickle : source sûre seulement)
        model.forest.set_params(n_jobs=-1)
        return model
