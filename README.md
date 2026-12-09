# Segmentation de nuages de points 3D en intérieur : évaluation comparative

Projet de M2 Data & IA. Objectif : comparer plusieurs méthodes de segmentation sémantique de nuages de points 3D (une méthode classique par forêt aléatoire, PointNet++ et Utonia en priorité ; SpUNet/MinkUNet, Point Transformer V2 et V3 ensuite) sur des scènes intérieures (S3DIS, ScanNet), avec les métriques OA, mAcc, IoU et mIoU, et étudier l'influence de la densité, du bruit et de la complexité des scènes.

## Structure

```
data/            données (non versionnées, voir data/README.md)
docs/            bibliographie, fiches de lecture, guides (Kaggle, serveur GPU)
notebooks/       notebook Kaggle (préparation, entraînement, évaluation)
scripts/         scripts exécutables (démos, entraînement, évaluation)
src/segbench/    code du projet
  metrics.py       OA, mAcc, IoU, mIoU (matrice de confusion)
  corruptions.py   perturbations de densité, bruit, outliers, occlusion, couleur
  datasets/s3dis.py  lecture de S3DIS brut, conversion au format Pointcept
  datasets/blocks.py découpage en blocs 1 m x 1 m (entraînement, test par grille glissante)
  models/pointnet2.py  PointNet++ (SSG) en PyTorch pur
  models/utonia.py   Utonia (encodeur pré-entraîné figé) + tête linéaire
  models/classique.py  forêt aléatoire sur caractéristiques géométriques (sans GPU)
  stats.py         statistiques de complexité des scènes
  robustness.py    banc d'évaluation de robustesse (mêmes perturbations pour tous les modèles)
  complexity.py    lien entre mIoU par pièce et complexité (Spearman, terciles)
  comparison.py, figures.py  comparaison de plusieurs méthodes (tableaux, test apparié, figures)
  pointcept_cfg.py, pointcept_bridge.py  configurations et prédiction des modèles Pointcept
  predictors.py    choix du modèle évalué (classique, PointNet++, Utonia ou Pointcept)
  scan_io.py, scan_stats.py  lecture et analyse de nos scans LiDAR
tests/           tests unitaires (pytest)
```

## Installation (Windows, local)

Python 3.10 ou plus récent. En local, préférer 3.12 : Open3D (visualisation, scans LiDAR) ne suit pas toujours les dernières versions. Kaggle utilise Python 3.13, qui suffit pour la préparation, l'entraînement et l'évaluation.

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[viz,dev]"
```

PyTorch (pour l'entraînement) : version CPU sur un PC sans carte NVIDIA, version CUDA sur un serveur GPU (voir [pytorch.org](https://pytorch.org/get-started/locally/)).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Utilisation

```bash
pytest                                                   # tests
python scripts/demo_corruptions.py --corruption local_dropout --severity 4
```

Préparation de S3DIS (après téléchargement, voir [data/README.md](data/README.md)) :

```bash
python scripts/prepare_s3dis.py --raw data/raw/s3dis/Stanford3dDataset_v1.2_Aligned_Version --out data/processed/s3dis
python scripts/s3dis_stats.py --data data/processed/s3dis --out outputs/s3dis_stats.csv
```

Méthode classique, sans GPU (`pip install -e ".[classique]"`) : caractéristiques géométriques multi-échelles sur des voxels de 5 cm, puis forêt aléatoire. Le `model.joblib` produit s'évalue avec les mêmes scripts que les autres méthodes (`--checkpoint outputs/classique/model.joblib`) :

```bash
python scripts/train_classique.py --data data/processed/s3dis --out outputs/classique
```

Entraînement de PointNet++ (test sur l'Area 5) :

```bash
python scripts/train_pointnet2.py --data data/processed/s3dis --out outputs/pointnet2
```

Sur CPU, un pas d'entraînement (8 blocs de 4096 points) prend environ 5 s : l'entraînement complet nécessite un GPU. Pour un simple essai : `--epochs 1 --samples-per-epoch 64 --batch-size 4 --max-test-rooms 2`.

Évaluation de robustesse (Area 5 propre puis perturbée, 6 perturbations x 5 niveaux) et courbes :

```bash
python scripts/eval_robustness.py --data data/processed/s3dis --checkpoint outputs/pointnet2/best.pth --name pointnet2 --out outputs/robustesse/pointnet2.csv --seeds 0 1 2
python scripts/plot_robustness.py outputs/robustesse/*.csv --out outputs/robustesse/courbes.png
```

Complexité des scènes : mIoU de chaque pièce de l'Area 5 face à sa complexité (nombre d'objets, objets par m², entropie des classes, surface…), corrélations de Spearman avec p-valeur par permutation, terciles et types de pièces :

```bash
python scripts/eval_complexity.py --data data/processed/s3dis --checkpoint outputs/pointnet2/best.pth --name pointnet2 --out outputs/complexite/pointnet2.csv --plot outputs/complexite/pointnet2.png
```

Avec `--corruption gaussian_noise --severity 3`, la même analyse porte sur les pièces perturbées (les scènes complexes souffrent-elles plus du bruit ?).

Comparaison de plusieurs méthodes : tableau d'ensemble, IoU par classe, robustesse relative, corrélations avec la complexité et comparaison appariée pièce par pièce (gain moyen, pièces gagnées, test du signe, facteurs liés au gain). Chaque source est facultative ; le rapport `comparaison.md` et ses figures sont écrits dans `--out` :

```bash
python scripts/compare_methods.py --metrics classique=outputs/classique/metrics.json pointnet2=outputs/pointnet2/metrics.json --robustness outputs/robustesse/*.csv --complexity outputs/complexite/*.csv --reference classique --out outputs/comparaison
```

### Sur Kaggle (GPU gratuit)

En attendant un serveur GPU : le notebook [notebooks/kaggle_segbench.ipynb](notebooks/kaggle_segbench.ipynb) prépare S3DIS, entraîne un modèle (avec reprise d'une session à l'autre) et l'évalue, une étape par session. Mode d'emploi : [docs/guide-kaggle.md](docs/guide-kaggle.md). L'entraînement de PointNet++ accepte `--max-hours` (arrêt propre) et `--resume` (reprise depuis `last.pth`).

### Utonia

[Utonia](https://github.com/Pointcept/Utonia) (Pointcept, ICML 2026) est un Point Transformer V3 pré-entraîné sans étiquettes sur des nuages de capteurs très différents. Il est évalué en « linear probing » : l'encodeur reste figé et seule une tête linéaire apprend les 13 classes (`scripts/train_utonia.py`, `--no-color` pour la version sans couleur). Le `best.pth` produit se passe aux scripts d'évaluation comme celui de PointNet++. Il faut un GPU NVIDIA : sur Kaggle, `MODELE = "utonia"` dans le notebook. Poids sous licence CC BY-NC 4.0 (usage non commercial).

### Modèles Pointcept (SpUNet, PTv2, PTv3)

Ils demandent un serveur Linux avec GPU NVIDIA : installation, données, entraînement et évaluation pas à pas dans [docs/guide-serveur-gpu.md](docs/guide-serveur-gpu.md). Les scripts d'évaluation ci-dessus les acceptent avec `--config <configuration Pointcept>` et `--checkpoint <model_best.pth>`.

### Nos scans LiDAR

Formats lus : .ply, .pcd, .xyz, .pts, et avec `pip install -e ".[lidar]"` les exports .las, .laz et .e57.

Analyser un scan (scanner indiqué dans le fichier, couleur, densité, bruit, orientation) et le comparer à une pièce de S3DIS, en équivalents des niveaux de perturbation du banc :

```bash
python scripts/inspect_scan.py --input mes_scans/bureau.e57 --reference data/processed/s3dis/Area_5/office_1
```

Segmenter un scan (un modèle entraîné avec `--no-color` si le scanner ne capte pas la couleur) :

```bash
python scripts/predict_scan.py --checkpoint outputs/pointnet2/best.pth --input mes_scans/bureau.ply --out outputs/scans/bureau_segmente.ply --show
```

Sans GPU, la méthode classique entraînée sans couleur (`train_classique.py --no-color`, 40,0 % de mIoU sur l'Area 5) segmente un scan sur CPU :

```bash
python scripts/predict_scan.py --checkpoint outputs/classique_sans_couleur/model.joblib --input mes_scans/bureau.ply --out outputs/scans/bureau_classique.ply --show
```

Options utiles : `--scale 0.001` si le fichier est en millimètres, `--up y` si l'axe vertical est y.

### Tester toute la chaîne en local, sans S3DIS

`make_fake_s3dis.py` génère un faux S3DIS synthétique (18 pièces meublées) au même format que l'original. Les résultats n'ont aucune valeur scientifique : c'est seulement pour vérifier que tout tourne.

```bash
python scripts/make_fake_s3dis.py --out data/raw/fake_s3dis
python scripts/prepare_s3dis.py --raw data/raw/fake_s3dis --out data/processed/fake_s3dis
python scripts/s3dis_stats.py --data data/processed/fake_s3dis --out outputs/fake/stats.csv
python scripts/train_pointnet2.py --data data/processed/fake_s3dis --out outputs/fake/pointnet2 --epochs 3 --samples-per-epoch 128 --batch-size 8 --eval-every 3 --max-test-rooms 1 --stride 1.0
python scripts/eval_robustness.py --data data/processed/fake_s3dis --checkpoint outputs/fake/pointnet2/best.pth --name essai --out outputs/fake/robustesse.csv --corruptions gaussian_noise drop_color --severities 1 5 --max-test-rooms 1 --stride 1.0
python scripts/plot_robustness.py outputs/fake/robustesse.csv --out outputs/fake/courbes.png
python scripts/eval_complexity.py --data data/processed/fake_s3dis --checkpoint outputs/fake/pointnet2/best.pth --name essai --out outputs/fake/complexite.csv --plot outputs/fake/complexite.png --stride 1.0
```

Sur un PC sans GPU, l'entraînement ci-dessus prend une dizaine de minutes (mIoU d'environ 47 % sur ce faux jeu).

Protocole : chaque pièce est perturbée avant le découpage en blocs, avec une graine fixée par (graine, pièce) pour que tous les modèles voient les mêmes nuages ; les métriques portent sur les points de la scène perturbée (les points aberrants ajoutés sont ignorés).

## Choix des données

Pour que les modèles se transfèrent à des scanners différents, dont notre LiDAR : S3DIS (Matterport, référence de comparaison), ScanNet v2 (RGB-D portable, le plus grand jeu d'intérieur) et ScanNet++ (scanner laser Faro, le plus proche d'un LiDAR fixe). Entraînement sans couleur (`--no-color`) pour les LiDAR qui ne captent pas la couleur, et entraînement multi-jeux (Point Prompt Training de Pointcept) pour la généralisation entre capteurs.

## Avancement

- [x] Bibliographie ([docs/bibliographie.md](docs/bibliographie.md))
- [x] Métriques et perturbations
- [x] Scripts de préparation et de statistiques de S3DIS
- [x] Téléchargement et préparation effective de S3DIS ([docs/donnees-s3dis.md](docs/donnees-s3dis.md))
- [x] Implémentation de PointNet++ (modèle, blocs, entraînement, évaluation)
- [x] Méthode classique (forêt aléatoire), entraînée et évaluée sur S3DIS sans GPU
- [x] Entraînement de PointNet++ sur S3DIS (GPU, Kaggle : 51,3 % de mIoU) et évaluation de sa robustesse
- [x] Intégration d'Utonia (linear probing, notebook Kaggle)
- [ ] Entraînement d'Utonia et de PointNet++ sans couleur (GPU)
- [x] Intégration de Pointcept (configurations SpUNet, PTv2, PTv3, évaluation dans le banc)
- [ ] Entraînement des modèles Pointcept (GPU)
- [x] Banc d'évaluation de robustesse (évaluation, CSV, courbes)
- [x] Outil d'analyse de la complexité des scènes
- [x] Outil de comparaison des méthodes (tableaux, test apparié, figures)
- [ ] Étude de robustesse sur les modèles entraînés (densité, bruit, occlusion, complexité)
- [ ] Analyse et rédaction
