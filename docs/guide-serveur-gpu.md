# Entraîner les modèles Pointcept sur un serveur GPU

PointNet++ tourne partout (code maison en PyTorch pur). Les trois autres méthodes du banc viennent de [Pointcept](https://github.com/Pointcept/Pointcept), qui exige **Linux et une carte NVIDIA**.

| Méthode | Famille | Configuration officielle de départ |
|---|---|---|
| PointNet++ | MLP sur points (2017) | code du projet (`train_pointnet2.py`) |
| SpUNet | convolutions creuses, équivalent de MinkUNet (2019) | `configs/s3dis/semseg-spunet-v1m1-0-base.py` |
| Point Transformer V2 | attention locale (2022) | `configs/s3dis/semseg-pt-v2m2-0-base.py` |
| Point Transformer V3 | attention sur points sérialisés (2024) | `configs/s3dis/semseg-pt-v3m1-0-base.py` |

DGCNN et KPConv, cités dans la bibliographie, ne sont pas dans Pointcept : on pourra les ajouter plus tard depuis leurs dépôts d'origine si le temps le permet.

## 1. Ce qu'il faut demander

- Un accès à une machine **Linux** avec un **GPU NVIDIA d'au moins 16 Go** (24 Go ou plus conseillé : RTX 3090/4090, A5000, A100…), CUDA 11.6 ou plus récent.
- Si c'est un cluster de calcul : le nom de l'ordonnanceur (souvent **Slurm**) et la partition GPU à utiliser.
- Environ **100 Go de disque** (S3DIS brut + préparé + résultats).

## 2. Installation

```bash
# Pointcept, et son environnement conda (CUDA 12.4, PyTorch 2.5)
git clone https://github.com/Pointcept/Pointcept.git ~/Pointcept
cd ~/Pointcept
conda env create -f environment.yml --verbose
conda activate pointcept-torch2.5.0-cu12.4

# pointops, nécessaire à Point Transformer V2 (compilation de quelques minutes)
cd libs/pointops && python setup.py install && cd ../..

# notre projet, dans le même environnement
git clone https://github.com/IbrahimaBalde09/mon-projet-M2.git ~/mon-projet-M2
pip install -e ~/mon-projet-M2
```

Si `environment.yml` échoue, suivre l'installation manuelle (« Method 3 ») du README de Pointcept. Si FlashAttention ne s'installe pas, ajouter `--no-flash` à l'étape 4 : PTv3 fonctionne sans, un peu plus lentement.

## 3. Données

On prépare S3DIS avec notre script (même format que Pointcept, sans les normales), puis on le relie au dossier de Pointcept :

```bash
cd ~/mon-projet-M2
python scripts/prepare_s3dis.py --raw <chemin>/Stanford3dDataset_v1.2_Aligned_Version --out data/processed/s3dis
mkdir -p ~/Pointcept/data
ln -s ~/mon-projet-M2/data/processed/s3dis ~/Pointcept/data/s3dis
```

## 4. Configurations du banc

```bash
python scripts/pointcept_configs.py --pointcept ~/Pointcept --batch-size 4
```

Ce script écrit dans `~/Pointcept/configs/segbench/` six configurations, `semseg-{spunet,ptv2,ptv3}-{couleur,sans-couleur}.py`. Elles reprennent les hyperparamètres officiels et ne changent que :

- les entrées, identiques pour tous les modèles : (x, y, z, r, g, b), ou (x, y, z) sans couleur. Il n'y a **pas de normales**, car notre LiDAR et nos scènes perturbées n'en ont pas ;
- sans couleur : les augmentations de couleur sont retirées ;
- la taille de lot (`--batch-size`), à réduire sur un seul GPU (l'officielle, 12, est prévue pour 4 GPU) ;
- le nombre d'époques (`--epoch`, 3000 par défaut) ;
- Weights & Biases est désactivé.

## 5. Entraînement

Depuis le dossier Pointcept, un modèle à la fois :

```bash
cd ~/Pointcept
sh scripts/train.sh -g 1 -d segbench -c semseg-spunet-couleur -n spunet-couleur
```

Le meilleur modèle est enregistré dans `exp/segbench/spunet-couleur/model/model_best.pth`.

**Conseil :** commencer par un essai court pour valider la chaîne, avec `python scripts/pointcept_configs.py ... --epoch 100` puis SpUNet, le plus rapide. Lancer ensuite les vrais entraînements.

Sur un cluster Slurm, mettre la commande dans un script de soumission, à adapter aux consignes du cluster :

```bash
#!/bin/bash
#SBATCH --job-name=ptv3-couleur
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pointcept-torch2.5.0-cu12.4
cd ~/Pointcept
sh scripts/train.sh -g 1 -d segbench -c semseg-ptv3-couleur -n ptv3-couleur
```

## 6. Évaluation avec notre banc

Mêmes scripts que pour PointNet++, en ajoutant `--config`. Pointcept doit être dans le `PYTHONPATH` :

```bash
export PYTHONPATH=~/Pointcept
cd ~/mon-projet-M2
python scripts/eval_robustness.py --data data/processed/s3dis \
    --config ~/Pointcept/configs/segbench/semseg-ptv3-couleur.py \
    --checkpoint ~/Pointcept/exp/segbench/ptv3-couleur/model/model_best.pth \
    --name ptv3 --out outputs/robustesse/ptv3.csv --seeds 0 1 2
python scripts/eval_complexity.py --data data/processed/s3dis \
    --config ~/Pointcept/configs/segbench/semseg-ptv3-couleur.py \
    --checkpoint ~/Pointcept/exp/segbench/ptv3-couleur/model/model_best.pth \
    --name ptv3 --out outputs/complexite/ptv3.csv --plot outputs/complexite/ptv3.png
python scripts/plot_robustness.py outputs/robustesse/*.csv --out outputs/robustesse/courbes.png
```

La prédiction reproduit le test officiel de Pointcept : la scène est découpée en fragments, puis les probabilités sont additionnées. Ajouter `--tta` pour les 10 augmentations de test officielles. C'est plus précis mais 10 fois plus lent : à réserver au score de référence sur la scène propre.

## 7. Contrôle

Sur l'Area 5 propre, les scores doivent être proches de ceux publiés : Point Transformer V2 (71,6 % de mIoU) et V3 (73,4 %), et pour SpUNet, voir le tableau de résultats de Pointcept. Ils seront un peu plus bas sans les normales et sans TTA. C'est attendu et à signaler dans le mémoire. Un écart de plus de quelques points signale en revanche un problème de données ou de configuration.
