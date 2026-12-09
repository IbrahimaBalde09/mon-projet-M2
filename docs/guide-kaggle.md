# Entraîner et évaluer sur Kaggle (GPU gratuit)

En attendant un GPU de l'université, [Kaggle](https://www.kaggle.com) offre gratuitement un GPU (P100 ou 2 × T4, 16 Go) environ **30 h par semaine**, par sessions de **12 h au plus**. Le notebook [`notebooks/kaggle_segbench.ipynb`](../notebooks/kaggle_segbench.ipynb) fait tout le travail. Ce guide explique comment s'en servir.

Les conditions et les intitulés des boutons de Kaggle peuvent changer légèrement. Le principe reste le même.

## Le principe

Une session Kaggle ne garde rien d'une fois sur l'autre, sauf ce qu'on enregistre. On procède donc ainsi :

1. Chaque session est lancée en mode **Save Version → Save & Run All (Commit)**. Elle tourne en arrière-plan, même ordinateur éteint, et le dossier `/kaggle/working` est conservé comme **sortie** (Output).
2. On transforme cette sortie en **jeu de données Kaggle** (privé), qu'on ajoute en entrée de la session suivante.
3. Le notebook retrouve tout seul dans ses entrées les données préparées et l'entraînement à reprendre.

## Étape 0 : une seule fois

1. **Créer un compte Kaggle** et vérifier son numéro de téléphone (*Settings → Phone verification*). Sans cette vérification, pas de GPU ni d'Internet dans les notebooks.
2. **Télécharger S3DIS** via le [formulaire de Stanford](https://docs.google.com/forms/d/e/1FAIpQLScDimvNMCGhy_rmBA2gHfDu3naktRm6A8BPwAWWDv-Uhm6Shw/viewform?c=0&w=1) : le fichier `Stanford3dDataset_v1.2_Aligned_Version.zip`, d'environ 4 Go.
3. **Créer le jeu de données `s3dis-brut`**, **privé** : la licence de S3DIS interdit de le redistribuer. Le .zip pèse 4,4 Go et contient 11 257 fichiers. Par le navigateur (*Datasets → New Dataset*), l'envoi reste souvent bloqué. Mieux vaut passer par l'outil Kaggle en ligne de commande :
   - sur Kaggle, *Settings → API → Create New Token*, puis ranger le fichier `kaggle.json` téléchargé dans `C:\Users\<nom>\.kaggle\` ; c'est une clé personnelle, à ne jamais partager ni versionner ;
   - installer l'outil : `pip install kaggle` ;
   - mettre le .zip seul dans un dossier, avec un fichier `dataset-metadata.json` (`{"title": "s3dis-brut", "id": "<identifiant Kaggle>/s3dis-brut", "licenses": [{"name": "other"}]}`) ;
   - lancer `kaggle datasets create -p <dossier>`. Le jeu de données est privé par défaut.

   Que Kaggle décompresse le .zip ou non, le notebook s'y retrouve. S'il reste compressé, le notebook n'en extrait que les annotations (9 833 fichiers, 9 Go) au début de la session.
4. **Importer le notebook** : *Code → New Notebook*, puis *File → Import Notebook*, et choisir `notebooks/kaggle_segbench.ipynb` du projet.

## Étape 1 : préparation de S3DIS (une seule fois, sans GPU)

Dans la cellule de réglages : `ETAPE = "preparation"`.

- *Add Input* : `s3dis-brut`.
- *Accelerator* : **None**. La préparation n'utilise pas le GPU, inutile d'entamer le quota.
- *Internet* : activé.
- **Save Version → Save & Run All (Commit)**. Compter 30 à 60 minutes.

Ensuite, dans la version enregistrée, onglet **Output** : créer un jeu de données à partir de la sortie, nommé **`s3dis-prepare`** et privé. Il contient `s3dis/Area_1…6`, au format du projet.

## Étape 2 : entraînement

Réglages : `ETAPE = "entrainement"`, `MODELE = "pointnet2"`, `COULEUR = True`.

- *Add Input* : `s3dis-prepare`.
- *Accelerator* : **GPU**. *Internet* : activé.
- **Save & Run All (Commit)**.

À la fin, la sortie contient `resultats/pointnet2-couleur/` (`best.pth`, `last.pth`, `log.csv`). Crée à partir d'elle un jeu de données **`segbench-resultats`**.

**Si l'entraînement n'est pas fini**, le journal affiche « Durée maximale atteinte ». Relance alors une session avec `segbench-resultats` en entrée : l'entraînement reprend où il s'était arrêté. Mets ensuite à jour `segbench-resultats` avec la nouvelle sortie (*New Version* du jeu de données). N'ajoute en entrée qu'**une seule** version des résultats d'un même modèle.

## Étape 3 : évaluation

Réglages : `ETAPE = "evaluation"`, avec le même `MODELE` et la même `COULEUR`. Par défaut `NIVEAUX = [1, 3, 5]` : 19 conditions au lieu de 31, pour tenir dans le quota.

- *Add Input* : `s3dis-prepare` et `segbench-resultats`.
- GPU et Internet activés, puis **Save & Run All (Commit)**.

La sortie contient :
- `robustesse/<modèle>.csv` : mIoU par perturbation et par niveau ;
- `robustesse/courbes.png` : les courbes de robustesse ;
- `complexite/<modèle>.csv` et `.png` : la mIoU par pièce face à la complexité.

Télécharge-les et range-les dans `outputs/` sur ton PC, pour le mémoire. `outputs/` n'est pas versionné.

## Utonia

Réglages : `MODELE = "utonia"`, `ETAPE = "entrainement"`, `COULEUR = True` (puis `False` pour la version sans couleur). `ENCODEUR_UTONIA` choisit la taille de l'encodeur : `"utonia"` (base, par défaut), `"utonia_small"` ou `"utonia_tiny"` si la mémoire du GPU manque.

- *Add Input* : `s3dis-prepare` seulement.
- GPU et **Internet activés** (code d'Utonia sur GitHub, poids sur Hugging Face), puis **Save & Run All (Commit)**.

L'encodeur pré-entraîné reste figé : on n'entraîne qu'une tête linéaire, comme dans l'article (« linear probing »). La session passe une fois chaque pièce dans l'encodeur, entraîne la tête en quelques minutes, puis l'évalue sur toute l'Area 5. Elle tient en une session, sans reprise. La sortie contient `resultats/utonia-couleur/best.pth` (la tête, quelques Mo) : on l'ajoute au jeu de données `segbench-resultats` (*New Version*), puis l'étape `evaluation` se lance comme pour PointNet++.

Si la mémoire du GPU déborde (« CUDA out of memory »), passer à `"utonia_small"`, ou baisser `--max-voxels` dans la cellule d'entraînement.

**Pas encore testé sur un vrai GPU** : le code est vérifié avec un faux encodeur. Au premier lancement, copie le message d'erreur s'il y en a un.

## Les autres modèles

Même démarche avec `MODELE = "spunet"`, `"ptv2"` ou `"ptv3"`, et `COULEUR = False` pour les versions sans couleur. La cellule 4 installe Pointcept et ses dépendances (10 à 20 minutes au premier lancement de chaque session). Elle génère aussi les configurations du banc : 300 époques au lieu de 3000, lot de 4, sans FlashAttention.

**Cette partie n'a pas encore pu être testée sur un vrai GPU.** Si une installation échoue, copie le message d'erreur : on corrigera le notebook.

Les scores seront plus bas que ceux publiés : entraînement plus court, pas de normales, pas de TTA. C'est à préciser dans le mémoire. Pour comparer les méthodes entre elles dans les mêmes conditions et mesurer leur robustesse, c'est suffisant.

## Planifier le quota (environ 30 h de GPU par semaine)

| Session | GPU | Durée indicative |
|---|---|---|
| Préparation de S3DIS | non | 30 à 60 min |
| PointNet++ : entraînement (32 époques) | oui | 3 à 6 h |
| Utonia : tête linéaire (encodeur figé) | oui | 1 à 3 h (à confirmer) |
| Évaluation d'un modèle (19 conditions) | oui | 1 à 4 h |
| SpUNet : entraînement (300 époques) | oui | une session |
| PTv2, PTv3 : entraînement (300 époques) | oui | une à deux sessions |

Ces durées sont des estimations, à corriger après les premières sessions. Le journal indique le temps de chaque époque. Ordre retenu avec l'encadrante : **PointNet++** et **Utonia**, avec et sans couleur. SpUNet, PTv3 et PTv2 viendront ensuite si le temps le permet.

## Essai sur PC

Le notebook tourne aussi sur ton PC, sans Kaggle, avec le faux S3DIS : il détecte qu'il n'est pas sur Kaggle et passe en mode d'essai rapide. Pratique pour vérifier une modification avant de dépenser du quota.

```powershell
pip install notebook
```

```powershell
jupyter notebook notebooks/kaggle_segbench.ipynb
```
