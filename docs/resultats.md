# Résultats

Tous les résultats portent sur **S3DIS, Area 5** (68 pièces, 78,6 millions de points annotés). L'entraînement se fait sur les Areas 1, 2, 3, 4 et 6. Les métriques sont calculées sur une matrice de confusion accumulée sur toute l'Area 5 (`segbench.metrics`).

## Tableau d'ensemble

| Méthode | Famille | OA | mAcc | mIoU | mRR | mCE | Matériel |
|---|---|---|---|---|---|---|---|
| Classique (forêt aléatoire) | caractéristiques géométriques | 77,0 | 54,0 | 41,7 | **86,0** | 107,6 | CPU, 10 min d'entraînement |
| Classique sans couleur | caractéristiques géométriques | 74,9 | 54,9 | 40,0 | | | CPU |
| PointNet++ | MLP sur points, appris de zéro | 82,5 | 60,5 | 51,3 | 77,5 | 100 (réf.) | GPU T4, 3 h 17 |
| **Utonia** | Transformer pré-entraîné (auto-supervisé), figé + tête linéaire | **90,6** | **80,4** | **71,5** | 74,8 | **75,4** | GPU T4, 1 h 47 avec l'évaluation |
| Utonia sans couleur | idem, entraîné sans couleur | 88,9 | 78,5 | 67,5 | 71,3 | 84,3 | GPU T4, 1 h 52 avec l'évaluation |
| PointNet++ sans couleur | idem, entraîné sans couleur | 79,0 | 62,1 | 48,1 | 77,0 | 104,7 | GPU T4, 7 h 44 avec l'évaluation |
| PTv3 pré-entraîné sur S3DIS | Transformer supervisé (poids officiels, sans ré-entraînement) | 90,1 | 75,0 | 68,9 | 67,1 | 87,5 | GPU T4, évaluation seule |

*En %. mRR : taux de résilience moyen (mIoU perturbée ÷ mIoU propre), sur les 5 perturbations géométriques. mCE : erreur de corruption moyenne relative à PointNet++ (100 %) ; moins de 100 % = moins d'erreurs que PointNet++ sous perturbation. Définitions dans `segbench/metrics.py` et `segbench/robustness.py`.*

Autres métriques (FWIoU / mPrec / mF1 / κ) : classique 66,6 / 54,6 / 53,5 / 72,1 ; Utonia 84,1 / 80,9 / 79,9 / 88,6 ; Utonia sans couleur 81,3 / 77,1 / 77,1 / 86,6 ; PointNet++ sans couleur 69,1 / 59,8 / 60,1 / 74,8 ; PTv3 82,6 / 82,4 / 78,0 / 87,9. Pour PointNet++ avec couleur, elles demandent la matrice de confusion, qui n'était pas encore enregistrée lors de son évaluation : elles viendront avec la phase 2 (plusieurs graines). La méthode classique a été réévaluée avec matrice de confusion : les 17 mIoU (propre et perturbées) sont identiques au centième près à la première évaluation, ce qui confirme que le banc est **reproductible** (graines fixées).

Pour situer : PointNet (2017) publie 41,1 % de mIoU sur l'Area 5, PointNet++ autour de 53 %, Point Transformer V2 71,6 % et V3 73,4 %. **Utonia, encodeur figé et une seule couche linéaire entraînée, s'approche à 2 points de PTv3 entraîné entièrement sur S3DIS.** Évalué dans notre banc (un seul passage, normales estimées), PTv3 obtient 68,9 % : Utonia le dépasse même de 2,6 points dans les mêmes conditions.

## Méthode classique

Commande : `python scripts/train_classique.py --data data/processed/s3dis --out outputs/classique`. Voxels de 5 cm, 33 caractéristiques (géométrie de la covariance locale à 10, 30 et 100 voisins, hauteur et position dans la pièce, couleur), forêt aléatoire de 100 arbres, 3 000 voxels tirés par pièce d'entraînement (612 000 au total).

| Classe | IoU | Classe | IoU |
|---|---|---|---|
| floor | 96,9 | bookcase | 46,6 |
| ceiling | 88,0 | clutter | 30,6 |
| wall | 70,2 | window | 27,1 |
| table | 56,7 | door | 22,4 |
| chair | 48,9 | board | 21,7 |
| column | 20,6 | sofa | 12,7 |
| beam | 0,0 | | |

**Lecture.**
- La méthode est excellente sur les grandes surfaces horizontales : sol à 96,9 %, plafond à 88,0 %. La hauteur dans la pièce suffit presque à les reconnaître.
- Elle est faible sur les éléments plats **dans un mur** : porte (22,4 %), fenêtre (27,1 %), tableau (21,7 %), colonne (20,6 %). Leur géométrie locale est celle d'un mur, et seuls le contexte ou la couleur les distinguent. C'est là que l'apprentissage profond, qui voit un contexte plus large, devrait apporter le plus.
- Beam (poutre) est à 0 : la classe est quasi absente de l'Area 5 (voir [donnees-s3dis.md](donnees-s3dis.md)).

**Caractéristiques les plus utiles** (importance dans la forêt) : la hauteur au-dessus du sol (17 %), la hauteur sous le plafond (11 %), la distance au bord de la pièce (10 %), puis la verticalité aux trois échelles (environ 5 % chacune). Le contexte de position dans la pièce compte plus que la forme locale.

### Sans couleur

Entraînée et testée sans couleur (`--no-color`, 27 caractéristiques), la méthode classique obtient **OA 74,9, mAcc 54,9, mIoU 40,0**, soit 1,7 point de moins qu'avec la couleur. La fenêtre perd le plus (de 27,1 à 15,7) : le verre se reconnaît surtout à sa couleur. La porte gagne même (de 22,4 à 29,8). Pour un LiDAR sans couleur, cette version est donc presque aussi bonne.

## PointNet++

Entraînement sur Kaggle (GPU T4) : 32 époques, 3 h 17, blocs de 1 m × 1 m à 4 096 points, coordonnées et couleur (`scripts/train_pointnet2.py`, notebook `notebooks/kaggle_segbench.ipynb`). La mIoU de test progresse régulièrement (41,3 % à l'époque 4, 51,3 % à l'époque 32) ; la meilleure époque est la dernière, donc aucun choix ne s'est fait sur le test.

**OA 82,5, mAcc 60,5, mIoU 51,3**, soit +9,6 points sur la méthode classique, proche des ~53 % publiés.

**Lecture.**
- Le gain porte sur les **objets** : chaise (48,9 → 74,7), tableau (21,7 → 53,4), fenêtre (27,1 → 54,7), canapé (12,7 → 29,5). Le réseau voit un contexte d'un mètre et apprend ses propres caractéristiques.
- La **porte** ne progresse pas (22,6) et la **colonne s'effondre** (20,6 → 1,3) : dans un bloc de 1 m, une colonne ressemble à un morceau de mur. La méthode classique, qui connaît la position dans la pièce, s'en sortait mieux.
- PointNet++ dépend fortement de la couleur (voir la robustesse) ; la version entraînée sans couleur est analysée plus bas.

## Utonia

Utonia (Pointcept, 2026) est un encodeur Point Transformer V3 pré-entraîné **sans étiquettes** sur un grand ensemble de nuages de points variés. On le garde **figé** : seule une couche linéaire (BatchNorm + Linear, 1 386 → 13) est entraînée sur ses caractéristiques (« linear probing », `scripts/train_utonia.py`). Réglages : échelle 0,5 (recommandée pour l'intérieur), 8 000 points tirés par pièce d'entraînement, 30 époques. 10 % des pièces d'entraînement (20 pièces) sont mises de côté pour choisir la meilleure époque : **le test n'intervient dans aucun choix**.

**OA 90,6, mAcc 80,4, mIoU 71,5** (FWIoU 84,1, mF1 79,9, κ 88,6). Époque retenue : la 7e.

| Classe | Classique | PointNet++ | Utonia |
|---|---|---|---|
| ceiling | 88,0 | 88,5 | **92,9** |
| floor | 96,9 | 97,3 | **97,8** |
| wall | 70,2 | 75,3 | **85,5** |
| beam | 0,0 | 0,0 | 0,7 |
| column | 20,6 | 1,3 | **47,3** |
| window | 27,1 | 54,7 | **67,4** |
| door | 22,4 | 22,6 | **80,9** |
| table | 56,7 | 68,5 | **80,1** |
| chair | 48,9 | 74,7 | **91,0** |
| sofa | 12,7 | 29,5 | **69,1** |
| bookcase | 46,6 | 58,3 | **77,7** |
| board | 21,7 | 53,4 | **80,8** |
| clutter | 30,6 | 42,9 | **58,0** |

![IoU par classe](figures/comparaison_iou_par_classe.png)

**Lecture.**
- Utonia est le meilleur sur **toutes** les classes. Les plus gros gains sont sur les classes que le contexte local ne suffit pas à reconnaître : porte (+58 points sur PointNet++), colonne (+46), canapé (+40), tableau (+27).
- Un pré-entraînement auto-supervisé à grande échelle rend les caractéristiques presque **linéairement séparables** : une seule couche suffit pour dépasser PointNet++ de 20 points.

### Point de méthode : choisir l'époque sur la validation, pas sur le test

Un premier entraînement choisissait l'époque d'après un échantillon de pièces de l'Area 5, donc du test. Il retenait l'époque 1 et annonçait **73,3 %**. Avec une validation séparée, le choix se porte sur l'époque 7 et la mIoU de test est **71,5 %** : **le choix sur le test gonflait le score de 1,8 point.** C'est l'ordre de grandeur de l'écart entre deux méthodes récentes : ce biais suffirait à inverser un classement. Les résultats du premier entraînement sont archivés dans `outputs/kaggle/utonia-couleur-v1-choix-sur-test/` ; seul le second est utilisé dans ce document.

Ce changement a un effet inattendu sur la **robustesse** : la tête de l'époque 7 est plus fragile que celle de l'époque 1 (bruit σ = 2 cm : 16,7 % contre 23,5 % ; voxels de 8 cm : 45,0 contre 57,5 ; couleur retirée : 62,6 contre 67,1). En s'entraînant plus longtemps, la tête se spécialise sur les nuages propres. Le meilleur modèle sur données propres n'est donc pas le plus robuste : **choisir l'époque selon un critère de robustesse** (par exemple sur des pièces de validation perturbées) est une piste à explorer.

## PTv3 pré-entraîné sur S3DIS

Poids officiels de Pointcept (`s3dis-semseg-pt-v3m1-0-rpe`), entraînés sur les Areas 1-4 et 6 : aucun ré-entraînement, seulement l'évaluation sur l'Area 5 (`--checkpoint ptv3_s3dis`). Entrées : couleur et normales, estimées à partir des voisins puisque notre S3DIS n'en a pas.

| | OA | mAcc | mIoU | FWIoU | mF1 | κ |
|---|---|---|---|---|---|---|
| PTv3, notre banc | 90,1 | 75,0 | **68,9** | 82,6 | 78,0 | 87,9 |
| PTv3, journal d'entraînement de Pointcept (test) | 91,7 | 79,0 | 73,6 | | | |

IoU par classe (%) : plafond 91,0 ; sol 98,3 ; mur 83,9 ; poutre 0,0 ; colonne 41,8 ; fenêtre 62,3 ; porte 75,5 ; table 80,1 ; chaise 90,9 ; canapé 62,6 ; bibliothèque 76,1 ; tableau 76,5 ; divers 57,1.

**Écart de 4,7 points avec la valeur publiée.** Il s'explique par le protocole : Pointcept fait plusieurs passages par pièce (un par point de la cellule la plus pleine) et des augmentations au test (rotations, échelles), et utilise les normales du maillage de S3DIS. Nous faisons un seul passage, avec des normales estimées, identique pour toutes les perturbations ; c'est ce qui rend l'évaluation de robustesse abordable. La comparaison reste équitable : Utonia et PointNet++ sont évalués de la même façon.

### Point de reproductibilité : des poids publiés qui ne marchent plus avec le code publié

Avec le code actuel de Pointcept, les poids officiels ne donnent que **20,9 %** de mIoU, y compris sur des pièces qui ont servi à leur entraînement. Diagnostic, cause par cause (diagnostics sur Kaggle, 3 à 9 pièces) :

| Hypothèse | Test | Résultat |
|---|---|---|
| Normales estimées différentes de celles de Pointcept | normales du maillage (S3DIS prétraité par Pointcept) | 20,7 % : non |
| Couleur, signe des normales | 5 variantes | toutes plus mauvaises : non |
| spconv compilé pour CUDA 12.6, PyTorch en CUDA 13 | convolutions comparées à un calcul direct, 6 à 512 canaux | erreur < 1e-6 : non |
| torch_scatter remplacé | le vrai torch_scatter | 19,7 % : non |
| Code « legacy » de PTv3 différent de Pointcept | code et transformations officiels de Pointcept | même échec : non |
| Poids corrompus | journal d'entraînement (73,6 %), `model_last.pth` | poids sains : non |
| **Le code a changé depuis l'entraînement** | torch-pointcloud, mêmes poids, mode `legacy` sans / avec | **21,6 % / 68,9 %** |

**Cause.** Ces poids ont été entraînés en décembre 2023 avec Pointcept v1.5.1, dont le bloc PTv3 avait un défaut : la sortie d'un bloc n'était pas recopiée dans le tenseur creux que convolue l'encodage de position (CPE) du bloc suivant. La v1.5.2 l'a corrigé ; le réseau a appris avec le défaut et ne fonctionne plus sans. Le même symptôme est signalé sur ScanNet (Pointcept/Pointcept#364), et la bibliothèque torch-pointcloud (MIT) reproduit le défaut pour ces poids. Le banc charge donc PTv3 par torch-pointcloud (`segbench/models/ptv3_s3dis.py`).

**Leçon pour le mémoire.** Reproduire un résultat publié demande plus que le code et les poids : la version exacte du code compte, et un défaut corrigé peut rendre des poids inutilisables sans aucun message d'erreur (les poids se chargent « sans erreur », strictement). Il faut donc vérifier chaque modèle pré-entraîné contre le chiffre publié avant de l'utiliser, comme on l'a fait ici.

## Complexité des scènes

Commande : `python scripts/eval_complexity.py --data data/processed/s3dis --checkpoint outputs/classique/model.joblib --name classique --out outputs/complexite/classique.csv --plot outputs/complexite/classique.png`

![mIoU par pièce et complexité](figures/complexite_classique.png)

| Facteur | ρ de Spearman | p |
|---|---|---|
| nombre de classes dans la pièce | −0,48 | < 0,001 |
| entropie des classes | −0,41 | 0,001 |
| nombre d'objets | −0,36 | 0,003 |
| surface | −0,35 | 0,003 |
| nombre de points | −0,33 | 0,007 |
| part de « clutter » | −0,25 | 0,04 |
| points par m² au sol | +0,19 | 0,12 (non significatif) |
| objets par m² | −0,15 | 0,23 (non significatif) |

mIoU moyenne par tercile du nombre de classes : **58,4 %** (4 à 8 classes), **54,0 %** (9 à 10), **51,6 %** (10 à 12).

**Lecture.** Plus une pièce est variée (nombre de classes, entropie, nombre d'objets), moins elle est bien segmentée. Les corrélations sont modérées et significatives. La taille de la pièce joue aussi (ρ = −0,35), mais elle est liée au nombre d'objets : ces corrélations ne séparent pas les causes. La **densité d'objets** (objets par m²) n'a pas d'effet significatif : c'est la **diversité** de la scène qui pèse, plus que son encombrement.

### Point de méthode : quelle mIoU par pièce ?

Une première version calculait la mIoU d'une pièce sur toutes les classes vues, y compris celles **absentes de la pièce mais prédites par erreur** (comptées avec une IoU de 0). Les pièces simples s'en trouvaient pénalisées mécaniquement : un couloir à 5 classes, avec 3 fausses détections, voit sa moyenne divisée par 8 au lieu de 5. Cette définition donnait une corrélation **positive** et trompeuse avec le nombre de classes (ρ = +0,71). La mIoU par pièce est maintenant la moyenne sur les **classes présentes** dans la pièce. Les erreurs restent comptées, car un point mal classé fait baisser l'IoU de sa vraie classe. Le CSV garde l'ancienne valeur (`miou_toutes`) pour comparaison. Ce choix mérite un paragraphe dans le mémoire : la conclusion s'inverse selon la définition.

### Couleur ou pas : comparaison pièce par pièce

`scripts/compare_methods.py` compare les deux versions sur les mêmes 68 pièces. Sans couleur, la mIoU par pièce baisse de 0,8 point en moyenne (médiane −1,0). La version sans couleur gagne dans 27 pièces et perd dans 41. Le test du signe n'est pas significatif (p = 0,11) : la couleur aide un peu, mais pas de façon systématique. Les deux versions réagissent de la même façon à la complexité. Le nombre de classes reste le facteur le plus lié à la mIoU (ρ = −0,48 avec couleur, −0,51 sans). Aucun facteur n'explique où la couleur aide (|ρ| ≤ 0,20, aucun p < 0,05).

![mIoU par pièce, avec ou sans couleur](figures/apparie_couleur.png)

## Robustesse

Commande : `python scripts/eval_robustness.py --data data/processed/s3dis --checkpoint outputs/classique/model.joblib --name classique --out outputs/robustesse/classique.csv --severities 1 3 5`. Chaque condition porte sur les 68 pièces de l'Area 5, avec une graine fixée.

![Robustesse de la méthode classique](figures/robustesse_classique.png)

| Perturbation | Niveau 1 | Niveau 3 | Niveau 5 | Robustesse relative |
|---|---|---|---|---|
| Aucune | 41,7 | | | |
| Densité, tirage aléatoire (75 / 25 / 5 % des points) | 41,8 | 41,8 | 42,3 | 100,6 % |
| Densité, voxels (2 / 8 / 16 cm) | 41,7 | 42,1 | 36,2 | 95,8 % |
| Bruit gaussien (σ = 0,5 / 2 / 5 cm) | 39,8 | 23,1 | **7,6** | **56,3 %** |
| Points aberrants (+1 / +5 / +20 %) | 37,7 | 32,4 | 27,3 | 77,8 % |
| Occlusions (1 / 4 / 8 trous de 50 cm) | 41,7 | 41,5 | 41,4 | 99,5 % |
| Couleur retirée au test | 35,7 | | | 85,5 % |

*mIoU en %. Robustesse relative : mIoU moyenne perturbée ÷ mIoU propre, sur les niveaux évalués (indicateur inspiré de Robo3D).*

**Lecture.**
- **La densité ne gêne pas la méthode classique.** Avec 5 % des points, la mIoU ne bouge pas : la réduction en voxels de 5 cm efface les différences de densité. Elle ne décroche qu'avec des voxels de 16 cm, plus gros que ceux qu'elle utilise, quand les petits objets disparaissent.
- **Le bruit est son point faible.** De 41,7 % à 23,1 % avec σ = 2 cm, puis 7,6 % avec 5 cm. Ses caractéristiques (planéité, verticalité) décrivent la forme locale, et c'est précisément ce que le bruit détruit : un mur bruité n'a plus l'air plat.
- **Les points aberrants** dégradent aussi les caractéristiques locales des voxels proches des surfaces (−14 points avec 20 % de points ajoutés). Les hauteurs, calculées entre percentiles, résistent.
- **Les occlusions n'ont presque pas d'effet** : retirer des sphères de 50 cm ne change pas la forme de ce qui reste.
- **La couleur retirée au test** coûte 6 points (35,7 %), plus que de se passer de la couleur dès l'entraînement (40,0 %). Pour un capteur sans couleur, il vaut mieux entraîner sans couleur que d'utiliser un modèle prévu pour la couleur.

**Question pour la suite :** les réseaux de neurones, qui apprennent leurs propres caractéristiques, sont-ils plus robustes au bruit que ces caractéristiques géométriques faites à la main ? En sens inverse, souffrent-ils davantage d'une baisse de densité ? C'est ce que la comparaison avec PointNet++ et PTv3 dira.

## Comparaison des méthodes

Rapport complet produit par :

```
python scripts/compare_methods.py \
    --robustness outputs/robustesse/classique.csv \
                 outputs/kaggle/evaluation/robustesse/{pointnet2,utonia}-{couleur,sans-couleur}.csv \
    --complexity outputs/complexite/classique.csv outputs/complexite/classique_sans_couleur.csv \
                 outputs/kaggle/evaluation/complexite/{pointnet2,utonia}-{couleur,sans-couleur}.csv \
    --reference pointnet2-couleur --out outputs/comparaison
```

### Robustesse

![Robustesse des cinq variantes](figures/comparaison_robustesse_couleur.png)

Robustesse relative (mIoU perturbée ÷ mIoU propre, niveaux 1, 3 et 5, en %) :

| Perturbation | Classique | PointNet++ | PointNet++ sans couleur | Utonia | Utonia sans couleur |
|---|---|---|---|---|---|
| Densité, tirage aléatoire | **100,6** | 97,2 | 96,9 | 94,5 | 91,2 |
| Densité, voxels | **95,8** | 65,1 | 66,4 | 60,1 | 51,6 |
| Bruit gaussien | 56,3 | **59,1** | 49,5 | 41,7 | 34,5 |
| Points aberrants | 77,8 | 66,8 | 73,3 | 77,6 | **78,8** |
| Occlusions | 99,5 | 99,4 | 98,8 | 100,0 | **100,6** |
| **mRR** | **86,0** | 77,5 | 77,0 | 74,8 | 71,3 |
| Couleur retirée au test | 85,5 | 35,8 | 99,9 | 87,5 | **100,0** |

Erreur de corruption relative à PointNet++ (CE, en % ; moins de 100 = moins d'erreurs que PointNet++) :

| Perturbation | Classique | PointNet++ sans couleur | Utonia | Utonia sans couleur |
|---|---|---|---|---|
| **mCE** | 107,6 | 104,7 | **75,4** | 84,3 |
| Couleur retirée | 78,7 | 63,6 | 45,8 | **39,7** |

mIoU sous les perturbations les plus révélatrices (%) :

| Condition | Classique | PointNet++ | PointNet++ sans couleur | Utonia | Utonia sans couleur |
|---|---|---|---|---|---|
| Propre | 41,7 | 51,3 | 48,1 | **71,5** | 67,5 |
| Bruit σ = 0,5 cm | 39,8 | 49,9 | 40,6 | **70,1** | 64,0 |
| Bruit σ = 2 cm | 23,1 | **25,8** | 18,2 | 16,7 | 5,1 |
| Bruit σ = 5 cm | 7,6 | **15,4** | 12,6 | 2,8 | 0,9 |
| Voxels de 8 cm | 42,1 | 30,7 | 30,6 | **45,0** | 30,6 |
| Voxels de 16 cm | **36,2** | 18,5 | 16,9 | 12,8 | 6,2 |
| +20 % de points aberrants | 27,3 | 22,3 | 26,8 | 43,8 | **49,6** |
| Couleur retirée | 35,7 | 18,3 | 48,1 | 62,6 | **67,6** |

**Lecture.**
- **En valeur absolue, Utonia domine** dans les conditions réalistes : son mCE (75 %) dit qu'il fait un quart d'erreurs de moins que PointNet++ sous perturbation. Avec 20 % de points aberrants, il garde encore 44 à 50 % de mIoU.
- **La couleur.** Retirée au test, elle fait chuter PointNet++ de 51,3 à 18,3 %, mais Utonia seulement de 71,5 à 62,6 %. Le pré-entraînement a appris une géométrie qui se suffit presque à elle-même (hypothèse H2 de la [feuille de route](feuille-de-route.md)).
- **Le point faible d'Utonia est le bruit et la très basse densité.** Dès σ = 2 cm, il tombe sous PointNet++ (16,7 %), et à σ = 5 cm, il est le pire des cinq (2,8 %). Les réseaux décrochent quand la perturbation atteint l'échelle de leur grille d'entrée (2 cm pour Utonia à l'échelle 0,5 ; la méthode classique, avec ses voxels de 5 cm, résiste mieux à la décimation). C'est une **hypothèse à tester** : refaire l'évaluation avec une grille plus grossière, ou avec un débruitage préalable.
- **Le mRR seul ne permet pas de classer les méthodes** : la méthode classique a le meilleur mRR parce qu'elle part de bas et a peu à perdre. Il faut lire mRR et mCE ensemble, comme le font ModelNet-C et Robo3D.

### Sans couleur

Pour un LiDAR qui ne capte pas la couleur, chaque méthode a aussi été entraînée et testée sur les seules coordonnées.

| Méthode | mIoU avec couleur | mIoU sans couleur (entraîné sans) | mIoU couleur retirée au test | Écart dû à la couleur |
|---|---|---|---|---|
| Classique | 41,7 | 40,0 | 35,7 | −1,7 |
| PointNet++ | 51,3 | 48,1 | 18,3 | −3,2 |
| Utonia | 71,5 | **67,5** | 62,6 | −4,0 |

**Lecture.**
- **Sans couleur, Utonia reste de loin le meilleur** : 67,5 %, 19 points de plus que PointNet++ sans couleur et 27 de plus que la méthode classique sans couleur. L'hypothèse H1 tient aussi sans couleur.
- **Pour un capteur sans couleur, il vaut mieux entraîner sans couleur**, pour toutes les méthodes : +4,9 points pour Utonia (67,5 contre 62,6), +29,8 pour PointNet++ (48,1 contre 18,3).
- **La couleur aide surtout pour les objets plats posés sur un mur** : tableau (80,8 → 48,9), porte (80,9 → 69,8). La fenêtre, le canapé et la table ne perdent rien sans couleur.
- **Sans couleur, le bruit devient critique** : σ = 2 cm fait tomber Utonia à 5,1 %. Pour un LiDAR réel, plus bruité que S3DIS, c'est le risque principal : un **débruitage** avant Utonia est une piste de contribution.

### Complexité et comparaison par pièce

![Corrélations avec la complexité](figures/comparaison_complexite.png)

| Facteur (ρ de Spearman avec la mIoU par pièce) | Classique | PointNet++ | Utonia | Utonia sans couleur |
|---|---|---|---|---|
| nombre d'objets | −0,36 * | −0,29 * | −0,23 | −0,23 |
| nombre de classes | −0,48 * | −0,32 * | −0,00 | 0,00 |
| surface | −0,35 * | −0,20 | −0,38 * | −0,39 * |

*\* : p < 0,05 (test de permutation).*

Gain moyen par pièce sur PointNet++ avec couleur, avec l'IC à 95 % par bootstrap sur les 68 pièces :

| Méthode | Gain moyen | IC 95 % | Pièces gagnées / perdues |
|---|---|---|---|
| Classique | −7,4 | [−8,9 ; −5,8] | 11 / 57 |
| PointNet++ sans couleur | −0,3 | [−1,5 ; 1,0] | 33 / 35 |
| **Utonia** | **+18,9** | **[17,0 ; 20,8]** | 67 / 1 |
| Utonia sans couleur | +15,5 | [13,3 ; 17,7] | 67 / 1 |

**Lecture.**
- **Utonia gagne dans 67 pièces sur 68**, avec ou sans couleur, et aucun intervalle ne frôle 0.
- **Le pré-entraînement efface l'effet de la diversité des pièces** : la mIoU de la méthode classique et de PointNet++ baisse quand la pièce contient plus de classes (ρ = −0,48 et −0,32), celle d'Utonia n'en dépend plus (ρ = 0,00). Son gain est donc le plus grand dans les scènes variées (ρ entre gain et nombre de classes : +0,46, p < 0,001).
- Il reste sensible à la **taille** de la pièce (ρ = −0,38). Hypothèse à vérifier : les grandes pièces sont découpées en tuiles, et une tuile ne voit qu’une partie de la scène.

![Gain d'Utonia par pièce](figures/apparie_utonia.png)

### Débruiter avant le modèle (piste de contribution)

Le point faible commun à toutes les méthodes est le bruit. On teste un prétraitement **sans apprentissage**, placé devant le modèle sans le modifier (`--debruitage sor+plan`, module `segbench/denoise.py`) :
1. **sor** (*statistical outlier removal*) : retire les points dont la distance moyenne à leurs 16 voisins dépasse la moyenne de plus de 2 écarts-types ;
2. **plan** : projette chaque point sur le plan ajusté (ACP) à ses 16 voisins.

Le modèle prédit sur le nuage nettoyé, puis chaque point d'origine reçoit la classe de son point nettoyé (ou du point gardé le plus proche) : les métriques portent toujours sur tous les points d'origine. Mêmes 68 pièces, mêmes graines que sans débruitage.

![Effet du débruitage](figures/debruitage.png)

| Perturbation | Classique | Classique + sor+plan | Utonia | Utonia + sor+plan |
|---|---|---|---|---|
| Aucune | 41,7 | 41,8 | 71,5 | 71,8 |
| Bruit σ = 0,5 cm | 39,8 | 41,2 | 70,1 | 71,5 |
| **Bruit σ = 2 cm** | 23,1 | **33,7** (+10,6) | 16,7 | **45,9** (+29,2) |
| Bruit σ = 5 cm | 7,6 | 12,5 | 2,8 | 3,1 |
| Points aberrants +1 / +5 / +20 % | 37,7 / 32,4 / 27,3 | 41,4 / 38,4 / 32,1 | 63,6 / 59,0 / 43,8 | 71,2 / 63,9 / 52,5 |
| Voxels 2 / 8 / 16 cm | 41,7 / 42,1 / 36,2 | 42,0 / 40,4 / 32,8 | 71,1 / 45,0 / 12,8 | 71,5 / 47,4 / 11,1 |
| Tirage aléatoire 75 / 25 / 5 % | — | — | 71,6 / 71,4 / 59,6 | 71,8 / 69,7 / 58,4 |
| Couleur retirée | — | — | 62,6 | 63,2 |

*mIoU en %. Pour Utonia, toutes les perturbations ont été évaluées : mRR 74,8 → **79,2 %**, mCE 75,4 → **70,6** (référence PointNet++ = 100).*

**Lecture.**
- **Le débruitage ne coûte rien sur le nuage propre** (+0,1 et +0,3 point) : on peut le laisser en permanence.
- **Il rattrape une grande partie de la chute due au bruit de 2 cm**, surtout pour Utonia : 16,7 → 45,9 %. Utonia s'effondrait parce que le bruit déplaçait les points hors des surfaces vues au pré-entraînement ; la projection sur le plan local les y ramène.
- **Les points aberrants** sont mieux tolérés (+4 à +9 points) : sor les retire avant le modèle.
- **Limites.** À σ = 5 cm, le bruit dépasse la taille du voisinage (16 points) et le plan estimé est faux : rien n'est rattrapé. Sur les nuages déjà clairsemés (voxels de 16 cm, 5 % des points), sor retire des points utiles et le débruitage coûte 1 à 3 points. Un réglage adapté à la densité (k ou seuil selon l'espacement moyen) est la suite naturelle.
- **Ce que ça dit.** La fragilité d'Utonia au bruit n'oblige pas à ré-entraîner le modèle : un nettoyage géométrique classique, devant le modèle, en corrige la plus grande part. C'est une piste concrète pour un vrai LiDAR, dont le bruit est de l'ordre du centimètre.

Commandes : la méthode classique localement (`scripts/eval_robustness.py ... --debruitage sor+plan --corruptions gaussian_noise add_outliers voxel_subsample --severities 1 3 5`), Utonia sur Kaggle (`DEBRUITAGE = "sor+plan"` dans le notebook).

### PTv3 dans la comparaison

Robustesse relative et erreur de corruption de PTv3, à côté d'Utonia (même rapport `compare_methods.py`, avec `ptv3_s3dis-couleur.csv`) :

| Perturbation | Utonia RR | PTv3 RR | Utonia CE | PTv3 CE |
|---|---|---|---|---|
| Densité, tirage aléatoire | **94,5** | 84,7 | **64,8** | 83,0 |
| Densité, voxels | **60,1** | 35,0 | **85,6** | 113,9 |
| Bruit gaussien | 41,7 | **53,4** | 100,7 | **90,7** |
| Points aberrants | **77,6** | 62,5 | **67,7** | 86,6 |
| Occlusions | 100,0 | 99,9 | **58,2** | 63,6 |
| **Moyenne (mRR, mCE)** | **74,8** | 67,1 | **75,4** | 87,5 |
| Couleur retirée | **87,5** | 50,8 | **45,8** | 79,6 |

mIoU (%) : bruit σ = 2 cm, PTv3 **32,4** contre 16,7 pour Utonia ; voxels de 8 cm, PTv3 **4,0** contre 45,0 ; couleur retirée, PTv3 35,0 contre 62,6.

**Lecture.**
- **Les deux Transformers ne sont pas fragiles aux mêmes choses.** PTv3 résiste mieux au bruit (32,4 % à σ = 2 cm, le double d'Utonia), mais s'effondre dès que la densité baisse : avec des voxels de 8 cm, il tombe à 4 %. Entraîné sur S3DIS à densité fixe, il n'a jamais vu de nuage clairsemé ; Utonia, pré-entraîné sur des sources variées (y compris des LiDAR d'extérieur, plus clairsemés), le tolère bien mieux.
- **La couleur.** Retirée au test, elle fait chuter PTv3 de 68,9 à 35,0 % : comme PointNet++, il s'appuie fortement sur elle. Le pré-entraînement auto-supervisé d'Utonia (avec masquage de la couleur pendant le pré-entraînement) est ce qui la rend facultative.
- **Par pièce**, PTv3 gagne sur PointNet++ de +18,3 points en moyenne (IC 95 % [16,5 ; 20,2], 67 pièces sur 68), presque autant qu'Utonia (+18,9), et comme Utonia, sa mIoU ne dépend plus du nombre de classes de la pièce (ρ = 0,01).
- **Pour un capteur réel** (bruit, densité variable, couleur parfois absente), Utonia reste le meilleur choix : il domine sur 5 perturbations sur 6, et le débruitage corrige l'essentiel de sa faiblesse au bruit.

### À faire

- PTv3 : passages multiples et augmentations au test pour retrouver la valeur publiée ; PTv3 derrière le débruitage.
- Débruitage adapté à la densité ; débruitage pour PointNet++ et Utonia sans couleur.
- Choix de l'époque d'Utonia sur un critère de robustesse.
- Réévaluer PointNet++ avec matrice de confusion (FWIoU, mF1, κ) ; plusieurs graines (phase 2).
