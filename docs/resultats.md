# Résultats

Tous les résultats portent sur **S3DIS, Area 5** (68 pièces, 78,6 millions de points annotés). L'entraînement se fait sur les Areas 1, 2, 3, 4 et 6. Les métriques sont calculées sur une matrice de confusion accumulée sur toute l'Area 5 (`segbench.metrics`).

## Tableau d'ensemble

| Méthode | Famille | OA | mAcc | mIoU | mRR | mCE | Matériel |
|---|---|---|---|---|---|---|---|
| Classique (forêt aléatoire) | caractéristiques géométriques | 77,0 | 54,0 | 41,7 | **86,0** | 107,6 | CPU, 10 min d'entraînement |
| Classique sans couleur | caractéristiques géométriques | 74,9 | 54,9 | 40,0 | | | CPU |
| PointNet++ | MLP sur points, appris de zéro | 82,5 | 60,5 | 51,3 | 77,5 | 100 (réf.) | GPU T4, 3 h 17 |
| **Utonia** | Transformer pré-entraîné (auto-supervisé), figé + tête linéaire | **91,2** | **81,6** | **73,3** | 78,8 | **68,3** | GPU T4, 24 min |
| Utonia sans couleur | idem, entraîné sans couleur | 88,9 | 78,5 | 67,5 | 71,3 | 84,3 | GPU T4, 1 h 52 avec l'évaluation |
| PointNet++ sans couleur | idem, entraîné sans couleur | 79,0 | 62,1 | 48,1 | 77,0 | 104,7 | GPU T4, 7 h 44 avec l'évaluation |
| PTv3 pré-entraîné sur S3DIS | Transformer supervisé (poids officiels) | en cours (PR #25) | | | | | GPU |

*En %. mRR : taux de résilience moyen (mIoU perturbée ÷ mIoU propre), sur les 5 perturbations géométriques. mCE : erreur de corruption moyenne relative à PointNet++ (100 %) ; moins de 100 % = moins d'erreurs que PointNet++ sous perturbation. Définitions dans `segbench/metrics.py` et `segbench/robustness.py`.*

Autres métriques (FWIoU / mPrec / mF1 / κ) : Utonia 84,8 / 81,3 / 81,1 / 89,3 ; Utonia sans couleur 81,3 / 77,1 / 77,1 / 86,6 ; PointNet++ sans couleur 69,1 / 59,8 / 60,1 / 74,8. Pour la méthode classique et PointNet++ avec couleur, elles demandent la matrice de confusion, qui n'était pas encore enregistrée : elles seront ajoutées à la réévaluation (en cours pour la méthode classique).

Pour situer : PointNet (2017) publie 41,1 % de mIoU sur l'Area 5, PointNet++ autour de 53 %, Point Transformer V2 71,6 % et V3 73,4 %. **Utonia, encodeur figé et une seule couche linéaire entraînée, atteint le niveau de PTv3 entraîné entièrement sur S3DIS.**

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

Utonia (Pointcept, 2026) est un encodeur Point Transformer V3 pré-entraîné **sans étiquettes** sur un grand ensemble de nuages de points variés. On le garde **figé** : seule une couche linéaire (BatchNorm + Linear, 1 386 → 13) est entraînée sur ses caractéristiques (« linear probing », `scripts/train_utonia.py`). Réglages : échelle 0,5 (recommandée pour l'intérieur), 8 000 points tirés par pièce d'entraînement, 30 époques. Durée totale sur Kaggle : 24 minutes.

**OA 91,2, mAcc 81,6, mIoU 73,3** (73,4 dans le script d'entraînement ; écart négligeable entre les deux passes d'évaluation).

| Classe | Classique | PointNet++ | Utonia |
|---|---|---|---|
| ceiling | 88,0 | 88,5 | **93,4** |
| floor | 96,9 | 97,3 | **97,5** |
| wall | 70,2 | 75,3 | **85,9** |
| beam | 0,0 | 0,0 | 0,7 |
| column | 20,6 | 1,3 | **45,5** |
| window | 27,1 | 54,7 | **70,1** |
| door | 22,4 | 22,6 | **85,7** |
| table | 56,7 | 68,5 | **81,5** |
| chair | 48,9 | 74,7 | **91,1** |
| sofa | 12,7 | 29,5 | **79,9** |
| bookcase | 46,6 | 58,3 | **78,1** |
| board | 21,7 | 53,4 | **83,4** |
| clutter | 30,6 | 42,9 | **60,5** |

![IoU par classe](figures/comparaison_iou_par_classe.png)

**Lecture.**
- Utonia est le meilleur sur **toutes** les classes. Les plus gros gains sont sur les classes que le contexte local ne suffit pas à reconnaître : porte (+63 points sur PointNet++), canapé (+50), colonne (+44), tableau (+30).
- Un pré-entraînement auto-supervisé à grande échelle rend les caractéristiques presque **linéairement séparables** : une seule couche suffit pour dépasser PointNet++ de 22 points.
- **Réserve de protocole.** Ce premier entraînement a choisi la meilleure époque d'après un échantillon de pièces de l'Area 5, donc du test. La tête retenue est celle de l'**époque 1** : la mIoU de cet échantillon baisse ensuite (74,2 % à l'époque 1, entre 72,0 et 72,6 % de l'époque 7 à 30), signe que la tête se spécialise sur les Areas d'entraînement. L'avantage tiré du test est donc de l'ordre de 1 à 2 points au plus. Le chiffre définitif viendra d'un ré-entraînement qui choisit l'époque sur des pièces de validation (en cours sur Kaggle). Indice rassurant : avec ce protocole, la version sans couleur a aussi retenu l'époque 1 (mIoU de validation 74,8 %, puis entre 73,2 et 74,5 %). La tête linéaire atteint son meilleur niveau dès la première passe : l'époque 1 n'était donc pas un choix dicté par le test.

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

## Comparaison des trois méthodes

Rapport complet produit par :

```
python scripts/compare_methods.py \
    --robustness outputs/robustesse/classique.csv outputs/kaggle/evaluation/robustesse/pointnet2-couleur.csv \
                 outputs/kaggle/evaluation/robustesse/utonia-couleur.csv \
    --complexity outputs/complexite/classique.csv outputs/kaggle/evaluation/complexite/pointnet2-couleur.csv \
                 outputs/kaggle/evaluation/complexite/utonia-couleur.csv \
    --reference pointnet2-couleur --out outputs/comparaison
```

### Robustesse

![Robustesse des trois méthodes](figures/comparaison_robustesse.png)

| Perturbation | Classique | PointNet++ | Utonia |
|---|---|---|---|
| Densité, tirage aléatoire | **100,6** | 97,2 | 98,2 |
| Densité, voxels | **95,8** | 65,1 | 67,0 |
| Bruit gaussien | 56,3 | **59,1** | 45,2 |
| Points aberrants | 77,8 | 66,8 | **84,0** |
| Occlusions | 99,5 | 99,4 | **99,8** |
| **mRR** (moyenne géométrique) | **86,0** | 77,5 | 78,8 |
| Couleur retirée au test | 85,5 | 35,8 | **91,6** |

*Robustesse relative en % (mIoU perturbée ÷ mIoU propre, niveaux 1, 3 et 5).*

Erreur de corruption, relative à PointNet++ (CE ; moins de 100 % = moins d'erreurs que PointNet++) :

| Perturbation | Classique | Utonia |
|---|---|---|
| Densité, tirage aléatoire | 115,8 | **55,8** |
| Densité, voxels | 90,1 | **76,4** |
| Bruit gaussien | 109,8 | **96,0** |
| Points aberrants | 102,7 | **58,5** |
| Occlusions | 119,4 | **54,7** |
| **mCE** | 107,6 | **68,3** |
| Couleur retirée | 78,7 | **40,2** |

**Lecture.**
- **En valeur absolue, Utonia domine** presque partout : son mCE (68 %) dit qu'il fait 32 % d'erreurs de moins que PointNet++ sous perturbation. Avec 20 % de points aberrants, il garde encore 50,7 % de mIoU, presque autant que PointNet++ sans aucune perturbation.
- **La couleur.** Retirer la couleur au test fait chuter PointNet++ de 51,3 à 18,3 %, mais Utonia seulement de 73,3 à 67,1 %. Le pré-entraînement a appris une géométrie qui se suffit presque à elle-même. C'est un argument fort pour les LiDAR sans couleur (hypothèse H2 de la [feuille de route](feuille-de-route.md)).
- **Le point faible d'Utonia est le bruit fort et la très basse densité.** Avec σ = 2 cm, il tombe à 23,5 % (comme les deux autres) ; avec σ = 5 cm, à 3,5 %, le plus bas des trois. Avec des voxels de 16 cm, 17,0 %. Les réseaux décrochent quand la perturbation atteint l'échelle de leur grille d'entrée (2 cm pour Utonia à l'échelle 0,5, voxels de 5 cm pour la méthode classique, qui résiste mieux à la décimation). C'est une **hypothèse à tester** : refaire l'évaluation avec une grille plus grossière, ou avec un débruitage préalable.
- **La robustesse relative (mRR) ne suffit pas pour classer les méthodes** : la méthode classique a le meilleur mRR parce qu'elle part de bas et a peu à perdre. Il faut lire mRR et mCE ensemble, comme le font ModelNet-C et Robo3D.

### Complexité et comparaison par pièce

![Corrélations avec la complexité](figures/comparaison_complexite.png)

| Facteur (ρ de Spearman avec la mIoU par pièce) | Classique | PointNet++ | Utonia |
|---|---|---|---|
| nombre d'objets | −0,36 * | −0,29 * | −0,38 * |
| nombre de classes | −0,48 * | −0,32 * | −0,21 |
| entropie des classes | −0,41 * | −0,23 | −0,21 |
| surface | −0,35 * | −0,20 | −0,33 * |

*\* : p < 0,05 (test de permutation).*

Pièce par pièce, **Utonia bat la méthode classique dans les 68 pièces** (gain moyen +28,0 points, test du signe p < 0,001), et PointNet++ la bat dans 57 pièces sur 68 (+7,4 points). Le gain d'Utonia est d'autant plus grand que la pièce contient de classes différentes (ρ = +0,42, p < 0,001) : **le pré-entraînement aide surtout dans les scènes variées**, celles où la méthode classique souffrait le plus. Le nombre d'objets reste en revanche un facteur de difficulté pour les trois méthodes (ρ ≈ −0,3 à −0,4).

![Gain d'Utonia par pièce](figures/apparie_utonia.png)

### Sans couleur : PointNet++ et Utonia entraînés sans couleur

Pour un LiDAR qui ne capte pas la couleur, chaque méthode a aussi été entraînée et testée sur les seules coordonnées.

![Robustesse des cinq variantes](figures/comparaison_robustesse_couleur.png)

| Méthode | mIoU avec couleur | mIoU sans couleur (entraîné sans) | mIoU couleur retirée au test | Écart dû à la couleur |
|---|---|---|---|---|
| Classique | 41,7 | 40,0 | 35,7 | −1,7 |
| PointNet++ | 51,3 | 48,1 | 18,3 | −3,2 |
| Utonia | 73,3 | **67,5** | **67,1** | −5,8 |

Gain moyen par pièce sur PointNet++ avec couleur (IC 95 % par bootstrap) : Utonia sans couleur **+15,5 [13,3 ; 17,7]**, gagnant dans 67 pièces sur 68 ; PointNet++ sans couleur −0,3 [−1,5 ; 1,0], non significatif.

**Lecture.**
- **Sans couleur, Utonia reste de loin le meilleur** : 67,5 % de mIoU, 19 points de plus que PointNet++ sans couleur et 27 de plus que la méthode classique sans couleur. L'hypothèse H1 tient aussi sans couleur.
- **Utonia n'a pas besoin d'être ré-entraîné sans couleur** : le modèle prévu pour la couleur, testé sans couleur, fait presque aussi bien (67,1 contre 67,5). PointNet++, lui, doit l'être (18,3 contre 48,1). Pour la suite (LiDAR réel), un seul modèle Utonia suffit.
- **La couleur coûte plus cher à Utonia** (−5,8 points) qu'aux autres. Elle sert surtout pour le tableau (83,4 → 48,9), la porte (85,7 → 69,8) et le mur : des objets plats posés sur un mur, que la géométrie seule distingue mal. La fenêtre, au contraire, ne perd rien.
- **Sans couleur, le bruit devient critique pour Utonia** : σ = 2 cm le fait tomber à 5,1 % (contre 23,5 % avec couleur), et des voxels de 8 cm à 30,6 % (contre 57,5 %). Avec couleur, la couleur, intacte, compensait une partie de la géométrie abîmée ; sans elle, rien ne compense. Pour un LiDAR réel, plus bruité que les scans de S3DIS, c'est le risque principal : un **débruitage** ou un **sous-échantillonnage** adapté avant Utonia est à tester (piste de contribution).
- **PointNet++ sans couleur est le plus stable** face aux points aberrants (73,3 % de robustesse relative contre 66,8 % avec couleur), mais son mCE (104,7) reste au niveau de PointNet++ avec couleur.

### À faire

- Utonia avec couleur, choix de l'époque sur validation (en cours sur Kaggle).
- PTv3 pré-entraîné (PR #25).
- Utonia derrière un débruitage ou un sous-échantillonnage, pour réduire sa sensibilité au bruit.
- Réévaluer la méthode classique et PointNet++ avec matrice de confusion (FWIoU, mF1, κ) ; plusieurs graines pour les intervalles de confiance (phase 2).
