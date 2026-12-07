# Résultats

Tous les résultats portent sur **S3DIS, Area 5** (68 pièces, 78,6 millions de points annotés). L'entraînement se fait sur les Areas 1, 2, 3, 4 et 6. Les métriques sont calculées sur une matrice de confusion accumulée sur toute l'Area 5 (`segbench.metrics`).

## Tableau d'ensemble

| Méthode | Famille | OA | mAcc | mIoU | Matériel |
|---|---|---|---|---|---|
| Classique (forêt aléatoire) | caractéristiques géométriques | 77,0 | 54,0 | **41,7** | CPU, 10 min d'entraînement |
| Classique sans couleur | caractéristiques géométriques | 74,9 | 54,9 | 40,0 | CPU |
| PointNet++ | MLP sur points | à venir | | | GPU (Kaggle) |
| SpUNet | convolutions creuses | à venir | | | GPU |
| Point Transformer V2 | attention locale | à venir | | | GPU |
| Point Transformer V3 | attention sérialisée | à venir | | | GPU |

Pour situer : PointNet (2017) publie 41,1 % de mIoU sur l'Area 5, PointNet++ autour de 53 %, Point Transformer V2 71,6 % et V3 73,4 %.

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
