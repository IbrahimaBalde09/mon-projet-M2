# Résultats

Tous les résultats portent sur **S3DIS, Area 5** (68 pièces, 78,6 millions de points annotés). L'entraînement se fait sur les Areas 1, 2, 3, 4 et 6. Les métriques sont calculées sur une matrice de confusion accumulée sur toute l'Area 5 (`segbench.metrics`).

## Tableau d'ensemble

| Méthode | Famille | OA | mAcc | mIoU | Matériel |
|---|---|---|---|---|---|
| Classique (forêt aléatoire) | caractéristiques géométriques | 77,0 | 54,0 | **41,7** | CPU, 10 min d'entraînement |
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

## Robustesse

En cours : banc de robustesse de la méthode classique (6 perturbations, niveaux 1, 3 et 5).
