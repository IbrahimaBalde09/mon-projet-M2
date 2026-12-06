# Le jeu de données S3DIS : chiffres pour le mémoire

Statistiques calculées sur la version alignée de S3DIS (`Stanford3dDataset_v1.2_Aligned_Version`), préparée avec `prepare_s3dis.py`. Pour les recalculer :

```bash
python scripts/s3dis_stats.py --data data/processed/s3dis --out outputs/s3dis_stats.csv --plot docs/figures/s3dis_classes.png
```

## Vue d'ensemble

- **6 zones** (Area 1 à 6) : des étages de 3 bâtiments universitaires, numérisés avec un scanner Matterport (couleur RGB).
- **272 pièces**, **273,6 millions de points**, 13 classes sémantiques.
- Protocole standard : **entraînement sur les Areas 1, 2, 3, 4, 6** (204 pièces), **test sur l'Area 5** (68 pièces). L'Area 5 est un bâtiment différent des autres zones, ce qui teste la généralisation.

| Zone | Area 1 | Area 2 | Area 3 | Area 4 | Area 5 | Area 6 |
|---|---|---|---|---|---|---|
| Pièces | 44 | 40 | 23 | 49 | **68** | 48 |

**Types de pièces** : 156 bureaux, 61 couloirs, 19 locaux de rangement, 11 salles de conférence, 11 WC, et quelques espaces plus rares (cafétérias, salons, halls, salles de reprographie, 2 amphithéâtres, 1 open space).

## Répartition des classes

![Répartition des points par classe](figures/s3dis_classes.png)

| Classe | Tout le jeu | Area 5 (test) |
|---|---|---|
| wall | 27,8 % | 29,2 % |
| ceiling | 19,3 % | 19,6 % |
| floor | 16,5 % | 16,5 % |
| clutter | 10,5 % | 8,9 % |
| bookcase | 6,3 % | 10,3 % |
| door | 4,8 % | 3,0 % |
| chair | 3,4 % | 1,9 % |
| table | 3,4 % | 3,8 % |
| window | 2,5 % | 3,5 % |
| column | 2,0 % | 1,8 % |
| beam | 1,7 % | < 0,01 % |
| board | 1,2 % | 1,2 % |
| sofa | 0,4 % | 0,3 % |

**À retenir pour l'analyse :**

1. **Un fort déséquilibre.** Murs, plafonds et sols font **63,6 %** des points. Les classes d'objets (chaise, table, canapé, tableau) en font chacune moins de 4 %. C'est pourquoi on rapporte la **mIoU**, qui donne le même poids à chaque classe, et pas seulement la précision globale (OA), dominée par les grandes surfaces. C'est aussi la raison des poids de classe à l'entraînement de PointNet++.
2. **La classe beam (poutre) est quasi absente de l'Area 5** : 22 424 points, moins de 0,01 %, contre 1,7 % dans le reste du jeu. Son IoU sur l'Area 5 sera proche de 0 pour toutes les méthodes. C'est un phénomène connu de S3DIS, qui tire la mIoU vers le bas, et non un défaut d'un modèle en particulier.
3. **Sofa** (0,3 %) et **board** (1,2 %) sont les autres classes rares. Ce sont les plus fragiles et, probablement, les plus sensibles aux perturbations. À vérifier avec le banc.

## Complexité des pièces

| Indicateur | Tout le jeu : min / médiane / max | Area 5 : min / médiane / max |
|---|---|---|
| Points par pièce | 86 k / 795 k / 9,3 M | 176 k / 877 k / 4,5 M |
| Surface au sol (m²) | 1,9 / 17,2 / 294,5 | 3,4 / 19,8 / 127,6 |
| Nombre d'objets (hors murs, sol, plafond…) | 0 / 24 / 337 | 2 / 24 / 80 |
| Entropie des classes (bits) | 1,4 / 2,7 / 3,4 | 1,6 / 2,7 / 3,2 |
| Points par m² au sol | 19,5 k / 45,9 k / 75,9 k | 19,5 k / 44,2 k / 54,5 k |

| Type de pièce | Pièces | Points (moyenne) | Surface (m²) | Objets | Classes | Entropie |
|---|---|---|---|---|---|---|
| office | 156 | 873 k | 19,3 | 29,2 | 10,4 | 2,92 |
| hallway | 61 | 1,23 M | 36,5 | 16,0 | 5,8 | 2,10 |
| storage | 19 | 346 k | 8,3 | 9,1 | 6,4 | 2,18 |
| conferenceRoom | 11 | 1,42 M | 34,0 | 34,8 | 10,3 | 2,89 |
| WC | 11 | 703 k | 17,4 | 16,5 | 5,3 | 2,01 |

**À retenir :** l'Area 5 couvre une large gamme de complexité, de 2 à 80 objets par pièce. Avec ses 68 pièces, elle suffit pour l'analyse de corrélation de `eval_complexity.py`. Les bureaux et les salles de conférence sont les pièces les plus riches (environ 10 classes, entropie proche de 2,9 bits). Les couloirs et les WC sont les plus simples, dominés par les murs, le sol et le plafond.

## Note technique : un fichier corrompu

Le fichier `Area_5/hallway_6/Annotations/ceiling_1.txt` contient un octet nul à la ligne 180 389, entre deux valeurs de couleur (`185\x00187`). `read_points` répare ce genre de ligne : il remplace le caractère parasite par un espace ou le supprime, et garde la version qui donne bien 6 valeurs. Les autres outils corrigent le même fichier à la main. À mentionner en une phrase dans la partie « préparation des données ».
