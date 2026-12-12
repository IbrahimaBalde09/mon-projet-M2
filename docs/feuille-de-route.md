# Feuille de route — du M2 à une thèse

*Version du 9 décembre 2026. À relire chaque lundi et à mettre à jour à chaque point avec l'encadrement.*

## 1. Le cap

**Ce que le projet doit démontrer, en une phrase :**
> Les modèles pré-entraînés de segmentation 3D sont-ils plus robustes que les modèles entraînés de zéro quand le capteur change, et qu'est-ce qui, dans une scène intérieure, les fait échouer ?

**Pourquoi c'est un sujet de thèse.** Les modèles « fondation » 3D (Sonata, Concerto, Utonia) promettent de bonnes caractéristiques quel que soit le capteur, mais ils sont évalués presque uniquement sur des nuages propres. Les bancs de robustesse existants couvrent la classification d'objets (ModelNet-C) et le LiDAR extérieur (Robo3D), pas l'intérieur de façon systématique. Le mémoire pose une première pierre ; la thèse peut prolonger vers l'adaptation au capteur.

**Ce qui fera la différence avec un « bon M2 » :**
1. une question claire et des hypothèses testables, posées *avant* les expériences ;
2. une rigueur statistique : plusieurs graines, intervalles de confiance, tests appariés ;
3. un passage au réel : le LiDAR de l'université, pas seulement S3DIS ;
4. une contribution réutilisable : le banc publié, avec code, configurations et résultats ;
5. un article soumis (atelier ou revue), même court.

## 2. Questions de recherche et hypothèses

| | Question | Hypothèse à tester | Mesure |
|---|---|---|---|
| **Q1** | Le pré-entraînement améliore-t-il la segmentation ? | H1 : pré-entraîné (PTv3, Utonia) > entraîné de zéro (PointNet++) > classique | mIoU sur l'Area 5, IC à 95 % par bootstrap sur les pièces |
| **Q2** | Le pré-entraînement améliore-t-il la robustesse au capteur ? | H2 : un modèle pré-entraîné sur plusieurs capteurs (Utonia) garde une plus grande part de sa mIoU sous perturbation, en particulier sans couleur | robustesse relative par perturbation et niveau, test apparié par pièce |
| **Q3** | Qu'est-ce qui rend une scène difficile ? | H3 : la diversité des classes pèse pour toutes les méthodes, moins pour les modèles pré-entraînés | Spearman mIoU par pièce × facteurs de complexité, comparé entre méthodes |
| **Q4** | Les conclusions tiennent-elles sur un vrai LiDAR ? | H4 : le classement de robustesse sur S3DIS perturbé prédit le classement sur nos scans | concordance des classements (Kendall), scans annotés à la main |

Chaque hypothèse peut être **réfutée** : c'est ce qui la rend scientifique. Un résultat négatif bien mesuré, par exemple « Utonia n'est pas plus robuste au bruit », est publiable.

## 3. Les méthodes comparées

| Famille | Méthode | Statut au 9 décembre |
|---|---|---|
| Sans apprentissage profond | Méthode classique (forêt aléatoire) | ✅ 41,7 % ; robustesse et complexité faites |
| Réseau entraîné de zéro | PointNet++ | ✅ 51,3 % ; robustesse et complexité faites (couleur) |
| Pré-entraîné, supervisé | PTv3, poids officiels Pointcept sur S3DIS (73,6 % annoncés) | fait : 68,9 % dans notre banc (un passage, normales estimées), chargé par torch-pointcloud (voir `resultats.md`) |
| Pré-entraîné, auto-supervisé | **Utonia** (linear probing) | ⏳ en cours sur Kaggle (correctif spconv) |
| Pré-entraîné, auto-supervisé | Sonata, Concerto (même code qu'Utonia) | en option, si le temps le permet |

Chaque méthode est évaluée **avec et sans couleur**.

## 4. Le calendrier

Le principe : **une phase = un livrable vérifiable**. On ne passe à la suite que si le critère de sortie est atteint ; sinon on réduit le périmètre, sans repousser la date.

### Phase 1 — Toutes les méthodes sur S3DIS *(9 décembre → 10 janvier)*
- [x] Utonia avec couleur, puis sans couleur : entraînement, robustesse, complexité (choix de l’époque sur validation)
- [x] PointNet++ sans couleur : entraînement, robustesse, complexité
- [x] PTv3 pré-entraîné : calcul des normales, intégration, évaluation (68,9 % ; diagnostic des poids incompatibles avec le code actuel de Pointcept)
- [ ] Tableau d'ensemble : 4 méthodes × 2 variantes de couleur
- [ ] **Dès maintenant :** demander les accès qui prennent du temps (ScanNet / ScanNet++, scan du LiDAR, GPU de l'université)

**Critère de sortie :** les 4 méthodes ont une mIoU propre et une courbe de robustesse.

### Phase 2 — Rigueur statistique *(11 janvier → 31 janvier)*
- [ ] Toutes les perturbations, aux 5 niveaux, avec **3 graines** (au lieu de 1 graine et 3 niveaux)
- [x] Intervalles de confiance par bootstrap sur les pièces ; tests appariés entre méthodes (`compare_methods.py`)
- [ ] Analyse croisée complexité × perturbation × méthode
- [ ] Figures définitives (style unique, lisibles en noir et blanc)

**Critère de sortie :** chaque affirmation du tableau de résultats est accompagnée de son incertitude.

### Phase 3 — Passage au réel *(1er février → 28 février)*
- [ ] Scans du LiDAR de l'université : acquisition, lecture, analyse (le code est prêt)
- [ ] **Annotation manuelle** de 3 à 5 pièces (CloudCompare), protocole écrit
- [ ] Évaluation des 4 méthodes sur ces pièces ; comparaison avec les prédictions du banc (H4)
- [ ] Si l'accès est obtenu : ScanNet++ (scanner laser), en test de transfert

**Critère de sortie :** une mIoU mesurée sur de vrais scans du LiDAR de l'université.
**Plan B** si le scan n'arrive pas : test de transfert S3DIS → ScanNet++ seul.

### Phase 4 — Contribution *(1er mars → 31 mars)*
Une piste d'amélioration, choisie selon les résultats des phases 1 à 3 :
- **A.** Augmentations « capteur » à l'entraînement (bruit, densité, couleur absente) : la robustesse augmente-t-elle sans perte sur le nuage propre ?
- **B.** Adaptation légère au capteur : ré-entraîner seulement la tête d'Utonia sur quelques pièces annotées du LiDAR.
- **C.** Une métrique de difficulté d'une scène qui prédit l'échec d'un modèle (à partir des facteurs de complexité).
- **D.** *(commencée en décembre)* Débruitage géométrique devant le modèle (sor + projection sur le plan local), sans ré-entraînement : Utonia passe de 16,7 à 45,9 % de mIoU sous un bruit de 2 cm, sans perte sur le nuage propre (voir `resultats.md`). Reste : réglage selon la densité, autres modèles.

**Critère de sortie :** une piste testée, avec un résultat positif ou négatif clairement mesuré.

### Phase 5 — Écrire *(1er avril → 15 mai)*
- [ ] Article de 6 à 8 pages, en anglais, à soumettre (atelier d'une conférence 3D ou vision, ou revue ; dates à vérifier avec l'encadrement)
- [ ] Mémoire : introduction, état de l'art, méthode, résultats, discussion, limites
- [ ] Dépôt public du banc : code, configurations, résultats (sans les données S3DIS, dont la licence interdit la redistribution)

**Critère de sortie :** l'encadrement a relu le mémoire complet au moins une fois.

### Phase 6 — Soutenir et candidater *(16 mai → fin juin)*
- [ ] Soutenance : diaporama, répétitions chronométrées, questions probables
- [ ] Dossier de thèse : projet de thèse de 3 à 5 pages, prolongeant ce travail (adaptation au capteur, modèles fondation 3D en intérieur)

**En parallèle, dès janvier :** repérer les financements et laboratoires (contrats doctoraux, CIFRE), et les calendriers des écoles doctorales. Ces dates sont souvent au printemps : **à vérifier tôt avec l'encadrement**.

## 5. Les règles de rigueur

1. **Une hypothèse avant chaque expérience**, écrite dans le journal de bord.
2. **Rien n'est « meilleur » sans incertitude** : IC à 95 % ou test apparié.
3. **Même protocole pour toutes les méthodes** : mêmes pièces, mêmes graines, mêmes perturbations, mêmes métriques. C'est déjà le rôle du banc.
4. **Tout est reproductible** : chaque chiffre du mémoire vient d'une commande et d'un fichier de résultats versionné.
5. **Les scores publiés ne se comparent pas aux nôtres tels quels** : protocoles différents (TTA, normales, durée d'entraînement). On le dit explicitement.
6. **On garde les échecs** : une piste abandonnée, avec sa raison, va dans le mémoire (section limites ou annexes).

## 6. Le budget GPU (Kaggle, environ 30 h par semaine)

| Tâche | Coût estimé |
|---|---|
| Utonia, une variante (tête linéaire) | 1 à 3 h |
| PointNet++, une variante | 3 à 4 h |
| Évaluation d'un modèle, 19 conditions et 1 graine | 1 à 2 h |
| Évaluation complète, 31 conditions et 3 graines | environ 3 fois plus |

Les phases 1 et 2 tiennent en 3 à 4 semaines de quota. Le GPU de l'université, s'il est obtenu, permettrait le *fine-tuning* complet (au-delà de la tête linéaire), qui est une piste de thèse.

## 7. Les risques

| Risque | Probabilité | Parade |
|---|---|---|
| Une installation échoue sur Kaggle (spconv, Pointcept) | moyenne | corriger depuis le journal ; utiliser les tailles « small » ou « tiny » d'Utonia |
| Le scan du LiDAR n'arrive pas à temps | moyenne | plan B : ScanNet++ ; demander le scan **cette semaine** |
| Accès à ScanNet ou ScanNet++ refusé ou lent | faible | rester sur S3DIS perturbé + nos scans |
| Pas de normales pour PTv3 | certaine | les estimer à partir des voisins, et le signaler comme limite (vérifié : les normales du maillage ne changent presque rien, 20,7 % contre 19,7 % lors du diagnostic) |
| Le quota GPU ne suffit pas | moyenne | 1 graine pour les essais, 3 graines pour les résultats finaux seulement |
| Le temps manque pour la phase 4 | moyenne | réduire à une seule piste, ne jamais repousser la phase 5 |

## 8. Le rythme de travail

- **Chaque lundi :** relire cette feuille de route, choisir les 3 tâches de la semaine.
- **Chaque jour :** une ligne dans le journal de bord (ce que j'ai fait, ce que j'ai appris, ce qui bloque).
- **Toutes les deux semaines :** point avec l'encadrement, avec un diaporama court ou un rapport d'avancement.
- **Chaque étape de code :** une branche, une PR, des tests. C'est déjà la pratique du dépôt.

## 9. Les décisions déjà prises

| Date | Décision | Par |
|---|---|---|
| 9 décembre 2026 | Méthodes prioritaires : PointNet++ et Utonia | l'encadrante |
| 9 décembre 2026 | Privilégier des méthodes pré-entraînées | le professeur |
| | Méthode classique gardée comme référence sans GPU | |
