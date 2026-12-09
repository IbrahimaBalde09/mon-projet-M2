"""Choix du modèle à évaluer : méthode classique, PointNet++, Utonia ou un modèle Pointcept.

Les scripts d'évaluation (robustesse, complexité) appellent ``build_predictor`` :
un fichier .joblib est la méthode classique (train_classique.py) ; avec
``config``, c'est un modèle Pointcept (configuration + model_best.pth) ; un
best.pth de train_utonia.py est reconnu à son contenu (Utonia) ; le mot
ptv3_s3dis désigne les poids officiels de PTv3 sur S3DIS ; sinon c'est un
checkpoint de train_pointnet2.py.
"""


def add_model_args(parser):
    """Options communes des scripts d'évaluation pour désigner le modèle."""
    parser.add_argument("--checkpoint", required=True,
                        help="model.joblib (classique), best.pth (PointNet++ ou Utonia), model_best.pth (Pointcept) "
                             "ou ptv3_s3dis (poids officiels de PTv3 sur S3DIS)")
    parser.add_argument("--config", default=None,
                        help="configuration Pointcept du modèle (absent : PointNet++)")
    parser.add_argument("--tta", action="store_true",
                        help="Pointcept : augmentations de test officielles (10 fois plus lent)")
    parser.add_argument("--num-point", type=int, default=4096, help="PointNet++ : points par bloc")
    parser.add_argument("--block-size", type=float, default=1.0, help="PointNet++ : côté des blocs (m)")
    parser.add_argument("--stride", type=float, default=0.5, help="PointNet++ : pas de la grille glissante (m)")
    parser.add_argument("--batch-size", type=int, default=16, help="PointNet++ : blocs par lot")


def build_predictor(args, num_classes, device):
    if str(args.checkpoint).endswith(".joblib"):   # méthode classique (train_classique.py), sur CPU
        from segbench.models.classique import ClassicSegmenter

        return ClassicSegmenter.load(args.checkpoint).predict_scene
    if str(args.checkpoint) == "ptv3_s3dis":    # poids officiels de Pointcept, sans fichier local
        from segbench.models.ptv3_s3dis import ptv3_s3dis_predictor

        return ptv3_s3dis_predictor(device)
    if args.config:
        from segbench.pointcept_bridge import pointcept_predictor

        return pointcept_predictor(args.config, args.checkpoint, device, tta=args.tta)

    from segbench.models.utonia import is_utonia_checkpoint, utonia_predictor

    if is_utonia_checkpoint(args.checkpoint):   # tête linéaire de train_utonia.py
        return utonia_predictor(args.checkpoint, device)

    from segbench.models.pointnet2 import pointnet2_predictor

    return pointnet2_predictor(args.checkpoint, num_classes, device, num_point=args.num_point,
                               block_size=args.block_size, stride=args.stride, batch_size=args.batch_size)
