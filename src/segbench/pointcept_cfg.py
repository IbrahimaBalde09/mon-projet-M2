"""Configurations Pointcept pour le banc : mêmes données, mêmes entrées pour tous les modèles.

On part des configurations officielles de Pointcept pour S3DIS (hyperparamètres
publiés, pour pouvoir vérifier qu'on retrouve les scores des articles) et on ne
change que ce qui doit être commun à toutes les méthodes du banc :

    - les entrées : (x, y, z, r, g, b) avec couleur, (x, y, z) sans couleur,
      comme notre PointNet++. Pas de normales : un LiDAR ne les fournit pas et
      nos scènes perturbées non plus ;
    - sans couleur : suppression des augmentations de couleur ;
    - le dossier des données, la taille de lot, le nombre d'époques et de
      processus de chargement ;
    - PTv3 sans FlashAttention si la bibliothèque n'est pas installable.

Ce module ne dépend pas de Pointcept : il lit les fichiers de configuration
(du Python composé de dict) et écrit une configuration dérivée qui hérite de
l'officielle par ``_base_``. Pointcept fusionne les dictionnaires et remplace
les listes : on réécrit donc ``model`` et ``data`` en entier.
"""

import copy
import pprint
from pathlib import Path

# nom court -> configuration officielle de Pointcept (configs/s3dis/)
MODELS = {
    "spunet": "semseg-spunet-v1m1-0-base",   # convolutions creuses (équivalent MinkUNet)
    "ptv2": "semseg-pt-v2m2-0-base",          # Point Transformer V2
    "ptv3": "semseg-pt-v3m1-0-base",          # Point Transformer V3
}

COLOR_TRANSFORMS = {"ChromaticAutoContrast", "ChromaticTranslation", "ChromaticJitter",
                    "HueSaturationTranslation", "RandomColorDrop", "RandomColorGrayScale",
                    "NormalizeColor"}


def feat_keys(use_color):
    return ("coord", "color") if use_color else ("coord",)


def load_config_file(path):
    """Lit un fichier de configuration Pointcept (sans Pointcept) : ses variables globales."""
    namespace = {}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return {k: v for k, v in namespace.items() if not k.startswith("__")}


def _walk(node, use_color):
    """Parcourt la configuration : adapte les Collect, retire les augmentations de couleur."""
    if isinstance(node, dict):
        out = {k: _walk(v, use_color) for k, v in node.items()}
        if out.get("type") == "Collect" and "feat_keys" in out:
            out["feat_keys"] = feat_keys(use_color)
        return out
    if isinstance(node, (list, tuple)):
        items = [_walk(v, use_color) for v in node
                 if use_color or not (isinstance(v, dict) and v.get("type") in COLOR_TRANSFORMS)]
        return type(node)(items)
    return node


def adapt(cfg, use_color=True, data_root="data/s3dis", batch_size=None, epoch=None, flash=True,
          num_worker=None):
    """Renvoie (model, data, réglages) adaptés au banc à partir d'une config officielle."""
    model = _walk(copy.deepcopy(cfg["model"]), use_color)
    data = _walk(copy.deepcopy(cfg["data"]), use_color)
    backbone = model["backbone"]
    backbone["in_channels"] = 3 * len(feat_keys(use_color))
    if not flash and "enable_flash" in backbone:
        # recommandation de Pointcept sans FlashAttention : patchs plus petits, calculs en float32
        backbone.update(enable_flash=False, upcast_attention=True, upcast_softmax=True)
        for key in ("enc_patch_size", "dec_patch_size"):
            backbone[key] = tuple(min(p, 128) for p in backbone[key])
    for split in ("train", "val", "test"):
        data[split]["data_root"] = data_root

    settings = {"enable_wandb": False}   # pas de compte Weights & Biases nécessaire
    if batch_size is not None:
        settings["batch_size"] = batch_size
    if num_worker is not None:
        settings["num_worker"] = num_worker
    if epoch is not None:
        settings["epoch"] = epoch
        # même nombre d'époques entre deux évaluations que l'officiel (3000 / 100 = 30 sur S3DIS)
        official_epoch, official_eval = cfg.get("epoch", 3000), cfg.get("eval_epoch", 100)
        settings["eval_epoch"] = max(1, min(epoch, round(epoch * official_eval / official_epoch)))
    return model, data, settings


def render(base, model, data, settings, comment=""):
    """Texte d'une configuration Pointcept qui hérite de ``base`` et remplace model et data."""
    lines = [f'"""{comment}"""', "", f"_base_ = [{base!r}]", ""]
    for key, value in settings.items():
        lines.append(f"{key} = {value!r}")
    lines += ["", f"model = {pprint.pformat(model, width=100, sort_dicts=False)}", "",
              f"data = {pprint.pformat(data, width=100, sort_dicts=False)}", ""]
    return "\n".join(lines)


def config_name(model, use_color):
    return f"semseg-{model}-{'couleur' if use_color else 'sans-couleur'}"


def write_configs(pointcept_dir, out_subdir="segbench", models=MODELS, colors=(True, False), **adapt_kwargs):
    """Écrit les configurations dérivées dans ``<Pointcept>/configs/<out_subdir>/``.

    Renvoie la liste des fichiers écrits.
    """
    pointcept_dir = Path(pointcept_dir)
    out_dir = pointcept_dir / "configs" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for short in models:
        official = MODELS[short]
        cfg = load_config_file(pointcept_dir / "configs" / "s3dis" / f"{official}.py")
        for use_color in colors:
            model, data, settings = adapt(cfg, use_color=use_color, **adapt_kwargs)
            text = render(f"../s3dis/{official}.py", model, data, settings,
                          comment=f"{official} adapté au banc segbench "
                                  f"({'avec' if use_color else 'sans'} couleur, généré par pointcept_configs.py)")
            path = out_dir / f"{config_name(short, use_color)}.py"
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written
