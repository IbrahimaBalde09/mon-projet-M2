from segbench.pointcept_cfg import adapt, config_name, load_config_file, write_configs

# Extrait fidèle de la structure des configurations officielles S3DIS de Pointcept
OFFICIAL = '''
_base_ = ["../_base_/default_runtime.py"]
batch_size = 12
epoch = 3000
model = dict(
    type="DefaultSegmentorV2",
    num_classes=13,
    backbone=dict(type="PT-v3m1", in_channels=6, enable_flash=True, upcast_attention=False,
                  upcast_softmax=False, enc_patch_size=(1024, 1024), dec_patch_size=(1024,)),
    criteria=[dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1)],
)
data = dict(
    num_classes=13,
    train=dict(type="S3DISDataset", data_root="data/s3dis", transform=[
        dict(type="CenterShift", apply_z=True),
        dict(type="ChromaticJitter", p=0.95, std=0.05),
        dict(type="NormalizeColor"),
        dict(type="Collect", keys=("coord", "grid_coord", "segment"), feat_keys=("color", "normal")),
    ]),
    val=dict(type="S3DISDataset", data_root="data/s3dis", transform=[
        dict(type="NormalizeColor"),
        dict(type="Collect", keys=("coord",), feat_keys=("color", "normal")),
    ]),
    test=dict(type="S3DISDataset", data_root="data/s3dis",
              transform=[dict(type="CenterShift", apply_z=True), dict(type="NormalizeColor")],
              test_cfg=dict(post_transform=[dict(type="Collect", keys=("coord", "index"),
                                                 feat_keys=("color", "normal"))],
                            aug_transform=[[dict(type="RandomScale", scale=[1, 1])]])),
)
'''


def official(tmp_path):
    path = tmp_path / "base.py"
    path.write_text(OFFICIAL, encoding="utf-8")
    return load_config_file(path)


def collects(data):
    return [data["train"]["transform"][-1], data["val"]["transform"][-1],
            data["test"]["test_cfg"]["post_transform"][0]]


def test_avec_couleur_sans_normales(tmp_path):
    cfg = official(tmp_path)
    model, data, settings = adapt(cfg, use_color=True, data_root="/donnees/s3dis")
    assert model["backbone"]["in_channels"] == 6
    assert all(c["feat_keys"] == ("coord", "color") for c in collects(data))
    assert any(t["type"] == "ChromaticJitter" for t in data["train"]["transform"])
    assert {data[s]["data_root"] for s in ("train", "val", "test")} == {"/donnees/s3dis"}
    assert settings == {"enable_wandb": False}
    assert cfg["model"]["backbone"]["in_channels"] == 6 and cfg["data"]["train"]["data_root"] == "data/s3dis"


def test_sans_couleur(tmp_path):
    model, data, _ = adapt(official(tmp_path), use_color=False)
    assert model["backbone"]["in_channels"] == 3
    assert all(c["feat_keys"] == ("coord",) for c in collects(data))
    types = [t["type"] for s in ("train", "val", "test") for t in data[s]["transform"]]
    assert not {"ChromaticJitter", "NormalizeColor"} & set(types)
    assert "CenterShift" in types
    assert data["test"]["test_cfg"]["aug_transform"] == [[{"type": "RandomScale", "scale": [1, 1]}]]


def test_sans_flash_lot_et_epoques(tmp_path):
    model, _, settings = adapt(official(tmp_path), flash=False, batch_size=4, epoch=300, num_worker=4)
    b = model["backbone"]
    assert (b["enable_flash"], b["upcast_attention"], b["upcast_softmax"]) == (False, True, True)
    assert b["enc_patch_size"] == (128, 128) and b["dec_patch_size"] == (128,)
    assert settings == {"enable_wandb": False, "batch_size": 4, "num_worker": 4,
                        "epoch": 300, "eval_epoch": 10}


def test_fichiers_generes_relisibles(tmp_path):
    (tmp_path / "configs" / "s3dis").mkdir(parents=True)
    (tmp_path / "configs" / "s3dis" / "semseg-pt-v3m1-0-base.py").write_text(OFFICIAL, encoding="utf-8")
    paths = write_configs(tmp_path, models=["ptv3"], epoch=10)
    assert [p.name for p in paths] == ["semseg-ptv3-couleur.py", "semseg-ptv3-sans-couleur.py"]
    assert config_name("ptv3", False) == "semseg-ptv3-sans-couleur"
    derived = load_config_file(paths[1])
    assert derived["_base_"] == ["../s3dis/semseg-pt-v3m1-0-base.py"]
    assert derived["epoch"] == 10 and derived["eval_epoch"] == 1 and derived["enable_wandb"] is False
    assert derived["model"]["backbone"]["in_channels"] == 3
    assert derived["data"]["train"]["transform"][-1]["feat_keys"] == ("coord",)
