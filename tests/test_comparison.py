import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from segbench.comparison import (
    clean_metrics, fmt, fmt_p, paired_rooms, paired_summary, parse_named, read_csv, robustness_summary,
    sign_test_p,
)

ROOT = Path(__file__).resolve().parents[1]


def test_sign_test_p():
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)
    assert sign_test_p(0, 5) == pytest.approx(2 / 32)
    assert sign_test_p(3, 3) == 1.0
    assert np.isnan(sign_test_p(0, 0))
    # 9 sur 10 : P(X <= 1) = 11 / 1024, bilatéral
    assert sign_test_p(9, 1) == pytest.approx(22 / 1024)


def test_fmt():
    assert fmt(0.4174) == "41,7"
    assert fmt(-0.48, 2, 1) == "−0,48"
    assert fmt(None) == "–"
    assert fmt(float("nan")) == "–"
    assert fmt_p(0.0001) == "< 0,001"
    assert fmt_p(0.0421) == "0,042"


def test_parse_named():
    assert parse_named(["a=x/m.json", "out/classique/metrics.json"]) == [
        ("a", Path("x/m.json")), ("classique", Path("out/classique/metrics.json"))]


def test_clean_metrics_and_summary():
    rows = [
        {"model": "m", "corruption": "clean", "severity": 0, "seed": s, "oa": 0.8, "macc": 0.6, "miou": 0.4 + 0.1 * s,
         "point_ratio": 1.0, "iou_a": 0.5}
        for s in (0, 1)
    ] + [{"model": "m", "corruption": "bruit", "severity": 1, "seed": 0, "oa": 0.5, "macc": 0.4, "miou": 0.225,
          "point_ratio": 1.0, "iou_a": 0.2}]
    c = clean_metrics(rows)
    assert c["miou"] == pytest.approx(0.45)
    assert set(c) == {"oa", "macc", "miou", "iou_a"}
    rr = robustness_summary(rows)
    assert rr["bruit"] == pytest.approx(0.5)
    assert rr["moyenne"] == pytest.approx(0.5)
    assert clean_metrics([r for r in rows if r["corruption"] != "clean"]) is None


def _rooms(model, mious, factor):
    return [{"model": model, "room": f"r{i}", "room_type": "office", "miou": m, "n_objects": f}
            for i, (m, f) in enumerate(zip(mious, factor))]


def test_paired_rooms_and_summary():
    factor = [1.0, 2.0, 3.0, 4.0, 5.0]
    ref = _rooms("ref", [0.5] * 5, factor)
    # gain croissant avec le nombre d'objets ; une pièce en plus, absente de la référence
    other = _rooms("autre", [0.5, 0.55, 0.6, 0.65, 0.7], factor) + [{"room": "x", "miou": 1.0, "n_objects": 9.0}]
    pairs = paired_rooms(ref, other)
    assert [p["room"] for p in pairs] == ["r0", "r1", "r2", "r3", "r4"]
    assert pairs[2]["gain"] == pytest.approx(0.1)
    s = paired_summary(pairs, n_perm=200)
    assert (s["gagnees"], s["perdues"], s["n"]) == (4, 0, 5)
    assert s["gain_moyen"] == pytest.approx(0.1)
    assert s["correlations"]["n_objects"]["rho"] == pytest.approx(1.0)


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_compare_methods_script(tmp_path):
    rob = []
    for model, base in (("a", 0.4), ("b", 0.5)):
        rob.append({"model": model, "corruption": "clean", "severity": 0, "seed": 0, "oa": 0.8, "macc": 0.6,
                    "miou": base, "point_ratio": 1.0, "iou_x": base, "iou_y": base / 2})
        for s in (1, 3):
            rob.append({"model": model, "corruption": "gaussian_noise", "severity": s, "seed": 0, "oa": 0.7,
                        "macc": 0.5, "miou": base / (1 + s), "point_ratio": 1.0, "iou_x": 0.1, "iou_y": 0.1})
    _write_csv(tmp_path / "rob.csv", rob)

    rng = np.random.default_rng(0)
    cx = []
    for model, shift in (("a", 0.0), ("b", 0.05)):
        for i in range(8):
            cx.append({"model": model, "condition": "propre", "room": f"office_{i}", "room_type": "office",
                       "miou": 0.4 + shift + 0.01 * i, "n_points": 1000 * (i + 1), "n_objects": float(rng.integers(5, 30))})
    _write_csv(tmp_path / "cx.csv", cx)
    (tmp_path / "m.json").write_text(json.dumps({"oa": 0.9, "macc": 0.7, "miou": 0.6, "iou_x": 0.6, "iou_y": 0.6}))

    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_methods.py"),
                    "--metrics", f"c={tmp_path / 'm.json'}", "--robustness", str(tmp_path / "rob.csv"),
                    "--complexity", str(tmp_path / "cx.csv"), "--reference", "a", "--n-perm", "100",
                    "--out", str(out)], check=True, capture_output=True)

    report = (out / "comparaison.md").read_text(encoding="utf-8")
    for heading in ("## Tableau d'ensemble", "## IoU par classe", "## Robustesse", "## Complexité des scènes",
                    "## Comparaison appariée par pièce", "### b contre a"):
        assert heading in report
    assert "| b | 8 | 5,0 | [5,0 ; 5,0] | 5,0 | 8 / 0 | 0,008 |" in report
    assert "### Erreur de corruption (mCE, RmCE)" in report and "**mCE / RmCE**" in report
    assert "| Méthode | OA | mAcc | mIoU | mRR |" in report
    for png in ("iou_par_classe", "robustesse_courbes", "robustesse_relative", "complexite_rho", "apparie_b"):
        assert (out / f"{png}.png").exists()

    rows = read_csv(tmp_path / "rob.csv")
    assert isinstance(rows[0]["severity"], int) and isinstance(rows[0]["miou"], float)


def test_bootstrap_ci():
    from segbench.comparison import bootstrap_ci

    rng = np.random.default_rng(1)
    x = rng.normal(2.0, 1.0, size=400)
    low, high = bootstrap_ci(x, n_boot=2000)
    assert low < x.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(400), rel=0.2)
    assert bootstrap_ci([3.0, 3.0, 3.0]) == (3.0, 3.0)
