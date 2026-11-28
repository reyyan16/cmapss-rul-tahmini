"""Uçtan uca duman testi: sahte veriyle hattı çalıştırır.  Çalıştırma:  python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_pipeline  # noqa: E402
from tests.synthetic import write_fake_dataset  # noqa: E402


def test_pipeline_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    write_fake_dataset(raw, "FD001", n_units=30, n_cond=1, seed=1)
    write_fake_dataset(raw, "FD002", n_units=40, n_cond=6, seed=2)

    code = run_pipeline.main([
        "--raw-dir", str(raw), "--out-dir", str(tmp_path / "proc"),
        "--report-dir", str(tmp_path / "rep"), "--datasets", "FD001", "FD002",
    ])
    assert code == 0

    for name in ("FD001", "FD002"):
        meta = json.loads((tmp_path / "proc" / name / "meta.json").read_text(encoding="utf-8"))
        s = meta["splits"]
        assert not (set(s["train"]) & set(s["val"]))
        assert not (set(s["train"]) & set(s["cal"]))
        # sabit sensörler atılmış olmalı
        for c in ("s1", "s5", "s10", "s16", "s18", "s19"):
            assert c in meta["dropped_sensors"]
        w = np.load(tmp_path / "proc" / name / "windows.npz")
        assert w["X_train"].shape[1:] == (30, len(meta["features"]))
        assert len(w["y_test"]) == len(meta["test_units"])
        assert (tmp_path / "rep" / "eda" / name / "eda_ozet.md").exists()
        assert (tmp_path / "rep" / f"bolmeler_{name}.md").exists()

    # FD002'de 6 koşul bulunmalı
    meta2 = json.loads((tmp_path / "proc" / "FD002" / "meta.json").read_text(encoding="utf-8"))
    assert meta2["conditions"]["n_conditions"] == 6


def test_missing_data_returns_error(tmp_path):
    code = run_pipeline.main(["--raw-dir", str(tmp_path / "yok"), "--no-eda"])
    assert code == 2
