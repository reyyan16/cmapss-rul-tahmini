"""Temel modeller için duman testi (sahte veri, küçük ızgara).  python -m pytest -q"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_baselines  # noqa: E402
import run_pipeline  # noqa: E402
from src.metrics import nasa_score  # noqa: E402
from tests.synthetic import write_fake_dataset  # noqa: E402


def test_nasa_score_penalizes_late_more():
    assert nasa_score([50], [60]) > nasa_score([50], [40]) > 0
    assert nasa_score([50], [50]) == 0


def test_val_cuts_one_unit_each():
    units = np.repeat([3, 7, 9], [10, 4, 20])
    idx = run_baselines.val_cut_indices(units, 5, 42)
    assert len(idx) == 5 + 4 + 5
    assert set(units[idx]) == {3, 7, 9}


def test_baselines_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    write_fake_dataset(raw, "FD001", n_units=30, n_cond=1, seed=1)
    proc, rep = tmp_path / "proc", tmp_path / "rep"
    assert run_pipeline.main(["--raw-dir", str(raw), "--out-dir", str(proc), "--report-dir", str(rep),
                              "--datasets", "FD001", "--no-eda"]) == 0

    models = ["ridge", "rf"] + (["xgb"] if importlib.util.find_spec("xgboost") else [])
    code = run_baselines.main(["--processed-dir", str(proc), "--report-dir", str(rep),
                               "--datasets", "FD001", "--models", *models, "--quick"])
    assert code == 0
    res = pd.read_csv(rep / "baselines.csv")
    assert len(res) == len(models)
    assert (res["test_RMSE_ort"] > 0).all()
    assert (res["val_RMSE_ort"] > 0).all()  # doğrulama kesimleri RUL=0'a indirgenmemeli
    text = (rep / "baselines.md").read_text(encoding="utf-8")
    assert "Doğrulama RMSE" in text and "Test NASA" in text
    assert (rep / "baselines" / "FD001_tahmin_gercek.png").exists()


def test_baselines_requires_pipeline(tmp_path):
    code = run_baselines.main(["--processed-dir", str(tmp_path / "yok"), "--report-dir", str(tmp_path),
                               "--models", "ridge"])
    assert code == 2
