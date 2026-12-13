"""LSTM ve karşılaştırma için duman testleri (sahte veri).  python -m pytest -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_baselines  # noqa: E402
import run_compare  # noqa: E402
import run_pipeline  # noqa: E402
from tests.synthetic import write_fake_dataset  # noqa: E402


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cmp")
    raw, proc, rep = tmp / "raw", tmp / "proc", tmp / "rep"
    write_fake_dataset(raw, "FD001", n_units=30, n_cond=1, seed=1)
    assert run_pipeline.main(["--raw-dir", str(raw), "--out-dir", str(proc), "--report-dir", str(rep),
                              "--datasets", "FD001", "--no-eda"]) == 0
    assert run_baselines.main(["--processed-dir", str(proc), "--report-dir", str(rep), "--datasets", "FD001",
                               "--models", "ridge", "rf", "--quick"]) == 0
    return proc, rep


def _fake_lstm(rep: Path, scale: float, iz=None):
    """torch gerektirmeden karşılaştırmayı sınamak için baselines satırından sahte LSTM satırı."""
    b = pd.read_csv(rep / "baselines.csv")
    row = b[b["model"] == "Random Forest"].copy()
    row["model"] = "LSTM"
    for c in row.columns:
        if c.endswith("_ort") or c == run_compare.SEL:
            row[c] = row[c] * scale
    if iz is not None:
        row["protokol_izi"] = iz
    row.to_csv(rep / "lstm.csv", index=False)
    xg = b[b["model"] == "Random Forest"].copy()
    xg["model"] = "XGBoost"
    pd.concat([b[b["model"] != "XGBoost"], xg]).to_csv(rep / "baselines.csv", index=False)


def test_same_protocol_and_equivalence(prepared):
    proc, rep = prepared
    _fake_lstm(rep, 1.005)  # %0,5 fark → eşdeğer
    assert run_compare.main(["--processed-dir", str(proc), "--report-dir", str(rep)]) == 0
    text = (rep / "karsilastirma.md").read_text(encoding="utf-8")
    assert "125 çevrimde kırpılmıştır" in text
    assert "eşdeğer" in text and "LSTM – XGBoost" in text
    assert "Test RMSE" in text and "Doğrulama RMSE" in text


def test_protocol_mismatch_stops(prepared):
    proc, rep = prepared
    _fake_lstm(rep, 0.9, iz="baskaiz00000")
    assert run_compare.main(["--processed-dir", str(proc), "--report-dir", str(rep)]) == 3


def test_lstm_quick(prepared):
    pytest.importorskip("torch")
    import run_lstm
    proc, rep = prepared
    assert run_lstm.main(["--processed-dir", str(proc), "--report-dir", str(rep), "--datasets", "FD001",
                          "--seeds", "0", "1", "--quick"]) == 0
    res = pd.read_csv(rep / "lstm.csv")
    base = pd.read_csv(rep / "baselines.csv")
    assert res["protokol_izi"].iloc[0] == base["protokol_izi"].iloc[0]
    assert (res["test_RMSE_ort"] > 0).all()
    assert run_compare.main(["--processed-dir", str(proc), "--report-dir", str(rep)]) == 0
