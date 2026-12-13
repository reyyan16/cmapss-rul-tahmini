"""Tüm modellerin (Ridge, RF, XGBoost, LSTM) paylaştığı değerlendirme protokolü.

Aynı motor ayrımı, aynı doğrulama kesim noktaları ve aynı model seçim ölçütü buradan gelir.
Her sonuç dosyasına bir "protokol izi" yazılır; karşılaştırma betiği (run_compare.py) izler
farklıysa durur. Böylece farklı ayrım/kesimle alınmış sonuçlar yan yana konamaz.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

SEARCH_SEED = 42      # ayar araması ve doğrulama kesimleri için sabit seed
VAL_CUTS = 5          # doğrulama motoru başına rastgele kesim noktası
SELECTION_METRIC = "doğrulama RMSE (tüm doğrulama pencereleri)"
EQUIVALENCE_TOL = 0.01  # göreli fark bunun altındaysa (%1) modeller eşdeğer sayılır


def val_cut_indices(units: np.ndarray, n_cuts: int = VAL_CUTS, seed: int = SEARCH_SEED) -> np.ndarray:
    """Her doğrulama motorundan sabit seed ile n_cuts pencere seçer (resmî testteki gibi
    rastgele kesilmiş motorları taklit etmek için)."""
    rng = np.random.default_rng(seed)
    picks = []
    for u in np.unique(units):
        pos = np.flatnonzero(units == u)
        picks.append(np.sort(rng.choice(pos, size=min(n_cuts, len(pos)), replace=False)))
    return np.concatenate(picks)


def fingerprint(meta: dict, unit_val: np.ndarray, cut_idx: np.ndarray) -> str:
    """Motor ayrımı + doğrulama kesimleri + pencere/RUL tavanı + seçim ölçütünden kısa bir iz."""
    payload = {
        "splits": meta["splits"],
        "test_units": meta.get("test_units"),
        "window": meta["config"]["window"],
        "rul_cap": meta["config"]["rul_cap"],
        "seed": meta["config"]["seed"],
        "val_cuts": [int(u) for u in unit_val[cut_idx]] + [int(i) for i in cut_idx],
        "selection": SELECTION_METRIC,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def load_processed(processed_dir: Path, name: str):
    """windows.npz + meta.json + doğrulama kesim indeksleri + protokol izi."""
    path = Path(processed_dir) / name / "windows.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} bulunamadı. Önce 'python run_pipeline.py' çalıştırın.")
    d = dict(np.load(path))
    meta = json.loads((Path(processed_dir) / name / "meta.json").read_text(encoding="utf-8"))
    idx = val_cut_indices(d["unit_val"])
    return d, meta, idx, fingerprint(meta, d["unit_val"], idx)


def relative_diff(a: float, b: float) -> float:
    """b'nin a'ya göre göreli farkı (pozitif: b daha kötü)."""
    return (b - a) / a if a else float("inf")
