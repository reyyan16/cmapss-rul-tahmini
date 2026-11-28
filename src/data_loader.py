"""Ham C-MAPSS dosyalarını (train_FDxxx.txt, test_FDxxx.txt, RUL_FDxxx.txt) okur."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_COLS


def _read_txt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(RAW_COLS)]
    df.columns = RAW_COLS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def load_dataset(raw_dir: Path, name: str):
    """(train_df, test_df, test_final_rul) döndürür.

    test_final_rul[i] = i'inci test motorunun son gözlenen çevrimdeki gerçek RUL değeri.
    """
    raw_dir = Path(raw_dir)
    paths = {k: raw_dir / f"{k}_{name}.txt" for k in ("train", "test", "RUL")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Eksik veri dosyası: " + ", ".join(missing)
            + f"\nC-MAPSS dosyalarını '{raw_dir}/' klasörüne koyun (README > Veri)."
        )

    train = _read_txt(paths["train"])
    test = _read_txt(paths["test"])
    rul = pd.read_csv(paths["RUL"], sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=float)

    test_units = np.sort(test["unit"].unique())
    if len(rul) != len(test_units):
        raise ValueError(f"{name}: RUL dosyasındaki satır sayısı ({len(rul)}) test motor sayısıyla "
                         f"({len(test_units)}) uyuşmuyor.")
    final_rul = pd.Series(rul, index=test_units, name="final_rul")
    return train, test, final_rul
