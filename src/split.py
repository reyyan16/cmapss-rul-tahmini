"""Motor (unit) bazlı eğitim / doğrulama / kalibrasyon bölmesi.

Aynı motorun çevrimleri asla iki farklı kümeye düşmez. Resmî test seti
(test_FDxxx.txt) bu bölmeye hiç girmez; yalnızca nihai raporlamada kullanılır.
"""
import numpy as np


def split_units(units, val_frac: float, cal_frac: float, seed: int):
    units = np.sort(np.unique(np.asarray(units)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(units)

    n = len(units)
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    n_cal = max(1, int(round(n * cal_frac))) if cal_frac > 0 else 0
    if n - n_val - n_cal < 1:
        raise ValueError("Eğitim kümesine motor kalmadı; val_frac / cal_frac çok büyük.")

    val = perm[:n_val]
    cal = perm[n_val:n_val + n_cal]
    train = perm[n_val + n_cal:]
    return {
        "train": sorted(int(u) for u in train),
        "val": sorted(int(u) for u in val),
        "cal": sorted(int(u) for u in cal),
    }
