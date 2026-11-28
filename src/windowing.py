"""Kayan pencere üretimi. Bir pencere her zaman tek bir motora aittir."""
import numpy as np
import pandas as pd


def make_windows(df: pd.DataFrame, features, window: int, label_cols=("rul",), last_only=False):
    """Pencereleri ve etiketleri döndürür.

    last_only=False -> adım 1 ile tüm pencereler (eğitim/doğrulama/kalibrasyon)
    last_only=True  -> motor başına yalnızca son pencere (resmî test protokolü)
    Pencere uzunluğundan kısa motorlar ilk satır tekrarlanarak baştan doldurulur.
    Etiket, pencerenin SON çevrimindeki değerdir.
    """
    X, units, n_padded = [], [], 0
    labels = {c: [] for c in label_cols}
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        arr = g[features].to_numpy(dtype=np.float32)
        lab = {c: g[c].to_numpy(dtype=np.float32) for c in label_cols}
        if len(arr) < window:
            pad = window - len(arr)
            n_padded += 1
            arr = np.vstack([np.repeat(arr[:1], pad, axis=0), arr])
            lab = {c: np.concatenate([np.repeat(v[:1], pad), v]) for c, v in lab.items()}

        if last_only:
            X.append(arr[None, -window:])
            for c in label_cols:
                labels[c].append(lab[c][-1:])
            units.append(np.array([unit]))
        else:
            win = np.lib.stride_tricks.sliding_window_view(arr, (window, arr.shape[1]))[:, 0]
            X.append(win)
            for c in label_cols:
                labels[c].append(lab[c][window - 1:])
            units.append(np.full(len(win), unit))

    X = np.concatenate(X).astype(np.float32)
    out = {"X": X, "unit": np.concatenate(units).astype(int), "n_padded": n_padded}
    for c in label_cols:
        out[c] = np.concatenate(labels[c]).astype(np.float32)
    return out
