"""Tablo modelleri (Ridge, RF, XGBoost) için pencere özetleri.

Her 30 çevrimlik pencereden, her sensör için 4 özet çıkarılır:
son değer, ortalama, standart sapma ve eğim (pencere içi doğrusal eğilim).
14 sensör x 4 = 56 özellik. Bu dönüşüm her pencereye ayrı uygulanır, veriden
öğrenilen bir parametresi yoktur (sızıntı riski taşımaz).
"""
import numpy as np

STATS = ("son", "ort", "std", "egim")


def window_features(X: np.ndarray) -> np.ndarray:
    """X: (pencere sayısı, pencere uzunluğu, sensör sayısı) -> (pencere sayısı, 4 * sensör sayısı)"""
    w = X.shape[1]
    t = np.arange(w, dtype=np.float32) - (w - 1) / 2.0
    last = X[:, -1, :]
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    slope = np.einsum("nwf,w->nf", X, t) / float((t ** 2).sum())
    return np.concatenate([last, mean, std, slope], axis=1).astype(np.float32)


def feature_names(sensors) -> list[str]:
    return [f"{s}_{stat}" for stat in STATS for s in sensors]
