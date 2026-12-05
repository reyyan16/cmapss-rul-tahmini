"""Değerlendirme metrikleri: RMSE, MAE ve NASA (PHM08) skoru."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def nasa_score(y_true, y_pred) -> float:
    """d = tahmin - gerçek. Geç tahmin (d>0) erken tahminden (d<0) daha ağır cezalandırılır.
    Motorlar üzerinden TOPLAM; küçük olan iyidir."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def all_metrics(y_true, y_pred) -> dict:
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred), "NASA": nasa_score(y_true, y_pred)}
