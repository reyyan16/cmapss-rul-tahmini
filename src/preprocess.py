"""RUL etiketleri, çalışma koşulu ataması, sensör seçimi ve koşul bazlı normalizasyon.

Kural: her şey (KMeans, sensör seçimi, ortalama/std) YALNIZCA eğitim motorlarında
fit edilir; doğrulama, kalibrasyon ve test kümelerine sadece transform uygulanır.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import OP_COLS, SENSOR_COLS


# ----------------------------------------------------------------- RUL etiketi
def add_rul(df: pd.DataFrame, cap: int, final_rul: pd.Series | None = None) -> pd.DataFrame:
    """rul_raw: kalan gerçek çevrim sayısı; rul: üstten cap ile kırpılmış hedef."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul_raw"] = (max_cycle - df["cycle"]).astype(float)
    if final_rul is not None:  # test: son gözlemdeki RUL dosyadan gelir
        df["rul_raw"] += df["unit"].map(final_rul).astype(float)
    df["rul"] = df["rul_raw"].clip(upper=cap)
    return df


# ------------------------------------------------------- çalışma koşulu ataması
class ConditionAssigner:
    """Operasyon ayarlarını (op1-op3) kümeleyerek her satıra koşul numarası atar."""

    def __init__(self, n_conditions: int, seed: int):
        self.n = n_conditions
        self.seed = seed
        self.model = None
        self.fit_units: list[int] = []
        self.fit_rows = 0

    def fit(self, df: pd.DataFrame):
        self.fit_units = sorted(int(u) for u in df["unit"].unique())
        self.fit_rows = len(df)
        if self.n > 1:
            self.model = make_pipeline(
                StandardScaler(), KMeans(n_clusters=self.n, n_init=10, random_state=self.seed)
            ).fit(df[OP_COLS].to_numpy())
            # Küme numaralarını deterministik yap: merkezleri op1'e göre sırala
            km = self.model[-1]
            centers = self.model[0].inverse_transform(km.cluster_centers_)
            order = np.lexsort(centers.T[::-1])
            self._relabel = {int(old): new for new, old in enumerate(order)}
            self.centers = centers[order]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if self.n == 1:
            df["cond"] = 0
        else:
            raw = self.model.predict(df[OP_COLS].to_numpy())
            df["cond"] = np.vectorize(self._relabel.get)(raw)
        return df

    def to_dict(self):
        d = {"n_conditions": self.n, "fit_rows": self.fit_rows, "fit_units": self.fit_units}
        if self.n > 1:
            d["centers_op1_op2_op3"] = np.round(self.centers, 4).tolist()
        return d


# ------------------------------------------------------------- sensör seçimi
def select_sensors(df_train: pd.DataFrame, threshold: float):
    """Koşul içi std'si (koşullar üzerinden ortalama) eşik altında kalan sensörleri atar."""
    within_std = df_train.groupby("cond")[SENSOR_COLS].std(ddof=0).mean(axis=0)
    kept = [s for s in SENSOR_COLS if within_std[s] >= threshold]
    dropped = [s for s in SENSOR_COLS if s not in kept]
    return kept, dropped, within_std.round(6).to_dict()


# ------------------------------------------------- koşul bazlı z-skor normalizasyonu
class ConditionScaler:
    def __init__(self, features: list[str]):
        self.features = list(features)
        self.mean: dict[int, np.ndarray] = {}
        self.std: dict[int, np.ndarray] = {}
        self.fit_units: list[int] = []
        self.fit_rows = 0

    def fit(self, df: pd.DataFrame):
        self.fit_units = sorted(int(u) for u in df["unit"].unique())
        self.fit_rows = len(df)
        for c, g in df.groupby("cond"):
            m = g[self.features].mean().to_numpy(dtype=float, copy=True)
            s = g[self.features].std(ddof=0).to_numpy(dtype=float, copy=True)
            s[s < 1e-8] = 1.0
            self.mean[int(c)], self.std[int(c)] = m, s
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        unseen = set(df["cond"].unique()) - set(self.mean)
        if unseen:
            raise ValueError(f"Eğitimde görülmeyen çalışma koşulu: {unseen}")
        vals = df[self.features].to_numpy(dtype=float, copy=True)
        conds = df["cond"].to_numpy()
        for c in self.mean:
            idx = conds == c
            vals[idx] = (vals[idx] - self.mean[c]) / self.std[c]
        df[self.features] = vals
        return df

    def to_dict(self):
        return {
            "features": self.features,
            "fit_rows": self.fit_rows,
            "fit_units": self.fit_units,
            "mean": {str(c): v.tolist() for c, v in self.mean.items()},
            "std": {str(c): v.tolist() for c, v in self.std.items()},
        }
