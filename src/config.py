"""Projenin tüm sabit ayarları. Değişiklikler buradan ya da komut satırından yapılır."""
from dataclasses import dataclass, field, asdict
from pathlib import Path

# C-MAPSS alt veri setlerindeki çalışma koşulu sayısı (NASA dokümanına göre)
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ["unit", "cycle"] + OP_COLS + SENSOR_COLS


@dataclass
class Config:
    raw_dir: Path = Path("data/raw")
    out_dir: Path = Path("data/processed")
    report_dir: Path = Path("reports")
    datasets: tuple = ("FD001", "FD002")
    window: int = 30            # pencere uzunluğu (çevrim)
    rul_cap: int = 125          # parçalı doğrusal RUL üst sınırı
    val_frac: float = 0.15      # doğrulama motorları oranı (model seçimi / ayar)
    cal_frac: float = 0.15      # kalibrasyon motorları oranı (conformal aralıklar, İP 20 Aralık)
    seed: int = 42
    const_std_threshold: float = 0.01  # koşul içi std bu değerin altındaysa sensör atılır
    make_eda: bool = True

    def to_dict(self):
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
