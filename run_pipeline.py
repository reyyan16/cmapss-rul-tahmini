"""Tek komutla veri hattı:  python run_pipeline.py

Adımlar (her alt veri seti için):
  1. Ham dosyaları oku
  2. Eğitim dosyasındaki motorları eğitim / doğrulama / kalibrasyon olarak ayır (motor bazlı)
  3. Çalışma koşulu kümelemesi, sensör seçimi ve normalizasyonu SADECE eğitim motorlarında fit et
  4. Tüm kümelere transform uygula, RUL etiketlerini üret
  5. Pencereleri üret ve kaydet
  6. Sızıntı kontrollerini çalıştır (başarısızsa hat durur)
  7. EDA grafiklerini ve özetini üret
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import N_CONDITIONS, Config
from src.data_loader import load_dataset
from src.eda import run_eda
from src.leakage import run_checks, write_report
from src.preprocess import ConditionAssigner, ConditionScaler, add_rul, select_sensors
from src.split import split_units
from src.windowing import make_windows


def parse_args(argv=None) -> Config:
    d = Config()
    p = argparse.ArgumentParser(description="C-MAPSS RUL veri hattı")
    p.add_argument("--raw-dir", default=str(d.raw_dir))
    p.add_argument("--out-dir", default=str(d.out_dir))
    p.add_argument("--report-dir", default=str(d.report_dir))
    p.add_argument("--datasets", nargs="+", default=list(d.datasets))
    p.add_argument("--window", type=int, default=d.window)
    p.add_argument("--rul-cap", type=int, default=d.rul_cap)
    p.add_argument("--val-frac", type=float, default=d.val_frac)
    p.add_argument("--cal-frac", type=float, default=d.cal_frac)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-eda", action="store_true", help="EDA grafiklerini atla")
    a = p.parse_args(argv)
    return Config(raw_dir=Path(a.raw_dir), out_dir=Path(a.out_dir), report_dir=Path(a.report_dir),
                  datasets=tuple(a.datasets), window=a.window, rul_cap=a.rul_cap,
                  val_frac=a.val_frac, cal_frac=a.cal_frac, seed=a.seed, make_eda=not a.no_eda)


def process_dataset(name: str, cfg: Config) -> dict:
    t0 = time.time()
    train_all, test, final_rul = load_dataset(cfg.raw_dir, name)

    # 2) motor bazlı bölme
    all_units = sorted(int(u) for u in train_all["unit"].unique())
    splits = split_units(all_units, cfg.val_frac, cfg.cal_frac, cfg.seed)
    parts = {k: train_all[train_all["unit"].isin(v)].copy() for k, v in splits.items()}
    parts["test"] = test.copy()

    # 3a) çalışma koşulu — fit: sadece eğitim
    n_cond = N_CONDITIONS.get(name, 1)
    assigner = ConditionAssigner(n_cond, cfg.seed).fit(parts["train"])
    parts = {k: assigner.transform(v) for k, v in parts.items()}

    # 3b) sensör seçimi — sadece eğitim
    kept, dropped, within_std = select_sensors(parts["train"], cfg.const_std_threshold)

    # 3c) normalizasyon — fit: sadece eğitim
    scaler = ConditionScaler(kept).fit(parts["train"])
    train_before_norm = parts["train"].copy()
    norm = {k: scaler.transform(v) for k, v in parts.items()}

    # 4) RUL etiketleri
    for k in ("train", "val", "cal"):
        norm[k] = add_rul(norm[k], cfg.rul_cap)
    norm["test"] = add_rul(norm["test"], cfg.rul_cap, final_rul=final_rul)

    # 5) pencereler
    labels = ("rul", "rul_raw")
    windows = {k: make_windows(norm[k], kept, cfg.window, labels) for k in ("train", "val", "cal")}
    windows["val_last"] = make_windows(norm["val"], kept, cfg.window, labels, last_only=True)
    windows["test"] = make_windows(norm["test"], kept, cfg.window, labels, last_only=True)

    out = cfg.out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, w in windows.items():
        arrays[f"X_{k}"] = w["X"]
        arrays[f"y_{k}"] = w["rul"]
        arrays[f"y_raw_{k}"] = w["rul_raw"]
        arrays[f"unit_{k}"] = w["unit"]
    np.savez_compressed(out / "windows.npz", **arrays)

    cols = ["unit", "cycle", "cond"] + kept + ["rul", "rul_raw"]
    for k in ("train", "val", "cal", "test"):
        norm[k][cols].to_csv(out / f"tablo_{k}.csv", index=False)

    meta = {
        "dataset": name,
        "config": cfg.to_dict(),
        "features": kept,
        "dropped_sensors": dropped,
        "within_condition_std": within_std,
        "splits": splits,
        "test_units": sorted(int(u) for u in test["unit"].unique()),
        "conditions": assigner.to_dict(),
        "scaler": scaler.to_dict(),
        "shapes": {k: list(v.shape) for k, v in arrays.items() if k.startswith("X_")},
        "padded_units": {k: w["n_padded"] for k, w in windows.items()},
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    write_split_report(name, cfg, splits, meta["test_units"])

    # 6) sızıntı kontrolü
    checks = run_checks(
        name, cfg, splits, all_units, meta["test_units"], assigner, scaler,
        {"train": parts["train"], "train_raw": train_before_norm},
        {k: windows[k] for k in ("train", "val", "cal", "test")},
    )
    n_fail = write_report(name, checks, cfg.report_dir)

    # 7) EDA
    if cfg.make_eda:
        run_eda(name, cfg, train_all, test, parts["train"], norm["train"], kept, dropped,
                within_std, cfg.report_dir / "eda" / name)

    return {
        "dataset": name,
        "motor (train/val/cal/test)": f"{len(splits['train'])}/{len(splits['val'])}/"
                                      f"{len(splits['cal'])}/{len(meta['test_units'])}",
        "sensör": len(kept),
        "X_train": "x".join(map(str, arrays["X_train"].shape)),
        "X_val": "x".join(map(str, arrays["X_val"].shape)),
        "X_cal": "x".join(map(str, arrays["X_cal"].shape)),
        "X_test": "x".join(map(str, arrays["X_test"].shape)),
        "sızıntı": "GEÇTİ" if n_fail == 0 else f"{n_fail} KALDI",
        "süre (sn)": round(time.time() - t0, 1),
        "_fail": n_fail,
    }


def write_split_report(name, cfg: Config, splits, test_units):
    """Motor bazlı bölmeleri depoda görünecek şekilde reports/ altına yazar."""
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    (cfg.report_dir / f"bolmeler_{name}.json").write_text(
        json.dumps({**splits, "test": test_units}, indent=2), encoding="utf-8")
    roles = {
        "train": "Eğitim — model eğitimi ve tüm ön işleme istatistikleri",
        "val": "Doğrulama — model seçimi ve hiperparametre ayarı",
        "cal": "Kalibrasyon — yalnızca conformal tahmin aralıkları",
    }
    lines = [f"# Motor bazlı bölmeler — {name}", "",
             f"Kaynak: `train_{name}.txt` · seed={cfg.seed} · oranlar: "
             f"%{round((1 - cfg.val_frac - cfg.cal_frac) * 100)} / %{round(cfg.val_frac * 100)} / "
             f"%{round(cfg.cal_frac * 100)}", "",
             "| Küme | Kullanım | Motor sayısı | Motor numaraları |", "|---|---|---|---|"]
    for k, desc in roles.items():
        lines.append(f"| {k} | {desc} | {len(splits[k])} | {', '.join(map(str, splits[k]))} |")
    lines.append(f"| test | Resmî test (`test_{name}.txt`) — yalnızca nihai raporlama | {len(test_units)} | "
                 f"1–{max(test_units)} (NASA'nın ayırdığı motorlar) |")
    lines += ["", "Aynı motor birden fazla kümede yer almaz; kontrolü: "
              f"[`leakage_{name}.md`](leakage_{name}.md)."]
    (cfg.report_dir / f"bolmeler_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(rows, cfg: Config):
    df = pd.DataFrame(rows).drop(columns="_fail")
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    text = "\n".join([
        "# Veri hattı özeti", "",
        f"Ayarlar: pencere={cfg.window}, RUL tavanı={cfg.rul_cap}, "
        f"doğrulama={cfg.val_frac}, kalibrasyon={cfg.cal_frac}, seed={cfg.seed}", "",
        header, sep, *body, "",
        "Ayrıntılar: `reports/bolmeler_<FD>.md` (motor bölmeleri), `reports/leakage_<FD>.md` "
        "(sızıntı kontrolü), `reports/eda/<FD>/eda_ozet.md` (EDA)",
    ])
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    (cfg.report_dir / "pipeline_ozet.md").write_text(text + "\n", encoding="utf-8")
    return df


def main(argv=None) -> int:
    cfg = parse_args(argv)
    rows = []
    for name in cfg.datasets:
        print(f"[{name}] işleniyor...")
        try:
            rows.append(process_dataset(name, cfg))
        except FileNotFoundError as e:
            print(f"HATA: {e}", file=sys.stderr)
            return 2
    df = write_summary(rows, cfg)
    print(df.to_string(index=False))
    failed = sum(r["_fail"] for r in rows)
    if failed:
        print(f"\nSIZINTI KONTROLÜ BAŞARISIZ ({failed} kontrol). reports/leakage_*.md dosyalarına bakın.",
              file=sys.stderr)
        return 1
    print("\nTamam: tüm sızıntı kontrolleri geçti. Özet: reports/pipeline_ozet.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
