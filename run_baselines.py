"""6 Aralık teslimi — temel modeller:  python run_baselines.py

Önce veri hattı çalışmış olmalı (python run_pipeline.py).

Protokol (docs/degerlendirme_protokolu.md):
  1. Her model için küçük bir hiperparametre ızgarası EĞİTİM motorlarında eğitilir,
     DOĞRULAMA motorlarında (tüm pencereler, RMSE) karşılaştırılır.
  2. Seçilen ayarla model yeniden eğitilir; RF ve XGBoost 3 farklı seed ile (ortalama ± std).
  3. Resmî test seti yalnızca bu son adımda, seçim bittikten sonra değerlendirilir.
Test metrikleri resmî test setinde "motor başına son pencere" üzerinden; doğrulama metrikleri
her doğrulama motorunun 5 rastgele kesim noktasından hesaplanır (NASA skoru toplamdır).
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.features import window_features  # noqa: E402
from src.metrics import all_metrics, rmse  # noqa: E402

MODEL_NAMES = {"ridge": "Ridge", "rf": "Random Forest", "xgb": "XGBoost"}
SEARCH_SEED = 42
VAL_CUTS = 5  # doğrulama motoru başına rastgele kesim noktası

GRIDS = {
    "ridge": {"alpha": [0.1, 1.0, 10.0, 100.0]},
    "rf": {"max_depth": [10, 20], "min_samples_leaf": [2, 8]},
    "xgb": {"max_depth": [3, 5], "n_estimators": [300, 600]},
}
QUICK_GRIDS = {  # yalnızca testlerde kullanılır
    "ridge": {"alpha": [1.0, 10.0]},
    "rf": {"max_depth": [8], "min_samples_leaf": [4]},
    "xgb": {"max_depth": [3], "n_estimators": [50]},
}


def make_model(name: str, params: dict, seed: int, quick: bool = False):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"]))
    if name == "rf":
        return RandomForestRegressor(n_estimators=40 if quick else 100, max_features=0.33,
                                     n_jobs=-1, random_state=seed, **params)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=5, tree_method="hist", n_jobs=-1,
                            random_state=seed, **params)
    raise ValueError(name)


def param_grid(grid: dict):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def fmt(mean, std, digits):
    if std is None or np.isnan(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def load_dataset(processed_dir: Path, name: str):
    path = processed_dir / name / "windows.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} bulunamadı. Önce 'python run_pipeline.py' çalıştırın.")
    d = np.load(path)
    meta = json.loads((processed_dir / name / "meta.json").read_text(encoding="utf-8"))
    data = {k: (window_features(d[f"X_{k}"]), d[f"y_{k}"]) for k in ("train", "val", "test")}
    # Doğrulama motorları arızaya kadar çalışır (son pencerede RUL hep 0). Resmî test gibi
    # rastgele kesilmiş motorları taklit etmek için her doğrulama motorundan sabit seed ile
    # VAL_CUTS adet rastgele kesim noktası (pencere) seçilir.
    idx = val_cut_indices(d["unit_val"], VAL_CUTS, SEARCH_SEED)
    data["val_eval"] = (data["val"][0][idx], data["val"][1][idx])
    return data, meta


def val_cut_indices(units: np.ndarray, n_cuts: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picks = []
    for u in np.unique(units):
        pos = np.flatnonzero(units == u)
        picks.append(np.sort(rng.choice(pos, size=min(n_cuts, len(pos)), replace=False)))
    return np.concatenate(picks)


def run_dataset(name, args, grids):
    data, meta = load_dataset(args.processed_dir, name)
    (Ftr, ytr), (Fva, yva) = data["train"], data["val"]
    grid_rows, result_rows, preds = [], [], {}

    for m in args.models:
        # ---- 1) Hiperparametre seçimi: sadece eğitim + doğrulama
        t0 = time.time()
        best, best_score = None, np.inf
        for params in param_grid(grids[m]):
            model = make_model(m, params, SEARCH_SEED, args.quick).fit(Ftr, ytr)
            score = rmse(yva, model.predict(Fva))
            grid_rows.append({"dataset": name, "model": MODEL_NAMES[m],
                              "params": json.dumps(params), "val_rmse_tum_pencereler": round(score, 3)})
            if score < best_score:
                best, best_score = params, score

        # ---- 2) Seçilen ayarla son eğitim (RF/XGB: birden çok seed) ve 3) test değerlendirmesi
        seeds = [0] if m == "ridge" else args.seeds
        per_seed = []
        for s in seeds:
            model = make_model(m, best, s, args.quick).fit(Ftr, ytr)
            row = {}
            for split, key in (("val", "val_eval"), ("test", "test")):
                F, y = data[key]
                p = np.clip(model.predict(F), 0, None)
                for k, v in all_metrics(y, p).items():
                    row[f"{split}_{k}"] = v
                if s == seeds[0]:
                    preds[(m, split)] = (y, p)
            per_seed.append(row)
        df = pd.DataFrame(per_seed)
        res = {"dataset": name, "model": MODEL_NAMES[m], "params": json.dumps(best),
               "secim_val_rmse_tum_pencereler": round(best_score, 3), "n_seed": len(seeds),
               "sure_sn": round(time.time() - t0, 1)}
        for c in df.columns:
            res[f"{c}_ort"] = df[c].mean()
            res[f"{c}_std"] = df[c].std(ddof=1) if len(df) > 1 else np.nan
        result_rows.append(res)
        print(f"  [{name}] {MODEL_NAMES[m]:<13} ayar={best}  test RMSE={res['test_RMSE_ort']:.2f}  "
              f"({res['sure_sn']} sn)")

    info = {"n_val_motor": len(meta["splits"]["val"]), "n_val": len(data["val_eval"][1]),
            "n_test": len(data["test"][1]),
            "n_train_win": len(ytr), "n_features": Ftr.shape[1], "rul_cap": meta["config"]["rul_cap"]}
    return grid_rows, result_rows, preds, info


def plot_predictions(name, preds, models, out: Path):
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), squeeze=False)
    for ax, m in zip(axes[0], models):
        y, p = preds[(m, "test")]
        ax.scatter(y, p, s=12, alpha=0.7)
        lim = max(y.max(), p.max()) + 5
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Gerçek RUL", ylabel="Tahmin RUL",
               title=f"{MODEL_NAMES[m]} (RMSE {np.sqrt(np.mean((p - y) ** 2)):.1f})")
    fig.suptitle(f"{name} – resmî test, motor başına son pencere (seed 0)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(len(models), 1, figsize=(10, 2.6 * len(models)), squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        y, p = preds[(m, "test")]
        order = np.argsort(y)
        ax.plot(y[order], "k-", lw=1.5, label="Gerçek")
        ax.plot(p[order], ".", ms=4, label="Tahmin")
        ax.set(ylabel="RUL", title=MODEL_NAMES[m])
        ax.legend(loc="upper left", fontsize=8)
    axes[-1, 0].set_xlabel("Test motorları (gerçek RUL'e göre sıralı)")
    fig.tight_layout()
    fig.savefig(out.with_name(out.stem.replace("tahmin_gercek", "motor_sirali") + ".png"), dpi=130)
    plt.close(fig)


def write_report(results: pd.DataFrame, infos: dict, args, out: Path):
    lines = [
        "# Temel modeller — Ridge, Random Forest, XGBoost", "",
        "Komut: `python run_baselines.py` · Protokol: [`docs/degerlendirme_protokolu.md`]"
        "(../docs/degerlendirme_protokolu.md)", "",
        "## Sonuç tablosu", "",
        "| Veri seti | Model | Doğrulama RMSE | Doğrulama MAE | Doğrulama NASA | Test RMSE | Test MAE | Test NASA |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results.itertuples(index=False):
        r = r._asdict()
        cells = [fmt(r[f"{s}_{k}_ort"], r[f"{s}_{k}_std"], 1 if k == "NASA" else 2)
                 for s in ("val", "test") for k in ("RMSE", "MAE", "NASA")]
        lines.append(f"| {r['dataset']} | {r['model']} | " + " | ".join(cells) + " |")

    lines += ["", "Değerler: Ridge tek çalıştırma; Random Forest ve XGBoost "
              f"{len(args.seeds)} seed ({', '.join(map(str, args.seeds))}) ortalaması ± standart sapma.", ""]

    sel = "secim_val_rmse_tum_pencereler"
    lines += ["## Seçilen model", "",
              "Model seçimi, hiperparametre seçimiyle aynı ölçütle yapılır: doğrulama RMSE (tüm doğrulama "
              "pencereleri). Test sonucu yalnızca seçilen modelin nihai başarımını raporlamak içindir.", ""]
    for ds, g in results.groupby("dataset", sort=False):
        g = g.sort_values(sel)
        b, second = g.iloc[0], g.iloc[1] if len(g) > 1 else None
        line = (f"- **{ds}:** {b['model']} — seçim RMSE {b[sel]:.2f} → resmî test RMSE "
                f"{b['test_RMSE_ort']:.2f}, MAE {b['test_MAE_ort']:.2f}, NASA {b['test_NASA_ort']:.1f}")
        if second is not None and second[sel] - b[sel] < 0.01 * b[sel]:
            line += (f". İkinci sıradaki {second['model']} ile fark %1'den küçük "
                     f"({second[sel]:.2f}); iki model pratikte eşdeğerdir.")
        lines.append(line)

    lines += ["", "## Seçilen hiperparametreler", "",
              "| Veri seti | Model | Seçilen ayar | Seçim ölçütü: doğrulama RMSE (tüm pencereler) | Süre (sn) |",
              "|---|---|---|---|---|"]
    for r in results.itertuples(index=False):
        lines.append(f"| {r.dataset} | {r.model} | `{r.params}` | {r.secim_val_rmse_tum_pencereler:.2f} | {r.sure_sn} |")

    lines += ["", "Denenen tüm ayarlar: [`baselines_izgara.csv`](baselines_izgara.csv)", "",
              "## Değerlendirme ayrıntıları", ""]
    for ds, inf in infos.items():
        lines.append(f"- **{ds}:** {inf['n_train_win']} eğitim penceresi, {inf['n_features']} özellik; "
                     f"doğrulama {inf['n_val_motor']} motor × {VAL_CUTS} kesim = {inf['n_val']} örnek; "
                     f"resmî test {inf['n_test']} motor.")
    cap = next(iter(infos.values()))["rul_cap"]
    lines += [
        "- **Girdi:** 30 çevrimlik pencerelerden sensör başına 4 özet (son değer, ortalama, std, eğim).",
        "- **Ayar seçimi:** yalnızca doğrulama motorlarında, tüm doğrulama pencereleri üzerinden RMSE ile. "
        "Resmî test seti seçimde hiç kullanılmadı.",
        "- **Doğrulama metrikleri:** doğrulama motorları arızaya kadar çalıştığı için (son pencerede RUL hep 0), "
        f"resmî test setindeki gibi rastgele kesilmiş motorları taklit etmek üzere her doğrulama motoru "
        f"{VAL_CUTS} rastgele noktadan kesildi (seed {SEARCH_SEED}); metrikler bu kesim noktalarındaki "
        "pencerelerden hesaplandı.",
        "- **Test metrikleri:** resmî test setinde motor başına son pencere (C-MAPSS standardı).",
        f"- **Etiket:** gerçek RUL {cap} çevrimde kırpıldı (eğitim hedefiyle aynı). "
        "Tahminler 0'ın altına düşerse 0'a çekildi.",
        "- **NASA skoru:** örnekler üzerinden toplam; doğrulama ve test örnek sayıları farklı olduğundan "
        "iki sütun birbiriyle değil, modeller kendi aralarında karşılaştırılmalıdır.",
        "", "## Grafikler", "",
    ]
    for ds in infos:
        lines += [f"- `baselines/{ds}_tahmin_gercek.png` — test tahmini ve gerçek RUL",
                  f"- `baselines/{ds}_motor_sirali.png` — test motorları gerçek RUL'e göre sıralı"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Temel modeller: Ridge, RF, XGBoost")
    p.add_argument("--processed-dir", default="data/processed", type=Path)
    p.add_argument("--report-dir", default="reports", type=Path)
    p.add_argument("--datasets", nargs="+", default=["FD001", "FD002"])
    p.add_argument("--models", nargs="+", default=["ridge", "rf", "xgb"], choices=list(MODEL_NAMES))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--quick", action="store_true", help="küçük ızgara (yalnızca test amaçlı)")
    args = p.parse_args(argv)

    if "xgb" in args.models:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            print("HATA: xgboost kurulu değil. 'pip install xgboost' çalıştırın "
                  "(Colab'da hazır gelir).", file=sys.stderr)
            return 2

    grids = QUICK_GRIDS if args.quick else GRIDS
    all_grid, all_res, infos = [], [], {}
    fig_dir = args.report_dir / "baselines"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        print(f"[{name}] temel modeller eğitiliyor...")
        try:
            g, r, preds, info = run_dataset(name, args, grids)
        except FileNotFoundError as e:
            print(f"HATA: {e}", file=sys.stderr)
            return 2
        all_grid += g
        all_res += r
        infos[name] = info
        plot_predictions(name, preds, args.models, fig_dir / f"{name}_tahmin_gercek.png")

    results = pd.DataFrame(all_res)
    results.round(4).to_csv(args.report_dir / "baselines.csv", index=False)
    pd.DataFrame(all_grid).to_csv(args.report_dir / "baselines_izgara.csv", index=False)
    write_report(results, infos, args, args.report_dir / "baselines.md")

    show = results[["dataset", "model", "val_RMSE_ort", "test_RMSE_ort", "test_MAE_ort", "test_NASA_ort"]]
    print("\n" + show.round(2).to_string(index=False))
    print("\nTamam. Tablo: reports/baselines.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
