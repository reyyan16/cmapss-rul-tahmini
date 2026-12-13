"""13 Aralık teslimi — LSTM:  python run_lstm.py

Önce veri hattı çalışmış olmalı (python run_pipeline.py). Colab'da GPU açıksa otomatik kullanılır.

Temel modellerle (run_baselines.py) BİREBİR aynı protokol (src/protocol.py):
  - aynı windows.npz → aynı motor ayrımı (%70/%15/%15, seed 42), pencere 30, RUL tavanı 125
  - aynı seçim ölçütü: doğrulama RMSE, tüm doğrulama pencereleri (erken durdurma da bununla)
  - aynı doğrulama raporlaması: doğrulama motoru başına 5 rastgele kesim (seed 42)
  - resmî test yalnızca seçim bittikten sonra, motor başına son pencere
  - seçilen ayar 3 seed (0, 1, 2) ile yeniden eğitilir, ortalama ± std
Çıktı: reports/lstm.csv (baselines.csv ile aynı sütunlar), reports/lstm.md, reports/lstm_izgara.csv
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

from src.metrics import all_metrics, rmse  # noqa: E402
from src.protocol import SEARCH_SEED, SELECTION_METRIC, VAL_CUTS, load_processed  # noqa: E402

MODEL_NAME = "LSTM"
GRID = {"hidden": [32, 64], "layers": [1, 2]}
QUICK_GRID = {"hidden": [16], "layers": [1]}  # yalnızca testlerde
FIXED = {"dropout": 0.2, "lr": 1e-3, "batch": 256, "max_epochs": 60, "patience": 8}
QUICK_FIXED = {**FIXED, "max_epochs": 3, "patience": 2}


def build_model(n_features: int, hidden: int, layers: int, dropout: float):
    import torch.nn as nn

    class LSTMRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return LSTMRegressor()


def set_seed(seed: int):
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict(model, X: np.ndarray, cap: float, device, batch: int = 1024) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out) * cap


def train_lstm(d: dict, params: dict, fixed: dict, seed: int, cap: float, device):
    """Eğitim motorlarında eğitir; her epoch sonunda doğrulama RMSE'sine (tüm pencereler) bakar,
    en iyi epoch'un ağırlıklarını geri yükler (erken durdurma). Test seti burada hiç kullanılmaz."""
    import torch
    set_seed(seed)
    Xtr, ytr = d["X_train"].astype(np.float32), (d["y_train"] / cap).astype(np.float32)
    Xva, yva = d["X_val"].astype(np.float32), d["y_val"]
    model = build_model(Xtr.shape[2], params["hidden"], params["layers"], fixed["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=fixed["lr"])
    loss_fn = torch.nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    loader = torch.utils.data.DataLoader(ds, batch_size=fixed["batch"], shuffle=True, generator=g)

    best, best_state, best_epoch, wait, history = np.inf, None, 0, 0, []
    for epoch in range(1, fixed["max_epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        val_rmse = rmse(yva, np.clip(predict(model, Xva, cap, device), 0, None))
        history.append({"epoch": epoch, "egitim_rmse": float(np.sqrt(tot / n)) * cap, "val_rmse": val_rmse})
        if val_rmse < best - 1e-4:
            best, best_epoch, wait = val_rmse, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= fixed["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best, best_epoch, history


def run_dataset(name: str, args, grid: dict, fixed: dict, device):
    d, meta, cut_idx, fp = load_processed(args.processed_dir, name)
    cap = float(meta["config"]["rul_cap"])
    t0 = time.time()

    # ---- 1) Ayar seçimi: yalnızca eğitim + doğrulama (seçim seed'i 42, temel modellerle aynı)
    grid_rows, best, best_score = [], None, np.inf
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        _, score, ep, _ = train_lstm(d, params, fixed, SEARCH_SEED, cap, device)
        grid_rows.append({"dataset": name, "model": MODEL_NAME, "params": json.dumps(params),
                          "en_iyi_epoch": ep, "val_rmse_tum_pencereler": round(score, 3)})
        print(f"  [{name}] ayar {params}: doğrulama RMSE {score:.2f} (epoch {ep})")
        if score < best_score:
            best, best_score = params, score

    # ---- 2) Seçilen ayarla 3 seed ve 3) resmî test (yalnızca bu adımda)
    per_seed, preds, hist0 = [], None, None
    for s in args.seeds:
        model, _, ep, hist = train_lstm(d, best, fixed, s, cap, device)
        row = {"epoch": ep}
        for split, X, y in (("val", d["X_val"][cut_idx], d["y_val"][cut_idx]),
                            ("test", d["X_test"], d["y_test"])):
            p = np.clip(predict(model, X.astype(np.float32), cap, device), 0, None)
            for k, v in all_metrics(y, p).items():
                row[f"{split}_{k}"] = v
            if split == "test" and preds is None:
                preds, hist0 = (y, p), hist
        per_seed.append(row)
    df = pd.DataFrame(per_seed)
    res = {"dataset": name, "model": MODEL_NAME, "params": json.dumps({**best, **fixed}),
           "secim_val_rmse_tum_pencereler": round(best_score, 3), "n_seed": len(args.seeds),
           "sure_sn": round(time.time() - t0, 1), "protokol_izi": fp}
    for c in df.columns:
        if c == "epoch":
            continue
        res[f"{c}_ort"] = df[c].mean()
        res[f"{c}_std"] = df[c].std(ddof=1) if len(df) > 1 else np.nan
    res["epoch_ort"] = df["epoch"].mean()
    print(f"  [{name}] LSTM seçilen {best}  test RMSE={res['test_RMSE_ort']:.2f}  ({res['sure_sn']} sn)")
    return grid_rows, res, preds, hist0, meta


def plot(name, preds, hist, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    h = pd.DataFrame(hist)
    axes[0].plot(h["epoch"], h["egitim_rmse"], label="Eğitim")
    axes[0].plot(h["epoch"], h["val_rmse"], label="Doğrulama (tüm pencereler)")
    axes[0].set(xlabel="Epoch", ylabel="RMSE (çevrim)", title=f"{name} LSTM öğrenme eğrisi (seed 0)")
    axes[0].legend(fontsize=8)
    y, p = preds
    lim = max(y.max(), p.max()) + 5
    axes[1].scatter(y, p, s=12, alpha=0.7)
    axes[1].plot([0, lim], [0, lim], "k--", lw=1)
    axes[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Gerçek RUL (125'te kırpılmış)", ylabel="Tahmin RUL",
                title=f"Resmî test, motor başına son pencere (RMSE {rmse(y, p):.1f})")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_lstm.png", dpi=130)
    plt.close(fig)


def write_report(results: pd.DataFrame, fixed: dict, args, out: Path):
    def f(r, s, k):
        m, sd = r[f"{s}_{k}_ort"], r[f"{s}_{k}_std"]
        dg = 1 if k == "NASA" else 2
        return f"{m:.{dg}f}" if pd.isna(sd) else f"{m:.{dg}f} ± {sd:.{dg}f}"

    lines = ["# LSTM", "", "Komut: `python run_lstm.py` · Karşılaştırma: [`karsilastirma.md`](karsilastirma.md)", "",
             "| Veri seti | Seçilen ayar | Seçim RMSE | Doğrulama RMSE | Doğrulama MAE | Doğrulama NASA "
             "| Test RMSE | Test MAE | Test NASA | Ort. epoch |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in results.iterrows():
        p = json.loads(r["params"])
        lines.append(f"| {r['dataset']} | hidden={p['hidden']}, katman={p['layers']} | "
                     f"{r['secim_val_rmse_tum_pencereler']:.2f} | "
                     + " | ".join(f(r, s, k) for s in ("val", "test") for k in ("RMSE", "MAE", "NASA"))
                     + f" | {r['epoch_ort']:.0f} |")
    lines += ["", f"RUL 125 çevrimde kırpıldı. {len(args.seeds)} seed ({', '.join(map(str, args.seeds))}) ortalaması ± std.",
              "", "## Ayarlar", "",
              f"- Izgara: hidden ∈ {GRID['hidden']} × katman ∈ {GRID['layers']}; seçim ölçütü: {SELECTION_METRIC}.",
              f"- Sabit: dropout {fixed['dropout']}, Adam lr {fixed['lr']}, batch {fixed['batch']}, en çok "
              f"{fixed['max_epochs']} epoch, erken durdurma sabrı {fixed['patience']} epoch (doğrulama RMSE).",
              "- Girdi: 30 çevrimlik ham (normalize) pencere — özet özellik yok. Hedef eğitimde 125'e bölünür.",
              f"- Doğrulama metrikleri: doğrulama motoru başına {VAL_CUTS} rastgele kesim (seed {SEARCH_SEED}), "
              "temel modellerle aynı kesimler.",
              "- Resmî test seti seçimde ve erken durdurmada kullanılmadı.", "",
              "Denenen ayarlar: [`lstm_izgara.csv`](lstm_izgara.csv) · Grafikler: `lstm/FD00x_lstm.png`"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="LSTM (13 Aralık)")
    p.add_argument("--processed-dir", default="data/processed", type=Path)
    p.add_argument("--report-dir", default="reports", type=Path)
    p.add_argument("--datasets", nargs="+", default=["FD001", "FD002"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--quick", action="store_true", help="küçük ızgara, 3 epoch (yalnızca test amaçlı)")
    args = p.parse_args(argv)

    try:
        import torch
    except ImportError:
        print("HATA: PyTorch kurulu değil. 'pip install torch' (Colab'da hazır gelir).", file=sys.stderr)
        return 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")
    grid, fixed = (QUICK_GRID, QUICK_FIXED) if args.quick else (GRID, FIXED)

    fig_dir = args.report_dir / "lstm"
    fig_dir.mkdir(parents=True, exist_ok=True)
    all_grid, all_res = [], []
    for name in args.datasets:
        print(f"[{name}] LSTM eğitiliyor...")
        try:
            g, r, preds, hist, _ = run_dataset(name, args, grid, fixed, device)
        except FileNotFoundError as e:
            print(f"HATA: {e}", file=sys.stderr)
            return 2
        all_grid += g
        all_res.append(r)
        plot(name, preds, hist, fig_dir)

    results = pd.DataFrame(all_res)
    results.round(4).to_csv(args.report_dir / "lstm.csv", index=False)
    pd.DataFrame(all_grid).to_csv(args.report_dir / "lstm_izgara.csv", index=False)
    write_report(results, fixed, args, args.report_dir / "lstm.md")
    print("\nTamam. Tablo: reports/lstm.md — şimdi 'python run_compare.py'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
