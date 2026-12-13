"""13 Aralık teslimi — LSTM ve temel modellerin karşılaştırması:  python run_compare.py

Önce: run_pipeline.py → run_baselines.py → run_lstm.py
Kurallar (danışman geri bildirimi, 6 Aralık):
  - Aynı motor ayrımı, aynı doğrulama kesim noktaları, aynı seçim ölçütü → protokol izi
    tüm satırlarda aynı değilse betik durur.
  - Seçim yalnızca doğrulamada; resmî test sonuçları ayrı sütunlarda, sadece raporlama için.
  - Tabloda RUL'un 125 çevrimde kırpıldığı yazılır.
  - Göreli farkı %1'in altında kalan modeller eşdeğer sayılır; üstünlük olarak yorumlanmaz.
Çıktı: reports/karsilastirma.md, reports/karsilastirma.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol import EQUIVALENCE_TOL, SELECTION_METRIC, VAL_CUTS, load_processed, relative_diff

SEL = "secim_val_rmse_tum_pencereler"


def fmt(r, s, k):
    m, sd = r[f"{s}_{k}_ort"], r.get(f"{s}_{k}_std", np.nan)
    dg = 1 if k == "NASA" else 2
    return f"{m:.{dg}f}" if pd.isna(sd) else f"{m:.{dg}f} ± {sd:.{dg}f}"


def check_protocol(df: pd.DataFrame, processed_dir: Path) -> list[str]:
    """Her veri setinde tüm modellerin protokol izi aynı mı? İşlenmiş veri varsa onunla da aynı mı?"""
    errors = []
    if "protokol_izi" not in df.columns or df["protokol_izi"].isna().any():
        return ["Bazı sonuçlarda protokol izi yok: 'python run_baselines.py' ve 'python run_lstm.py' "
                "komutlarını güncel kodla yeniden çalıştırın."]
    for ds, g in df.groupby("dataset", sort=False):
        izler = set(g["protokol_izi"])
        if len(izler) > 1:
            errors.append(f"{ds}: modeller farklı protokolle çalıştırılmış ({', '.join(sorted(izler))}).")
        try:
            _, _, _, fp = load_processed(processed_dir, ds)
            if fp not in izler:
                errors.append(f"{ds}: sonuçlar güncel veri hattıyla eşleşmiyor (iz {fp}); modelleri yeniden çalıştırın.")
        except FileNotFoundError:
            pass  # işlenmiş veri yoksa yalnızca sonuçlar arası tutarlılık denetlenir
    return errors


def verdict(a_name, a, b_name, b, a_std=np.nan, b_std=np.nan) -> str:
    """a, b: aynı metrik (küçük iyi). Fark %1'in altındaysa eşdeğer."""
    lo, hi = (a_name, a), (b_name, b)
    if b < a:
        lo, hi = hi, lo
    rel = relative_diff(lo[1], hi[1])
    if rel < EQUIVALENCE_TOL:
        return (f"fark %{rel * 100:.2f} (< %{EQUIVALENCE_TOL * 100:.0f}) → **eşdeğer**; "
                "üstünlük olarak yorumlanmaz")
    text = f"{lo[0]} %{rel * 100:.2f} daha düşük ({lo[1]:.2f} vs {hi[1]:.2f})"
    if rel < 1.5 * EQUIVALENCE_TOL:
        text += f"; %{EQUIVALENCE_TOL * 100:.0f} sınırına çok yakın, güçlü üstünlük olarak yorumlanmamalı"
    spread = np.nansum([a_std, b_std])
    if spread and abs(a - b) <= spread:
        text += f"; ancak fark seed değişkenliği (±{spread:.2f}) içinde, kesin üstünlük denmemeli"
    return text


def build_report(df: pd.DataFrame, cap: int) -> list[str]:
    L = ["# Karşılaştırma — LSTM ve temel modeller", "",
         "Komut: `python run_compare.py` · Protokol: [`docs/degerlendirme_protokolu.md`]"
         "(../docs/degerlendirme_protokolu.md)", "",
         f"Model seçimi yalnızca doğrulama setinde, tek ölçütle yapıldı: **{SELECTION_METRIC}**. "
         "Resmî test sonuçları ayrı sütunlardadır ve seçimde kullanılmadı.", ""]
    for ds, g in df.groupby("dataset", sort=False):
        g = g.sort_values(SEL).reset_index(drop=True)
        L += [f"## {ds}", "",
              f"*Tablo: {ds}, RUL {cap} çevrimde kırpılmıştır (eğitim hedefi ve değerlendirme etiketi). "
              "Satırlar seçim ölçütüne göre sıralıdır.*", "",
              "| Sıra | Model | Seçim: doğrulama RMSE (tüm pencereler) | Doğrulama RMSE | Doğrulama MAE "
              "| Doğrulama NASA | Test RMSE | Test MAE | Test NASA |",
              "|---|---|---|---|---|---|---|---|---|"]
        for i, r in g.iterrows():
            L.append(f"| {i + 1} | {r['model']} | {r[SEL]:.2f} | "
                     + " | ".join(fmt(r, s, k) for s in ("val", "test") for k in ("RMSE", "MAE", "NASA")) + " |")
        L += ["", f"Doğrulama sütunları: doğrulama motoru başına {VAL_CUTS} rastgele kesim (tüm modellerde aynı "
              f"kesimler). Test: resmî test, motor başına son pencere. Ridge tek çalıştırma; diğerleri 3 seed "
              f"ortalaması ± std. Protokol izi: `{g['protokol_izi'].iloc[0]}` (tüm satırlarda aynı).", ""]

        b = g.iloc[0]
        L.append(f"**Seçilen model (doğrulama):** {b['model']} (seçim RMSE {b[SEL]:.2f}).")
        # %1 kuralı: seçim ölçütünde birbirine %1'den yakın TÜM model çiftleri
        pairs = []
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                rel = relative_diff(g.loc[i, SEL], g.loc[j, SEL])
                if rel < EQUIVALENCE_TOL:
                    pairs.append(f"{g.loc[i, 'model']} – {g.loc[j, 'model']} (%{rel * 100:.2f})")
        if pairs:
            L.append("Seçim ölçütünde farkı %1'in altında kalan modeller **eşdeğer** kabul edilir; tablodaki "
                     "sıraları üstünlük olarak yorumlanmaz: " + ", ".join(pairs) + ".")
        L.append("")

        m = g.set_index("model")
        if "LSTM" in m.index and "XGBoost" in m.index:
            lx, xg = m.loc["LSTM"], m.loc["XGBoost"]
            L += ["**LSTM – XGBoost:**", "",
                  f"- Doğrulama (seçim ölçütü): " + verdict("LSTM", lx[SEL], "XGBoost", xg[SEL]),
                  f"- Doğrulama RMSE (kesimler): " + verdict("LSTM", lx["val_RMSE_ort"], "XGBoost", xg["val_RMSE_ort"],
                                                            lx["val_RMSE_std"], xg["val_RMSE_std"]),
                  f"- Resmî test RMSE (yalnızca raporlama): " + verdict("LSTM", lx["test_RMSE_ort"], "XGBoost",
                                                                         xg["test_RMSE_ort"], lx["test_RMSE_std"],
                                                                         xg["test_RMSE_std"]),
                  ""]
    L += ["## Notlar", "",
          f"- RUL etiketi parçalı doğrusaldır: `min(kalan çevrim, {cap})`. Test etiketleri de {cap}'te kırpıldı; "
          "bu yüzden sonuçlar kırpılmamış etiketle raporlanan "
          "çalışmalarla doğrudan karşılaştırılamaz.",
          f"- Göreli fark %{EQUIVALENCE_TOL * 100:.0f}'in altındaysa modeller eşdeğer sayıldı.",
          "- NASA skoru örnekler üzerinden toplamdır; doğrulama ve test örnek sayıları farklı olduğundan iki sütun "
          "birbiriyle değil, modeller kendi aralarında karşılaştırılmalıdır.",
          "- Ridge/RF/XGBoost pencere özetlerini (56 özellik), LSTM ham 30 çevrimlik pencereyi kullanır; "
          "pencereler, ayrımlar ve etiketler aynıdır."]
    return L


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="LSTM ve temel modellerin karşılaştırması")
    p.add_argument("--processed-dir", default="data/processed", type=Path)
    p.add_argument("--report-dir", default="reports", type=Path)
    args = p.parse_args(argv)

    files = [args.report_dir / "baselines.csv", args.report_dir / "lstm.csv"]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print(f"HATA: {', '.join(missing)} yok. Önce run_baselines.py ve run_lstm.py çalıştırın.", file=sys.stderr)
        return 2
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    errors = check_protocol(df, args.processed_dir)
    if errors:
        for e in errors:
            print("HATA: " + e, file=sys.stderr)
        return 3

    cap = 125
    meta_path = args.processed_dir / df["dataset"].iloc[0] / "meta.json"
    if meta_path.exists():
        import json
        cap = json.loads(meta_path.read_text(encoding="utf-8"))["config"]["rul_cap"]

    cols = ["dataset", "model", SEL] + [f"{s}_{k}_{a}" for s in ("val", "test")
                                        for k in ("RMSE", "MAE", "NASA") for a in ("ort", "std")] + ["protokol_izi"]
    df[cols].round(4).to_csv(args.report_dir / "karsilastirma.csv", index=False)
    (args.report_dir / "karsilastirma.md").write_text("\n".join(build_report(df, cap)) + "\n", encoding="utf-8")
    print(df[["dataset", "model", SEL, "val_RMSE_ort", "test_RMSE_ort"]].round(2).to_string(index=False))
    print("\nTamam. Tablo: reports/karsilastirma.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
