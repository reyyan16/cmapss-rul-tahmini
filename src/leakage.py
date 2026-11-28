"""Veri sızıntısı kontrolleri. Herhangi biri başarısız olursa hat durur."""
import json
from pathlib import Path

import numpy as np

from .preprocess import ConditionScaler
from .split import split_units


def run_checks(name, cfg, splits, all_train_units, test_units, assigner, scaler,
               df_by_split, windows):
    checks = []

    def add(title, ok, detail=""):
        checks.append({"kontrol": title, "sonuc": "GECTI" if ok else "KALDI", "detay": detail})

    tr, va, ca = (set(splits[k]) for k in ("train", "val", "cal"))

    # 1) Motor kümeleri ayrık mı?
    add("Eğitim ∩ doğrulama motorları boş", not (tr & va), f"kesişim={sorted(tr & va)}")
    add("Eğitim ∩ kalibrasyon motorları boş", not (tr & ca), f"kesişim={sorted(tr & ca)}")
    add("Doğrulama ∩ kalibrasyon motorları boş", not (va & ca), f"kesişim={sorted(va & ca)}")
    add("Bölmeler tüm eğitim dosyası motorlarını kapsıyor",
        (tr | va | ca) == set(all_train_units),
        f"train={len(tr)}, val={len(va)}, cal={len(ca)}, toplam={len(set(all_train_units))}")

    # 2) Bölme tekrarlanabilir mi?
    again = split_units(all_train_units, cfg.val_frac, cfg.cal_frac, cfg.seed)
    add("Aynı seed ile bölme aynı sonucu veriyor", again == splits, f"seed={cfg.seed}")

    # 3) Fit işlemleri sadece eğitim motorlarında mı yapıldı?
    add("Çalışma koşulu kümelemesi sadece eğitim motorlarında fit edildi",
        set(assigner.fit_units) == tr and assigner.fit_rows == len(df_by_split["train"]),
        f"fit_rows={assigner.fit_rows}")
    add("Normalizasyon istatistikleri sadece eğitim motorlarında fit edildi",
        set(scaler.fit_units) == tr and scaler.fit_rows == len(df_by_split["train"]),
        f"fit_rows={scaler.fit_rows}")

    # 4) Kaydedilen istatistikler eğitim satırlarından yeniden hesaplanınca aynı mı?
    #    (normalizasyon öncesi ham eğitim verisi ile)
    raw_train = df_by_split["train_raw"]
    ref = ConditionScaler(scaler.features).fit(raw_train)
    same = all(np.allclose(ref.mean[c], scaler.mean[c]) and np.allclose(ref.std[c], scaler.std[c])
               for c in scaler.mean)
    add("Normalizasyon istatistikleri eğitim satırlarından birebir yeniden üretiliyor", same)

    # 5) Test dosyası hiçbir fit işlemine girmedi
    add("Resmî test motorları hiçbir fit işleminde kullanılmadı",
        assigner.fit_rows == scaler.fit_rows == len(df_by_split["train"]),
        "test yalnızca transform + son pencere")

    # 6) Pencereler doğru kümeye ait mi?
    for key, allowed in (("train", tr), ("val", va), ("cal", ca)):
        u = set(np.unique(windows[key]["unit"]).tolist())
        add(f"{key} pencereleri yalnızca {key} motorlarından", u <= allowed, f"motor sayısı={len(u)}")
    add("Test: motor başına tam 1 pencere",
        len(windows["test"]["unit"]) == len(test_units)
        and set(windows["test"]["unit"].tolist()) == set(test_units),
        f"pencere={len(windows['test']['unit'])}, test motoru={len(test_units)}")

    # 7) Etiket aralığı
    for key in ("train", "val", "cal", "test"):
        y = windows[key]["rul"]
        add(f"{key} etiketleri [0, {cfg.rul_cap}] aralığında",
            float(y.min()) >= 0 and float(y.max()) <= cfg.rul_cap,
            f"min={y.min():.0f}, max={y.max():.0f}")

    # 8) NaN yok
    add("Pencerelerde NaN / sonsuz değer yok",
        all(np.isfinite(windows[k]["X"]).all() for k in windows))

    return checks


def write_report(name, checks, report_dir: Path):
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"leakage_{name}.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Sızıntı kontrolü — {name}", "", "| # | Kontrol | Sonuç | Detay |", "|---|---|---|---|"]
    for i, c in enumerate(checks, 1):
        lines.append(f"| {i} | {c['kontrol']} | {c['sonuc']} | {c['detay']} |")
    n_fail = sum(c["sonuc"] == "KALDI" for c in checks)
    lines += ["", f"**Toplam:** {len(checks)} kontrol, {n_fail} başarısız."]
    (report_dir / f"leakage_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_fail
