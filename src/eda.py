"""Keşifsel veri analizi (EDA). Grafikler ve özet tablo reports/eda/<FDxxx>/ altına yazılır.

Not: Tanımlayıcı istatistikler tüm eğitim dosyası üzerinden; sensör-RUL ilişkisi ve
normalize grafikler ise yalnızca eğitim motorları üzerinden hesaplanır.
Resmî test setinden sadece motor sayısı ve uzunluk bilgisi raporlanır.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import SENSOR_COLS  # noqa: E402


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_eda(name, cfg, train_raw, test_raw, train_cond, train_norm, kept, dropped, within_std,
            out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    life = train_raw.groupby("unit")["cycle"].max()
    test_len = test_raw.groupby("unit")["cycle"].max()

    # 1) Motor ömür dağılımı
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(life, bins=20, color="#4C72B0", edgecolor="white")
    ax.set(title=f"{name} – eğitim motoru ömürleri", xlabel="Arızaya kadar çevrim", ylabel="Motor sayısı")
    _save(fig, out_dir / "omur_dagilimi.png")

    # 2) Sensörlerin koşul içi std'si (seçim gerekçesi)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    vals = [within_std[s] for s in SENSOR_COLS]
    colors = ["#4C72B0" if s in kept else "#C44E52" for s in SENSOR_COLS]
    ax.bar(SENSOR_COLS, np.maximum(vals, 1e-6), color=colors)
    ax.axhline(cfg.const_std_threshold, color="black", ls="--", lw=1, label="eşik")
    ax.set_yscale("log")
    ax.set(title=f"{name} – koşul içi sensör std (kırmızı: atılan)", ylabel="std (log)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=60)
    _save(fig, out_dir / "sensor_std.png")

    # 3) Normalize sensörlerin RUL ile korelasyonu (eğitim motorları)
    corr = train_norm[kept + ["rul"]].corr(method="spearman")["rul"].drop("rul").sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(corr.index, corr.values, color="#55A868")
    ax.set(title=f"{name} – sensörlerin RUL ile Spearman korelasyonu", xlabel="ρ")
    _save(fig, out_dir / "sensor_rul_korelasyon.png")

    # 4) Örnek motorlarda sensör gidişatı (RUL'e karşı, normalize)
    rng = np.random.default_rng(cfg.seed)
    sample_units = rng.choice(train_norm["unit"].unique(), size=min(5, train_norm["unit"].nunique()),
                              replace=False)
    ncols = 4
    nrows = int(np.ceil(len(kept) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.4 * nrows), squeeze=False)
    for ax, s in zip(axes.flat, kept):
        for u in sample_units:
            g = train_norm[train_norm["unit"] == u]
            ax.plot(g["rul_raw"], g[s], lw=0.8)
        ax.invert_xaxis()
        ax.set_title(s, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(kept):]:
        ax.axis("off")
    fig.suptitle(f"{name} – 5 örnek motorda normalize sensörler (x: kalan ömür)", fontsize=11)
    _save(fig, out_dir / "sensor_gidisati.png")

    # 5) Çalışma koşulları (yalnızca çok koşullu setlerde)
    cond_counts = train_cond["cond"].value_counts().sort_index()
    if cond_counts.size > 1:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sc = ax.scatter(train_cond["op1"], train_cond["op2"], c=train_cond["cond"], s=3, cmap="tab10")
        ax.set(title=f"{name} – çalışma koşulu kümeleri", xlabel="op1 (irtifa)", ylabel="op2 (Mach)")
        fig.colorbar(sc, ax=ax, label="koşul")
        _save(fig, out_dir / "calisma_kosullari.png")

    # 6) Veri kalitesi (eksik değer, tekrar satır, döngü sırası)
    def quality(df):
        broken = df.groupby("unit")["cycle"].apply(
            lambda c: c.iloc[0] != 1 or bool((c.diff().dropna() != 1).any())).sum()
        return int(df.isna().sum().sum()), int(df.duplicated().sum()), int(broken)

    q_tr, q_te = quality(train_raw), quality(test_raw)

    # 7) Özet tablo
    short = int((test_len < cfg.window).sum())
    summary = [
        f"# EDA özeti — {name}", "",
        "| Bilgi | Değer |", "|---|---|",
        f"| Veri kalitesi — eğitim (eksik / tekrar satır / döngü sırası bozuk motor) | "
        f"{q_tr[0]} / {q_tr[1]} / {q_tr[2]} |",
        f"| Veri kalitesi — test (eksik / tekrar satır / döngü sırası bozuk motor) | "
        f"{q_te[0]} / {q_te[1]} / {q_te[2]} |",
        f"| Eğitim dosyası motor / satır | {train_raw['unit'].nunique()} / {len(train_raw)} |",
        f"| Eğitim ömrü min / ort / maks (çevrim) | {life.min()} / {life.mean():.1f} / {life.max()} |",
        f"| Resmî test motor sayısı | {test_raw['unit'].nunique()} |",
        f"| Test gözlem uzunluğu min / ort / maks | {test_len.min()} / {test_len.mean():.1f} / {test_len.max()} |",
        f"| Pencereden ({cfg.window}) kısa test motoru (baştan doldurulan) | {short} |",
        f"| Çalışma koşulu sayısı | {cond_counts.size} |",
        f"| Koşul başına satır (eğitim motorları) | {', '.join(f'{k}:{v}' for k, v in cond_counts.items())} |",
        f"| Kullanılan sensörler ({len(kept)}) | {', '.join(kept)} |",
        f"| Atılan sensörler ({len(dropped)}) | {', '.join(dropped) or '-'} |",
        "", "## RUL ile en ilişkili sensörler (Spearman, eğitim motorları)", "",
        "| Sensör | ρ |", "|---|---|",
    ]
    for s, r in corr.reindex(corr.abs().sort_values(ascending=False).index).head(8).items():
        summary.append(f"| {s} | {r:.3f} |")
    summary += ["", "## Grafikler", "",
                "- `omur_dagilimi.png` — eğitim motoru ömürleri",
                "- `sensor_std.png` — sensör seçim gerekçesi",
                "- `sensor_rul_korelasyon.png` — sensör–RUL ilişkisi",
                "- `sensor_gidisati.png` — örnek motorlarda bozulma eğilimi"]
    if cond_counts.size > 1:
        summary.append("- `calisma_kosullari.png` — KMeans ile bulunan çalışma koşulları")
    (out_dir / "eda_ozet.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return {"short_test_units": short, "n_conditions": int(cond_counts.size)}
