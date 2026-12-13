# C-MAPSS Uçak Motoru Kalan Faydalı Ömür (RUL) Tahmini

Bilgisayar Projesi I — Reyyan Berat Duman, Beyza Erbay (Biruni Üniversitesi, Bilgisayar Mühendisliği)
Danışman: Prof. Dr. Güray Yılmaz

NASA C-MAPSS turbofan motor verisiyle (FD001, FD002) kalan faydalı ömür tahmini.

| Teslim | İçerik | Komut | Sonuç |
|---|---|---|---|
| 29 Kasım | Veri hattı, EDA, motor bazlı bölmeler, sızıntı kontrolü | `python run_pipeline.py` | `reports/pipeline_ozet.md` |
| 6 Aralık | Ridge, Random Forest, XGBoost karşılaştırması | `python run_baselines.py` | [`reports/baselines.md`](reports/baselines.md) |
| 13 Aralık | LSTM ve temel modellerle karşılaştırma | `python run_lstm.py` → `python run_compare.py` | [`reports/karsilastirma.md`](reports/karsilastirma.md) |

## Hızlı başlangıç

```bash
# 1) Ortam
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Veriyi data/raw/ klasörüne koyun (aşağıya bakın)

# 3) Veri hattı (29 Kasım)
python run_pipeline.py

# 4) Temel modeller (6 Aralık) — Colab'da ~3-5 dk
python run_baselines.py

# 5) LSTM ve karşılaştırma (13 Aralık) — Colab GPU ile ~10-15 dk
python run_lstm.py
python run_compare.py
```

Veri hattı bittiğinde `Tamam: tüm sızıntı kontrolleri geçti.`, temel modeller bittiğinde
`Tamam. Tablo: reports/baselines.md`, karşılaştırma bittiğinde `Tamam. Tablo: reports/karsilastirma.md` yazısını görmeniz gerekir.

Testler (sahte veriyle, gerçek veri gerekmez): `python -m pytest -q`

### Google Colab'da çalıştırma

Tek hücrede (veri NASA'dan indirilir, kurulum gerekmez):

```python
!git clone https://github.com/reyyan16/cmapss-rul-tahmini.git
%cd cmapss-rul-tahmini
!mkdir -p data/raw
!wget -q https://data.nasa.gov/docs/legacy/CMAPSSData.zip
!unzip -q -o CMAPSSData.zip -d CMAPSS
!cp CMAPSS/*_FD001.txt CMAPSS/*_FD002.txt data/raw/
!python run_pipeline.py
!python run_baselines.py
!python run_lstm.py
!python run_compare.py
```

LSTM için Colab'da *Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU* seçin (CPU'da da çalışır, daha yavaş).

## Veri

1. NASA'nın `CMAPSSData.zip` dosyasını indirin (data.nasa.gov üzerinde "CMAPSS Jet Engine Simulated Data").
2. Aşağıdaki dosyaları `data/raw/` klasörüne koyun:

```
data/raw/train_FD001.txt   data/raw/test_FD001.txt   data/raw/RUL_FD001.txt
data/raw/train_FD002.txt   data/raw/test_FD002.txt   data/raw/RUL_FD002.txt
```

Veri depoya eklenmez (`.gitignore`). Kaynak: A. Saxena, K. Goebel (2008), *Turbofan Engine Degradation
Simulation Data Set*, NASA Ames Prognostics Data Repository.

## Değerlendirme protokolü (özet)

Ayrıntılar: [`docs/degerlendirme_protokolu.md`](docs/degerlendirme_protokolu.md)

- Eğitim dosyasındaki motorlar **motor bazlı** ayrılır: %70 eğitim, %15 doğrulama, %15 kalibrasyon (seed=42).
- Çalışma koşulu kümelemesi, sensör seçimi ve normalizasyon **yalnızca eğitim motorlarında** fit edilir.
- Model seçimi ve ayar **doğrulama** kümesinde yapılır. **Resmî test seti yalnızca nihai raporlamada kullanılır.**
- Pencere: 30 çevrim, RUL tavanı: 125. Metrikler: RMSE, MAE, NASA skoru.

## Çıktılar

| Dosya | İçerik |
|---|---|
| `reports/pipeline_ozet.md` | Motor sayıları, pencere boyutları, sızıntı sonucu |
| `reports/bolmeler_FD00x.md` | Hangi motorun eğitim / doğrulama / kalibrasyon kümesinde olduğu |
| `reports/leakage_FD00x.md` | 18 maddelik sızıntı kontrol tablosu |
| `reports/eda/FD00x/eda_ozet.md` | EDA özeti + veri kalitesi + grafikler (ömür dağılımı, sensör seçimi, sensör–RUL ilişkisi, koşullar) |
| `reports/baselines.md` | Ridge / RF / XGBoost sonuç tablosu (RMSE, MAE, NASA; doğrulama ve test ayrı), seçilen ayarlar |
| `reports/baselines.csv`, `reports/baselines_izgara.csv` | Sonuçların ve denenen tüm ayarların CSV kopyası |
| `reports/baselines/` | Test tahmin–gerçek grafikleri |
| `reports/lstm.md`, `reports/lstm.csv`, `reports/lstm_izgara.csv` | LSTM sonuçları ve denenen ayarlar |
| `reports/lstm/` | LSTM öğrenme eğrisi ve test tahmin–gerçek grafiği |
| `reports/karsilastirma.md`, `reports/karsilastirma.csv` | Tüm modeller tek tabloda; seçim doğrulamada, test ayrı; LSTM–XGBoost farkı (%1 kuralı) |
| `data/processed/FD00x/windows.npz` | Model girdileri: `X_train, y_train, X_val, y_val, X_val_last, X_cal, X_test, y_test, y_raw_test, unit_*` |
| `data/processed/FD00x/tablo_*.csv` | Normalize edilmiş satır bazlı veri (tablo modelleri için) |
| `data/processed/FD00x/splits.json` | Bölmelerin makine tarafından okunan kopyası |
| `data/processed/FD00x/meta.json` | Ayarlar, seçilen sensörler, normalizasyon istatistikleri |

`windows.npz` kullanımı:

```python
import numpy as np
d = np.load("data/processed/FD001/windows.npz")
X_train, y_train = d["X_train"], d["y_train"]   # (pencere sayısı, 30, sensör sayısı)
X_test,  y_test  = d["X_test"],  d["y_test"]    # motor başına 1 pencere
```

Ridge / RF / XGBoost, pencerelerin özetlerini kullanır (`src/features.py`: sensör başına son değer,
ortalama, std, eğim).

## Ayarları değiştirme

```bash
python run_pipeline.py --window 40 --rul-cap 130 --seed 7
python run_pipeline.py --datasets FD001          # tek veri seti
python run_pipeline.py --help
```

## Depo yapısı

```
run_pipeline.py          tek komutla veri hattı (29 Kasım)
run_baselines.py         tek komutla temel modeller (6 Aralık)
run_lstm.py              LSTM (13 Aralık)
run_compare.py           LSTM ve temel modellerin karşılaştırması (13 Aralık)
src/protocol.py          ortak protokol: doğrulama kesimleri, seçim ölçütü, protokol izi
src/config.py            ayarlar
src/features.py          pencere özetleri (tablo modelleri için)
src/metrics.py           RMSE, MAE, NASA skoru
src/data_loader.py       ham dosyaları okuma
src/split.py             motor bazlı bölme
src/preprocess.py        RUL etiketi, çalışma koşulu, sensör seçimi, normalizasyon
src/windowing.py         kayan pencere
src/leakage.py           sızıntı kontrolleri
src/eda.py               EDA grafikleri ve özeti
tests/                   sahte veriyle uçtan uca test
docs/                    değerlendirme protokolü
```

## Takvim

| Tarih | Teslim | Sorumlu |
|---|---|---|
| 29 Kasım | Veri hattı, EDA, motor bazlı bölmeler, sızıntı kontrolü | Reyyan + Beyza |
| 6 Aralık | FD001/FD002: Ridge, RF, XGBoost; RMSE/MAE/NASA tek tabloda | Reyyan: Ridge, XGBoost · Beyza: RF, tablo |
| 13 Aralık | LSTM ve temel model karşılaştırması | Beyza: LSTM · Reyyan: karşılaştırma |
| 20 Aralık | Conformal aralıklar, koşul kayması deneyi, demo, rapor, final sunumu | Reyyan: conformal, rapor · Beyza: kayma, demo |
