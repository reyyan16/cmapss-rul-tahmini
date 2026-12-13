# Değerlendirme Protokolü

Bu protokol, projedeki **tüm modeller** (Ridge, Random Forest, XGBoost, LSTM) için aynen uygulanır.
Ortak kısımlar (doğrulama kesimleri, seçim ölçütü, eşdeğerlik eşiği) `src/protocol.py` içindedir.
Ayarlar `src/config.py` içindedir ve her çalıştırmada `data/processed/<FD>/meta.json` dosyasına kaydedilir.

## 1. Veri kümeleri

| Küme | Kaynak | Oran | Kullanım |
|---|---|---|---|
| Eğitim | `train_FDxxx.txt` | motorların %70'i | Model eğitimi; tüm ön işleme istatistiklerinin fit edildiği tek küme |
| Doğrulama | `train_FDxxx.txt` | motorların %15'i | Model seçimi, hiperparametre ayarı, erken durdurma |
| Kalibrasyon | `train_FDxxx.txt` | motorların %15'i | Yalnızca conformal tahmin aralıklarının kalibrasyonu (20 Aralık) |
| Resmî test | `test_FDxxx.txt` + `RUL_FDxxx.txt` | NASA'nın ayırdığı motorlar | **Sadece nihai raporlama.** Model seçimi veya ayar için kullanılmaz |

- Bölme **motor (unit) bazlıdır**: bir motorun tüm çevrimleri tek bir kümededir.
- Bölme `seed=42` ile sabittir; motor numaraları `reports/bolmeler_<FD>.md` dosyasında listelenir.

## 2. Ön işleme (fit: yalnızca eğitim motorları)

1. **Çalışma koşulu:** FD002'de op1–op3 ayarları KMeans (k=6) ile kümelenir. FD001 tek koşulludur.
2. **Sensör seçimi:** Koşul içi standart sapması 0,01'in altında kalan (sabit) sensörler atılır.
3. **Normalizasyon:** Her çalışma koşulu için ayrı z-skor (ortalama/std eğitim motorlarından).
4. Doğrulama, kalibrasyon ve test kümelerine yalnızca `transform` uygulanır.

## 3. Etiket ve pencereleme

- **RUL etiketi:** parçalı doğrusal, `min(kalan çevrim, 125)`.
- **Pencere:** 30 çevrim, adım 1; etiket pencerenin son çevrimindeki RUL değeridir.
- **Resmî test:** motor başına yalnızca son 30 çevrimlik pencere değerlendirilir. 30 çevrimden kısa
  motorlar, ilk satırın tekrarıyla baştan doldurulur (FD002'de bu tür motorlar vardır).
- **Doğrulama:** model seçimi tüm doğrulama pencereleri üzerinden RMSE ile yapılır. Doğrulama motorları
  arızaya kadar çalıştığından son pencerede RUL hep 0'dır; bu yüzden raporlanan doğrulama metrikleri,
  resmî testteki rastgele kesilmiş motorları taklit etmek için her doğrulama motorunun 5 rastgele kesim
  noktasındaki pencerelerden hesaplanır (seed 42).

## 4. Metrikler

- **RMSE**, **MAE** ve **NASA skoru** (geç tahmin erken tahminden daha ağır cezalandırılır:
  d = tahmin − gerçek; d<0 ise e^(−d/13) − 1, d≥0 ise e^(d/10) − 1; motorlar üzerinden toplam).
- Sonuçlar her zaman **doğrulama** ve **resmî test** olarak ayrı sütunlarda verilir.
- Rastgelelik içeren modeller en az 3 seed ile çalıştırılıp ortalama ± std raporlanır.

## 5. Sızıntı kontrolü

`python run_pipeline.py` her çalıştığında 18 kontrol yapılır; sonuçlar `reports/leakage_<FD>.md` dosyasına yazılır.
Bir kontrol başarısız olursa hat hata koduyla durur.

## 6. Temel modeller (6 Aralık)

- **Girdi:** her 30 çevrimlik pencereden sensör başına 4 özet (son değer, ortalama, std, eğim) → 56 özellik.
  Bu dönüşümün veriden öğrenilen parametresi yoktur.
- **Ayar ızgaraları:** Ridge `alpha ∈ {0.1, 1, 10, 100}`; RF `max_depth ∈ {10, 20}` × `min_samples_leaf ∈ {2, 8}`
  (100 ağaç); XGBoost `max_depth ∈ {3, 5}` × `n_estimators ∈ {300, 600}` (öğrenme oranı 0,05).
- Seçilen ayarla RF ve XGBoost 3 seed (0, 1, 2) ile yeniden eğitilir; test seti yalnızca bu adımda kullanılır.
- Komut: `python run_baselines.py` → `reports/baselines.md`

## 7. LSTM ve karşılaştırma (13 Aralık)

- **Aynı protokol:** LSTM aynı `windows.npz` dosyasını kullanır → aynı motor ayrımı, pencere (30) ve RUL tavanı (125).
  Doğrulama kesimleri ve seçim ölçütü `src/protocol.py` içinde tanımlıdır ve tüm modellerde ortaktır.
- **Girdi:** ham (normalize) 30 çevrimlik pencere; özet özellik yok.
- **Ayar ızgarası:** gizli boyut ∈ {32, 64} × katman ∈ {1, 2}; dropout 0,2, Adam (lr 0,001), batch 256,
  en çok 60 epoch, erken durdurma sabrı 8 epoch.
- **Seçim ve erken durdurma:** doğrulama RMSE (tüm doğrulama pencereleri) — temel modellerle aynı ölçüt.
  Seçilen ayar 3 seed (0, 1, 2) ile yeniden eğitilir; test seti yalnızca bu adımda kullanılır.
- **Protokol izi:** her sonuç satırına motor ayrımı + doğrulama kesimleri + pencere + RUL tavanı + seçim ölçütünden
  üretilen kısa bir iz yazılır. `run_compare.py`, izler farklıysa tabloyu üretmeden durur.
- **Yorum kuralı:** iki model arasındaki göreli fark %1'in altındaysa modeller **eşdeğer** sayılır; üstünlük
  olarak yorumlanmaz. Fark seed standart sapmaları içinde kalıyorsa bu da ayrıca belirtilir.
- Komut: `python run_lstm.py` → `python run_compare.py` → `reports/karsilastirma.md`

## 8. Önceki sonuçlar hakkında not

Ara sunumdaki RF sonucu doğrulama ayrımı ve pencereleme olmadan elde edilmişti. Bu sonuç geçersiz sayılmış,
yerine bu protokolle üretilen `reports/baselines.md` sonuçları geçmiştir.
