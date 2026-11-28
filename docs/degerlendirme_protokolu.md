# Değerlendirme Protokolü

Bu protokol, projedeki **tüm modeller** (Ridge, Random Forest, XGBoost, LSTM) için aynen uygulanır.
Ayarlar `src/config.py` içindedir ve her çalıştırmada `data/processed/<FD>/meta.json` dosyasına kaydedilir.

## 1. Veri kümeleri

| Küme | Kaynak | Oran | Kullanım |
|---|---|---|---|
| Eğitim | `train_FDxxx.txt` | motorların %70'i | Model eğitimi; tüm ön işleme istatistiklerinin fit edildiği tek küme |
| Doğrulama | `train_FDxxx.txt` | motorların %15'i | Model seçimi, hiperparametre ayarı, erken durdurma |
| Kalibrasyon | `train_FDxxx.txt` | motorların %15'i | Yalnızca conformal tahmin aralıklarının kalibrasyonu (20 Aralık) |
| Resmî test | `test_FDxxx.txt` + `RUL_FDxxx.txt` | NASA'nın ayırdığı motorlar | **Sadece nihai raporlama.** Model seçimi veya ayar için kullanılmaz |

- Bölme **motor (unit) bazlıdır**: bir motorun tüm çevrimleri tek bir kümededir.
- Bölme `seed=42` ile sabittir; motor numaraları `data/processed/<FD>/splits.json` içinde kayıtlıdır.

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
- Doğrulamada iki görünüm raporlanır: tüm pencereler (`val`) ve motor başına son pencere (`val_last`, testle aynı biçim).

## 4. Metrikler

- **RMSE**, **MAE** ve **NASA skoru** (geç tahmin erken tahminden daha ağır cezalandırılır:
  d = tahmin − gerçek; d<0 ise e^(−d/13) − 1, d≥0 ise e^(d/10) − 1; motorlar üzerinden toplam).
- Sonuçlar her zaman **doğrulama** ve **resmî test** olarak ayrı sütunlarda verilir.
- Rastgelelik içeren modeller en az 3 seed ile çalıştırılıp ortalama ± std raporlanır.

## 5. Sızıntı kontrolü

`python run_pipeline.py` her çalıştığında 18 kontrol yapılır; sonuçlar `reports/leakage_<FD>.md` dosyasına yazılır.
Bir kontrol başarısız olursa hat hata koduyla durur.

## 6. Önceki sonuçlar hakkında not

Ara sunumdaki RF sonucu doğrulama ayrımı ve pencereleme olmadan elde edilmişti. Bu sonuç geçersiz sayılır ve
6 Aralık teslimine kadar bu protokolle yeniden üretilecektir.
