# Temel modeller — Ridge, Random Forest, XGBoost

Komut: `python run_baselines.py` · Protokol: [`docs/degerlendirme_protokolu.md`](../docs/degerlendirme_protokolu.md)

## Sonuç tablosu

| Veri seti | Model | Doğrulama RMSE | Doğrulama MAE | Doğrulama NASA | Test RMSE | Test MAE | Test NASA |
|---|---|---|---|---|---|---|---|
| FD001 | Ridge | 16.22 | 13.05 | 337.5 | 15.25 | 12.35 | 420.7 |
| FD001 | Random Forest | 12.69 ± 0.20 | 8.60 ± 0.10 | 264.2 ± 16.7 | 11.78 ± 0.12 | 8.97 ± 0.05 | 220.6 ± 4.8 |
| FD001 | XGBoost | 13.26 ± 0.08 | 9.25 ± 0.14 | 281.3 ± 4.2 | 12.06 ± 0.27 | 9.12 ± 0.33 | 227.2 ± 15.0 |
| FD002 | Ridge | 17.37 | 13.85 | 1265.5 | 16.72 | 13.38 | 1370.3 |
| FD002 | Random Forest | 16.17 ± 0.10 | 11.92 ± 0.06 | 1294.6 ± 96.3 | 14.00 ± 0.15 | 10.17 ± 0.08 | 923.2 ± 45.1 |
| FD002 | XGBoost | 15.98 ± 0.14 | 11.90 ± 0.14 | 1254.3 ± 51.3 | 14.18 ± 0.03 | 10.45 ± 0.00 | 901.2 ± 11.4 |

*RUL 125 çevrimde kırpılmıştır (eğitim hedefi ve değerlendirme etiketi).*

Değerler: Ridge tek çalıştırma; Random Forest ve XGBoost 3 seed (0, 1, 2) ortalaması ± standart sapma.

## Seçilen model

Model seçimi, hiperparametre seçimiyle aynı ölçütle yapılır: doğrulama RMSE (tüm doğrulama pencereleri). Test sonucu yalnızca seçilen modelin nihai başarımını raporlamak içindir.

- **FD001:** XGBoost — seçim RMSE 12.95 → resmî test RMSE 12.06, MAE 9.12, NASA 227.2. İkinci sıradaki Random Forest ile fark %1'den küçük (13.01); iki model pratikte eşdeğerdir.
- **FD002:** XGBoost — seçim RMSE 15.61 → resmî test RMSE 14.18, MAE 10.45, NASA 901.2

## Seçilen hiperparametreler

| Veri seti | Model | Seçilen ayar | Seçim ölçütü: doğrulama RMSE (tüm pencereler) | Süre (sn) |
|---|---|---|---|---|
| FD001 | Ridge | `{"alpha": 100.0}` | 17.59 | 0.1 |
| FD001 | Random Forest | `{"max_depth": 20, "min_samples_leaf": 8}` | 13.01 | 128.8 |
| FD001 | XGBoost | `{"max_depth": 3, "n_estimators": 300}` | 12.95 | 14.8 |
| FD002 | Ridge | `{"alpha": 100.0}` | 17.88 | 0.2 |
| FD002 | Random Forest | `{"max_depth": 20, "min_samples_leaf": 8}` | 16.02 | 377.8 |
| FD002 | XGBoost | `{"max_depth": 3, "n_estimators": 300}` | 15.61 | 24.1 |

Denenen tüm ayarlar: [`baselines_izgara.csv`](baselines_izgara.csv)

## Değerlendirme ayrıntıları

- **FD001:** 12878 eğitim penceresi, 56 özellik; doğrulama 15 motor × 5 kesim = 75 örnek; resmî test 100 motor.
- **FD002:** 32193 eğitim penceresi, 56 özellik; doğrulama 39 motor × 5 kesim = 195 örnek; resmî test 259 motor.
- **Girdi:** 30 çevrimlik pencerelerden sensör başına 4 özet (son değer, ortalama, std, eğim).
- **Ayar seçimi:** yalnızca doğrulama motorlarında, tüm doğrulama pencereleri üzerinden RMSE ile. Resmî test seti seçimde hiç kullanılmadı.
- **Doğrulama metrikleri:** doğrulama motorları arızaya kadar çalıştığı için (son pencerede RUL hep 0), resmî test setindeki gibi rastgele kesilmiş motorları taklit etmek üzere her doğrulama motoru 5 rastgele noktadan kesildi (seed 42); metrikler bu kesim noktalarındaki pencerelerden hesaplandı.
- **Test metrikleri:** resmî test setinde motor başına son pencere (C-MAPSS standardı).
- **Etiket:** gerçek RUL 125 çevrimde kırpıldı (eğitim hedefiyle aynı). Tahminler 0'ın altına düşerse 0'a çekildi.
- **NASA skoru:** örnekler üzerinden toplam; doğrulama ve test örnek sayıları farklı olduğundan iki sütun birbiriyle değil, modeller kendi aralarında karşılaştırılmalıdır.

## Grafikler

- `baselines/FD001_tahmin_gercek.png` — test tahmini ve gerçek RUL
- `baselines/FD001_motor_sirali.png` — test motorları gerçek RUL'e göre sıralı
- `baselines/FD002_tahmin_gercek.png` — test tahmini ve gerçek RUL
- `baselines/FD002_motor_sirali.png` — test motorları gerçek RUL'e göre sıralı
