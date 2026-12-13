# Karşılaştırma — LSTM ve temel modeller

Komut: `python run_compare.py` · Protokol: [`docs/degerlendirme_protokolu.md`](../docs/degerlendirme_protokolu.md)

Model seçimi yalnızca doğrulama setinde, tek ölçütle yapıldı: **doğrulama RMSE (tüm doğrulama pencereleri)**. Resmî test sonuçları ayrı sütunlardadır ve seçimde kullanılmadı.

## FD001

*Tablo: FD001, RUL 125 çevrimde kırpılmıştır (eğitim hedefi ve değerlendirme etiketi). Satırlar seçim ölçütüne göre sıralıdır.*

| Sıra | Model | Seçim: doğrulama RMSE (tüm pencereler) | Doğrulama RMSE | Doğrulama MAE | Doğrulama NASA | Test RMSE | Test MAE | Test NASA |
|---|---|---|---|---|---|---|---|---|
| 1 | LSTM | 12.66 | 14.62 ± 0.47 | 10.07 ± 0.32 | 406.4 ± 128.7 | 14.10 ± 0.24 | 10.48 ± 0.26 | 335.1 ± 37.3 |
| 2 | XGBoost | 12.95 | 13.26 ± 0.08 | 9.25 ± 0.14 | 281.3 ± 4.2 | 12.06 ± 0.27 | 9.12 ± 0.33 | 227.2 ± 15.0 |
| 3 | Random Forest | 13.01 | 12.69 ± 0.20 | 8.60 ± 0.10 | 264.2 ± 16.7 | 11.78 ± 0.12 | 8.97 ± 0.05 | 220.6 ± 4.8 |
| 4 | Ridge | 17.59 | 16.22 | 13.05 | 337.5 | 15.25 | 12.35 | 420.7 |

Doğrulama sütunları: doğrulama motoru başına 5 rastgele kesim (tüm modellerde aynı kesimler). Test: resmî test, motor başına son pencere. Ridge tek çalıştırma; diğerleri 3 seed ortalaması ± std. Protokol izi: `02ffb33d3e8f` (tüm satırlarda aynı).

**Seçilen model (doğrulama):** LSTM (seçim RMSE 12.66).
Seçim ölçütünde farkı %1'in altında kalan modeller **eşdeğer** kabul edilir; tablodaki sıraları üstünlük olarak yorumlanmaz: XGBoost – Random Forest (%0.49).

**LSTM – XGBoost:**

- Doğrulama (seçim ölçütü): LSTM %2.25 daha düşük (12.66 vs 12.95)
- Doğrulama RMSE (kesimler): XGBoost %10.25 daha düşük (13.26 vs 14.62)
- Resmî test RMSE (yalnızca raporlama): XGBoost %16.86 daha düşük (12.06 vs 14.10)

## FD002

*Tablo: FD002, RUL 125 çevrimde kırpılmıştır (eğitim hedefi ve değerlendirme etiketi). Satırlar seçim ölçütüne göre sıralıdır.*

| Sıra | Model | Seçim: doğrulama RMSE (tüm pencereler) | Doğrulama RMSE | Doğrulama MAE | Doğrulama NASA | Test RMSE | Test MAE | Test NASA |
|---|---|---|---|---|---|---|---|---|
| 1 | XGBoost | 15.61 | 15.98 ± 0.14 | 11.90 ± 0.14 | 1254.3 ± 51.3 | 14.18 ± 0.03 | 10.45 ± 0.00 | 901.2 ± 11.4 |
| 2 | LSTM | 15.77 | 16.06 ± 0.23 | 12.03 ± 0.30 | 1035.4 ± 23.6 | 14.38 ± 0.07 | 10.66 ± 0.08 | 938.3 ± 2.7 |
| 3 | Random Forest | 16.02 | 16.17 ± 0.10 | 11.92 ± 0.06 | 1294.6 ± 96.3 | 14.00 ± 0.15 | 10.17 ± 0.08 | 923.2 ± 45.1 |
| 4 | Ridge | 17.88 | 17.37 | 13.85 | 1265.5 | 16.72 | 13.38 | 1370.3 |

Doğrulama sütunları: doğrulama motoru başına 5 rastgele kesim (tüm modellerde aynı kesimler). Test: resmî test, motor başına son pencere. Ridge tek çalıştırma; diğerleri 3 seed ortalaması ± std. Protokol izi: `70d5906c349c` (tüm satırlarda aynı).

**Seçilen model (doğrulama):** XGBoost (seçim RMSE 15.61).

**LSTM – XGBoost:**

- Doğrulama (seçim ölçütü): XGBoost %1.04 daha düşük (15.61 vs 15.77); %1 sınırına çok yakın, güçlü üstünlük olarak yorumlanmamalı
- Doğrulama RMSE (kesimler): fark %0.51 (< %1) → **eşdeğer**; üstünlük olarak yorumlanmaz
- Resmî test RMSE (yalnızca raporlama): XGBoost %1.39 daha düşük (14.18 vs 14.38); %1 sınırına çok yakın, güçlü üstünlük olarak yorumlanmamalı

## Notlar

- RUL etiketi parçalı doğrusaldır: `min(kalan çevrim, 125)`. Test etiketleri de 125'te kırpıldı; bu yüzden sonuçlar kırpılmamış etiketle raporlanan çalışmalarla doğrudan karşılaştırılamaz.
- Göreli fark %1'in altındaysa modeller eşdeğer sayıldı.
- NASA skoru örnekler üzerinden toplamdır; doğrulama ve test örnek sayıları farklı olduğundan iki sütun birbiriyle değil, modeller kendi aralarında karşılaştırılmalıdır.
- Ridge/RF/XGBoost pencere özetlerini (56 özellik), LSTM ham 30 çevrimlik pencereyi kullanır; pencereler, ayrımlar ve etiketler aynıdır.
