# LSTM

Komut: `python run_lstm.py` · Karşılaştırma: [`karsilastirma.md`](karsilastirma.md)

| Veri seti | Seçilen ayar | Seçim RMSE | Doğrulama RMSE | Doğrulama MAE | Doğrulama NASA | Test RMSE | Test MAE | Test NASA | Ort. epoch |
|---|---|---|---|---|---|---|---|---|---|
| FD001 | hidden=64, katman=1 | 12.66 | 14.62 ± 0.47 | 10.07 ± 0.32 | 406.4 ± 128.7 | 14.10 ± 0.24 | 10.48 ± 0.26 | 335.1 ± 37.3 | 18 |
| FD002 | hidden=64, katman=1 | 15.77 | 16.06 ± 0.23 | 12.03 ± 0.30 | 1035.4 ± 23.6 | 14.38 ± 0.07 | 10.66 ± 0.08 | 938.3 ± 2.7 | 10 |

RUL 125 çevrimde kırpıldı. 3 seed (0, 1, 2) ortalaması ± std.

## Ayarlar

- Izgara: hidden ∈ [32, 64] × katman ∈ [1, 2]; seçim ölçütü: doğrulama RMSE (tüm doğrulama pencereleri).
- Sabit: dropout 0.2, Adam lr 0.001, batch 256, en çok 60 epoch, erken durdurma sabrı 8 epoch (doğrulama RMSE).
- Girdi: 30 çevrimlik ham (normalize) pencere — özet özellik yok. Hedef eğitimde 125'e bölünür.
- Doğrulama metrikleri: doğrulama motoru başına 5 rastgele kesim (seed 42), temel modellerle aynı kesimler.
- Resmî test seti seçimde ve erken durdurmada kullanılmadı.

Denenen ayarlar: [`lstm_izgara.csv`](lstm_izgara.csv) · Grafikler: `lstm/FD00x_lstm.png`
