# Veri hattı özeti

Ayarlar: pencere=30, RUL tavanı=125, doğrulama=0.15, kalibrasyon=0.15, seed=42

| dataset | motor (train/val/cal/test) | sensör | X_train | X_val | X_cal | X_test | sızıntı | süre (sn) |
|---|---|---|---|---|---|---|---|---|
| FD001 | 70/15/15/100 | 14 | 12878x30x14 | 2399x30x14 | 2454x30x14 | 100x30x14 | GEÇTİ | 4.5 |
| FD002 | 182/39/39/259 | 14 | 32193x30x14 | 6795x30x14 | 7231x30x14 | 259x30x14 | GEÇTİ | 9.7 |

Ayrıntılar: `reports/bolmeler_<FD>.md` (motor bölmeleri), `reports/leakage_<FD>.md` (sızıntı kontrolü), `reports/eda/<FD>/eda_ozet.md` (EDA)
