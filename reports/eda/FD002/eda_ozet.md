# EDA özeti — FD002

| Bilgi | Değer |
|---|---|
| Veri kalitesi — eğitim (eksik / tekrar satır / döngü sırası bozuk motor) | 0 / 0 / 0 |
| Veri kalitesi — test (eksik / tekrar satır / döngü sırası bozuk motor) | 0 / 0 / 0 |
| Eğitim dosyası motor / satır | 260 / 53759 |
| Eğitim ömrü min / ort / maks (çevrim) | 128 / 206.8 / 378 |
| Resmî test motor sayısı | 259 |
| Test gözlem uzunluğu min / ort / maks | 21 / 131.2 / 367 |
| Pencereden (30) kısa test motoru (baştan doldurulan) | 6 |
| Çalışma koşulu sayısı | 6 |
| Koşul başına satır (eğitim motorları) | 0:5574, 1:5637, 2:5704, 3:5564, 4:5623, 5:9369 |
| Kullanılan sensörler (14) | s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21 |
| Atılan sensörler (7) | s1, s5, s6, s10, s16, s18, s19 |

## RUL ile en ilişkili sensörler (Spearman, eğitim motorları)

| Sensör | ρ |
|---|---|
| s11 | -0.708 |
| s4 | -0.679 |
| s15 | -0.667 |
| s17 | -0.597 |
| s2 | -0.586 |
| s3 | -0.567 |
| s12 | 0.488 |
| s7 | 0.474 |

## Grafikler

- `omur_dagilimi.png` — eğitim motoru ömürleri
- `sensor_std.png` — sensör seçim gerekçesi
- `sensor_rul_korelasyon.png` — sensör–RUL ilişkisi
- `sensor_gidisati.png` — örnek motorlarda bozulma eğilimi
- `calisma_kosullari.png` — KMeans ile bulunan çalışma koşulları
