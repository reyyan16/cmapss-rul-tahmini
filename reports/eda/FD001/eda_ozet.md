# EDA özeti — FD001

| Bilgi | Değer |
|---|---|
| Veri kalitesi — eğitim (eksik / tekrar satır / döngü sırası bozuk motor) | 0 / 0 / 0 |
| Veri kalitesi — test (eksik / tekrar satır / döngü sırası bozuk motor) | 0 / 0 / 0 |
| Eğitim dosyası motor / satır | 100 / 20631 |
| Eğitim ömrü min / ort / maks (çevrim) | 128 / 206.3 / 362 |
| Resmî test motor sayısı | 100 |
| Test gözlem uzunluğu min / ort / maks | 31 / 131.0 / 303 |
| Pencereden (30) kısa test motoru (baştan doldurulan) | 0 |
| Çalışma koşulu sayısı | 1 |
| Koşul başına satır (eğitim motorları) | 0:14908 |
| Kullanılan sensörler (14) | s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21 |
| Atılan sensörler (7) | s1, s5, s6, s10, s16, s18, s19 |

## RUL ile en ilişkili sensörler (Spearman, eğitim motorları)

| Sensör | ρ |
|---|---|
| s11 | -0.718 |
| s4 | -0.702 |
| s12 | 0.695 |
| s7 | 0.679 |
| s15 | -0.668 |
| s21 | 0.662 |
| s20 | 0.655 |
| s17 | -0.633 |

## Grafikler

- `omur_dagilimi.png` — eğitim motoru ömürleri
- `sensor_std.png` — sensör seçim gerekçesi
- `sensor_rul_korelasyon.png` — sensör–RUL ilişkisi
- `sensor_gidisati.png` — örnek motorlarda bozulma eğilimi
