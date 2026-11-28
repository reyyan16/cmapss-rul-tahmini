# Sızıntı kontrolü — FD002

| # | Kontrol | Sonuç | Detay |
|---|---|---|---|
| 1 | Eğitim ∩ doğrulama motorları boş | GECTI | kesişim=[] |
| 2 | Eğitim ∩ kalibrasyon motorları boş | GECTI | kesişim=[] |
| 3 | Doğrulama ∩ kalibrasyon motorları boş | GECTI | kesişim=[] |
| 4 | Bölmeler tüm eğitim dosyası motorlarını kapsıyor | GECTI | train=182, val=39, cal=39, toplam=260 |
| 5 | Aynı seed ile bölme aynı sonucu veriyor | GECTI | seed=42 |
| 6 | Çalışma koşulu kümelemesi sadece eğitim motorlarında fit edildi | GECTI | fit_rows=37471 |
| 7 | Normalizasyon istatistikleri sadece eğitim motorlarında fit edildi | GECTI | fit_rows=37471 |
| 8 | Normalizasyon istatistikleri eğitim satırlarından birebir yeniden üretiliyor | GECTI |  |
| 9 | Resmî test motorları hiçbir fit işleminde kullanılmadı | GECTI | test yalnızca transform + son pencere |
| 10 | train pencereleri yalnızca train motorlarından | GECTI | motor sayısı=182 |
| 11 | val pencereleri yalnızca val motorlarından | GECTI | motor sayısı=39 |
| 12 | cal pencereleri yalnızca cal motorlarından | GECTI | motor sayısı=39 |
| 13 | Test: motor başına tam 1 pencere | GECTI | pencere=259, test motoru=259 |
| 14 | train etiketleri [0, 125] aralığında | GECTI | min=0, max=125 |
| 15 | val etiketleri [0, 125] aralığında | GECTI | min=0, max=125 |
| 16 | cal etiketleri [0, 125] aralığında | GECTI | min=0, max=125 |
| 17 | test etiketleri [0, 125] aralığında | GECTI | min=6, max=125 |
| 18 | Pencerelerde NaN / sonsuz değer yok | GECTI |  |

**Toplam:** 18 kontrol, 0 başarısız.
