# Sızıntı kontrolü — FD001

| # | Kontrol | Sonuç | Detay |
|---|---|---|---|
| 1 | Eğitim ∩ doğrulama motorları boş | GECTI | kesişim=[] |
| 2 | Eğitim ∩ kalibrasyon motorları boş | GECTI | kesişim=[] |
| 3 | Doğrulama ∩ kalibrasyon motorları boş | GECTI | kesişim=[] |
| 4 | Bölmeler tüm eğitim dosyası motorlarını kapsıyor | GECTI | train=70, val=15, cal=15, toplam=100 |
| 5 | Aynı seed ile bölme aynı sonucu veriyor | GECTI | seed=42 |
| 6 | Çalışma koşulu kümelemesi sadece eğitim motorlarında fit edildi | GECTI | fit_rows=14908 |
| 7 | Normalizasyon istatistikleri sadece eğitim motorlarında fit edildi | GECTI | fit_rows=14908 |
| 8 | Normalizasyon istatistikleri eğitim satırlarından birebir yeniden üretiliyor | GECTI |  |
| 9 | Resmî test motorları hiçbir fit işleminde kullanılmadı | GECTI | test yalnızca transform + son pencere |
| 10 | train pencereleri yalnızca train motorlarından | GECTI | motor sayısı=70 |
| 11 | val pencereleri yalnızca val motorlarından | GECTI | motor sayısı=15 |
| 12 | cal pencereleri yalnızca cal motorlarından | GECTI | motor sayısı=15 |
| 13 | Test: motor başına tam 1 pencere | GECTI | pencere=100, test motoru=100 |
| 14 | train etiketleri [0, 125] aralığında | GECTI | min=0, max=125 |
| 15 | val etiketleri [0, 125] aralığında | GECTI | min=0, max=125 |
| 16 | cal etiketleri [0, 125] aralığında | GECTI | min=0, max=125 |
| 17 | test etiketleri [0, 125] aralığında | GECTI | min=7, max=125 |
| 18 | Pencerelerde NaN / sonsuz değer yok | GECTI |  |

**Toplam:** 18 kontrol, 0 başarısız.
