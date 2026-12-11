# Denetim: v1 uygulaması vs. LA-HQNN el yazması

Tarih: 11 Aralık 2026 · Kapsam: `src/lahqnn/` v1 kodu, `reports/latest/RESULTS.md`,
`manuscript/` · Hiçbir mevcut deney silinmedi veya üzerine yazılmadı.

---

## 1. Merkezi katkı sapması

**El yazmasının iddiası.** Her ECG lead'i kuantum devre içinde kimliğini korur ve
fizyolojik lead ilişkileri doğrudan dolanıklık kapılarıyla kurulur.

**v1'de yapılan.** Paylaşılan per-lead encoder → lead GAT → **attention pooling**
→ 96 boyutlu tek vektör `h` → genel amaçlı VQC (`n_qubits ≤ 12`, keyfî `ring`
topolojisi). Yani lead kimliği kuantum katmanına **ulaşmıyor**; pooling onu
siliyor ve devre fizyolojik yapıyı bilmiyor.

**Sonuç.** v1 aslında "havuzlanmış temsil üzerinde kuantum readout" çalışmasıdır.
Elde edilen negatif sonuç bu mimari hakkında geçerlidir; el yazmasının iddia
ettiği mimari hakkında değil. Bu yüzden v2 ayrı bir çalışma olarak kuruldu ve v1
sonuçları ayrı bir deney olarak korundu.

| | v1 (korunan) | v2 (yeni) |
|---|---|---|
| Lead kimliği | pooling'e kadar | devre içinde, qubit başına bir lead |
| Qubit sayısı | 4/6/8 (seçilmiş) | **her zaman 12** |
| Encoding | 96-d vektörden `n` açı | **lead başına bağımsız sıkıştırma**, 12 açı |
| Dolanıklık | `ring` (keyfî) | **fizyolojik lead grafiği** (+ ring, linear, random, degree-preserving random, full, none) |
| Readout | — | RZZ'nin ölçüme yansıması için **taban dönüşü** (ayrıntı §3) |
| Klasik kontrol | aynı genişlikte MLP | **aynı açılar üzerinde çift-doğrusal kenar terimleri** |

---

## 2. Deney protokolü denetimi

### 2.1 Veri verimliliği — encoder sızıntısı (gerçek kusur)

v1 stage 08'de encoder **tüm** train fold'larında bir kez eğitildi, readout ise
%5/%25/%100 alt kümelerinde yeniden eğitildi. Yani "%5 veri" koşusunda encoder
halihazırda verinin %100'ünü görmüştü. "Az veriyle öğrenme" iddiası bu yüzden
şişirilmişti.

**Düzeltme:** stage 18 her kesir için ayrı backbone eğitiyor; encoder yalnızca
kendi alt kümesini görüyor.

### 2.2 Normalizasyon — amplitüd bilgisi (gerçek kusur)

`clean()` her lead'i ayrı ayrı z-skorluyor. Bu, lead'ler arasındaki voltaj
oranını (ör. LVH voltaj kriterleri, limb-lead amplitüd ilişkileri) **siler**.

**Düzeltme:** `clean(x, mode="record")` eklendi — kayıt düzeyinde z, lead'ler
arası oranı korur. Stage 19 aynı hattı bu modla yeniden eğitip iki seçeneğin
maliyetini ölçüyor. Test: yapay olarak 5× büyütülmüş bir lead, lead-modunda
1.0 oranına inerken record-modunda 3'ün üzerinde kalıyor.

### 2.3 İstatistik — kümeleme (gerçek kusur)

Yalnızca **kayıt düzeyi** bootstrap vardı. Aynı hastanın kayıtları bağımsız
değildir; kayıt yeniden örneklemesi güven aralığını daraltır.

**Düzeltme:** `patient_bootstrap_ci` ve `paired_patient_bootstrap` eklendi;
`tools/patient_stats.py` v1 ve v2 karşılaştırmalarını hasta düzeyinde yeniden
hesaplayıp kayıt düzeyi aralıklarıyla yan yana yazıyor. Test, aynı hasta içinde
korelasyonlu kayıtlarda küme bootstrap'inin aralığı genişlettiğini doğruluyor.

### 2.4 Tek-lead anomalisi — yetersiz seed

v1'de tek lead koşusunda kuantum klasikten ~0.004 önde görünüyordu, ama **3
seed** ve tek bir çalıştırma ile. Bu, karşılaştırmanın gürültü tabanının içinde.

**Düzeltme:** stage 17 aynı maskelenmiş girdilerle **10 bağımsız seed** çalıştırıyor.

### 2.5 Dokunulmayan noktalar (denetlendi, kusur bulunmadı)

- Hasta–fold örtüşmesi 0; split'ler resmi ve hasta-ayrık.
- Test seti hiçbir model seçimi için kullanılmadı; erken durdurma validation'da.
- Öznitelik cache'leri split sınırlarıyla üretiliyor; perturbasyon deneyleri
  sinyal düzeyinde çalışıp öznitelikleri yeniden çıkarıyor.

---

## 3. v2'de çözülen teknik tuzak (ölçülmüş hâliyle)

RZZ kapıları Z tabanında köşegendir; yalnızca faz yazar. Bu fazın `<Z>`
ölçümüne yansıması için RZZ'den **sonra** köşegen olmayan bir kapı gerekir.
Devrede bunu sağlayan iki şey var: sonraki katmanın `RY`'si ve ölçüm öncesi
taban dönüşü.

Bunun sonucu şudur — ve ilk yazdığım "tüm RZZ gradyanları sıfırdır" ifadesi
fazla geneldi, ölçüm düzeltti:

- **depth = 1:** RZZ'den sonra hiçbir dönüş yok. Dönüşsüz okumada kenar
  parametrelerinin gradyanı tam olarak `4e-16` — yani hiç öğrenilmiyor.
- **depth ≥ 2:** ara katmanların RZZ'si bir sonraki katmanın `RY`'si tarafından
  popülasyona çevrilir, o yüzden yaşar. Ama **son katmanın** RZZ'si her zaman
  ölü: depth=2'de `2e-16`, depth=3'te `3e-16`.
- **Sabit `RY(π/4)` dönüşüyle:** son katman dahil tüm katmanlar gradyan alır ve
  gradyan katmanlar arasında dengelenir (physiological, depth 2: dönüşsüz
  `[4.6e-2, 2e-16]`, dönüşlü `[4.8e-2, 2.0e-2]`).

Yani taban dönüşü kozmetik değil: onsuz, derinlikten bağımsız olarak, devrenin
son dolanıklık katmanı eğitilemez durumda kalır.

**Stage 20'nin kaydettiği doğrulama** (`artifacts/runs/lahqnn-20/quantum_checks.json`):

| Kontrol | Ölçüm |
|---|---|
| Analitik – sonlu fark gradyan hatası | `1.7e-5` (yedi topolojide aynı) |
| `‖d<Z>/d rzz‖` (dönüşlü, physiological) | `9.1e-2` |
| Son katman `‖d<Z>/d rzz‖` (dönüşsüz) | `≤ 3e-16` |
| Kenarsız topoloji | tam `0` |
| Lead-etki matrisi (edge ortalama) | ring `1.2e-1`, linear `1.8e-1`, physiological `9.7e-2`, full `2.1e-2` |

Son satır dikkat çekici: tam bağlı devrede kenar duyarlılığı **en düşük** — hem
kenar başına (`2.1e-2`'ye karşı fizyolojikte `9.7e-2`) hem toplamda
(Σ|J_offdiag| = 1.42'e karşı 2.54). Seyrek grafikler (linear, ring) etkiyi daha
güçlü yayıyor. "Daha çok kenar daha iyi" varsayımı bu devrede ölçümle
çürütülüyor; mekanizmayı bu aşamada iddia etmiyorum, yalnızca ölçülen sıralamayı
kaydediyorum.

---

## 4. v2 tasarımının parametre muhasebesi

| Bileşen | Kuantum (fizyolojik, per-edge) | Klasik ilişkisel (eşleştirilmiş) |
|---|---|---|
| Lead sıkıştırma (paylaşılan) | d + 1 | d + 1 |
| Qubit rotasyonları | 2 · depth · 12 | — |
| Kenar terimleri | depth · |E| (RZZ) | |E| (bilinear ağırlık) |
| Düğüm terimi | — | 12 + 12h + h |
| Okuma | 12·5 + 5 | (h veya 12)·5 + 5 |

Topoloji taramasında RZZ parametresi katman başına **tek skaler** olarak
paylaştırılıyor; böylece yedi topolojide parametre sayısı **birebir aynı** kalıyor
ve karşılaştırma yalnızca bağlantıyı değiştiriyor. Ana modelde her lead çiftine
kendi fazı veriliyor; klasik kontrol bu sayıya `best_hidden_for` ile eşleştiriliyor.

---

## 5. Yeni deney matrisi

| Aşama | İçerik | Durum |
|---|---|---|
| 15 | v2 ana: fizyolojik topoloji, quantum + relational + flat, 5 seed | **bitti** |
| 16a/b/c | Topoloji taraması: fizyolojik, ring, linear, random, degree-preserving, full, none (3'er seed) | **bitti** |
| 17 | Tek-lead, 10 seed | **bitti** |
| 18 | Veri verimliliği, alt küme başına encoder | **bitti** |
| 19 | Normalizasyon karşılaştırması (lead vs record, aynı süreçte) | **bitti** |
| 20 | Devre doğrulaması (gradyan, dolanıklık, lead-etki matrisi) | **bitti** |
| 22 | Uçtan uca (joint) eğitim | **bitti** |
| — | Hasta düzeyi bootstrap (`tools/patient_stats.py`) | **bitti** |

---

## 6. Doğrulanmış bulgular

Sayılar `reports/latest/RESULTS_V2.md` içinde artifact'lardan üretiliyor.

### 6.1 Merkezi iddia test edildi: lead-koruma farkı kapatıyor

v1'de kuantum, eşleştirilmiş klasik readout'un 0.0047 AUC gerisindeydi
(hasta-bootstrap CI [−0.0068, −0.0025]). Lead kimliği devreye taşınınca bu fark
seed-başına testte **+0.0012**'ye (p = 0.44) iniyor. Yani v1'in açığı, lead'leri
havuzlayıp genel bir VQC'ye vermekten kaynaklanıyordu; lead-koruyan mimarinin
değil.

Ama tersi de doğru: kuantum, **aynı kenar listesine sahip** klasik ilişkisel
modeli geçmiyor. İki tahminci ters yönde:

| tahminci | Δ (kuantum − ilişkisel) | p |
|---|---|---|
| seed-başına Wilcoxon (n=5) | +0.0012 | 0.44 |
| 5-seed ensemble, hasta-bootstrap | −0.0072 | 0.014 |

Fark, ilişkisel kolun seed varyansının daha yüksek olmasından (0.0049'a karşı
0.0031) ve ensemble'ın ondan daha çok kazanmasından geliyor. Tek birini raporlamak
sonucu seçmek olurdu; ikisi de yazılıyor.

### 6.2 Fizyolojik topoloji yük taşımıyor

Yedi topoloji, aynı 212 parametre, aynı bütçe:

| topoloji | AUC |
|---|---|
| entanglement yok | 0.8469 ± 0.0028 |
| fizyolojik (21) | 0.8460 ± 0.0024 |
| random (21) | 0.8446 ± 0.0046 |
| tam bağlı (66) | 0.8445 ± 0.0016 |
| ring (12) | 0.8424 ± 0.0040 |
| derece-koruyan random (21) | 0.8411 ± 0.0068 |
| linear (11) | 0.8407 ± 0.0026 |

Tablonun tamamı 0.0062 AUC; en büyük seed s.d. 0.0068. **Hiçbir topoloji
gürültünün ötesine ayrışmıyor ve en iyi kol hiç dolanıklık olmayan kol.**
Fizyolojik grafik, dolanıklığı tamamen kaldırmaya göre −0.0009. Üç seed ile
Wilcoxon'un ulaşabileceği en küçük p 0.25; bu yüzden burada test değil, aralık
raporlanıyor.

### 6.3 Tek-lead avantajı gürültüydü

10 seed: kuantum 0.8128 ± 0.0014, klasik 0.8125 ± 0.0014, Δ = +0.0003. v1'in
3-seed'lik +0.0036'sı (patient CI [+0.0016, +0.0056]) seed gürültüsüymüş. El
yazmasındaki "kuantum yalnızca uç durumda önde" cümlesi kaldırılmalı.

### 6.4 Veri verimliliği: sızıntı nicelendi

Encoder her kesirde yalnızca kendi alt kümesini görüyor: %5 → 0.762 / %25 → 0.860
/ %100 → 0.903 (kuantum), klasik 0.766 / 0.868 / 0.911. Eğri monoton, ama düşük
veri ucu v1'in raporladığından düşük — fark, denetimin bulduğu sızıntının boyutu.

### 6.5 Normalizasyon: ilke doğru, maliyet ölçülemedi

Aynı süreçte, aynı programla eğitilen iki mod:

| ölçüm | lead z | record z | fark (record − lead) |
|---|---|---|---|
| kuantum head | 0.9033 | 0.9033 | −0.00002 |
| klasik head | 0.9111 | 0.9113 | +0.0002 |
| backbone | 0.9090 | 0.9102 | +0.0012 |

Lead başına z-skor amplitüd oranını gerçekten siliyor — bu bir bilgi kaybı — ama
bu veri kümesinde **ölçülebilir bir doğruluk maliyeti yok**; üç fark da seed
s.d.'sinin altında. Kaydedilmesi gereken negatif sonuç: pipeline'ı değiştirmek
için ölçümden gelen bir sebep yok.

### 6.6 Uçtan uca (joint) eğitim ayırmıyor

Encoder ve head birlikte, 3 seed: kuantum 0.8319 ± 0.0019, klasik ilişkisel
0.8280 ± 0.0111, etkileşimsiz 0.8327 ± 0.0056. Kollar arası açıklık 0.0048 —
iki kolun seed s.d.'sinden küçük, ve 3 seed Wilcoxon'un en küçük p'si 0.25.

Dikkat çeken nokta: joint eğitim **tüm** kolları donmuş token seviyesinin altına
indiriyor (0.83 vs 0.85), klasik kollar dahil. Yani düşüş kuantuma özgü değil;
tek-açı/lead darboğazına karşı joint programın yetersizliği. Bu deney
"klasik kazanıyor" demiyor — "bu bütçede ayrışma yok" diyor.

Sonuçlar gelmeden el yazması güncellenmeyecek.
