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

## 3. v2'de çözülen teknik tuzak

RZZ kapıları Z tabanında köşegendir. Düz `<Z>` ölçümüyle, RZZ parametreleri
ölçüm olasılıklarını **değiştirmez** — yalnızca faz yazar — dolayısıyla bu
parametreler sıfır gradyan alır ve "dolanıklık öğreniliyor" iddiası boş kalır.

**Çözüm:** ölçümden önce sabit `RY(π/4)` taban dönüşü. Böylece biriken ZZ fazları
`<Z>` beklentilerine yansır.

**Doğrulama (testlerde):**
- `entangling_gradient_norm > 1e-6` — RZZ gradyanı sıfırdan farklı.
- `entanglement_sensitivity > 1e-3` — yalnızca RZZ parametreleri oynatıldığında
  çıktı değişiyor.
- Kenarsız devrede bu duyarlılık `< 1e-12` — yani etki gerçekten dolanıklıktan.
- Sona erişim (finite difference) gradyanı analitik gradyanla eşleşiyor
  (eps = 1e-2, tolerans 1e-3; 1e-6 adım simülatörün ~1e-7 hassasiyetiyle gürültü).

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
| 15 | v2 ana: fizyolojik topoloji, quantum + relational + flat, 5 seed | çalışıyor |
| 16a/b/c | Topoloji taraması: fizyolojik, ring, linear, random, degree-preserving, full, none (3'er seed) | çalışıyor |
| 17 | Tek-lead, 10 seed | çalışıyor |
| 18 | Veri verimliliği, alt küme başına encoder | çalışıyor |
| 19 | Normalizasyon karşılaştırması (lead vs record) | çalışıyor |
| — | Hasta düzeyi bootstrap (`tools/patient_stats.py`) | 15 bittiğinde |

Sonuçlar gelmeden el yazması güncellenmeyecek.
