# LA-HQNN — Teknik Rapor

**Lead-Aware Hybrid Quantum Neural Network for 12-Lead ECG Diagnosis**
Tarih: 11 Aralık 2026 · Kod: `~/Documents/hqnn` · Commit: `44766da`

> **Bu rapor iki çalışmayı birlikte taşıyor.** §0–§13, havuzlanmış temsil
> üzerinde genel bir VQC kullanan **v1** çalışmasıdır ve olduğu gibi korundu.
> §0.5, el yazmasının gerçekten iddia ettiği **lead-koruyan** mimarinin (v2)
> denetimini ve doğrulanmış sonuçlarını ekler. İki çalışmanın mutlak AUC
> seviyeleri farklı feature protokollerinden geldiği için doğrudan
> karşılaştırılamaz; karşılaştırma her çalışmanın **kendi kolları arasında**
> yapılır.

---

## 0. Yönetici özeti

Beş iddia, her biri ölçülmüş sayıyla:

1. **Kuantum readout, genişliği eşleşmiş klasik readout'tan sistematik olarak kötüdür.**
   Aynı dondurulmuş öznitelikler üzerinde, 5 seed, 6-qubit VQC: **0.9055 ± 0.0004** vs klasik **0.9119 ± 0.0006** macro AUC. 2.158 test kaydı üzerinde eşleştirilmiş bootstrap: **Δ = −0.0069**, %95 CI **[−0.0098, −0.0039]**, p < 0.001.

2. **Fark, uçtan uca eğitimde büyür.** Ortak (joint) eğitimde kuantum **0.8746 ± 0.0041**, klasik **0.9007 ± 0.0019** (Δ = −0.026).

3. **Qubit eklemek farkı kapatmaz.** 4 → 12 qubit: 0.8957 → 0.9089 (monoton artış) ama aynı genişlikteki klasik kontrol 0.9064 → 0.9119 bandında sabit; 12 qubit'te bile ~0.003 geride.

4. **Bu fark gürültü veya simülatör idealizmi değildir.** Depolarizing p = 0.02 eğitimde **−0.0018** AUC; finite-shot çıkarımda (1024/4096 shot) etki **≤ 0.0004**. Fark mimaridir.

5. **Lead-graph dikkati yük taşımıyor.** Anatomik graph **0.9107** ≈ graph'sız **0.9101** > tam graph **0.9033**. Yükü taşıyan şey paylaşılan **per-lead encoder**'dır; lead'ler arası attention değil.

Buna karşılık lead-aware backbone, tüm 12-kanal klasik baz çizgileri **marjinal** geçer: 0.9111–0.9119 vs en iyi klasik baz çizgi bi-GRU 0.9107 — eşleştirilmiş testte **anlamlı değil** (Δ = +0.0018, CI [−0.0036, +0.0074]).

---

## 0.5. v2 — lead-koruyan mimari ve zorunlu kıldığı denetim

### 0.5.1 Neden ayrı bir çalışma

v1'in kuantum kolu, on iki lead token'ını **havuzlayıp** 96 boyutlu tek vektöre
indiriyor ve onu `n_qubits ≤ 12` genel bir VQC'ye veriyordu. El yazmasının
merkezi iddiası ise farklı: lead kimliğinin devre **içinde** korunması ve
fizyolojik ilişkilerin doğrudan dolanıklık kapılarıyla kurulması. v1 bu iddiayı
test etmiyordu — test ettiği şey "havuzlanmış temsil üzerinde kuantum readout"tu.
Bu yüzden v2 ayrı bir çalışma olarak kuruldu; v1 sonuçları silinmedi,
değiştirilmedi.

v2'de: lead başına bir qubit (her zaman 12), havuzlama yok, her lead bağımsız
olarak tek açıya sıkıştırılıyor, kenarlara `RZZ`, ölçümden önce sabit
`RY(π/4)` taban dönüşü. Üç kol aynı token'ları, aynı split'i, aynı bütçeyi ve
aynı seed'leri paylaşıyor; yalnızca lead'lerin birbirleriyle nasıl konuştuğu
değişiyor.

### 0.5.2 Denetimde bulunan üç protokol kusuru

| Kusur | Ne olmuştu | Düzeltme |
|---|---|---|
| Veri verimliliğinde encoder sızıntısı | Stage 08 encoder'ı **tüm** train fold'unda eğitip yalnızca readout'u alt kümelerde yeniden eğitiyordu; "%5 veri" koşusunda encoder verinin %100'ünü görmüştü | Stage 18 her kesir için ayrı encoder eğitiyor |
| Lead başına z-skor | Lead'ler arası voltaj oranını siliyor | Stage 19 kayıt düzeyi z ile yeniden eğitiyor |
| Yalnızca kayıt düzeyi bootstrap | Aynı hastanın kayıtları bağımsız değil; aralık daralıyor | Hasta küme bootstrap + eşleştirilmiş hasta bootstrap |

Ayrıca v1'in "tek lead'de kuantum önde" iddiası 3 seed'e dayanıyordu; 10 seed ile
yeniden ölçüldü.

### 0.5.3 Devre doğrulaması (stage 20)

RZZ Z tabanında köşegendir, dolayısıyla fazı `<Z>`'ye ancak sonradan gelen
köşegen olmayan bir kapı ile yansır. Ölçüm:

| kontrol | değer |
|---|---|
| analitik vs sonlu-fark gradyan hatası (7 topoloji) | `1.7e-5` |
| son katman `max|∂⟨Z⟩/∂θ_RZZ|`, taban dönüşlü | `2.0e-2` |
| son katman `max|∂⟨Z⟩/∂θ_RZZ|`, dönüşsüz | `≤ 3e-16` |
| depth = 1, dönüşsüz | tüm kenar parametreleri `≈ 4e-16` |
| kenarsız topoloji | tam `0` |

İlk yazdığım "dönüşsüzken tüm RZZ gradyanları sıfırdır" ifadesi fazla geneldi:
depth ≥ 2'de ara katmanlar bir sonraki katmanın `RY`'si sayesinde yaşıyor, ama
**son katman her zaman ölü**. depth = 1'de ise hepsi ölü. Taban dönüşü bu yüzden
kozmetik değil.

Lead-etki matrisi `|∂⟨Z_i⟩/∂a_k|` (12×12) ölçümü bir başka sezgiyi çürütüyor:
kenar başına etki **tam bağlı devrede en düşük** (`2.1e-2`), fizyolojikte
`9.7e-2`, lineer'da `1.8e-1`; toplam etki de aynı sırayı veriyor
(Σ|J_offdiag|: tam 1.42, fizyolojik 2.54). Daha çok kenar, daha işe yarar yapı
demek değil.

### 0.5.4 Sonuç: lead-koruma farkı kapatıyor, avantaj yaratmıyor

Donmuş backbone token'ları üzerinde, 5 seed:

| kol | test macro AUC |
|---|---|
| kuantum (12 qubit, fizyolojik RZZ) | **0.8524 ± 0.0031** |
| klasik ilişkisel (aynı kenarlar, eşleştirilmiş parametre) | 0.8511 ± 0.0049 |
| klasik, etkileşim terimleri kaldırılmış | 0.8481 ± 0.0029 |

İki tahminci ters yönde ve ikisi de raporlanıyor:

| tahminci | Δ (kuantum − ilişkisel) | p |
|---|---|---|
| seed-başına Wilcoxon (n=5) | +0.0012 | 0.44 |
| 5-seed ensemble, hasta-bootstrap (1877 hasta) | −0.0072 [−0.0133, −0.0013] | 0.014 |

v1'deki açık −0.0047 (hasta CI [−0.0068, −0.0025]) idi. Lead kimliği devreye
taşınınca seed-başına fark **+0.0012**'ye iniyor: v1'in açığı havuzlamadan
kaynaklanıyordu. Ama kuantum, aynı kenar listesine sahip klasik ilişkisel modeli
de **geçmiyor**.

### 0.5.5 Topoloji yük taşımıyor (7 topoloji, hepsi 212 parametre)

| topoloji | AUC |
|---|---|
| entanglement yok | **0.8469 ± 0.0028** |
| fizyolojik (21) | 0.8460 ± 0.0024 |
| random, kenar-eşleşmiş (21) | 0.8446 ± 0.0046 |
| tam bağlı (66) | 0.8445 ± 0.0016 |
| ring (12) | 0.8424 ± 0.0040 |
| derece-koruyan random (21) | 0.8411 ± 0.0068 |
| lineer (11) | 0.8407 ± 0.0026 |

Tablonun tamamı 0.0062 AUC, en büyük seed s.d. 0.0068 → hiçbir topoloji
gürültüden ayrışmıyor; en iyi kol dolanıklığı hiç olmayan kol. Fizyolojik grafik,
dolanıklığı tamamen kaldırmaya göre −0.0009. Üç seed Wilcoxon'un ulaşabileceği en
küçük p 0.25 olduğu için burada test değil aralık raporlanıyor.

### 0.5.6 Denetimlerin sonucu

| denetim | sonuç |
|---|---|
| Tek-lead, 10 seed | kuantum 0.8128 ± 0.0014, klasik 0.8125 ± 0.0014, **Δ = +0.0003** → v1'in +0.0036'sı seed gürültüsüymüş |
| Veri verimliliği, alt küme başına encoder | %5 → 0.7623, %25 → 0.8600, %100 → 0.9033 (kuantum); %5 → 0.7664, %25 → 0.8682, %100 → 0.9106 (klasik) |
| Normalizasyon, aynı süreç | lead z 0.9033 ↔ record z 0.9033 (kuantum), 0.9111 ↔ 0.9113 (klasik), backbone 0.9090 ↔ 0.9102 → **ölçülebilir maliyet yok** |
| Uçtan uca (joint) eğitim, 3 seed | kuantum 0.8319 ± 0.0019, ilişkisel 0.8280 ± 0.0111, etkileşimsiz 0.8327 ± 0.0056 → kollar arası açıklık 0.0048, iki kolun seed s.d.'sinden küçük → **ayrışma yok** |

Normalizasyon sonucu kayda değer bir negatif sonuç: lead başına z gerçekten bilgi
kaybı, ama bu veri kümesinde doğruluk maliyeti ölçülemiyor — pipeline'ı
değiştirmek için ölçümden gelen bir gerekçe yok.

Joint eğitim tüm kolları donmuş token seviyesinin altına indiriyor (0.83 vs
0.85), klasik kollar dahil. Yani düşüş kuantuma özgü değil, tek-açı/lead
darboğazına karşı joint programın yetersizliği. O deney "klasik kazanıyor"
demiyor; "ayrışma yok" diyor.

### 0.5.7 Ne iddia edilebilir, ne edilemez

- **İddia edilebilir:** Lead kimliğini devreye taşımak, v1'in havuzlamadan
  kaynaklanan açığını kapatır. Kuantum kol, aynı kenarlara ve eşleştirilmiş
  parametre sayısına sahip klasik ilişkisel kolla seed-başına eşittir.
- **İddia edilemez:** Lead-koruyan kuantum devrenin klasik ilişkisel modele
  *üstünlüğü*. Ne donmuş token protokolünde ne joint protokolünde böyle bir
  ayrışma var.
- **İddia edilemez:** Fizyolojik topolojinin işe yaradığı. Sabit parametre
  sayısında hiçbir kenar kümesi dolanıklığı tamamen kaldırmayı geçmiyor.

Ayrıntılı tablolar ve üretim betikleri: `reports/latest/RESULTS_V2.md`,
`docs/AUDIT_v1_vs_manuscript.md`, `tools/report_v2.py`.

---

## 1. Araştırma sorusu

İki soruyu ayrıştırdık:

- **Q1 (mimari):** 12-lead ECG'de lead'leri graf düğümü olarak modellemek, güçlü bir klasik baz çizgiyi geçer mi?
- **Q2 (readout):** Aynı öznitelikler üzerinde varyasyonel kuantum devresi, genişliği eşleşmiş klasik bir readout'tan daha iyi mi?

Q2'nin doğru cevabı için tek geçerli tasarım **kontrollü** olandır: aynı öznitelik vektörü, aynı parametre ölçeği, aynı optimizer bütçesi, sadece readout değişir. Literatürdeki çalışmaların çoğu kuantum modeli *farklı mimarilerle* (RNN, CNN) karşılaştırdığı için encoder + öznitelik + readout etkileri karışır; bu çalışma o karışmayı ayırır.

### 1.1 İki güncel çalışmadan farkımız

| Eksen | s12911-026-03823-4 (BMC MIDM) | s13677-026-00918-1 (J. Cloud Comp.) | Bu çalışma |
|---|---|---|---|
| Veri | MIT-BIH, beat düzeyi | MIT-BIH + PTB-XL, ikili "anormal" | PTB-XL v1.0.3, kayıt düzeyi, **5 süper sınıf multi-label** |
| Split | Doğrulanamadı | Doğrulanamadı | Resmi hasta-ayrık fold'lar, **overlap = 0 ölçüldü** |
| Kuantumun rolü | Sınıflandırıcı (QNN/QSVC) | Sınıflandırıcı (QECNN) + blockchain | **Readout**, dondurulmuş lead-aware temsil üzerinde |
| Kontrol | RNN ailesi | Klasik/DL modeller | **Genişliği eşleşmiş klasik readout, aynı öznitelikler** |
| İstatistik | Nokta tahmini | Nokta tahmini | 5 seed + eşleştirilmiş bootstrap + CI |
| Ek | — | Güvenlik analizi | Barren plateau, kuantum gürültü, finite-shot, eksik lead, ECG gürültüsü |

Not: PTB-XL'de %98.1 doğruluk bildirimi, 5-sınıf multi-label görevde yayımlanmış SOTA'nın belirgin üzerindedir; bu, görev tanımının farklı (muhtemelen ikili) olduğuna işaret eder. Bizim aynı veri kümesindeki subset accuracy'miz 0.455, micro-F1 0.716, macro AUC 0.911 — sayılar bu yüzden kıyaslanamaz.

---

## 2. Veri kümesi: seçim ve doğrulama

### 2.1 Aday elemesi (kanıta dayalı)

| Aday | Bulgu | Karar |
|---|---|---|
| `physionet/ptbxl-electrocardiography-database` | 43.674 dosya, **tamamı `WFDB/` altında**; `ptbxl_database.csv` ve `scp_statements.csv` yok | **Reddedildi** — resmi fold ve etiket haritası kurtarılamaz |
| `khyeh0719/ptb-xl-dataset` | Eksiksiz **v1.0.1**, SHA256SUMS, 21.837 kayıt | Daha yeni resmi sürüm lehine reddedildi |
| `garethwmch/ptb-xl-1-0-3` | Resmi **v1.0.3**, `ptbxl_v102_changelog.txt`, `ptbxl_v103_changelog.txt`, 87.203 satırlık SHA256SUMS | **Seçildi** |

Ders: adında "PTB-XL" geçmesi veri kümesini geçerli kılmaz. Waveform-only bir mirror, resmi stratifikasyonu imkânsız kılar.

### 2.2 Doğrulama (stage 01, `all_passed = true`)

| Kontrol | Sonuç |
|---|---|
| Kayıt sayısı | **21.799** — resmi v1.0.3 ile birebir |
| Hasta sayısı | **18.869** |
| Fold yapısı | 10 fold, boyutlar 2.173–2.198 |
| **Hasta-fold örtüşmesi** | **0** |
| Waveform bütünlüğü | 64 kayıt örnekleminde (1000, 12), NaN yok, ölü lead yok |
| Lead sırası | `I, II, III, aVR, aVL, aVF, V1…V6` (başlıklardan okundu; PTB-XL `AVR` yazar, case-insensitive doğrulandı) |
| Checksum | SHA256SUMS'tan 200 rastgele dosya, **tamamı eşleşti** |
| Etiketsiz kayıt | **411** (yalnızca ritim/form ifadesi taşıyor) → görev dışı bırakıldı |
| Kullanılabilir kayıt | **21.388** |

Sınıf prevalansı (çok etiketli): NORM .436, MI .251, STTC .240, CD .225, HYP .122.

**Split:** train = fold 1–8 (17.084), val = fold 9 (2.146), test = fold 10 (2.158 etiketli).

---

## 3. Ön işleme

- 100 Hz, 1000 örnek (10 s), 12 lead (`records100`).
- 4. derece Butterworth band-pass **0.5–40 Hz** (zero-phase `sosfiltfilt`).
- Lead başına z-score.
- Bellek: `float16` cache (`/tmp/lahqnn-cache`, ~500 MB), `/kaggle/working`'e yazılmaz (kernel çıktısına 500 MB eklenmesin diye).

---

## 4. Model aileleri

### 4.1 Lead-aware backbone (LA-HQNN)

```
x (B,12,1000)
  └─ shared per-lead encoder E: (B*12,1,1000) → (B,12,d)     d = 96
      └─ lead GAT ×2 (4 head) + attention pooling → h (B,96)
          └─ readout: quantum | classical
```

- **Paylaşılan encoder:** aynı ağırlıklar 12 lead'e uygulanır → lead sayısından bağımsız parametre, lead kimliği graph üzerinden gelir.
- **Lead graph:** 21 anatomik kenar (limb komşulukları + prekordial zincir + çapraz bağlar), self-loop'lu, simetrik.
- **GAT:** `h_i' = LayerNorm(Σ_j α_ij W h_j + h_i)`, softmax maskelemesi adjacency ile.

### 4.2 Kuantum readout

```
h (B,96) → Linear(96→2n) → GELU → Linear(2n→n) → tanh → π·a
   → AngleEmbedding(RY) → [RY–RZ + entanglement] × L → ⟨Z_i⟩ i=1..n
   → Linear(n→5)
```

- Entanglement topolojileri: `linear`, `ring`, `all_to_all`; derinlik L ∈ {1,2,4}.
- Klasik kontrol **aynı projeksiyon genişliği**, ortada GELU, aynı çıkış boyutu — devre yerine doğrusal olmayan katman.

### 4.3 Parametre sayıları (ölçüldü)

| Model | Parametre | Not |
|---|---|---|
| 1D CNN (12ch) | 133.893 | en hafif baz çizgi |
| ResNet1D (12ch) | 313.413 | |
| SE-ResNet1D (12ch) | 321.453 | |
| bi-GRU (12ch) | 309.925 | **en iyi baz çizgi** |
| Transformer1D (12ch) | 493.637 | |
| Frozen readout, klasik q6 | **1.277** | |
| Frozen readout, kuantum q6 | **1.301** | +24 devre parametresi |
| Joint, klasik | 451.582 | encoder+GAT+head |
| Joint, kuantum | 451.606 | aynı + devre |

Kuantum/klasik readout'lar parametre bakımından **eşleşmiştir** (%2 fark); karşılaştırma bu yüzden kapasite farkıyla açıklanamaz.

---

## 5. Deneysel protokoller

| Protokol | Açıklama | Leakage koruması |
|---|---|---|
| **Frozen** | Backbone bir kez klasik head ile eğitilir; öznitelikler cache'lenir; iki readout aynı özniteliklerde eğitilir | Öznitelik cache'i yalnızca train/val/test ayrımı korunarak üretilir |
| **Joint** | Encoder + GAT + readout birlikte ince ayar | — |
| **Pertürbasyon** | Eksik lead ve ECG gürültüsü **sinyal düzeyinde** uygulanır, sonra encoder'dan geçirilir | Temiz öznitelik cache'i asla yeniden kullanılmaz |

- Seed politikası: sonuç deneylerinde **5 seed** (0–4); scaling/ablasyon gibi ikincil deneylerde süre nedeniyle 2–3 seed.
- Erken durdurma: validation macro AUC, patience 6–20.
- Optimizer: AdamW + cosine, BCEWithLogitsLoss, `pos_weight` train prevalansından.

---

## 6. Deney matrisi (74 konfigürasyon)

| Aşama | İçerik | Seed | Backend |
|---|---|---|---|
| 00 | ortam + backend ölçümü | — | T4 |
| 01 | veri doğrulama | — | CPU |
| 03 | 5 klasik derin baz çizgi | 5 | T4 |
| 04 | 4 özellik-tabanlı baz çizgi (252 özellik) | 5 | CPU |
| 05 | backend uyumu + 52 konfigde gradyan varyansı | — | T4/CPU |
| 06 | frozen readout: 3 qubit × quantum + 3 klasik | 5 | CPU |
| 06b | joint: quantum vs klasik | 5 | T4 |
| 07/07b/07c/07d | qubit, derinlik, topoloji scaling | 2 | CPU |
| 08 | veri verimliliği (3 kesir) | 3 | CPU |
| 09 | eksik lead (9 koşul) | 3 | CPU |
| 10 | ECG gürültüsü (4 aile) | 3 | CPU |
| 11 | depolarizing + finite-shot | 3 | CPU |
| 12/12b | ablasyon: encoder × graph topolojisi (5 varyant) | 3 | T4 + CPU |
| 13 | istatistik (Wilcoxon, Holm, bootstrap) | — | yerel |
| 14 | figür + LaTeX tabloları | — | yerel |

---

## 7. Sonuçlar

### 7.1 Klasik baz çizgiler (5 seed)

| Model | Macro AUC |
|---|---|
| **bi-GRU (12 kanal)** | **0.9107 ± 0.0009** |
| 1D CNN | 0.9061 ± 0.0008 |
| SE-ResNet1D | 0.9023 ± 0.0017 |
| ResNet1D | 0.8999 ± 0.0026 |
| Transformer1D | 0.8844 ± 0.0012 |
| Gradient boosting (252 özellik) | 0.8679 ± 0.0020 |
| Random forest | 0.8580 ± 0.0005 |
| Logistic regression | 0.8517 ± 0.0000 |
| MLP (özellik) | 0.8425 ± 0.0015 |

Rekürrent modelin kazanması beklenen bir sonuç: 10 s'lik kayıtta ritim bilgisi sıralıdır.

### 7.2 Frozen readout — ana sonuç

| Readout | Macro AUC | Süre/seed |
|---|---|---|
| Klasik, 6 wire | **0.9119 ± 0.0006** | 6 s |
| Klasik, 8 wire | 0.9117 ± 0.0008 | 7 s |
| Klasik, 4 wire | 0.9076 ± 0.0022 | 7 s |
| Kuantum, 8 qubit | 0.9060 ± 0.0018 | 268 s |
| Kuantum, 6 qubit | 0.9055 ± 0.0004 | 94 s |
| Kuantum, 4 qubit | 0.8929 ± 0.0057 | 65 s |

**Eşleştirilmiş bootstrap (2.158 test kaydı):**

| Karşılaştırma | Δ AUC | %95 CI | p |
|---|---|---|---|
| Kuantum − klasik readout | **−0.0069** | [−0.0098, −0.0039] | **< 0.001** |
| Kuantum LA-HQNN − bi-GRU | −0.0051 | [−0.0110, +0.0008] | 0.099 |
| Klasik kontrol − bi-GRU | +0.0018 | [−0.0036, +0.0074] | 0.51 |

Yorum: Kuantum readout'un kaybı **kesin**; lead-aware modelin klasik baz çizgiye üstünlüğü **yok**.

### 7.3 Joint eğitim

| Head | Macro AUC |
|---|---|
| Klasik | 0.9007 ± 0.0019 |
| Kuantum | 0.8746 ± 0.0041 |

Joint eğitim her iki head'i de düşürüyor (frozen 0.9119 → 0.9007) ama kuantum'u çok daha fazla (Δ −0.026). Devre gradyanları, 451k parametreli encoder'la birlikte optimize edilirken zarar görüyor — barren-plateau bulgusuyla tutarlı.

### 7.4 Qubit scaling (derinlik 2, ring)

| Qubit | Kuantum | Klasik kontrol |
|---|---|---|
| 4 | 0.8957 ± 0.0010 | 0.9064 ± 0.0022 |
| 6 | 0.9036 ± 0.0004 | 0.9123 ± 0.0002 |
| 8 | 0.9065 ± 0.0017 | 0.9122 ± 0.0003 |
| 10 | 0.9076 ± 0.0005 | 0.9113 ± 0.0001 |
| 12 | 0.9089 ± 0.0003 | 0.9119 ± 0.0005 |

Monoton artış, ama **doygunluk** ve hiç kapanmayan ~0.003 boşluk. Kuantum tarafın 4→6 sıçraması (0.008) devrenin ifade gücünün ilk eşikte kazanıldığını, sonrasının azalan getiri olduğunu gösteriyor.

### 7.5 Derinlik ve entanglement (6 qubit)

| Konfigürasyon | Macro AUC |
|---|---|
| depth 1, ring | 0.8743 ± 0.0037 |
| depth 2, ring (referans) | 0.9036 ± 0.0004 |
| depth 4, ring | 0.8955 ± 0.0006 |
| depth 2, linear | 0.9027 ± 0.0003 |
| depth 2, all-to-all | 0.8978 ± 0.0012 |

**Monoton değil:** d1 → d2 büyük kazanç, d2 → d4 **kayıp**. all-to-all, ring'in altında — barren-plateau teorisiyle aynı yönde (fazla dolanıklık optimizasyonu zorlaştırıyor).

### 7.6 Veri verimliliği

| Train kaydı | Kuantum | Klasik | Fark |
|---|---|---|---|
| 854 (%5) | 0.8468 | 0.8727 | −0.026 |
| 4.271 (%25) | 0.8923 | 0.9111 | −0.019 |
| 17.084 (%100) | 0.9073 | 0.9119 | −0.005 |

Kuantum readout daha çok veriye ihtiyaç duyuyor; fark daralıyor ama kapanmıyor.

### 7.7 Eksik lead dayanıklılığı

| Koşul | Lead | Kuantum | Klasik |
|---|---|---|---|
| Tümü | 12 | 0.9056 | 0.9120 |
| drop V4 | 11 | 0.9066 | 0.9117 |
| drop V1 | 11 | 0.8992 | 0.9039 |
| drop II | 11 | 0.9030 | 0.9070 |
| drop aVF | 11 | 0.9013 | 0.9075 |
| Limb yok | 6 | 0.8741 | 0.8756 |
| Prekordial yok | 6 | 0.8724 | 0.8740 |
| 2 lead | 2 | 0.8478 | 0.8477 |
| 1 lead | 1 | **0.8181** | 0.8145 |

Kademeli bozulma her iki tarafta da var. Kuantum **yalnızca uç durumda** (tek lead) çok az önde — örneklem gürültüsü sınırında (n=3 seed, ~0.004 fark), tekrar edilmesi gerekir.

### 7.8 ECG sinyal gürültüsü (temiz sinyal + artefakt, sonra encoder)

| Koşul | Kuantum | Klasik |
|---|---|---|
| Baseline wander 0.3 | 0.8923 | 0.9109 |
| Powerline 50 Hz 0.15 | 0.8909 | 0.9091 |
| Gaussian, SNR 10 dB | 0.8840 | 0.8957 |
| EMG 0.15 | 0.8731 | 0.8809 |

Not: gürültü **temizlenmiş sinyale** ekleniyor; 0.5–40 Hz band-pass 50 Hz'i tamamen silerdi, bu yüzden "pipeline'dan sağ çıkan artık artefakt" protokolü kullanıldı.

### 7.9 Kuantum gürültüsü ve finite-shot

| Koşul | Macro AUC |
|---|---|
| q4 ideal (analitik) | 0.8925 ± 0.0020 |
| q4 depolarizing p=0.02 | 0.8906 ± 0.0020 |
| q6 ideal (analitik) | 0.9043 ± 0.0009 |
| q6 depolarizing p=0.001 | 0.9042 ± 0.0008 |
| q4, 1024 shot | 0.8925 ± 0.0019 |
| q4, 4096 shot | 0.8924 ± 0.0021 |
| q6, 1024 shot | 0.9039 ± 0.0006 |
| q6, 4096 shot | 0.9042 ± 0.0008 |

**Kritik:** p = 0.02'ye kadar depolarizing maliyeti **0.0018**, shot etkisi **≤ 0.0004**. Yani kuantum readout'un 0.007'lik açığı donanım gürültüsüyle açıklanamaz.

Protokol notu: finite-shot, eğitimden sonra **çıkarımda** ölçüldü. Nedeni teknik: PennyLane'de parameter-shift, broadcast edilmiş tape'lerin gradyanını desteklemiyor (`NotImplementedError`); shot'lı eğitim için batch'i tek tek dolaşmak gerekirdi. Çıkarım ölçümü aynı zamanda donanım kullanım rejimine karşılık gelir.

### 7.10 Ablasyon: encoder × graph topolojisi

| Varyant | Kuantum | Klasik |
|---|---|---|
| ResNet + **anatomical** | 0.8996 | **0.9107** |
| ResNet + **graph yok** | 0.9005 | 0.9101 |
| ResNet + **tam graph** | 0.8956 | 0.9033 |
| CNN + anatomical | 0.8996 | 0.9080 |
| SE-ResNet + anatomical | 0.9008 | 0.9067 |

Anatomik graph ≈ graph'sız; tam graph zararlı. **"Lead-aware" katkısı graph attention'dan değil, paylaşılan per-lead encoder'dan geliyor.** Bu, makalenin en sürprizli bulgusu.

### 7.11 Barren plateau (52 konfig, başlangıç gradyanları)

- Gradyan varyansı 4 → 12 qubit arasında **~4–6 mertebe** düşüyor.
- Derinlik arttıkça düşüş hızlanıyor.
- `all_to_all` sabit derinlikte en hızlı bozulan topoloji.
- En düşük: `ring | q12 | d6`, log10 var = **−10.12**.

Bu, 12 qubit civarında eğitimin zaten zor olduğunu — ve scaling eğrisindeki doygunluğu — açıklıyor.

### 7.12 Backend ölçümü (T4, bs=16, fwd+bwd)

| Backend | 4q | 6q | 8q | 12q |
|---|---|---|---|---|
| `default.qubit` (CPU) | 17.7 ms | 25.4 ms | 36.5 ms | **176 ms** |
| `lightning.qubit` | 48.5 ms | 72.7 ms | 97.8 ms | 204 ms |
| `lightning.gpu` | 211 ms | 330 ms | — | — |

Bu devre boyutlarında **CPU statevector GPU'dan hızlı** (host↔device senkronizasyonu baskın). Buna karşılık klasik encoder'da GPU **13–20×** hızlı (992 vs 49 örnek/s). Backend seçimi bu yüzden iş yüküne göre yapıldı, varsayımla değil.

Backend uyumu (adjoint vs backprop): max |Δ| = **2.7 × 10⁻⁸** (float32 gürültüsü seviyesi).

---

## 8. İstatistiksel yöntem

- **Seed düzeyi:** Wilcoxon signed-rank (5 seed). Uyarı: n=5'te ulaşılabilir en küçük iki-yönlü p = 0.031; gözlenen 0.0625. Bu test **güçsüz**, tek başına karar dayanağı yapılmadı.
- **Kayıt düzeyi (asıl test):** aynı 2.158 test kaydı üzerinde 2.000 yeniden örneklemeli paired bootstrap; ΔAUC ve %95 persentil CI.
- **Çokluk düzeltmesi:** planlanmış karşılaştırmalar için Holm-Bonferroni (tek karşılaştırma olduğu için düzeltme etkisiz, ama protokol kayıtlı).
- Tekrarlanabilirlik: tüm sayılar `reports/latest/statistics.json`'dan `tools/report.py` ve `tools/manuscript.py` ile üretiliyor; elle girilmiş tek bir değer yok.

---

## 9. Tehditler ve sınırlar

1. **Simülatör, donanım değil.** Sonuçlar statevector/density-matrix simülasyonuna dayanıyor; gerçek donanımda readout hatası ve kalibrasyon farkı eklenir. Depolarizing + shot taraması bunun bir kısmını kapatıyor ama tamamını değil.
2. **Tek merkez, tek veri kümesi.** PTB-XL; farklı cihaz/popülasyonlarda davranış bilinmiyor.
3. **Etiket gürültüsü.** PTB-XL süper sınıfları insan etiketli ve çok etiketli; ~0.93 AUC civarı pratik tavan. Bu, readout farklarını küçük gösteriyor olabilir (tavan etkisi).
4. **Seed sayısı değişken.** Ana karşılaştırmalar 5 seed; scaling/ablasyon 2–3. İkincil tablolarda s.d. güvenilirliği daha düşük.
5. **Bütçe kesintileri.** 07/07b/07c koşularından bazı konfigürasyonlar 4 saatlik bütçe nedeniyle sonradan ayrı işlere bölündü; tablo eksiksiz değilse gerekçesi budur (eksik noktalar raporda işaretli).
6. **Tek lead anomalisi.** Tek lead'de kuantumun önde görünmesi n=3 seed ve ~0.004 farkla sınırda; bağımsız tekrar gerekir.
7. **Joint eğitim farkı** mimari mi yoksa optimizasyon patolojisi mi? Barren-plateau bulgusu ikincisini destekliyor ama nedensel ayrım için devre gradyan normlarının eğitim boyunca izlenmesi gerekir (yapılmadı).

---

## 10. Yeniden üretim

```bash
# 1) kod paketini Kaggle'a (private dataset) yayınla
python tools/kaggle.py code

# 2) aşamaları çalıştır (GPU/CPU iş yüküne göre)
python tools/kaggle.py push 01                        # veri doğrulama
python tools/kaggle.py push 03 --gpu                  # klasik baz çizgiler
python tools/kaggle.py push 04                        # özellik baz çizgileri
python tools/kaggle.py push 06 --dataset alphanzcan/lahqnn-artifacts
python tools/kaggle.py push 06b --gpu
python tools/kaggle.py push 07 --dataset alphanzcan/lahqnn-artifacts
# ... 08/09/10/11/12/12b aynı desen

# 3) çıktıları topla ve analiz et
python tools/kaggle.py output 06
python tools/kaggle.py promote 06 --files backbone.pt frozen_features.npz
python tools/merge_runs.py
LAHQNN_ART=artifacts/merged LAHQNN_OUT=reports/latest python notebooks/13_statistical_analysis.py
LAHQNN_ART=artifacts/merged LAHQNN_OUT=reports/latest python notebooks/14_publication_figures.py
python tools/manuscript.py
python tools/report.py
```

Testler: `python -m unittest tests.test_core tests.test_stages` → **31 test, 1 skip** (lightning wheel yoksa backend-uyum testi atlanır, sahte geçmez).

---

## 11. Altyapı dersleri (Kaggle)

Bunlar saatler kaybettirdi; kodda kalıcı olarak çözüldü:

1. **Mount düzeni iki türlü:** `/kaggle/input/<slug>/` veya `/kaggle/input/datasets/<owner>/<slug>/`. Çözücü ikisini de tarıyor; artifacts için de aynısı.
2. **Eşzamanlı GPU oturumu 2.** Kuyrukta bekleyen de sayılıyor; yeni sürüm push etmek "hayalet" oturum bırakıp slotu kilitliyor → `kaggle kernels delete` ile temizleniyor.
3. **Dataset sürümleri asenkron.** Upload'dan hemen sonra push edilen kernel **önceki** sürümü bağlıyor → `wait_dataset_ready` şart.
4. **PennyLane tembel import.** Bağımlılık kurulumu modül import'undan sonra olduğu için module-level `import pennylane` tüm koşu boyunca `HAS_PENNYLANE=False` bırakıyordu.
5. **Dataset başlığı global olarak tekil** — çoklu hesap kullanırken owner adı başlığa eklenmeli.
6. **Çoklu hesap** `KAGGLE_CONFIG_DIR` ile izole edildi; varsayılan hesap OAuth'lu yeni CLI, diğerleri `kaggle.json` okuyan 2.0.1 CLI kullanıyor.
7. **Waveform cache `/kaggle/working` dışında** tutulmalı; aksi hâlde her kernel çıktısı 500 MB şişiyor.

---

## 12. Dosya haritası

```
src/lahqnn/          veri, ön işleme, encoder'lar, graf, kuantum, eğitim, metrik, sweep, harness
notebooks/           Kaggle aşama betikleri (00–14, 07b/c/d, 12b)
tools/kaggle.py      kod/artefakt dataset yayını, push/poll/output/promote, hesap seçimi
tools/merge_runs.py  aşama çıktılarını birleştirir (scaling.json derin birleştirme)
tools/report.py      RESULTS.md üretimi
tools/manuscript.py  LaTeX fragmanları (abstract/results/conclusion/tables)
tests/               31 unit + entegrasyon testi
manuscript/          lahqnn.tex + generated/
reports/latest/      RESULTS.md, statistics.json, figures/, tables/
PLAN.md              kararlar, sonuçlar, altyapı notları
```

---

## 13. Öneriler (sonraki adımlar)

1. **Joint eğitimde gradyan izleme:** devre parametrelerinin grad normu epoch boyunca düşüyor mu? Bu, "mimari mi optimizasyon mu" sorusunu kapatır.
2. **Tek lead anomalisini 10 seed ile tekrar et** — eğer gerçekse klinik olarak en ilginç bulgu bu.
3. **Fiziksel donanım:** aynı frozen feature cache ile IQM/IBM üzerinde readout çalıştırıp simülasyon farkını ölçmek.
4. **Görev zorlaştırma:** süper sınıf yerine 20+ diagnostik ifade (multi-label) — tavan etkisini kaldırıp readout farkını büyütebilir.
5. **Graf yapısını veriden öğrenmek:** anatomik önsel işe yaramadı; learnable/adjacency-adaptive graf denenebilir.
6. **Etiket gürültüsü modellemesi:** süper sınıf gürültüsü için label smoothing veya çok-etiketli soft target, 0.93 tavanını yukarı çekebilir.
