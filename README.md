# Makine Öğrenmesi ile Kuru Fasulye Türlerinin Sınıflandırılması

**Erciyes Üniversitesi — Fen Bilimleri Enstitüsü, Bilgisayar Mühendisliği A.B.D.**  
**Ders:** BİM 535 Makineli Öğrenme (Doç. Dr. Nesibe YALÇIN)  
**Öğrenci:** Yusuf ÖCAL  

---

## 1. Proje Özeti

Bu çalışmada, UCI Machine Learning Repository üzerinde yayımlanan **Dry Bean Dataset** (Koklu & Ozkan, 2020) kullanılarak yedi farklı tescilli kuru fasulye türünün (*Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira*) 16 morfolojik öznitelik üzerinden çok sınıflı sınıflandırılması gerçekleştirilmiştir.

Çalışmanın temel odak ve katkıları şunlardır:
1. **Veri Sızıntısız (Leakage-Free) Deney Tasarımı:** Ham veri setindeki 13.611 kayıt incelenmiş, `HOROZ` sınıfına ait **68 adet tam tekrarlı (exact duplicate)** kayıt eğitim/test ayrımından önce temizlenerek 13.543 benzersiz örnek üzerinden katmanlı (%80 eğitim / %20 test) ayrım yapılmış; tüm ölçeklendirme (`StandardScaler`) ve güç dönüşümleri (`PowerTransformer` / Yeo-Johnson) `scikit-learn Pipeline` içerisinde çapraz doğrulama katmanlarına hapsedilmiştir.
2. **Sistematik Hiperparametre Optimizasyonu ve Çoklu Model Karşılaştırması:** Ana modeller olan **Destek Vektör Makineleri (SVM)** ve **Rastgele Orman (Random Forest)** ile referans modeller **K-En Yakın Komşu (KNN)** ve **Histogram Tabanlı Gradyan Artırma (HistGB)** algoritmalarının varsayılan ve `GridSearchCV` (katmanlı 5-katlı CV, `macro-F1` odaklı) ile optimize edilmiş performansları karşılaştırılmıştır.
3. **10-Katlı Çapraz Doğrulama ve İstatistiksel Anlamlılık:** Literatürdeki temel çalışma (Koklu & Ozkan, 2020) ile doğrudan karşılaştırılabilirlik için tüm optimize modeller 10-katlı katmanlı çapraz doğrulama ile sınanmış; modeller arası farklar **McNemar testi**, **eşleştirilmiş t-testi** ve **Wilcoxon işaretli sıralar testi** ile istatistiksel olarak değerlendirilmiştir.
4. **Çoklu Doğrusallık ve Özellik Seçimi Ablasyon Analizi:** 16 özellik arasında $|r| \ge 0.90$ olan 21 yüksek korelasyon çifti ve 317.672'ye ulaşan VIF değerleri tespit edilmiş; eğitim seti tabanlı çoklu önem ölçütleri (RF MDI, 5-katlı CV Permütasyon Önemi, Karşılıklı Bilgi) ile $k \in \{4, 6, 8, 10, 12, 14, 16\}$ alt kümeleri üzerinde performans–hız ödünleşimi incelenmiştir.

---

## 2. Veri Seti

- **Kaynak:** [UCI Machine Learning Repository — Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (`DOI: 10.24432/C50S4B`)
- **Ham / Temiz Örnek Sayısı:** 13.611 ham kayıt → 68 tekrarlı kayıt temizlendi → **13.543 benzersiz örnek** (10.834 eğitim, 2.709 görülmemiş test)
- **Eksik Değer:** 0
- **Özellik Sayısı:** 16 sayısal morfolojik özellik (12 boyut + 4 şekil faktörü)
- **Sınıf Sayısı:** 7 (*Dermason* 3.546, *Sira* 2.636, *Seker* 2.027, *Horoz* 1.860, *Cali* 1.630, *Barbunya* 1.322, *Bombay* 522; dengesizlik oranı **6,79:1**)

---

## 3. Temel Deneysel Bulgular

### 3.1. Görülmemiş %20 Test Seti Performansı (N = 2.709)

| Model | Aşama | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) | Macro OvR AUC | Eğitim (s) | Tahmin (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **SVM** | Varsayılan | 92,10 | 93,28 | 92,11 | 0,9945 | 0,97 | 168,70 |
| **SVM** | **Optimize** | **92,32** | **93,45** | **92,32** | **0,9952** | 1,07 | 135,14 |
| **Random Forest** | Varsayılan | 91,92 | 93,05 | 91,91 | 0,9920 | 1,82 | 16,96 |
| **Random Forest** | **Optimize** | 91,81 | 92,97 | 91,81 | 0,9932 | 6,20 | 51,45 |
| **KNN** | Varsayılan | 91,55 | 92,70 | 91,57 | 0,9832 | 0,003 | 151,01 |
| **KNN** | **Optimize** | 91,88 | 93,01 | 91,89 | 0,9919 | 0,064 | 52,27 |
| **HistGB** | Varsayılan | 92,06 | 93,24 | 92,06 | 0,9949 | 0,86 | 8,58 |
| **HistGB** | **Optimize** | 92,14 | 93,23 | 92,14 | 0,9951 | 2,19 | 16,55 |

### 3.2. 10-Katlı Katmanlı Çapraz Doğrulama (N = 13.543) ve İstatistiksel Anlamlılık

| Model (Optimize) | 10-Katlı CV Accuracy (%) | 10-Katlı CV Macro-F1 (%) | SVM ile Fark ($p$-değeri, Paired $t$ / Wilcoxon) |
|---|---:|---:|---|
| **SVM (Yeo-Johnson + RBF)** | **93,15 ± 0,76** | **94,26 ± 0,62** | Referans en iyi model |
| **HistGB** | 92,65 ± 0,72 | 93,87 ± 0,60 | $p = 0{,}0041$ / $p = 0{,}0098$ (SVM anlamlı üstün) |
| **KNN (Yeo-Johnson + Dist.)** | 92,66 ± 0,87 | 93,84 ± 0,74 | $p = 0{,}0051$ / $p = 0{,}0098$ (SVM anlamlı üstün) |
| **Random Forest (300 ağaç)** | 92,46 ± 0,88 | 93,54 ± 0,75 | $p = 0{,}0017$ / $p = 0{,}0059$ (SVM anlamlı üstün) |

- **Literatür Karşılaştırması:** Koklu & Ozkan (2020) tarafından 10-katlı CV ile bildirilen %93,13 SVM ve %87,92 KNN doğruluklarına karşılık, veri sızıntısız temizlenmiş veri setinde Yeo-Johnson dönüşümlü optimize SVM **%93,15**, optimize KNN ise **%92,66** (+4,74 puan) doğruluk elde etmiştir.
- **Özellik Seçimi Ablasyonu:** Permütasyon önemine göre seçilen **14 özellik** ile optimize SVM **%93,52** Test Macro-F1 (%92,40 Accuracy) değerine ulaşarak 16 özellikli tam modeli geride bırakmış; **12 özellik** (%25 boyut azaltma) ile hem SVM (%93,42 Macro-F1) hem de Random Forest (%93,24 Macro-F1, %21 daha hızlı eğitim) tam model performansını korumuş veya aşmıştır.
- **Hata Analizi:** *Bombay* sınıfı tüm modellerde **%100,00 F1** elde ederken, optimize SVM'in 208 test hatasının **%46,6'sı (97 hata)** yalnızca *Sira* ↔ *Dermason*, **%12,5'i (26 hata)** ise *Barbunya* ↔ *Cali* çiftlerinde yoğunlaşmaktadır.

---

## 4. Proje Yapısı

```text
proje/
├── data/                       # UCI Dry Bean resmi veri seti (xlsx, arff, txt)
├── src/
│   ├── config.py               # Sabitler, yollar ve özellik tanımları
│   ├── data_utils.py           # Veri yükleme, tekrarlı kayıt temizliği, katmanlı bölme
│   ├── eda.py                  # İstatistikler, korelasyon, VIF, PCA
│   ├── modeling.py             # Sızıntısız Pipeline, GridSearchCV, 10-katlı CV
│   ├── feature_selection.py    # RF MDI, CV Permütasyon, MI ve k=4..16 ablasyonu
│   ├── evaluation.py           # Test metrikleri, hata analizi, McNemar ve eşleştirilmiş testler
│   └── visualization.py        # 300-DPI akademik grafikler
├── run_pipeline.py             # Uçtan uca tekrarlanabilir deney betiği
├── results/                    # Tüm deney çıktıları (CSV & JSON)
├── figures/                    # 9 adet 300-DPI yayın kalitesinde grafik (PNG)
├── docs/
│   └── literature_review.md    # 6 doğrulanmış SCI-E / Scopus makale özeti ve IEEE kaynakça
└── requirements.txt
```

---

## 5. Kurulum ve Yeniden Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

Tüm deneyler `RANDOM_STATE = 42` sabit tohumu ile tamamen deterministik ve yeniden üretilebilir biçimde çalışır.
