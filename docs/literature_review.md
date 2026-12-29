# Doğrulanmış Literatür Taraması (SCI-E / Scopus İndeksli Çalışmalar)

Bu dosya, BİM 535 Makineli Öğrenme final projesi kapsamında **Dry Bean Dataset (UCI)** ve kuru fasulye sınıflandırma problemi üzerine yayımlanmış, **SCI-E ve/veya Scopus indeksli** doğrulanmış akademik yayınları özetler. (arXiv ön baskıları ve indeks bilgisi doğrulanmayan kaynaklar, en az 5 indeksli makale şartına dahil edilmemiştir.)

---

## 1. İndeksli Akademik Yayınlar Özeti (6 Doğrulanmış Makale)

| # | Yazarlar (Yıl) | Dergi & İndeks | Veri Seti & Protokol | Kullanılan Yöntemler | Bildirilen Temel Sonuçlar |
|---|---|---|---|---|---|
| **[1]** | M. Koklu, I. A. Ozkan (2020) | *Computers and Electronics in Agriculture*, 174, 105507 (**SCI-E, Scopus, Q1**) | UCI Dry Bean (13.611 örnek, 16 morfolojik özellik, 7 sınıf); 10-katlı CV | MLP, SVM, DT, kNN | **SVM: %93,13**, DT: %92,52, MLP: %91,73, kNN: %87,92. Sınıf bazlı SVM: Bombay %100,00, Cali %95,03, Horoz %94,92, Seker %94,67, Dermason %94,36, Barbunya %92,36, Sira %86,84. |
| **[2]** | Y. S. Taspinar, M. Dogan, I. Cinar, R. Kursun, I. A. Ozkan, M. Koklu (2022) | *European Food Research and Technology*, 248(11), 2707–2725 (**SCI-E, Scopus**) | Ham RGB kuru fasulye görüntüleri (14 çeşit) | InceptionV3, VGG16, VGG19 + derin özniteliklerle SVM & LR | En yüksek uçtan uca CNN: **InceptionV3 %84,48** (VGG19 %81,03, VGG16 %80,63). Derin öznitelik + ML: VGG16+LR %83,71, VGG16+SVM %81,97. |
| **[3]** | M. Dogan, Y. S. Taspinar, I. Cinar, R. Kursun, I. A. Ozkan, M. Koklu (2023) | *Computers and Electronics in Agriculture*, 204, 107575 (**SCI-E, Scopus, Q1**) | 14 kuru fasulye çeşidi görüntü veri seti | GoogLeNet derin öznitelikleri + Salp Swarm Algoritması (SSA) ile optimize ELM | **SSA-ELM: %91,43** genel sınıflandırma doğruluğu. |
| **[4]** | S. Krishnan, S. K. Aruna, K. Kanagarathinam, E. Venugopal (2023) | *Scientific Programming*, vol. 2023, Art. 2556066 (**SCI-E / Scopus**) | UCI Dry Bean (13.611 örnek, 16 özellik, 7 sınıf); Box-Cox dönüşümü + rastgele alt örnekleme (undersampling), 80/20 bölme & 10-katlı CV | 22 ML algoritması: CatBoost, XGBoost, Random Forest, SVM, DT, kNN vb. | Test doğruluğu: **CatBoost %94,25** (10-katlı CV ort. %93,80), **XGBoost %93,57**, **Random Forest %93,29**. |
| **[5]** | M. Koeshardianto, K. E. Permana, D. S. Y. Kartika, W. Setiawan (2023) | *Communications in Mathematical Biology and Neuroscience*, vol. 2023, Art. ID 8225 (**Scopus**) | UCI Dry Bean (13.611 örnek, 16 özellik, 7 sınıf); Rastgele üst örnekleme (random oversampling) + Randomized Search | Decision Tree, Random Forest (50–300 ağaç) | **Random Forest (300 ağaç): %96,58** doğruluk, kesinlik, duyarlılık ve F1-skoru (*eleştirel not: veri bölünmesi öncesi/kapsamında uygulanan üst örnekleme performansı iyimser yönde şişirebilir*). |
| **[6]** | C.-Y. Lee, W. Wang, J.-Q. Huang (2024) | *Scientific Reports*, 14, 31058 (**SCI-E, Scopus, Q1**) | UCI Dry Bean (13.611 örnek, 16 özellik, 7 sınıf); Sınıf dengesizliği odaklı | Borderline-SMOTE (BLSMOTE) + K-Means + DT, RF, SVM | **BLSMOTE + K-Means + SVM**: Precision %97,36, Recall %97,43, F1 %97,39, AUC 0,9831. RF özellik önemi analizinde *Compactness*, *ShapeFactor3* ve *ShapeFactor1* öne çıkmıştır. |

---

## 2. IEEE Formatında Doğrulanmış Kaynakça

- **[1]** M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques," *Computers and Electronics in Agriculture*, vol. 174, Art. no. 105507, Jul. 2020, doi: 10.1016/j.compag.2020.105507.
- **[2]** M. Koklu and I. A. Ozkan, "Dry Bean Dataset," UCI Machine Learning Repository, 2020, doi: 10.24432/C50S4B.
- **[3]** Y. S. Taspinar, M. Dogan, I. Cinar, R. Kursun, I. A. Ozkan, and M. Koklu, "Computer vision classification of dry beans (*Phaseolus vulgaris* L.) based on deep transfer learning techniques," *European Food Research and Technology*, vol. 248, no. 11, pp. 2707–2725, Nov. 2022, doi: 10.1007/s00217-022-04080-1.
- **[4]** M. Dogan, Y. S. Taspinar, I. Cinar, R. Kursun, I. A. Ozkan, and M. Koklu, "Dry bean cultivars classification using deep CNN features and salp swarm algorithm based extreme learning machine," *Computers and Electronics in Agriculture*, vol. 204, Art. no. 107575, Jan. 2023, doi: 10.1016/j.compag.2022.107575.
- **[5]** S. Krishnan, S. K. Aruna, K. Kanagarathinam, and E. Venugopal, "Identification of dry bean varieties based on multiple attributes using CatBoost machine learning algorithm," *Scientific Programming*, vol. 2023, Art. no. 2556066, 2023, doi: 10.1155/2023/2556066.
- **[6]** M. Koeshardianto, K. E. Permana, D. S. Y. Kartika, and W. Setiawan, "Beans classification using decision tree and random forest with randomized search hyperparameter tuning," *Communications in Mathematical Biology and Neuroscience*, vol. 2023, Art. ID 8225, 2023, doi: 10.28919/cmbn/8225.
- **[7]** C.-Y. Lee, W. Wang, and J.-Q. Huang, "Clustering and classification for dry bean feature imbalanced data," *Scientific Reports*, vol. 14, Art. no. 31058, Dec. 2024, doi: 10.1038/s41598-024-82253-6.

---

## 3. Literatürdeki Metodolojik Boşluklar ve Bizim Çalışmamızın Katkısı

1. **Tekrarlı Kayıt (Duplicate) ve Veri Sızıntısı (Data Leakage) Kontrolü:** Literatürdeki birçok çalışma UCI Dry Bean veri setindeki tam tekrarlı satırları temizlemeden veya yeniden örnekleme (oversampling) adımlarını bölme sürecinden ayırmadan raporlamaktadır; bu durum aşırı iyimser (%96–97+) test skorlarına yol açabilmektedir. Çalışmamızda tam tekrarlı kayıtlar bölme öncesinde temizlenmekte, ölçeklendirme ve dönüşümler tamamen `Pipeline` içinde çapraz doğrulama katmanlarına hapsedilmektedir.
2. **Sistematik Varsayılan vs. Optimize Karşılaştırması + İstatistiksel Anlamlılık:** SVM ve Random Forest (ve referans KNN, XGBoost) modellerinin varsayılan ve GridSearchCV ile optimize edilmiş hâlleri hem %20 görülmemiş test setinde hem de Koklu & Ozkan [1] ile doğrudan karşılaştırılabilir 10-katlı çapraz doğrulamada değerlendirilmekte, modeller arası farklar **McNemar testi** ve **eşleştirilmiş 10-katlı CV testleri (paired t-test / Wilcoxon)** ile istatistiksel olarak sınanmaktadır.
3. **Çoklu Doğrusallık (Multicollinearity) ve Özellik Seçimi Ablasyon Analizi:** 16 morfolojik özellik arasında şiddetli çoklu doğrusallık (VIF ve Pearson korelasyonu) bulunduğu gösterilerek, eğitim seti tabanlı çoklu özellik önemi (RF MDI, Permütasyon Önemi, Karşılıklı Bilgi) ile $k \in \{4, 6, 8, 10, 12, 14, 16\}$ alt kümeleri üzerinde doğruluk–hız ödünleşimi nicel olarak analiz edilmektedir.
