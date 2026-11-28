# MLP ile Sınıflandırma: EDA, Ön İşleme, Hiperparametre Optimizasyonu ve Nested Cross-Validation

Yapay Sinir Ağları – Yüksek Lisans Ara Sınav Projesi  
Öğrenci: Ahmed Abdi Isse · Öğrenci no: 254210902

UCI Bank Marketing (`bank-additional.csv`, 4.119 gözlem) üzerinde PyTorch MLP ile ikili sınıflandırma.
Pozitif sınıf `y = "yes"` (1). `duration` değişkeni, görüşmeden önce bilinmediği için tüm modellerden çıkarılmıştır.

## Veri
- Kaynak: Moro, S., Rita, P. & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- Ham veri repoya eklenmez. `data/bank-additional.csv` yoksa notebook'lar resmi UCI zip dosyasını
  (https://archive.ics.uci.edu/static/public/222/bank+marketing.zip) indirip yalnızca `bank-additional.csv` dosyasını çıkarır.
  `bank-additional-full.csv` kullanılmaz.

## Kurulum ve çalıştırma
```bash
git clone https://github.com/<kullanici>/mlp-bank-marketing.git
cd mlp-bank-marketing
pip install -r requirements.txt
# (isteğe bağlı) adayları yeniden üret – aynı seed ile aynı dosyalar oluşur
python make_configs.py
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_nested_cv.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_final_test.ipynb
```
Google Colab: her notebook'un ilk hücresindeki `git clone` / `%cd` / `pip install` satırlarının yorumunu kaldırın.

**Çalıştırma sırası zorunludur:** 01 → 02 → 03. `03_final_test.ipynb`, test tahminlerini etiketsiz olarak
`results/test_predictions_locked.csv` dosyasına yazar ve **ayrı bir git commit** oluşturur; test etiketleri yalnızca bu
commit'ten sonra okunur.

## Seed politikası
Temel seed = öğrenci numarasının son beş hanesi + 2026 = 10902 + 2026 = **12928**.

| Amaç | Seed |
|---|---|
| Python `random` | 12928 |
| NumPy | 12929 |
| PyTorch (birincil ağırlık-başlangıç) | 12930 |
| Dev/test bölünmesi | 12931 |
| Outer CV | 12932 |
| Inner CV | 12933 |
| Early-stop alt bölünmesi | 12934 |
| Random search (optimizer başına +0/+1/+2) | 12935 |
| Bootstrap | 12936 |
| Kararlılık seed'leri (ilk = ana model) | 12930, 13030, 13130 |

## Metodoloji özeti
1. **Bölünme:** %80 development (3.295) / %20 test (824), sınıf oranı korunarak. `duration` hariç tüm özellikleri aynı
   olan 20 satır, dev ve test arasında bölünmesin diye aynı grupta tutulur (StratifiedGroupKFold, 5 kat → 1 kat test).
2. **EDA:** yalnızca development (`01_eda.ipynb`).
3. **Özel kodlar:** `pdays = 999` → `pdays_never_contacted = 1` bayrağı ve `pdays = NaN` (kat-içi median). "unknown"
   ayrı kategori olarak tutulur (NaN sayılmaz).
4. **Kat-içi ön işleme** (`src/preprocess.py`): `ColumnTransformer` – median imputation, isteğe bağlı 1.–99. yüzdelik
   clipping, Standard/MinMax/Robust scaler, `OneHotEncoder(handle_unknown="ignore")`. Her eğitimde yalnızca ilgili
   eğitim alt kümesinin %85'lik "fit" bölümünde fit edilir.
5. **MLP** (`src/model.py`): tek logit + `BCEWithLogitsLoss`, en fazla 150 epoch, early stopping (patience 15, en iyi
   ağırlıklar geri yüklenir), `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)`. Her ikisi de eğitim
   bölümünden ayrılan %15 stratified iç doğrulamanın BCE kaybını izler.
6. **Arama:** 6 manuel (M1–M6, `configs/manual_candidates.json`) + 6 otomatik (R1–R6, `ParameterSampler`, her optimizer
   için 2 aday, `configs/random_candidates.json`). Seçim inner CV mean AP ile yapılır.
7. **Nested CV:** Outer StratifiedKFold(3) × Inner StratifiedKFold(3). Toplam 108 iç eğitim + 6 refit. Referans
   modeller: Dummy (most_frequent) ve LogisticRegression.
8. **Nihai seçim:** tam development üzerinde 3-fold inner CV (36 eğitim); en yüksek mean AP alan aday seçilir.
9. **Bağımsız test:** 3 seed ile kilitli tahminler, ardından metrikler, 1.000 tekrarlı bootstrap %95 GA (ROC-AUC, AP, F1),
   ROC/PR eğrileri, confusion matrix ve FP/FN analizi.

## Repository yapısı
| Yol | İçerik |
|---|---|
| `src/` | config/seed, veri, ön işleme, MLP + eğitim döngüsü, arama/nested CV, metrikler |
| `configs/` | arama uzayı, M1–M6, R1–R6, eğitim ayarları (nested CV öncesi commit edildi) |
| `01_eda.ipynb` | bölünme + development-only EDA |
| `02_nested_cv.ipynb` | kat-içi ön işleme, manuel/otomatik arama, nested CV, nihai seçim |
| `03_final_test.ipynb` | nihai eğitim, kilitli tahminler, test metrikleri, bootstrap, grafikler |
| `results/` | `dataset_split.csv`, `manual_search_results.csv`, `random_search_results.csv`, `outer_cv_results.csv`, `outer_cv_mean_sd.csv`, `final_hyperparameters.json`, `test_predictions_locked.csv`, `test_metrics.csv`, `test_bootstrap_ci.csv`, `seed_stability_results.csv`, eğitim geçmişleri (CSV), `system_info.json` |
| `figures/` | raporda kullanılan tüm grafikler (kodla üretilmiştir) |
| `models/` | nihai MLP ağırlıkları (`.pt`), kat-içi öğrenilmiş ön işleyiciler ve LogReg (`.joblib`) |
| `build_notebooks.py` | notebook kaynaklarını üretir |

## Sınırlamalar
- Aynı müşteriye ait kayıtlar için kimlik bilgisi yoktur. Rastgele bölünme, kişiden bağımsız ya da zamansal genellemeyi kanıtlamaz.
- Veri kamuya açık olduğu için test etiketlerine her zaman erişilebilir. Kilit commit'i kör testin garantisi değildir,
  sadece deneylerin zaman sırasını kaydeder.
- Outer CV'de n = 3 kat vardır. SD değerleri güven aralığı gibi yorumlanmamalıdır.

## Sistem / kütüphane sürümleri
`results/system_info.json` dosyasına çalıştırma anında yazılır.
