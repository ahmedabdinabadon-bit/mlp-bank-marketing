"""Notebook'ları nbformat ile üretir (kaynak kontrolü kolay olsun diye)."""
import nbformat as nbf


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip("\n"))
               for c in cells]
    return n


SETUP = r'''
# Colab'da çalıştırıyorsanız önce repoyu klonlayın:
# !git clone https://github.com/<kullanici>/mlp-bank-marketing.git
# %cd mlp-bank-marketing
# !pip install -q -r requirements.txt
import sys, os
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import warnings; warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.config import *
set_global_seeds(BASE_SEED)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
print("BASE_SEED =", BASE_SEED); print(SEEDS)
'''

# =============================================================================
EDA = [
r'''md:# 01 – Veri Bölünmesi ve Keşifsel Veri Analizi (yalnızca Development)

Bu notebook (i) ham verinin doğru okunduğunu kontrol eder, (ii) %80/%20 stratified dev/test bölünmesini yapıp
`results/dataset_split.csv` dosyasına kaydeder, (iii) EDA'yı **yalnızca development** verisi üzerinde yapar.
Test satırları bu notebook'ta bölünmeden sonra hiçbir analizde kullanılmaz.''',
SETUP,
r'''md:## 1. Ham verinin kontrolü''',
r'''
from src.data import load_raw, prepare_features, make_dev_test_split, save_split
raw = load_raw()
print(raw.shape); display(raw.head(3))
print(raw.dtypes.value_counts())
print("Hedef etiketleri:", raw["y"].value_counts().to_dict())
''',
r'''md:## 2. Kopya kayıt kontrolü
`duration` çıkarıldıktan sonra tüm özellikleri aynı olan satırlar incelenir. Bu satırlar farklı görüşmeler olabilir
(duration ile ayrışıyorlardı), bu yüzden silinmez; ancak dev/test bölünmesinde **aynı özellik vektörüne sahip satırlar
aynı tarafta** tutulur (StratifiedGroupKFold, grup = özellik hash'i).''',
r'''
X_all, y_all = prepare_features(raw)
print("Ham veride tam kopya satır (duration dahil):", raw.duplicated().sum())
print("duration hariç tam kopya (y dahil):", pd.concat([X_all, pd.Series(y_all, name='y')], axis=1).duplicated().sum())
print("duration hariç özellik kopyası (y hariç):", X_all.duplicated().sum())
dup_mask = X_all.duplicated(keep=False)
conflict = pd.DataFrame({"g": pd.util.hash_pandas_object(X_all, index=False), "y": y_all})[dup_mask].groupby("g").y.nunique()
print("Kopya grubu sayısı:", len(conflict), "| farklı etiketli grup:", int((conflict > 1).sum()))
''',
r'''md:## 3. Stratified dev/test bölünmesi''',
r'''
dev_idx, test_idx, groups = make_dev_test_split(X_all, y_all)
split, split_summary = save_split(dev_idx, test_idx, y_all)
display(split_summary)
assert len(set(groups[dev_idx]) & set(groups[test_idx])) == 0, "Kopya grup iki tarafa düştü!"
# Bundan sonra YALNIZCA development kullanılır
dev = raw.iloc[dev_idx].drop(columns=["duration"]).reset_index(drop=True)
del raw, X_all, y_all  # test satırlarına yanlışlıkla erişimi önlemek için
''',
r'''md:## 4. Özellik türleri, benzersiz değerler, eksik ve özel kodlu değerler''',
r'''
num_cols = ["age","campaign","pdays","previous","emp.var.rate","cons.price.idx","cons.conf.idx","euribor3m","nr.employed"]
cat_cols = ["job","marital","education","default","housing","loan","contact","month","day_of_week","poutcome"]
info = pd.DataFrame({
    "tür": ["sayısal" if c in num_cols else "kategorik" for c in num_cols + cat_cols],
    "dtype": [str(dev[c].dtype) for c in num_cols + cat_cols],
    "benzersiz": [dev[c].nunique() for c in num_cols + cat_cols],
    "NaN": [int(dev[c].isna().sum()) for c in num_cols + cat_cols],
    "'unknown'": [int((dev[c] == "unknown").sum()) if c in cat_cols else 0 for c in num_cols + cat_cols],
    "pdays=999": [int((dev[c] == 999).sum()) if c == "pdays" else 0 for c in num_cols + cat_cols],
}, index=num_cols + cat_cols)
info["'unknown' %"] = (100 * info["'unknown'"] / len(dev)).round(2)
info.to_csv("results/eda_feature_overview.csv"); display(info)
''',
r'''md:## 5. Sınıf dağılımı''',
r'''
cls = dev["y"].value_counts().rename_axis("y").to_frame("n"); cls["%"] = (100 * cls.n / cls.n.sum()).round(2)
cls.to_csv("results/eda_class_distribution.csv"); display(cls)
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.bar(["no (0)", "yes (1)"], [cls.loc["no","n"], cls.loc["yes","n"]], color=["#8da0cb", "#fc8d62"])
for i, v in enumerate([cls.loc["no","n"], cls.loc["yes","n"]]):
    ax.text(i, v + 20, f"{v} (%{100*v/len(dev):.1f})", ha="center")
ax.set_ylabel("Gözlem sayısı"); ax.set_title("Development sınıf dağılımı")
fig.savefig("figures/eda_class_distribution.png"); plt.show()
print(f"Çoğunluk sınıfı tahmini accuracy = {cls['%'].max():.1f}% -> accuracy yanıltıcıdır; AP birincil metriktir.")
''',
r'''md:## 6. Sayısal özellikler: tanımlayıcı istatistikler, histogram, boxplot
`pdays` için istatistikler 999 kodu hariç tutularak (yalnızca daha önce temas edilmiş müşteriler) verilir.''',
r'''
d = dev[num_cols].copy(); d["pdays"] = d["pdays"].where(d["pdays"] != 999)
desc = pd.DataFrame({"n": d.count(), "ortalama": d.mean(), "medyan": d.median(), "SD": d.std(),
                     "Q1": d.quantile(.25), "Q3": d.quantile(.75), "min": d.min(), "maks": d.max(),
                     "çarpıklık": d.skew()})
desc["IQR"] = desc.Q3 - desc.Q1
desc = desc[["n","ortalama","medyan","SD","IQR","Q1","Q3","min","maks","çarpıklık"]].round(3)
desc.to_csv("results/eda_numeric_descriptives.csv"); display(desc)
''',
r'''
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, c in zip(axes.ravel(), num_cols):
    ax.hist(d[c].dropna(), bins=30, color="#66c2a5", edgecolor="white"); ax.set_title(c + (" (999 hariç)" if c == "pdays" else ""))
fig.suptitle("Sayısal özelliklerin dağılımı (development)"); fig.tight_layout()
fig.savefig("figures/eda_numeric_histograms.png"); plt.show()

fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, c in zip(axes.ravel(), num_cols):
    data = [d.loc[dev.y == "no", c].dropna(), d.loc[dev.y == "yes", c].dropna()]
    ax.boxplot(data, tick_labels=["no", "yes"])
    ax.set_title(c)
fig.suptitle("Hedefe göre boxplot (development)"); fig.tight_layout()
fig.savefig("figures/eda_numeric_boxplots_by_target.png"); plt.show()
''',
r'''md:## 7. Aykırı değerler (IQR ve yüzdelik yaklaşımı – yalnızca işaretleme)''',
r'''
rows = []
for c in num_cols:
    v = d[c].dropna(); q1, q3 = v.quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr; p1, p99 = v.quantile([.01, .99])
    rows.append({"özellik": c, "IQR_alt": lo, "IQR_üst": hi, "IQR_aykırı_n": int(((v < lo) | (v > hi)).sum()),
                 "IQR_aykırı_%": round(100 * ((v < lo) | (v > hi)).mean(), 2),
                 "P1": p1, "P99": p99, "P1-P99 dışı_n": int(((v < p1) | (v > p99)).sum())})
out = pd.DataFrame(rows).round(3); out.to_csv("results/eda_outliers.csv", index=False); display(out)
''',
r'''md:## 8. Kategorik özellikler ve "unknown" kodları''',
r'''
freq = []
for c in cat_cols:
    vc = dev[c].value_counts()
    pos = dev.groupby(c)["y"].apply(lambda s: (s == "yes").mean())
    for k, n in vc.items():
        freq.append({"özellik": c, "kategori": k, "n": n, "%": round(100 * n / len(dev), 2), "yes_oranı": round(pos[k], 4)})
freq = pd.DataFrame(freq); freq.to_csv("results/eda_categorical_frequencies.csv", index=False)
display(freq[freq.kategori == "unknown"])
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, c in zip(axes.ravel(), ["job", "education", "default", "contact", "month", "poutcome"]):
    f = freq[freq["özellik"] == c].sort_values("n", ascending=True)
    ax.barh(f.kategori, f.n, color=["#e78ac3" if k == "unknown" else "#8da0cb" for k in f.kategori]); ax.set_title(c)
fig.suptitle("Seçili kategorik özellikler (pembe = 'unknown')"); fig.tight_layout()
fig.savefig("figures/eda_categorical_bars.png"); plt.show()
''',
r'''md:## 9. Korelasyon matrisi ve hedefe göre betimsel karşılaştırma''',
r'''
corr = d.assign(pdays_never_contacted=(dev.pdays == 999).astype(int)).corr(method="pearson")
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im); ax.set_title("Sayısal özellikler – Pearson korelasyonu (development)")
fig.savefig("figures/eda_correlation_matrix.png"); plt.show()
corr.round(3).to_csv("results/eda_correlation_matrix.csv")
by_y = d.assign(y=dev.y).groupby("y")[num_cols].agg(["mean", "median"]).T.round(3)
by_y.to_csv("results/eda_numeric_by_target.csv"); display(by_y)
''',
r'''md:## 10. EDA bulgularından test edilebilir deney hipotezleri

Aşağıdaki hipotezler EDA çıktıları görülerek ve **nested CV sonuçları görülmeden önce** yazılmıştır.
Her biri manuel M1–M6 adaylarından biriyle doğrudan sınanır.

* **H1 (ölçekleme):** `campaign`, `previous` gibi değişkenler sağa çarpık ve IQR'a göre belirgin aykırı değer
  içeriyor; makro-ekonomik değişkenler (`emp.var.rate`, `euribor3m`, `nr.employed`) güçlü biçimde birbirleriyle
  ilişkili. MinMax ölçekleme aykırı değerlere duyarlı olduğundan, **M4 (MinMax) iç CV AP değerinin M1 (Standard)
  değerinden düşük veya eşit olması** beklenir.
* **H2 (optimizer):** Aynı LR = 1e-3 ile SGD+Momentum'un, adaptif yöntemlere (Adam/AdamW) göre daha yavaş yakınsaması
  beklenir: **M3'ün en iyi epoch'u M1/M2'den daha geç olmalı ve AP'si daha düşük veya eşit olmalıdır**.
  Adam ile AdamW arasında (WD = 1e-4 küçük olduğu için) belirgin bir fark beklenmez.
* **H3 (mimari):** Pozitif sınıf ~%11 (az sayıda pozitif örnek) ve özellik sayısı one-hot sonrası ~61 olduğundan,
  daha büyük (64,32) ağ ek kapasiteden kazanç sağlamayabilir; **M5'in AP'sinin M1'den anlamlı derecede yüksek
  olmaması** (fark < 1 SD) beklenir.
* **H4 (scheduler):** ReduceLROnPlateau, kayıp platoya ulaştığında LR'yi yarıya indirerek daha düşük bir doğrulama
  kaybına ulaşmayı sağlar; **M6 (scheduler kapalı) en iyi doğrulama BCE değerinin M1'den yüksek veya eşit olması** beklenir.
* **Not (unknown / pdays):** `default` değişkenindeki "unknown" oranı yüksek ve "yes" kategorisi neredeyse yok;
  "unknown" grubunun pozitif oranı (~%6) genel orandan (~%11) belirgin biçimde farklı olduğu için bu kod bilgi
  taşıyor görünmektedir; bu nedenle "unknown" ayrı kategori olarak tutulur (NaN kabul edilmez). `pdays = 999` satırların büyük çoğunluğunu
  oluşturduğu için silinmez; ikili bayrak + kat-içi median ile kodlanır.''',
]

# =============================================================================
NESTED = [
r'''md:# 02 – Kat-içi Ön İşleme, Manuel/Otomatik Arama ve Nested CV

Akış: Development (%80) → Outer StratifiedKFold(3) → her outer-train içinde Inner StratifiedKFold(3) →
6 manuel (M1–M6) + 6 otomatik (R1–R6) aday → AP ile seçim → outer-train üzerinde yeniden eğitim → outer evaluation
üzerinde **yalnızca ölçüm**. Ardından tam development üzerinde tekrar inner CV ile nihai seçim.
Test verisi bu notebook'ta **yüklenmez bile** (yalnızca X_dev, y_dev kullanılır).''',
SETUP,
r'''
import json, time, platform, torch, sklearn
from src.data import load_split
from src.search import run_nested_cv, inner_cv_search, summarize_inner, select_best
from src.metrics import mean_sd_table
from src.model import train_mlp, n_params_formula
X_dev, y_dev, _X_test_unused, dev_idx, _ = load_split(); del _X_test_unused
manual = load_json("manual_candidates.json"); random_ = load_json("random_candidates.json")
print("Development:", X_dev.shape, "pozitif oranı:", y_dev.mean().round(4))
print(pd.DataFrame(manual).set_index("code")); print(pd.DataFrame(random_).set_index("code"))
sysinfo = {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
           "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
           "cuda": torch.cuda.is_available()}
save_json(sysinfo, "results/system_info.json"); sysinfo
''',
r'''md:## 1. Veri bölünmesi ve nested CV akış şeması''',
r'''
import matplotlib.patches as mp
fig, ax = plt.subplots(figsize=(11, 6.2)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 6.6)
def box(x, y, w, h, t, c):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1))
box(3.6, 5.8, 3.8, 0.6, "bank-additional.csv (4.119) – duration çıkarıldı", "#eeeeee")
box(1.0, 4.6, 4.3, 0.7, "Development %80 (3.295)\nEDA, nested CV, HP arama, nihai eğitim", "#c7e9c0")
box(6.6, 4.6, 3.6, 0.7, "Bağımsız Test %20 (824)\nkilitli – yalnızca son ölçüm", "#fcbba1")
arr(5.5, 5.8, 3.2, 5.3); arr(5.5, 5.8, 8.4, 5.3)
box(0.3, 3.2, 5.6, 0.9, "Outer StratifiedKFold (k=3)\nher kat: Outer-Train (2/3) | Outer-Evaluation (1/3, yalnızca ölçüm)", "#deebf7")
arr(3.2, 4.6, 3.1, 4.1)
box(0.3, 1.7, 5.6, 1.1, "Inner StratifiedKFold (k=3) – Outer-Train içinde\n6 manuel (M1–M6) ve 6 otomatik (R1–R6) aday\nInner-Val AP ile seçim -> Outer-Train'de refit", "#9ecae1")
arr(3.1, 3.2, 3.1, 2.8)
box(0.3, 0.2, 5.6, 1.1, "Her eğitim: Inner-Train -> %85 fit (ön işleme fit + ağırlık)\n+ %15 early-stop monitor (BCE; ES p=15, ReduceLROnPlateau)", "#6baed6")
arr(3.1, 1.7, 3.1, 1.3)
box(6.6, 2.9, 4.0, 1.2, "Tam Development üzerinde inner CV (3)\n12 aday -> en yüksek mean AP\n-> nihai konfigürasyon", "#c7e9c0")
box(6.6, 1.3, 4.0, 1.1, "Nihai eğitim (3 seed) -> test tahminleri\ntest_predictions_locked.csv (etiketsiz)\nayrı git commit", "#fdd0a2")
box(6.6, 0.1, 4.0, 0.8, "Ancak commit sonrası: test metrikleri,\nbootstrap %95 GA, ROC/PR", "#fcbba1")
arr(8.6, 2.9, 8.6, 2.4); arr(8.6, 1.3, 8.6, 0.9); arr(3.2, 4.6, 8.0, 4.1)
ax.set_title("Şekil 1 – Veri bölünmesi ve nested CV akışı")
fig.savefig("figures/fig01_split_nested_cv_flow.png"); plt.show()
''',
r'''md:## 2. Nested CV (3 outer × 3 inner × 12 aday = 108 iç eğitim + 6 refit + referans modeller)''',
r'''
t0 = time.time()
inner_raw, outer_res, hist_nested, selections = run_nested_cv(X_dev, y_dev, manual, random_)
print(f"Toplam süre: {(time.time()-t0)/60:.1f} dk | iç eğitim sayısı: {len(inner_raw)}")
inner_raw.to_csv("results/nested_inner_cv_raw.csv", index=False)
outer_res.to_csv("results/outer_cv_results.csv", index=False)
selections.to_csv("results/outer_cv_selections.csv", index=False)
hist_nested.to_csv("results/training_history_nested.csv", index=False)
display(selections)
''',
r'''md:## 3. Manuel (M1–M6) ve otomatik (R1–R6) arama tabloları
Her outer kat için iç CV mean AP ± SD; ayrıca 3 outer kat üzerinden ortalama.''',
r'''
summ = pd.concat([summarize_inner(inner_raw[inner_raw.method == "manual"], manual),
                  summarize_inner(inner_raw[inner_raw.method == "random"], random_)], ignore_index=True)
summ.loc[summ.method == "manual"].to_csv("results/manual_search_results.csv", index=False)
summ.loc[summ.method == "random"].to_csv("results/random_search_results.csv", index=False)
show = ["method", "outer_fold", "code", "inner_AP_mean", "inner_AP_sd", "mean_best_epoch", "total_time_s", "optimizer",
        "hidden", "activation", "lr", "weight_decay", "batch_size", "scaler", "dropout", "clipping", "scheduler", "warnings"]
display(summ[show].round(4))
across = summ.groupby(["method", "code"]).agg(AP_mean_over_outer=("inner_AP_mean", "mean"),
          AP_sd_over_outer=("inner_AP_mean", lambda v: v.std(ddof=1)), best_epoch=("mean_best_epoch", "mean"),
          time_s=("total_time_s", "sum")).round(4)
display(across)
''',
r'''md:## 4. Outer CV sonuçları – kat bazlı ve Mean ± SD (n = 3)
Not: Katlar bağımsız tekrarlar değildir; SD bir güven aralığı gibi yorumlanmamalıdır.''',
r'''
metric_cols = ["AP", "ROC_AUC", "F1", "Sensitivity", "Specificity", "Balanced_Accuracy", "Accuracy", "Precision"]
display(outer_res[["model", "outer_fold", "selected", "best_epoch", "time_s"] + metric_cols + ["TP", "FP", "TN", "FN"]].round(4))
txt, mean, sd = mean_sd_table(outer_res, "model", metric_cols + ["time_s"])
txt.to_csv("results/outer_cv_mean_sd.csv"); display(txt)
''',
r'''md:## 5. Manuel ve otomatik arama sonuçlarının karşılaştırmalı grafiği''',
r'''
a = across.reset_index()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
colors = ["#66c2a5" if m == "manual" else "#fc8d62" for m in a.method]
axes[0].bar(a.code, a.AP_mean_over_outer, yerr=a.AP_sd_over_outer, color=colors, capsize=3)
axes[0].set_ylabel("İç CV mean AP (3 outer kat ort. ± SD)"); axes[0].set_title("Adayların iç CV AP değerleri (yeşil=manuel, turuncu=otomatik)")
lo = max(0, a.AP_mean_over_outer.min() - 0.08); axes[0].set_ylim(lo, a.AP_mean_over_outer.max() + 0.05)
o = outer_res[outer_res.model.isin(["MLP-manual", "MLP-random", "LogisticRegression", "Dummy(most_frequent)"])]
mm = o.groupby("model").AP.agg(["mean", "std"]).loc[["MLP-manual", "MLP-random", "LogisticRegression", "Dummy(most_frequent)"]]
axes[1].bar(["MLP\nmanuel", "MLP\notomatik", "LogReg", "Dummy"], mm["mean"], yerr=mm["std"], capsize=4,
            color=["#66c2a5", "#fc8d62", "#8da0cb", "#bbbbbb"])
axes[1].axhline(y_dev.mean(), ls="--", c="gray", lw=1, label="pozitif oranı"); axes[1].legend(fontsize=8)
axes[1].set_title("Outer CV AP (Mean ± SD, n=3)"); axes[1].set_ylabel("AP")
fig.tight_layout(); fig.savefig("figures/fig05_manual_vs_random_search.png"); plt.show()
''',
r'''md:## 6. Tam Development üzerinde yeniden inner CV → nihai konfigürasyon (3 inner × 12 aday = 36 eğitim)
Önceden tanımlı kural: 12 aday içinden en yüksek development iç CV mean AP (eşitlikte düşük SD). Outer CV sonuçları
bu seçimde **kullanılmaz**.''',
r'''
hist_final_sel = []
raw_dev = pd.concat([inner_cv_search(X_dev, y_dev, manual, "manual", "dev", history_sink=hist_final_sel),
                     inner_cv_search(X_dev, y_dev, random_, "random", "dev", history_sink=hist_final_sel)], ignore_index=True)
raw_dev.to_csv("results/dev_inner_cv_raw.csv", index=False)
pd.DataFrame(hist_final_sel).to_csv("results/training_history_dev_selection.csv", index=False)
sd_m = summarize_inner(raw_dev[raw_dev.method == "manual"], manual)
sd_r = summarize_inner(raw_dev[raw_dev.method == "random"], random_)
dev_sel = pd.concat([sd_m, sd_r], ignore_index=True)
dev_sel.to_csv("results/dev_inner_cv_selection.csv", index=False)
best_manual, best_random = select_best(sd_m), select_best(sd_r)
final_code = select_best(dev_sel)
display(dev_sel[show[2:]].sort_values("inner_AP_mean", ascending=False).round(4))
print("Manuel en iyi:", best_manual, "| Otomatik en iyi:", best_random, "| NİHAİ:", final_code)
''',
r'''
cands = {c["code"]: c for c in manual + random_}
final_cfg = cands[final_code]
row = dev_sel.set_index("code").loc[final_code]
n_in = int(row.n_features) if "n_features" in row else None
final = {
    "final_code": final_code, "final_method": "manual" if final_code.startswith("M") else "random",
    "selection_rule": "tam development 3-fold inner CV'de en yüksek mean AP (eşitlikte düşük SD)",
    "dev_inner_AP_mean": float(row.inner_AP_mean), "dev_inner_AP_sd": float(row.inner_AP_sd),
    "best_manual": best_manual, "best_random": best_random,
    "config": final_cfg, "threshold": 0.5,
    "primary_seed": PRIMARY_SEED, "stability_seeds": STABILITY_SEEDS, "seeds": SEEDS,
    "n_params": int(row.n_params),
}
save_json(final, "results/final_hyperparameters.json"); final
''',
]

# =============================================================================
FINAL = [
r'''md:# 03 – Nihai Eğitim, Kilitli Test Tahminleri ve Bağımsız Test Değerlendirmesi

**Sıra zorunludur:** (1) nihai konfigürasyon 3 seed ile tüm development üzerinde eğitilir, (2) etiketsiz test
tahminleri `results/test_predictions_locked.csv` dosyasına yazılır ve **ayrı bir git commit** ile kaydedilir,
(3) ancak bundan sonra test etiketleri okunur ve metrikler hesaplanır. Test performansına göre modele, eşiğe
veya ön işlemeye müdahale edilmez. Ana model: birincil seed (`PRIMARY_SEED`).''',
SETUP,
r'''
import json, joblib, subprocess, torch
from src.data import load_split
from src.model import train_mlp, n_params_formula, MLP
from src.search import reference_models
X_dev, y_dev, X_test, dev_idx, test_idx = load_split()   # test için yalnızca X (etiket yok)
final = json.load(open("results/final_hyperparameters.json")); cfg = final["config"]
print("Nihai konfigürasyon:", final["final_code"], cfg); print("Ana seed:", PRIMARY_SEED, "| kararlılık seedleri:", STABILITY_SEEDS)
''',
r'''md:## 1. Nihai eğitim (tüm development; %15 iç early-stop alt doğrulama) – 3 seed''',
r'''
fitted, hist, infos = {}, [], []
for s in STABILITY_SEEDS:
    fm = train_mlp(X_dev, y_dev, cfg, torch_seed=s, run_id=f"final|{final['final_code']}|seed{s}")
    fitted[s] = fm; hist.extend(fm.history); infos.append({"seed": s, **fm.info})
    torch.save(fm.model.state_dict(), f"models/final_mlp_seed{s}.pt")
    joblib.dump(fm.preprocessor, f"models/final_preprocessor_seed{s}.joblib")
pd.DataFrame(hist).to_csv("results/training_history_final.csv", index=False)
pd.DataFrame(infos).to_csv("results/final_training_info.csv", index=False); display(pd.DataFrame(infos))
lr_ref = reference_models()["LogisticRegression"].fit(X_dev, y_dev)
joblib.dump(lr_ref, "models/final_logreg.joblib")
''',
r'''md:## 2. MLP mimari şeması ve öğrenilebilir parametre sayısı''',
r'''
fm = fitted[PRIMARY_SEED]; n_in = fm.info["n_features"]; hidden = list(cfg["hidden"])
print(fm.model)
print("Öğrenilebilir parametre (PyTorch):", fm.info["n_params"], "| formül:", n_params_formula(n_in, hidden))
layers = [n_in] + hidden + [1]; parts = []
prev = n_in
for h in hidden + [1]:
    parts.append(f"{prev}×{h} + {h} = {prev*h+h}"); prev = h
print("Katman bazlı:", " | ".join(parts))
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off")
xs = np.linspace(0.08, 0.92, len(layers))
names = [f"Girdi\n{n_in} özellik\n(one-hot + ölçekli)"] + [f"Gizli {i+1}\n{h} nöron\n{cfg.get('activation','relu')}" +
         (f" + dropout {cfg['dropout']}" if cfg.get('dropout',0) else "") for i, h in enumerate(hidden)] + ["Çıkış\n1 logit\n→ sigmoid"]
for i, (x, n) in enumerate(zip(xs, names)):
    k = min(layers[i], 8)
    for j, yy in enumerate(np.linspace(0.25, 0.85, k)):
        ax.add_patch(plt.Circle((x, yy), 0.018, color="#6baed6"))
        if i < len(layers) - 1:
            for yy2 in np.linspace(0.25, 0.85, min(layers[i+1], 8)):
                ax.plot([x, xs[i+1]], [yy, yy2], c="gray", lw=0.2)
    ax.text(x, 0.05, n, ha="center", va="center", fontsize=8.5)
ax.set_title(f"Şekil 3 – Nihai MLP ({final['final_code']}): {' → '.join(map(str, layers))}; "
             f"öğrenilebilir parametre = {fm.info['n_params']:,}  (kayıp: BCEWithLogitsLoss)", fontsize=9.5)
ax.set_xlim(0, 1); ax.set_ylim(-0.05, 0.95)
fig.savefig("figures/fig03_mlp_architecture.png"); plt.show()
''',
r'''md:## 3. Eğitim ve iç erken-durdurma doğrulama kaybı; epoch bazlı öğrenme oranı''',
r'''
h = pd.DataFrame(fitted[PRIMARY_SEED].history); be = fitted[PRIMARY_SEED].info["best_epoch"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
a1.plot(h.epoch, h.train_loss, label="Eğitim (fit) BCE"); a1.plot(h.epoch, h.val_loss, label="İç early-stop doğrulama BCE")
a1.axvline(be, ls="--", c="k", lw=1, label=f"en iyi epoch = {be}"); a1.set_xlabel("epoch"); a1.set_ylabel("BCE"); a1.legend()
a1.set_title("Nihai model (ana seed) kayıp eğrileri")
a2.step(h.epoch, h.lr, where="post"); a2.set_yscale("log"); a2.set_xlabel("epoch"); a2.set_ylabel("learning rate")
a2.set_title("ReduceLROnPlateau – epoch bazlı LR" if cfg.get("scheduler", True) else "Sabit LR (scheduler kapalı)")
fig.tight_layout(); fig.savefig("figures/fig04_loss_and_lr_final.png"); plt.show()

# Nested CV'den M1 ile M3 (optimizer karşılaştırması) eğrileri – aynı inner kat
hn = pd.read_csv("results/training_history_nested.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for code in ["M1", "M2", "M3", "M6"]:
    r = hn[hn.run_id == f"manual|outer0|{code}|inner0"]
    ax[0].plot(r.epoch, r.val_loss, label=code); ax[1].step(r.epoch, r.lr, where="post", label=code)
ax[0].set_title("İç doğrulama BCE (outer0 / inner0)"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].set_yscale("log"); ax[1].set_title("Learning rate (outer0 / inner0)"); ax[1].set_xlabel("epoch"); ax[1].legend()
fig.tight_layout(); fig.savefig("figures/fig04b_manual_loss_lr_comparison.png"); plt.show()
''',
r'''md:## 4. Test tahminlerinin kilitlenmesi (etiket sütunu YOK) ve ayrı commit''',
r'''
locked = pd.DataFrame({"original_row_index": test_idx})
for s in STABILITY_SEEDS:
    p = fitted[s].predict_proba(X_test)
    locked[f"mlp_proba_seed{s}"] = p; locked[f"mlp_pred_seed{s}"] = (p >= 0.5).astype(int)
locked["logreg_proba"] = lr_ref.predict_proba(X_test)[:, 1]; locked["logreg_pred"] = (locked.logreg_proba >= 0.5).astype(int)
assert "y" not in locked.columns
locked.to_csv("results/test_predictions_locked.csv", index=False)
save_json({"primary_model": f"MLP {final['final_code']} seed {PRIMARY_SEED}", "threshold": 0.5,
           "stability_seeds": STABILITY_SEEDS, "file": "results/test_predictions_locked.csv"},
          "results/locked_declaration.json")
print(locked.head())
''',
r'''
# Ayrı commit: tahminler + nihai konfigürasyon + modeller. (Repo yoksa uyarı verir.)
def git(*a): return subprocess.run(["git", *a], capture_output=True, text=True)
if git("rev-parse", "--is-inside-work-tree").returncode == 0:
    git("add", "results/test_predictions_locked.csv", "results/locked_declaration.json", "results/final_hyperparameters.json",
        "results/final_training_info.csv", "results/training_history_final.csv", "models/", "figures/fig03_mlp_architecture.png",
        "figures/fig04_loss_and_lr_final.png", "figures/fig04b_manual_loss_lr_comparison.png")
    r = git("commit", "-m", "Lock test predictions (no labels) before evaluation")
    print(r.stdout or r.stderr)
    LOCK_COMMIT = git("rev-parse", "HEAD").stdout.strip()
    assert "test_predictions_locked.csv" in git("show", "--name-only", "HEAD").stdout or "nothing to commit" in r.stdout
    print("Kilit commit:", LOCK_COMMIT)
else:
    print("UYARI: git repo bulunamadı – kilitli dosyayı şimdi elle commit edip push edin, sonra devam edin.")
''',
r'''md:## 5. Ancak şimdi: test etiketleri ve metrikler''',
r'''
from src.data import load_test_labels
from src.metrics import classification_metrics, bootstrap_ci
from sklearn.metrics import roc_curve, precision_recall_curve, ConfusionMatrixDisplay, confusion_matrix
y_test, tidx = load_test_labels(); assert (tidx == locked.original_row_index.values).all()
locked = pd.read_csv("results/test_predictions_locked.csv")   # kilitli dosyadan okunur
p_mlp = locked[f"mlp_proba_seed{PRIMARY_SEED}"].values; p_lr = locked.logreg_proba.values
rows = [{"model": f"MLP ({final['final_code']}, seed {PRIMARY_SEED})", **classification_metrics(y_test, p_mlp)},
        {"model": "LogisticRegression", **classification_metrics(y_test, p_lr)},
        {"model": "Dummy(most_frequent)", **classification_metrics(y_test, np.zeros(len(y_test)))}]
test_metrics = pd.DataFrame(rows); test_metrics.to_csv("results/test_metrics.csv", index=False)
display(test_metrics.round(4))
''',
r'''
ci = pd.concat([bootstrap_ci(y_test, p_mlp, 1000, SEEDS["bootstrap"]).assign(model="MLP"),
                bootstrap_ci(y_test, p_lr, 1000, SEEDS["bootstrap"]).assign(model="LogisticRegression")])
ci.to_csv("results/test_bootstrap_ci.csv", index=False); display(ci.round(4))
''',
r'''md:## 6. Seed kararlılığı (betimsel; en iyi seed seçilmez)''',
r'''
seed_rows = [{"seed": s, "primary": s == PRIMARY_SEED, **classification_metrics(y_test, locked[f"mlp_proba_seed{s}"].values),
              "best_epoch": fitted[s].info["best_epoch"]} for s in STABILITY_SEEDS]
seed_df = pd.DataFrame(seed_rows); seed_df.to_csv("results/seed_stability_results.csv", index=False)
cols = ["AP", "ROC_AUC", "F1", "Sensitivity", "Specificity", "Balanced_Accuracy", "Accuracy", "Precision"]
display(seed_df.round(4))
print(pd.DataFrame({"mean": seed_df[cols].mean(), "sd": seed_df[cols].std(ddof=1)}).round(4).T)
''',
r'''md:## 7. Confusion matrix, ROC ve Precision–Recall eğrileri''',
r'''
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (n, p) in zip(axes, [("MLP", p_mlp), ("Logistic Regression", p_lr)]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, (p >= .5).astype(int)), display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{n} – test (eşik 0.50)")
fig.tight_layout(); fig.savefig("figures/fig06_confusion_matrices_test.png"); plt.show()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for n, p in [("MLP", p_mlp), ("Logistic Regression", p_lr)]:
    m = classification_metrics(y_test, p)
    fpr, tpr, _ = roc_curve(y_test, p); a1.plot(fpr, tpr, label=f"{n} (ROC-AUC={m['ROC_AUC']:.3f})")
    pr, rc, _ = precision_recall_curve(y_test, p); a2.step(rc, pr, where="post", label=f"{n} (AP={m['AP']:.3f})")
a1.plot([0, 1], [0, 1], "--", c="gray"); a1.set_xlabel("1 − Specificity (FPR)"); a1.set_ylabel("Sensitivity (TPR)"); a1.set_title("ROC – bağımsız test"); a1.legend()
a2.axhline(y_test.mean(), ls="--", c="gray", label=f"pozitif oranı = {y_test.mean():.3f}"); a2.set_xlabel("Recall"); a2.set_ylabel("Precision")
a2.set_title("Precision–Recall – bağımsız test"); a2.legend()
fig.tight_layout(); fig.savefig("figures/fig07_roc_pr_test.png"); plt.show()
''',
r'''md:## 8. Başarısızlık (hata) analizi: False Positive / False Negative''',
r'''
from src.data import load_raw
raw_test = load_raw().iloc[test_idx].reset_index(drop=True)
pred = (p_mlp >= .5).astype(int)
raw_test["kind"] = np.select([(pred == 1) & (y_test == 1), (pred == 1) & (y_test == 0), (pred == 0) & (y_test == 1)], ["TP", "FP", "FN"], "TN")
raw_test["proba"] = p_mlp
print(raw_test.kind.value_counts())
num = ["age", "campaign", "previous", "euribor3m", "nr.employed", "emp.var.rate", "proba"]
err_num = raw_test.groupby("kind")[num].median().round(3); display(err_num)
err_cat = pd.concat({c: raw_test.groupby("kind")[c].agg(lambda s: s.value_counts(normalize=True).head(2).round(2).to_dict())
                     for c in ["poutcome", "contact", "month"]}, axis=1); display(err_cat)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist([p_mlp[y_test == 0], p_mlp[y_test == 1]], bins=30, label=["gerçek no", "gerçek yes"], stacked=False, alpha=.7)
ax.axvline(0.5, c="k", ls="--"); ax.set_xlabel("MLP olasılığı"); ax.legend(); ax.set_title("Test olasılık dağılımı ve eşik 0.50")
fig.savefig("figures/fig08_test_probability_hist.png"); plt.show()
err_num.to_csv("results/error_analysis_numeric.csv"); raw_test.groupby("kind").size().to_csv("results/error_analysis_counts.csv")
''',
r'''
# Sonuç dosyalarının commit'i (kilit commit'inden SONRA)
if git("rev-parse", "--is-inside-work-tree").returncode == 0:
    git("add", "results/", "figures/"); r = git("commit", "-m", "Test evaluation after locked predictions"); print(r.stdout or r.stderr)
    print(git("log", "--oneline", "-8").stdout)
''',
]

if __name__ == "__main__":
    for name, cells in [("01_eda.ipynb", EDA), ("02_nested_cv.ipynb", NESTED), ("03_final_test.ipynb", FINAL)]:
        nbf.write(nb(cells), name)
        print("yazıldı:", name)
