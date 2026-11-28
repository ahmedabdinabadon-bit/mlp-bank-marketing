"""Sınıflandırma metrikleri ve bootstrap güven aralıkları."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)


def classification_metrics(y_true, proba, threshold=0.5):
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "AP": average_precision_score(y_true, proba),
        "ROC_AUC": roc_auc_score(y_true, proba),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Sensitivity": recall_score(y_true, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_true, pred, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def bootstrap_ci(y_true, proba, n_boot=1000, seed=0, threshold=0.5, alpha=0.05):
    """Yüzdelik bootstrap %95 GA. İki sınıfı içermeyen örneklemler atlanır ve yeniden çekilir."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    n = len(y_true)
    stats, skipped = {"ROC_AUC": [], "AP": [], "F1": []}, 0
    while len(stats["AP"]) < n_boot:
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            skipped += 1
            continue
        p = proba[idx]
        stats["ROC_AUC"].append(roc_auc_score(yt, p))
        stats["AP"].append(average_precision_score(yt, p))
        stats["F1"].append(f1_score(yt, (p >= threshold).astype(int), zero_division=0))
    point = classification_metrics(y_true, proba, threshold)
    rows = []
    for k, v in stats.items():
        v = np.asarray(v)
        rows.append({"metric": k, "point": point[k],
                     "ci_low": np.quantile(v, alpha / 2), "ci_high": np.quantile(v, 1 - alpha / 2),
                     "boot_mean": v.mean(), "boot_sd": v.std(ddof=1),
                     "n_boot": n_boot, "n_skipped_single_class": skipped})
    return pd.DataFrame(rows)


def mean_sd_table(df, group_col, metric_cols):
    """Kat sonuçlarını 'ortalama ± örnek SD (ddof=1)' biçiminde özetler."""
    g = df.groupby(group_col)[metric_cols]
    mean, sd = g.mean(), g.std(ddof=1)
    out = mean.copy().astype(object)
    for c in metric_cols:
        out[c] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean[c], sd[c])]
    return out, mean, sd
