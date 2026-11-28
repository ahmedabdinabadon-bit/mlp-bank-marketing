"""Manuel/otomatik aday tanımları, inner CV değerlendirmesi ve nested CV."""
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import SEEDS
from .metrics import classification_metrics
from .model import train_mlp
from .preprocess import build_preprocessor

# ---------------------------------------------------------------------------
# Aday üretimi (nested CV başlamadan önce configs/ altına kaydedilir)
# ---------------------------------------------------------------------------
MANUAL_DEFAULTS = {"batch_size": 64, "dropout": 0.0, "activation": "relu",
                   "weight_decay": 1e-4, "clipping": False, "unknown_strategy": "category"}


def manual_candidates():
    m1 = {**MANUAL_DEFAULTS, "optimizer": "adamw", "hidden": [32], "scaler": "standard",
          "lr": 1e-3, "scheduler": True}
    return [
        {"code": "M1", "purpose": "Temel manuel konfigürasyon", **m1},
        {"code": "M2", "purpose": "Optimizer etkisi (Adam)", **{**m1, "optimizer": "adam"}},
        {"code": "M3", "purpose": "Optimizer etkisi (SGD+Momentum 0.9)", **{**m1, "optimizer": "sgd"}},
        {"code": "M4", "purpose": "Ölçekleme etkisi (MinMax)", **{**m1, "scaler": "minmax"}},
        {"code": "M5", "purpose": "Mimari etkisi (64,32)", **{**m1, "hidden": [64, 32]}},
        {"code": "M6", "purpose": "LR düşürme etkisi (scheduler kapalı)", **{**m1, "scheduler": False}},
    ]


SEARCH_SPACE = {
    "optimizer": ["sgd", "adam", "adamw"],
    "hidden": [[16], [32], [64], [64, 32], [128, 64]],
    "activation": ["relu", "tanh"],
    "lr_adam_adamw": [1e-4, 1e-2],
    "lr_sgd": [1e-3, 1e-1],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "batch_size": [32, 64, 128],
    "scaler": ["standard", "minmax", "robust"],
    "dropout": [0.0, 0.2],
    "clipping": [False, True],
    "candidates_per_optimizer": 2,
}


def random_candidates(seed=SEEDS["random_search"]):
    """Her optimizer için tam 2 aday; log-ölçekli LR. ParameterSampler ile tekrarlanabilir."""
    cands, k = [], 1
    for j, opt in enumerate(["sgd", "adam", "adamw"]):
        lo, hi = SEARCH_SPACE["lr_sgd"] if opt == "sgd" else SEARCH_SPACE["lr_adam_adamw"]
        dist = {
            "hidden": SEARCH_SPACE["hidden"], "activation": SEARCH_SPACE["activation"],
            "lr": loguniform(lo, hi), "weight_decay": SEARCH_SPACE["weight_decay"],
            "batch_size": SEARCH_SPACE["batch_size"], "scaler": SEARCH_SPACE["scaler"],
            "dropout": SEARCH_SPACE["dropout"], "clipping": SEARCH_SPACE["clipping"],
        }
        for p in ParameterSampler(dist, n_iter=2, random_state=seed + j):
            p = {kk: (v.item() if hasattr(v, "item") else v) for kk, v in p.items()}
            p["lr"] = float(round(p["lr"], 6))
            cands.append({"code": f"R{k}", "optimizer": opt, "scheduler": True,
                          "unknown_strategy": "category", **p})
            k += 1
    return cands


# ---------------------------------------------------------------------------
# Inner CV
# ---------------------------------------------------------------------------
def inner_cv_search(X, y, candidates, method, outer_fold, inner_seed=SEEDS["inner_cv"],
                    history_sink=None, verbose=True):
    """Her aday için 3 katlı inner CV; AP ile değerlendirme. Ham kat sonuçlarını döndürür."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=inner_seed)
    folds = list(skf.split(X, y))
    rows = []
    for cand in candidates:
        for i, (tr, va) in enumerate(folds):
            run_id = f"{method}|outer{outer_fold}|{cand['code']}|inner{i}"
            fm = train_mlp(X.iloc[tr], y[tr], cand, run_id=run_id)
            ap = average_precision_score(y[va], fm.predict_proba(X.iloc[va]))
            if history_sink is not None:
                history_sink.extend(fm.history)
            rows.append({"method": method, "outer_fold": outer_fold, "code": cand["code"],
                         "inner_fold": i, "AP": ap, **{k: v for k, v in fm.info.items() if k != "run_id"}})
        if verbose:
            aps = [r["AP"] for r in rows if r["code"] == cand["code"]]
            print(f"  [{method} outer={outer_fold}] {cand['code']}: AP={np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f}")
    return pd.DataFrame(rows)


def summarize_inner(raw, candidates):
    g = raw.groupby(["method", "outer_fold", "code"])
    s = g.agg(inner_AP_mean=("AP", "mean"), inner_AP_sd=("AP", lambda v: np.std(v, ddof=1)),
              mean_best_epoch=("best_epoch", "mean"), mean_stopped_epoch=("stopped_epoch", "mean"),
              total_time_s=("train_time_s", "sum"), n_params=("n_params", "first"),
              warnings=("warnings", lambda v: " | ".join(sorted({w for w in v if w})))).reset_index()
    params = pd.DataFrame([{k: (str(v) if isinstance(v, list) else v) for k, v in c.items()} for c in candidates])
    return s.merge(params, on="code", how="left")


def select_best(summary):
    """Önceden tanımlı kural: en yüksek inner mean AP; eşitlikte daha düşük SD, sonra kod sırası."""
    s = summary.sort_values(["inner_AP_mean", "inner_AP_sd", "code"], ascending=[False, True, True])
    return s.iloc[0]["code"]


# ---------------------------------------------------------------------------
# Referans modeller (sabit ön işleme kuralı: StandardScaler, clipping yok, unknown=kategori)
# ---------------------------------------------------------------------------
def reference_models():
    return {
        "Dummy(most_frequent)": Pipeline([("pre", build_preprocessor("standard")),
                                          ("clf", DummyClassifier(strategy="most_frequent"))]),
        "LogisticRegression": Pipeline([("pre", build_preprocessor("standard")),
                                        ("clf", LogisticRegression(max_iter=2000, random_state=SEEDS["python"]))]),
    }


# ---------------------------------------------------------------------------
# Nested CV
# ---------------------------------------------------------------------------
def run_nested_cv(X_dev, y_dev, manual, random_, verbose=True):
    outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEEDS["outer_cv"])
    inner_raw, outer_rows, histories, selections = [], [], [], []
    for k, (tr, ev) in enumerate(outer.split(X_dev, y_dev)):
        Xtr, ytr, Xev, yev = X_dev.iloc[tr], y_dev[tr], X_dev.iloc[ev], y_dev[ev]
        if verbose:
            print(f"Outer fold {k}: train={len(tr)} eval={len(ev)} pos_train={ytr.sum()} pos_eval={yev.sum()}")
        for method, cands in (("manual", manual), ("random", random_)):
            raw = inner_cv_search(Xtr, ytr, cands, method, k, history_sink=histories, verbose=verbose)
            inner_raw.append(raw)
            best = select_best(summarize_inner(raw, cands))
            cfg = next(c for c in cands if c["code"] == best)
            t0 = time.time()
            fm = train_mlp(Xtr, ytr, cfg, run_id=f"{method}|outer{k}|{best}|refit")
            histories.extend(fm.history)
            m = classification_metrics(yev, fm.predict_proba(Xev))
            outer_rows.append({"model": f"MLP-{method}", "outer_fold": k, "selected": best,
                               "best_epoch": fm.info["best_epoch"], "time_s": time.time() - t0, **m})
            selections.append({"method": method, "outer_fold": k, "selected": best})
        for name, pipe in reference_models().items():
            t0 = time.time()
            pipe.fit(Xtr, ytr)
            m = classification_metrics(yev, pipe.predict_proba(Xev)[:, 1])
            outer_rows.append({"model": name, "outer_fold": k, "selected": "-", "best_epoch": np.nan,
                               "time_s": time.time() - t0, **m})
    return (pd.concat(inner_raw, ignore_index=True), pd.DataFrame(outer_rows),
            pd.DataFrame(histories), pd.DataFrame(selections))
