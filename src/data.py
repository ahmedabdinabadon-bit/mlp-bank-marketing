"""Veri yükleme, durumsuz (stateless) özellik hazırlığı ve dev/test bölünmesi."""
import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import (DATA_FILE, DROP_COLS, RESULTS_DIR, SEEDS, TARGET,
                     UCI_ZIP_URL)


def ensure_data() -> None:
    """bank-additional.csv yoksa UCI'den indirir (Colab için)."""
    if DATA_FILE.exists():
        return
    import urllib.request

    print("Veri indiriliyor:", UCI_ZIP_URL)
    raw = urllib.request.urlopen(UCI_ZIP_URL).read()
    outer = zipfile.ZipFile(io.BytesIO(raw))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    member = [n for n in inner.namelist() if n.endswith("bank-additional/bank-additional.csv")][0]
    DATA_FILE.write_bytes(inner.read(member))
    print("Kaydedildi:", DATA_FILE)


def load_raw() -> pd.DataFrame:
    ensure_data()
    df = pd.read_csv(DATA_FILE, sep=";")
    assert df.shape == (4119, 21), f"Beklenmeyen boyut: {df.shape}"
    assert set(df[TARGET].unique()) == {"yes", "no"}
    return df


def prepare_features(df: pd.DataFrame):
    """Satır bazlı, veriden parametre öğrenmeyen dönüşümler.

    - duration çıkarılır (uygulama kuralı).
    - y: yes -> 1, no -> 0.
    - pdays = 999 "daha önce temas yok" anlamına gelir: ayrı bir ikili bayrak
      oluşturulur ve 999 değeri NaN yapılır; NaN daha sonra kat-içi median ile
      doldurulur. Satır silinmez.
    - "unknown" kategorileri burada değiştirilmez (ön işleme seçeneğidir).
    """
    df = df.drop(columns=DROP_COLS).copy()
    y = (df.pop(TARGET) == "yes").astype(int).to_numpy()
    df["pdays_never_contacted"] = (df["pdays"] == 999).astype(int)
    df["pdays"] = df["pdays"].where(df["pdays"] != 999, np.nan).astype(float)
    return df, y


def feature_hash_groups(X: pd.DataFrame) -> np.ndarray:
    """Özellikleri tamamen aynı olan satırlara aynı grup kimliğini verir."""
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    _, groups = np.unique(h, return_inverse=True)
    return groups


def make_dev_test_split(X: pd.DataFrame, y: np.ndarray):
    """%80 development / %20 test, sınıf oranını koruyan ve özellikleri aynı
    satırları aynı tarafta tutan bölünme (StratifiedGroupKFold, 5 kat -> 1 kat test)."""
    groups = feature_hash_groups(X)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEEDS["dev_test_split"])
    dev_idx, test_idx = next(sgkf.split(X, y, groups))
    return np.sort(dev_idx), np.sort(test_idx), groups


def save_split(idx_dev, idx_test, y, path=None):
    path = path or RESULTS_DIR / "dataset_split.csv"
    rows = [(int(i), "development") for i in idx_dev] + [(int(i), "test") for i in idx_test]
    split = pd.DataFrame(rows, columns=["original_row_index", "subset"]).sort_values("original_row_index")
    split.to_csv(path, index=False)
    summary = pd.DataFrame({
        "subset": ["development", "test", "all"],
        "n": [len(idx_dev), len(idx_test), len(y)],
        "n_pos": [int(y[idx_dev].sum()), int(y[idx_test].sum()), int(y.sum())],
    })
    summary["pos_rate"] = (summary["n_pos"] / summary["n"]).round(4)
    summary.to_csv(RESULTS_DIR / "dataset_split_summary.csv", index=False)
    return split, summary


def load_split():
    """Kayıtlı bölünmeyi okur. Test etiketleri burada DÖNDÜRÜLMEZ."""
    df = load_raw()
    X, y = prepare_features(df)
    split = pd.read_csv(RESULTS_DIR / "dataset_split.csv")
    dev_idx = split.loc[split.subset == "development", "original_row_index"].to_numpy()
    test_idx = split.loc[split.subset == "test", "original_row_index"].to_numpy()
    X_dev = X.iloc[dev_idx].reset_index(drop=True)
    y_dev = y[dev_idx]
    X_test = X.iloc[test_idx].reset_index(drop=True)
    return X_dev, y_dev, X_test, dev_idx, test_idx


def load_test_labels():
    """Yalnızca kilitli tahminler commit edildikten sonra çağrılmalıdır."""
    df = load_raw()
    _, y = prepare_features(df)
    split = pd.read_csv(RESULTS_DIR / "dataset_split.csv")
    test_idx = split.loc[split.subset == "test", "original_row_index"].to_numpy()
    return y[test_idx], test_idx
