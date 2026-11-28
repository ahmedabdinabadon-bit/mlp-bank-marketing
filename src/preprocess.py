"""Kat-içi (fold-local) ön işleme. Tüm fit işlemleri yalnızca ilgili eğitim
alt kümesinde yapılır; diğer alt kümelere sadece transform uygulanır."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   OneHotEncoder, RobustScaler, StandardScaler)

from .config import CATEGORICAL_COLS, NUMERIC_COLS

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Eğitim katında öğrenilen alt/üst yüzdelik eşiklerle kırpma (winsorizing)."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _unknown_to_nan(X):
    X = pd.DataFrame(X).copy()
    return X.where(X != "unknown", np.nan)


def build_preprocessor(scaler: str = "standard", clipping: bool = False,
                       unknown_strategy: str = "category") -> ColumnTransformer:
    """
    scaler: standard | minmax | robust
    clipping: True ise sayısal özelliklere kat-içi 1.–99. yüzdelik kırpma
    unknown_strategy: "category" -> 'unknown' ayrı kategori;
                      "most_frequent" -> 'unknown' NaN kabul edilip kat-içi en sık sınıfla doldurulur
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if clipping:
        num_steps.append(("clip", QuantileClipper(0.01, 0.99)))
    num_steps.append(("scale", SCALERS[scaler]()))

    cat_steps = []
    if unknown_strategy == "most_frequent":
        cat_steps += [("unk2nan", FunctionTransformer(_unknown_to_nan, feature_names_out="one-to-one")),
                      ("impute", SimpleImputer(strategy="most_frequent"))]
    cat_steps.append(("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))

    return ColumnTransformer(
        [("num", Pipeline(num_steps), NUMERIC_COLS),
         ("cat", Pipeline(cat_steps), CATEGORICAL_COLS)],
        remainder="drop",
    )
