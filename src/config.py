"""Proje genel ayarları: yollar, seed politikası ve sabit eğitim kuralları."""
from pathlib import Path
import json
import os
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "bank-additional.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

# ---------------------------------------------------------------------------
# Seed politikası
# Temel seed = öğrenci numarasının son beş hanesi + 2026
# Öğrenci no: 254210902 -> son beş hane 10902 -> 10902 + 2026 = 12928
# ---------------------------------------------------------------------------
STUDENT_LAST5 = 10902
BASE_SEED = STUDENT_LAST5 + 2026  # 12928

SEEDS = {
    "python": BASE_SEED,
    "numpy": BASE_SEED + 1,
    "torch": BASE_SEED + 2,           # birincil ağırlık-başlangıç seed'i
    "dev_test_split": BASE_SEED + 3,
    "outer_cv": BASE_SEED + 4,
    "inner_cv": BASE_SEED + 5,
    "early_stop_split": BASE_SEED + 6,
    "random_search": BASE_SEED + 7,
    "bootstrap": BASE_SEED + 8,
}
# Kararlılık analizi için önceden ilan edilen üç ağırlık-başlangıç seed'i.
# İlki birincil (ana) model seed'idir.
STABILITY_SEEDS = [SEEDS["torch"], BASE_SEED + 102, BASE_SEED + 202]
PRIMARY_SEED = STABILITY_SEEDS[0]

TARGET = "y"
DROP_COLS = ["duration"]  # görüşmeden önce bilinmediği için önceden çıkarıldı

NUMERIC_COLS = [
    "age", "campaign", "pdays", "previous", "emp.var.rate",
    "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
    "pdays_never_contacted",
]
CATEGORICAL_COLS = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]


def set_global_seeds(seed: int = BASE_SEED) -> None:
    """Python, NumPy ve PyTorch seed'lerini deterministik biçimde ayarlar."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_json(name: str):
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
