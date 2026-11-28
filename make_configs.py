"""Manuel ve otomatik adayları nested CV başlamadan ÖNCE configs/ altına sabitler."""
from src.config import CONFIG_DIR, SEEDS, BASE_SEED, STABILITY_SEEDS, PRIMARY_SEED, save_json
from src.search import manual_candidates, random_candidates, SEARCH_SPACE, MANUAL_DEFAULTS
from src import model as M

save_json(manual_candidates(), CONFIG_DIR / "manual_candidates.json")
save_json(random_candidates(), CONFIG_DIR / "random_candidates.json")
save_json({**SEARCH_SPACE, "sampler": "sklearn.model_selection.ParameterSampler",
           "lr_distribution": "scipy.stats.loguniform", "random_state_base": SEEDS["random_search"]},
          CONFIG_DIR / "search_space.json")
save_json({
    "base_seed": BASE_SEED, "seed_formula": "10902 (öğrenci no son 5 hane) + 2026",
    "derived_seeds": SEEDS, "stability_seeds": STABILITY_SEEDS, "primary_seed": PRIMARY_SEED,
    "max_epochs": M.MAX_EPOCHS, "early_stopping": {"patience": M.ES_PATIENCE, "restore_best_weights": True,
        "monitor": "internal validation BCE (mode=min)", "monitor_fraction": M.ES_MONITOR_FRAC},
    "lr_scheduler": {"type": "ReduceLROnPlateau", "factor": M.SCHED_FACTOR, "patience": M.SCHED_PATIENCE,
        "min_lr": M.SCHED_MIN_LR, "mode": "min"},
    "sgd_momentum": M.SGD_MOMENTUM, "loss": "BCEWithLogitsLoss", "output": "single logit + sigmoid",
    "hp_selection_metric": "inner CV mean average_precision_score (AP)",
    "selection_rule": "en yüksek inner mean AP; eşitlikte düşük SD, sonra kod sırası",
    "threshold": 0.5, "outer_cv": "StratifiedKFold(3, shuffle=True)", "inner_cv": "StratifiedKFold(3, shuffle=True)",
    "manual_defaults": MANUAL_DEFAULTS,
    "pdays_rule": "999 -> pdays_never_contacted=1 bayrağı ve pdays=NaN (kat-içi median)",
    "unknown_rule": "'unknown' ayrı kategori (tüm adaylarda)",
}, CONFIG_DIR / "training.json")
print(open(CONFIG_DIR / "random_candidates.json").read())
