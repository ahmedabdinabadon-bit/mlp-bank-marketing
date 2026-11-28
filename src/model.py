"""PyTorch MLP ve eğitim döngüsü (early stopping + ReduceLROnPlateau)."""
import copy
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from .config import SEEDS
from .preprocess import build_preprocessor

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}

# Ödevde sabitlenen eğitim kuralları
MAX_EPOCHS = 150
ES_PATIENCE = 15
ES_MONITOR_FRAC = 0.15
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 5
SCHED_MIN_LR = 1e-5
SGD_MOMENTUM = 0.9


class MLP(nn.Module):
    """Gizli katmanlar + tek logit çıkışı. Sigmoid yalnızca olasılık için uygulanır."""

    def __init__(self, n_in, hidden=(32,), activation="relu", dropout=0.0):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), ACTIVATIONS[activation]()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def n_params_formula(n_in, hidden):
    total, prev = 0, n_in
    for h in hidden:
        total += prev * h + h
        prev = h
    return total + prev + 1


def make_optimizer(name, params, lr, weight_decay):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=SGD_MOMENTUM, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


class FittedMLP:
    """Kat-içi öğrenilmiş ön işleyici + eğitilmiş MLP. predict_proba sağlar."""

    def __init__(self, preprocessor, model, cfg, history, info):
        self.preprocessor = preprocessor
        self.model = model
        self.cfg = cfg
        self.history = history
        self.info = info

    @torch.no_grad()
    def predict_proba(self, X):
        self.model.eval()
        Xt = torch.tensor(self.preprocessor.transform(X), dtype=torch.float32)
        return torch.sigmoid(self.model(Xt)).numpy()


def train_mlp(X_train, y_train, cfg, torch_seed=SEEDS["torch"], es_seed=SEEDS["early_stop_split"],
              run_id=""):
    """
    X_train/y_train: ilgili eğitim bölümü (inner-train, outer-train veya tüm development).
    1) %15 stratified early-stop monitor alt kümesi ayrılır.
    2) Ön işleyici YALNIZCA kalan 'fit' alt kümesinde fit edilir.
    3) MLP 'fit' alt kümesinde eğitilir; scheduler ve early stopping monitor
       alt kümesindeki BCE kaybını izler (mode=min). En iyi ağırlıklar geri yüklenir.
    """
    t0 = time.time()
    y_train = np.asarray(y_train)
    X_fit, X_mon, y_fit, y_mon = train_test_split(
        X_train, y_train, test_size=ES_MONITOR_FRAC, stratify=y_train, random_state=es_seed)

    pre = build_preprocessor(cfg["scaler"], cfg.get("clipping", False),
                             cfg.get("unknown_strategy", "category"))
    pre = clone(pre)
    Xf = torch.tensor(pre.fit_transform(X_fit), dtype=torch.float32)
    Xm = torch.tensor(pre.transform(X_mon), dtype=torch.float32)
    yf = torch.tensor(y_fit, dtype=torch.float32)
    ym = torch.tensor(y_mon, dtype=torch.float32)

    torch.manual_seed(torch_seed)
    gen = torch.Generator().manual_seed(torch_seed)
    model = MLP(Xf.shape[1], tuple(cfg["hidden"]), cfg.get("activation", "relu"), cfg.get("dropout", 0.0))
    opt = make_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"], cfg["weight_decay"])
    sched = None
    if cfg.get("scheduler", True):
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE, min_lr=SCHED_MIN_LR)
    loss_fn = nn.BCEWithLogitsLoss()
    bs = int(cfg["batch_size"])

    best_loss, best_epoch, best_state, wait = np.inf, 0, None, 0
    history, warn_msgs = [], []
    stopped_early = False
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xf), generator=gen)
        tot = 0.0
        for i in range(0, len(Xf), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xf[idx]), yf[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        train_loss = tot / len(Xf)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xm), ym).item()
        lr_now = opt.param_groups[0]["lr"]
        history.append({"run_id": run_id, "epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "lr": lr_now})
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            warn_msgs.append(f"epoch {epoch}: kayıp sonlu değil")
            break
        if sched is not None:
            sched.step(val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= ES_PATIENCE:
                stopped_early = True
                break
    if best_state is not None:
        model.load_state_dict(best_state)  # best weights restore
    if not stopped_early and len(history) == MAX_EPOCHS:
        warn_msgs.append("150 epoch üst sınırına ulaşıldı (early stopping tetiklenmedi)")

    info = {
        "run_id": run_id, "best_epoch": best_epoch, "stopped_epoch": len(history),
        "best_val_loss": best_loss, "final_lr": history[-1]["lr"],
        "train_time_s": time.time() - t0, "n_params": count_parameters(model),
        "n_features": Xf.shape[1], "warnings": "; ".join(warn_msgs),
    }
    return FittedMLP(pre, model, cfg, history, info)
