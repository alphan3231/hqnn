"""Training loops for classical baselines and hybrid LA-HQNN."""
from __future__ import annotations

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .metrics import evaluate


class ECGDataset(Dataset):
    def __init__(self, X, y, augment=None):
        self.X, self.y, self.augment = X, y.astype(np.float32), augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = np.asarray(self.X[i], dtype=np.float32)
        if self.augment is not None:
            x = self.augment(x)
        return torch.from_numpy(x), torch.from_numpy(self.y[i])


def seed_everything(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class EarlyStopper:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_state, self.bad = -np.inf, None, 0
        self.best_epoch = -1

    def step(self, score, model, epoch):
        if score > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad = score, epoch, 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.bad += 1
        return self.bad >= self.patience


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        probs.append(torch.sigmoid(model(x)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def train_model(
    model,
    train_ds,
    val_ds,
    test_ds=None,
    *,
    epochs=40,
    batch_size=64,
    lr=1e-3,
    weight_decay=1e-4,
    patience=8,
    device=None,
    num_workers=2,
    log=print,
    grad_clip=1.0,
    amp=True,
    class_weights=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=(device == "cuda"),
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    test_loader = (DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)
                   if test_ds is not None else None)

    pos_weight = None
    if class_weights is not None:
        pos_weight = torch.tensor(class_weights, dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=amp and device == "cuda")
    stopper = EarlyStopper(patience)
    history = []

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp and device == "cuda"):
                logits = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        sched.step()

        yv, pv = predict(model, val_loader, device)
        vm = evaluate(yv, pv)
        history.append({"epoch": epoch, "train_loss": total / len(train_ds), **vm,
                        "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
        log(f"ep {epoch:03d} loss {total/len(train_ds):.4f} val_auc {vm['macro_auc']:.4f} "
            f"({time.time()-t0:.1f}s)")
        if stopper.step(vm["macro_auc"], model, epoch):
            log(f"early stop at epoch {epoch}; best {stopper.best:.4f} @ {stopper.best_epoch}")
            break

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)

    out = {"history": history, "best_val_auc": stopper.best,
           "best_epoch": stopper.best_epoch, "params": sum(p.numel() for p in model.parameters())}
    yv, pv = predict(model, val_loader, device)
    out["val"] = evaluate(yv, pv)
    if test_loader is not None:
        yt, pt = predict(model, test_loader, device)
        out["test"] = evaluate(yt, pt)
        out["test_predictions"] = pt
        out["test_labels"] = yt
    return model, out


def save_checkpoint(model, path, meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


class ArrayDataset(Dataset):
    """Feature-space dataset used for frozen-encoder head training."""

    def __init__(self, X, y):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.y[i])
