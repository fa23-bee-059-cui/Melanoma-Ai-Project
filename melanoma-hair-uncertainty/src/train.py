"""Train ResNet-50 + MC-Dropout head on a cached variant (raw | dr)."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from . import config as C
from .data import ISICDataset, read_split
from .losses import BinaryFocal, WeightedBCE
from .models import MCResNet50


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="raw", choices=["raw", "dr"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--loss", default="wbce", choices=["wbce", "focal"])
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--crop", type=int, default=C.CROP)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--cache_dir", default=str(C.CACHE_DIR))
    ap.add_argument("--out_dir", default=str(C.WEIGHT_DIR))
    ap.add_argument("--patience", type=int, default=5)
    a = ap.parse_args()

    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = read_split("train"), read_split("val")
    dl_tr = DataLoader(ISICDataset(tr, a.variant, True, a.cache_dir, a.crop), a.bs, shuffle=True,
                       num_workers=a.workers, drop_last=True, pin_memory=dev == "cuda")
    dl_va = DataLoader(ISICDataset(va, a.variant, False, a.cache_dir, a.crop), a.bs, num_workers=a.workers)
    model = MCResNet50(not a.no_pretrained, a.dropout).to(dev)
    pos_w = (tr.label == 0).sum() / max(1, (tr.label == 1).sum())
    crit = (WeightedBCE(pos_w) if a.loss == "wbce" else BinaryFocal()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"{a.variant}_s{a.seed}.pt"
    best, bad, hist = -1, 0, []
    for ep in range(a.epochs):
        model.train(); t0, tl = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item()
        sched.step()
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for x, y in dl_va:
                ps.append(torch.sigmoid(model(x.to(dev))).cpu()); ys.append(y)
        auc = roc_auc_score(torch.cat(ys).numpy(), torch.cat(ps).numpy())
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(dl_tr), val_auc=auc, sec=time.time() - t0))
        print(hist[-1])
        if auc > best:
            best, bad = auc, 0
            torch.save({"state": model.state_dict(), "args": vars(a), "val_auc": auc}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    pd.DataFrame(hist).to_csv(out / f"{a.variant}_s{a.seed}_history.csv", index=False)
    print("best val AUC", best, "->", ckpt)


if __name__ == "__main__":
    main()
