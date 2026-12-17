import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .data import ISICDataset
from .models import MCResNet50


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    m = MCResNet50(pretrained=False, p=ck["args"].get("dropout", 0.3))
    m.load_state_dict(ck["state"]); return m.to(dev).eval()


def run(ckpt, df, variant, T=C.MC_PASSES, cache_dir=C.CACHE_DIR, bs=64, workers=4, crop=C.CROP):
    """Returns dict(det=[N], mc=[T,N], y=[N])."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_model(ckpt, dev)
    dl = DataLoader(ISICDataset(df, variant, False, cache_dir, crop), bs, num_workers=workers)
    det, mc, ys = [], [], []
    for x, y in dl:
        pd_, pm = m.predict(x.to(dev), T)
        det.append(pd_.cpu().numpy()); mc.append(pm.cpu().numpy()); ys.append(y.numpy())
    return dict(det=np.concatenate(det), mc=np.concatenate(mc, 1), y=np.concatenate(ys).astype(int))
