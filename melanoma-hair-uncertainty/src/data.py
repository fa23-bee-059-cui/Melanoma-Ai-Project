"""Split creation (80/10/10, stratified, optionally lesion-grouped) and the PyTorch dataset."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset

from . import config as C


def load_ground_truth(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["class_name"] = df[C.CLASSES].idxmax(axis=1)       # 8-way label (UNK is empty in training set)
    df["label"] = (df["class_name"] == "MEL").astype(int)   # binary target: melanoma vs rest
    return df


def make_splits(csv_path=C.GT_CSV, meta_path=C.META_CSV, out_dir=C.SPLIT_DIR, seed=C.SEED):
    """80/10/10 split stratified on the 8 diagnostic classes.
    If the ISIC 2019 metadata CSV (with lesion_id) is available, images of the same lesion are kept
    in the same split to prevent leakage (HAM10000 contains several images per lesion)."""
    df = load_ground_truth(csv_path)
    grouped = False
    if Path(meta_path).exists():
        meta = pd.read_csv(meta_path)
        if "lesion_id" in meta:
            df = df.merge(meta[["image", "lesion_id"]], on="image", how="left")
            df["lesion_id"] = df["lesion_id"].fillna(df["image"])   # BCN20000 images have no lesion_id
            grouped = True
    if grouped:
        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        folds = list(sgkf.split(df, df["class_name"], df["lesion_id"]))
        test_idx, val_idx = folds[0][1], folds[1][1]
        train_idx = np.setdiff1d(np.arange(len(df)), np.concatenate([test_idx, val_idx]))
        parts = {"train": df.iloc[train_idx], "val": df.iloc[val_idx], "test": df.iloc[test_idx]}
    else:
        tr, tmp = train_test_split(df, test_size=0.2, stratify=df["class_name"], random_state=seed)
        va, te = train_test_split(tmp, test_size=0.5, stratify=tmp["class_name"], random_state=seed)
        parts = {"train": tr, "val": va, "test": te}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["image", "label", "class_name"] + C.CLASSES
    for k, v in parts.items():
        v[keep].to_csv(out_dir / f"{k}.csv", index=False)
        print(f"{k:5s} n={len(v):6d}  melanoma={int(v['label'].sum()):5d} ({100*v['label'].mean():.1f}%)")
    print("lesion-grouped split:", grouped)
    return parts


def read_split(name, split_dir=C.SPLIT_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(split_dir) / f"{name}.csv")


def find_image(img_dir, name):
    for suf in (".jpg", "_downsampled.jpg", ".JPG", ".png"):
        p = Path(img_dir) / f"{name}{suf}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found in {img_dir}")


class ISICDataset(Dataset):
    """Reads pre-processed cached images: cache/<variant>/<image>.jpg (see preprocess_cache.py)."""

    def __init__(self, df, variant="raw", train=False, cache_dir=C.CACHE_DIR, crop=C.CROP):
        from torchvision.transforms import v2
        self.df, self.dir, self.crop = df.reset_index(drop=True), Path(cache_dir) / variant, crop
        norm = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(C.IMNET_MEAN, C.IMNET_STD)]
        if train:   # domain augmentation: flips, rotation, elastic warp, brightness/contrast/colour shifts
            aug = [v2.RandomCrop(crop), v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                   v2.RandomRotation(180, fill=0),
                   v2.RandomApply([v2.ElasticTransform(alpha=25.0, sigma=5.0)], p=0.2),
                   v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02)]
        else:
            aug = [v2.CenterCrop(crop)]
        self.tf = v2.Compose([v2.ToImage()] + aug + norm)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.cvtColor(cv2.imread(str(self.dir / f"{r['image']}.jpg")), cv2.COLOR_BGR2RGB)
        return self.tf(img), torch.tensor(float(r["label"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(C.GT_CSV))
    ap.add_argument("--meta", default=str(C.META_CSV))
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    make_splits(a.csv, a.meta, seed=a.seed)
