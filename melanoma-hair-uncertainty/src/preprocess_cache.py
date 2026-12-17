"""Build cached, pre-processed copies of the dataset so training is fast.

Variants
  raw                  centre-crop + resize only
  dr                   raw + DullRazor hair removal
  hair-<sev>-raw       (test only) synthetic hair (low|medium|high) added, no removal   -> OOD stress test
  hair-<sev>-dr        (test only) synthetic hair added, then DullRazor
Each variant also writes <variant>_stats.csv with the detected hair-pixel fraction measured on the
image *before* removal (used to correlate uncertainty with hair coverage).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd

from . import config as C
from .data import find_image, read_split
from .hair import dullrazor, hair_fraction, hair_mask, rng_for, synth_hair


def load_square(path, size=C.SIZE):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)


def _work(args):
    name, img_dir, out_dir, variant, size = args
    out = Path(out_dir) / f"{name}.jpg"
    img = load_square(find_image(img_dir, name), size)
    if variant.startswith("hair-"):
        _, sev, mode = variant.split("-")
        lo, hi = C.SEVERITY[sev]
        rng = rng_for(name)
        img, _ = synth_hair(img, int(rng.integers(lo, hi + 1)), rng)
    else:
        mode = variant
    frac = hair_fraction(hair_mask(img))
    if mode == "dr":
        img, _ = dullrazor(img)
    if not out.exists():
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return name, frac


def build(variant, img_dir=C.IMG_DIR, cache_dir=C.CACHE_DIR, size=C.SIZE, workers=4, splits=None):
    out_dir = Path(cache_dir) / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = splits or (["test"] if variant.startswith("hair-") else ["train", "val", "test"])
    names = pd.concat([read_split(s) for s in splits])["image"].tolist()
    jobs = [(n, str(img_dir), str(out_dir), variant, size) for n in names]
    with Pool(workers) as p:
        res = []
        try:
            from tqdm import tqdm
            it = tqdm(p.imap(_work, jobs, chunksize=32), total=len(jobs), desc=variant)
        except ImportError:
            it = p.imap(_work, jobs, chunksize=32)
        for r in it:
            res.append(r)
    pd.DataFrame(res, columns=["image", "hair_frac"]).to_csv(Path(cache_dir) / f"{variant}_stats.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["raw", "dr", "hair-high-raw", "hair-high-dr"])
    ap.add_argument("--img_dir", default=str(C.IMG_DIR))
    ap.add_argument("--cache_dir", default=str(C.CACHE_DIR))
    ap.add_argument("--size", type=int, default=C.SIZE)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for v in a.variants:
        build(v, a.img_dir, a.cache_dir, a.size, a.workers)
