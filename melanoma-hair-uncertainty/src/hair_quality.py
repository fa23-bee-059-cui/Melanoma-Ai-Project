"""Quantifies DullRazor on synthetic hair where ground truth exists: mask Dice/IoU and PSNR/SSIM of the
restored image against the original hair-free image (feeds Table in paper)."""
import argparse
import json

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from . import config as C
from .data import find_image, read_split
from .hair import dullrazor, hair_mask, rng_for, synth_hair
from .preprocess_cache import load_square


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--img_dir", default=str(C.IMG_DIR))
    a = ap.parse_args()
    names = read_split("test").image.sample(a.n, random_state=0).tolist()
    res = {}
    for sev, (lo, hi) in C.SEVERITY.items():
        d, io, ps, ss, ps0, ss0 = [], [], [], [], [], []
        for nm in names:
            im = load_square(find_image(a.img_dir, nm)); rng = rng_for(nm)
            hh, gt = synth_hair(im, int(rng.integers(lo, hi + 1)), rng)
            cl, m = dullrazor(hh)
            g, p = gt > 0, m > 0
            d.append(2 * (g & p).sum() / max(1, g.sum() + p.sum())); io.append((g & p).sum() / max(1, (g | p).sum()))
            ps.append(psnr(im, cl)); ss.append(ssim(im, cl, channel_axis=2)); ps0.append(psnr(im, hh)); ss0.append(ssim(im, hh, channel_axis=2))
        res[sev] = dict(mask_dice=np.mean(d), mask_iou=np.mean(io), psnr_after=np.mean(ps), ssim_after=np.mean(ss),
                        psnr_before=np.mean(ps0), ssim_before=np.mean(ss0))
        print(sev, {k: round(float(v), 4) for k, v in res[sev].items()})
    C.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    json.dump({k: {a: float(b) for a, b in v.items()} for k, v in res.items()}, open(C.RESULT_DIR / "hair_quality.json", "w"), indent=2)


if __name__ == "__main__":
    main()
