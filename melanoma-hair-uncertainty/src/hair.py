"""Hair detection / removal (DullRazor) and a synthetic hair generator.

All images are uint8 BGR (OpenCV convention).
"""
import zlib
import cv2
import numpy as np


def _line_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    dx = int(round(c * np.cos(np.deg2rad(angle_deg))))
    dy = int(round(c * np.sin(np.deg2rad(angle_deg))))
    cv2.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
    return k


def hair_mask(img: np.ndarray, thresh: int = 10, dilate_iter: int = 2) -> np.ndarray:
    """DullRazor-style detection: max over oriented grey-level black-hat transforms
    (closing minus image) with line structuring elements, then thresholding."""
    h, w = img.shape[:2]
    length = int(round(min(h, w) / 256 * 13)) | 1
    length = max(length, 7)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bh = np.max([cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _line_kernel(length, a))
                 for a in (0, 45, 90, 135)], axis=0)
    bh = cv2.GaussianBlur(bh, (3, 3), 0)
    mask = (bh > thresh).astype(np.uint8) * 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=dilate_iter)


def dullrazor(img: np.ndarray, thresh: int = 10):
    """Returns (cleaned image, hair mask). Hair pixels are replaced by Telea inpainting
    (the original paper uses bilinear interpolation) and lightly median-smoothed."""
    mask = hair_mask(img, thresh)
    out = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    sm = cv2.medianBlur(out, 5)
    out[mask > 0] = sm[mask > 0]
    return out, mask


def hair_fraction(mask: np.ndarray) -> float:
    return float((mask > 0).mean())


def _bezier(p0, p1, p2, n=120):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def synth_hair(img: np.ndarray, n_hairs: int, rng: np.random.Generator):
    """Overlay n_hairs random dark curved strokes. Returns (image, ground-truth hair mask)."""
    h, w = img.shape[:2]
    s = w / 256.0
    color = np.zeros((h, w, 3), np.uint8)
    alpha = np.zeros((h, w), np.uint8)
    for _ in range(n_hairs):
        p0 = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        L = rng.uniform(0.3, 0.9) * w
        th = rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(th), np.sin(th)])
        p2 = p0 + L * d
        ctrl = (p0 + p2) / 2 + np.array([-d[1], d[0]]) * rng.normal(0, 0.15 * L)
        pts = _bezier(p0, ctrl, p2).astype(np.int32)
        thick = max(1, int(round(rng.choice([1, 2, 3], p=[0.45, 0.4, 0.15]) * s)))
        base = rng.uniform(5, 70)
        c = (base * rng.uniform(0.7, 1.0), base * rng.uniform(0.8, 1.0), base)  # dark brown / black
        cv2.polylines(color, [pts], False, c, thick, cv2.LINE_AA)
        cv2.polylines(alpha, [pts], False, 255, thick, cv2.LINE_AA)
    a = cv2.GaussianBlur(alpha, (3, 3), 0).astype(np.float32) / 255.0
    col = cv2.GaussianBlur(color, (3, 3), 0).astype(np.float32) / np.maximum(a[..., None], 1e-3)
    a = np.clip(a * 0.95, 0, 1)[..., None]
    out = (img.astype(np.float32) * (1 - a) + col * a).clip(0, 255).astype(np.uint8)
    return out, (a[..., 0] > 0.2).astype(np.uint8) * 255


def rng_for(name: str, seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()) + seed)
