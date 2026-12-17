"""Central defaults. Override with CLI flags or the ISIC_* environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT_CSV = Path(os.environ.get("ISIC_CSV", ROOT / "data" / "ISIC_2019_Training_GroundTruth.csv"))
META_CSV = Path(os.environ.get("ISIC_META", ROOT / "data" / "ISIC_2019_Training_Metadata.csv"))  # optional (lesion_id)
IMG_DIR = Path(os.environ.get("ISIC_IMG_DIR", ROOT / "data" / "ISIC_2019_Training_Input"))
CACHE_DIR = Path(os.environ.get("ISIC_CACHE", ROOT / "cache"))
SPLIT_DIR = ROOT / "splits"
WEIGHT_DIR = ROOT / "weights"
RESULT_DIR = ROOT / "results"

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
SIZE = 256        # cached square size
CROP = 224        # network input
SEED = 42
MC_PASSES = 20
SEVERITY = {"low": (5, 10), "medium": (15, 30), "high": (40, 70)}  # synthetic hairs per image
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)
