# Out-of-Distribution Hair Removal and Uncertainty Estimation in Melanoma (ISIC 2019)

Topic 7 of the AI project list: **DullRazor morphological hair removal + test-time Monte Carlo Dropout** for melanoma classification.

**Task.** Binary melanoma (MEL) vs. all other ISIC 2019 diagnoses (25,331 images, 17.9 % melanoma).
**Question.** Treating hair as an out-of-distribution input: does it raise predictive uncertainty, and does DullRazor + MC Dropout give a more accurate *and* better-calibrated, more reliable classifier?

## Pipeline (see `paper/figures/fig_pipeline.png`)
`ISIC image -> centre crop/resize 256 -> [DullRazor | bypass] -> augmentation -> ResNet-50 -> MC-Dropout head (T=20) -> p(MEL), entropy, mutual information`

Ablation (all four configs come from only **two** trained models, one per input type):

| Config | Input | Inference |
|---|---|---|
| A (baseline) | raw | deterministic |
| B | DullRazor | deterministic |
| C | raw | MC Dropout |
| D (proposed) | DullRazor | MC Dropout |

OOD test sets: the clean test split with synthetic hair (low / medium / high) overlaid; the training data is never contaminated.

## Repository layout
```
src/            data.py (split+dataset)  hair.py (DullRazor, synthetic hair)  preprocess_cache.py
                models.py  losses.py  train.py  inference.py  evaluate.py  uncertainty.py  stats.py
                gradcam.py  figures.py  hair_quality.py  diagram.py
notebooks/      01_data_pipeline.ipynb   02_train_evaluate_ablation_gradcam.ipynb
splits/         train.csv val.csv test.csv   (real 80/10/10 split, seed 42)
weights/        put trained .pt files here (add a Drive/OneDrive link below)
results/        metrics, p-values, LaTeX tables (generated)
paper/          main.tex (IEEEtran), refs.bib, figures/
scripts/run_all.sh
```

## Setup
```bash
pip install -r requirements.txt
# put the data here (or set ISIC_CSV / ISIC_IMG_DIR / ISIC_CACHE env vars):
#   data/ISIC_2019_Training_GroundTruth.csv
#   data/ISIC_2019_Training_Input/ISIC_0000000.jpg ...   (also works with *_downsampled.jpg)
#   data/ISIC_2019_Training_Metadata.csv   (optional: enables lesion-grouped splits)
```

## Run
```bash
python -m src.data                                   # 80/10/10 stratified split -> splits/
python -m src.preprocess_cache --workers 8           # raw, dr, hair-high-raw, hair-high-dr
python -m src.train --variant raw --seed 42          # baseline input
python -m src.train --variant dr  --seed 42          # DullRazor input
python -m src.hair_quality --n 300                   # hair-removal Dice/IoU/PSNR/SSIM on synthetic hair
python -m src.evaluate --seeds 42 --severity high    # ablation, p-values, calibration, OOD AUROC
python -m src.diagram; python -m src.figures grid; python -m src.figures hair
python -m src.figures uq; python -m src.figures gradcam
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Or `bash scripts/run_all.sh` (3 seeds). Colab: open the notebooks in `notebooks/`.

Rough cost: ~25 k images, 2 models x 15 epochs, a single T4 GPU takes about 1-2 h per model; preprocessing 10-20 min.

## Results (seed 42, ISIC 2019 MEL vs rest, lesion-grouped 80/10/10 split)
| Scenario | Config | AUC | Sens | Spec | ECE |
|---|---|---|---|---|---|
| clean | A raw | 0.886 | 0.79 | 0.80 | 0.165 |
| clean | B DullRazor | 0.863 | 0.72 | 0.82 | 0.199 |
| clean | C raw + MC | 0.886 | 0.80 | 0.79 | 0.163 |
| clean | D DullRazor + MC | 0.863 | 0.75 | 0.80 | 0.198 |
| hair-high | A | 0.815 | 0.40 | 0.96 | 0.086 |
| hair-high | B | 0.832 | 0.80 | 0.70 | 0.302 |
| hair-high | C | 0.815 | 0.40 | 0.95 | 0.083 |
| hair-high | D | 0.832 | 0.81 | 0.67 | 0.301 |

Full tables, p-values and uncertainty metrics are generated into `results/` by `python -m src.evaluate` (the copies shipped here were rebuilt from the printed Colab output; regenerate to overwrite). Single training seed; see the paper for limitations.

## Weights
`weights/` -> https://drive.google.com/drive/folders/1Jpk62vbncpeUCPOL2pnB0NjSSLGQMPiX?usp=drive_link

## Notes / honest limitations
* MC Dropout is in the head only (cheap approximation); backbone uncertainty is not modelled.
* DullRazor here uses 4 line orientations and Telea inpainting (original: 3 orientations, bilinear interpolation).
* Synthetic hair is simpler than real hair; DullRazor can also erase dark lesion structure.
* Without `ISIC_2019_Training_Metadata.csv`, images of one lesion (HAM10000 part) may sit in different splits.
* Operating thresholds are chosen on the clean validation set and reused on OOD data.
