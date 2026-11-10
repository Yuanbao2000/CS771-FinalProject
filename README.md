# CS771 Final Project: Robust Scene Recognition Across Weather Conditions

Scene recognition as image retrieval on ACDC: adverse-weather query -> normal-weather reference.

## Setup (each person, on their own VM)
1. Copy the data: `gcloud storage cp -r gs://bmi771-acdc-xjin252/acdc/rgb_anon ~/data/`
2. `git clone` this repo; `pairs.csv` is already included (paths relative to `rgb_anon`).
   To regenerate: `python3 data_prep/make_pairs.py --root ~/data/rgb_anon --out pairs.csv`

## Shared evaluation protocol (use for ALL experiments)
- Train on split `train` (1600 pairs), evaluate on split `val` (406 pairs).
- Report Recall@1 / Recall@5 per weather (fog/night/rain/snow) and mean, for BOTH galleries:
  per-condition (same-weather refs only) and global (all 406 refs). Global is the main table.
- Reuse `extract` and `recall` from `eval_baseline.py` so the metric is identical.
- Training experiments: use the defaults of `train_triplet.py`
  (15 epochs, bs 32, lr 1e-5, margin 0.2, seed 0, input 288x512), report the LAST epoch.

## Scripts
- `eval_baseline.py`: pretrained ResNet-50 + GeM, no fine-tuning
- `train_triplet.py`: triplet-loss fine-tuning (RGB), the main baseline
- `eval_dinov2.py`: frozen DINOv2 ViT-S/14 with L2-normalized CLS features; run with `python3 eval_dinov2.py --root ~/data/rgb_anon --pairs pairs.csv`. Its input is resized to 294x518 to match the model's 14-pixel patches; other preprocessing and evaluation follow the shared protocol.
- `retrieval_analysis/`: per-query comparison of the frozen RGB baselines, figures, and [reproduction details](retrieval_analysis/README.md).

## Baseline results (val, Recall@1 / Recall@5, global gallery)
| | fog | night | rain | snow | mean |
|---|---|---|---|---|---|
| pretrained | 35.0 / 64.0 | 19.8 / 44.3 | 56.0 / 73.0 | 29.0 / 49.0 | 35.0 / 57.6 |
| fine-tuned | 71.0 / 89.0 | 53.8 / 73.6 | 85.0 / 97.0 | 59.0 / 82.0 | 67.2 / 85.4 |
| frozen DINOv2-S/14 | 52.0 / 78.0 | 39.6 / 71.7 | 71.0 / 85.0 | 36.0 / 56.0 | 49.7 / 72.7 |
