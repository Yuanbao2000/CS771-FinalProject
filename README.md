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
- `train_triplet.py` fine-tunes ResNet-50 + GeM with triplet loss. It uses RGB by default and Canny edge maps with `--input canny`.
- `canny_input.py` applies a 5×5 Gaussian blur and Canny thresholds of 100/200 to grayscale query and reference images. The edge map is copied into three channels before ImageNet normalization.
- `eval_dinov2.py`: frozen DINOv2 ViT-S/14 with L2-normalized CLS features; run with `python3 eval_dinov2.py --root ~/data/rgb_anon --pairs pairs.csv`. Its input is resized to 294x518 to match the model's 14-pixel patches; other preprocessing and evaluation follow the shared protocol.
- `retrieval_analysis/`: per-query comparison of the frozen RGB baselines, figures, and [reproduction details](retrieval_analysis/README.md).
- To run the Canny experiment with the shared training settings:

```bash
python3 -m pip install opencv-python-headless
python3 train_triplet.py --root ~/data/rgb_anon --pairs pairs.csv --input canny
```

## Results (val, Recall@1 / Recall@5)

All values are percentages. The fine-tuned rows report epoch 15.

### Global gallery (406 references)

| Model / input | fog | night | rain | snow | mean |
| --- | --- | --- | --- | --- | --- |
| Pretrained ResNet-50 + GeM (RGB) | 35.0 / 64.0 | 19.8 / 44.3 | 56.0 / 73.0 | 29.0 / 49.0 | 35.0 / 57.6 |
| Fine-tuned ResNet-50 + GeM (RGB) | 71.0 / 89.0 | 53.8 / 73.6 | 85.0 / 97.0 | 59.0 / 82.0 | 67.2 / 85.4 |
| Frozen DINOv2-S/14 (RGB) | 52.0 / 78.0 | 39.6 / 71.7 | 71.0 / 85.0 | 36.0 / 56.0 | 49.7 / 72.7 |
| Pretrained ResNet-50 + GeM (Canny) | 5.0 / 8.0 | 0.9 / 4.7 | 30.0 / 44.0 | 6.0 / 12.0 | 10.5 / 17.2 |
| Fine-tuned ResNet-50 + GeM (Canny) | 4.0 / 13.0 | 1.9 / 6.6 | 48.0 / 64.0 | 6.0 / 21.0 | 15.0 / 26.2 |

### Per-condition galleries

| Model / input | fog | night | rain | snow | mean |
| --- | --- | --- | --- | --- | --- |
| Pretrained ResNet-50 + GeM (RGB) | 52.0 / 75.0 | 19.8 / 47.2 | 62.0 / 84.0 | 42.0 / 63.0 | 44.0 / 67.3 |
| Fine-tuned ResNet-50 + GeM (RGB) | 82.0 / 95.0 | 64.2 / 89.6 | 91.0 / 100.0 | 73.0 / 94.0 | 77.5 / 94.7 |
| Frozen DINOv2-S/14 (RGB) | 76.0 / 92.0 | 53.8 / 82.1 | 76.0 / 89.0 | 43.0 / 69.0 | 62.2 / 83.0 |
| Pretrained ResNet-50 + GeM (Canny) | 10.0 / 19.0 | 1.9 / 12.3 | 37.0 / 58.0 | 9.0 / 30.0 | 14.5 / 29.8 |
| Fine-tuned ResNet-50 + GeM (Canny) | 11.0 / 39.0 | 4.7 / 13.2 | 51.0 / 73.0 | 15.0 / 28.0 | 20.4 / 38.3 |

Fine-tuning raises global mean Recall@1 / Recall@5 for Canny from 10.5 / 17.2 to
15.0 / 26.2. Rain shows the largest improvement, from 30.0 / 44.0 to 48.0 / 64.0.
Fine-tuned RGB reaches 67.2 / 85.4 on the same validation split.

Raw Canny results are available in [the pretrained evaluation](results_baseline_canny.json)
and [the 15-epoch training history](results_triplet_canny.json).
