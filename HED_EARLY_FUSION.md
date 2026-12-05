# HED and four-channel early fusion on ACDC

This experiment extends the project proposal with learned HED edges and a four-channel ResNet-50 input. All retrieval models start from ImageNet-pretrained ResNet-50 and use the team's ACDC triplet-loss protocol.

Both edge detectors produce single-channel maps at 288 × 512. Canny uses a 5 × 5 Gaussian blur and thresholds of 100 and 200. HED uses the fused probability map, quantized to 8-bit grayscale. The HED inference code loads the authors' Caffe checkpoint and uses the original pooling, learned upsampling, and spatial alignment. An OpenCV DNN parity check at three resolutions gave a maximum absolute output difference below 3.5e-6 on the test inputs. The HED checkpoint used here is identified by SHA-256 `4b6937684bce9be1ef5163c78ec812dff9a23653bfbb451925210a64ecfaaac7`. [Original HED code and checkpoint](https://github.com/s9xie/hed) · [Checksum-verified model mirror](https://huggingface.co/JelleWestra/HED/blob/78b203f21d5c0e198e363d243df1a6a469135a2c/hed_pretrained_bsds.caffemodel)

The edge-only models replicate the edge map across the three ImageNet-normalized input channels. Early fusion keeps the normalized RGB channels and appends the edge map in the range [0, 1]. For each first-layer filter, the fourth channel starts at the arithmetic mean of its three pretrained RGB channels. Training applies the same sampled crop to RGB and the cached edge map. Color jitter applies to the RGB image. Both detector variants use this same preprocessing policy.

Every fine-tuned method uses the same NVIDIA L4 environment, 1,600 official training pairs, 15 epochs, seed 0, batch size 32, and the team's triplet-loss settings. The 406 official validation queries are scored against both the global and same-weather galleries. Report Recall@1 and Recall@5 by weather and with equal weight across the four weathers. The epoch-15 checkpoints are reloaded to verify their endpoints.

## Results

All entries are weather-macro R@1 / R@5 in percent.

| Frozen input | Global gallery | Same-weather gallery |
| --- | ---: | ---: |
| RGB | 34.70 / 57.58 | 43.70 / 67.29 |
| Canny | 10.49 / 17.18 | 14.47 / 29.82 |
| HED | 32.79 / 49.10 | 41.19 / 63.16 |

| Fine-tuned input | Global gallery | Same-weather gallery |
| --- | ---: | ---: |
| RGB | 71.17 / 86.05 | 79.95 / 94.39 |
| Canny | 34.18 / 49.90 | 42.61 / 63.74 |
| HED | 56.77 / 79.08 | 67.81 / 85.95 |
| RGB + Canny (4 channels) | 71.17 / 88.28 | 80.98 / 94.39 |
| RGB + HED (4 channels) | 70.67 / 90.21 | 79.75 / 95.10 |

## Findings

The edge-only comparison favors HED in both the frozen and fine-tuned settings. After fine-tuning, HED improves global R@1 by 22.59 percentage points and R@5 by 29.18 points over the matched Canny-only run.

Input-level fusion improves retrieval depth on the global gallery. Compared with the matched RGB baseline, the Canny fourth channel changes R@1 and R@5 by 0.00 and +2.24 percentage points. The HED fourth channel changes them by −0.50 and +4.17 points. The two edge variants have the same night R@1 of 55.66%. Night R@5 is 80.19% for RGB, 81.13% for RGB + Canny, and 85.85% for RGB + HED.

Relative to RGB + Canny, RGB + HED moves seven night queries into Top-5 and two out. In snow, both fusion methods raise R@5 from 79% to 86%, while R@1 falls from 68% to 66% with Canny and to 62% with HED. The measured benefit chiefly appears at Top-5 on this validation split.

Recomputing recall from all 406 query ranks reproduced the weather-level scores and macro averages in both galleries. The [experiment results](results_hed_early_fusion.json) include scores by weather, epoch histories, checkpoint reload scores, and runtime and edge-cache metadata. The [per-query ranks](hed_early_fusion/query_ranks.csv) cover both galleries for all eight frozen and fine-tuned runs.

## Reproduction

Build the edge caches with `data_prep/make_edge_cache.py` and supply them to `train_triplet.py --edge-root`. The training entry point supports `--input hed`, `--input rgb_canny`, and `--input rgb_hed` and can run matched RGB and Canny baselines. The scripts require PyTorch, torchvision, Pillow, NumPy, and an OpenCV release with Caffe model loading, such as OpenCV 4.11. Use the authors’ [deploy.prototxt](https://github.com/s9xie/hed/blob/912632b986acc6dd6cc33b95603b2f279d7bd9f2/examples/hed/deploy.prototxt) and the checksum-verified Caffe checkpoint linked above.

```sh
python data_prep/make_edge_cache.py --root "$ACDC_RGB_ROOT" --detector canny \
  --device cpu --out data/canny
python data_prep/make_edge_cache.py --root "$ACDC_RGB_ROOT" --detector hed \
  --proto /path/to/deploy.prototxt --weights /path/to/hed_pretrained_bsds.caffemodel \
  --out data/hed

mkdir -p results checkpoints state ranks
for method in hed rgb_hed rgb_canny rgb canny; do
    edge_args=()
    case "$method" in
        hed|rgb_hed) edge_args=(--edge-root data/hed) ;;
        canny|rgb_canny) edge_args=(--edge-root data/canny) ;;
    esac
    python train_triplet.py --root "$ACDC_RGB_ROOT" --input "$method" "${edge_args[@]}" \
      --epochs 15 --seed 0 --ckpt "checkpoints/$method.pt" --out "results/$method.json" \
      --resume-state "state/$method.pt"
    python train_triplet.py --root "$ACDC_RGB_ROOT" --input "$method" "${edge_args[@]}" \
      --evaluate-only --eval-checkpoint "checkpoints/$method.pt" \
      --out "results/${method}_reloaded.json" --rank-out "ranks/$method.csv"
done
```

For frozen retrieval, use `--evaluate-only` with ImageNet initialization and the selected RGB or cached edge input.
