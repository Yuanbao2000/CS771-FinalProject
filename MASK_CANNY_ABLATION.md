# Canny fusion and inference-time masked GeM

The experiment tests whether Canny adds retrieval value after masking potentially dynamic regions. It uses the fixed epoch-15 RGB and Canny checkpoints from the earlier fusion run, the official ACDC manifest of 1,600 training and 406 validation pairs, and the same candidate set in every comparison. The training images estimate per-branch descriptor means. Every image descriptor in the four factorial cells is centered using its corresponding training mean and then normalized. Canny always has a weight of 0.2 and uses the descriptor cache from the previous experiment. The mask affects RGB pooling on both queries and references. The same RGB backbone forward pass serves unmasked and masked pooling. Mask2Former semantic predictions identify potentially dynamic classes, and masked GeM gives each feature cell a weight equal to its fraction of retained pixels.

## Results

All numbers are percentages, macro-averaged over fog, night, rain, and snow.

| Method | Global R@1 | Global R@5 | Same-weather R@1 | Same-weather R@5 |
| --- | ---: | ---: | ---: | ---: |
| RGB without centering, reference row | 69.40 | 87.08 | 80.47 | 93.93 |
| Centered RGB | 69.40 | 86.56 | 80.95 | 93.92 |
| Centered RGB + Canny | 69.69 | 89.96 | 81.25 | 95.63 |
| Centered RGB with masked GeM | 69.40 | 85.85 | 81.20 | 93.21 |
| Centered RGB with masked GeM + Canny | 68.96 | 88.52 | 80.76 | 95.14 |

- **Canny primarily improves Top-5.** Without masked GeM, adding Canny improves global R@1 and R@5 by 0.29 and 3.40 percentage points relative to centered RGB. The corresponding gains and losses are 12 and 11 for Top-1, and 15 and 1 for Top-5.
- **The two changes deliver a smaller combined gain on the global gallery.** Adding Canny to masked RGB changes R@1 and R@5 by −0.44 and +2.67 points. The global R@5 effect of Canny is 0.74 points smaller with masked GeM. Centered RGB + Canny gives the best global R@1 and R@5 of the four cells. The same-weather interaction for R@5 is +0.22 points. These are descriptive comparisons on the official validation split. The previous masked-triplet study evaluates models trained with masked GeM and answers a separate question.
- **Night explains much of the trade-off.** Adding edges without a mask moves seven night queries into Top-5, with zero losses. Six of the seven recoveries come from the same recording sequence. Top-1 has one gain and four losses. Adding masked GeM to RGB + Canny removes four night queries from Top-5. All four come from the high-coverage half of the night pairs, based on the larger predicted dynamic area of the query and its paired reference. Mask coverage is a segmentation estimate.

The examples show a night query with tram rails whose paired reference improves from rank 7 to rank 3 after adding Canny. In another night example, a visually similar street moves ahead of the paired reference and pushes it to rank 2. Masked GeM recovers Top-1 in an example with roadside bicycles and loses Top-1 in a snow example with a truck. Cases are selected using the median absolute rank change within each of the four categories.

## Runtime and artifacts

Google Compute Engine ran the new RGB and masked RGB extraction, the four-way evaluation, and the sample analysis on an NVIDIA L4 in `us-east1-b`, with PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, and transformers 4.44.2. All 4,012 images were processed, and none of the validation masks triggered the empty-mask fallback. Local replay from cached features reproduced both galleries, all 406 query ranks, and the analysis JSON byte for byte. The earlier A5000 extraction of the same RGB checkpoint scored 69.65% global R@1. One snow query moved from rank 1 to rank 2 in the L4 run, with the maximum-competitor score margin close to zero in both runs. All comparisons here use the common L4 RGB features.

To run the experiment from images, set `ACDC_RGB_ROOT` to the ACDC RGB tree and use the epoch-15 checkpoint pair recorded in the result metadata. Install NumPy, Pillow, OpenCV, PyTorch, torchvision, SciPy, Matplotlib, and transformers 4.44.2. The first command creates the feature cache used in the next command.

```sh
python eval_feature_fusion.py --root "$ACDC_RGB_ROOT" \
  --rgb checkpoints/rgb_triplet.pt --canny checkpoints/canny_triplet.pt \
  --device cuda --out outputs/fusion_features
python eval_mask_fusion.py --root "$ACDC_RGB_ROOT" --checkpoint checkpoints/rgb_triplet.pt \
  --canny-cache outputs/fusion_features/descriptors.npz --out outputs/mask_canny_run
python analyze_mask_fusion.py --results outputs/mask_canny_run --root "$ACDC_RGB_ROOT"
```

The analysis command accepts the saved ranking CSV in its results directory and produces the JSON and the weather figure from that CSV. Providing the local image root and the validation mask cache also enables the retrieval examples.

- [Results](results_mask_canny_ablation.json)
- [Analysis by weather, sequence, and mask coverage](mask_canny_analysis/insights.json)
- [Per-query ranks](mask_canny_analysis/query_ranks.csv)
