# VLM-guided local matching on ACDC

The experiment tests whether static landmarks selected by a vision-language model improve exact place matching under weather changes. It reuses the five global candidates from fine-tuned DINOv2 for each of the 406 ACDC validation queries. All variants see the same 2,030 query–candidate pairs. The published DINOv2–Qwen score fusion provides a second reference point. [Existing DINOv2 and Qwen experiments](VLM_RETRIEVAL.md)

## Matching and controls

Qwen3-VL-4B-Instruct identifies up to four compact static landmarks in each of 811 distinct input paths. It sees one RGB image at a time, resized to 640 × 352, without query or reference labels. It outputs bounding boxes in normalized image coordinates. The parser keeps up to four complete valid boxes, including complete box objects preceding a truncated output, and filters labels for vehicles, people, sky, and vegetation. Inference uses bfloat16 with greedy decoding. [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

SuperPoint extracts at most 1,024 keypoints per image at a maximum image edge of 768 pixels. LightGlue matches those keypoints. A fundamental matrix estimated with USAC_MAGSAC determines the inliers using a 1.5-pixel threshold at matching resolution. The three scores share those correspondences and their geometric inlier decisions. [LightGlue](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73)

| Local score | Inlier contribution |
| --- | --- |
| Whole-image geometry | One per inlier |
| Qwen landmark weighting | One per inlier plus 0.5 at each endpoint within any Qwen box |
| Shifted-landmark control | The same weights after deterministically translating each image's boxes with wraparound, retaining the same shapes and covered area |

Each score is the natural logarithm of one plus total inlier support. The global candidates are reranked using local scores alone or using local scores together with the existing DINOv2–Qwen score fusion. The latter test standardizes both score vectors per query and selects a blend weight from 0 to 1 in increments of 0.125, maximizing weather-macro Recall@1 on the other query recording groups. Ties favor the smaller geometry weight. Every fit holds out an entire recording group, with chapters sharing the same GoPro recording identifier grouped together.

Recall@1 and MRR@5 measure ranking quality within the fixed candidate set. The earlier project audit flags 21 DINOv2 errors in which the first result is a nearby frame of the same reference recording under its filename criterion. We track exact-match recovery on that fixed subset, including its 13 night queries. The test reuses the existing ACDC validation split.

## Results

Scores are percentages. Overall results macro-average the four weather groups. Recall@5 is 97.53% for every method because the shortlist is fixed.

| Reranker | Overall R@1 | Night R@1 | Overall MRR@5 | Nearby frames corrected |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned DINOv2 | 77.75 | 66.98 | 86.39 | 0/21 |
| Previous DINOv2–Qwen fusion | 80.62 | 75.47 | 87.95 | 5/21 |
| Whole-image geometry | 87.18 | **87.74** | **92.01** | 15/21 |
| Qwen landmark weighting | **87.21** | 85.85 | 91.94 | 15/21 |
| Shifted-landmark control | 86.45 | 86.79 | 91.58 | 16/21 |
| Previous fusion + whole-image geometry | 86.68 | **87.74** | 91.72 | 14/21 |
| Previous fusion + Qwen landmark weighting | 86.93 | **87.74** | 91.84 | 14/21 |
| Previous fusion + shifted-landmark control | 86.45 | 86.79 | 91.58 | 14/21 |

Whole-image geometry raises overall Recall@1 by 6.57 percentage points and night Recall@1 by 12.26 points over the previous fusion. Qwen weighting changes six first-place outcomes versus whole-image geometry. Three enter first place and three leave it, leaving both variants at 354 of 406 exact matches. Night loses two correct queries and snow gains two. The different weather denominators produce a 0.03-point difference in the macro average. Both variants recover 15 of the 21 nearby-frame errors, including 10 of the 13 night errors.

Qwen returns at least one accepted landmark for 741 of 811 input images and 95 of 106 night queries. The unweighted and weighted methods share all correspondences, so the comparison measures the incremental effect of weighting inliers with these boxes. The large gain on this validation split comes from local geometric verification. The tested landmark weighting does not establish a further overall benefit.

Recalculation reproduced all query ranks used by the comparison and independently checked the previously published fusion ranks, weather aggregates, candidate identities, and correspondence counts. The [metric summary](vlm_landmarks/landmark_metrics.json), [per-query ranks](vlm_landmarks/landmark_query_ranks.csv), [candidate geometry scores](vlm_landmarks/landmark_pair_scores.csv), and [grounding outputs](vlm_landmarks/grounding_parsed.json) contain the complete results.

## Reproduction

Use PyTorch 2.8.0, torchvision 0.23.0, Transformers 4.57.3, OpenCV 4.11, Pillow, and the pinned LightGlue revision above. This run uses a Google Cloud NVIDIA L4.

```sh
run_out=outputs/google_cloud_vlm_landmarks
python cache_vlm_landmarks.py --root "$ACDC_RGB_ROOT" --dinov2 dinov2_triplet/predictions.json --out "$run_out/grounding.json" --batch-size 12
python cache_vlm_landmarks.py --reparse "$run_out/grounding.json" --out "$run_out/grounding_parsed.json"
python eval_landmark_matching.py --root "$ACDC_RGB_ROOT" --dinov2 dinov2_triplet/predictions.json \
  --landmarks "$run_out/grounding_parsed.json" --qwen-scores vlm_retrieval/qwen_candidate_scores.csv \
  --failure-audit dinov2_triplet/query_comparison.csv --out "$run_out"
```
