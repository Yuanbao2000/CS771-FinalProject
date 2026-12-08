# Vision-language models for ACDC place retrieval

ACDC adverse-weather queries are matched to their official normal-weather reference frames. The shared manifest contains 406 validation pairs across fog, night, rain, and snow. All reported means give the four weather groups equal weight. Inference uses pinned model revisions. The frozen encoders ran in float32 on a Google Cloud N2 CPU instance. Qwen ran in bfloat16 on a Google Cloud NVIDIA L4, with the final score computed in float32.

## Frozen image retrieval

CLIP ViT-B/16 and SigLIP 2 Base ViT-B/16 use their published image processors and frozen image encoders. Each image is encoded once. The resulting global embeddings are L2-normalized and compared by cosine similarity. The two galleries contain either all 406 validation references or the references associated with the query's weather group. Recall@1 and Recall@5 use the paired reference, with tied scores ranked by the number of strictly higher scores. The comparison with frozen DINOv2 describes end-to-end baselines at their respective input sizes and preprocessing settings. [CLIP model](https://huggingface.co/openai/clip-vit-base-patch16) · [SigLIP 2 model](https://huggingface.co/google/siglip2-base-patch16-224)

Weather-macro Recall@1 / Recall@5 in percent.

| Frozen encoder | Global gallery | Same-weather gallery |
| --- | ---: | ---: |
| CLIP ViT-B/16 | 29.13 / 47.99 | 37.48 / 61.04 |
| SigLIP 2 Base | 29.47 / 52.53 | 39.40 / 66.18 |
| DINOv2 ViT-S/14 | 49.66 / 72.67 | 62.19 / 83.02 |

Direct retrieval with either vision-language encoder trails frozen DINOv2 overall and in each weather group under these preprocessing settings. CLIP uses a 224-pixel central crop, SigLIP 2 resizes to 224 × 224, and the existing DINOv2 baseline uses 294 × 518. The comparison measures the complete frozen pipelines. [Existing DINOv2 scores](https://github.com/Yuanbao2000/CS771-FinalProject/blob/993c06ef08c708e2dbbe0e9c523a5f228d841a29/results_dinov2_rgb.json)

## Language-guided reranking

Qwen3-VL-Reranker-2B scores each of the five candidates exported by fine-tuned DINOv2 for every validation query. Each comparison includes the adverse-weather query and one normal-weather candidate at 448 × 256. The score is the yes logit minus the no logit. Exact score ties retain the original DINOv2 order. The reranker runs on 2,030 pairs per prompt, with the same images, shortlist, and scoring rule for both prompts. The generic prompt asks for the same physical location. The second prompt adds guidance to compare stationary geometry and landmarks and discount transient appearance. Prompt text is recorded in the results JSON. [Qwen reranker](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) · [DINOv2 candidates](https://github.com/Yuanbao2000/CS771-FinalProject/blob/993c06ef08c708e2dbbe0e9c523a5f228d841a29/dinov2_triplet/predictions.json)

Top-5 membership is fixed. The reranking comparison uses Recall@1, MRR@5, and the paired count of queries entering or leaving first place. MRR@5 assigns reciprocal rank to paired references in the shortlist and zero to queries without their paired reference in the shortlist.

The table reports global gallery Recall@1 by weather and weather-macro averages, in percent. Recall@5 is 97.53% for all three rows.

| Ranking | Fog R@1 | Night R@1 | Rain R@1 | Snow R@1 | Mean R@1 | Mean MRR@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine-tuned DINOv2 | 86.00 | 66.98 | 86.00 | 72.00 | 77.75 | 86.39 |
| Qwen, generic prompt | 73.00 | 73.58 | 76.00 | 53.00 | 68.90 | 81.30 |
| Qwen, static-cue prompt | 76.00 | 76.42 | 76.00 | 56.00 | 71.10 | 82.22 |

The static-cue prompt raises mean Recall@1 by 2.21 percentage points over the generic prompt. Compared with DINOv2, it raises nighttime Recall@1 by 9.43 points and lowers the macro average by 6.64 points. At night, 18 previously missed queries enter first place and eight previously correct queries leave it. Across all 406 queries, 35 enter and 61 leave first place. Fog, rain, and snow each have lower Recall@1 with Qwen than with the original ranking. This weather-specific pattern is descriptive for the tested validation split.

The [CLIP results](vlm_retrieval/clip.json), [SigLIP 2 results](vlm_retrieval/siglip2.json), and [Qwen results](vlm_retrieval/qwen_reranking.json) include the detailed scores. The [reranked queries](vlm_retrieval/qwen_queries.csv) and [candidate score margins](vlm_retrieval/qwen_candidate_scores.csv) allow the result to be recalculated.

## DINOv2 rank and Qwen score fusion

The follow-up reuses the same Top-5 candidates and the cached Qwen static-cue scores. For candidate position \(r\), the DINOv2 signal is \(-\log r\). Standardize each signal within the query's five candidates, then combine them as \((1-\lambda) z_{\mathrm{DINO}} + \lambda z_{\mathrm{Qwen}}\). The global fusion rule uses one weight for all weather conditions at inference.

This is a retrospective follow-up on the same 406 validation queries. It holds out one query recording group at a time, grouping GoPro chapters with the same four-digit recording suffix. The global weight maximizes weather-macro Recall@1 on the remaining groups over a fixed grid from 0 to 1 in increments of 0.125. Ties select the smaller Qwen weight. All 14 folds selected \(\lambda=0.625\). The weather-specific controls either select one parent ranking for the weather group or fit a separate blend with a pooled prior equivalent to 12 queries. Evaluation retains the same global shortlist in every fold.

| Ranking | Global R@1 | Night R@1 | Global MRR@5 |
| --- | ---: | ---: | ---: |
| Fine-tuned DINOv2 | 77.75 | 66.98 | 86.39 |
| Qwen, static-cue prompt | 71.10 | 76.42 | 82.22 |
| Fixed equal-weight fusion | 79.15 | 73.58 | 87.27 |
| Global fusion, held-out recordings | **80.62** | 75.47 | **87.95** |
| Weather-specific switch, held-out recordings | 77.27 | 65.09 | 86.07 |
| Weather-specific fusion, held-out recordings | 78.67 | 71.70 | 86.85 |

Global fusion improves macro Recall@1 by 2.87 percentage points over DINOv2. It moves 21 queries into first place and moves nine out. Nighttime Recall@1 improves by 8.49 points, with net gains in both nighttime recording groups. The fog and snow groups gain one and two points respectively, and rain remains at 86.00%. Recall@5 remains 97.53% across all methods because the shortlist is fixed. These experiments reuse the validation split that motivated the follow-up. An independently held-out test set would be needed to measure generalization.

In the direct nighttime comparison with Qwen alone, fusion retains seven correct first-place matches that Qwen moves down. In eight other queries, Qwen ranks the paired image first and the DINOv2 prior moves it to second under fusion. Qwen therefore gets 81 of 106 night queries correct and fusion gets 80.

The [fusion metrics and fold weights](vlm_retrieval/fusion/fusion_metrics.json) and [per-query fusion ranks](vlm_retrieval/fusion/fusion_queries.csv) contain the supporting results. Rerun with `python eval_vlm_fusion.py --runs vlm_retrieval --out outputs/vlm_fusion_replay`.

## Reproduction

Use PyTorch 2.8.0, torchvision 0.23.0, Transformers 4.57.3, and Pillow. Set `ACDC_RGB_ROOT` to the directory containing the four weather folders. Use the project's `pairs.csv` and `dinov2_triplet/predictions.json`.

```sh
run_out=outputs/google_cloud_vlm_retrieval
OMP_NUM_THREADS=10 python eval_vlm_retrieval.py --device cpu --root "$ACDC_RGB_ROOT" --model clip --out "$run_out"
OMP_NUM_THREADS=10 python eval_vlm_retrieval.py --device cpu --root "$ACDC_RGB_ROOT" --model siglip2 --out "$run_out"
python eval_vlm_rerank.py --root "$ACDC_RGB_ROOT" --dinov2 dinov2_triplet/predictions.json --out "$run_out"
```
