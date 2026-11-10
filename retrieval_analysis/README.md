# Frozen RGB retrieval analysis

This analysis compares the pretrained ResNet-50 + GeM baseline with frozen
DINOv2-S/14 on the same 406 official ACDC validation queries and the global
gallery of 406 reference paths. A match means that the designated paired
reference is ranked first. The team's evaluator defines rank as one plus the
number of references with strictly greater similarity, so exact-score ties
favor the paired reference.

The models use their original input sizes: 288 x 512 for ResNet and 294 x 518
for DINOv2. They also differ in architecture, pretraining and descriptor; this
comparison does not isolate any one of those factors.

## Top-1 outcomes

| Condition | Both match | Only DINOv2 | Only ResNet | Neither matches | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fog | 21 | 31 | 14 | 34 | 100 |
| Night | 12 | 30 | 9 | 55 | 106 |
| Rain | 48 | 23 | 8 | 21 | 100 |
| Snow | 20 | 16 | 9 | 55 | 100 |
| Total | 101 | 100 | 40 | 165 | 406 |

The counts weight queries equally. The project's main results table averages
recall across the four weather conditions, so its macro averages differ
slightly from the ratio of total matches to 406. In this rerun, DINOv2 has
higher recall for every integer K from 1 through 100, both overall and for
each condition; this statement is limited to that range.

## Sources of non-matching top-1 results

| Top-1 reference group | ResNet-50 | DINOv2-S/14 |
| --- | ---: | ---: |
| Same recording or inferred chapter group | 87 | 47 |
| Another recording, same condition group | 46 | 27 |
| Another condition group | 132 | 131 |
| Total | 265 | 205 |

The category counts use the reference paths' associated adverse-condition
labels; the reference images themselves are normal-condition images. Within a
condition group, the analysis treats identical sequence names and GoPro-style
chapters with the same four-digit suffix as one recording group. This is a
filename-based proxy, not independently verified recording identity or a
geographic match. The categories describe net error counts, not the cause of
individual improvements. The two other-condition counts are similar, while
the other two categories account for most of the difference in totals.

## Figures and examples

The PDFs in `figures/` are laid out at 6.875 inches for inclusion at CVPR
double-column width using `\includegraphics[width=\textwidth]{...}` inside a
`figure*`. The overview contains aggregate statistics; the example figures
embed ACDC images for the project's non-commercial research use.

- `outcomes_overview.pdf`: Recall@K, top-1 outcome counts, and error groups.
- `model_comparison_examples.pdf`: two examples where the models disagree.
- `retrieval_examples_1.pdf` and `retrieval_examples_2.pdf`: eight examples,
  showing the query, designated reference and each model's top-3 results.

Each full example page contains one query per outcome and one per condition.
Weather assignments and query choices use fixed SHA-256 ordering with seed
771; top-1 score ties are excluded from the examples. Green frames identify
the designated reference. `same seq. ID+20` indicates that filename frame
identifiers differ by 20 within the same associated sequence; it does not
establish a 20-frame temporal offset or physical distance between the normal
reference images. `same rec.*` denotes the filename-based chapter proxy above.

The nighttime example on page 2 includes a reference from another condition
group that appears visually similar to the designated reference. The strict
metric counts a different reference file as a non-match; appearance alone
does not establish whether the two views are geographically the same place.

Suggested overview caption: *Frozen RGB retrieval on the 406 ACDC validation
queries with a global gallery. (a) Micro Recall@K for K=1–100. (b) Top-1
outcomes; numbers are query counts. (c) Origin of non-matching top-1 references
according to their associated condition and filename-based recording group.*

Suggested example caption: *Query, paired normal-condition reference, and
top-3 references from frozen ResNet-50 + GeM and DINOv2-S/14. Green frames
mark the designated pair. Examples follow a fixed stratified selection;
filename-based recording relations are approximate.*

## Files and reproduction

`results/predictions.json` stores the top five reference paths, similarity
scores, paired ranks, and model/data hashes. `results/query_results.csv` is a
flat per-query version; `results/summary.json` and
`results/selected_examples.csv` contain aggregate counts and selected cases.

The global-gallery recalls match the previously reported baseline results
within floating-point tolerance. The gallery has 406 distinct paths but 405
distinct PNG byte contents: the snow references for `GOPR0604` frames 000393
and 000413 are byte-identical. ResNet has one query whose designated reference
is tied for top-1; DINOv2 has none. The team's tie rule is retained.

For the per-condition gallery only, the ResNet rerun gives snow R@5 = 62.0%,
while the original result file reports 63.0%. The cause is unverified; all
global-gallery per-condition R@1/R@5 values match. These figures use the global
gallery only.

From the project root, with the ACDC images available locally and PyTorch,
torchvision, NumPy, Pillow and Matplotlib installed:

```bash
PYTHONPATH=. python retrieval_analysis/extract_predictions.py \
  --root /path/to/rgb_anon --pairs pairs.csv \
  --out outputs/retrieval_analysis/predictions.json
python retrieval_analysis/visualize.py \
  --predictions outputs/retrieval_analysis/predictions.json \
  --root /path/to/rgb_anon --outdir outputs/retrieval_analysis
```

The committed `results/predictions.json` can be used directly in the second
command. The full ACDC dataset and model checkpoints are not included.

Dataset: C. Sakaridis, D. Dai and L. Van Gool, *ACDC: The Adverse Conditions
Dataset with Correspondences for Semantic Driving Scene Understanding*,
ICCV 2021. [Dataset and license](https://acdc.vision.ee.ethz.ch/).
