# Current best model: four-model LAMAR rank ensemble

## Intended use

The model ranks transcript-oriented 101-nt contexts around a candidate C. It is intended to prioritize a limited set of sites for PUF-APOBEC experiments.

It does not predict editing efficiency and does not replace experimental validation.

## Input and output

- Input: 101 nt of transcript-oriented sequence
- Candidate position: zero-based index 50
- Required center base: C
- Model features: sequence only
- Output: weighted percentile-rank score
- Probability interpretation: none

## Frozen ensemble

| Member ID | Weight | Trainable parameters | Training strategy |
|---|---:|---:|---|
| `original_final` | 0.50 | 297,217 | Rank-4 QKVO LoRA; random strict negatives; 1:10 |
| `new_rank4` | 0.30 | 297,217 | Rank-4 QKVO LoRA; mixed NC negatives; 1:100 |
| `new_rank2` | 0.10 | 149,761 | Rank-2 QKVO LoRA; mixed NC negatives; 1:100 |
| `old_rank4_1to50` | 0.10 | 297,217 | Rank-4 QKVO LoRA; random strict negatives; 1:50 |

Common settings included binary cross-entropy, `pos_weight=1`, center pooling, head learning rate `1e-4`, LoRA dropout 0.05, head dropout 0.1, batch size 16, two-step gradient accumulation, warmup 0.03, no weight decay and seed 42.

## Loss audit

![Training and validation loss for the frozen ensemble members](figures/ensemble_loss_curves.svg)

All four training-loss trajectories decreased. Validation loss was available for three members and increased after an earlier minimum. The original Rank-4 member did not record validation loss, and no value was reconstructed. These curves document convergence and possible later-epoch overfitting; absolute losses are not directly comparable because the members used different train-negative ratios.

The development grid selected weights by maximizing hits@159. Development AP broke ties. The selected combination reached development AP 0.81936 and recovered 123 of 159 positives in the top 159.

## Evaluation result

The retrospective 1:100 set contained 161 computational positives and 16,100 random strict computational negatives.

| Metric | Value |
|---|---:|
| AP | 0.5216299349989296 |
| PR-AUC | 0.5205791527413957 |
| ROC-AUC | 0.9559939817136685 |
| P@10 | 0.9000000000000000 |
| P@50 | 0.8400000000000000 |
| P@100 | 0.6600000000000000 |
| P@161 | 0.5093167701863354 |
| P@500 | 0.2280000000000000 |

The exact rows, predictions, metrics, figure source data and provenance are included in this directory.

## Interpretation

The strongest supported statement is:

> A development-selected four-model rank ensemble retrieved 82 of 161 held-out computational positives among the top 161 candidates in a retrospective 1:100 evaluation.

The result should not be described as an independent locked-test estimate. The 1:100 negatives were sampled after the parent 1:200 set had already been evaluated. No model score was used for negative selection, but the analysis remains post hoc.

Independent prospective RNA-seq or wet-lab data are required for confirmatory validation.
