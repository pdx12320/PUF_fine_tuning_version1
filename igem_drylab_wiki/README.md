# AI-guided RNA editing design with LAMAR

> **Takeaway:** A sequence-only LAMAR ensemble prioritizes candidate cytosines before PUF-APOBEC experiments.

## Biological motivation

Programmable RNA editing combines a recognition system with an editing enzyme. PUF proteins can provide programmable RNA recognition, while APOBEC supports C-to-U conversion. The remaining design problem is deciding which cytosines deserve experimental testing.

The model narrows this search. It does not replace experiments or design a complete editor.

## Computational strategy

Each candidate is represented by a transcript-oriented 101-nt sequence with C at the center. Four pretrained LAMAR models were adapted with LoRA and combined as a rank ensemble.

`RNA context` → `LAMAR representation` → `LoRA adaptation` → `rank ensemble` → `candidate shortlist`

The final score is a relative ranking score. It is not a calibrated probability of editing.

## Dataset

Three treated and three control RNA-seq samples were recounted under common read-filtering rules. The dataset contained 1,513 computational positives and 2,821,734 strict computational negatives.

Computational positives required corrected editing efficiency greater than 0.10, qualifying treated and control coverage, low control editing, sequence quality control and absence of a central WGS variant.

Strict computational negatives had usable depth of at least 20 and zero target-alternative reads in all six samples. They also passed variant and low-complexity filters.

Gene, genomic locus, overlapping window and exact sequence were grouped before splitting. No gene, genomic key or exact sequence crossed the public train, development and evaluation files.

## Best model

The final ensemble combined four 101-nt center-pooled LAMAR-LoRA models:

| Member | Weight | LoRA rank | Train negatives |
|---|---:|---:|---|
| Original final | 0.50 | 4 | Random strict, 1:10 |
| New Rank 4 | 0.30 | 4 | 50% NC-matched + 50% random, 1:100 |
| New Rank 2 | 0.10 | 2 | 50% NC-matched + 50% random, 1:100 |
| Old Rank 4 | 0.10 | 4 | Random strict, 1:50 |

The ensemble weights were selected on development data before the original 1:200 test evaluation.

## Performance

> **Takeaway:** The ensemble recovered 82 of 161 computational positives within the top 161 candidates.

![Performance of the four-model LAMAR ensemble](../best_model/figures/best_ensemble_performance.svg)

| Metric | Retrospective 1:100 result |
|---|---:|
| AP | **0.52163** |
| PR-AUC | **0.52058** |
| P@50 | **42/50 = 0.840** |
| P@100 | **66/100 = 0.660** |
| P@161 | **82/161 = 0.509** |

This result describes a fixed set containing 161 computational positives and 16,100 strict computational negatives. It is not a wet-lab success rate.

## Connection to the wet lab

LAMAR can help prioritize candidate sequence contexts before PUF construction and editing assays. PUF-binding compatibility, off-target potential and editing performance must still be evaluated separately.

The next confirmatory step is to freeze the present four checkpoints and weights, then evaluate them on newly generated RNA-seq or prospective experimental candidates.

## Scientific boundary

The 1:100 evaluation is retrospective because it was derived from an already opened 1:200 test set. Negatives were sampled without replacement using seed 42 and without consulting model scores. The result remains useful internal evidence, but it is not fresh independent locked-test validation.

External basewise mappability was unavailable. Mapping-quality and low-complexity filters are not substitutes for external mappability validation.
