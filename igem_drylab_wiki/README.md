# AI-guided RNA editing design with LAMAR

> **We use an RNA foundation model to turn transcriptome-scale cytosine search into a focused shortlist for programmable C-to-U editing experiments.**

![Overview of the AI-guided programmable RNA editing design workflow](assets/design_system_overview.svg)

Experimental validation cannot test every cytosine in every transcript. Our sequence-only system ranks local RNA contexts before PUF–APOBEC construction and experimental testing. The model does not replace the wet lab. It helps decide where limited experimental effort should begin.

## The biological design problem

> **Takeaway:** Programmable recognition and catalytic activity are not sufficient when the transcriptome still contains thousands of plausible target sites.

PUF proteins provide programmable RNA recognition, while APOBEC enzymes support C-to-U editing. Together, they offer a route towards targeted RNA manipulation. However, editing success can depend on the sequence surrounding the candidate cytosine. Testing each plausible site experimentally would be slow and expensive.

We therefore posed a practical binary discovery question:

> Given a 101-nucleotide RNA context centered on C, should this site be prioritized for experimental validation?

This framing is deliberately narrower than predicting editing efficiency. It asks the model to rank candidates, not to infer a precise biochemical outcome.

## Our computational strategy

> **Takeaway:** LAMAR compresses each candidate sequence into a learned RNA representation, and LoRA adapts that representation to computational C-editing labels.

Each site was converted to transcript orientation, represented by 101 nucleotides, and required to contain C at zero-based index 50. No coverage, expression, gene annotation, or editing-rate feature entered the model. Those variables were retained only for label construction and auditing.

Four independently trained LAMAR–LoRA models produced candidate scores. Their scores were converted to within-set percentile ranks and combined using weights selected on development data.

![Architecture of the four-model LAMAR rank ensemble](assets/ensemble_architecture.svg)

The ensemble output is a **candidate-ranking score**. It is not a calibrated probability that editing will occur.

## Building evidence-aware labels

> **Takeaway:** Positives and negatives were defined by the same six-sample recounting workflow, while strict grouping prevented obvious train–evaluation shortcuts.

Three treated and three control RNA-seq samples were recounted under a common pileup rule. Reads required mapping quality of at least 30 and base quality of at least 20. Duplicate-flagged and other disallowed alignments were excluded. Usable depth was calculated from filtered A, C, G, and T counts.

The final label universe contained:

| Dataset component | Definition | Count |
|---|---|---:|
| Computational positives | Corrected editing efficiency greater than 0.10, qualifying treated and control coverage, low control editing, sequence QC, and no central WGS variant | **1,513** |
| High-confidence audit subset | Main positives with stronger coverage, dispersion, and screening-FDR criteria | **1,457** |
| Strict computational negatives | Usable depth at least 20 and zero target-alternative reads in all six samples, followed by variant and sequence QC | **2,821,734** |

![Dataset construction and leakage-control workflow](assets/dataset_design.svg)

The strict negative class therefore contains expressed, covered sites where the target alternative was not observed under the recounting rules. It does not represent experimentally proven non-editability.

### Leakage control

All examples linked by any of the following relations were assigned to the same group before splitting:

- the same gene;
- the same genomic center;
- overlapping transcript-oriented windows;
- an identical 101-nucleotide sequence.

The public train, development, and retrospective evaluation files have zero overlap by gene, genomic key, or exact sequence. This design reduces memorization of shared loci and repeated sequence contexts.

## The selected LAMAR ensemble

> **Takeaway:** The best observed ranking combined models trained with different negative-sampling regimes rather than relying on one fine-tuning run.

All four members used pretrained LAMAR, center-token pooling, and Q/K/V/O LoRA. The members differed in LoRA rank and train-only negative sampling.

| Ensemble member | Frozen weight | LoRA configuration | Training negatives |
|---|---:|---|---|
| Original final | **0.50** | Rank 4, alpha 8 | Random strict, 1:10 |
| New Rank 4 | **0.30** | Rank 4, alpha 8 | 50% NC-matched and 50% random, 1:100 |
| New Rank 2 | **0.10** | Rank 2, alpha 4 | 50% NC-matched and 50% random, 1:100 |
| Old Rank 4 | **0.10** | Rank 4, alpha 8 | Random strict, 1:50 |

The NC-matched component followed GC 60%, TC 28%, CC 8%, and AC 4%. PUF motif status was never used to define a negative. Ensemble weights were selected by development hits@159, with development average precision used only as a tiebreaker.

### Did training converge?

> **Takeaway:** Training loss decreased, but available validation-loss curves rose after an earlier minimum, making checkpoint selection important.

![Training and validation loss for the four frozen LAMAR ensemble members](../best_model/figures/ensemble_loss_curves.svg)

The original Rank-4 run did not log validation loss, so only its training curve is shown. The other three members show the expected distinction between fitting the training sample and generalizing to development data. Different train-negative ratios also change the absolute loss scale; the figure is therefore an optimization audit, not a model-performance ranking.

## Performance as a screening system

> **Takeaway:** In the retrospective 1:100 evaluation, the ensemble recovered 82 of 161 computational positives within the top 161 candidates.

![Precision-recall, candidate-budget, and cumulative-recovery performance of the four-model LAMAR ensemble](../best_model/figures/best_ensemble_performance.svg)

The fixed evaluation set contained 161 computational positives and 16,100 random strict computational negatives. Its positive prevalence was approximately 1%. The ensemble achieved average precision of 0.52163 and PR-AUC of 0.52058.

| Experimental screening budget | Computational positives recovered | Precision | Recall |
|---:|---:|---:|---:|
| Top 10 | **9** | **0.900** | 0.056 |
| Top 50 | **42** | **0.840** | 0.261 |
| Top 100 | **66** | **0.660** | 0.410 |
| Top 161 | **82** | **0.509** | **0.509** |
| Top 500 | **114** | 0.228 | **0.708** |

These values describe candidate prioritization under fixed budgets. For example, selecting the top 50 sequences recovered 42 computational positives, whereas expanding the budget to 161 recovered 82. This trade-off allows an experimental team to choose a shortlist size that matches available synthesis and validation capacity.

The result is not a wet-lab success rate. A computational positive can still fail because of RNA structure, PUF-binding constraints, cellular context, editor geometry, or unmeasured biological factors.

## From ranking to experimental design

> **Takeaway:** The immediate output is a ranked sequence list that can be combined with experimental design constraints.

The current model addresses one stage of a larger design process:

1. enumerate transcript-oriented cytosines;
2. rank 101-nucleotide contexts with the frozen LAMAR ensemble;
3. choose a screening budget and create a candidate shortlist;
4. assess PUF-binding compatibility and plausible off-targets;
5. construct PUF–APOBEC editors and measure editing experimentally;
6. use new independent measurements for prospective model validation.

Steps 4–6 are future integration and wet-lab work. They are shown to explain how ranking can support the complete project, not to claim that the repository already implements an end-to-end editor-design platform.

## What the model can and cannot conclude

> **Takeaway:** The present evidence supports computational prioritization, while independent prospective data are still required for confirmatory validation.

### Supported conclusion

A development-selected four-model rank ensemble enriched computational C-editing positives near the top of a retrospective candidate list. It retrieved 82 of 161 positives among the top 161 sequences in the fixed 1:100 evaluation.

### Evidence boundaries

- The 1:100 set was sampled deterministically from an already opened 1:200 test set. It is retrospective internal evidence, not fresh locked-test validation.
- Negatives were sampled without replacement using seed 42, and model scores were not consulted during sampling.
- The labels are computational. They are not equivalent to experimentally verified editable and non-editable sites.
- The ensemble score is a relative rank, not a calibrated probability or predicted editing efficiency.
- External basewise mappability was unavailable and remains recorded as `NA_RESOURCE_MISSING`. Mapping-quality and low-complexity filters do not replace that resource.
- Sequence-only prediction cannot measure RNA structure, cellular state, editor expression, or PUF–target geometry.

## Reproducible resources

> **Takeaway:** The public release connects every displayed number to its dataset, configuration, prediction table, plotting script, and checksum.

- [Best-model documentation](../best_model/README.md)
- [Dataset files and manifests](../best_model/dataset/README.md)
- [Frozen ensemble configuration](../best_model/configs/ensemble.yaml)
- [Evaluation summary](../best_model/results/test_1to100_summary.json)
- [Top-K source table](../best_model/results/topk_metrics.csv)
- [Exact prediction table](../best_model/results/test_1to100_predictions.tsv.gz)
- [Figure-generation script](../best_model/scripts/plot_best_ensemble.py)
- [Public SHA-256 manifest](../best_model/provenance/PUBLIC_CHECKSUMS.sha256)

## Outlook

The most valuable next test is prospective rather than retrospective. New RNA-seq measurements or newly designed PUF–APOBEC candidates should be evaluated with the present checkpoints and ensemble weights frozen in advance. Such a study would show whether sequence-based prioritization transfers to genuinely unseen experimental decisions.

Until then, the model should be used as a search-space reduction tool. Its role is to help experimentalists spend effort on a smaller and more informative candidate set.
