# AI-guided RNA editing design with LAMAR

> **Prioritizing candidate RNA sites for programmable C-to-U editing with a pretrained RNA language model.**

Experimental validation cannot cover every cytosine in a transcriptome. This project uses sequence-only models to rank 101-nucleotide contexts before PUF-APOBEC testing.

![Performance of the four-model LAMAR ensemble](best_model/figures/best_ensemble_performance.svg)

## Best observed result

The current system is a development-selected ensemble of four LAMAR-LoRA models. On a retrospective 1:100 evaluation set containing 161 computational positives and 16,100 strict computational negatives, it achieved:

| Metric | Result |
|---|---:|
| Average precision | **0.52163** |
| PR-AUC | **0.52058** |
| ROC-AUC | 0.95599 |
| P@10 | **9/10 = 0.900** |
| P@50 | **42/50 = 0.840** |
| P@100 | **66/100 = 0.660** |
| P@161 | **82/161 = 0.509** |
| P@500 | 114/500 = 0.228 |

P@161 is the primary screening result. Among the 161 highest-ranked candidates, 82 were held-out computational positives. Because the evaluation set contained 161 positives in total, precision and recall were both 50.9% at this fixed budget.

## Dataset

Every model input is a transcript-oriented 101-nt sequence with C at zero-based index 50. Coverage and annotation fields were used for label construction and auditing, not as model inputs.

The computational-positive class required corrected editing efficiency greater than 0.10, qualifying treated and control coverage, low control editing, sequence quality control, and exclusion of central WGS variants. The strict computational-negative universe required usable depth of at least 20 and zero target-alternative reads in all six RNA-seq samples.

| Dataset component | Count |
|---|---:|
| Main computational positives | 1,513 |
| High-confidence audit subset | 1,457 |
| Strict computational-negative universe | 2,821,734 |
| Train positives | 1,028 |
| Development set | 159 positives + 1,590 negatives |
| Retrospective 1:100 evaluation | 161 positives + 16,100 negatives |

Gene, genomic-key and exact-sequence overlaps across the public train, development and evaluation files are all zero.

The public [dataset directory](best_model/dataset/) contains the positive tables, exact evaluation set, development set, mixed 1:100 training set, filter funnels and machine-readable manifests.

## Model configuration

All four members use pretrained LAMAR, center-token pooling and Q/K/V/O LoRA. Their diversity comes from LoRA rank and train-only negative sampling.

| Ensemble member | Weight | LoRA | Training ratio | Train negatives |
|---|---:|---|---:|---|
| Original final | **0.50** | Rank 4, alpha 8 | 1:10 | Random strict |
| New Rank 4 | **0.30** | Rank 4, alpha 8 | 1:100 | 50% NC-matched + 50% random |
| New Rank 2 | **0.10** | Rank 2, alpha 4 | 1:100 | 50% NC-matched + 50% random |
| Old Rank 4 | **0.10** | Rank 4, alpha 8 | 1:50 | Random strict |

The NC-matched half followed GC 60%, TC 28%, CC 8% and AC 4%. PUF motif status was not used to define negatives.

Each member score was converted to a percentile rank within the candidate set. The frozen weighted score was:

```text
0.50 × original final rank
+ 0.30 × new Rank-4 rank
+ 0.10 × new Rank-2 rank
+ 0.10 × old Rank-4 rank
```

Weights were selected on development hits@159, with development AP as the tiebreaker. The ensemble score is a candidate-ranking score, not a calibrated probability of editing.

Configuration files are available in [best_model/configs](best_model/configs/).

### Training-loss audit

![Training and validation loss for the four frozen ensemble members](best_model/figures/ensemble_loss_curves.svg)

Training loss decreased in every member. For the three members with recorded validation loss, the validation curves reached a minimum and then rose, indicating later-epoch overfitting in those trajectories. The original Rank-4 run did not log validation loss, so that curve is intentionally absent. Because the members used different train-negative ratios, the loss curves are convergence and overfitting diagnostics rather than a controlled comparison of model quality.

## Scientific boundary

This repository reports computational labels, not experimentally verified positives or negatives. The 1:100 set was sampled deterministically from an already opened 1:200 test set, without using model scores to select negatives. It is therefore a retrospective internal evaluation, not fresh independent locked-test evidence.

The result supports experimental candidate prioritization. It does not establish a 50.9% wet-lab success rate, predict editing efficiency, or replace PUF compatibility and off-target assessment.

External basewise mappability was unavailable and remains recorded as `NA_RESOURCE_MISSING`.

## Repository contents

- [Best-model documentation](best_model/README.md)
- [Dataset and manifests](best_model/dataset/README.md)
- [Frozen ensemble configuration](best_model/configs/ensemble.yaml)
- [Result tables and predictions](best_model/results/)
- [Figure source, SVG, PNG and PDF](best_model/figures/)
- [Single-page iGEM dry-lab Wiki](igem_drylab_wiki/README.md)
- [Codex handoff](codex_handoff/README.md)

Previous benchmark conclusions and figures were removed from the current repository tree. They remain recoverable from Git history.

## Reproduce the figure

```bash
python best_model/scripts/plot_best_ensemble.py \
  --predictions best_model/results/test_1to100_predictions.tsv.gz \
  --output-dir best_model/figures

MPLBACKEND=Agg python best_model/scripts/plot_loss_curves.py
```

The plotting script records package versions, input SHA-256, transformations and figure provenance.
