# Codex handoff: best-ensemble-only repository

## Canonical result

- Model: four-model 101-nt LAMAR rank-score ensemble
- Weights: original final 0.50, new Rank 4 0.30, new Rank 2 0.10, old Rank 4 1:50 0.10
- Evaluation: retrospective 1:100
- Counts: 161 computational positives and 16,100 strict computational negatives
- AP: 0.5216299349989296
- P@161: 82/161 = 0.5093167701863354

## Terminology ledger

| Canonical term | Meaning |
|---|---|
| computational positive | Site satisfying the CU5.17 positive-main computational rule |
| strict computational negative | Expression-supported site with six-sample depth and zero target-alt evidence |
| ensemble ranking score | Weighted percentile-rank score; not a calibrated probability |
| retrospective 1:100 evaluation | Deterministic subset of the previously opened 1:200 test |

## Rules for future edits

1. Do not restore old result figures or old benchmark conclusions to the current tree.
2. Do not call the 1:100 evaluation a fresh locked test.
3. Do not interpret P@161 as a wet-lab success rate.
4. Do not change model weights using evaluation labels.
5. Preserve the public checksums when copying or regenerating artifacts.

## Key files

- `README.md`
- `best_model/configs/ensemble.yaml`
- `best_model/dataset/manifests/`
- `best_model/results/test_1to100_summary.json`
- `best_model/results/test_1to100_predictions.tsv.gz`
- `best_model/figures/best_ensemble_performance.*`
- `igem_drylab_wiki/README.md`
