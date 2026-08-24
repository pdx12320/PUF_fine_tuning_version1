# Dataset used by the current best ensemble

## Public files

| File | Contents |
|---|---|
| `positives_main.tsv.gz` | All 1,513 CU5.17 computational positives |
| `train_positives.tsv.gz` | The 1,028 frozen train positives |
| `train_1to100_mixed.tsv.gz` | 1,028 positives and 102,800 train negatives used by the mixed-NC members |
| `dev_1to10.tsv.gz` | 159 positives and 1,590 fixed development negatives |
| `test_positive_all.tsv.gz` | All 161 held-out positive rows |
| `test_1to100.tsv.gz` | Exact 161-positive and 16,100-negative retrospective evaluation set |
| `positive_filter_funnel.tsv` | Positive filtering counts |
| `negative_filter_funnel.tsv` | Negative filtering counts |
| `qc_assertions.tsv` | Frozen dataset QC assertions |

## Positive definition

The main computational-positive class required:

1. corrected editing efficiency strictly greater than 0.10;
2. at least two depth-qualified treated and control replicates;
3. control median no greater than 0.02;
4. a valid transcript-oriented 101-nt sequence centered on C;
5. no central variant in either WGS VCF;
6. deterministic genomic-key deduplication.

Corrected editing efficiency was `max(treated_median - control_median, 0)`.

## Strict negative definition

Every strict computational negative required:

1. usable depth of at least 20 in all six RNA-seq samples;
2. zero target-alternative reads in all six samples;
3. no overlap with a positive or broad candidate center;
4. no central variant in either WGS VCF;
5. a valid transcript-oriented 101-nt sequence centered on C;
6. passage of the low-complexity rule.

The low-complexity rule excluded a sequence when single-base Shannon entropy was below 1.20, a homopolymer run reached 20 nt, or phased dinucleotide-repeat coverage reached 0.80.

## Pileup rules

- MAPQ ≥30
- Base quality ≥20
- Unmapped, secondary, QC-failed, duplicate and supplementary reads excluded
- Overlapping paired-end observations collapsed
- Usable depth defined as filtered A+C+G+T depth
- Minimum usable depth 20

## Leakage audit

The included train, development and evaluation files have zero cross-split overlap for:

- `gene_id`;
- `genomic_key`;
- exact 101-nt `sequence_context`.

The original construction also grouped overlapping strand-aware genomic windows before split assignment.

## Limitations

These are computational labels. Pooled read-level statistics are not biological-replicate experimental validation. External basewise mappability was unavailable and is recorded as `NA_RESOURCE_MISSING`.
