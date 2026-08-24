# Public model configurations

The four JSON files preserve the effective training settings of the ensemble members. Machine-specific data paths were replaced with repository-relative paths. Explicit fields for 101-nt input, center index 50, `pos_weight=1` and LoRA alpha were added where older run files recorded them only in model summaries.

`ensemble.yaml` records the frozen weights and ranking transformation. `checkpoint_manifest.tsv` records the SHA-256 and byte size of each server-side trainable checkpoint without publishing machine-specific paths.
