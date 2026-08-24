#!/usr/bin/env python3
"""Validate counts, sequence invariants, split leakage and frozen Top-K metrics."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dataset(name: str, expected_rows: int, expected_positives: int):
    path = ROOT / "best_model" / "dataset" / name
    records = []
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            sequence = row["sequence_context"]
            assert len(sequence) == 101 and sequence[50] == "C"
            records.append(row)
    assert len(records) == expected_rows
    assert sum(int(row["label"]) for row in records) == expected_positives
    return records


def main() -> None:
    train = read_dataset("train_1to100_mixed.tsv.gz", 103_828, 1_028)
    dev = read_dataset("dev_1to10.tsv.gz", 1_749, 159)
    test = read_dataset("test_1to100.tsv.gz", 16_261, 161)
    splits = {"train": train, "dev": dev, "test": test}

    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        for field in ("genomic_key", "sequence_context", "gene_id"):
            a = {row[field] for row in splits[left] if row.get(field) not in (None, "", "NA", "nan")}
            b = {row[field] for row in splits[right] if row.get(field) not in (None, "", "NA", "nan")}
            assert not a.intersection(b), (left, right, field)

    predictions_path = ROOT / "best_model" / "results" / "test_1to100_predictions.tsv.gz"
    with gzip.open(predictions_path, "rt", newline="") as handle:
        predictions = list(csv.DictReader(handle, delimiter="\t"))
    predictions.sort(key=lambda row: int(row["ensemble_rank"]))
    assert len(predictions) == 16_261
    assert sum(int(row["label"]) for row in predictions) == 161
    expected_hits = {10: 9, 50: 42, 100: 66, 161: 82, 500: 114}
    for k, expected in expected_hits.items():
        assert sum(int(row["label"]) for row in predictions[:k]) == expected

    provenance = json.loads((ROOT / "best_model" / "figures" / "best_ensemble_performance.provenance.json").read_text())
    assert provenance["source_sha256"] == sha256(predictions_path)
    summary = json.loads((ROOT / "best_model" / "results" / "test_1to100_summary.json").read_text())
    assert summary["metrics"]["hits_at_161"] == 82
    assert abs(sum(summary["weights"].values()) - 1.0) < 1e-12

    history_path = ROOT / "best_model" / "results" / "training_histories" / "ensemble_training_history.csv"
    with history_path.open(newline="") as handle:
        history = list(csv.DictReader(handle))
    expected_history_rows = {"original_final": 7, "new_rank4": 4, "new_rank2": 5, "old_rank4_1to50": 6}
    assert {member: sum(row["member"] == member for row in history) for member in expected_history_rows} == expected_history_rows
    assert all(row["dev_loss"] == "" for row in history if row["member"] == "original_final")
    assert all(row["dev_loss"] != "" for row in history if row["member"] != "original_final")
    loss_provenance = json.loads((ROOT / "best_model" / "figures" / "ensemble_loss_curves.provenance.json").read_text())
    assert loss_provenance["source_sha256"] == sha256(history_path)
    for suffix in (".svg", ".png", ".pdf", ".alt.txt"):
        assert (ROOT / "best_model" / "figures" / f"ensemble_loss_curves{suffix}").is_file()
    print("PUBLIC_EXPORT_VALIDATION_PASS")


if __name__ == "__main__":
    main()
