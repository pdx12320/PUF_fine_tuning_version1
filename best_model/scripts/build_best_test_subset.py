#!/usr/bin/env python3
"""Reconstruct the exact 1:100 evaluation rows from frozen 1:200 data."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-test", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()

    with gzip.open(args.predictions, "rt", newline="") as handle:
        predicted = list(csv.DictReader(handle, delimiter="\t"))
    selected = {row["genomic_key"]: int(row["label"]) for row in predicted}
    assert len(predicted) == len(selected) == 16_261
    assert sum(selected.values()) == 161

    retained = []
    with gzip.open(args.source_test, "rt", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames
        assert fields and "genomic_key" in fields and "label" in fields
        for row in reader:
            if row["genomic_key"] in selected:
                assert int(row["label"]) == selected[row["genomic_key"]]
                retained.append(row)

    assert len(retained) == 16_261
    assert sum(int(row["label"]) for row in retained) == 161
    assert len({row["genomic_key"] for row in retained}) == len(retained)
    retained.sort(key=lambda row: row["genomic_key"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(retained)

    manifest = {
        "status": "SUCCESS",
        "selection": "Exact genomic_key membership from frozen ensemble predictions",
        "rows": len(retained),
        "positives": 161,
        "negatives": 16_100,
        "source_test_sha256": sha256(args.source_test),
        "predictions_sha256": sha256(args.predictions),
        "output_sha256": sha256(args.output),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
