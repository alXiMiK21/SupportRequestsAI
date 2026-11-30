"""Seal the manually reviewed test data after the student confirms the review."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook

from src.data.prepare import ROOT, add_route, read_csv, sha256, write_csv


def reviewed_russian(path, pending, taxonomy):
    pending_by_id = {row["ticket_id"]: row for row in pending}
    if len(pending_by_id) != len(pending) or not pending:
        raise ValueError("Missing or duplicate Russian ticket IDs")
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["Разметка"]
        reviewer_code = sheet["D2"].value
        rows = {}
        for ticket_id, text, category, priority, _, _, status, _ in sheet.iter_rows(
            min_row=5, max_col=8, values_only=True,
        ):
            if ticket_id is None and not any((text, category, priority, status)):
                continue
            if ticket_id not in pending_by_id or ticket_id in rows:
                raise ValueError(f"Unexpected or duplicate workbook ID: {ticket_id}")
            original = pending_by_id[ticket_id]
            if original["text"] != text:
                raise ValueError(f"Workbook text differs from the source for {ticket_id}")
            if status != "Проверено":
                raise ValueError(f"Manual review is incomplete for {ticket_id}")
            row = dict(original, split="test", category=category, priority=priority)
            add_route(row, taxonomy)
            rows[ticket_id] = row
    finally:
        workbook.close()
    if set(pending_by_id) != set(rows):
        raise ValueError("Workbook does not cover all Russian test tickets")
    return [rows[row["ticket_id"]] for row in pending], reviewer_code


def freeze_review(root, confirmed_on):
    import yaml

    data_config = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    taxonomy = data_config["taxonomy"]
    eval_dir = root / "data/eval"
    preparation = eval_dir / "preparation_manifest.json"
    manifest = json.loads(preparation.read_text(encoding="utf-8"))
    if manifest["stage"] != "bilingual_inputs_prepared" or manifest["bilingual_leakage"]["candidates"]:
        raise ValueError("Resolve the data preparation and leakage checks before sealing the test")
    for name, expected in (manifest["input_sha256"] | manifest["output_sha256"]).items():
        if sha256(root / name) != expected:
            raise ValueError(f"Prepared input differs from the manifest: {name}")

    workbook = eval_dir / "review.xlsx"
    workbook_hash = sha256(workbook)
    pending = read_csv(eval_dir / "ru_test_unreviewed.csv")
    reviewed, reviewer_code = reviewed_russian(workbook, pending, taxonomy)
    if sha256(workbook) != workbook_hash:
        raise ValueError("The workbook changed while the labels were being read")
    if len(reviewed) != data_config["course_synthetic"]["rows"]["test"]:
        raise ValueError("Unexpected number of reviewed Russian rows")
    combined = reviewed + read_csv(eval_dir / "en_test.csv")
    if len({row["ticket_id"] for row in combined}) != len(combined):
        raise ValueError("Duplicated test ID")
    for field, key in (("category", "categories"), ("priority", "priorities")):
        if set(row[field] for row in combined) != set(taxonomy[key]):
            raise ValueError(f"Missing class for {field} in the test corpus")

    destination = root / "data/processed/test.csv"
    manifest_path = eval_dir / "manifest.json"
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged_csv = Path(temp) / "test.csv"
        staged_manifest = Path(temp) / "manifest.json"
        write_csv(staged_csv, combined)
        file_hashes = {f"data/processed/{split}.csv": manifest["output_sha256"][f"data/processed/{split}.csv"] for split in ("train", "validation")}
        file_hashes[str(destination.relative_to(root))] = sha256(staged_csv)
        metadata = {
            "schema_version": 1,
            "state": "test_data_sealed",
            "manual_review": {
                "status": "confirmed",
                "confirmed_rows": len(reviewed),
                "confirmed_on": confirmed_on.isoformat(),
                "confirmation": "student confirmed the manual review in chat",
                "reviewer_code": reviewer_code,
                "workbook_sha256": workbook_hash,
                "draft_assistance": "Codex",
            },
            "preparation_manifest_sha256": sha256(preparation),
            "file_sha256": file_hashes,
            "source_counts": dict(Counter(row["source"] for row in combined)),
            "test_ids": [row["ticket_id"] for row in combined],
            "critical_counts": dict(Counter(row["language"] for row in combined if row["priority"] == "critical")),
        }
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != metadata or sha256(destination) != sha256(staged_csv):
                raise ValueError("A different test dataset is already sealed")
        else:
            staged_manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staged_csv.replace(destination)
            staged_manifest.replace(manifest_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--confirmed-on", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    metadata = freeze_review(args.root, args.confirmed_on)
    print(f"{len(metadata['test_ids'])} test cases sealed; {metadata['manual_review']['confirmed_rows']} manually reviewed")


if __name__ == "__main__":
    main()
