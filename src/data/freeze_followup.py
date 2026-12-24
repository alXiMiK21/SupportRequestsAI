"""Seal the new holdout after explicit confirmation of manual review."""

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from openpyxl import load_workbook

from src.data.prepare import ROOT, add_route, normalize, read_csv, sha256, write_csv


CODEX_DRAFT_TITLE = "Черновик Codex для проверки студентом"


def confirmed_rows(workbook_path, source, taxonomy):
    originals = {row["ticket_id"]: row for row in source}
    if not originals or len(originals) != len(source):
        raise ValueError("Missing or duplicate IDs in the unreviewed follow-up corpus")
    reviewed = {}
    book = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        sheet = book["Разметка"]
        draft_labels_provided = sheet["A1"].value == CODEX_DRAFT_TITLE
        for ticket, text, category, priority, status, comment in sheet.iter_rows(min_row=5, max_col=6, values_only=True):
            if not any((ticket, text, category, priority, status, comment)):
                continue
            if ticket not in originals or ticket in reviewed or text != originals[ticket]["text"]:
                raise ValueError(f"ID or text in the reviewed workbook differs from the corpus: {ticket}")
            if status != "Проверено" or category not in taxonomy["categories"] or priority not in taxonomy["priorities"]:
                raise ValueError(f"The review or taxonomy labels are incomplete for {ticket}")
            row = {**originals[ticket], "category": category, "priority": priority, "split": "test"}
            add_route(row, taxonomy)
            reviewed[ticket] = row
        reviewer = sheet["D2"].value
    finally:
        book.close()
    if originals.keys() != reviewed.keys():
        raise ValueError("Each follow-up source row must have a reviewed label")
    return [reviewed[ticket] for ticket in originals], reviewer, draft_labels_provided


def freeze_followup(root, workbook, confirmed_on):
    folder = root / "data/followup"
    preparation_path = folder / "preparation_manifest.json"
    source_path = folder / "ru_followup_unreviewed.csv"
    prep = json.loads(preparation_path.read_text(encoding="utf-8"))
    if prep["stage"] != "followup_unreviewed_prepared" or prep["source_csv_sha256"] != sha256(source_path):
        raise ValueError("The prepared follow-up corpus differs from its manifest")
    source = read_csv(source_path)
    if len(source) != prep["rows"]:
        raise ValueError("The follow-up corpus is incomplete")
    original_manifest = json.loads((root / "data/eval/manifest.json").read_text(encoding="utf-8"))
    original_rows = []
    for split in ("train", "validation", "test"):
        relative = f"data/processed/{split}.csv"
        if sha256(root / relative) != original_manifest["file_sha256"][relative]:
            raise ValueError(f"Historical dataset differs from the declared one: {relative}")
        original_rows.extend(read_csv(root / relative))
    for field in ("ticket_id", "scenario_family_id"):
        new = {row[field] for row in source}
        if "" in new or new.intersection(row[field] for row in original_rows):
            raise ValueError(f"Follow-up and historical data share {field}")
    texts = {normalize(row["text"]) for row in source}
    if len(texts) != len(source) or "" in texts or texts.intersection(normalize(row["text"]) for row in original_rows):
        raise ValueError("Duplicate or empty normalized texts in the new holdout")

    taxonomy = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))["taxonomy"]
    workbook_hash = sha256(workbook)
    reviewed, reviewer, draft_labels_provided = confirmed_rows(workbook, source, taxonomy)
    if sha256(workbook) != workbook_hash:
        raise ValueError("The workbook changed while labels were being read")
    critical_count = sum(row["priority"] == "critical" for row in reviewed)
    if not 0 < critical_count < len(reviewed):
        raise ValueError("The safety comparison requires both critical and noncritical manual labels")

    destination = folder / "test.csv"
    manifest_path = folder / "manifest.json"
    with TemporaryDirectory(dir=folder) as temp:
        staged_csv = Path(temp) / destination.name
        staged_manifest = Path(temp) / manifest_path.name
        write_csv(staged_csv, reviewed)
        hashes = {f"data/processed/{split}.csv": original_manifest["file_sha256"][f"data/processed/{split}.csv"]
                  for split in ("train", "validation")}
        hashes["data/followup/test.csv"] = sha256(staged_csv)
        manifest = {
            "schema_version": 1, "state": "followup_test_sealed", "file_sha256": hashes,
            "test_ids": [row["ticket_id"] for row in reviewed],
            "critical_count": critical_count, "category_counts": dict(Counter(row["category"] for row in reviewed)),
            "scenario_family_count": len({row["scenario_family_id"] for row in reviewed}),
            "preparation_manifest_sha256": sha256(preparation_path),
            "manual_review": {
                "status": "confirmed", "confirmed_on": confirmed_on.isoformat(),
                "confirmed_rows": len(reviewed), "reviewer_code": reviewer,
                "workbook_sha256": workbook_hash, "draft_labels_provided": draft_labels_provided,
                "draft_assistance": "OpenAI Codex" if draft_labels_provided else None,
            },
        }
        if destination.exists() and sha256(destination) != hashes["data/followup/test.csv"]:
            raise ValueError("A different follow-up test.csv is already present")
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest or not destination.exists():
                raise ValueError("A different follow-up test manifest is already sealed")
        else:
            staged_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staged_csv.replace(destination)
            staged_manifest.replace(manifest_path)
    return manifest


def main():
    """Run only once the student confirms the reviewed workbook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--confirmed-on", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    manifest = freeze_followup(args.root.resolve(), args.workbook.resolve(), args.confirmed_on)
    print(f"Sealed {len(manifest['test_ids'])} follow-up tickets, {manifest['critical_count']} critical")


if __name__ == "__main__":
    main()
