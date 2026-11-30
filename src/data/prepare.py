"""Prepare the course development corpus and verify the held-out boundaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt
from pathlib import Path
from random import Random
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
PARTS = ("train", "validation", "test")
FIELDS = (
    "ticket_id", "text", "category", "priority", "responsible_team", "is_critical",
    "source", "language", "scenario_family_id", "split",
    "source_ticket_id", "source_partition", "source_template_id", "source_generator",
)
CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}|(?:https?://|www\.)\S+"
    r"|(?:\+?\d[\s().-]*){10,}\d",
    re.IGNORECASE,
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", CONTACT.sub(" contact ", folded)))


def word_trigrams(text):
    words = text.split()
    return set(zip(words, words[1:], words[2:]))


def char_ngrams(text, lengths):
    return {text[i:i + length] for length in lengths for i in range(len(text) - length + 1)}


def split_audit(rows, config):
    """Return aggregate checks and candidate pairs without exposing held-out text."""
    boundaries = defaultdict(list)
    families = defaultdict(set)
    for index, row in enumerate(rows):
        text = normalize(row["text"])
        if not text:
            raise ValueError(f"Empty normalized text for {row['ticket_id']}")
        families[row["scenario_family_id"]].add(row["split"])
        boundaries[row["split"]].append((index, text))

    near = config["leakage_check"]["near_duplicate_review"]
    char_range = range(near["char_ngram_range"][0], near["char_ngram_range"][1] + 1)
    features = {
        index: (hashlib.sha256(text.encode()).hexdigest(), word_trigrams(text), char_ngrams(text, char_range))
        for partition in boundaries.values() for index, text in partition
    }
    candidates = []
    checked = 0
    for left, right in combinations(PARTS, 2):
        for first, _ in boundaries[left]:
            hash_a, words_a, chars_a = features[first]
            for second, _ in boundaries[right]:
                hash_b, words_b, chars_b = features[second]
                checked += 1
                exact = hash_a == hash_b
                common_words = len(words_a & words_b)
                union = len(words_a) + len(words_b) - common_words
                jaccard = common_words / union if union else 0.0
                char_norm = sqrt(len(chars_a) * len(chars_b))
                cosine = len(chars_a & chars_b) / char_norm if char_norm else 0.0
                if exact or jaccard >= near["word_trigram_jaccard_minimum"] or cosine >= near["char_ngram_cosine_minimum"]:
                    candidates.append({
                        "left_id": rows[first]["ticket_id"],
                        "left_split": left,
                        "right_id": rows[second]["ticket_id"],
                        "right_split": right,
                        "exact": exact,
                        "word_trigram_jaccard": round(jaccard, 5),
                        "char_ngram_cosine": round(cosine, 5),
                    })
    return {
        "cross_split_pairs": checked,
        "shared_family_ids": sorted(name for name, splits in families.items() if len(splits) > 1),
        "exact_cross_split_pairs": sum(pair["exact"] for pair in candidates),
        "near_cross_split_pairs": sum(not pair["exact"] for pair in candidates),
        "candidates": candidates,
    }


def summarize(rows):
    sizes = [len(row["text"]) for row in rows]
    return {
        "rows": len(rows),
        "families": len({row["scenario_family_id"] for row in rows}),
        "category": dict(sorted(Counter(row["category"] for row in rows if row.get("category")).items())),
        "priority": dict(sorted(Counter(row["priority"] for row in rows if row.get("priority")).items())),
        "characters": {"min": min(sizes), "mean": round(sum(sizes) / len(sizes), 1), "max": max(sizes)},
    }


def russian_inputs(root, config):
    section = config["course_synthetic"]
    development = sorted((root / "data/synthetic").glob("ru_development_*.csv"))
    held_out = root / "data/eval/ru_test_unreviewed.csv"
    sources = [*development, held_out]
    provenance = {"source": section["source"], "language": section["language"], "source_generator": "codex_llm"}
    rows = []
    for source in sources:
        for row in read_csv(source):
            if any(row.get(field) != value for field, value in provenance.items()):
                raise ValueError(f"Invalid provenance for {row['ticket_id']}")
            if source == held_out:
                if {"category", "priority"}.intersection(row):
                    raise ValueError("The held-out source must not contain suggested labels")
                row["split"] = "test"
            else:
                if row["split"] not in ("train", "validation"):
                    raise ValueError(f"Unexpected development split for {row['ticket_id']}")
                add_route(row, config["taxonomy"])
            if CONTACT.search(row["text"]):
                raise ValueError(f"Contact-like text in {row['ticket_id']}")
            rows.append(row)

    ids = {row["ticket_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Russian ticket IDs are duplicated")
    if len({normalize(row["text"]) for row in rows}) != len(rows):
        raise ValueError("Russian normalized texts are duplicated")
    parts = {split: [row for row in rows if row["split"] == split] for split in PARTS}
    for split, subset in parts.items():
        counts = Counter(row["scenario_family_id"] for row in subset)
        if len(subset) != section["rows"][split] or len(counts) != section["families"][split]:
            raise ValueError(f"Unexpected Russian row or family count in {split}")
        if set(counts.values()) != {section["family_size"]}:
            raise ValueError(f"Unexpected Russian family size in {split}")
        if split in ("train", "validation"):
            if set(row["category"] for row in subset) != set(config["taxonomy"]["categories"]):
                raise ValueError(f"Missing development category in {split}")
            if set(row["priority"] for row in subset) != set(config["taxonomy"]["priorities"]):
                raise ValueError(f"Missing development priority in {split}")
    return parts, {str(path.relative_to(root)): sha256(path) for path in sources}


def add_route(row, taxonomy):
    if row["category"] not in taxonomy["categories"] or row["priority"] not in taxonomy["priorities"]:
        raise ValueError(f"Unknown category or priority for {row['ticket_id']}")
    row["responsible_team"] = taxonomy["team_by_category"][row["category"]]
    row["is_critical"] = row["priority"] in taxonomy["critical_priorities"]


def fetch_parquet(root, source):
    raw_dir = root / "data/raw" / source["revision"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, relative in source["files"].items():
        path = raw_dir / Path(relative).name
        expected_hash = source["sha256"][split]
        if not path.exists():
            url = f"{source['download_base']}/{relative}?download=true"
            with urlopen(url, timeout=45) as response:
                contents = response.read(5_000_001)
            if not 8 <= len(contents) <= 5_000_000 or contents[:4] != b"PAR1" or contents[-4:] != b"PAR1":
                raise ValueError(f"Invalid Parquet download for {split}")
            if hashlib.sha256(contents).hexdigest() != expected_hash:
                raise ValueError(f"Pinned English checksum mismatch for {split}")
            with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as temporary:
                temporary.write(contents)
                temporary_path = Path(temporary.name)
            temporary_path.replace(path)
        if sha256(path) != expected_hash:
            raise ValueError(f"Cached English checksum mismatch for {split}: {path}")
        files[split] = path
    return files


def load_english(root, config):
    import pandas as pd

    source = config["open_source"]
    fields = source["source_fields"]
    required = {value for value in fields.values() if isinstance(value, str)} | set(fields["text"])
    rows = []
    counts = Counter()
    hashes = {}
    raw_categories = Counter()
    raw_priorities = Counter()
    raw_generators = Counter()
    raw_nulls = Counter()
    raw_blank = Counter()
    by_raw_family = defaultdict(set)
    for split, path in fetch_parquet(root, source).items():
        frame = pd.read_parquet(path)
        if not required.issubset(frame.columns):
            raise ValueError(f"Unexpected English schema in {path.name}")
        hashes[split] = {"rows": len(frame), "sha256": sha256(path)}
        raw_nulls.update({key: int(value) for key, value in frame.isna().sum().items()})
        raw_blank.update({key: int(frame[key].dropna().str.strip().eq("").sum()) for key in required})
        for values in frame.fillna("").to_dict(orient="records"):
            source_id = values[fields["id"]]
            original_category = values[fields["category"]]
            original_priority = values[fields["priority"]]
            template = values[fields["template"]]
            raw_categories[original_category] += 1
            raw_priorities[original_priority] += 1
            raw_generators[values[fields["generator"]]] += 1
            if original_category in source["excluded_categories"]:
                counts["excluded_category"] += 1
                continue
            text = "\n".join(values[key].strip() for key in fields["text"] if values[key].strip())
            if not source_id or not normalize(text) or not original_category or not original_priority:
                counts["missing_required_value"] += 1
                continue
            family_and_suffix = template.rsplit("/", source["group_by_template_drop_last_segments"])
            if len(family_and_suffix) != 2 or not all(family_and_suffix):
                counts["no_known_family"] += 1
                continue
            family = family_and_suffix[0]
            by_raw_family[family].add(split)
            counts["contact_like_text_masked"] += bool(CONTACT.search(text))
            row = {
                "ticket_id": f"en-{source_id}",
                "text": CONTACT.sub("[contact]", text),
                "category": source["category_map"][original_category],
                "priority": source["priority_map"][original_priority],
                "source": source["source"],
                "language": source["language"],
                "scenario_family_id": f"en-{family}",
                "source_ticket_id": source_id,
                "source_partition": split,
                "source_template_id": template,
                "source_generator": values[fields["generator"]],
            }
            add_route(row, config["taxonomy"])
            rows.append(row)

    if len({row["ticket_id"] for row in rows}) != len(rows):
        raise ValueError("Open corpus IDs are duplicated")
    grouped_texts = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["ticket_id"]):
        grouped_texts[normalize(row["text"])].append(row)
    unique_rows = []
    for duplicates in grouped_texts.values():
        marks = {(row["category"], row["priority"]) for row in duplicates}
        if len(marks) > 1:
            counts["duplicate_rows_with_conflicting_labels"] += len(duplicates)
        else:
            counts["removed_exact_duplicates"] += len(duplicates) - 1
            unique_rows.append(duplicates[0])
    audit = {
        "raw_files": hashes,
        "raw_category": dict(sorted(raw_categories.items())),
        "raw_priority": dict(sorted(raw_priorities.items())),
        "raw_generator": dict(sorted(raw_generators.items())),
        "raw_null_values": dict(sorted(raw_nulls.items())),
        "raw_blank_strings": dict(sorted(raw_blank.items())),
        "source_families_crossing_published_splits": sum(len(splits) > 1 for splits in by_raw_family.values()),
        "preprocessing_counts": dict(counts),
        "before_project_split": summarize(unique_rows),
    }
    return unique_rows, audit


def label_coverage(rows, taxonomy):
    return all(set(row[field] for row in rows) == set(taxonomy[key]) for field, key in (
        ("category", "categories"), ("priority", "priorities"),
    ))


def stratified_cap(rows, cap, seed):
    if len(rows) <= cap:
        return rows
    shuffled = rows.copy()
    Random(seed).shuffle(shuffled)
    chosen = {}
    for field in ("category", "priority"):
        for value in sorted({row[field] for row in shuffled} - {row[field] for row in chosen.values()}):
            candidate = next(row for row in shuffled if row[field] == value)
            chosen[candidate["ticket_id"]] = candidate
    strata = Counter((row["category"], row["priority"]) for row in shuffled)
    chosen_counts = Counter((row["category"], row["priority"]) for row in chosen.values())
    pools = defaultdict(list)
    for row in shuffled:
        if row["ticket_id"] not in chosen:
            pools[row["category"], row["priority"]].append(row)
    while len(chosen) < cap:
        group = max((group for group in pools if pools[group]), key=lambda group: (
            cap * strata[group] / len(rows) - chosen_counts[group], group,
        ))
        candidate = pools[group].pop()
        chosen[candidate["ticket_id"]] = candidate
        chosen_counts[group] += 1
    return sorted(chosen.values(), key=lambda row: row["ticket_id"])


def split_english(rows, config):
    from sklearn.model_selection import StratifiedGroupKFold

    source = config["open_source"]
    groups = [row["scenario_family_id"] for row in rows]
    strata = [f"{row['category']}.{row['priority']}" for row in rows]
    for seed in range(config["seed"], config["seed"] + source["max_candidate_seeds"]):
        splitter = StratifiedGroupKFold(source["fold_count"], shuffle=True, random_state=seed)
        folds = [[rows[index] for index in members] for _, members in splitter.split(rows, strata, groups)]
        partitions = {"train": sum(folds[2:], []), "validation": folds[0], "test": folds[1]}
        if all(label_coverage(part, config["taxonomy"]) for part in partitions.values()):
            for split, limit in source["max_rows"].items():
                partitions[split] = stratified_cap(partitions[split], limit, seed)
            for split, part in partitions.items():
                for row in part:
                    row["split"] = split
            return partitions, seed
    raise ValueError("Could not find grouped English splits with all labels")


def prepare_russian(root, config):
    parts, hashes = russian_inputs(root, config)
    audit = split_audit([row for rows in parts.values() for row in rows], config)
    if audit["shared_family_ids"] or audit["exact_cross_split_pairs"]:
        raise ValueError("Exact duplicate or family across Russian splits")

    report = {
        "stage": "russian_inputs_prepared",
        "seed": config["seed"],
        "input_sha256": hashes,
        "manual_review": {"status": "pending", "confirmed_rows": 0, "required_rows": 100},
        "partitions": {split: summarize(rows) for split, rows in parts.items()},
        "leakage": audit,
    }
    return parts, report


def prepare_bilingual(root, config, russian, report):
    english_rows, english_report = load_english(root, config)
    english, group_seed = split_english(english_rows, config)
    combined = {name: russian[name] + english[name] for name in PARTS}
    audit = split_audit([row for rows in combined.values() for row in rows], config)
    if audit["shared_family_ids"] or audit["exact_cross_split_pairs"]:
        raise ValueError("Exact duplicate or family across project splits")

    for split in ("train", "validation"):
        write_csv(root / f"data/processed/{split}.csv", combined[split])
    write_csv(root / "data/eval/en_test.csv", english["test"])
    report["stage"] = "bilingual_inputs_prepared"
    report["english"] = english_report
    report["english"]["group_seed"] = group_seed
    report["english"]["partitions"] = {split: summarize(rows) for split, rows in english.items()}
    report["bilingual_leakage"] = audit
    outputs = ["data/processed/train.csv", "data/processed/validation.csv", "data/eval/en_test.csv"]
    report["output_sha256"] = {path: sha256(root / path) for path in outputs}


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--include-open", action="store_true", help="also fetch and prepare the pinned English corpus")
    args = parser.parse_args()
    config = yaml.safe_load((args.root / "configs/data.yaml").read_text(encoding="utf-8"))
    russian, report = prepare_russian(args.root, config)
    if args.include_open:
        prepare_bilingual(args.root, config, russian, report)
        destination = args.root / "data/eval/preparation_manifest.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"stage": report["stage"], "russian": report["partitions"], "english": report.get("english", {})}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
