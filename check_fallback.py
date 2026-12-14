"""Verify the pinned alternative independently of assessed preparation."""

import json, csv
from pathlib import Path
from downloads import checked_image, remote_image
from data import COUNTS
import argparse, requests
from downloads import HF
from storage import atomic


def fetch_annotations(root):
    events = [
        "california_wildfires",
        "hurricane_harvey",
        "hurricane_irma",
        "hurricane_maria",
        "iraq_iran_earthquake",
        "mexico_earthquake",
        "srilanka_floods",
    ]
    files = {
        f"{event}_final_data.tsv": f"files_individual_events/{event}_final_data.tsv"
        for event in events
    }
    files.update(
        {
            f"{task}_{split}.json": f"{task}/{split}.json"
            for task in ("informative", "humanitarian")
            for split in ("train", "dev", "test")
        }
    )
    for name, relative in files.items():
        if not (root / name).exists():
            response = requests.get(HF + relative, timeout=60)
            response.raise_for_status()
            atomic(root / name, lambda p: p.write_bytes(response.content))


def audit(root, download=False):
    if download:
        fetch_annotations(root)
    annotations = {}
    for p in root.glob("*_final_data.tsv"):
        with p.open(encoding="utf8") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                annotations[row["tweet_id"], row["image_id"]] = row
    if not annotations:
        raise FileNotFoundError(
            "Provide the seven pinned event TSVs in the audit directory"
        )
    for task, label, column in [
        ("A", "informative", "info"),
        ("B", "humanitarian", "human"),
    ]:
        for split, count in zip(("train", "dev", "test"), COUNTS[task]):
            rows = json.loads((root / f"{label}_{split}.json").read_text())
            matched = [
                annotations.get((str(r["tweet_id"]), r["image_id"])) for r in rows
            ]
            agreed = sum(
                1 for r in matched if r and r["text_" + column] == r["image_" + column]
            )
            name = rows[0]["image_path"]
            if not name.startswith("data_image/") or ".." in Path(name).parts:
                raise ValueError(name)
            if download:
                remote_image(name, root / name)
            if not checked_image(root / name):
                raise ValueError(name)
            print(
                task,
                split,
                "all",
                len(rows),
                "unmatched",
                matched.count(None),
                "equal",
                agreed,
                "expected",
                count,
                "sample OK",
            )
    print("Diagnostic only. Use official agreed TSVs for assessment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "Downloads" / "CrisisMMD-data-check")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing annotation files and refresh one sample per split",
    )
    args = parser.parse_args()
    audit(args.root, args.download)
