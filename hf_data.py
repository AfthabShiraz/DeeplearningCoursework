"""Lecturer-approved QCRI splits. Sample mode has no bulk acquisition path."""

import json, shutil
from pathlib import Path
import pandas as pd
import requests, torch
from data import LABELS, SPLITS, encode
from downloads import remote_image, checked_image, HF, REVISION
from storage import atomic, csv, key

MAPPING = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}
EXPECTED = {
    "A": [(5267, 8341), (830, 1407), (864, 1373)],
    "B": [
        (692, 2039, 2323, 3294, 5260),
        (117, 273, 353, 605, 889),
        (132, 338, 340, 578, 849),
    ],
}
TASKS = {"A": "informative", "B": "humanitarian"}
ROOT = Path("data/hf") / REVISION


def parse(task, splits):
    rows = []
    for split, records in splits.items():
        for r in records:
            if any(
                r.get(k) is None
                for k in ("tweet_id", "image_id", "tweet_text", "image_path", "label")
            ):
                raise ValueError("Incomplete pair")
            name = r["image_path"]
            if (
                not name.startswith("data_image/")
                or ".." in name
                or "\\" in name
                or ":" in name
            ):
                raise ValueError(name)
            original = r["label"]
            label = MAPPING.get(original, original) if task == "B" else original
            if label not in LABELS[task]:
                raise ValueError(original)
            rows.append(
                dict(
                    tweet_id=str(r["tweet_id"]),
                    image_id=str(r["image_id"]),
                    tweet_text=r["tweet_text"],
                    image=name,
                    original_label=original,
                    label=label,
                    split=split,
                )
            )
    df = pd.DataFrame(rows)
    ids = df[["tweet_id", "image_id"]]
    if ids.eq("").any().any() or ids.duplicated().any():
        raise ValueError("Duplicate or empty pair ID")
    return df


def read_hf(task, root=ROOT, download=False):
    splits = {}
    for split, expected in zip(SPLITS, EXPECTED[task]):
        relative = f"{TASKS[task]}/{split}.json"
        file = root / relative
        if not file.exists():
            if not download:
                raise FileNotFoundError(
                    f"{file} missing. Full setup needs explicit download permission."
                )
            from tracking import excluded_transfer

            with excluded_transfer():
                response = requests.get(HF + relative, timeout=90)
                response.raise_for_status()
                atomic(file, lambda t: t.write_bytes(response.content))
        splits[split] = json.loads(file.read_text(encoding="utf8"), parse_int=str)
    df = parse(task, splits)
    for split, expected in zip(SPLITS, EXPECTED[task]):
        counts = df.loc[df.split == split, "label"].value_counts()
        if tuple(counts.get(label, 0) for label in LABELS[task]) != expected:
            raise ValueError(f"{task} {split} unexpected counts: {counts.to_dict()}")
    return df


def acquire(
    task,
    download=False,
    images=True,
    *,
    stats=None,
    full_verify=False,
    return_hashes=False,
):
    df = read_hf(task, download=download)
    excluded = Path("data/exclude.txt")
    skip = set(excluded.read_text().splitlines()) if excluded.exists() else set()
    if images:
        names = df.loc[~df.image_id.isin(skip), "image"].unique()
        from image_cache import verify

        def repair(file):
            if shutil.disk_usage(ROOT).free < 500_000_000:
                raise OSError("Insufficient free disk space")
            remote_image(file.relative_to(ROOT).as_posix(), file)

        hashes = verify(
            (ROOT / name for name in names),
            stats=stats,
            full=full_verify,
            repair=repair if download else None,
        )
    else:
        hashes = None
    return (df, hashes) if return_hashes else df


def manifest(task, before, after, source):
    root = Path("results") / task / "dataset"
    keys = ["tweet_id", "image_id", "split", "original_label", "label"]
    csv(after[keys], root / "pairs.csv")
    groups = ["split", "original_label", "label"]
    counts = (
        before.groupby(groups)
        .size()
        .to_frame("before")
        .join(after.groupby(groups).size().rename("retained"))
        .fillna(0)
        .astype(int)
    )
    csv(counts.reset_index(), root / "mapping.csv")
    totals = (
        pd.concat(
            [
                x.groupby(["split", "label"]).size().rename(k)
                for x, k in [(before, "before"), (after, "retained")]
            ],
            axis=1,
        )
        .fillna(0)
        .astype(int)
    )
    csv(totals.reset_index(), root / "counts.csv")
    mismatch = before.image.map(lambda s: Path(s).stem) != before.image_id
    csv(before.loc[mismatch, keys + ["image"]], root / "path_differences.csv")
    omitted = before.loc[~before.image_id.isin(after.image_id), keys].copy()
    reasons = Path("data/exclusion_reasons.json")
    lookup = json.loads(reasons.read_text()) if reasons.exists() else {}
    omitted["reason"] = omitted.image_id.map(lookup).fillna(
        "Document teaching-team reason"
    )
    csv(omitted, root / "exclusions.csv")
    note = f"Task {task} used {source} and retained the supplied train, validation and test membership. "
    if source.startswith("QCRI") and task == "B":
        note += "We merged injured_or_dead_people and missing_or_found_people into affected_individuals, and vehicle_damage into infrastructure_and_utility_damage. "
    else:
        note += "Labels were preserved. "
    note += (
        "Retained counts in split order: "
        + ", ".join(str(int((after.split == s).sum())) for s in SPLITS)
        + ". All compared models used the same retained pairs."
    )
    atomic(root / "methods.txt", lambda p: p.write_text(note))


# Only paths and IDs are bundled. No real tweets or labels are used in smoke tests.
SAMPLES = json.loads(Path(__file__).with_name("sample_paths.json").read_text())


def sample(download=False, record_debug=False):
    if record_debug:
        from tracking import track
        from settings import ENERGY

        with track(
            "development",
            dict(ENERGY, device="cpu"),
            activity="sample",
            kind="debug",
            reason="sample development check",
        ) as row:
            result = _sample(download)
            row["processed"] = len(result)
            return result
    return _sample(download)


def _sample(download):
    from models import Model

    results = []
    if len(SAMPLES) != 6:
        raise ValueError("Expected exactly six sample references")
    for item in SAMPLES:
        name = item["image_path"]
        dest = Path("samples") / name
        if not checked_image(dest):
            if not download:
                raise FileNotFoundError(f"{dest} missing. Use sample --download")
            remote_image(name, dest)
        if Path(name).stem != item["image_id"]:
            raise ValueError(name)
        x = torch.tensor([encode("sample tweet", {})])
        with torch.inference_mode():
            n = len(LABELS[item["task"]])
            shape = Model("fusion", 2, n).eval()(x, torch.zeros(1, 512)).shape
            if shape != (1, n):
                raise ValueError(shape)
        results.append(dict(item, sample=True, logits=list(shape)))
    return results
