from pathlib import Path
from collections import Counter
import re, torch, pandas as pd
from PIL import Image
from storage import key, digest, load, save, csv

LABELS = {
    "A": ["not_informative", "informative"],
    "B": [
        "affected_individuals",
        "infrastructure_and_utility_damage",
        "rescue_volunteering_or_donation_effort",
        "other_relevant_information",
        "not_humanitarian",
    ],
}
COUNTS = {"A": [9601, 1573, 1534], "B": [6126, 998, 955]}
SPLITS = ["train", "dev", "test"]


def tokens(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())


def encode(s, vocab):
    ids = [vocab.get(w, 1) for w in tokens(s)[:64]] or [1]
    return ids + [0] * (64 - len(ids))


def read(task, root=Path("data/splits")):
    frames = []
    for split, count in zip(SPLITS, COUNTS[task]):
        tag = "informative" if task == "A" else "humanitarian"
        files = [
            p
            for p in root.rglob("*.tsv")
            if tag in p.name.lower()
            and split in p.stem.lower()
            and not p.name.startswith(".")
        ]
        if len(files) != 1:
            raise ValueError((task, split, files))
        f = pd.read_csv(files[0], sep="\t", dtype=str, keep_default_na=False, quoting=3)
        if len(f) != count:
            raise ValueError(f"{files[0]} expected {count}, got {len(f)}")
        f["split"] = split
        frames.append(
            f[["tweet_id", "image_id", "image", "tweet_text", "label", "split"]]
        )
    df = pd.concat(frames, ignore_index=True)
    ids = df[["tweet_id", "image_id"]]
    if ids.eq("").any().any() or ids.duplicated().any():
        raise ValueError("Invalid pair keys")
    if set(df.label) != set(LABELS[task]):
        raise ValueError(df.label.value_counts())
    return df


def extractor_id():
    import torchvision
    from torchvision.models import ResNet18_Weights

    weights = ResNet18_Weights.IMAGENET1K_V1
    return key(
        torchvision.__version__,
        torch.__version__,
        str(weights),
        repr(weights.transforms()),
        digest(__file__),
    )


def prepare(task, cache=None, extract=False, device="cpu", frame=None):
    from hf_data import ROOT, REVISION, manifest

    source = (
        "QCRI/CrisisMMD@" + REVISION if frame is not None else "official agreed TSV"
    )
    before = read(task) if frame is None else frame
    before = before.copy()
    if "original_label" not in before:
        before["original_label"] = before.label
    df = before
    exclusions = Path("data/exclude.txt")
    if exclusions.exists():
        df = df[~df.image_id.isin(exclusions.read_text().splitlines())].reset_index(
            drop=True
        )

    def publish(d):
        manifest(task, before, df, source)
        import json
        from storage import atomic

        identity = dict(
            pairs=pair_key(d), source=source, preprocessing=preprocessing(d)
        )
        atomic(
            Path("results") / task / "dataset" / "identity.json",
            lambda p: p.write_text(json.dumps(identity)),
        )
        return d

    images = (
        None
        if cache
        else (
            [ROOT / name for name in df.image]
            if frame is not None
            else image_paths(df.image)
        )
    )
    signature = key(
        (
            [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in images]
            if images
            else None
        ),
        task,
        df.to_csv(index=False),
        digest(__file__),
        (digest(cache) if cache else (extractor_id(), source)),
    )
    path = Path("cache") / task / signature
    snapshot = path / "inputs.pt"
    result = load(snapshot)
    if result is not None:
        return publish(dict(result, reused=True))
    if cache:
        lookup = torch.load(cache, map_location="cpu", weights_only=True)
        features = torch.stack([lookup[i] for i in df.image_id]).float()
    else:
        features = extract_images(df, extract, device, images)
    if features.shape != (len(df), 512) or not torch.isfinite(features).all():
        raise ValueError("Invalid image cache")
    counts = Counter(w for s in df[df.split == "train"].tweet_text for w in tokens(s))
    vocab = {w: i + 2 for i, w in enumerate(sorted(counts))}
    x = torch.tensor([encode(s, vocab) for s in df.tweet_text])
    y = torch.tensor([LABELS[task].index(s) for s in df.label])
    result = dict(
        x=x,
        v=features,
        y=y,
        df=df,
        vocab=vocab,
        lengths=x.ne(0).sum(1),
        signature=signature,
        source=source,
        image_method=(
            "supplied" if cache else "ResNet18 IMAGENET1K_V1 prescribed transforms"
        ),
        task=task,
    )
    csv(df, path / "manifest.csv")
    save(snapshot, result)
    return publish(result)


def extract_images(df, extract, device, images):
    from torchvision.models import resnet18, ResNet18_Weights

    weights = ResNet18_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    fingerprint_base = extractor_id()
    model = None
    parts = []
    for start in range(0, len(df), 64):
        block = df.iloc[start : start + 64]
        files = images[start : start + 64]
        fingerprint = key(
            fingerprint_base,
            list(block.image_id),
            [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files],
        )
        path = Path("cache/images") / (fingerprint + ".pt")
        v = load(path)
        if v is None:
            if not extract:
                raise RuntimeError("Supply a feature cache or enable extraction")
            if model is None:
                model = resnet18(weights=weights)
                model.fc = torch.nn.Identity()
                model.requires_grad_(False).eval().to(device)
            batch = []
            for p in files:
                with Image.open(p) as im:
                    batch.append(transform(im.convert("RGB")))
            with torch.no_grad():
                v = model(torch.stack(batch).to(device)).cpu()
            save(path, v)
        parts.append(v)
    return torch.cat(parts)


def image_paths(names):
    paths = {}
    for p in Path("data/raw").rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            paths.setdefault(p.name, []).append(p)

    def locate(s):
        options = paths.get(Path(s).name, [])
        matches = [p for p in options if p.as_posix().endswith("/" + str(Path(s)))]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous image {s}")
        return matches[0]

    return [locate(s) for s in names]


def pair_key(d):
    fields = [
        k
        for k in ("tweet_id", "image_id", "split", "label", "image", "tweet_text")
        if k in d["df"]
    ]
    return key(d["df"][fields].to_csv(index=False, lineterminator="\n"))


def preprocessing(d):
    import hashlib

    method = d.get("image_method", "supplied")
    result = dict(
        tokens=64,
        pad=0,
        unknown=1,
        tokenizer="lowercase words and punctuation",
        image=method,
        features=512,
    )
    if method == "supplied" and "v" in d:
        result["cache_sha256"] = hashlib.sha256(
            d["v"].detach().cpu().float().contiguous().numpy().tobytes()
        ).hexdigest()
    return result
