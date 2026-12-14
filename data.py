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


# Data source digest used only to locate exact pre-SQLite snapshots (be50fea).
LEGACY_DATA_SHA = "93946a72b9c7a043a6027c62b53f268e7dfce25fb922d3d9e250255c5f35b89d"
LEGACY_TRANSFORM = "resnet18-imagenet1k-v1-rgb-eval-fc-identity-v1"


TRANSFORM_VERSION = LEGACY_TRANSFORM


def extractor_id(version=None):
    version = version or TRANSFORM_VERSION
    import torchvision
    from torchvision.models import ResNet18_Weights

    weights = ResNet18_Weights.IMAGENET1K_V1
    return key(
        torchvision.__version__,
        torch.__version__,
        str(weights),
        repr(weights.transforms()),
        version,
    )


def prepare(
    task,
    cache=None,
    extract=False,
    device="cpu",
    frame=None,
    *,
    full_verify=False,
    repair=None,
    stats=None,
    verified=None,
    prevalidated=False,
):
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
    from image_cache import verify, features_for_rows, allow_migration

    stats = {} if stats is None else stats
    stats.update(features_encoded=0, features_reused=0, features_imported=0)
    if cache:
        identity = legacy_identity = digest(cache)
        stamps = None
    else:
        hashes = (
            verified
            if verified is not None
            else verify(
                images,
                full=full_verify,
                repair=repair,
                stats=None if prevalidated else stats,
                prevalidated=prevalidated,
            )
        )
        version = extractor_id()
        identity = (version, [hashes[f] for f in images], source)
        stamps = [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in images]
        legacy_identity = (extractor_id(LEGACY_DATA_SHA), source)
    # Changes to logging and other unrelated source files must not orphan runs.
    table = df.to_csv(index=False)
    signature = key("tokenizer-v1-64", task, table, identity)
    path = Path("cache") / task / signature
    snapshot = path / "inputs.pt"
    result = load(snapshot)
    old = key(stamps, task, table, LEGACY_DATA_SHA, legacy_identity)
    old_file = path.parent / old / "inputs.pt"
    if result is None and old_file.exists():
        previous = load(old_file)
        if (
            allow_migration(old, signature)
            and (cache or (not full_verify and TRANSFORM_VERSION == LEGACY_TRANSFORM))
            and previous.get("signature") == old
            and previous["df"].equals(df)
            and previous.get("source") == source
        ):
            result = dict(previous, migrated_to=signature)
            stats["legacy_snapshot"] = True
        else:
            import warnings

            warnings.warn(f"Not reusing unverified legacy snapshot {old_file}")
    if result is not None:
        if (
            result.get("task") != task
            or result.get("source") != source
            or not result["df"].equals(df)
            or result.get("migrated_to", result.get("signature")) != signature
        ):
            raise ValueError("Saved inputs do not match task, source or row order")
        features = result["v"]
        if features.shape != (len(df), 512) or not torch.isfinite(features).all():
            raise ValueError("Invalid saved features")
        if images:
            features_for_rows(images, hashes, version, None, stats, seed=features)
        else:
            stats["features_reused"] = len(df)
        if not snapshot.exists():
            csv(df, path / "manifest.csv")
            save(snapshot, result)
        return publish(dict(result, reused=True))
    if cache:
        lookup = torch.load(cache, map_location="cpu", weights_only=True)
        features = torch.stack([lookup[i] for i in df.image_id]).float()
        stats["features_reused"] = len(df)
    else:
        features = extract_images(images, hashes, version, extract, device, stats)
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


def make_encoder(device):
    from torchvision.models import resnet18, ResNet18_Weights

    weights = ResNet18_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.requires_grad_(False).eval().to(device)

    @torch.inference_mode()
    def encode_batch(files):
        batch = []
        for p in files:
            with Image.open(p) as im:
                batch.append(transform(im.convert("RGB")))
        return model(torch.stack(batch).to(device)).cpu()

    return encode_batch


def extract_images(images, hashes, version, extract, device, stats):
    from image_cache import features_for_rows

    encoder = None

    def encode_missing(paths):
        nonlocal encoder
        if encoder is None:
            encoder = make_encoder(device)
        return encoder(paths)

    return features_for_rows(
        images, hashes, version, encode_missing if extract else None, stats
    )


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
