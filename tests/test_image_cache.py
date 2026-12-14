from pathlib import Path
import os, pytest, torch, pandas as pd
from PIL import Image


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = [Path("other-name.jpg"), Path("42_1.jpg"), Path("43_0.jpg")]
    for i, p in enumerate(paths):
        Image.new("RGB", (3, 3), (i * 40,) * 3).save(p)
    return paths


def test_reordered_pairs(files):
    from image_cache import features_for_rows, verify

    hashes = verify(files)
    calls = []

    def encode(batch):
        calls.extend(batch)
        return (
            torch.tensor([files.index(p) for p in batch])
            .float()[:, None]
            .repeat(1, 512)
        )

    a = features_for_rows(files, hashes, "v1", encode, {})
    order = [files[i] for i in (1, 2, 0)]
    stats = {}
    b = features_for_rows(order, hashes, "v1", None, stats)
    assert torch.equal(a[[1, 2, 0]], b) and stats["features_reused"] == 3
    assert calls == files
    features_for_rows(files, hashes, "v2", encode, {})
    assert calls == files * 2


def test_reopen(files, monkeypatch):
    import image_cache as cache

    checks = []
    check = cache.checked_image

    def count(p):
        checks.append(p)
        return check(p)

    monkeypatch.setattr(cache, "checked_image", count)
    first = cache.verify(files)
    assert first == cache.verify(files) and checks == files
    p = files[0]
    stamp = p.stat()
    Image.new("RGB", (3, 3), (50,) * 3).save(p)
    os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    fresh = cache.verify(files, full=True)
    assert first[p] != fresh[p] and len(checks) == 6
    files[1].write_bytes(b"broken")
    with pytest.raises(ValueError):
        cache.verify(files)
    assert checks[-1] == files[1] and len(checks) == 7
    files[1].unlink()
    with pytest.raises(FileNotFoundError):
        cache.verify(files)


def test_retry(files):
    from image_cache import features_for_rows

    paths = [Path(str(i)) for i in range(65)]
    hashes = {p: str(p) for p in paths}

    def fail(batch):
        if len(batch) == 1:
            raise KeyboardInterrupt()
        return torch.ones(64, 512)

    with pytest.raises(KeyboardInterrupt):
        features_for_rows(paths, hashes, "v1", fail, {})
    stats = {}
    features_for_rows(
        paths, hashes, "v1", lambda batch: torch.ones(len(batch), 512), stats
    )
    assert stats["features_encoded"] == 1 and stats["features_reused"] == 64


def test_task_reuse(files, monkeypatch):
    import data, hf_data

    monkeypatch.setattr(hf_data, "ROOT", Path("."))
    monkeypatch.setattr(data, "extractor_id", lambda *args: "test")
    calls = []

    def fake(device):
        def encode(batch):
            calls.extend(batch)
            return torch.tensor(
                [p.read_bytes()[-8] for p in batch], dtype=torch.float32
            )[:, None].repeat(1, 512)

        return encode

    monkeypatch.setattr(data, "make_encoder", fake)
    df = pd.DataFrame(
        dict(
            image=[str(p) for p in files],
            image_id=["42_0", "42_1", "43_0"],
            tweet_id=["42", "42", "43"],
            tweet_text=["rain", "rain", "flood"],
            label=["informative"] * 3,
            split=["train", "train", "dev"],
        )
    )
    a = data.prepare("A", extract=True, frame=df)
    other = (
        df.iloc[[2, 0, 1]]
        .reset_index(drop=True)
        .assign(label="not_humanitarian", split=["train", "dev", "dev"])
    )
    b = data.prepare("B", frame=other)
    assert calls == files and b["df"].image.tolist() == other.image.tolist()
    assert torch.equal(a["v"][[2, 0, 1]], b["v"]) and set(b["vocab"]) == {"flood"}
    Image.new("RGB", (4, 4), "red").save(files[0])
    with pytest.raises(RuntimeError):
        data.prepare("A", frame=df)
    data.prepare("A", extract=True, frame=df)
    assert calls == files + [files[0]]


def test_repair_validates_before_publish(files, monkeypatch):
    import downloads, image_cache
    from contextlib import nullcontext
    from unittest.mock import Mock

    response = Mock()
    monkeypatch.setattr(
        downloads.requests, "get", lambda *a, **kw: nullcontext(response)
    )

    def repair(p):
        downloads.remote_image("data_image/a.jpg", p)

    target = files[0]
    target.write_bytes(b"old")
    response.iter_content.return_value = [b"broken"]
    with pytest.raises(ValueError):
        image_cache.verify([target], repair=repair)
    assert target.read_bytes() == b"old"
    target.unlink()
    response.iter_content.return_value = [files[1].read_bytes()]
    checks = []
    original = downloads.checked_image

    def check(p):
        checks.append(p)
        return original(p)

    for module in (downloads, image_cache):
        monkeypatch.setattr(module, "checked_image", check)
    stats = {}
    image_cache.verify([target], repair=repair, stats=stats)
    image_cache.verify([target])
    assert len(checks) == 1 and stats["images_repaired"] == 1
    assert target.read_bytes() == files[1].read_bytes()


def test_corrupt_vector(files):
    import image_cache as c

    hashes = c.verify(files)
    c.features_for_rows(
        files, hashes, "v1", lambda batch: torch.ones(len(batch), 512), {}
    )
    with c.database() as db, db:
        db.execute(
            "UPDATE features SET vector=? WHERE sha=?", (bytes(2048), hashes[files[0]])
        )
    with pytest.raises(RuntimeError):
        c.features_for_rows(files, hashes, "v1", None, {})
    stats = {}
    c.features_for_rows(
        files, hashes, "v1", lambda batch: torch.ones(len(batch), 512), stats
    )
    assert stats["features_encoded"] == 1


def test_wrong_snapshot(files, monkeypatch):
    import data, hf_data
    from storage import save

    monkeypatch.setattr(hf_data, "ROOT", Path("."))
    monkeypatch.setattr(
        data, "make_encoder", lambda d: lambda batch: torch.ones(len(batch), 512)
    )
    frame = pd.DataFrame(
        dict(
            image=list(map(str, files)),
            tweet_id=["1", "2", "3"],
            image_id=["1", "2", "3"],
            tweet_text=["help"] * 3,
            label=["informative"] * 3,
            split=["train", "dev", "test"],
        )
    )
    a = data.prepare("A", frame=frame, extract=True)
    save(Path("cache/A") / a["signature"] / "inputs.pt", dict(a, df=a["df"].iloc[::-1]))
    with pytest.raises(ValueError, match="row order"):
        data.prepare("A", frame=frame)


def test_legacy_seed(files, monkeypatch):
    import data, hf_data
    from storage import key, save

    monkeypatch.setattr(hf_data, "ROOT", Path("."))
    frame = pd.DataFrame(
        dict(
            image=list(map(str, files)),
            tweet_id=["1", "2", "3"],
            image_id=["1", "2", "3"],
            tweet_text=["help"] * 3,
            label=["informative"] * 3,
            split=["train", "dev", "test"],
        )
    )
    frame["original_label"] = frame.label
    source = "QCRI/CrisisMMD@" + hf_data.REVISION
    stamps = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    old = key(
        stamps,
        "A",
        frame.to_csv(index=False),
        data.LEGACY_DATA_SHA,
        (data.extractor_id(data.LEGACY_DATA_SHA), source),
    )
    vectors = torch.arange(3).float()[:, None].repeat(1, 512)
    save(
        Path("cache/A") / old / "inputs.pt",
        dict(
            signature=old,
            source=source,
            task="A",
            df=frame,
            v=vectors,
            image_method="ResNet18 IMAGENET1K_V1 prescribed transforms",
            vocab={},
        ),
    )
    stats = {}
    result = data.prepare("A", frame=frame, stats=stats)
    assert result["signature"] == old and stats["features_imported"] == 3
    assert data.prepare("A", frame=frame)["signature"] == old
    other = (
        frame.iloc[::-1]
        .reset_index(drop=True)
        .assign(label="not_humanitarian", original_label="not_humanitarian")
    )
    assert torch.equal(data.prepare("B", frame=other)["v"], vectors.flip(0))
