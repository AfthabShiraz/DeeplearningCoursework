import json, itertools
from pathlib import Path
import pandas as pd, torch, pytest


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_device_rng(monkeypatch):
    from tracking import resolve

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    for a, b in [
        ("cuda", "cuda:1"),
        ("cuda:0", "cuda:0"),
        ("cuda:1", "cuda:1"),
        ("cpu", "cpu"),
        ("mps", "mps"),
    ]:
        assert resolve(a) == b


def test_runner_restart(local, monkeypatch):
    import runner
    from storage import save

    d = dict(
        task="A",
        signature="test",
        df=pd.DataFrame(dict(split=["train", "train", "dev", "test"])),
        y=torch.tensor([0, 1, 0, 1]),
    )

    def fake(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "fit", fake)
    with pytest.raises(KeyboardInterrupt):
        runner.run(d, "A", "cnn", 0, dict(device="cpu"))
    assert not list(local.rglob("best.pt"))
    row = json.loads(next(Path("logs").glob("*.json")).read_text())
    assert row["status"] == "interrupted"
    with pytest.raises(RuntimeError):
        runner.run(d, "A", "cnn", 0, dict(device="cpu"))

    def done(*args):
        return dict(
            best=0.75, epoch=1, selected=1, params=10, history=[], weights={}, seconds=1
        )

    monkeypatch.setattr(runner, "fit", done)
    assert runner.run(d, "A", "cnn", 0, dict(device="cpu", retry=True)) == 0.75
    monkeypatch.setattr(runner, "fit", fake)
    assert runner.run(d, "A", "cnn", 0, dict(device="cpu")) == 0.75
    assert len(list(Path("logs").glob("*.json"))) == 2


def test_fusion_outcomes():
    from evaluate import compare

    triples = list(itertools.product([0, 1], repeat=3))

    def frame(i):
        return pd.DataFrame(
            dict(
                tweet_id=["001"] * 8,
                image_id=list(map(str, range(8))),
                truth=0,
                prediction=[t[i] for t in triples],
            )
        )

    r = compare(frame(0), frame(1).iloc[::-1], frame(2))
    assert r.outcome.nunique() == 8 and r.iloc[3].outcome == "beats both"
    with pytest.raises(ValueError):
        compare(frame(0), frame(1)[:-1], frame(2))


def test_waste_ratio():
    from impact import waste

    df = pd.DataFrame(
        dict(
            id=list("abc"),
            activity=["training", "training", "preparation"],
            kind=["final", "failed", "exploratory"],
            reported=True,
            kwh=[8, 2, 10],
        )
    )
    assert waste(df) == (2, 10, 0.2)
    df.loc[2, "kind"] = "failed"
    assert waste(df) == (12, 10, 1.2)
    assert waste(df.tail(1))[-1] is None


def test_current_report(local, monkeypatch):
    from settings import ENERGY

    monkeypatch.setitem(ENERGY, "watts", 100)
    monkeypatch.setitem(ENERGY, "intensity", 200)
    import impact

    assert impact.impact()["charts"] == []
    Path("logs").mkdir()
    Path("logs/a.json").write_text(
        json.dumps(
            dict(
                id="a",
                stage="training",
                part="A",
                activity="training",
                kind="final",
                kwh=1,
                kg=0.1,
                seconds=20,
            )
        )
    )
    assert impact.impact()["charts"]
    Path("logs/b.json").write_text('{"id":"b"}')
    assert impact.impact()["charts"] == []
    Path("logs/b.json").unlink()
    monkeypatch.setattr(impact, "plot", lambda *a: (_ for _ in ()).throw(IOError()))
    with pytest.raises(IOError):
        impact.impact()
    assert len(list(Path("results/environment").rglob("manifest.json"))) == 1


def test_attempt_log(local):
    from tracking import track

    with pytest.raises(ValueError):
        with track(
            "development",
            {},
            activity="preparation",
            kind="exploratory",
            reason="recheck",
        ) as r:
            raise ValueError()
    assert (
        r["reason"] == "recheck"
        and r["status"] == "failed"
        and r["purpose"] == "exploratory"
    )


def test_input_integrity(local):
    from downloads import checked_image

    p = Path("fake.jpg")
    p.write_bytes(b"not an image")
    assert not checked_image(p)


def test_image_repair(local, monkeypatch):
    import downloads
    from PIL import Image

    # The simulated archive holds two tiny images. Keep this fixture independent
    # of available host storage without changing the real download guard.
    from types import SimpleNamespace

    monkeypatch.setattr(
        downloads.shutil, "disk_usage", lambda path: SimpleNamespace(free=6_000_000_000)
    )
    names = {"data_image/event/1.jpg", "data_image/event/2.jpg"}
    monkeypatch.setattr(downloads, "ensure_splits", lambda *args: names)
    calls = []

    def mocked_download(name, out):
        calls.append(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (2, 2)).save(out)

    monkeypatch.setattr(downloads, "remote_image", mocked_download)
    monkeypatch.setattr(
        downloads,
        "fetch",
        lambda p: (_ for _ in ()).throw(downloads.requests.ConnectionError()),
    )
    downloads.prepare_downloads(allow_download=True)
    assert len(calls) == 2
    (local / "data/raw/data_image/event/1.jpg").write_text("invalid")
    downloads.prepare_downloads(allow_download=True)
    assert len(calls) == 3
    downloads.prepare_downloads()
    assert len(calls) == 3


def test_transform_version(monkeypatch):
    import data, torchvision

    first = data.extractor_id()
    monkeypatch.setattr(torchvision, "__version__", "different")
    assert first != data.extractor_id()


def test_missing_audit_files(local, monkeypatch):
    import check_fallback as check

    fetched = []

    def download(url, timeout):
        fetched.append(url)

        class Data:
            content = b"test"

            def raise_for_status(self):
                pass

        return Data()

    monkeypatch.setattr(check.requests, "get", download)
    check.fetch_annotations(local)
    check.fetch_annotations(local)
    assert len(fetched) == 13 and all(check.HF in url for url in fetched)


def test_changed_version_retry(local, monkeypatch):
    import runner

    d = dict(
        task="A",
        signature="new",
        df=pd.DataFrame(dict(split=["train", "train", "dev", "test"])),
        y=torch.tensor([0, 1, 0, 1]),
    )
    marker = Path("checkpoints/A/cnn/0/old/attempt.json")
    marker.parent.mkdir(parents=True)
    marker.write_text('{"id":"prior"}')
    monkeypatch.setattr(runner, "fit", lambda *a: pytest.fail("implicit restart"))
    with pytest.raises(RuntimeError, match="retry"):
        runner.run(d, "A", "cnn", 0, dict(device="cpu"))
