import json, zipfile, itertools
from pathlib import Path
import pytest, torch, pandas as pd
from data import LABELS
from models import Model


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_hf_splits(local):
    from hf_data import parse, MAPPING

    names = LABELS["B"] + list(MAPPING)
    raw = [
        dict(
            tweet_id=500000000000000001 + i,
            image_id=str(i),
            image_path=f"data_image/{i}.jpg",
            tweet_text="ok",
            label=v,
        )
        for i, v in enumerate(names)
    ]
    d = parse("B", {"train": raw})
    assert (
        len(d) == 8 and d.label.nunique() == 5 and d.tweet_id[0] == "500000000000000001"
    )
    assert d.label.value_counts()["affected_individuals"] == 3
    with pytest.raises(ValueError):
        parse("B", {"train": raw, "test": raw})
    with pytest.raises(ValueError):
        parse("B", {"train": [dict(raw[0], label="unknown")]})
    with pytest.raises(ValueError):
        parse("B", {"train": [{}]})
    a = parse("A", {"train": [dict(raw[0], label="informative")]})
    assert a.label[0] == "informative"


def test_hf_counts():
    from hf_data import EXPECTED

    for task in "AB":
        assert [sum(v) for v in EXPECTED[task]] == [13608, 2237, 2237]
    assert EXPECTED["B"][2][0] == 132


def test_sample_limit(local, monkeypatch):
    import hf_data as h
    from PIL import Image

    calls = []

    def fake(name, out):
        calls.append(name)
        out.parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (3, 3)).save(out)

    monkeypatch.setattr(h, "remote_image", fake)
    assert len(h.sample(True)) == 6
    assert len(calls) == 6 and not Path("data").exists()
    h.sample(False)
    assert len(calls) == 6


def test_sample_isolation():
    from workflow import execute

    with pytest.raises(ValueError, match="sample"):
        execute({"sample": True}, "A", {})


def test_c1_controls():
    from experiments import GRID

    assert set(GRID["C"]) == {"flags", "drop", "no_flags"}
    for name in GRID["C"]:
        m = Model(name, 4, 2).eval()
        assert m.head[0].in_features == 706
        x = torch.ones(1, 64, dtype=torch.long)
        with torch.no_grad():
            z = m(x, torch.ones(1, 512), torch.tensor([[1.0, 0.0]]))
            assert torch.equal(z, m(x, torch.zeros(1, 512), torch.tensor([[1.0, 0.0]])))


def test_usage_log():
    from usage import Average

    avg = Average()
    avg.add(0.5, 20)
    avg.add(1.5, 60)
    assert avg.fraction == 0.5 and Average().fraction is None


def test_preflight(local):
    from usage import preflight

    assert "free_gb" in preflight()
    assert not list(local.iterdir())


def test_portable(local):
    from handoff import portable, restore
    from runner import predict

    m = Model("fusion", 4, 2).eval()
    d = fixture()
    portable(
        "A",
        "fusion",
        1,
        d,
        dict(weights=m.state_dict(), selected=3, best=0.8),
        Path("portable.pt"),
    )
    m2, spec = restore("portable.pt")
    ids = torch.tensor([0, 1])
    assert torch.equal(
        predict(m, d, ids, "complete", "cpu"), predict(m2, d, ids, "complete", "cpu")
    )


def fixture():
    df = pd.DataFrame(
        dict(
            tweet_id=["001", "002", "003", "004"],
            image_id=list("abcd"),
            split=["train", "train", "dev", "test"],
            label=LABELS["A"] * 2,
            tweet_text=["aa", "bb", "aa", "aa"],
        )
    )
    return dict(
        df=df,
        x=torch.full((4, 64), 2, dtype=torch.long),
        y=torch.tensor([0, 1, 0, 1]),
        v=torch.ones(4, 512),
        vocab={"aa": 2, "bb": 3},
        signature="sampletest",
        task="A",
    )


def test_single_model(local):
    from handoff import portable, single

    d = fixture()
    portable(
        "A",
        "cnn",
        1,
        d,
        dict(weights=Model("cnn", 4, 2).state_dict(), selected=1, best=0.9),
        Path("model.pt"),
    )
    assert "macro" in single("model.pt", d)
    with pytest.raises(ValueError):
        single("model.pt", d, "test")
    with pytest.raises(ValueError):
        single("model.pt", dict(d, task="B"))


def test_import(local):
    from handoff import receive

    with zipfile.ZipFile("bad.zip", "w") as z:
        z.writestr("../bad", "oops")
    with pytest.raises(ValueError):
        receive("bad.zip")


def test_export_rebuild(local, monkeypatch):
    from handoff import export_bundle, receive, rebuild, restore
    from experiments import plan
    from runner import version_for
    from storage import save
    from workflow import execute
    from tracking import track

    d = fixture()
    from data import preprocessing, pair_key

    d["source"] = "fixture"
    ds = Path("results/A/dataset")
    ds.mkdir(parents=True)
    ident = dict(pairs=pair_key(d), source=d["source"], preprocessing=preprocessing(d))
    (ds / "identity.json").write_text(json.dumps(ident))
    cfg = dict(device="cpu", watts=50, intensity=120)
    for p, m, s in plan("A"):
        folder = Path("checkpoints") / p / m / str(s) / version_for(d, "cpu")
        save(
            folder / "best.pt",
            dict(
                done=True,
                identity=[p, m, s, d["signature"], folder.name],
                weights=Model(m, 4, 2).state_dict(),
                selected=1,
                best=0.5,
                params=10,
                seconds=1,
                history=[],
                cls=0,
                vocab=d["vocab"],
                **ident,
            ),
        )
    original = execute(d, "A", cfg, final=True)
    with pytest.raises(ValueError):
        with track("development", cfg, kind="debug") as row:
            raise ValueError("fixture")
    expected = pd.read_csv(Path(original.attrs["root"]) / "runs.csv")
    (ds / "identity.json").write_text('{"pairs":"later"}')
    archive = export_bundle("A").resolve()
    recipient = local / "recipient"
    recipient.mkdir()
    monkeypatch.chdir(recipient)
    root = receive(archive)
    assert receive(archive) == root
    assert len(list((root / "logs").glob("*.json"))) == 15
    assert not list(root.rglob("*.jpg"))
    assert list((root / "models").rglob("*.pt"))
    assert json.loads((root / "reports/A/dataset/identity.json").read_text()) == ident
    assert restore(root / "models/A.pt")[1]["preprocessing"] == preprocessing(d)
    monkeypatch.setattr(
        Model, "forward", lambda *a: pytest.fail("unexpected inference")
    )
    outputs = rebuild(root)
    assert outputs["impact"]["ok"]
    assert (Path(outputs["A"]) / "performance.png").exists()
    rebuilt = pd.read_csv(Path(outputs["A"]) / "runs.csv")
    assert len(rebuilt) == 13
    assert rebuilt.macro.tolist() == expected.macro.tolist()
    assert not Path("logs").exists()


def test_monitor_cleanup(local, monkeypatch):
    import usage
    from tracking import track

    closed = []
    monkeypatch.setattr(
        usage, "gpu_counter", lambda d: (lambda: 50, lambda: closed.append(1))
    )
    with pytest.raises(KeyboardInterrupt):
        with track("development", {}) as row:
            raise KeyboardInterrupt
    assert closed and row["gpu_utilisation"] == 0.5 and row["ended"] >= row["started"]


def test_full_mocked(local, monkeypatch):
    import hf_data as h
    from workflow import inputs

    monkeypatch.setitem(h.EXPECTED, "A", [(1, 1)] * 3)

    def mock(url, timeout):
        assert url.startswith(h.HF + "informative/") and url.endswith(".json")
        split = url.split("/")[-1][:-5]

        class Response:
            content = json.dumps(
                [
                    dict(
                        tweet_id=i,
                        image_id=f"{split}{i}",
                        image_path=f"data_image/{split}{i}.jpg",
                        tweet_text=split,
                        label=v,
                    )
                    for i, v in enumerate(LABELS["A"])
                ]
            ).encode()

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(h.requests, "get", mock)
    cache = {f"{s}{i}": torch.zeros(512) for s in h.SPLITS for i in range(2)}
    torch.save(cache, "cache.pt")
    d = inputs("A", dict(device="cpu"), True, False, "cache.pt")
    assert len(d["df"]) == 6 and set(d["vocab"]) == {"train"}
    assert Path("results/A/dataset/counts.csv").exists()


def test_bad_spec(local):
    from handoff import portable, restore

    path = Path("a.pt")
    portable(
        "A",
        "cnn",
        0,
        fixture(),
        dict(weights=Model("cnn", 4, 2).state_dict(), selected=1, best=0.9),
        path,
    )
    payload = torch.load(path, weights_only=True)
    payload["preprocessing"]["tokens"] = 120
    torch.save(payload, path)
    with pytest.raises(ValueError):
        restore(path)


def test_bad_checksum(local):
    from handoff import receive

    with zipfile.ZipFile("corrupt.zip", "w") as z:
        z.writestr(
            "manifest.json",
            json.dumps(
                dict(
                    schema=1,
                    members={"logs/a.json": "0" * 64},
                    missing=[],
                    parts={},
                    code="a",
                )
            ),
        )
        z.writestr("logs/a.json", '{"id":"a"}')
    with pytest.raises(ValueError):
        receive("corrupt.zip")
    assert not list(Path("imports").iterdir())


def test_stale_input_manifest(local):
    from handoff import export_bundle
    from storage import save

    folder = Path("checkpoints/A/cnn/0/one")
    save(
        folder / "best.pt",
        dict(
            done=True,
            identity=["A", "cnn", 0, "sig", "one"],
            weights=Model("cnn", 4, 2).state_dict(),
            vocab=fixture()["vocab"],
            source="x",
            pairs="old",
            selected=2,
            history=[],
            best=0.4,
        ),
    )
    path = Path("results/A/dataset")
    path.mkdir(parents=True)
    (path / "identity.json").write_text('{"pairs":"new"}')
    with pytest.raises(ValueError):
        export_bundle("A")


def test_wrong_features(local):
    from handoff import single, portable

    d = fixture()
    p = Path("fusion.pt")
    portable(
        "A",
        "fusion",
        0,
        d,
        dict(weights=Model("fusion", 4, 2).state_dict(), selected=1, best=0.4),
        p,
    )
    with pytest.raises(ValueError):
        single(p, dict(d, v=torch.zeros(4, 512)))


def test_export_source():
    from handoff import clean

    assert clean("https://example.org/energy") == "https://example.org/energy"
    assert clean("/Users/someone/data") == "[redacted]"


def test_wrong_part(local):
    from handoff import single, portable

    d = fixture()
    p = Path("fusion.pt")
    portable(
        "A",
        "fusion",
        0,
        d,
        dict(weights=Model("fusion", 4, 2).state_dict(), selected=1, best=0.4),
        p,
    )
    with pytest.raises(ValueError):
        single(p, d, part="C")
