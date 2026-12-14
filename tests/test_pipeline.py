import pytest, torch, zipfile


def test_resume(tmp_path):
    from storage import save, load

    p = tmp_path / "run"
    assert load(p) is None
    save(p, dict(batch=50))
    save(p, dict(batch=100))
    p.write_bytes(b"bad")
    assert load(p)["batch"] == 50
    assert load(tmp_path / "other") is None


def test_archive(tmp_path):
    from downloads import unpack

    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("../oops", "x")
    with pytest.raises(ValueError):
        unpack(p, tmp_path / "out")


def test_text():
    from data import encode

    assert encode("unknown", {})[:2] == [1, 0]
    assert len(encode("x " * 70, {})) == 64


@pytest.mark.parametrize(
    "name", ["cnn", "lstm", "fusion", "recurrent", "image", "drop", "flags"]
)
def test_model(name):
    from models import Model

    m = Model(name, 10, 5).eval()
    x = torch.tensor([[2, 3, 0, 0, 0]])
    v = torch.zeros(1, 512)
    with torch.no_grad():
        y = m(x, v)
        assert y.shape == (1, 5)
        assert torch.allclose(y, m(torch.nn.functional.pad(x, (0, 3)), v), atol=1e-6)


def test_metrics():
    from evaluate import scores

    assert scores([0], [0], 2)["macro"] == 0.5


def test_energy():
    from tracking import emissions

    assert emissions(1, 200) == 0.2


def test_masks():
    from runner import masks

    assert masks(100, "text50")[:, 0].sum() == 50


def test_median():
    from evaluate import median

    assert median({0: 0.4, 1: 0.8, 2: 0.6}) == 2


def test_scaling():
    from impact import scale

    assert scale(1, 2, 10) == 21


def test_final(tmp_path, monkeypatch):
    import pandas as pd
    import runner
    from workflow import execute
    from impact import impact
    from storage import save
    from experiments import plan
    from models import Model

    monkeypatch.chdir(tmp_path)
    for part in "ABC":
        task = "B" if part == "B" else "A"
        n = 5 if task == "B" else 2
        df = pd.DataFrame(
            dict(
                split=["train"] * n + ["dev"] * n + ["test"] * n,
                image_id=[str(i) for i in range(3 * n)],
                tweet_id=["001"] * 3 * n,
            )
        )
        d = dict(
            df=df,
            task=task,
            vocab={},
            signature="dummy",
            x=torch.ones(3 * n, 64, dtype=torch.long),
            v=torch.zeros(3 * n, 512),
            y=torch.arange(n).repeat(3),
        )
        cfg = dict(device="cpu", intensity=100, watts=30)
        with pytest.raises(RuntimeError):
            execute(d, part, cfg, final=True)
        for p, m, s in plan(part):
            path = (
                tmp_path / "checkpoints" / p / m / str(s) / runner.version_for(d, "cpu")
            )
            save(
                path / "best.pt",
                dict(
                    done=True,
                    identity=[p, m, s, d["signature"], path.name],
                    cls=0,
                    weights=Model(m, 2, n).state_dict(),
                    best=0.5,
                    selected=1,
                    history=[],
                    params=1,
                    seconds=1,
                ),
            )
        execute(d, part, cfg, final=True)
        output = execute(d, part, cfg, final=True)
        assert (tmp_path / output.attrs["root"] / "summary.csv").exists()
    assert impact()["kg"] > 0


def test_offline(tmp_path, monkeypatch):
    import downloads, data
    from workflow import inputs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(data.COUNTS, "A", [2, 2, 2])
    p = tmp_path / "data/downloads" / downloads.FILES["splits"]
    p.parent.mkdir(parents=True)
    cache = {}
    with zipfile.ZipFile(p, "w") as z:
        for s in data.SPLITS:
            rows = ["tweet_id\timage_id\timage\ttweet_text\tlabel"]
            for i, label in enumerate(data.LABELS["A"]):
                code = s + str(i)
                cache[code] = torch.ones(512)
                rows.append(f"00{i}\t{code}\timage.jpg\t{s}\t{label}")
            z.writestr(f"task_informative_text_img_{s}.tsv", "\n".join(rows))
        import data

        monkeypatch.setitem(data.COUNTS, "B", [5, 5, 5])
        for split in data.SPLITS:
            rows = ["tweet_id\timage_id\timage\ttweet_text\tlabel"]
            for i, label in enumerate(data.LABELS["B"]):
                rows.append(f"{i}\t{split}{i}\timage.jpg\ttext\t{label}")
            z.writestr(f"task_humanitarian_text_img_{split}.tsv", "\n".join(rows))
    torch.save(cache, "features.pt")
    cfg = dict(device="cpu", watts=20, intensity=100)
    d = inputs("A", cfg, cache="features.pt", source="tsv")
    assert d["df"].tweet_id[0] == "000" and d["x"][2, 0] == 1
    assert (
        inputs("A", cfg, cache="features.pt", source="tsv")["signature"]
        == d["signature"]
    )
    broken = next((tmp_path / "data/splits").glob("*informative*test*.tsv"))
    broken.write_text("bad")
    assert (
        inputs("A", cfg, cache="features.pt", source="tsv")["signature"]
        == d["signature"]
    )
    assert "tweet_id" in broken.read_text()
    del cache["test1"]
    torch.save(cache, "features.pt")
    with pytest.raises(KeyError):
        inputs("A", cfg, cache="features.pt", source="tsv")


def test_recover_missing_prediction(tmp_path, monkeypatch):
    from runner import run, version_for
    from storage import save
    import pandas as pd

    monkeypatch.chdir(tmp_path)
    d = dict(
        task="A",
        signature="tiny",
        df=pd.DataFrame({"split": ["train", "train", "dev", "test"]}),
        y=torch.tensor([1, 0, 1, 1]),
    )
    p = tmp_path / "checkpoints/A/majority/0" / version_for(d, "cpu")
    save(
        p / "best.pt",
        dict(
            done=True,
            identity=["A", "majority", 0, d["signature"], p.name],
            cls=1,
            history=[],
            best=1,
            params=0,
            seconds=0,
            selected=0,
        ),
    )

    def evaluate():
        return run(d, "A", "majority", 0, dict(device="cpu"), final=True)

    r = evaluate()
    f = tmp_path / r[0]["path"] / "complete.csv"
    f.unlink()
    r2 = evaluate()
    assert (tmp_path / r2[0]["path"] / "complete.csv").exists()
    assert r2[0]["accuracy"] == 1
    from storage import load

    st = load(p / "best.pt")
    st["cls"] = 0
    save(p / "best.pt", st)
    assert evaluate()[0]["accuracy"] == 0


def test_images(tmp_path, monkeypatch):
    from data import image_paths

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "data/raw/event/a.jpg"
    p.parent.mkdir(parents=True)
    p.touch()
    assert image_paths(["event/a.jpg"])[0].resolve() == p
    with pytest.raises(ValueError):
        image_paths(["wrong/a.jpg"])


def test_version_filter():
    import pandas as pd
    from impact import matched

    df = pd.DataFrame(
        dict(model=["cnn", "cnn"], seed=[0, 0], version=["a", "b"], kwh=[1, 10])
    )
    assert matched(df, df.iloc[:1]).kwh.sum() == 1


def test_heartbeat(tmp_path, monkeypatch):
    from tracking import track, heartbeat
    import json

    monkeypatch.chdir(tmp_path)
    with track("training", {}) as row:
        heartbeat(row, 1, 50)
        log = json.loads((tmp_path / "logs" / (row["id"] + ".json")).read_text())
        assert log["batch"] == 50 and log["seconds"] >= 0


def test_resume_download(tmp_path, monkeypatch):
    import downloads

    path = tmp_path / "sample.zip"
    path.with_suffix(".part").write_bytes(b"ab")
    path.with_suffix(".etag").write_text('"old"')

    class R:
        headers = {"ETag": '"old"', "Content-Range": "bytes 2-3/4"}
        status_code = 206

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, n):
            yield b"cd"

    def get(*args, **kwargs):
        assert kwargs["headers"]["Range"] == "bytes=2-"
        return R()

    monkeypatch.setattr(downloads.requests, "get", get)
    downloads.fetch(path)
    assert path.read_bytes() == b"abcd"


def test_uncertainty(tmp_path, monkeypatch):
    from tracking import track

    monkeypatch.chdir(tmp_path)
    with track(
        "development", dict(watts=100, intensity=200, power_low=0.7, power_high=1.3)
    ) as row:
        pass
    assert row["kwh_low"] < row["kwh"] < row["kwh_high"]
