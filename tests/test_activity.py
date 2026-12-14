import json
from pathlib import Path
import pytest
import torch
from PIL import Image


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def logs():
    return [json.loads(p.read_text()) for p in Path("logs").glob("*.json")]


def test_activity_boundary(local, monkeypatch):
    import tracking
    import usage

    class Fake:
        def __init__(self, d):
            pass

        def pause(self):
            pass

        def resume(self):
            pass

        def stop(self, row):
            pass

    monkeypatch.setattr(usage, "Monitor", Fake)
    t = [1.0]
    monkeypatch.setattr(tracking.time, "perf_counter", lambda: t[0])
    with tracking.track("development", dict(watts=100, intensity=100)) as row:
        t[0] += 3
        with tracking.excluded_transfer():
            t[0] += 20
        with tracking.track("artefacts", {}) as inside:
            t[0] += 2
            assert inside is row
    assert (
        row["seconds"] == 5
        and row["excluded_transfer_seconds"] == 20
        and len(logs()) == 1
    )
    assert row["kwh"] == pytest.approx(500 / 3600000)


def test_pipeline_activity(local, monkeypatch):
    import hf_data, data, workflow

    monkeypatch.setitem(hf_data.EXPECTED, "A", [(1, 1)] * 3)
    for split in data.SPLITS:
        records = []
        for i, label in enumerate(data.LABELS["A"]):
            name = f"data_image/{split}{i}.jpg"
            file = hf_data.ROOT / name
            file.parent.mkdir(exist_ok=True, parents=True)
            Image.new(
                "RGB", (3, 3), (data.SPLITS.index(split) * 60 + i * 20,) * 3
            ).save(file)
            records.append(
                dict(
                    tweet_id=i,
                    image_id=split + str(i),
                    image_path=name,
                    tweet_text=split,
                    label=label,
                )
            )
        f = hf_data.ROOT / "informative" / (split + ".json")
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(records))
    monkeypatch.setattr(
        data, "make_encoder", lambda d: lambda batch: torch.ones(len(batch), 512)
    )
    cfg = {"device": "cpu"}
    workflow.inputs("A", cfg, extract=True)
    assert sum(r.get("images_verified", 0) for r in logs()) == 6
    assert sum(r.get("features_encoded", 0) for r in logs()) == 6
    old = {r["id"] for r in logs()}
    workflow.inputs("A", cfg)
    new = [r for r in logs() if r["id"] not in old]
    assert sum(r.get("verification_hits", 0) for r in new) == 6
    assert sum(r.get("features_reused", 0) for r in new) == 6
    assert not sum(r.get("features_encoded", 0) for r in new)
    assert all(r["status"] == "completed" for r in new)


def test_report_cutoff(local, monkeypatch):
    from tracking import track
    from impact import impact
    from settings import ENERGY

    monkeypatch.setitem(ENERGY, "watts", 90)
    monkeypatch.setitem(ENERGY, "intensity", 150)
    with track("training", ENERGY):
        pass
    result = impact()
    assert result["ok"]
    first = logs()
    assert len(first) == 2 and result["activity_id"] in {r["id"] for r in first}
    assert impact()["kwh"] == pytest.approx(sum(r["kwh"] for r in first))


def test_debug_opt_in(local, monkeypatch):
    import hf_data

    monkeypatch.setattr(hf_data, "_sample", lambda download: [1] * 6)
    hf_data.sample()
    assert not logs()
    hf_data.sample(record_debug=True)
    assert len(logs()) == 1 and logs()[0]["processed"] == 6
    assert logs()[0]["kind"] == "debug"


def test_failed_transfer(local):
    from tracking import track, excluded_transfer

    with pytest.raises(IOError):
        with track("development", {}) as row:
            with excluded_transfer():
                raise IOError("aborted")
    assert len(logs()) == 1 and logs()[0]["status"] == "failed"
    assert row["excluded_transfer_seconds"] >= 0 and row["seconds"] >= 0
