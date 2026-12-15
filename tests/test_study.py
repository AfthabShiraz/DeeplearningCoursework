import json
from dataclasses import replace, asdict
import pytest
from model_variants import Config, experiments


def trial(name, c, val):
    return dict(name=name, config=asdict(c), validation=val, seed=0)


def test_plan():
    from study import candidates, combined

    g = candidates("B", Config())
    assert g["training"]["T2"].scheduler
    assert g["imbalance"]["W075"].alpha == 0.75
    assert g["image"]["I2"].deep
    assert all(c.model == "fusion" for c in g["fusion"].values())
    assert not candidates("A", Config())["imbalance"]
    base = Config()
    rows = [
        trial("M0", base, 0.5),
        trial("M3", replace(base, embed_drop=0.2), 0.57),
        trial("M4", replace(base, filters=128), 0.49),
        trial("H2", replace(base, lr=0.0005), 0.61),
        trial("LR3", replace(base, lr=0.0003), 0.51),
    ]
    assert combined(rows) == replace(base, embed_drop=0.2, lr=0.0005)


def test_diagnostic_policy():
    from study import policy

    a = {
        "name": "T1",
        "validation": 0.75,
        "selected": 8,
        "patience": {"3": [5, 2], "5": [12, 7], "7": [15, 8]},
    }
    b = dict(a, name="T2", validation=0.73)
    assert policy([a, b]) == Config(patience=7)
    assert policy([a, dict(b, validation=0.78)]) == Config(patience=7, scheduler=True)
    with pytest.raises(ValueError):
        policy([a])


def test_notebook():
    import nbformat

    n = nbformat.read("CrisisMMD_Experiments.ipynb", 4)
    nbformat.validate(n)
    for cell in n.cells:
        if cell.cell_type == "code":
            compile(cell.source, "test", "exec")
    assert "RUN_FINAL_EVALUATION = False" in str(n)


def test_controlled_recurrent_comparison():
    from tuning_analysis import final_configs

    c = Config(pool=False, norm=True, filters=128, deep=True)
    a = final_configs(
        "A", c, Config(model="image"), Config(model="cnn"), recurrent_pool=True
    )
    assert a["recurrent"] == replace(c, model="recurrent", pool=True)


def test_wrong_phase_is_rejected_before_acquisition(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from study import execute_study

    with pytest.raises(ValueError, match="separate"):
        execute_study("A", ["train", "evaluate"])


def test_standalone_text_grid():
    from study import text_grid

    configs = text_grid(Config())
    assert list(configs) == ["TXT", "Clean", "Freq", "Drop", "Wide", "Pool"]
    assert configs["Freq"] == Config(model="cnn", min_freq=2)


def test_equal_scored_model_does_not_become_experiment_twice(tmp_path, monkeypatch):
    from tuning_analysis import screen
    import pandas as pd, torch

    monkeypatch.chdir(tmp_path)
    d = dict(
        task="A",
        signature="test",
        v=torch.randn(6, 512),
        df=pd.DataFrame(
            dict(
                split=["train"] * 4 + ["dev"] * 2,
                tweet_text=["help", "fire"] * 3,
                label=["informative", "not_informative"] * 3,
            )
        ),
    )
    a = screen(d, {"M0": Config(epochs=1)}, [0], "cpu")
    b = screen(d, {"Finalfusion": Config(epochs=1)}, [0], "cpu")
    assert a[0]["attempt"] == b[0]["attempt"]


def test_keep_higher_scoring_incompatible_changes():
    from study import combined

    c = Config()
    rows = [
        trial("M0", c, 0.5),
        trial("M6", replace(c, norm=True), 0.65),
        trial("M7", replace(c, project=True), 0.55),
        trial("M8", replace(c, deep=True), 0.59),
        trial("H3", replace(c, dropout=0.5), 0.61),
    ]
    assert combined(rows) == replace(c, norm=True, dropout=0.5)


def test_reject_previous_lock(tmp_path):
    from study import active_lock
    from tuning import write

    plan = tmp_path / "shortlist.json"
    write(plan, dict(models={"cnn": 1}))
    write(tmp_path / "current.json", dict(plan_sha="outdated", lock="fake"))
    with pytest.raises(ValueError, match="shortlist"):
        active_lock(tmp_path)


@pytest.mark.filterwarnings("error::FutureWarning")
def test_unlimited_patience_summary():
    from tuning_analysis import summary

    rows = [dict(trial("M0", Config(patience=None), 0.75), task="A", attempt="x")]
    assert summary(rows).delta.tolist() == [0.0]


def test_notebook_ready_for_local_cache():
    import nbformat

    n = nbformat.read("CrisisMMD_Experiments.ipynb", 4)
    assert any(
        "cache/hf-features.pt" in c.source and "CACHE =" in c.source for c in n.cells
    )
