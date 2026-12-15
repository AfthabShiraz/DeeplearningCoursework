import json
from pathlib import Path
import pandas as pd
import torch, pytest
from model_variants import Config
from dataclasses import replace


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame(
        dict(
            split=["train"] * 8 + ["dev"] * 4 + ["test"] * 2,
            tweet_text=["storm", "aid"] * 7,
            image_id=list(map(str, range(14))),
            tweet_id=list(map(str, range(14))),
            label=["not_informative", "informative"] * 7,
        )
    )
    return dict(df=df, task="A", v=torch.randn(14, 512), signature="synthetic")


def test_train_reuse_and_test_isolation(tiny):
    from tuning import run

    tiny["df"].loc[12:, "label"] = "hidden"
    c = Config(epochs=3, patience=None, scheduler=True)
    r = run(tiny, "T", c, 0, "cpu")
    p = Path(r["path"])
    h = pd.read_csv(p / "history.csv")
    assert len(h) == 3 and r["validation"] == h.macro.max()
    assert {
        "train_macro",
        "train_accuracy",
        "accuracy",
        "lr",
        "train_loss",
        "dev_loss",
    } <= set(h)
    assert (p / "config.json").exists() and (p / "loss.png").exists()
    assert len(list(Path("logs").glob("*.json"))) >= 1
    assert run(tiny, "T", c, 0, "cpu")["attempt"] == r["attempt"]
    assert run(tiny, "T", replace(c, lr=0.002), 0, "cpu")["path"] != str(p)
    assert not list(Path(".").rglob("test.csv"))
    assert not list(Path("checkpoints").glob("*"))
    assert r["processed"] == 24
    assert r["selected"] == h.macro.idxmax() + 1


def test_audit_and_patience(tiny):
    from tuning import audit, simulate, weights

    result = audit(tiny)
    assert result["overlap"]["train_dev"] == 0
    assert result["counts"]["train"] == 8
    assert simulate([0.5, 0.6, 0.55, 0.54, 0.51, 0.7], 3) == (5, 2)
    assert simulate([0.5, 0.6, 0.55, 0.54, 0.51, 0.7], 5) == (6, 6)
    assert weights(torch.tensor([0, 1, 1, 1, 1]), 2, 0.5).tolist() == [1, 0.5]
    assert weights(torch.tensor([0, 1]), 2, 0) is None


def test_cnn_offline(tiny):
    from tuning import run

    tiny.pop("v")
    c = Config(model="cnn", epochs=1)
    assert run(tiny, "TXT", c, 0, "cpu")["processed"] == 8
    with pytest.raises(ValueError):
        run(tiny, "T", Config(epochs=1), 0, "cpu")


def test_shortlist_three_seeds_and_controlled_pairs():
    from tuning_analysis import choose, final_configs
    from dataclasses import asdict

    opts = [Config(), Config(project=True, filters=128)]
    rows = [
        dict(name=str(i), seed=s, validation=score, config=asdict(opts[i]))
        for i, scores in enumerate([[0.9, 0.4, 0.5], [0.8, 0.7, 0.75]])
        for s, score in enumerate(scores)
    ]
    assert choose(rows) == opts[1]
    with pytest.raises(ValueError):
        choose(rows[:-1])
    for task in "AB":
        final = final_configs(
            task, opts[1], Config(model="image"), Config(model="cnn"), alpha=0.5
        )
        if task == "A":
            assert replace(final["recurrent"], model="fusion") == final["fusion"]
        else:
            assert replace(final["weighted"], alpha=0) == final["fusion"]


def test_final_locked(tiny):
    from tuning_analysis import freeze, evaluate, final_configs
    from tuning import run

    c = Config(epochs=1)
    choices = final_configs("A", c, replace(c, model="image"), replace(c, model="cnn"))
    trials = {
        m: [
            run(tiny, "Final" + m, cfg, seed, "cpu", reported=True) for seed in range(3)
        ]
        for m, cfg in choices.items()
    }
    with pytest.raises(ValueError):
        freeze(tiny, dict(trials, cnn=trials["cnn"][:2]), "cpu")
    lock = freeze(tiny, trials, "cpu")
    assert not list(Path(".").rglob("complete.csv"))
    result = evaluate(tiny, lock, "cpu")
    assert len(pd.read_csv(result / "runs.csv")) == 13
    assert len(pd.read_csv(result / "fusion/0/complete.csv")) == 2
    assert evaluate(tiny, lock, "cpu") == result
    with pytest.raises(ValueError):
        evaluate(dict(tiny, signature="other"), lock, "cpu")


def test_screen(tiny):
    from tuning_analysis import screen, summary

    results = screen(tiny, {"T": Config(epochs=1)}, [0], "cpu")
    assert results[0]["name"] == "T"
    assert summary(results).iloc[0]["epochs"] == 1
    assert Path("tuning_results/A/comparison.csv").exists()


def test_cnn_uses_same_trial_when_switching_to_paired_inputs(tiny):
    from tuning_analysis import screen
    from storage import key

    standalone = dict(tiny, signature=key("A", tiny["df"].to_csv(index=False)))
    standalone.pop("v")
    configs = {"TXT": Config(model="cnn", epochs=1)}
    assert (
        screen(standalone, configs, [0], "cpu")[0]["id"]
        == screen(tiny, configs, [0], "cpu")[0]["id"]
    )


def test_shortlist_rejects_different_configs(tiny):
    from tuning_analysis import choose
    from dataclasses import asdict

    rows = [
        dict(
            name="one",
            config=asdict(Config(filters=128 if s else 64)),
            seed=s,
            validation=0.5,
        )
        for s in range(3)
    ]
    with pytest.raises(ValueError):
        choose(rows)


def test_validation_summary_never_mixes_policies(tiny):
    from tuning_analysis import summary
    from dataclasses import asdict

    def row(name, v, config):
        return dict(
            attempt="a",
            name=name,
            validation=v,
            task="A",
            seed=0,
            config=asdict(config),
        )

    rows = [
        row("M0", 0.6, Config()),
        row("M0", 0.5, Config(scheduler=True)),
        row("M3", 0.8, Config(embed_drop=0.2)),
    ]
    assert summary(rows).iloc[-1].delta == pytest.approx(0.2)


def test_matching_reference_and_alias(tiny):
    from tuning_analysis import screen

    c = Config(epochs=1)
    screen(tiny, {"T1": c}, [0], "cpu")
    screen(tiny, {"M0": c, "M3": replace(c, embed_drop=0.2)}, [0], "cpu")
    screen(dict(tiny, signature="different"), {"M6": replace(c, norm=True)}, [0], "cpu")
    df = pd.read_csv("tuning_results/A/comparison.csv").set_index("name")
    assert pd.notna(df.loc["M3", "delta"])
    assert pd.isna(df.loc["M6", "delta"])
    assert df.loc["T1", "attempt"] == df.loc["M0", "attempt"]
    assert df.loc["M0", "text_feature_epoch"] == 1
