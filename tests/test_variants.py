import torch, pytest
from dataclasses import replace
from models import Model


def test_baseline_matches_original():
    from model_variants import Config, Variant

    x = torch.ones(3, 64, dtype=torch.long)
    v = torch.randn(3, 512)
    for name in ["cnn", "fusion", "recurrent", "image"]:
        torch.manual_seed(0)
        old = Model(name, 10, 2).eval()
        torch.manual_seed(0)
        new = Variant(Config(model=name), 10, 2).eval()
        torch.testing.assert_close(old(x, v), new(x, v))


@pytest.mark.parametrize("name", ["cnn", "fusion", "recurrent", "image"])
def test_shapes_gradients_padding(name):
    from model_variants import Config, Variant

    c = Config(
        model=name,
        filters=128,
        pool=True,
        embed_drop=0.2,
        norm=True,
        deep=True,
        project=name in ("fusion", "recurrent"),
    )
    m = Variant(c, 15, 5).eval()
    x = torch.tensor([[2, 1, 0, 0, 0, 0], [4, 6, 7, 9, 2, 3]])
    v = torch.randn(2, 512)
    out = m(x, v)
    assert out.shape == (2, 5)
    torch.testing.assert_close(
        m(torch.nn.functional.pad(x, (0, 20)), v), out, atol=1e-5, rtol=1e-5
    )
    out.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
    assert (
        m.head[0].in_features
        == dict(cnn=192, image=512, fusion=256, recurrent=256)[name]
    )


def test_normalise_and_vocab():
    from model_variants import Config, text_data

    d = dict(
        text=["@abc HELP!! #Town https://a.b", "help once", "held held", "other"],
        split=["train", "train", "dev", "test"],
    )
    import pandas as pd

    x, vocab, audit = text_data(pd.DataFrame(d), Config(clean=True, min_freq=2))
    assert vocab == {"help": 2}
    assert x[0, :6].tolist() == [1, 2, 1, 1, 1, 0]
    assert audit["dev_oov"] == 1 and audit["vocab"] == 1
    assert "test_oov" not in audit


def test_grid():
    from model_variants import experiments

    for task in "AB":
        configs = experiments(task)
        assert configs["T1"].patience is None and configs["T2"].scheduler
        assert configs["M4"].filters == 128
        assert configs["I2"].model == "image"
        assert ("W05" in configs) == (task == "B")
        assert ("M9" in configs) == (task == "A")
