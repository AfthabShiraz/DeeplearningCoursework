"""Validation comparisons and a separate, configuration-locked final evaluation."""

from collections import defaultdict
from dataclasses import replace, asdict
import json, shutil
from pathlib import Path
import pandas as pd
import torch
from data import LABELS
from evaluate import scores, median, report
from model_variants import Config, Variant, words
from storage import key, digest, load, csv
from tracking import track, resolve
from settings import ENERGY
from tuning import OUT, run, version, write, predict


def summary(rows):
    values = []
    for row in rows:
        log = Path("logs") / (row["attempt"] + ".json")
        activity = json.loads(log.read_text()) if log.exists() else {}
        values.append(
            {
                **{
                    k: v
                    for k, v in row.items()
                    if k not in ("audit", "config", "patience")
                },
                **{"arg_" + k: v for k, v in row["config"].items()},
                "text_feature_epoch": (
                    row.get("epochs")
                    if "text_features" in row.get("audit", {})
                    else None
                ),
                "kwh": activity.get("kwh"),
                "kg": activity.get("kg"),
                "activity_seconds": activity.get("seconds"),
            }
        )
    df = pd.DataFrame(values)
    if not df.empty:
        cols = ["task", "seed", "arg_patience", "arg_scheduler", "arg_epochs"]
        df["arg_patience"] = pd.to_numeric(df["arg_patience"])
        reference = df[df.name == "M0"].drop_duplicates(cols, keep=False)
        base = (
            reference.fillna({"arg_patience": 0}).set_index(cols).validation.to_dict()
        )
        df["delta"] = df.validation - [
            base.get(
                (r.task, r.seed, r.arg_patience, r.arg_scheduler, r.arg_epochs),
                float("nan"),
            )
            for r in df.fillna({"arg_patience": 0}).itertuples()
        ]
        if "reference_id" in df:
            refs = {r.id: r.validation for r in df.itertuples() if r.name == "M0"}
            df["delta"] = df.validation - df.reference_id.map(refs)
    return df


def training_inputs(d, c):
    if c.model != "cnn":
        return d
    return dict(
        task=d["task"],
        df=d["df"],
        signature=key(d["task"], d["df"].to_csv(index=False)),
    )


def screen(d, configs, seeds, device, *, reported=False):
    root = OUT / d["task"]
    rows = []
    index = root / "aliases.json"
    aliases = json.loads(index.read_text()) if index.exists() else {}
    for name, c in configs.items():
        data = training_inputs(d, c)
        for seed in seeds:
            uid = version(data, c, seed, resolve(device))
            previous = next(root.glob(f"*/{seed}/{uid}/metrics.json"), None)
            label = previous.parents[2].name if previous else name
            row = run(data, label, c, seed, device, reported=reported)
            ref = Config(patience=c.patience, epochs=c.epochs, scheduler=c.scheduler)
            reference = version(d, ref, seed, resolve(device))
            aliases.setdefault(uid, {})[name] = reference
            rows.append(dict(row, name=name))
    with track(
        "artefacts",
        ENERGY,
        kind="exploratory",
        reported=reported,
        part=d["task"],
        reason="validation comparison",
    ):
        write(index, aliases)
        all_rows = []
        for f in root.glob("*/*/*/metrics.json"):
            result = json.loads(f.read_text())
            labels = {result["name"]: None, **aliases.get(result["id"], {})}
            for title, reference in labels.items():
                all_rows.append(dict(result, name=title, reference_id=reference))
        csv(summary(all_rows), root / "comparison.csv")
    return rows


def choose(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)
    if not groups:
        raise ValueError("Empty shortlist")
    for g in groups.values():
        if sorted(r["seed"] for r in g) != [0, 1, 2] or any(
            r["config"] != g[0]["config"] for r in g
        ):
            raise ValueError("Require three matched seeds per candidate")
    winner = max(groups.values(), key=lambda g: sum(r["validation"] for r in g))
    return Config(**winner[0]["config"])


def final_configs(task, fusion, image, cnn, *, alpha=1.0, recurrent_pool=None):
    cfg = {
        "fusion": replace(fusion, model="fusion", alpha=0.0),
        "image": image,
        "cnn": cnn,
    }
    if task == "A":
        cfg["recurrent"] = replace(
            cfg["fusion"],
            model="recurrent",
            pool=fusion.pool if recurrent_pool is None else recurrent_pool,
        )
    elif task == "B" and alpha > 0:
        cfg["weighted"] = replace(cfg["fusion"], alpha=alpha)
    else:
        raise ValueError(task)
    return cfg


def verify_trials(d, trials, device):
    task = d["task"]
    expected = {"image", "cnn", "fusion", "recurrent" if task == "A" else "weighted"}
    if set(trials) != expected:
        raise ValueError("Incomplete final models")
    configs = {}
    for name, group in trials.items():
        c = choose(group)
        configs[name] = c
        for row in group:
            if (
                row["id"]
                not in {
                    version(data, c, row["seed"], resolve(device))
                    for data in (d, training_inputs(d, c))
                }
                or row["task"] != task
            ):
                raise ValueError("Input or version mismatch")
            p = Path(row["path"])
            if (
                dict(json.loads((p / "metrics.json").read_text()), name=row["name"])
                != row
                or digest(p / "history.csv") != row["history_sha"]
                or digest(row["checkpoint"]) != row["checkpoint_sha"]
            ):
                raise ValueError("Run changed")
    if (
        configs["image"].model != "image"
        or configs["cnn"].model != "cnn"
        or configs
        != final_configs(
            task,
            configs["fusion"],
            configs["image"],
            configs["cnn"],
            recurrent_pool=configs.get("recurrent", Config()).pool,
            alpha=configs.get("weighted", Config(alpha=1.0)).alpha,
        )
    ):
        raise ValueError("Uncontrolled comparison")


def freeze(d, trials, device):
    trials = json.loads(json.dumps(trials))
    verify_trials(d, trials, device)
    selected = {
        name: median({r["seed"]: r["validation"] for r in group})
        for name, group in trials.items()
    }
    payload = dict(
        task=d["task"], trials=trials, selected=selected, signature=d["signature"]
    )
    path = OUT / d["task"] / "locked" / key(payload) / "selected_configurations.json"
    write(path, payload)
    return path


def test_inputs(df, c, vocab):
    sequences = []
    for s in df.tweet_text:
        ids = [vocab.get(w, 1) for w in words(s, c.clean)[:64]] or [1]
        sequences.append(ids + [0] * (64 - len(ids)))
    return torch.tensor(sequences)


def evaluate(d, lock, device):
    lock = Path(lock)
    payload = json.loads(lock.read_text())
    if (
        lock.parent.name != key(payload)
        or d["signature"] != payload["signature"]
        or d["task"] != payload["task"]
    ):
        raise ValueError("Lock does not match inputs")
    trials = payload["trials"]
    verify_trials(d, trials, device)
    root = lock.parent / "final"
    done = root / "manifest.json"
    if done.exists():
        files = json.loads(done.read_text())
        if all(digest(root / p) == h for p, h in files.items()):
            return root
        raise ValueError("Evaluation output modified")
    task = d["task"]
    with track(
        "evaluation",
        dict(ENERGY, device=device),
        part=task,
        task=task,
        kind="final",
        reason="locked A/B evaluation",
    ) as log:
        labels = LABELS[task]
        df = d["df"].reset_index(drop=True)
        frame = df[df.split == "test"].copy()
        y = torch.tensor([labels.index(a) for a in frame.label])
        n = len(labels)
        v = d["v"][frame.index.tolist()].to(device)
        rows = []
        selected = dict(payload["selected"])
        if task == "A":
            trials["majority"] = [
                dict(
                    seed=0,
                    validation=None,
                    params=0,
                    seconds=0,
                    selected=0,
                    id="majority",
                )
            ]
            selected["majority"] = 0
        for name, group in trials.items():
            for r in group:
                folder = root / name / str(r["seed"])
                folder.mkdir(parents=True, exist_ok=True)
                if name == "majority":
                    cls = labels.index(
                        df[df.split == "train"].label.value_counts().idxmax()
                    )
                    probs = torch.nn.functional.one_hot(
                        torch.full_like(y, cls), n
                    ).float()
                else:
                    c = Config(**r["config"])
                    state = load(Path(r["checkpoint"]))
                    if state["id"] != r["id"]:
                        raise ValueError("Wrong weights")
                    model = Variant(c, len(state["vocab"]) + 2, n)
                    model.load_state_dict(state["weights"])
                    x = test_inputs(frame, c, state["vocab"]).to(device)
                    probs = predict(
                        model.to(device), x, v, torch.arange(len(y))
                    ).softmax(1)
                    shutil.copyfile(
                        Path(r["path"]) / "history.csv", folder / "history.csv"
                    )
                pred = probs.argmax(1)
                predictions = frame.copy()
                predictions["truth"] = y.numpy()
                predictions["prediction"] = pred.numpy()
                for j in range(n):
                    predictions[f"p_{j}"] = probs[:, j].numpy()
                dest = folder / "complete.csv"
                csv(predictions, dest)
                log["processed"] += len(y)
                rows.append(
                    dict(
                        part=task,
                        model=name,
                        condition="complete",
                        path=str(folder),
                        version=r["id"],
                        sha256=digest(dest),
                        **{
                            k: r[k]
                            for k in (
                                "seed",
                                "selected",
                                "seconds",
                                "params",
                                "validation",
                            )
                        },
                        **scores(y, pred, n),
                    )
                )
        report(task, rows, selected, root)
        write(
            done,
            {
                p.relative_to(root).as_posix(): digest(p)
                for p in root.rglob("*")
                if p.is_file()
            },
        )
    return root
