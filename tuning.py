"""Validation-only training. Test evaluation lives in tuning_analysis."""

from dataclasses import asdict
from pathlib import Path
import json, time, shutil
from collections import Counter
import torch
import pandas as pd
from torch.nn import functional as F
from data import LABELS
from model_variants import Variant, text_data
from storage import key, digest, atomic, csv, valid, save, load
from tracking import track, heartbeat, resolve
from evaluate import scores, plot
from settings import ENERGY

OUT = Path("tuning_results")
STATES = Path("tuning_checkpoints")


def write(path, obj):
    atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False)))


def metadata(task):
    from hf_data import read_hf

    with track(
        "development",
        ENERGY,
        part=task,
        task=task,
        activity="preparation",
        kind="exploratory",
        reported=True,
        reason="local text inputs",
    ):
        df = read_hf(task)
        return dict(task=task, df=df, signature=key(task, df.to_csv(index=False)))


def audit(d):
    from model_variants import Config

    task = d["task"]
    with track(
        "development",
        ENERGY,
        part=task,
        task=task,
        kind="exploratory",
        reported=True,
        reason="input audit",
    ):
        df = d["df"].rename(columns={"tweet_text": "text"})
        sets = {s: set(g.image_id) for s, g in df.groupby("split")}
        result = dict(
            counts=df.split.value_counts().to_dict(),
            classes=df[df.split != "test"]
            .groupby("split")
            .label.value_counts()
            .unstack(fill_value=0)
            .to_dict(),
            overlap={
                a + "_" + b: len(sets[a] & sets[b])
                for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
            },
        )
        for field in ["tweet_id", "text", "image"]:
            if field in df:
                result[field + "_overlap"] = {
                    a
                    + "_"
                    + b: len(
                        set(df[df.split == a][field]) & set(df[df.split == b][field])
                    )
                    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
                }
        for c, name in [
            (Config(), "baseline"),
            (Config(clean=True, min_freq=2), "clean_min2"),
        ]:
            result[name] = text_data(df[df.split != "test"], c)[2]
        if "v" in d:
            v = d["v"][torch.tensor(df.split.eq("train").to_numpy())]
            result["image"] = magnitudes(v)
        write(OUT / task / "audit.json", result)
        return result


def magnitudes(v):
    return dict(
        mean=v.mean().item(),
        variance=v.var(unbiased=False).item(),
        mean_norm=v.norm(dim=1).mean().item(),
    )


def simulate(values, patience):
    best = -1
    selected = 0
    for epoch, v in enumerate(values, 1):
        if v > best:
            best, selected = v, epoch
        if patience and epoch - selected >= patience:
            break
    return epoch, selected


def weights(y, n, alpha):
    freq = torch.bincount(y, minlength=n)
    if not freq.min():
        raise ValueError("Absent training class")
    return freq.float().pow(-alpha) if alpha else None


def version(d, c, seed, device):
    files = ["model_variants", "models", "tuning", "data", "evaluate"]
    return key(
        d["task"],
        d["signature"],
        asdict(c),
        seed,
        device,
        torch.__version__,
        [digest(Path(__file__).with_name(s + ".py")) for s in files],
    )


def tensors(d, c, device):
    df = d["df"].reset_index(drop=True)
    frame = df[df.split.isin(["train", "dev"])]
    x, vocab, stats = text_data(frame.rename(columns={"tweet_text": "text"}), c)
    y = torch.tensor([LABELS[d["task"]].index(s) for s in frame.label])
    v = None if c.model == "cnn" else d["v"][frame.index.tolist()].to(device)
    train, dev = [
        torch.tensor(frame.split.eq(s).to_numpy()).nonzero().flatten()
        for s in ("train", "dev")
    ]
    return x.to(device), v, y.to(device), train, dev, vocab, stats


@torch.no_grad()
def predict(model, x, v, indices):
    model.eval()
    return torch.cat(
        [model(x[i], None if v is None else v[i]).cpu() for i in indices.split(64)]
    )


def run(d, name, c, seed, device, *, reported=False):
    task = d["task"]
    if task not in ("A", "B") or d.get("sample") or (c.model != "cnn" and "v" not in d):
        raise ValueError("Require real paired inputs for image and fusion experiments")
    if not name.isalnum():
        raise ValueError(name)
    device = resolve(device)
    uid = version(d, c, seed, device)
    rel = Path(task) / name / str(seed) / uid
    root = OUT / rel
    checkpoint = STATES / rel / "best.pt"
    metrics = root / "metrics.json"
    if metrics.exists() and checkpoint.exists() and valid(checkpoint):
        old = json.loads(metrics.read_text())
        if (
            old["id"] == uid
            and old["history_sha"] == digest(root / "history.csv")
            and old["checkpoint_sha"] == digest(checkpoint)
        ):
            return old
    if shutil.disk_usage(".").free < 512 * 2**20:
        raise OSError("Insufficient free space for training")
    with track(
        "training",
        dict(ENERGY, device=device),
        task=task,
        part=task,
        model=c.model,
        seed=seed,
        batch_size=64,
        kind="exploratory",
        reported=reported,
        reason="validation experiment " + name,
        version=uid,
        fraction=1,
    ) as log:
        write(
            root / "config.json",
            dict(
                config=asdict(c),
                task=task,
                seed=seed,
                device=device,
                signature=d["signature"],
                id=uid,
            ),
        )
        x, v, y, train, dev, vocab, stats = tensors(d, c, device)
        log["examples"] = len(train)
        n = len(LABELS[task])
        torch.manual_seed(seed)
        model = Variant(c, len(vocab) + 2, n).to(device)
        optimizer = (torch.optim.AdamW if c.adamw else torch.optim.Adam)(
            model.parameters(), lr=c.lr
        )
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=1
            )
            if c.scheduler
            else None
        )
        loss = torch.nn.CrossEntropyLoss(
            weight=weights(y[train].cpu(), n, c.alpha), label_smoothing=c.smoothing
        ).to(device)
        history = []
        best = -1
        start = time.perf_counter()
        for epoch in range(1, c.epochs + 1):
            model.train()
            order = train[
                torch.randperm(
                    len(train),
                    generator=torch.Generator().manual_seed(seed * 100 + epoch - 1),
                )
            ]
            losses = []
            predictions = []
            for batch, ids in enumerate(order.split(64), 1):
                optimizer.zero_grad()
                z = model(x[ids], None if v is None else v[ids])
                cost = loss(z, y[ids])
                if not torch.isfinite(cost).item():
                    raise ValueError("Nonfinite training loss")
                cost.backward()
                optimizer.step()
                log["processed"] += len(ids)
                predictions.append(z.detach().argmax(1))
                losses.append(cost.item() * len(ids))
            tr = scores(y[order].cpu(), torch.cat(predictions).cpu(), n)
            logits = predict(model, x, v, dev)
            truth = y[dev].cpu()
            result = scores(truth, logits.argmax(1), n)
            value = result["macro"]
            with torch.no_grad():
                if c.model != "image":
                    stats["text_features"] = magnitudes(
                        model.encoder(x[dev[:256]]).cpu()
                    )
            history.append(
                dict(
                    epoch=epoch,
                    lr=optimizer.param_groups[0]["lr"],
                    train_loss=sum(losses) / len(train),
                    train_macro=tr["macro"],
                    train_accuracy=tr["accuracy"],
                    dev_loss=F.cross_entropy(logits, truth).item(),
                    **result,
                )
            )
            if value > best:
                best, selected = value, epoch
                state = {
                    k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                }
            if scheduler:
                scheduler.step(value)
            log["validation"] = best
            heartbeat(log, epoch, batch)
            csv(pd.DataFrame(history), root / "history.csv")
            print(task, name, seed, epoch, round(value, 4), flush=True)
            if c.patience and epoch - selected >= c.patience:
                log["status"] = "early-stopped"
                break
        seconds = time.perf_counter() - start
        save(checkpoint, dict(weights=state, vocab=vocab, id=uid, selected=selected))
        h = pd.DataFrame(history).set_index("epoch")
        for label, cols in dict(
            loss=["train_loss", "dev_loss"],
            f1=["train_macro", "macro"],
            accuracy=["train_accuracy", "accuracy"],
            lr=["lr"],
        ).items():
            plot(
                h[cols],
                root / (label + ".png"),
                f"{task} {name} seed {seed}",
                label,
                kind="line",
            )
        report = dict(
            id=uid,
            attempt=log["id"],
            name=name,
            task=task,
            model=c.model,
            seed=seed,
            config=asdict(c),
            path=str(root),
            checkpoint=str(checkpoint),
            checkpoint_sha=digest(checkpoint),
            history_sha=digest(root / "history.csv"),
            params=sum(p.numel() for p in model.parameters()),
            epochs=epoch,
            seconds=seconds,
            processed=log["processed"],
            selected=selected,
            validation=best,
            accuracy=history[selected - 1]["accuracy"],
            weighted=history[selected - 1]["weighted"],
            gap=history[selected - 1]["train_macro"] - best,
            patience={str(p): simulate(h.macro, p) for p in [3, 5, 7]},
            audit=stats,
        )
        write(metrics, report)
        return report
