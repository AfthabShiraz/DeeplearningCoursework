import torch, time, shutil
from pathlib import Path
import pandas as pd
from models import Model
from experiments import CONDITIONS, GRID
from data import LABELS, pair_key, preprocessing
from storage import key, digest, load, save, csv
from tracking import track, heartbeat, resolve
import json, uuid
from storage import atomic, valid
from evaluate import scores


def masks(n, condition):
    a = torch.ones(n, 2)
    if condition != "complete":
        order = torch.randperm(n, generator=torch.Generator().manual_seed(2026))
        a[
            order[: round(n * int(condition[-2:]) / 100)],
            int(condition.startswith("image")),
        ] = 0
    return a


@torch.no_grad()
def predict(model, d, ids, condition, device):
    model.eval()
    a = masks(len(ids), condition)
    result = []
    for i, j in enumerate(ids.split(64)):
        result.append(
            model(
                d["x"][j].to(device),
                d["v"][j].to(device),
                a[i * 64 : i * 64 + len(j)].to(device),
            ).cpu()
        )
    return torch.cat(result)


def fit(d, name, seed, device, train, dev, conditions, n, log):
    torch.manual_seed(seed)
    freq = torch.bincount(d["y"][train], minlength=n)
    if not freq.min():
        raise ValueError("Missing training class")
    if name == "majority":
        cls = int(freq.argmax())
        return dict(
            cls=cls,
            best=scores(d["y"][dev], torch.full_like(dev, cls), n)["macro"],
            epoch=0,
            selected=0,
            history=[],
            seconds=0,
            params=0,
        )
    model = Model(name, len(d["vocab"]) + 2, n).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = torch.nn.CrossEntropyLoss(
        weight=freq.float().reciprocal().to(device) if name == "weighted" else None
    )
    state = dict(
        best=-1.0,
        selected=0,
        history=[],
        params=sum(p.numel() for p in model.parameters()),
    )
    begin = time.perf_counter()
    for epoch in range(1, 21):
        model.train()
        total = 0.0
        order = train[
            torch.randperm(
                len(train),
                generator=torch.Generator().manual_seed(seed * 100 + epoch - 1),
            )
        ]
        for batch, ids in enumerate(order.split(64), 1):
            optimizer.zero_grad()
            logits = model(d["x"][ids].to(device), d["v"][ids].to(device))
            cost = loss(logits, d["y"][ids].to(device))
            if not torch.isfinite(cost):
                raise ValueError("Nonfinite loss")
            cost.backward()
            optimizer.step()
            log["processed"] += len(ids)
            total += cost.item() * len(ids)
        vals = {}
        for cond in conditions:
            logits = predict(model, d, dev, cond, device)
            if cond == "complete":
                dev_loss = float(torch.nn.functional.cross_entropy(logits, d["y"][dev]))
            vals[cond] = scores(d["y"][dev], logits.argmax(1), n)["macro"]
        val = sum(vals.values()) / len(vals)
        state["history"].append(
            dict(
                epoch=epoch,
                train_loss=total / len(train),
                dev_loss=dev_loss,
                macro=val,
                **vals,
            )
        )
        if val > state["best"]:
            state.update(
                best=val,
                selected=epoch,
                weights={
                    k: t.detach().cpu().clone() for k, t in model.state_dict().items()
                },
            )
        log["validation"] = state["best"]
        heartbeat(log, epoch, batch)
        print(name, seed, epoch, round(val, 4), flush=True)
        if epoch - state["selected"] >= 3:
            break
    return dict(state, epoch=epoch, seconds=time.perf_counter() - begin)


def completed(folder, d, part, name, seed):
    p = folder / "best.pt"
    if not p.exists():
        return None
    if not valid(p):
        raise ValueError(f"Damaged completed model {p}. Restore a verified copy.")
    st = load(p)
    if not st.get("done") or st.get("identity") != [
        part,
        name,
        seed,
        d["signature"],
        folder.name,
    ]:
        raise ValueError(f"Incompatible completed model {p}")
    return st


def run(d, part, name, seed, config, final=False, report_root=None):
    if d.get("sample"):
        raise ValueError("sample data cannot enter training or evaluation")
    if name not in GRID[part] or d["task"] != ("B" if part == "B" else "A"):
        raise ValueError("Wrong task or model")
    device = resolve(config["device"])
    n = len(LABELS[d["task"]])
    train, dev, test = [
        torch.tensor(d["df"].index[d["df"].split == s].tolist())
        for s in ("train", "dev", "test")
    ]
    conditions = CONDITIONS if part == "C" else ["complete"]
    version = version_for(d, device)
    folder = Path("checkpoints") / part / name / str(seed) / version
    meta = dict(
        config,
        part=part,
        task=d["task"],
        model=name,
        seed=seed,
        batch_size=64,
        fraction=1,
        version=version,
        examples=len(train),
        cache=True,
        kind="final",
    )
    st = completed(folder, d, part, name, seed)
    if not final:
        if st is not None:
            return st["best"]
        marker = folder / "attempt.json"
        previous = max(
            folder.parent.glob("*/attempt.json"),
            key=lambda p: p.stat().st_mtime_ns,
            default=None,
        )
        prior = marker if marker.exists() else previous
        parent = json.loads(prior.read_text())["id"] if prior else None
        if (
            parent
            or any(folder.parent.glob("*/best.pt"))
            or any(folder.parent.glob("*/latest.pt"))
        ) and not config.get("retry"):
            raise RuntimeError(
                f"{part}/{name}/{seed} has an incomplete or incompatible run. Set retry=True to restart this seed from epoch one."
            )
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < 250_000_000:
            raise OSError("Free disk space before running")
        with track(
            "extension" if part == "C" else "training",
            meta,
            parent=parent,
            reason="explicit restart" if parent else "planned replication",
        ) as log:
            atomic(marker, lambda p: p.write_text(json.dumps({"id": log["id"]})))
            st = fit(d, name, seed, device, train, dev, conditions, n, log)
            st.update(
                done=True,
                vocab=d.get("vocab", {}),
                source=d.get("source", "unknown"),
                pairs=pair_key(d),
                preprocessing=preprocessing(d),
                identity=[part, name, seed, d["signature"], version],
                attempt=log["id"],
                config=meta,
            )
            save(folder / "best.pt", st)
            log.update(
                epochs=st["epoch"],
                validation=st["best"],
                status="early-stopped" if 0 < st["epoch"] < 20 else "completed",
            )
            return st["best"]
    if st is None:
        raise RuntimeError("Finish requested runs before final evaluation")
    out = (report_root or Path("results") / part / uuid.uuid4().hex) / name / str(seed)
    if st["history"]:
        csv(pd.DataFrame(st["history"]), out / "history.csv")
    with track(
        "evaluation",
        meta,
        checkpoint_id=st.get("attempt", version),
        reason="explicit final evaluation",
        checkpoint_reused=True,
        validation=st["best"],
        epochs=0,
        examples=len(test),
    ) as log:
        if name != "majority":
            model = Model(name, len(d["vocab"]) + 2, n).to(device)
            model.load_state_dict(st["weights"])
        summary = []
        for cond in conditions:
            probs = (
                torch.nn.functional.one_hot(torch.full_like(test, st["cls"]), n).float()
                if name == "majority"
                else predict(model, d, test, cond, device).softmax(1)
            )
            y = d["y"][test]
            pred = probs.argmax(1)
            frame = d["df"].iloc[test.tolist()].copy()
            frame["truth"] = y.numpy()
            frame["prediction"] = pred.numpy()
            frame[["text_available", "image_available"]] = masks(
                len(test), cond
            ).numpy()
            frame[[f"p_{i}" for i in range(n)]] = probs.numpy()
            csv(frame, out / (cond + ".csv"))
            summary.append(
                dict(
                    part=part,
                    model=name,
                    seed=seed,
                    condition=cond,
                    version=version,
                    sha256=digest(out / (cond + ".csv")),
                    validation=st["best"],
                    selected=st["selected"],
                    seconds=st["seconds"],
                    params=st["params"],
                    path=str(out),
                    **scores(y, pred, n),
                )
            )
        log["test"] = summary[0]["macro"]
        log["processed"] = len(test) * len(conditions)
    return summary


def version_for(d, device):
    return key(
        d["signature"],
        resolve(device),
        torch.__version__,
        *[
            digest(Path(__file__).with_name(f + ".py"))
            for f in ("models", "runner", "evaluate", "experiments")
        ],
    )


def validation(d, part, name, seed, cfg):
    folder = (
        Path("checkpoints") / part / name / str(seed) / version_for(d, cfg["device"])
    )
    st = completed(folder, d, part, name, seed)
    if not st:
        raise RuntimeError(f"Finish {part}/{name}/{seed} before final evaluation")
    return st["best"]
