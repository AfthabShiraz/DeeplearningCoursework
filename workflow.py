import argparse, uuid
from pathlib import Path
from experiments import GRID, plan, device
from tracking import track
from runner import run
from evaluate import median, report, plot
from data import prepare, tokens
from downloads import prepare_downloads
from impact import impact
from storage import csv, atomic
import pandas as pd


def inputs(task, cfg, download=False, extract=False, cache=None):
    # Keep original acquisition outside the energy reporting boundary.
    try:
        prepare_downloads(allow_download=download, images=cache is None)
    except (Exception, KeyboardInterrupt) as exc:
        import json, time

        atomic(
            Path("acquisition") / (uuid.uuid4().hex + ".json"),
            lambda p: p.write_text(
                json.dumps(
                    dict(
                        task=task,
                        started_at_error=time.time(),
                        reason=str(exc),
                        status=(
                            "interrupted"
                            if isinstance(exc, KeyboardInterrupt)
                            else "failed"
                        ),
                        excluded="original data acquisition",
                    )
                )
            ),
        )
        raise
    with track(
        "development",
        cfg,
        task=task,
        part=task,
        kind="exploratory",
        reported=True,
        model="shared",
        cache=bool(cache),
        seed=None,
        activity="preparation",
        fraction=1,
        batch_size=64,
        reason="prepare or verify cached inputs",
    ) as row:
        d = prepare(task, cache, extract, cfg["device"])
        f = d["df"]
        train = f[f.split == "train"]
        row.update(
            cache=d.get("reused", False) or bool(cache),
            examples=len(train),
            processed=len(f),
            fraction=1,
            epochs=0,
            batch_size=64,
        )
        root = Path("results") / task
        counts = train.label.value_counts().to_frame("count")
        csv(counts.reset_index(), root / "distribution.csv")
        plot(counts, root / "distribution.png", "Training class balance", "Pairs")
        lengths = train.tweet_text.map(lambda s: len(tokens(s)))
        plot(
            lengths.floordiv(10).mul(10).value_counts().sort_index().to_frame("tweets"),
            root / "lengths.png",
            "Training token lengths • bins of ten",
            "Tweets",
        )
        print(
            task,
            f.split.value_counts().to_dict(),
            "vocabulary",
            len(d["vocab"]),
            "truncated fraction",
            round((lengths > 64).mean(), 3),
        )
        return d


def execute(d, part, cfg, models=None, seeds=(0, 1, 2), final=False):
    jobs = plan(part, models, seeds)
    if not jobs:
        raise ValueError("No matching experiments")
    if not final:
        return {(m, s): run(d, p, m, s, cfg) for p, m, s in jobs}
    if jobs != plan(part):
        raise ValueError("Use all models and seeds for final reporting")
    # Check all snapshots before allowing any test access.
    from runner import validation

    vals = {(m, s): validation(d, p, m, s, cfg) for p, m, s in jobs}
    selected = {
        m: median({s: v for (name, s), v in vals.items() if name == m})
        for m in GRID[part]
    }
    root = Path("results") / part / uuid.uuid4().hex
    rows = [
        row
        for p, m, s in jobs
        for row in run(d, p, m, s, cfg, final=True, report_root=root)
    ]
    with track(
        "artefacts",
        cfg,
        kind="final",
        part=part,
        task=d["task"],
        model="shared",
        examples=len(d["df"]),
        fraction=1,
        processed=len(rows),
        reason="final reports",
    ):
        summary = report(part, rows, selected, root)
        atomic(root.parent / "current.txt", lambda f: f.write_text(root.name))
        summary.attrs["root"] = str(root)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["preview", "prepare", "train", "final", "impact"]
    )
    parser.add_argument("--part", choices=list(GRID), default="A")
    parser.add_argument("--device", default=device())
    parser.add_argument("--cache")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    from settings import ENERGY

    cfg = dict(ENERGY, device=args.device, retry=args.retry)
    if args.action == "preview":
        print(plan(args.part, args.models, args.seeds))
    elif args.action == "impact":
        print(impact())
    else:
        d = inputs(
            "B" if args.part == "B" else "A",
            cfg,
            args.download,
            args.extract,
            args.cache,
        )
        if args.action != "prepare":
            print(
                execute(
                    d, args.part, cfg, args.models, args.seeds, args.action == "final"
                )
            )
