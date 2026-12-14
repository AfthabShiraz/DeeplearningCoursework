import argparse, uuid
from pathlib import Path
from experiments import GRID, plan, device
from tracking import track
from runner import run
from evaluate import median, report, plot
from data import prepare, tokens
from downloads import prepare_downloads
from impact import impact
from storage import csv, atomic, digest
import pandas as pd


def inputs(
    task, cfg, download=False, extract=False, cache=None, source="hf", full_verify=False
):
    frame = verified = None
    try:
        from hf_data import acquire

        if source not in ("hf", "tsv"):
            raise ValueError(source)
        with track(
            "development",
            dict(cfg, device="cpu"),
            activity="verification",
            reason="full integrity check" if full_verify else "check local inputs",
            task=task,
            part=task,
            kind="exploratory",
            reported=True,
            fraction=1,
        ) as event:
            if source == "hf":
                frame, verified = acquire(
                    task,
                    download,
                    cache is None,
                    stats=event,
                    full_verify=full_verify,
                    return_hashes=True,
                )
                event["processed"] = len(frame)
            else:
                prepare_downloads(
                    allow_download=download,
                    images=cache is None,
                    full=full_verify,
                    stats=event,
                )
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
                        excluded="original transfers only",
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
        d = prepare(
            task,
            cache,
            extract,
            cfg["device"],
            frame,
            verified=verified,
            stats=row,
            full_verify=full_verify,
            prevalidated=source == "tsv",
        )
        f = d["df"]
        train = f[f.split == "train"]
        row.update(
            cache=d.get("reused", False)
            or bool(cache)
            or bool(row.get("features_reused")),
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
    if d.get("sample"):
        raise ValueError("sample data cannot enter experiments")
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
        import shutil, json
        from data import pair_key, preprocessing

        original = Path("results") / d["task"] / "dataset"
        if original.exists():
            expected = dict(
                pairs=pair_key(d), source=d["source"], preprocessing=preprocessing(d)
            )
            if json.loads((original / "identity.json").read_text()) != expected:
                raise ValueError("Stale data report. Reopen the matching inputs.")
            shutil.copytree(original, root / "dataset")
            for fig in original.parent.glob("*.png"):
                shutil.copyfile(fig, root / fig.name)
        summary = report(part, rows, selected, root)
        atomic(root.parent / "current.txt", lambda f: f.write_text(root.name))
        summary.attrs["root"] = str(root)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "preview",
            "prepare",
            "train",
            "final",
            "impact",
            "sample",
            "preflight",
            "export",
            "import",
            "rebuild",
            "evaluate-model",
        ],
    )
    parser.add_argument("--part", choices=list(GRID), default="A")
    parser.add_argument("--device", default=device())
    parser.add_argument("--cache")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--record-debug", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--source", choices=["hf", "tsv"], default="hf")
    parser.add_argument(
        "--full", action="store_true", help="Allow full dataset preparation"
    )
    parser.add_argument("--parts", default="ABC")
    parser.add_argument("--include-c", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.action == "sample" and (args.full or args.extract):
        parser.error("Sample mode never prepares full inputs")
    if args.action in ("prepare", "train", "final", "evaluate-model") and not args.full:
        parser.error("Use --full to explicitly enable full preparation")
    if args.action in ("import", "rebuild") and not args.bundle:
        parser.error("--bundle is required")
    if args.action == "evaluate-model" and (
        not args.model_file or args.split == "test" and not args.final_test
    ):
        parser.error("Supply --model-file and use --final-test for test evaluation")
    from settings import ENERGY

    cfg = dict(ENERGY, device=args.device, retry=args.retry)
    if args.action == "sample":
        from hf_data import sample

        print(pd.DataFrame(sample(args.download, args.record_debug)))
    elif args.action == "preflight":
        from usage import preflight

        print(preflight())
    elif args.action == "export":
        from handoff import export_bundle

        export_bundle(args.parts, args.include_c)
    elif args.action in ("import", "rebuild"):
        from handoff import receive, rebuild

        folder = receive(args.bundle)
        if args.action == "rebuild":
            print(rebuild(folder))
    elif args.action == "preview":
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
            args.source,
            full_verify=args.verify_all,
        )
        if args.action == "evaluate-model":
            from handoff import single

            with track(
                "evaluation",
                dict(cfg, device="cpu"),
                part=args.part,
                task=d["task"],
                kind="final" if args.final_test else "exploratory",
                reported=True,
                reason="portable evaluation",
                checkpoint_reused=True,
                checkpoint_id=digest(args.model_file),
                examples=int((d["df"].split == args.split).sum()),
            ) as log:
                metrics = single(
                    args.model_file,
                    d,
                    args.split,
                    args.final_test,
                    part=args.part,
                    log=log,
                )
                log["test" if args.split == "test" else "validation"] = metrics["macro"]
                print(metrics)
        elif args.action != "prepare":
            print(
                execute(
                    d, args.part, cfg, args.models, args.seeds, args.action == "final"
                )
            )
