"""Staged validation study. Explicit flags keep the held-out split separate."""

from dataclasses import replace, asdict
import json
from storage import digest
from model_variants import Config, experiments
from tuning import OUT, audit, metadata, write
from tuning_analysis import screen, choose, final_configs, freeze, evaluate, summary
from settings import ENERGY
from experiments import device
from workflow import inputs


def text_grid(base):
    grid = experiments("A", base)
    return {
        k: replace(grid[j], model="cnn")
        for k, j in zip(
            ["TXT", "Clean", "Freq", "Drop", "Wide", "Pool"],
            ["TXT", "M1", "M2", "M3", "M4", "M5"],
        )
    }


def candidates(task, base):
    grid = experiments(task, base)
    sets = dict(
        training="T1 T2",
        text="M1 M2 V2 M3 E1 M4 M5 R0 M9",
        image="I0 I1 I2",
        fusion="M0 M6 M7 M8",
        optimisation="H1 H2 LR3 H3 D3 S05 S1",
        imbalance="W05 W075 W1",
    )
    return {
        group: {k: grid[k] for k in names.split() if k in grid}
        for group, names in sets.items()
    }


def policy(rows):
    if {r["name"] for r in rows} != {"T1", "T2"}:
        raise ValueError("Both full curves required")
    best = max(rows, key=lambda r: r["validation"])
    patience = next(
        (p for p in (3, 5, 7) if best["patience"][str(p)][1] == best["selected"]), None
    )
    return Config(patience=patience, scheduler=best["name"] == "T2")


def combined(rows):
    base = next(r for r in rows if r["name"] == "M0")
    changes = {}
    for row in sorted(rows, key=lambda r: r["validation"], reverse=True):
        if row["validation"] <= base["validation"]:
            break
        for k, v in row["config"].items():
            if v != base["config"][k]:
                conflicts = {
                    "project": "norm",
                    "norm": "project",
                    "dropout": "deep",
                    "deep": "dropout",
                }
                if conflicts.get(k) not in changes:
                    changes.setdefault(k, v)
    return replace(Config(**base["config"]), **changes)


def shortlist(d, rows, device):
    """Compare the baseline and strongest seed-zero candidate per modality."""

    def rank(group):
        best = max(group, key=lambda r: r["validation"])
        configs = {r["name"]: Config(**r["config"]) for r in [group[0], best]}
        return choose(screen(d, configs, [0, 1, 2], device, reported=True))

    def group(model):
        return [r for r in rows if r["model"] == model and not r["config"]["alpha"]]

    fusion = group("fusion")
    combo = combined(fusion)
    if not any(r["config"] == asdict(combo) for r in fusion):
        fusion += screen(d, {"Combined": combo}, [0], device, reported=True)
    selected = rank(fusion)
    image = rank(group("image"))
    cnn = rank(group("cnn"))
    alpha = 1.0
    if d["task"] == "B":
        weights = {
            k: replace(selected, alpha=a)
            for k, a in [
                ("WeightedHalf", 0.5),
                ("WeightedMid", 0.75),
                ("WeightedFull", 1.0),
            ]
        }
        weighted = screen(d, weights, [0], device, reported=True)
        alpha = rank([weighted[-1], *weighted[:-1]]).alpha
    recurrent_pool = None
    if d["task"] == "A":
        recurrent_pool = rank(group("recurrent")).pool
    return final_configs(
        d["task"], selected, image, cnn, alpha=alpha, recurrent_pool=recurrent_pool
    )


def active_lock(folder):
    current = json.loads((folder / "current.json").read_text())
    if not isinstance(current, dict) or current["plan_sha"] != digest(
        folder / "shortlist.json"
    ):
        raise ValueError("New shortlist requires training before evaluation")
    return current["lock"]


def execute_study(
    task,
    stages,
    *,
    hardware=None,
    download=False,
    extract=False,
    cache=None,
    base=Config()
):
    hardware = hardware or device()
    if not stages:
        return {}
    if "evaluate" in stages and set(stages) != {"evaluate"}:
        raise ValueError("Evaluate in a separate pass")
    if set(stages) == {"standalone"}:
        return summary(
            screen(metadata(task), text_grid(base), [0], hardware, reported=True)
        )
    if set(stages) == {"audit"}:
        return audit(metadata(task))
    folder = OUT / task
    d = inputs(task, dict(ENERGY, device=hardware), download, extract, cache)
    if "audit" in stages:
        audit(d)
    rows = []
    if "training" in stages:
        diag = screen(
            d, candidates(task, base)["training"], [0], hardware, reported=True
        )
        base = policy(diag)
        write(folder / "policy.json", asdict(base))
        rows += diag
    if "shortlist" in stages:
        stages = set(stages) | {"image", "text", "fusion", "optimisation", "imbalance"}
    groups = candidates(task, base)
    for k in ["fusion", "text", "image", "optimisation", "imbalance"]:
        if k in stages and groups[k]:
            rows += screen(d, groups[k], [0], hardware, reported=True)
    plan = folder / "shortlist.json"
    if "shortlist" in stages:
        rows += screen(d, text_grid(base), [0], hardware, reported=True)
        configs = shortlist(
            d, [r for r in rows if r["name"] not in ("T1", "T2")], hardware
        )
        write(
            plan,
            dict(
                signature=d["signature"],
                hardware=hardware,
                models={k: asdict(c) for k, c in configs.items()},
            ),
        )
    if "train" in stages:
        spec = json.loads(plan.read_text())
        if spec["signature"] != d["signature"] or hardware != spec["hardware"]:
            raise ValueError("Repeat shortlist on matching inputs and device")
        trials = {
            name: screen(
                d, {"Final" + name: Config(**c)}, [0, 1, 2], hardware, reported=True
            )
            for name, c in spec["models"].items()
        }
        lock = freeze(d, trials, hardware)
        write(folder / "current.json", dict(lock=str(lock), plan_sha=digest(plan)))
    if "evaluate" in stages:
        if set(stages) != {"evaluate"}:
            raise ValueError("Evaluate in a separate pass")
        return evaluate(d, active_lock(folder), hardware)
    return summary(rows)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stages",
        nargs="+",
        choices=[
            "standalone",
            "audit",
            "training",
            "text",
            "image",
            "fusion",
            "optimisation",
            "imbalance",
            "shortlist",
            "train",
            "evaluate",
        ],
    )
    p.add_argument("--parts", choices=["A", "B", "AB"], default="AB")
    p.add_argument("--extract", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--cache")
    p.add_argument("--device", default=device())
    p.add_argument(
        "--policy", action="store_true", help="Use the saved diagnostic policy"
    )
    args = p.parse_args()
    if "evaluate" in args.stages and len(args.stages) != 1:
        p.error("Evaluation requires a separate invocation")
    for task in args.parts:
        base = (
            Config(**json.loads((OUT / task / "policy.json").read_text()))
            if args.policy
            else Config()
        )
        print(
            execute_study(
                task,
                args.stages,
                hardware=args.device,
                download=args.download,
                extract=args.extract,
                cache=args.cache,
                base=base,
            )
        )
