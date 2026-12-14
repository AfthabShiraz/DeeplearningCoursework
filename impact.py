import json
from pathlib import Path
import pandas as pd
from storage import csv
from evaluate import plot


def scale(fixed, variable, s):
    return fixed + variable * s


def waste(df):
    df = df.drop_duplicates("id")
    bad = df.kind.eq("failed") | (
        (df.kind == "exploratory")
        & df.get("reported", pd.Series(False, index=df.index)).eq(False)
    )
    numerator = float(df.loc[bad, "kwh"].sum())
    denominator = float(df.loc[df.activity == "training", "kwh"].sum())
    return numerator, denominator, numerator / denominator if denominator else None


def impact(root=Path(".")):
    from tracking import artifact, current

    paths = [
        p
        for p in (root / "logs").glob("*.json")
        if not current() or p.stem != current()["id"]
    ]
    if not paths:
        return dict(ok=False, charts=[], message="No experiment records yet.")
    with artifact("environmental report", root / "logs") as event:
        return _snapshot(root, paths, event)


def _snapshot(root, paths, event):
    import uuid, tempfile

    base = root / "results/environment"
    base.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(p.read_text()) for p in paths]
    df = pd.DataFrame(rows).drop_duplicates("id")
    csv(df, root / "logs/experiments.csv")
    missing = {}
    for r in df.to_dict("records"):
        required = ["seconds", "kwh", "kg", "activity", "kind", "stage"]
        if r.get("kind") == "exploratory":
            required.append("reported")
        fields = [k for k in required if pd.isna(r.get(k))]
        if fields:
            missing[r["id"]] = fields
    if missing:
        return dict(
            ok=False,
            charts=[],
            missing=missing,
            activity_id=event["id"],
            cutoff=event["started"],
        )
    result = base / uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        metrics = build(df, stage, root)
        status = dict(
            ok=True,
            activity_id=event["id"],
            cutoff=event["started"],
            folder=str(result),
            charts=[str(result / p.name) for p in sorted(stage.glob("*.png"))],
            **metrics
        )
        (stage / "manifest.json").write_text(json.dumps(status, indent=2))
        stage.rename(result)
    return status


def build(df, out, root=Path(".")):
    df["model"] = df.model.fillna("shared") if "model" in df else "shared"
    for group in ["stage", "model", "kind"]:
        totals = df.groupby(group).agg(
            runs=("id", "size"),
            seconds=("seconds", "sum"),
            kwh=("kwh", "sum"),
            kg=("kg", "sum"),
        )
        totals["share"] = totals.kwh / df.kwh.sum()
        csv(totals.reset_index(), out / (group + ".csv"))
        plot(totals[["kwh"]], out / (group + ".png"), "Energy by " + group, "kWh")
        if group == "stage":
            plot(totals[["kg"]], out / "carbon.png", "Operational emissions", "kg CO₂e")
    numerator, denominator, ratio = waste(df)
    fixed = df.stage.eq("artefacts")
    for col in ("kwh", "kg"):
        for bound in ("low", "high"):
            name = col + "_" + bound
            if name in df and df[name].isna().any():
                df.drop(columns=[name], inplace=True)
    scenarios = pd.DataFrame(
        [
            dict(
                size=s,
                runs=len(df),
                **{
                    col: scale(df.loc[fixed, col].sum(), df.loc[~fixed, col].sum(), s)
                    for col in ["kwh", "kg", "kwh_low", "kwh_high", "kg_low", "kg_high"]
                    if col in df
                }
            )
            for s in [1, 10, 100]
        ]
    )
    csv(scenarios, out / "scenarios.csv")
    plot(
        scenarios.set_index("size")[["kwh"]],
        out / "scale.png",
        "Fixed runs and epochs • dataset multiplier",
        "kWh",
    )
    for part in "ABC":
        current = root / "results" / part / "current.txt"
        if not current.exists():
            continue
        path = current.parent / current.read_text().strip() / "runs.csv"
        if not path.exists():
            continue
        r = pd.read_csv(path)
        perf = r.groupby("model").macro.mean()
        cost = (
            matched(df[df.part == part], r)
            .groupby("model")[["kwh", "kg"]]
            .sum()
            .join(perf)
            .dropna()
        )
        baseline = "flags" if part == "C" else "fusion"
        if baseline not in cost.index:
            continue
        cost["F1_per_kWh"] = cost.macro / cost.kwh.replace(0, float("nan"))
        cost["F1_per_kg"] = cost.macro / cost.kg.replace(0, float("nan"))
        delta = cost - cost.loc[baseline]
        cost["dominated"] = (delta.kwh > 0) & (delta.macro <= 0)
        cost["kg_per_F1_point"] = delta.kg / (100 * delta.macro.where(delta.macro > 0))
        csv(cost.reset_index(), out / (part + ".csv"))
        from evaluate import figure

        ax = cost.plot.scatter(
            x="kwh",
            y="macro",
            title=part + " • performance and energy",
            color="#146B72",
        )
        for name, row in cost.iterrows():
            ax.annotate(name, (row.kwh, row.macro))
        figure(ax.figure, out / (part + ".png"))
    return dict(
        wasted_kwh=numerator,
        training_kwh=denominator,
        wasted_ratio=ratio,
        kwh=float(df.kwh.sum()),
        kg=float(df.kg.sum()),
    )


def matched(df, results):
    keys = ["model", "seed", "version"]
    if not set(keys) <= set(df):
        return df.iloc[:0]
    return df.merge(results[keys].drop_duplicates(), on=keys, how="inner")
