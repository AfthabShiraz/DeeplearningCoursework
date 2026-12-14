from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from storage import csv, atomic, load
from data import LABELS


def scores(y, p, n):
    precision, recall, f, s = precision_recall_fscore_support(
        y, p, labels=range(n), zero_division=0
    )
    return dict(
        macro=float(f.mean()),
        accuracy=float(np.mean(np.asarray(y) == np.asarray(p))),
        weighted=float(np.average(f, weights=s)),
        **{
            f"{stat}_{i}": float(a)
            for stat, vs in [
                ("precision", precision),
                ("recall", recall),
                ("f1", f),
                ("support", s),
            ]
            for i, a in enumerate(vs)
        },
    )


def figure(fig, path):
    import matplotlib.pyplot as plt

    fig.tight_layout()
    atomic(path, lambda t: fig.savefig(t, dpi=160, bbox_inches="tight"))
    plt.close(fig)


def median(values):
    return sorted(values, key=lambda i: (values[i], i))[len(values) // 2]


def plot(df, path, title, ylabel, kind="bar"):
    import matplotlib.pyplot as plt

    ax = (
        df.plot(
            kind=kind,
            figsize=(8, 4),
            rot=20,
            color=["#146B72", "#E18B48", "#475588", "#a74364", "#88aa44"][
                : df.shape[1]
            ],
            width=0.74,
        )
        if kind == "bar"
        else df.plot(figsize=(8, 4), marker="o")
    )
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    figure(ax.figure, path)


def compare(fused, text, image):
    keys = ["tweet_id", "image_id"]

    def indexed(df):
        if df[keys].isna().any().any():
            raise ValueError("Missing pair ID")
        return df.set_index(keys, verify_integrity=True)

    r = indexed(fused).copy()
    for name, frame in (("cnn", text), ("image", image)):
        other = indexed(frame)
        if len(other) != len(r) or not r.index.isin(other.index).all():
            raise ValueError("Unmatched pairs")
        other = other.loc[r.index]
        if not r.truth.equals(other.truth):
            raise ValueError("Mismatched labels")
        r[name] = other.prediction
    outcomes = {
        (True, False, False): "beats both",
        (True, True, False): "matches text, beats image",
        (True, False, True): "matches image, beats text",
        (True, True, True): "all correct",
        (False, True, True): "loses to both",
        (False, True, False): "loses to text, ties image",
        (False, False, True): "loses to image, ties text",
        (False, False, False): "all wrong",
    }
    r["outcome"] = [
        outcomes[t]
        for t in zip(r.prediction == r.truth, r.cnn == r.truth, r.image == r.truth)
    ]
    return r.reset_index()


def report(part, rows, selected, root):
    import matplotlib.pyplot as plt

    df = pd.DataFrame(rows)
    csv(df, root / "runs.csv")
    summary = df.groupby(["model", "condition"])[
        ["macro", "weighted", "accuracy", "seconds", "params", "validation"]
        + [c for c in df if c.startswith(("precision_", "recall_", "f1_"))]
    ].agg(["mean", "std"])
    csv(summary.reset_index(), root / "summary.csv")
    plot(
        df.pivot_table(index="model", columns="condition", values="macro"),
        root / "performance.png",
        f"Part {part} • held-out performance",
        "Macro-F1",
    )
    plot(
        df.groupby("model")[["seconds"]].mean(),
        root / "time.png",
        "Average training time",
        "Seconds",
    )
    labels = LABELS["B" if part == "B" else "A"]
    chosen = {}
    for row in rows:
        name = row["model"]
        if row["seed"] != selected[name]:
            continue
        cond = row["condition"]
        base = Path(row["path"])
        predictions = pd.read_csv(
            base / (cond + ".csv"), dtype={"tweet_id": str, "image_id": str}
        )
        mat = confusion_matrix(
            predictions.truth, predictions.prediction, labels=range(len(labels))
        )
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(mat, cmap="Blues")
        for (i, j), a in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                str(a),
                ha="center",
                color="white" if a > mat.max() / 2 else "black",
            )
        ax.set(
            xticks=range(len(labels)),
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Predicted class index",
            ylabel="Actual class",
            title=f'{name} • {cond} • seed {row["seed"]}',
        )
        figure(fig, base / (cond + "_matrix.png"))
        if cond == "complete":
            chosen[name] = predictions
            if (base / "history.csv").exists():
                h = pd.read_csv(base / "history.csv").set_index("epoch")
                plot(
                    h[["train_loss", "dev_loss"]],
                    base / "loss.png",
                    name,
                    "Cross-entropy",
                    "line",
                )
                plot(
                    h[["macro"]],
                    base / "validation.png",
                    name,
                    "Validation macro-F1",
                    "line",
                )
    if part == "C":
        return summary
    review = chosen["fusion"].copy()
    if part == "A":
        full = compare(review, chosen["cnn"], chosen["image"])
        csv(full, root / "comparisons.csv")
        candidates = full[~full.outcome.isin(["all correct", "all wrong"])].sort_values(
            ["tweet_id", "image_id"]
        )
        review = (
            candidates.assign(rank=candidates.groupby("outcome").cumcount())
            .sort_values(["rank", "outcome"])
            .head(6)
            .drop(columns="rank")
        )
    else:
        review["weighted"] = chosen["weighted"].prediction
        review = review[
            (review.prediction != review.truth) | (review.weighted != review.truth)
        ]
        df["affected_correct"] = (df.recall_0 * df.support_0).round().astype(int)
        csv(
            df[["model", "seed", "affected_correct", "support_0", "f1_0"]],
            root / "affected.csv",
        )
        plot(
            df.groupby("model")[[f"f1_{i}" for i in range(5)]].mean(),
            root / "classes.png",
            "Common and rare classes",
            "F1",
        )
    csv(review, root / "review.csv")
    published = [0.808, 0.833, 0.844] if part == "A" else [0.704, 0.768, 0.784]
    comparison = (
        df.groupby("model")[["accuracy"]].mean().loc[["cnn", "image", "fusion"]]
    )
    comparison["Ofli_2020_accuracy"] = published
    csv(comparison.reset_index(), root / "literature.csv")
    return summary
