import torch

GRID = {
    "A": ["majority", "cnn", "image", "fusion", "recurrent"],
    "B": ["cnn", "image", "fusion", "weighted"],
    "C": ["flags", "drop", "no_flags"],
}
CONDITIONS = ["complete", "text25", "text50", "image25", "image50"]


def device():
    return (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )


def plan(parts="ABC", models=None, seeds=(0, 1, 2)):
    return [
        (p, m, s)
        for p in parts
        for m in GRID[p]
        if not models or m in models
        for s in ([0] if m == "majority" else seeds)
    ]
