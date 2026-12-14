"""Portable inference and report-only exchange. Only load trusted teammate models."""

import json, re, shutil, sys, tempfile, uuid, zipfile, warnings
from pathlib import Path
import torch, pandas as pd
from data import LABELS, preprocessing, pair_key
from models import Model
from experiments import GRID, CONDITIONS, plan
from runner import predict
from storage import key, digest, save, load, atomic, csv
from evaluate import median, report, scores
from impact import impact


def source_key():
    return key({p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def portable(part, name, seed, d, state, path):
    spec = dict(
        schema=1,
        part=part,
        task=d["task"],
        model=name,
        seed=seed,
        labels=LABELS[d["task"]],
        vocab=d["vocab"],
        source=d.get("source", "unknown"),
        pairs=state.get("pairs") or pair_key(d),
        selected=int(state["selected"]),
        validation=float(state["best"]),
        architecture=dict(
            embedding=128,
            hidden=128,
            dropout=0.2,
            filters=[3, 4, 5],
            lstm_per_direction=96,
        ),
        preprocessing=state.get("preprocessing") or preprocessing(d),
        weights={k: v.detach().cpu() for k, v in state["weights"].items()},
    )
    atomic(path, lambda p: torch.save(spec, p))


def restore(path):
    spec = torch.load(path, weights_only=True, map_location="cpu")
    task = spec["task"]
    if (
        spec.get("schema") != 1
        or task != ("B" if spec["part"] == "B" else "A")
        or spec["model"] not in GRID[spec["part"]]
        or spec["labels"] != LABELS[task]
    ):
        raise ValueError("Incompatible model or label order")
    config = spec["preprocessing"]
    if config.get("image") not in (
        "supplied",
        "ResNet18 IMAGENET1K_V1 prescribed transforms",
    ) or any(
        config.get(k) != v
        for k, v in preprocessing(dict(image_method=config.get("image"))).items()
    ):
        raise ValueError("Incompatible preprocessing")
    model = Model(spec["model"], len(spec["vocab"]) + 2, len(spec["labels"]))
    model.load_state_dict(spec["weights"])
    return model.eval(), spec


def single(path, d, split="dev", final=False, part=None, log=None):
    if split not in ("dev", "test") or (split == "test" and not final):
        raise ValueError("Test access requires explicit final evaluation")
    model, spec = restore(path)
    if (
        d.get("sample")
        or (part is not None and part != spec["part"])
        or (spec["model"] != "cnn" and spec["preprocessing"] != preprocessing(d))
        or spec["task"] != d["task"]
        or spec["vocab"] != d["vocab"]
        or spec["pairs"] != pair_key(d)
        or spec["source"] != d.get("source", "unknown")
    ):
        raise ValueError("Input manifest, vocabulary or source mismatch")
    if log is not None:
        log.update(model=spec["model"], seed=spec["seed"], batch_size=64, fraction=1)
    ids = torch.tensor(d["df"].index[d["df"].split == split].tolist())
    logits = predict(model, d, ids, "complete", "cpu")
    if log is not None:
        log["processed"] = len(ids)
    return scores(d["y"][ids], logits.argmax(1), len(spec["labels"]))


def clean(value):
    if isinstance(value, dict):
        return {
            k: clean(v)
            for k, v in value.items()
            if not re.search(r"password|secret|api_key|access_token", k, re.I)
        }
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, str):
        if re.search(
            r"(?i)(?:(?<![a-z])[a-z]:[\\/]|/(?:users|home|private|tmp|var|mnt|root)/|bearer |hf_[a-z0-9]{8})",
            value,
        ):
            return "[redacted]"
    return value


def write_json(p, data):
    atomic(
        p,
        lambda f: f.write_text(
            json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf8"
        ),
    )


def copy_reports(src, dest):
    for p in src.rglob("*"):
        if (
            p.is_file()
            and not p.is_symlink()
            and (p.suffix in (".csv", ".txt", ".png") or p.name == "identity.json")
        ):
            out = dest / p.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out)


from tracking import artifact, current


@artifact("export results")
def export_bundle(parts="ABC", include_c=False):
    from usage import preflight

    parts = "".join(dict.fromkeys(parts))
    if not parts or not set(parts) <= set("ABC"):
        raise ValueError(parts)
    target = Path("exports") / ("coursework_results_" + uuid.uuid4().hex[:10] + ".zip")
    meta = dict(
        schema=1,
        code=source_key(),
        cutoff=current()["started"],
        activity_id=current()["id"],
        environment=preflight(),
        parts={},
        missing=[],
        members={},
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for p in Path("logs").glob("*.json"):
            if p.stem == current()["id"]:
                continue
            row = json.loads(p.read_text())
            if row["id"] != p.stem:
                raise ValueError(f"Conflicting log ID {p}")
            write_json(root / p, clean(row))
        for part in parts:
            base = Path("results") / part
            out = root / "reports" / part
            marker = base / "current.txt"
            runs = None
            if marker.exists():
                rid = marker.read_text().strip()
                if not re.fullmatch("[0-9a-f]{32}", rid):
                    raise ValueError("Unexpected report ID")
                src = base / rid
                runs = pd.read_csv(src / "runs.csv", dtype={"version": str})
                copy_reports(src, out)
                runs["path"] = [f"{m}/{s}" for m, s in zip(runs.model, runs.seed)]
                csv(runs, out / "runs.csv")
            else:
                meta["missing"].append(f"{part}: final report")
            task = "B" if part == "B" else "A"
            if runs is None:
                copy_reports(Path("results") / task / "dataset", out / "dataset")
            identity_file = out / "dataset" / "identity.json"
            identity = (
                json.loads(identity_file.read_text()) if identity_file.exists() else {}
            )
            meta["parts"][part] = identity.copy()
            if not identity:
                meta["missing"].append(f"{part}: missing dataset identity")
            candidates = []
            for _, m, s in plan(part):
                if m == "majority":
                    continue
                prefix = Path("checkpoints") / part / m / str(s)
                versions = list(prefix.glob("*/best.pt"))
                if runs is not None:
                    matching = runs[(runs.model == m) & (runs.seed == s)]
                    versions = [
                        f for f in versions if f.parent.name in set(matching.version)
                    ]
                if len(versions) != 1:
                    meta["missing"].append(
                        f"{part}/{m}/{s}: missing or ambiguous checkpoint"
                    )
                    continue
                st = load(versions[0])
                if (
                    not st.get("done")
                    or "vocab" not in st
                    or st["identity"][:3] != [part, m, s]
                ):
                    meta["missing"].append(f"{part}/{m}/{s}: incompatible checkpoint")
                    continue
                if identity and any(st.get(k) != v for k, v in identity.items()):
                    raise ValueError(
                        f"{part}: dataset identity differs from selected checkpoint"
                    )
                if st["history"]:
                    csv(pd.DataFrame(st["history"]), out / m / str(s) / "history.csv")
                candidates.append((float(st["best"]), m, s, versions[0]))
            if candidates and (part != "C" or include_c):
                validation, m, s, p = max(candidates)
                st = load(p)
                spec = dict(task=task, vocab=st["vocab"], source=st["source"])
                portable(part, m, s, spec, st, root / "models" / f"{part}.pt")
                meta["parts"][part].update(
                    model=m,
                    seed=s,
                    validation=validation,
                    pairs=st["pairs"],
                    source=st["source"],
                    attempt=st.get("attempt"),
                )
        if not any(p.is_file() for p in root.rglob("*")):
            raise ValueError("No outputs to export")
        meta["members"] = {
            p.relative_to(root).as_posix(): digest(p)
            for p in root.rglob("*")
            if p.is_file()
        }
        write_json(root / "manifest.json", meta)

        def pack(path):
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                for p in root.rglob("*"):
                    if p.is_file():
                        z.write(p, p.relative_to(root).as_posix())

        atomic(target, pack)
    print("Bundle created", target, "Incomplete:", meta["missing"])
    return target


def receive(archive):
    base = Path("imports")
    base.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=base) as tmp:
        names = z.namelist()
        if (
            len(set(n.casefold() for n in names)) != len(names)
            or "manifest.json" not in names
        ):
            raise ValueError("Duplicate names or missing manifest")
        if z.getinfo("manifest.json").file_size > 10_000_000 or sum(
            p.file_size for p in z.infolist()
        ) > min(8_000_000_000, shutil.disk_usage(base).free - 100_000_000):
            raise ValueError("Archive exceeds available budget")
        spec = json.loads(z.read("manifest.json"))
        if (
            not isinstance(spec, dict)
            or spec.get("schema") != 1
            or not isinstance(spec.get("parts"), dict)
            or not isinstance(spec.get("missing"), list)
            or not isinstance(spec.get("members"), dict)
            or not isinstance(spec.get("code"), str)
            or set(names) != {"manifest.json", *spec["members"]}
            or not spec["members"]
        ):
            raise ValueError("Invalid bundle schema or missing files")
        staged = Path(tmp) / "bundle"
        for name in names:
            if name != "manifest.json" and not re.fullmatch(
                r"(logs/[a-zA-Z0-9_-]+\.json|models/[ABC]\.pt|reports/[ABC]/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.(csv|txt|png|json))",
                name,
            ):
                raise ValueError(f"Unsafe archive member {name}")
            p = staged / name
            p.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as src, p.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if name != "manifest.json" and digest(p) != spec["members"][name]:
                raise ValueError(f"Checksum failed for {name}")
            if name.startswith("logs/"):
                if json.loads(p.read_text())["id"] != p.stem:
                    raise ValueError("Conflicting log identity")
                for other in base.glob("*/logs/" + p.name):
                    if other.parent.parent != staged and digest(other) != digest(p):
                        raise ValueError(f"Conflicting existing log {p.name}")
        if spec["code"] != source_key():
            warnings.warn(
                "Sender code differs. Confirm compatibility before interpreting results."
            )
        for part, info in spec["parts"].items():
            if part not in ("A", "B", "C"):
                raise ValueError("Invalid part")
            task = "B" if part == "B" else "A"
            local = Path("results") / task / "dataset" / "pairs.csv"
            other = staged / "reports" / part / "dataset" / "pairs.csv"
            if local.exists() and other.exists() and digest(local) != digest(other):
                warnings.warn(f"{part} split manifests differ")
        target = base / key(spec["members"])
        if target.exists():
            if any(
                not (target / n).is_file() or digest(target / n) != h
                for n, h in spec["members"].items()
            ):
                raise ValueError("Previously imported files changed")
        else:
            staged.rename(target)
        print("Imported", target, "Incomplete:", spec["missing"])
        return target


@artifact("recipient report rebuild", Path("rebuilt/activity"))
def rebuild(bundle):
    """Regenerate from CSV predictions only. Never load model files here."""
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["schema"] != 1:
        raise ValueError("Unexpected bundle version")
    for name, h in manifest["members"].items():
        if (
            not (bundle / name).resolve().is_relative_to(bundle.resolve())
            or digest(bundle / name) != h
        ):
            raise ValueError(f"Changed member: {name}")
    work = Path("rebuilt") / uuid.uuid4().hex
    work.mkdir(parents=True)
    if (bundle / "logs").exists():
        shutil.copytree(bundle / "logs", work / "logs")
    outputs = {"missing": manifest["missing"]}
    for part in "ABC":
        src = bundle / "reports" / part
        if not (src / "runs.csv").exists():
            continue
        runs = pd.read_csv(src / "runs.csv", dtype={"version": str})
        conditions = CONDITIONS if part == "C" else ["complete"]
        expected = {(m, s, c) for _, m, s in plan(part) for c in conditions}
        if (
            set(zip(runs.model, runs.seed, runs.condition)) != expected
            or len(runs) != len(expected)
            or set(runs.part) != {part}
        ):
            raise ValueError("Incomplete comparison grid")
        out = work / "results" / part / "rebuilt"
        selected = {
            m: median(dict(zip(group.seed, group.validation)))
            for m, group in runs.groupby("model")
        }
        rows = []
        for row in runs.to_dict("records"):
            relative = Path(row["model"]) / str(int(row["seed"]))
            filename = row["condition"] + ".csv"
            predictions = src / relative / filename
            if digest(predictions) != row["sha256"]:
                raise ValueError("Prediction hash mismatch")
            df = pd.read_csv(predictions, dtype={"tweet_id": str, "image_id": str})
            stats = scores(df.truth, df.prediction, 5 if part == "B" else 2)
            if any(abs(row[k] - v) > 1e-7 for k, v in stats.items()):
                raise ValueError("Recomputed scores differ")
            dest = out / relative
            dest.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(predictions, dest / filename)
            history = src / relative / "history.csv"
            if history.exists():
                shutil.copyfile(history, dest / history.name)
            rows.append(dict(row, **stats, path=str(dest)))
        report(part, rows, selected, out)
        (out.parent / "current.txt").write_text("rebuilt")
        outputs[part] = str(out)
    outputs["impact"] = impact(work)
    return outputs
