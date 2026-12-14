import time, uuid, json, platform, os, torch
from contextlib import contextmanager
from pathlib import Path
from storage import atomic


from contextvars import ContextVar

_active = ContextVar("active", default=None)


def current():
    active = _active.get()
    return active[0] if active else None


@contextmanager
def excluded_transfer():
    active = _active.get()
    if active is None:
        yield
        return
    row, monitor = active
    monitor.pause()
    start = time.perf_counter()
    try:
        yield
    finally:
        row["excluded_transfer_seconds"] += time.perf_counter() - start
        monitor.resume()


@contextmanager
def artifact(reason, log_dir=Path("logs")):
    from settings import ENERGY

    with track(
        "artefacts",
        dict(ENERGY, device="cpu"),
        log_dir=log_dir,
        kind="final",
        reason=reason,
    ) as row:
        yield row


def emissions(kwh, intensity):
    return kwh * intensity / 1000


def resolve(name):
    d = torch.device(name)
    if d.type == "cuda":
        return f"cuda:{torch.cuda.current_device() if d.index is None else d.index}"
    if d.type not in ("mps", "cpu") or d.index not in (None, 0):
        raise ValueError(name)
    return d.type


from functools import lru_cache


@lru_cache(maxsize=1)
def hardware():
    import subprocess

    cpu = platform.processor() or platform.machine()
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        elif Path("/proc/cpuinfo").exists():
            cpu = next(
                x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            )
    except (OSError, StopIteration, subprocess.SubprocessError):
        pass
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, AttributeError, OSError):
        ram = None
    return cpu, ram


@contextmanager
def track(stage, config, *, log_dir=Path("logs"), **details):
    if current() is not None:
        yield current()
        return
    uid = uuid.uuid4().hex
    path = log_dir / (uid + ".json")
    device = resolve(config.get("device", "cpu"))
    cpu, ram = hardware()
    cpu = config.get("cpu_model") or cpu
    row = dict(
        excluded_transfer_seconds=0.0,
        part=None,
        task=None,
        model="shared",
        seed=None,
        kind="debug",
        epochs=0,
        batch_size=None,
        examples=0,
        processed=0,
        fraction=None,
        cache=False,
        parent=None,
        reason=None,
        validation=None,
        test=None,
        seconds=None,
        kwh=None,
        kg=None,
        intensity=None,
        source=None,
        activity={"extension": "training", "development": "preparation"}.get(
            stage, stage
        ),
    )
    row.update(config)
    row.update(details)
    row.update(
        id=uid,
        stage=stage,
        started=time.time(),
        hardware=platform.platform(),
        cpu=cpu,
        ram_gb=row.get("ram_gb") or ram,
        device=device,
        device_count=1,
        gpu=(
            torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda")
            else config.get("mps_model") or cpu if device == "mps" else None
        ),
        torch_version=torch.__version__,
        status="interrupted",
        purpose=row["kind"],
    )

    def persist():
        atomic(path, lambda p: p.write_text(json.dumps(row, default=str)))

    persist()
    from usage import Monitor

    monitor = Monitor(device)
    row["started"] = time.time()
    token = _active.set((row, monitor))
    start = time.perf_counter()
    try:
        yield row
        if row["status"] == "interrupted":
            row["status"] = "completed"
    except KeyboardInterrupt:
        row.update(status="interrupted", error="KeyboardInterrupt")
        raise
    except BaseException as e:
        row.update(status="failed", kind="failed", error=repr(e))
        raise
    finally:
        row["ended"] = time.time()
        _active.reset(token)
        row["seconds"] = max(
            0, time.perf_counter() - start - row["excluded_transfer_seconds"]
        )
        monitor.stop(row)
        if row.get("watts") and row.get("intensity") is not None:
            row["kwh"] = row["seconds"] * row["watts"] * row.get("pue", 1) / 3600000
            row["kg"] = emissions(row["kwh"], row["intensity"])
            for bound in ("low", "high"):
                factor = row.get("power_" + bound)
                if factor is not None:
                    row["kwh_" + bound] = row["kwh"] * factor
                    intensity = row.get("intensity_" + bound)
                    row["kg_" + bound] = emissions(
                        row["kwh_" + bound],
                        row["intensity"] if intensity is None else intensity,
                    )
        persist()


def heartbeat(row, epoch, batch):
    row.update(
        epochs=epoch - row.get("starting_epoch", 0),
        batch=batch,
        seconds=time.time() - row["started"],
    )
    atomic(
        Path("logs") / (row["id"] + ".json"),
        lambda p: p.write_text(json.dumps(row, default=str)),
    )
