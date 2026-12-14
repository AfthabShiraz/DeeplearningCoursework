"""System-wide utilisation, never a measurement of electrical power."""

import sys, os, time, threading, shutil, importlib.metadata as metadata
from pathlib import Path
import torch, psutil


class Average:
    def __init__(self):
        self.total = self.elapsed = self.count = 0

    def add(self, seconds, percent):
        if seconds > 0 and 0 <= percent <= 100:
            self.elapsed += seconds
            self.total += seconds * percent
            self.count += 1

    @property
    def fraction(self):
        return self.total / (100 * self.elapsed) if self.elapsed else None


def gpu_counter(device):
    if not device.startswith("cuda"):
        raise RuntimeError("No NVIDIA device selected")
    import pynvml as nv

    nv.nvmlInit()
    try:
        props = torch.cuda.get_device_properties(torch.device(device))
        uid = str(props.uuid)
        handle = nv.nvmlDeviceGetHandleByUUID(
            uid if uid.startswith("GPU-") else "GPU-" + uid
        )
        return lambda: nv.nvmlDeviceGetUtilizationRates(handle).gpu, nv.nvmlShutdown
    except Exception:
        nv.nvmlShutdown()
        raise


def ticks():
    cpu = psutil.cpu_times()
    return sum(cpu) - getattr(cpu, "guest", 0) - getattr(
        cpu, "guest_nice", 0
    ), cpu.idle + getattr(cpu, "iowait", 0)


class Monitor:
    def __init__(self, device, interval=1.0):
        self.lock = threading.Lock()
        self.paused = False
        self.delay = interval
        self.event = threading.Event()
        self.cpu, self.gpu = Average(), Average()
        self.notes = {}
        self.counter = None
        try:
            self.counter, self.close = gpu_counter(device)
        except Exception as exc:
            self.notes["gpu"] = str(exc)
        self.previous = None
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.event.wait(self.delay):
            with self.lock:
                if not self.paused:
                    self.sample()

    def pause(self):
        with self.lock:
            self.sample()
            self.paused = True

    def resume(self):
        with self.lock:
            self.previous = None
            if hasattr(self, "last"):
                del self.last
            self.sample()
            self.paused = False

    def sample(self):
        now = time.monotonic()
        try:
            total, idle = ticks()
            if self.previous:
                t, a, b = self.previous
                if total > a:
                    self.cpu.add(now - t, 100 * (1 - (idle - b) / (total - a)))
            self.previous = now, total, idle
        except Exception as exc:
            self.notes["cpu"] = str(exc)
        if self.counter and hasattr(self, "last"):
            try:
                self.gpu.add(now - self.last, self.counter())
            except Exception as exc:
                self.notes["gpu"] = str(exc)
        self.last = now

    def stop(self, row):
        self.event.set()
        self.thread.join()
        self.sample()
        if self.counter:
            try:
                self.close()
            except Exception as exc:
                self.notes["gpu_close"] = str(exc)
        for name, avg in [("cpu", self.cpu), ("gpu", self.gpu)]:
            row[name + "_utilisation"] = avg.fraction
            row[name + "_samples"] = avg.count
            row[name + "_sample_seconds"] = avg.elapsed
            if not avg.count:
                self.notes.setdefault(name, "Insufficient counter resolution")
        row.update(
            utilisation_scope="system CPU and selected GPU, fraction 0–1",
            sample_interval_seconds=self.delay,
            monitor_notes=self.notes,
            psutil_version=psutil.__version__,
        )


def preflight():
    from experiments import device
    from tracking import resolve, hardware

    d = resolve(device())
    cpu, ram = hardware()
    packages = {}
    warnings = []
    for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        from packaging.requirements import Requirement

        req = Requirement(line)
        try:
            version = metadata.version(req.name)
            packages[req.name] = version
            if version not in req.specifier:
                warnings.append(f"Check {line}")
        except metadata.PackageNotFoundError:
            warnings.append(f"Missing {line}")
    try:
        read, close = gpu_counter(d)
        try:
            read()
        finally:
            close()
        gpu = True
    except Exception as exc:
        gpu = str(exc)
    free = round(shutil.disk_usage(".").free / 1e9, 2)
    if free < 10:
        warnings.append("Under 10 GB free")
    if ram is None or ram < 8:
        warnings.append("Verify at least 8 GB RAM")
    if sys.version_info[:2] not in [(3, 12), (3, 13)]:
        warnings.append("Target Python 3.12 or 3.13")
    for name in [".", "data", "logs", "checkpoints", "results", "exports", "imports"]:
        if Path(name).exists() and not os.access(name, os.W_OK):
            warnings.append(f"Cannot write {name}")
    return dict(
        python=sys.version.split()[0],
        packages=packages,
        device=d,
        cpu=cpu,
        ram_gb=ram,
        free_gb=free,
        cpu_monitor="psutil",
        gpu_monitor=gpu,
        warnings=warnings,
    )
