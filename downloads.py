from pathlib import Path
import os, zipfile, tarfile, shutil, tempfile, json, requests
from tqdm.auto import tqdm
from storage import atomic, digest

FILES = {
    "splits": "crisismmd_datasplit_agreed_label.zip",
    "raw": "CrisisMMD_v2.0.tar.gz",
}
BASE = "https://crisisnlp.qcri.org/data/crisismmd/"


def unpack(p, out):
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if not (out / n).resolve().is_relative_to(out.resolve()):
                    raise ValueError(n)
            z.extractall(out)
    else:
        with tarfile.open(p) as a:
            for member in a:
                if member.isfile() or member.isdir():
                    a.extract(member, out, filter="data")


from tracking import excluded_transfer


@excluded_transfer()
def fetch(p):
    tmp = p.with_suffix(".part")
    tag = p.with_suffix(".etag")
    headers = {"Accept-Encoding": "identity"}
    if tmp.exists() and tag.exists():
        headers.update(
            {"Range": f"bytes={tmp.stat().st_size}-", "If-Range": tag.read_text()}
        )
    with requests.get(BASE + p.name, headers=headers, stream=True, timeout=90) as r:
        if r.status_code == 416:
            tag.unlink(missing_ok=True)
            raise IOError("Partial download outdated. Retry.")
        r.raise_for_status()
        etag = r.headers.get("ETag", "")
        if r.status_code == 206 and (
            not etag
            or etag != tag.read_text()
            or not r.headers["Content-Range"].startswith(f"bytes {tmp.stat().st_size}-")
        ):
            raise IOError("Archive changed")
        with tmp.open("ab" if r.status_code == 206 else "wb") as f, tqdm(
            total=int(r.headers.get("Content-Length", 0)), unit="B", unit_scale=True
        ) as bar:
            tag.unlink(missing_ok=True)
            if etag and not etag.startswith("W/"):
                tag.write_text(etag)
            for b in r.iter_content(1048576):
                f.write(b)
                bar.update(len(b))
    tmp.replace(p)


from PIL import Image
from uuid import uuid4
from urllib.parse import quote
from data import read

REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"
HF = "https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/" + REVISION + "/"


def checked_image(p):
    try:
        with Image.open(p) as im:
            im.load()
        return True
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def remote_image(name, out):
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or not name.startswith("data_image/")
    ):
        raise ValueError(name)

    def transfer(tmp):
        with excluded_transfer(), requests.get(
            HF + quote(name), timeout=45, stream=True
        ) as response:
            response.raise_for_status()
            with tmp.open("wb") as dest:
                for chunk in response.iter_content(1024 * 128):
                    dest.write(chunk)
        if not checked_image(tmp):
            raise ValueError(f"Invalid image {name}")

    atomic(out, transfer)


def splits(path):
    frames = [read(task, path) for task in ("A", "B")]
    return {str(Path(name)) for df in frames for name in df.image if name}


def replace_verified(staged, target):
    backup = target.with_name(target.name + "-backup-" + uuid4().hex)
    if target.exists():
        target.rename(backup)
    try:
        staged.rename(target)
    except BaseException:
        if backup.exists():
            backup.rename(target)
        raise


def ensure_splits(root, allow):
    out = root / "splits"
    archive = root / "downloads" / FILES["splits"]
    if out.is_dir():
        try:
            names = splits(out)
            manifest = {str(p.relative_to(out)): digest(p) for p in out.rglob("*.tsv")}
            if json.loads((out / ".ready").read_text()) == manifest:
                return names
        except (OSError, ValueError, KeyError):
            pass
    try:
        if not archive.exists():
            if not allow:
                raise FileNotFoundError(archive)
            fetch(archive)
        with tempfile.TemporaryDirectory(dir=root) as d:
            staged = Path(d) / "splits"
            staged.mkdir()
            unpack(archive, staged)
            names = splits(staged)
            (staged / ".ready").write_text(
                json.dumps(
                    {
                        str(p.relative_to(staged)): digest(p)
                        for p in staged.rglob("*.tsv")
                    }
                )
            )
            replace_verified(staged, out)
            return names
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        raise RuntimeError(
            f"Verified agreed labels required. Place the official ZIP at {archive} and retry. The pinned Hugging Face JSONs are all-label splits. For image checks use python check_fallback.py. Cause: {e}"
        ) from e


def verified_images(root, names, *, full=False, known=None, stats=None):
    """Verify new or changed images. Fast-path only previously decoded files."""
    found = {}
    try:
        old = json.loads((root / ".ready").read_text())
    except (OSError, ValueError):
        old = {}
    if not isinstance(old, dict):
        old = {}
    if full:
        old = {}
    if known is not None:
        old = known
    for p in root.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file():
            found.setdefault(p.name, []).append(p)
    good = {}
    for name in sorted(names):
        paths = [
            p
            for p in found.get(Path(name).name, [])
            if p.as_posix().endswith("/" + name)
        ]
        if len(paths) > 1:
            raise ValueError(f"Ambiguous image {name}")
        if not paths:
            continue
        p = paths[0]
        stamp = [str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns]
        hit = old.get(name) == stamp
        if hit or checked_image(p):
            if stats is not None:
                stats["verification_hits" if hit else "images_verified"] += 1
            good[name] = stamp
    return good


def stage_links(source, manifest, stage):
    for name, stamp in manifest.items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(source / stamp[0], target)


def prepare_downloads(
    root=Path("data"), allow_download=False, images=True, *, stats=None, full=False
):
    root = Path(root)
    (root / "downloads").mkdir(parents=True, exist_ok=True)
    names = ensure_splits(root, allow_download)
    if not images:
        return
    excluded = root / "exclude.txt"
    if excluded.exists():
        ids = set(excluded.read_text().splitlines())
        names = {
            str(Path(s))
            for task in "AB"
            for i, s in read(task, root / "splits")[["image_id", "image"]].values
            if i not in ids
        }
    if not names or any(Path(s).is_absolute() or ".." in Path(s).parts for s in names):
        raise ValueError("Invalid image paths")
    out = root / "raw"
    stats = {} if stats is None else stats
    stats.update(
        processed=len(names), images_verified=0, verification_hits=0, images_repaired=0
    )
    good = verified_images(out, names, full=full, stats=stats)
    if len(good) == len(names):
        text = json.dumps(good, sort_keys=True)
        if not (out / ".ready").exists() or (out / ".ready").read_text() != text:
            atomic(out / ".ready", lambda p: p.write_text(text))
        return
    archive = root / "downloads" / FILES["raw"]
    staged = root / "raw-in-progress"
    staged.mkdir(exist_ok=True)
    stage_links(out, good, staged)
    links = {
        name: [name, *stamp[1:]]
        for name, stamp in good.items()
        if (staged / name).samefile(out / stamp[0])
    }
    known = verified_images(staged, names, known=links)
    needed = names - set(known)
    if needed and not archive.exists() and allow_download and not good:
        if shutil.disk_usage(root).free < 5_000_000_000:
            raise OSError("Free at least 5 GB for image preparation")
        try:
            fetch(archive)
        except requests.RequestException as e:
            print("Primary image download unavailable", type(e).__name__)
    if needed and archive.exists():
        try:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                unpack(archive, Path(tmp))
                source = verified_images(Path(tmp), needed, full=True)
                for name, stamp in source.items():
                    src = Path(tmp) / stamp[0]
                    atomic(staged / name, lambda p: os.link(src, p))
                    known[name] = [name, *stamp[1:]]
                needed -= set(source)
        except (tarfile.TarError, EOFError, ValueError):
            if not allow_download:
                raise
            print("Image archive invalid. Trying pinned QCRI files.")
    if needed and not allow_download:
        raise FileNotFoundError(
            f"{len(needed)} missing or invalid images. Supply {archive} or enable downloads."
        )
    for name in tqdm(sorted(needed), desc="Pinned QCRI images"):
        if shutil.disk_usage(root).free < 500_000_000:
            raise OSError("Insufficient free space")
        remote_image(name, staged / name)
        info = (staged / name).stat()
        known[name] = [name, info.st_size, info.st_mtime_ns]
    manifest = verified_images(staged, names, known=known)
    stats["images_repaired"] = len(names) - len(good)
    stats["images_verified"] += stats["images_repaired"]
    if len(manifest) != len(names):
        raise ValueError("Image validation failed")
    (staged / ".ready").write_text(json.dumps(manifest, sort_keys=True))
    replace_verified(staged, out)
