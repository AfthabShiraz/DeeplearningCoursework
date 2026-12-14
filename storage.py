from pathlib import Path
import torch, hashlib, os, uuid, json, shutil


def key(*items):
    return hashlib.sha256(
        json.dumps(items, default=str, sort_keys=True).encode()
    ).hexdigest()[:20]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uuid.uuid4().hex + path.suffix)
    try:
        writer(temp)
        # Some platforms require write access for fsync. Preserve the contents.
        with temp.open("r+b") as f:
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save(p, obj):
    p = Path(p)

    def write(t):
        torch.save(obj, t)
        with t.open("ab") as f:
            f.write(digest(t).encode())
        if p.exists() and valid(p):
            os.replace(p, str(p) + ".prev")

    atomic(p, write)


def valid(p):
    if p.stat().st_size < 64:
        return False
    with p.open("rb") as f:
        f.seek(-64, 2)
        size = f.tell()
        checksum = f.read()
        f.seek(0)
        h = hashlib.sha256()
        while size:
            b = f.read(min(size, 1048576))
            if not b:
                return False
            size -= len(b)
            h.update(b)
        return h.hexdigest().encode() == checksum


def load(p):
    # Only open trusted project-generated snapshots.
    found = False
    for file in (Path(p), Path(str(p) + ".prev")):
        if file.exists():
            found = True
            if valid(file):
                return torch.load(file, map_location="cpu", weights_only=False)
    if found:
        raise ValueError(f"No intact snapshot for {p}. Restore a backup.")


def csv(df, p):
    atomic(p, lambda t: df.to_csv(t, index=False))
