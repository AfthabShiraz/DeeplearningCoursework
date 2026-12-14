"""Persistent verification and frozen features. No labels or split membership."""

from contextlib import closing, contextmanager
import hashlib
from pathlib import Path
import sqlite3

import numpy as np
import torch

from downloads import checked_image
from storage import digest

DB = Path("cache/images/shared.sqlite3")
BATCH = 64


@contextmanager
def database():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB, timeout=30)) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS verified(
          path TEXT PRIMARY KEY, size INTEGER, modified INTEGER, sha TEXT);
        CREATE TABLE IF NOT EXISTS features(
          encoder TEXT, sha TEXT, vector BLOB, checksum BLOB, PRIMARY KEY(encoder,sha));
        CREATE TABLE IF NOT EXISTS migrated(old_key TEXT PRIMARY KEY, content_key TEXT);
        """)
        yield db


def stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def verify(paths, *, full=False, repair=None, stats=None, prevalidated=False):
    """repair must validate the temporary download before atomically publishing it."""
    stats = stats if stats is not None else {}
    stats.update(images_verified=0, verification_hits=0, images_repaired=0)
    hashes = {}
    with database() as db:
        for path in dict.fromkeys(paths):
            name = path.as_posix()
            previous = db.execute(
                "SELECT size,modified,sha FROM verified WHERE path=?", (name,)
            ).fetchone()
            info = stamp(path) if path.is_file() else None
            if not full and previous and info == previous[:2]:
                hashes[path] = previous[2]
                stats["verification_hits"] += 1
                continue
            if not info or (not prevalidated and not checked_image(path)):
                if repair is None:
                    if not info:
                        raise FileNotFoundError(
                            f"{path} missing. Enable downloads to repair."
                        )
                    raise ValueError(
                        f"Invalid image {path}. Enable downloads to repair."
                    )
                repair(path)
                info = stamp(path)
                stats["images_repaired"] += 1
            sha = digest(path)
            if info != stamp(path):
                raise RuntimeError(f"Image changed during verification: {path}")
            hashes[path] = sha
            db.execute(
                "INSERT OR REPLACE INTO verified VALUES(?,?,?,?)", (name, *info, sha)
            )
            stats["images_verified"] += 1
            if stats["images_verified"] % BATCH == 0:
                db.commit()
        db.commit()
    return hashes


def allow_migration(old_key, content_key):
    """Never associate an old, timestamp-only snapshot with two different contents."""
    with database() as db, db:
        db.execute("INSERT OR IGNORE INTO migrated VALUES(?,?)", (old_key, content_key))
        return (
            db.execute(
                "SELECT content_key FROM migrated WHERE old_key=?", (old_key,)
            ).fetchone()[0]
            == content_key
        )


def checksum(version, sha, blob):
    return hashlib.sha256(version.encode() + b":" + sha.encode() + blob).digest()


def features_for_rows(paths, hashes, version, encoder, stats, seed=None):
    """Fetch by content, batch only misses and return rows in the original order."""
    stats.update(features_reused=0, features_encoded=0, features_imported=0)
    result = np.empty((len(paths), 512), dtype="<f4")
    rows = {}
    for i, path in enumerate(paths):
        rows.setdefault(hashes[path], []).append(i)
    with database() as db:
        missing = []
        for sha, indices in rows.items():
            rec = db.execute(
                "SELECT vector,checksum FROM features WHERE encoder=? AND sha=?",
                (version, sha),
            ).fetchone()
            if rec and len(rec[0]) == 2048 and checksum(version, sha, rec[0]) == rec[1]:
                vector = np.frombuffer(rec[0], dtype="<f4")
                if np.isfinite(vector).all():
                    result[indices] = vector
                    stats["features_reused"] += len(indices)
                    continue
            missing.append(sha)
        if missing and seed is None and encoder is None:
            raise RuntimeError(
                f"{len(missing)} missing or damaged feature vectors. Enable extraction explicitly or supply a cache."
            )
        for start in range(0, len(missing), BATCH):
            batch = missing[start : start + BATCH]
            positions = [rows[k][0] for k in batch]
            vectors = (
                seed[positions]
                if seed is not None
                else encoder([paths[i] for i in positions])
            )
            if vectors.shape != (len(batch), 512) or not torch.isfinite(vectors).all():
                raise ValueError("Encoder must return one finite 512-vector per image")
            array = vectors.detach().cpu().numpy().astype("<f4", copy=False)
            with db:
                for sha, v in zip(batch, array):
                    blob = v.tobytes()
                    db.execute(
                        "INSERT OR REPLACE INTO features VALUES(?,?,?,?)",
                        (version, sha, blob, checksum(version, sha, blob)),
                    )
                    result[rows[sha]] = v
            if seed is None:
                stats["features_encoded"] += len(batch)
                stats["features_reused"] += sum(len(rows[k]) - 1 for k in batch)
            else:
                stats["features_imported"] += len(batch)
                stats["features_reused"] += sum(len(rows[k]) for k in batch)
    return torch.from_numpy(result)
