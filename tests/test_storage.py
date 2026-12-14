import os

import storage


def test_atomic_sync_uses_writable_file(tmp_path, monkeypatch):
    # Simulate a platform that rejects syncing a read-only handle.
    sync = os.fsync

    def require_write_access(fd):
        os.write(fd, b"")
        sync(fd)

    monkeypatch.setattr(os, "fsync", require_write_access)
    target = tmp_path / "log.json"
    storage.atomic(target, lambda path: path.write_text("complete"))
    assert target.read_text() == "complete"
