"""Exclusive writer locks for shared storage without kernel flock support."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket


@contextmanager
def cache_writer_lock(task_root):
    """Fail closed on an existing writer or a lock left by a killed process."""
    root = Path(task_root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root/".uvip-cache-writer.lock.d"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"Cache writer lock exists; inspect owner before retrying: {lock}") from error
    try:
        (lock/"owner.json").write_text(json.dumps(dict(
            hostname=socket.gethostname(), pid=os.getpid(), job=os.environ.get("SLURM_JOB_ID"))))
        yield lock
    finally:
        (lock/"owner.json").unlink(missing_ok=True)
        lock.rmdir()
