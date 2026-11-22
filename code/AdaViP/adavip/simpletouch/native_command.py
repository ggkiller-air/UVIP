"""Execute a pinned native utility using the standalone model import path."""

import os
from pathlib import Path
import runpy
import sys

from .native_imports import initialize

initialize()
root = Path(os.environ["SIMPLETOUCH_NATIVE"]).resolve()
script = (root/sys.argv[1]).resolve()
if not script.is_relative_to(root):
    raise ValueError("Native utility must belong to the pinned source tree")
if script == root/"scripts/univtac/cache_t3_latents.py":
    from rlinf.models.embodiment.openpi_pytorch.pi0_model import t3_cache_manifest
    from .shared_lock import cache_writer_lock
    # Only replace locking; native encoding, validation and manifest identities
    # remain unchanged. A killed writer leaves a lock requiring inspection.
    t3_cache_manifest.exclusive_t3_world_cache_lock = cache_writer_lock
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
