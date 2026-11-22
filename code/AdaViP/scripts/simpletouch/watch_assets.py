"""Wait on the current download, then test frozen code and submit guarded runs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--teachers", type=Path, required=True)
    parser.add_argument("--download-pid", type=int, required=True)
    args = parser.parse_args()
    root, teachers = args.root.resolve(), args.teachers.resolve()
    source = root/"source"
    def status(phase, **extra):
        record = dict(phase=phase, timestamp=time.time(), pid=os.getpid(), **extra)
        pending = root/"coordinator.tmp"
        pending.write_text(json.dumps(record,indent=2)+"\n")
        pending.replace(root/"coordinator.json")
        print(json.dumps(record), flush=True)
    status("waiting_for_verified_assets", download_pid=args.download_pid)
    while not (teachers/"DOWNLOAD_COMPLETE.json").exists():
        try:
            os.kill(args.download_pid,0)
        except ProcessLookupError:
            status("download_incomplete", reason="Downloader exited before validation; no GPU submitted")
            return
        time.sleep(60)
    try:
        status("checking_frozen_source")
        subprocess.run(["sha256sum","--check","source.sha256"], cwd=source, check=True)
        subprocess.run([sys.executable,"-m","pytest","-q",str(source/"tests/test_simpletouch_uvip.py")],check=True)
        subprocess.run([sys.executable,str(source/"scripts/simpletouch/audit_data.py"),
                        "--teachers",str(teachers),"--output",str(root/"data_audit.json")],check=True)
        subprocess.run([sys.executable,str(source/"scripts/simpletouch/submit_after_assets.py"),
                        "--root",str(root),"--teachers",str(teachers)],check=True)
        status("submitted", jobs=json.loads((root/"jobs.json").read_text()))
    except Exception as error:
        status("preparation_failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
