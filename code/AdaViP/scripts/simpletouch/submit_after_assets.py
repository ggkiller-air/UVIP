"""Submit a bounded GPU preflight array, then gate six formal runs on success."""

import argparse
import json
import subprocess
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--teachers", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (args.teachers/"DOWNLOAD_COMPLETE.json").exists():
        raise RuntimeError("Teacher download/validation must complete before requesting GPUs")
    jobs = json.loads((root/"jobs.json").read_text()) if (root/"jobs.json").exists() else None
    if jobs and jobs.get("formal"):
        print(json.dumps(jobs, indent=2))
        return
    source = root/"source"
    subprocess.run(["sinfo","-N","-O","NodeList,Partition,StateCompact,Gres,GresUsed"],check=True)
    limits = []
    for partition in ("gpu","gpux"):
        info = subprocess.check_output(["scontrol","show","partition",partition],text=True)
        print(info, flush=True)
        value = re.search(r"\bMaxTime=(\S+)",info).group(1)
        if value == "UNLIMITED":
            limits.append(365*86400)
        else:
            days, clock = value.split('-') if '-' in value else ('0',value)
            h,m,s = map(int,clock.split(':'))
            limits.append(int(days)*86400+h*3600+m*60+s)
    common_minutes = min(limits)//60
    log = root/"slurm"
    log.mkdir(exist_ok=True)
    base = ["sbatch","--parsable","--array=0-5", f"--output={log}/%x_%A_%a.log"]
    script = str(source/"scripts/simpletouch/task.sbatch")
    debug = jobs["preflight"] if jobs else subprocess.check_output(base + [
                    "--account=overload","--qos=overload",f"--time={min(60,common_minutes)}",
                    "--job-name=st_uvip_preflight",script,str(root),"preflight"],text=True).strip().split(';')[0]
    # Write the receipt immediately so a partial submission is visible.
    jobs = dict(preflight=debug, formal=None, root=str(root))
    (root/"jobs.json").write_text(json.dumps(jobs,indent=2)+"\n")
    formal = subprocess.check_output(base + ["--account=yangyc","--qos=user_wangzihao",f"--time={common_minutes}",
                    "--dependency=afterok:"+debug,"--job-name=st_uvip_stage2",script,str(root),"train"],
                    text=True).strip().split(';')[0]
    jobs["formal"] = formal
    (root/"jobs.json").write_text(json.dumps(jobs,indent=2)+"\n")
    print(json.dumps(jobs,indent=2))


if __name__ == "__main__":
    main()
