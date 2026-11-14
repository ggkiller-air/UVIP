"""Submit two overload preflights and eight dependent formal USB experiments."""

import argparse
import json
import subprocess
from pathlib import Path

from scripts.manifeel.submit_partition_job import common_time_limit
from scripts.manifeel.train_usb_dropout import LAYOUTS, RATES, make_config
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    registry = args.output / "submissions.json"
    if registry.exists():
        raise FileExistsError(f"Inspect existing submissions before retrying: {registry}")
    limit, limits = common_time_limit()
    records = []

    def submit(layout, mode, output, rate=None, dependency=None):
        output.mkdir(parents=True, exist_ok=True)
        values = {"SOURCE": str(args.source.resolve()), "OUTPUT": str(output.resolve()),
                  "LAYOUT": layout, "MODE": mode}
        name = f"usb_{layout}_smoke" if mode == "smoke" else f"usb_{layout}_d{round(rate * 100):02d}_b8_e1000"
        if rate is not None:
            archive = args.archive / output.name
            cfg = make_config(layout, rate, output, archive)
            OmegaConf.save(cfg, output / "config.yaml")
            values.update(RATE=str(rate), GATE=str((args.output / "smoke" / layout).resolve()),
                          ARCHIVE=str(archive.resolve()))
        account, qos = ("overload", "overload") if mode == "smoke" else ("yangyc", "user_wangzihao")
        command = ["sbatch", "--parsable", "--partition=gpu,gpux", "--requeue",
                   f"--account={account}", f"--qos={qos}",
                   f"--time={'01:00:00' if mode == 'smoke' else limit}", f"--job-name={name}",
                   f"--output={output}/slurm-%j.out", f"--error={output}/slurm-%j.err",
                   "--export=ALL," + ",".join(f"USB_{key}={value}" for key, value in values.items())]
        if dependency:
            command.append(f"--dependency=afterok:{dependency}")
        command.append(str(args.source / "slurm/manifeel/train_usb_dropout.sbatch"))
        record = {"layout": layout, "mode": mode, "rate": rate, "output": str(output),
                  "partition_limits": limits, "command": command}
        records.append(record)
        if not args.dry_run:
            registry.write_text(json.dumps(records, indent=2) + "\n")
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            job_id = result.stdout.strip().split(";")[0]
            if not job_id.isdigit():
                raise ValueError(result.stdout)
            record["job_id"] = job_id
            registry.write_text(json.dumps(records, indent=2) + "\n")
        else:
            job_id = "DRY_RUN_GATE"
        print(json.dumps(record), flush=True)
        return job_id

    for layout in LAYOUTS:
        gate_id = submit(layout, "smoke", args.output / "smoke" / layout)
        for rate in RATES:
            name = f"usb_{layout}_drop{round(rate * 100):02d}_batch8_ep1000_seed42"
            submit(layout, "train", args.output / name, rate, gate_id)


if __name__ == "__main__":
    main()
