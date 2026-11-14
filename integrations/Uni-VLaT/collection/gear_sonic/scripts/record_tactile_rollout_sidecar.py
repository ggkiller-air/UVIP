"""Record calibrated tactile streams at 50 Hz without feeding them to a policy.

This sidecar is intended for no-tactile deployment rollouts.  It is strictly
read-only with respect to the robot: it only subscribes to the existing JuQiao
publisher and writes timestamped NPZ parts beside a deployment trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from gear_sonic.utils.inference.tactile_subscriber import (
    TACTILE_DEVICES,
    TactileSubscriber,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="192.168.123.164")
    parser.add_argument("--port", type=int, default=5558)
    parser.add_argument("--rate", type=float, default=50.0)
    parser.add_argument("--max-age-sec", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=500)
    return parser.parse_args()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> int:
    args = parse_args()
    if args.rate <= 0 or args.batch_size <= 0:
        raise ValueError("rate and batch-size must be positive")

    output = args.output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)

    created_wall_time_ns = time.time_ns()
    manifest = {
        "schema_version": 1,
        "created_wall_time_ns": created_wall_time_ns,
        "host": args.host,
        "port": args.port,
        "sample_rate_hz": args.rate,
        "max_age_sec": args.max_age_sec,
        "devices": list(TACTILE_DEVICES),
        "value_dtype": "uint8",
        "value_shape_per_device": [256],
        "semantics": "publisher-calibrated values; not policy input",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    subscriber = TactileSubscriber(
        args.host, args.port, max_age_sec=args.max_age_sec, ema_tau_sec=0.0
    )
    records: list[dict] = []
    part_index = 0
    total_samples = 0
    valid_samples = 0

    def flush() -> None:
        nonlocal records, part_index
        if not records:
            return
        count = len(records)
        arrays = {
            "wall_time_ns": np.asarray(
                [item["wall_time_ns"] for item in records], dtype=np.int64
            ),
            "monotonic_time_ns": np.asarray(
                [item["monotonic_time_ns"] for item in records], dtype=np.int64
            ),
            "valid": np.asarray([item["valid"] for item in records], dtype=np.bool_),
            "source_metadata_json": np.asarray(
                [item["metadata"] for item in records], dtype=np.str_
            ),
        }
        for device in TACTILE_DEVICES:
            arrays[device] = np.stack([item[device] for item in records])

        name = f"part_{part_index:06d}.npz"
        temporary = output / f".{name}.tmp"
        final = output / name
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, final)
        digest = hashlib.sha256(final.read_bytes()).hexdigest()
        with (output / "index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {"file": name, "samples": count, "sha256": digest},
                    sort_keys=True,
                )
                + "\n"
            )
        records = []
        part_index += 1

    period = 1.0 / args.rate
    deadline = time.monotonic()
    print(f"Recording read-only tactile sidecar to {output}", flush=True)
    try:
        while not stop:
            values = subscriber.read()
            metadata = subscriber.trace_metadata()
            valid = values is not None
            now_monotonic_ns = time.monotonic_ns()
            record = {
                "wall_time_ns": time.time_ns(),
                "monotonic_time_ns": now_monotonic_ns,
                "valid": valid,
                "metadata": json.dumps(_json_safe(metadata), sort_keys=True),
            }
            for device in TACTILE_DEVICES:
                record[device] = (
                    np.asarray(values[device], dtype=np.uint8).copy()
                    if valid
                    else np.zeros(256, dtype=np.uint8)
                )
            records.append(record)
            total_samples += 1
            valid_samples += int(valid)
            if len(records) >= args.batch_size:
                flush()

            deadline = max(deadline + period, time.monotonic())
            time.sleep(max(0.0, deadline - time.monotonic()))
    finally:
        flush()
        complete = {
            "closed_wall_time_ns": time.time_ns(),
            "samples": total_samples,
            "valid_samples": valid_samples,
            "parts": part_index,
            "schema_version": 1,
        }
        (output / "COMPLETE.json").write_text(
            json.dumps(complete, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        subscriber.close()
        print(
            f"Tactile sidecar complete: {valid_samples}/{total_samples} valid samples",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
