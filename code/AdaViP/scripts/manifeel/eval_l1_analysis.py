#!/usr/bin/env python3
"""Run native paired L1 evaluation with audited analysis hooks."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--analysis-mode", required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--make-calibration", action="store_true")
    options, remainder = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remainder]
    # Isaac Gym must be imported before torch.
    import isaacgym
    from adavip.manifeel import full_sensor_evaluation
    from adavip.manifeel.l1_analysis_probe import L1AnalysisProbe

    path = Path(__file__).with_name("eval_full_sensor_checkpoint.py")
    spec = importlib.util.spec_from_file_location("native_evaluation", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    args = evaluator.parse_args()
    if not args.task_id or not args.paired_audit:
        raise ValueError("Analysis requires one task and paired-audit")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    original_loader = full_sensor_evaluation.load_evaluation_policy
    probes = []

    def load(*a, **kw):
        policy, cfg, metadata = original_loader(*a, **kw)
        probes.append(L1AnalysisProbe(policy, options.analysis_mode, options.calibration))
        return policy, cfg, metadata

    full_sensor_evaluation.load_evaluation_policy = load
    evaluator.evaluate_task(args)
    report = probes[0].save(args.output_dir, options.make_calibration)
    (args.output_dir / "ANALYSIS_COMPLETE.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
