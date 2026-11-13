# Stage2 env10 selection launch

- User authorized all19 downloaded Stage2 checkpoints, plus Tabero DP Stage1
  E150 EMA under the same official minicase_k09 environment. No large-scale
  evaluation is authorized by this launch; results select tomorrow's models.
- Fast-forwarded main from b9fb25e to1a118dd. Existing local modifications and
  untracked files retained. Frozen evaluation source and persistent queue:
  `/data/wangzihao/outputs/uvip_selection_env10_20261106/`.
- Grid: ManiFeel8×9×10=720, Tabero DP6×9×2×10=1080 including Stage1 E150,
  VTLA6×9×2×10=1080;288 jobs/2880rollouts. Every normal policy failure counts.
  Taskwise checkpoint selection uses success counts; Tabero combines Firm and
  Gentle for one checkpoint per task and displays both separately. Ties choose
  the earlier checkpoint. Per-task selection waits for all candidates.
- GPUs0–3 were idle RTX3090/24GiB; GPUs4–7 had unrelated ~24GiB jobs and were
  left untouched. Scheduler checks all GPUs and admits additional devices
  only after they become idle (<500MiB, <10% utilization). GPU0 hosts VTLA;
  remaining free GPUs run independent environment workers. Persistent jobs,
  per-attempt logs, atomic status, coordinator supervision, and bounded worker
  retries allow unattended execution. Never kill unrelated GPU jobs.
- Tabero runs the previously verified Sim5.1/Labv2.3.0 source/physical assets,
  minicase contact bindings, k0.9/threshold1.0, native13D hybrid controller,
  300-step cap and8-step continuous success criterion. DP retains H16/To2/Ta8
  andDDPM100/EMA; VTLA uses original transforms/normalizer, H50/Ta10, noEMA,
  strictly restores all48delta leaves over the original Field+FS Teacher.
- ManiFeel uses L1/S0 stage2 loader, EMA/H16/To2/Ta8/DDPM100,500steps,
  environment seed100000 and independent policy seed42, full sensors, and
  official test/mean_score. Uses the exact training-matching embedding archive
  c9d5239a... as allowed by the user after the audit, rather than requiring
  bitwise agreement with the historical Stage1 embedding archive.
- Runtime fixes: installed diffusers0.32.2 without dependency changes in the
  Sim5.1 environment; explicitly move DP scheduler timesteps to the policy
  device in Stage1 and Stage2 inference (same setting as the old validated
  Stage1 runner). Updated both local source and frozen runtime. Queue module
  renamed coordinator.py to avoid shadowing Python queue. ManiFeel entrypoint
  permits the scheduler-created attempt directory but rejects existing result
  files. DP exceptions flush tracebacks then exit without hanging in simulator
  teardown. Failed initial attempts produced no policy results and were kept.
- First completed validations: ManiFeel E20 peg_insertion5/10 and
  usb_insertion5/10; VTLA step5000 task0Firm10/10, finite native inputs/actions,
  verified minicase contact and nonzero measured force. Tabero DP Stage1 E150
  task0Firm completed10/10 in the verified Sim5.1/minicase/k0.9/threshold1.0
  runtime. Stage2E20 strictly restored and produced its first finite8×13 action
  chunk in a real10-env rollout; its full first batch gates remaining Stage2.
- Live results: root `/root/Project/UVIP/docs/archive/reports/Rollout_results.md`, independent REPORT.md,
  summary.csv, status.json, selected_checkpoints.json and protocol.json in the
  run directory. Historical Stage1/Teacher results remain separately labeled.
