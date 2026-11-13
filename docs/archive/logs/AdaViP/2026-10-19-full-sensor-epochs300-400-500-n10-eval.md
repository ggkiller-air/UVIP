# Stage0 epochs300/400/500 rollout evaluation (2026-10-19)

- User requested downloading all artifacts from ModelScope
  `ggkiller/Manifeel-ckpts1018/full_sensor_stage0_batch64_epochs300_400_500_20261019`
  and evaluating each checkpoint on all nine tasks with10environments;
  authorized all idle GPUs and prioritized speed. Pinned remote revision
  `866b417b8caf2769ef2fb753420e209f606fb6ac`. Artifacts stored under
  `/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epochs300_400_500_20261019/`,
  exposed through matching `checkpoints/` symlink. Direct ModelScope HTTP,
  proxies unset, aria2 eight connections/file, all13release files including
  protocol/config/loss assets; independent SHA256 validation before inference.
- GPU preflight: RTX3090 GPUs3/4/6 idle2MiB/0%; leave GPUs0/1/2/5/7 allocations
  untouched. Three isolated10-env8-step capacity smokes, then at most two formal
  processes/device, four CPU threads/process. Epoch300/GPU3,400/GPU4,500/GPU6.
  Stagger15seconds between simulator launches sharing a GPU; require7500MiB
  free before launching. No local training, dataset loads or weight conversion.
- Preserve prior evaluation protocol: saved EMA+normalizer,full-input,
 100diffusion steps,500simulation steps,10env/task,simulator seed100000,
  policy-seed argument42. Upstream `env.seed` subsequently reseeds shared RNGs,
  so42is not an independent policy RNG stream. Use official`test/mean_score`,
  not info-window success_rate. Short preflights excluded from reported scores.
- Source caveat:epoch300 is original train/validation stage;epoch400/500 use
  all-data continuation including the former validation split,validation disabled,
  original train-only normalizer frozen. Do not describe their training protocol
  as identical or infer rollout success from the bundled training-loss plot.
- Reproducible detached coordinator,task commands,process logs,10-second GPU
  samples,download audit and incremental CSV/JSON/Markdown summaries:
  `/data/wangzihao/outputs/manifeel/eval/full_sensor_stage0_batch64_epochs300_400_500_n10_steps500_seed100000_20261019/`.
  Reuse existing Stage0 teardown fix; no new tracked code changes for this run.
- All13release files independently verified:checkpoint300/400/500 byte sizes
 5008127030/5008128630/5008128630;SHA256 matches remote manifest. Strict EMA
  restore verified epoch/globalstep/cursor300/324600/0,400/436000/0,
 500/547400/0. Three10-env8-step smokes exited0;focused evaluation/config
  tests16passed. Formal rollout ran13:50:21–14:12:15UTC (~21m53s),six processes
  concurrently on three cards;27/27children exited0,no OOM or unrelated kills.

  | Task | Epoch300 | Epoch400 | Epoch500 |
  | --- | ---: | ---: | ---: |
  | Peg Insertion | 3/10 | 1/10 | 1/10 |
  | USB Insertion | 1/10 | 1/10 | 1/10 |
  | Power Plug Insertion | 2/10 | 3/10 | 3/10 |
  | Gear Assembly | 1/10 | 1/10 | 2/10 |
  | Nut/Bolt Assembly | 4/10 | 4/10 | 2/10 |
  | Bulb Installation | 5/10 | 6/10 | 8/10 |
  | Peg Reorientation | 5/10 | 6/10 | 5/10 |
  | Object Search | 0/10 | 0/10 | 0/10 |
  | Ball Sorting | 5/10 | 7/10 | 6/10 |
  | Task macro mean | 28.89% (26/90) | 32.22% (29/90) | 31.11% (28/90) |

- Epoch400 is highest in this10-env screening;epoch500 does not improve the
  nine-task mean despite higher Bulb score. Shared evaluation seeds are not
  independent repeats;small differences do not establish a statistically
  significant ranking. No change to canonical50-env benchmark.
- Final audit revalidated all27checkpoint/task identities,metadata,EMA,10env,
 500steps,and total success counts. GPU3/4/6peak sampled memory10777/10777/
 10785MiB;all returned2MiB/0%,no evaluator/monitor processes remain.
  Results/reproduction files:run-root`report.md`,`results.csv`,`summary.json`,
  `download_audit.json`,`final_audit.log`,`commands.jsonl`,per-task logs,
  GPU samples and final snapshot. Convenience link alongside downloaded models:
  `checkpoints/full_sensor_stage0_batch64_epochs300_400_500_20261019/eval_n10_steps500_seed100000/`.
