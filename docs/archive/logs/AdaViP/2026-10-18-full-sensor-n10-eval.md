# Stage0 full-sensor two-checkpoint evaluation (2026-10-18)

- User requested the two multi-task policies in ModelScope
  `ggkiller/Manifeel-ckpts1018/full_sensor_stage0_batch64_20261018`, each on all
  nine tasks with10 environments. Local code already pulled: `7660250`.
  Download pinned release revision `3977a9ec4f455ddd9135c8e63cdb7155a23b667d`
  directly with proxies unset. Store artifacts under
  `/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_20261018/`,
  exposed through `checkpoints/full_sensor_stage0_batch64_20261018` symlink.
- Initial GPU audit: eight RTX3090s; GPU6 idle4MiB/0%, GPU3 occupied1871MiB/0%,
  remaining devices18131–23694MiB. Use only physical GPU6, without CUDA ordinal
  remapping; retain unrelated jobs. No local training or dataset allocation.
  Four CPU threads/process, separate logs, saved EMA+normalizer, full inputs,
 100 diffusion steps,500 simulation steps, simulator seed100000/policy seed42.
- First epoch18 two-environment/eight-step smoke completed inference and wrote
  results, then exited139 during IsaacGym teardown. Preserve that attempt in
  `failed_before_teardown_fix/`; do not treat it as a successful process.
  Stage0 child now closes `runner.env` in `finally` and, after writing/flushing
  a successful report, uses the existing single-task evaluator's `os._exit(0)`
  workaround. Exceptions still propagate; no acceptance of failed rollouts.
  Added both success/failure exit regression cases; focused evaluation tests8passed.
- Reproducible launcher, commands, download metadata, individual rollout logs
  and reports live under
  `/data/wangzihao/outputs/manifeel/eval/full_sensor_stage0_batch64_n10_steps500_seed100000_20261018/`.
  Short preflights are excluded from formal summaries. Report exclusively
  `test/mean_score`;10-env screening is not the canonical50-env benchmark.
- Seed caveat: Stage0 entrypoint accepts `--policy-seed42`, but the pinned
  upstream runner subsequently calls `env.seed(100000)`, reseeding shared
  Python/NumPy/PyTorch RNGs before reset/inference. Both checkpoints use the
  identical sequence; do not describe policyseed42 as an independent inference
  RNG stream. No seed implementation/protocol changes made for this comparison.
- Both files downloaded at their advertised byte sizes and passed SHA256:
  epoch18 `49a268def03a064215c183947b68de25a3cf4facff4dc2243676c79875f4f67d`,
  latest `daf98e462c8ff8cec48993c37f78d5575a11cc5a43703626759df305bcd4686d`.
  Successful strict-EMA restores report epoch18/step19476/cursor0 and
  latest276completedepochs/step299000/cursor368. Both2-env8-step smokes and
  epoch18's10-env8-step capacity smoke exited0 after the cleanup fix. Focused
  evaluation/config tests16passed. Launched all18formal task/checkpoint runs;
  each checks GPU6availability before starting and records10-second GPU samples.
- User subsequently authorized all idle GPUs. The first formal launch was
  interrupted before any task report was produced; preserve its partial output
  under `interrupted_first_launch/` and exclude it. Relaunch with detached
  `setsid` coordinator: epoch18 onGPU3,latest onGPU6, one process/device,
  separate worker/task logs and10-second resource samples. GPU3 retained its
  existing1864MiB process; observed0%compute and~22GiB free, versus~5GiB for
  our10-env preflight/formal process. Leave all other allocations untouched.
- Full CPU-only repository suite:214passed,1skipped,3failures. All failures
  require missing `pih_quan_June06` or `sorting_quan_Aug8` training datasets;
  they are unrelated to Stage0 evaluation. Full tracebacks in
  `repository_tests.log`; no datasets downloaded and no unrelated tests changed.
- All18 formal child processes exited0; completed2026-10-18T13:47:49Z.
  Verified all18reports' checkpoint identities,epoch/step/cursor,EMA weights,
  rollout parameters and score quantization. Official `test/mean_score` results:

  | Task | Epoch18 | Latest (epoch276 snapshot) |
  | --- | ---: | ---: |
  | Peg Insertion | 4/10 | 3/10 |
  | USB Insertion | 1/10 | 1/10 |
  | Power Plug Insertion | 2/10 | 3/10 |
  | Gear Assembly | 2/10 | 2/10 |
  | Nut/Bolt Assembly | 1/10 | 3/10 |
  | Bulb Installation | 0/10 | 7/10 |
  | Peg Reorientation | 1/10 | 5/10 |
  | Object Search | 5/10 | 0/10 |
  | Ball Sorting | 9/10 | 6/10 |
  | Task macro mean | 27.78% (25/90) | 33.33% (30/90) |

- Latest is5.56percentage points higher in this10-env screening, not uniformly
  better: Bulb/Reorientation improve while Search/Sorting decline. Shared seeds
  are not independent repetitions; canonical50-env benchmark unchanged.
  Saved `results.csv`, `summary.json`, `report.md`, `final_audit.log` and final
  GPU snapshot in the run root. Convenience link alongside downloaded models:
  `checkpoints/full_sensor_stage0_batch64_20261018/eval_n10_steps500_seed100000/`.
  GPU3/GPU6 returned6MiB/0%; no evaluator/monitor processes remain, no OOM and no
  unrelated jobs terminated. Tracked whitespace check passed.
