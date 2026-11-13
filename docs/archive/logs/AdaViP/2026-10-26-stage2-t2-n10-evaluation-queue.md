# Stage2 Transformer / MLP, ten-checkpoint n10 evaluation queue

- User authorized all ten downloaded checkpoints, ten environments per task.
  Planned 90 isolated task processes / 900 rollouts: Transformer and MLP,
  epochs 20/50/100/200/300, all nine canonical ManiFeel tasks.
- Protocol: saved EMA and normalizer, full sensor input, T=2, horizon16,
  eight-step action chunks, saved 100 DDPM inference steps, 500 simulator
  steps, n_test=10, no videos, simulator seed100000 and independent CUDA
  policy generator42. `--paired-audit` records per-environment states,
  actions, rewards and success, and validates official `test/mean_score`.
  These are n10 evaluations, not the canonical n50 benchmark. Independent
  policy RNG and initialization guards differ from the legacy unpaired n10 run.
- GPU snapshot before launch: RTX3090 x8, each24576MiB. Physical GPU3/6 idle
  at5/4MiB and0%; GPUs0/1/2/4/5/7 have unrelated allocations and are not used.
  Started one actual formal task per approved GPU as the capacity preflight,
  without additional preflight episodes. First tasks are Transformer E20 and
  MLP E20 Peg Insertion. Both reached policy inference with ten environments,
  using about5GiB per process and advancing their500-step progress bars.
- After both initial formal tasks complete and pass report/rollout checks,
  the coordinator allows at most two processes per GPU, with15-second launch
  spacing and8500MiB free-memory guard. Uses four CPU threads per process,
  a48GiB cgroup-memory launch guard, and30-minute per-task timeout. First
  failure stops new dispatch; active tasks may finish and retain their results.
- Frozen local code/config/scripts at main `d78e75c` plus existing local
  evaluation fixes. Saved source hashes, Git diff, pinned submodule revisions,
  checkpoint manifest and frozen E500 task-embedding archive. Queue uses the
  frozen source; third-party dependencies remain linked at their pinned local
  revisions. No checkpoint conversion, training, or unrelated-job termination.
- Detached coordinator PID2949441 started2026-10-26T08:37:42UTC. Persistent
  run root: `/data/wangzihao/outputs/manifeel/eval/stage2_t2_10ckpt_n10_steps500_20261026/`.
  `plan.json` contains all90 jobs; `status.json` tracks active/pending/completed
  work; `events.jsonl` records commands and exits; `resources.jsonl` samples
  GPUs. Per-task logs and reports are isolated. `results.md`, `summary.json`,
  `task_results.csv` and `results.json` update after each validated completion.
  Nine-task macro means are reported only after all nine tasks complete.

- At09:14UTC MLP E20 Ball Sorting failed during `policy.to(cuda:3)` with
  CUDA OOM after another process occupied about17.25GiB on GPU3. The queue
  stopped new dispatch and finished17/90 tasks at09:18UTC; all170 completed
  rollouts were retained. Transformer E20 completed all nine tasks (45.56%
  macro mean); MLP E20 has eight valid task reports, with Ball Sorting pending.
- Added coordinator recovery: revalidate/preserve completed results, archive
  partial attempts, sample free memory immediately before dispatch, require
  10000MiB free, and defer CUDA OOM retries with120-second GPU backoff. An
  isolated recovery simulation passed (preserve completed job; retry only
  unfinished work; skip low-memory GPU). The frozen inference source and
  evaluation protocol are unchanged. Original coordinator/state/results are
  backed up under `coordinator_history/`.
- User then explicitly requested stopping continuation. Terminated only this
  run's coordinator/evaluation processes and set `status.json` to
  `paused_by_user`, with17 completed /73 unfinished. No new completed results
  were added by the brief resume. At pause, GPU6 has unrelated PID2853182
  using11562MiB; the same PID also occupies GPU3. GPU5 has PIDs3211956 and
  3810338 using9332 and12584MiB despite sampled0% utilization. Left all
  unrelated GPU workloads untouched; no memory-exhaustion workload launched.

- User explicitly resumed the remaining queue after GPU3/6 became free.
  Verified both RTX3090 cards at7MiB/0% with24247MiB free before launch.
  Restarted detached coordinator PID2982764 at2026-10-26T11:17:03.365110+00:00.
  Retained17 validated completed tasks, queued73 unfinished tasks, maximum
  two processes/device on physicalGPU3/6. Retained the existing frozen
  protocol/source and OOM deferral/memory guards; unrelated jobs untouched.
