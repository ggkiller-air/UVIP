# Stage2 S2/S3/S4 encoder ablation evaluation

- Fast-forwarded `main` from `d78e75c` to `81579c0`; preserved existing
  independent-policy-RNG, paired-audit and native-teardown fixes. Tracked
  changes are backed up in the run root and a named Git stash; untracked
  files and pinned third-party dependencies remain intact.
- Direct ModelScope API confirms exactly12 snapshots: S2/S3/S4 x
  epochs20/50/100/200,63979228872bytes. Download to
  `checkpoints/stage2_encoder_ablation_t2_batch32_seed42_20261028/`, preserving
  strategy/checkpoints layout. All proxy variables unset and curl
  `--noproxy '*'`; HTTP/byte-count checks and atomic rename only, no checkpoint
  hash verification, as requested. Three concurrent downloads with isolated logs.
- Protocol:108 isolated task jobs/5400rollouts; nine canonical tasks,n50,
  max500steps,savedEMA/Normalizer,T2,full input,100DDPMsteps,no videos,
  environment seed100000 and independent policy generator42. Strictly load
  each real checkpoint and validate strategy/epoch/global_step before release.
  Reuse frozen E500 task embeddings; initial states and sensor observations
  compare against the preceding seed0 TransformerE50 references.
- GPU inventory:RTX3090x8,24576MiB each. GPU3/4/5 idle2MiB/0%;0/1/2/6 occupied
  ~24043MiB at22--26%;7 occupied11765MiB/0%. User authorized all idle GPUs.
  Queue requires no existing compute process and >=18000MiB free immediately
  before launch,one process/card. First two formal tasks provide capacity
  preflight before expansion;1h/task timeout,4CPUthreads/process,48GiB cgroup
  launch guard,OOM deferral. Unrelated jobs remain untouched.
- Durable downloader/preparation/coordinator started; readiness markers gate
  dispatch while other checkpoints download. Source snapshot is independent
  of later working-tree edits.108-job/12-model plan checked; synthetic validator
  checks cover strategy/epoch mismatch, incomplete truncation, early all-success
  completion,single-seed aggregation and withholding incomplete macro means.
- Run root:
  `/data/wangzihao/outputs/manifeel/eval/stage2_encoder_ablation_s234_e20_e50_e100_e200_n50_seed42_20261030/`.
  `status.json`,`preparation_status.json`,`download/`,isolated task logs,
  raw trajectories and CSV/JSON summaries persist here. Every validated
  completion updates `docs/manifeel_stage2_encoder_ablation_eval_20261030.md`
  and run-root `results.md`; report official `test/mean_score` and complete
  nine-task macro only. This is one evaluation seed,without seed SD.

- At05:19UTC, strict savedEMA loads passed for S4E20 and S2E20 (actual next_epoch21/global_step40800). First S4 Peg/USB n50 tasks passed bitwise initial-state/sensor comparison and advanced beyond step0. Capacity preflight passed; physicalGPU3/4/5 each dispatch one task, no rollout failures. Remaining snapshots continue downloading/checking automatically.

- CPU unit suite (`CUDA_VISIBLE_DEVICES=""`, `--capture=sys`): 3 failed, 275 passed, 1 skipped, 5 warnings in 157.95s (0:02:37). See run-root `pytest_cpu.log` / `test_result.json`. Initial unrestricted run had265passed/13failed/1skipped: ten CUDA RNG-state failures on occupiedGPU0 and three missing-dataset launcher checks. CPU rerun avoids touching occupied GPUs; GPU rollout preflight is validated separately.

- User changed all unfinished work to env10 and explicitly retained completed
  env50 scores; future evaluations default to env10 unless stated otherwise.
  Preserve32 validated n50 reports/1600rollouts. Stop/archive only our3
  unfinished n50 processes and restart those plus73pending tasks at n10:
  76remaining tasks/760rollouts,2360planned completed rollouts in total.
  Prior plan/controller/results/status preserved in `protocol_history/`;
  interrupted trajectories remain under `interrupted_n50/`. All12downloads
  and strict checkpoint checks had completed before the protocol change.
- Resume dispatcher396675 onGPU3/4/5,RTX3090x8/24576MiB; those three were
  idle2MiB/0% before relaunch. OtherGPU0/1/2/6 remain ~24043MiB/35--36%,
  GPU7~11765MiB/0%,unrelated jobs untouched. New commands explicitly use
  `--n-test 10` and matching archived n10 initial-state/sensor references;
  completed n50 reports keep their original budgets and references.
- The live S0--S4 table now includes original Stage2 Transformer S0 archived
  env10 E20/50/100/200 and four empty S1 rows; no S0/S1 rollout was launched.
  Each task cell labels actual n. Nine-task macros use equal task scores,
  including mixed-budget rows,never success counts divided by a global n.
  `AGENTS.md` records the user's env10 preference and the shared evaluation
  entrypoint defaults to10,while explicit other counts remain supported.
- Verification:20 focused evaluation/paired/Stage2 tests pass in14.22s;
  mixed-budget regression verifies task-equal macros,per-cell n,S0/S1 rows
  and incomplete-macro withholding. CLI defaults/explicit override and
  diff whitespace checks pass. ResumedGPU3/4/5 n10 tasks pass exact initial
  state/sensor comparison and advance to64/128/128steps,zero queue failures.
- Report formatting: all four S0 rows use green text/background and epoch
  groups have blank table rows. Updated the renderer and attached an
  idempotent presentation-only watcher for the running dispatcher's cached
  renderer; no task interruption or score change. Verified four highlighted
  rows,three separators,and unchanged underlying table text.

- Queue finished at 2026-10-30T09:24:11.453957+00:00: state=complete, 108/108 tasks, 0 failures. Final table: `docs/manifeel_stage2_encoder_ablation_eval_20261030.md`.

- Added a separate Stage0 Teacher-selection table to the same report:
  E18/E276snapshot/E300/E400/E500 env10 and E300/E500/E600 paired env30.
  Verified72 original formal task reports,checkpoint identities,EMA,budgets
  and integer success counts. Records E500 EMA as selected Utility Teacher,
  separate from Stage2 S0; preserves the RNG/data-protocol caveats and source
  links. Stored the evidence/section in `teacher_selection_data.json` and
  `teacher_selection.md`; future report regeneration retains the section.

- User requested removal of the just-evaluated checkpoints. Deleted only
  S2/S3/S4 x E20/50/100/200 under the downloaded encoder-ablation prefix:
  12files,63979228872bytes (~63.98GB). Queue already complete108/108,no active
  tasks. Preserved all evaluation results,tables,raw trajectories and historical
  Stage0Teacher/Stage2S0 checkpoints. Exact deletion inventory and completion
  state: run-root `checkpoint_cleanup.json`.
