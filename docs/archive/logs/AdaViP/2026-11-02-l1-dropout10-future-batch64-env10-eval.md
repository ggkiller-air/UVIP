# L1 dropout10 / Future k4 batch64 env10 evaluation

- User authorized direct downloads without proxies, env10, all idle GPUs,
  and deletion of downloaded checkpoints as needed for capacity. No training.
- API inventory on 2026-11-02: 12 checkpoints, 61,021,758,990 bytes.
  L1 dropout10 E50/E100; Future B/C E50/E100/E200; D/E E50/E100.
  Preserve this inventory; no substitutions from the prior batch32/E100 series.
- RTX3090 x8, 24576MiB/card: GPU4/5 idle2MiB/0%; GPU0/1/2/6 occupied
  ~24043MiB/~30%, GPU3 occupied8782MiB/4%, GPU7 occupied11765MiB/0%.
  Query all8 before each launch; require no compute PID and >=18000MiBfree.
  One process/card, separate logs; leave unrelated jobs untouched.
- Root: `/data/wangzihao/outputs/manifeel/eval/l1_dropout10_future_k4_batch64_env10_steps500_20261102`.
  Persistent downloads: `/data/wangzihao/checkpoints/modelscope/Manifeel-ckpts1018/`.
  Initial filesystem non-root availability~89GB; twelve files~61GB fit.
  Stream downloads/checks/evaluation; retain downloaded files while capacity permits.
- Reuse isolated validated prior L1/dropout inference and paired-evaluation source,
  copied into this run. Preserve repository working-tree edits. Strictly load saved
  EMA/normalizer, validate branch/epoch/batch64/E500/T2/horizon16/action8/DDPM100
  before GPU dispatch. Capture exact checkpoint configs/metadata in checks.
- 108 jobs/1080rollouts: 9tasks x env10, max500steps, full inputs, no videos,
  environment seed100000 and independent policy generator42. Initial state and
  sensors must match historical env10 references bitwise. Report official
  `test/mean_score`; withhold macro until all9tasks finish. Keep new batch64 report
  separate at `docs/manifeel_l1_dropout10_future_batch64_eval_20261102.md`.

- Synthetic reporting checks passed for incomplete-macro withholding and complete
  nine-task aggregation; orchestration scripts compile. First5strict checkpoints
  also match expected global_step=1114*epoch for this batch64 dataset protocol.
- GPUs3/4/5 subsequently freed; first2formal env10 rollouts passed capacity
  preflight, queue expanded to3cards. First3initial-state/sensor audits are bitwise
  equal to historical env10 references. L1dropoutE50 first2validated tasks:
  Peg3/10,USB1/10. No queue failure at this milestone.
- Own checkpoint cache release excludes actively loaded checkpoints and runs
  only above40GiB cgroup usage; launches retain48GiB guard within64GiB cgroup.
  Low-space monitor deletes only this run's fully evaluated9-task checkpoint
  files below10GiB non-root free; records each deletion, keeps all evidence.

- All12direct downloads complete,61,021,758,990bytes; every destination size and all12strictEMA/normalizer/config/global-step checks verified. No checkpoint deletion required. At 2026-11-02T07:44:51.034827+00:00, 18/108tasks validated,0failures,3active onGPU3/4/5. User requested ending conversation waiting; coordinator2507066 and resource/cache monitors continue detached, reports update automatically. Stopped only the conversation watcher.

- Queue finished at 2026-11-02T09:35:36.807407+00:00: state=complete, 108/108 tasks, 0 failures.

## E200 extension after the completed initial queue

- User requested L1 and Future E E200. Direct root/subdirectory inventories and
  an E200 HEAD probe showed Future E absent/HTTP404; latest commit described
  L1 dropout and Future D E200. User explicitly confirmed `D_future_vt_raw`.
- Add L1dropoutE200 (5,009,137,127bytes) and FutureDE200 (5,046,834,982bytes),
  direct/no-proxy/resumable downloads; initial12 remain intact. Two new models
  add18env10 tasks/180rollouts, for14models/126tasks total. Available~29GB
  before extension, enough for the new10,055,972,109bytes without deletion.
- Prelaunch RTX3090x8/24GiB: GPU3/4/5 idle2MiB/0%;0/1/2/6occupied~24GB
  at33--35%,GPU7occupied~11.8GB/0%. Retain all-idle-GPU scheduling and
  leave existing jobs untouched. Same EMA/normalizer/full-input paired protocol;
  require batch64/E500/epoch200/global_step222800 and branch identity before
  release. Strictly restored checkpoints gate GPU dispatch individually.
- Archived prior plan/inventory/status/summary/results under run-root
  `extensions/e200_l1_D/before/`. Reporting checks confirm all108old task results
  and12complete macros identical; only2new macros withheld until completion.
  Renderer now derives totals/inventory from the plan. Background coordinator
  restarted with completed results revalidated and preserved; new downloads,
  preparation and resource/capacity monitors detached. Per user preference,
  no conversation waiting loop; the same report updates automatically.

- Queue finished at 2026-11-02T10:14:46.718760+00:00: state=complete, 126/126 tasks, 0 failures.

## Stage1 selection and seed audit

- Reconfirmed126/126complete/0failures. Matched E50 checkpoint reads establish
  identical data manifest,48exact normalizer tensors,55700optimizer/EMA steps
  and identical per-task cumulative sample counts for originalL1/dropout/FutureD;
  batch64/E500/AdamW/warmup match. Saved audit/config differences under
  `diagnostics/stage1_selection_20261102/`. Core inference/data source and frozen
  embedding archives match; this does not prove absence of training bugs.
- User identifiesL0 as selected historicalE500. Actual checkpoint EMA probability
  buffer confirms0.8full +9x0.022222removals, learned missing tokens; L0 is not
  a no-dropout control. L1dropout uses0.9full/zeroed missing representations.
- Runner seeds the whole vector environment once, not per-env seed100000+i;
  policy uses independentGenerator42. env10/50 need not be nested conditions.
  No seed/environment selection or new GPU experiment executed.
- Wrote `docs/manifeel_stage1_selection_review_20261102.md`: recommend retaining
  originalL1E50EMA for full-input Stage1, without Future/dropout, supported by
  existing env50 E50/E20045.56%/42.44%. Data-size and mask/objective interference
  remain hypotheses, not established causes. Retain historical Stage2 label
  provenance and validate OOD masking separately before using L1 Utility labels.
