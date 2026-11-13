# L1 dropout10 and Stage1 Future env10 evaluation

- User requested all25 ModelScope checkpoints: L1 dropout10 plus Future B/C/D/E,
  eachE20/40/60/80/100. Direct API inventory confirms127223674759bytes. Preserve
  all published paths under project `checkpoints/`; proxy variables removed and
  curl `--noproxy '*'`, resumable partial files, HTTP/size checks and atomic rename.
- Initial RTX3090x8 inventory:24576MiB/card; GPU3/4/5 idle2MiB/0%,0/1/2/6
  occupied24043MiB/~34--35%,GPU7occupied11765MiB/0%. UseGPU3/4/5 only,
  one process/card, recheck no compute PIDs and>=18000MiBfree before launch.
  Keep unrelated jobs untouched. No training.
-25models x9tasks x10env=225jobs/2250rollouts. All downloads must complete
  before GPU dispatch. Protocol: savedEMA/normalizer, full input,T2,horizon16,
  action8,100DDPMsteps,max500steps,no videos,environment seed100000,
  independent policy RNG42 and bitwise initial state/sensor audit against prior
  env10 references. Report official `test/mean_score`,complete9-task macros only.
- Isolated inference source preserves existing local paired-evaluation fixes.
  Future reference mainad18ec7 confirms unchanged L1 inference architecture;
  auxiliary heads/targetEMA are training-only. L1 dropout source initially
  absent; user pushed branch `experiment/single_task_teacher_batch8_20261030`
  at20c6596. Copied its exact dropout module and matching workspace to snapshot.
  Training is90%full/10%uniform nine-removal masks; full-input inference follows
  original L1 path. Working-tree user edits remain untouched.
- Root: `/data/wangzihao/outputs/manifeel/eval/l1_dropout10_future_k4_batch32_env10_steps500_20261101/`.
  Manifest,source/provenance,plan,strict checkpoint checks,download/per-task logs,
  raw trajectories,status,CSV/JSON persist there. Append L1 results to
  `docs/manifeel_stage2_encoder_ablation_eval_20261030.md`; create Future report
  `docs/manifeel_stage1_future_prediction_eval_20261101.md`.
- Initial available disk128631095296bytes leaves~1.4GB after checkpoints;
  monitor free space,retain checkpoints and all previous artifacts. Historical
  env10 archives need~0.5MB/task; this run uses no videos. Dispatch also requires
  >=1GiBfree. Do not delete unrelated files to recover capacity.

- First B/C/D E20 strict savedEMA checks passed: epoch20/global_step44560,
  batch32/E100,Futureoffset4,correct branch identity. Runtime metadata extraction
  now also accepts legacy minimal configs;31focused tests passed/1CUDA skip
  in22.97s. Synthetic225-job aggregation, incomplete-mean withholding, historical
  preservation and invalid-checkpoint/early-rollout rejection passed.

- All five E20 branches passed actual savedEMA/normalizer loads. Direct
  downloads resumed from preserved partials with6parallel streams; no duplicate
  destination files. Validated checkpoint files are fsynced and advised
  POSIX_FADV_DONTNEED after CPU checks so download page cache does not occupy
  the coordinator's48GiB cgroup capacity guard. Original checkpoints remain.

- Before any GPU launch, updated inherited1GiB fixed disk guard to512MiB
  reserve plus a declining256MiB remaining-result budget. Historical27-job
  archives total14MiB, so225jobs need~117MiB; the budget exceeds twice that.
  Non-reserved available-space forecast is~1GB; no unrelated artifact deleted.
  Restarted only the waiting coordinator,0active/0completed; per-run lock retained.

- All25direct transfers completed,127223674759bytes; exact destination sizes
  and directory layout checked. All25strictEMA/normalizer/config checks passed.
  GPU3/4/5 remained idle2MiB/0% before launch. Three formal B E20 env10 tasks
  passed bitwise initial-state/sensor audits,completed500steps and validated
  official metrics/raw archives;3/225complete,0failures. Three-card capacity
  preflight passed,~5.1GiB/card. Scores are already written to Future report.
- Observed non-root f_bavail fluctuating below1GB while f_bfree stayed~660GB.
  Process filesystem/effective UID is0; corrected capacity accounting to f_bfree
  for root,f_bavail otherwise. Keep512MiBreserve+256MiBremaining-result budget.
  Held new dispatch while the initial3formal tasks completed,then restarted
  only the idle coordinator and revalidated/preserved all3results; no rollout
  interrupted or rerun. New jobs resume onGPU3/4/5; unrelated jobs untouched.

- Queue finished at 2026-11-01T09:02:58.197156+00:00: state=complete, 225/225 tasks, 0 failures.

## Degradation audit after the completed225-job evaluation

- All225tasks completed,0failures. New dropout best18.89% versus original
  L1E50env1044.44%; each Future group best25.56%. Existing rows retain all epochs.
- Checked oldL1E50,newdropoutE20,newFutureBE20: same training manifest,
  all48saved normalizer tensors exactly equal. All frozen language embedding
  archives identical. Original/new core L1 encoder and action policy source
  are identical. Batch64->32,cosine budget500->100epochs,plus new objectives
  are simultaneous changes; no matched pureL1batch32/E100control exists here.
- Bounded control on idleGPU3(RTX3090,2MiB/0% before launch): old L1E50
  through this run's frozen evaluator,object_search,EMA,env10,500steps,paired
  reference,same seeds/embedding. Score1.0(10/10),272steps,all first-success
  steps match historical results. Raw trajectory arrays exactly equal=True.
- Evidence and exact control command: run-root `diagnostics/control.json`,
  `diagnostics/training_degradation_audit.json`,isolated log/output. This checks
  the shared evaluation path on one diagnostic task; it does not isolate the
  training cause or prove every new training implementation is correct.
