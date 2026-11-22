# Original L1 dropout5: selected checkpoint upload and E199 continuation

- User corrected the intended run: continue the original nine-task experiment
  `l1_dropout05_batch64_ep1000_20261115_004502`, not the fresh stop100 run.
  Original latest records 199 completed epochs, 125 batches into E200,
  global step221811. Preserve the original E1000 schedule and total epoch cap.
- Uploaded original E20/E50/E80/E100/E150 to
  `https://www.modelscope.cn/models/ggkiller/UVIP/tree/master/ManiFeel/stage1/drop05`.
  Names are `epoch20.ckpt`, `epoch50.ckpt`, `epoch80.ckpt`, `epoch100.ckpt`,
  `epoch150.ckpt`; total25045698371bytes. All5 committed and remote paths/sizes
  verified at10:52CST. Existing remote paths were unchanged.
- Transport used the authenticated ModelScope HTTPS SDK with every proxy
  environment variable removed. No independent hash scan; only SDK-required
  upload digest handling. Manifest, logs and SUCCESS.json are under
  `/data/wangzihao/outputs/modelscope_uploads/UVIP_ManiFeel_stage1_drop05_20261116/`.
- After upload completion, submitted formal continuation513918 at10:52:24CST,
  yangyc/user_wangzihao, gpu/gpux,1H200/32CPUs/384GiB,48h,Requeue=1.
  Reused original frozen source, launch config, successful same-source GPU
  preflight and resume-aware wrapper. No new initialization or schedule reset.
  Existing wrapper restores model/EMA/optimizer/RNG/batch cursor and retains
  its16% passive GPU memory floor and allocation-local GPU telemetry.
- Original output remains
  `/data/wangzihao/experiments/manifeel/l1_dropout05_batch64_ep1000_20261115_004502/runs/l1_dropout05_batch64_ep1000_seed42/`.
  Future fixed saves retain the original schedule E200/E250/.../E1000 plus
  rolling latest and external archives. All earlier checkpoints remain.
- Resume input was preserved via a hard link at
  `evidence/resume_20261116/resume_step221811.ckpt` under the experiment root.
  Submission command, scheduler snapshots and receipt are in that evidence
  directory. Job started at10:52:48CST onserver30 physical H200 GPU5,
  UUID `GPU-51785f8e-38bb-892f-df2a-4c79da4e223f`. Allocation-local startup
  query showed143771MiB total,0MiB used,0%utilization and no compute processes;
  subsequent memory-floor telemetry reached16.17%. Frozen source and IPC
  startup checks passed; runtime logged32trainerCPUs and original stage0 flags.
  New `workspace_ready` confirms successful checkpoint restoration at
  step221811 with400demonstrations/71265anchors/batch64. First resumed update
  and checkpoint completed atstep221812 before decoded RAM-cache loading.
  Other queued/running jobs were untouched.

## E200/E250/E300 follow-up upload

- At21:06CST,513918 remained RUNNING; metrics showed320completed epochs and
  training inE321. New fixed checkpoints since continuation were E200
  (10:58:18),E250(15:04:31),E300(19:10:41). NoE350snapshot existed.
- Uploaded these3snapshots to the existing `ManiFeel/stage1/drop05/` directory
  as `epoch200.ckpt`, `epoch250.ckpt`, `epoch300.ckpt`, total15027435317bytes.
  All3committed and remote paths/byte sizes verified at21:09:32CST; no existing
  remote path-size changes. Training was left running.
- Direct authenticated HTTPS SDK transfer, proxy variables removed, no Git
  transport or independent hash pass. Manifest, staging, logs and SUCCESS.json:
  `/data/wangzihao/outputs/modelscope_uploads/UVIP_ManiFeel_stage1_drop05_E200_E250_E300_20261116/`.
