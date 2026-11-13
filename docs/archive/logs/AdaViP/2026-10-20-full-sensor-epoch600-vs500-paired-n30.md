# Epoch600 EMA versus saved Epoch500,30rollouts/task (2026-10-20)

- User requests only270new Epoch600 EMA Full-input rollouts,nine tasks×30,
  paired against existing Epoch500;no old checkpoint reruns,masked rollouts,
  training or Utility Labels. Also record ObjectSearch/Bulb final-step success.
- Read previous paired-n30 log and coordinator. GPU snapshot RTX3090×8:
  GPU3/4/6 idle2MiB/0%,others0/1/2/5/7occupied;leave unrelated jobs untouched.
  Preserve prior per-task physicalGPU assignment,one30-env process perGPU.
- Direct ModelScope download unsets all uppercase/lowercase HTTP/HTTPS/ALL
  proxies,pins revision9dca0d1aed4a41624b33b20a7e76720ef1037184,checks SHA256.
  Persistent artifacts and reproducible audit/coordinator scripts:
  `/data/wangzihao/outputs/manifeel/eval/full_sensor_epoch600_vs500_paired_n30_steps500_20261020/`.
  Checkpoint assets under`/data/wangzihao/checkpoints/manifeel/`are symlinked
  into repository`checkpoints/full_sensor_stage0_batch64_epoch600_20261020/`.
- Before actions:strict saved EMA restore,exact saved Normalizer/inference
  comparison to stored Epoch500 audit,embedding SHA256 equality. Reuse500steps,
  100DDPMsteps,history2/action8/horizon16,simulator seed100000,independent CUDA
  diffusion generator42. Initial actor/DOF/body/task states and every sensor
  hash must match stored Epoch500 bitwise before each new batch's first action.
  No extra preflight episodes;first formal batches are monitored as preflight.
- All7release files downloaded and independently SHA256-verified. Checkpoint
  SHA256`d32ec53ae759b34b6d9b464407311e134491b000b9e68b9d484f09fd154cd1a1`,
  metadataepoch600/global_step658800/batch_in_epoch0. Strict saved EMA hash
  matches restored eval/frozen policy;raw differs. All48normalizer tensors
  match stored500hash`59fc19d5d8803052fb79bc184a21b40a25066456e0f6cd6f3e8a2566548ed187`;
  raw/EMA normalizers match;inference config and task embeddings exactly equal.
- Focused CPU tests22passed. Persistent`setsid`launcher starts audit then nine
  new task subprocesses;separate waiter runs statistics only after completion.
  Formal first batches started02:32:01UTC,all initial guards passed. No extra
  rollout preflights or old policy loads. Initial throughput was variable;
  resource sampling retained,without changing protocol or unrelated workloads.
- Completed all9new task processes exit0,02:32:01–02:54:21UTC,exactly270new
  episodes×500steps,no simulator timeout. Final independent verification also
  matches every new physical/task/sensor initial state to both stored300and500;
  same source hashes throughout,only9epoch600commands,no old inference.
- Results500→600(successes/30,each also equals officialmean_score×30):
  Peg6→6,USB5→3,PowerPlug7→7,Gear6→7,NutBolt12→16,Bulb21→19,
  Reorientation18→16,Search1→1,Sorting14→16. Macro90/270→91/270,
  33.3333%→33.7037%,score0.333333→0.337037. Paired gains26/losses25;
  difference+0.3704pp,95%within-task pairedbootstrapCI[-4.8148,+5.5556]pp,
  200000resamples,seed20261019. All nine Holm-adjustedMcNemarp1.0.
- Final-step Search0→0,Bulb10→7,Sorting14→14. Geometry predicates recomputed
  exactly. Search sameenv7step3transient;Bulb600has12transient-only cases
  (500has11),Sorting600has2(500zero). Officialever-successisnotreplaced
  byfinal-stepdiagnostics. Per-task conservative exact pairedCIs retained.
- Persist`statistics.json`,`task_results.csv`,`paired_rollouts.csv`,`report.md`,
  `interpretation.md`,`focus_geometry_audit.json`,`final_verification.json`,
  checkpoint/source audits,rolloutarrays,commands and resource logs in runroot.
  Keep500asprovisionalgeneralTeacher:600'snetgainisonlyoneepisode,CIcrosses0,
  Bulb/USB/Reorientationpointestimatesdecline;600isNutBoltcandidate,notproven
  globallysuperior. No UtilityLabels. GPU3/4/6releasedto2MiB/0%;otherjobsuntouched.
