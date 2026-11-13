# Paired Epoch300 versus Epoch500,30rollouts/task (2026-10-19)

- User requests2checkpoints×9tasks×30rollouts=540formal rollouts,identical
  environment seeds/initial conditions,full-input only,separate simulator
  SuccessRate and officialmean_score,task/macro uncertainty,focus on ObjectSearch,
  BulbInstallation,BallSorting,and a Teacher recommendation. Do not generate
  UtilityLabels. Read prior10-env evaluation/protocol logs before this run.
- GPU audit:RTX3090 GPUs3/4/6 idle2MiB/0%;remaining0/1/2/5/7occupied. Three
  processes total,one30-env task process/device. Keep both checkpoints for each
  task on the same physicalGPU,sequentially300then500;leave unrelated jobs intact.
 500steps,100DDPMsteps,To2/Ta8/horizon16,EMA/full-input,simulator seed100000.
- Fairness improvements are opt-in`--paired-audit`:seed before policy and
  simulator construction;use a dedicated CUDA`torch.Generator`seed42 for all
  initial and scheduler diffusion draws,not the global RNG reseeded by env.seed.
  Previous10-env scores use the old shared RNG protocol,so do not pool them.
  Save actor roots,DOF/body states,task state,and per-env hashes of every initial
  camera,tactile,proprioception input. Epoch500 verifies exact bitwise equality
  before its first action;no tolerance-based matching or unmatched results.
- Record every raw simulator step,copying arrays to avoid mutable-buffer aliasing.
  SR=any`_check_success()`during the full500steps;officialmean_score=mean of
  per-environment max wrapperreward. Save both separately,firstsuccess times,
  timeout flags,actions and task trajectories. Validate recorded rewards against
  official runner per-env rewards. No sensor masking or weight changes.
- Checkpoint audit independently restores both strict EMA policies onCPU;
  verifies eval/frozen mode and exact inference-config equality. All48normalizer
  tensors/eight keys are equal across checkpoints and between raw/EMA;
  normalizerSHA256`59fc19d5d8803052fb79bc184a21b40a25066456e0f6cd6f3e8a2566548ed187`.
  EMA and raw parameter hashes differ as expected;no silent weights fallback.
  Epoch300 original train/validation protocol,epoch500 all-data continuation
  with original normalizer and no held-out validation;not identical training data.
- All six2-env8-step focus-task preflights exited0 and all state/sensor hashes
  matched exactly;excluded from540formal rollouts. Focused CPU tests22passed,
  covering temporal success retention,metric distinction,mutable-buffer copies,
  strict initial-condition guard and dedicated generator forwarding.
- Reproduction/audit/rollouts/logs:
  `/data/wangzihao/outputs/manifeel/eval/full_sensor_epoch300_vs500_paired_n30_steps500_20261019/`.
  An external coordinator failed import before starting GPUs due Python3.8
  evaluated builtin generics;fixed by deferred annotations and retained failed
  launcher log. No formal output produced by that failed import.
- Formal18processes all exited0,15:50:33–16:27:11UTC. Exactly540episodes,
 270paired initial conditions;all physical/task/body states and sensor hashes
  matched bitwise before Epoch500's first action. Each episode executed500steps,
  no simulator timeout. Independently recorded SR and mean_score match for every
  environment,including early transient successes;never substituted final-info SR.

  | Task | Epoch300 SR / mean_score | Epoch500 SR / mean_score |
  | --- | ---: | ---: |
  | Peg Insertion | 5/30 /0.1667 | 6/30 /0.2000 |
  | USB Insertion | 5/30 /0.1667 | 5/30 /0.1667 |
  | Power Plug Insertion | 8/30 /0.2667 | 7/30 /0.2333 |
  | Gear Assembly | 7/30 /0.2333 | 6/30 /0.2000 |
  | Nut/Bolt Assembly | 14/30 /0.4667 | 12/30 /0.4000 |
  | Bulb Installation | 18/30 /0.6000 | 21/30 /0.7000 |
  | Peg Reorientation | 14/30 /0.4667 | 18/30 /0.6000 |
  | Object Search | 1/30 /0.0333 | 1/30 /0.0333 |
  | Ball Sorting | 10/30 /0.3333 | 14/30 /0.4667 |
  | Macro | 30.37% /0.3037 | 33.33% /0.3333 |

- Epoch500 macro gain2.96pp;95%within-task paired bootstrap CI[-1.85,+7.78]pp,
 200000resamples,seed20261019. Paired gains27/losses19;exploratory exact McNemar
  p0.302. No nine-task Holm-adjusted p below0.05(all1.0). Task SR Wilson CIs,
  conservative exact paired gain-loss CIs and paired bootstrap CIs saved.
  ObjectSearch all-concordant bootstrap[0,0]is degenerate;use conservative exact
  interval[-13.59,+13.59]pp instead,not evidence of exact equivalence. One shared
  environment seed with30slots,not30independent seeds;conditional sampling
  uncertainty assumes independent slots and excludes cross/training-seed variance.
- Focus trajectory checks recompute each predicate exactly. Search both only
  env7atstep3;initialsuccessfalse,keypointdistance0.04749m initially,0.16748m
  atstep3inside official(0.12,0.20)m band,0.31072m atstep4outside. No final
  successes. Keep official1/30,do not infer robust search or label it a metric bug.
  Bulb18to21,gains4/loss1,p0.375;conditionalfirstsuccessmedian402.5vs412steps;
  final-step success14vs10,so more ever-success does not prove faster/stable
  insertion. Sorting10to14,gains8/losses4,p0.388;final counts10vs14,no new
  success afterstep300,pinned z-keypoint threshold>0.1m retained unchanged.
- Provisional Teacher:Epoch500 saved EMA,for higher equal-task point estimate
  and Bulb/Sorting reachability,not statistically proven superiority. Retain300
  as reference/fallback for Nut/Bolt,PowerPlug,Gear;Search is not Teacher-ready.
  Selection recommendation does not authorize UtilityLabels;none generated.
- Save`statistics.json`,`task_results.csv`,`paired_rollouts.csv`,`report.md`,
  `teacher_recommendation.md`,`focus_geometry_audit.json`,reproducible audit/
  analysis scripts,and full rollout arrays. Focused tests22passed;full CPU suite
 220passed,1skipped,3known missing-dataset failures(pih/sorting). No unrelated
  failures fixed. All evaluationGPU allocations released;no unrelated kills.
