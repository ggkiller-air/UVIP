# USB paper-input E100 paired utility labels

- User authorized implementing and queuing labels/comparison for the original
  paper-input dropout0/5/10/20 teachers, all at E100. These are the November14
  1000-epoch runs, not the later dense-checkpoint retraining. Each selected
  checkpoint corresponds to68700updates. Initial weights, dataset manifest,
  normalizer and scientific configs match across rates apart from dropout.
- Teachers: `/data/wangzihao/experiments/manifeel/usb_native_dp_dropout_20261114_010906/runs/usb_paper_drop{00,05,10,20}_batch8_ep1000_seed42/checkpoints/epoch100.ckpt`.
  Strict EMA loading and internal epoch/update/normalizer verification are GPU
  preflight requirements; no policy training or simulation is scheduled.
- Label definition: per-window epsilon MSE averaged over16x6 actions,
  masked-minus-full, retaining signed values. Conditions are explicitly named
  full/remove_vision/remove_tactile despite native alphabetical tactile/wrist
  encoder order. Zero512D post-ResNet features across both frames; retain state.
  Do not use USBDropoutPolicy.losses(): it repeats the batch-reduced scalar.
- Common deterministic K64 draws across teachers/conditions. Five time strata
  [0,12),[12,25),[25,50),[50,75),[75,100), weighted .12/.13/.25/.25/.25;
  preserve raw losses/noise/timesteps, two independent K32 halves and analytic
  paired variance. FP32, no TF32/AMP, fixed EMA in eval/inference mode.
- Derive complete windows from actual native sampler indices:5098training
  windows across49episodes and128heldout windows in one episode. Do not reuse
  the L1 all-episode index. Inherit the official whole-store normalizer; never
  refit or normalize each model's utility separately for the comparison.
- Added isolated scoring, generation, reporting and submission modules, two
  Slurm wrappers and seven focused tests. Tests independently compare native
  loss, mask identity/state preservation, batching, restart-stable draws,
  stratified estimates, window indexing and complete report production.
- Frozen2292files under
  `/data/wangzihao/experiments/manifeel/usb_paper_e100_utility_k64_20261115/source`.
  Original training snapshot remains untouched. Contract fingerprint:
  `c727f948e745fb09ab626179a696925bc8e0608e9ec9a1b62d5c5133d4c9afec`.
  Frozen focused suite7passed in14.52s; shell syntax and source digest checks
  passed. Full-workspace regression and scheduler receipts follow below.
- Queue design: one four-teacher GPU preflight, four afterok GPU label jobs,
  one CPU report after all labels. All use overload/overload. GPU jobs request
  oneH200/8CPUs/64GiB, gpu,gpux eligibility, locks, immutable source checks,
  atomic shard receipts and requeue continuation. Passive VRAM floor targets16%.
- Report includes full/masked losses, raw utility distributions, all six
  pairwise comparisons, paired Monte Carlo errors, K32 reliability and
  episode-bootstrap intervals on training trajectories. Heldout has one
  episode, so no across-episode confidence interval. Lower utility alone is
  not better; zero-dropout mask sensitivity can include out-of-distribution
  effects. No success-rate claim follows from this offline analysis.

## Verification and submission

- Full workspace regression:533passed,6skipped,5existing Transformer warnings,
  381.28s. Summary stored in `evidence/full_regression_summary.json`;
  frozen focused stdout and source checks are in the same evidence directory.
- Submitted at2026-11-15 17:54CST: preflight508625; dropout0/5/10/20 label
  jobs508626/508627/508628/508629; CPU comparison508630. `submissions.json`
  contains exact commands and queried partition limits.
- Post-submission scontrol confirms overload/overload, correct resources,
  requeue and dependencies. Preflight is PENDING/Priority; label jobs and
  comparison are PENDING/Dependency. No real-checkpoint GPU scoring has yet
  passed or completed. Existing unrelated jobs were left untouched.
