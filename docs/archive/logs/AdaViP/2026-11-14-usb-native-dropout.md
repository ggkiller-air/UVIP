# USB upstream DP: two input layouts and four dropout rates

- User confirmed upstream DP architecture, 1000 epochs, wrist/right TacRGB for
  the paper-input group, and the previous sample-wise missing-input scheme.
  The requested rates are 0, 5%, 10%, 20%; state remains present. The expanded
  group uses every camera actually stored in USB: front/side/wrist/wrist_2,
  plus left/right TacRGB. The October 30 five-image teachers omitted wrist_2
  and used state tokenization/MLP fusion, so those completed E400 runs are
  historical references, not resumable initializations for these experiments.
- Independent ResNet18/GroupNorm features and unprojected state concatenate
  exactly as upstream. No extra learned tokens, sensor identity, presence
  flags, state projections or fusion MLP. Dropout zeros selected image feature
  blocks after encoding, with one mask shared by both observation frames.
  The two-image group has two removal conditions. The six-image group has
  eight: six individual removals, all four cameras, and both tactile sensors.
  Missing conditions share the dropout probability uniformly. Thus this
  preserves the previous sampling scheme, adapted to six images; it does not
  reuse the old teachers' learned missing-token architecture.
- Batch8, seed42, FP32, AdamW8e-5/betas(.95,.999)/eps1e-8/wd1e-6, cosine with
  500-update warmup, no gradient clipping, EMA(.75/.9999), To2/Tp16/Ta8,
  DDPM100/100, UNet[512,1024,2048], independent per-input weights, all images
  resized to256x256, image-range and ImageNet normalization match upstream.
  The new dataset wrapper retains official whole-store state/action fitting,
  unlike the previous teachers' train-only normalizer. Official episode split
  seed42/val_ratio.02/max_train_episodes50 is retained. USB has50 episodes;
  historical verified split is49train/1held-out and5490training windows.
- Disable simulator rollout and all validation loss evaluation, including the
  final epoch. Save permanent epoch100/200/.../1000.ckpt and latest at those
  boundaries; interruption also atomically saves latest with the exact batch
  cursor, raw/EMA/Adam/scheduler/RNG and normalizer. No top-k or pruning.
  Each fixed snapshot is copied to an archive outside its active run folder.
- Separate overload-account H200 preflight per layout checks all four rates
  for40updates each, identical initialization across rates, real input shapes,
  finite gradients, throughput and trainer/worker affinity, checkpoint save
  and strict portable EMA action-interface restoration. This bounded inference
  check is not a simulator rollout or validation-performance evaluation.
  Formal yangyc/user_wangzihao jobs depend on successful same-source preflight.
  Each requests one H200/16CPUs/128GiB on gpu,gpux, with per-run lock,
  explicit srun CPUs, source hashes, signal checkpoint and requeue.
- Focused CPU tests:16passed (new USB plus existing single-task teacher tests),
  including bit-exact upstream weights/loss/inference at0% dropout, masked
  input invariance across both frames, state preservation, dropout frequencies
  and independent RNG, official sampler/normalizer parity, exact interrupted
  continuation and retention/archive of more than three periodic snapshots.
  Full regression and submission evidence recorded below when available.

## Submission and verification

- Full regression:500passed/6skipped,5existing Transformer warnings,218.79s.
  An earlier attempt on shared-filesystem test scratch was interrupted after
  402passed/6skipped because FileLock received ENOLCK; rerunning with local
  ephemeral test scratch completed successfully. Persistent logs are archived.
- Frozen2284files with SHA256 verification under
  `/data/wangzihao/experiments/manifeel/usb_native_dp_dropout_20261114_010906/source`.
  Run configs, registry, scheduler details and logs are under sibling `runs/`;
  CPU evidence is under `cpu_evidence/`. Permanent checkpoint copies target
  `/data/wangzihao/archives/manifeel_usb/usb_native_dp_dropout_20261114_010906/`.
- Exactly two overload preflights and eight formal jobs were submitted.
  Paper preflight493867; paper dropout0/5/10/20 jobs493868/493869/493870/493871.
  All-input preflight493872; all-input dropout0/5/10/20
  jobs493873/493874/493875/493876.
- Post-submission scontrol checks confirm16CPUs,128GiB,oneH200,Requeue=1,
  gpu,gpux eligibility; formal jobs use yangyc/user_wangzihao,48h and afterok
  dependencies on their corresponding preflight. Current partition maxima
  are100h(gpu) and48h(gpux). Both preflights are PENDING/Priority; all eight
  formal jobs are PENDING/Dependency. No GPU preflight or formal updates have
  occurred yet. Existing jobs were left untouched.
