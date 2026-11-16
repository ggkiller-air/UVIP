# Temporal multi-task vision/tactile label analysis

- User clarified that full-time means do not answer the intended question:
  show changing visual/tactile dependence within task execution. Explained
  previous error bars as episode-cluster-bootstrap95%intervals of the pooled
  mean, not temporal variation.
- Read the same completed historical E50original/E50dropout10/E500original
  K64 labels (65265windows each). No label regeneration or GPU workload.
  Output/script/CSV/JSON and7PNG/PDF figure pairs:
  `/data/wangzihao/outputs/manifeel/multitask_label_temporal_20261116/`.
- Align anchor timestep by full episode length minus1, then20bins of5% each.
  Average windows within each episode/bin, then episodes equally; this differs
  deliberately from the prior all-window-weighted statistic. Pointwise95%
  intervals use3000paired whole-episode resamples. Hide bins with fewer than
  80% of trajectories represented and mark them grey. Complete-window labels
  exclude first frame and last14frames; no endpoint extrapolation.
- Three figures show all9task time courses. Three more show one episode per
  task selected solely by duration nearest the task median (ties: lowest ID),
  faint raw labels plus centered7-step means. Single-episode plots have no
  trajectory-bootstrap intervals. One exploratory focus figure shows nut-bolt
  and ball sorting, explicitly selected after examining all tasks.
- Nut-bolt shows tactile-dominant early mean and vision-dominant later mean:
  originalE50/E500 first0--15%, dropout10E50 first0--25%. For dropout10,
  tactile-minus-vision pointwise bootstrap lower bounds are positive in5--20%
  bins;0--5% and20--25% intervals cross zero. Not a simultaneous significance
  claim. Ball sorting dropout10 tactile utility rises toward vision late in
  observed coverage; no mean crossover is established there.
- Representative dropout10 peg insertion episode45 shows a tactile peak
  around30% that the cross-episode mean blurs. This supports including
  individual trajectories, not assuming the mean describes every execution.
- These are fixed-teacher feature-mask denoising-loss sensitivities at action
  windows, not attention weights, predicted Student utilities, or causal
  success contributions. Relative-time alignment does not identify contact
  phases; video/geometry/event alignment is needed for physical-stage claims.
