# Taskwise historical multi-task vision/tactile labels

- User requested plots of previously generated multi-task labels by task,
  following the USB single-task utility comparison. Analyzed three completed
  K64 EMA stores: original E50, dropout10 E50, original E500. These are not
  labels from the newly resumed dropout05 run.
- Each store contains65265complete windows from400training demonstrations
  across9tasks. Checked completion receipts, file sizes, finite arrays,
  task/index alignment and utility=masked-minus-full loss. E50 stores share
  scoring protocols, normalizer and epoch/step/EMA metadata. No GPU work or
  label regeneration; original label arrays remain untouched.
- Output and reproducible plotting script:
  `/data/wangzihao/outputs/manifeel/multitask_label_taskwise_20261116/`.
  Four PNG/PDF figure pairs cover per-task vision/tactile mean comparison,
  E50/E500 window distributions and all9removal dimensions. CSV and JSON
  preserve means, full-input loss, quantiles, negatives, MC SE and provenance.
- Mean intervals use3000paired episode-cluster bootstrap resamples within
  each task, retaining the window-weighted estimand. They describe trajectory
  variability, not training-seed uncertainty. Distributions show25--75%boxes,
  5--95%whiskers and all-window means; tails are omitted visually only.
- Pooled vision/tactile mean ratios: E50original2.4078, E50dropout10 2.7346,
  E500original2.2207. Per-task ranges respectively1.13--6.65,1.35--4.16,
  1.68--3.07. Multi-task USB ratios4.78/3.76/2.72; tactile means are positive,
  unlike the near-zero paper-input single-task USB E100 result.
- E50original bulb has ratio1.13; paired vision-minus-tactile95%bootstrap
  interval[-0.000467,0.006720] crosses zero. Other26task/model intervals are
  positive (descriptive, no multiple-comparison inference).
- Group interventions remove3vision streams or2tactile streams, not equal
  sensor counts; group labels are measured directly, not sums. Teacher
  feature-mask sensitivity on training data does not establish causal
  physical contribution or rollout success. Single-task USB differs in
  inputs/model/epoch/scoring protocol, so this is not a controlled estimate
  of the effect of multi-task training. No-dropout masking is out of its
  training input distribution.
