# Experiment summary from the original full-sensor training

- User clarifies that original Stage0 is now called Stage1 and requests results
  from that training series onward. Added
  `docs/manifeel_experiment_summary_20261017_27.md`, checked against saved
  reports and relevant development logs for October18–27.
- Covers original full-sensor E18/E276/E300/E400/E500/E600, separate historical
  `stage1_v2`, Stage2 n10 screening, n50/three-evaluation-seed comparison, and
  completed E1/E10/E574 single-seed results. Preserves protocol/data-split
  caveats and distinguishes evaluation seeds from training seeds.
- Documentation only; no checkpoint/path/code renaming, training or rollouts.

- Prepared `docs/manifeel_teacher_report_20261028.md` for the requested advisor
  report: Stage1 initial and paired selection tables, chosen Stage2 Transformer
  and MLP E200 task SR/counts, evaluation-seed SD, reference-dependence questions
  and proposed controls. Excludes the separate stage1_v2 and UniVTAC results.
  Recomputed E200 counts and seed statistics from the saved 108-row CSV; retained
  protocol differences and official-vs-final-step diagnostic distinctions.
