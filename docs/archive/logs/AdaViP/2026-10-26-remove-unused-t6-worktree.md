# Remove unused T6 evaluation worktree

- User clarified the evaluation targets are `Stage2_Concat_T2_utility` and
  `experiment/stage2_mlp_fusion`, excluding `MS-Bot_T6_utility`, and explicitly
  requested deletion of `/root/Project/UVIP/code/AdaViP-feature-1023stage1_2`.
- Before removal, `du -sh` reported 17G, primarily four local T6 Teacher
  checkpoints. Removed the directory, including its uncommitted T6 evaluation
  files, with `git worktree remove --force`.
- Verified the directory is absent and `git worktree list` contains only
  `/root/Project/UVIP/code/AdaViP`. Main worktree changes and Git branches were retained.
