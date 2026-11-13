# Paper DP rollout queue

- User confirmed ManiFeel L1 E50 EMA and Tabero L1 E150 EMA, evaluation seeds 100001–100003, and 100 rollouts per task, condition and seed.
- ManiFeel reuses the frozen env50 evaluator and embeddings with 100 parallel environments and the official mean score. Tabero uses ten 10-env batches per seed and condition. Each of the 50 recorded initial states is used twice, with distinct batch policy RNG streams.
- The 567 batches total 8,100 rollouts. The launcher waits for all 60 UniVTAC groups and their queue lock to clear, then checks one full-protocol batch per benchmark before expanding on idle GPUs.
- The paper section in Rollout_results.md records task-level mean and sample standard deviation across the three seeds. Avg is computed per seed across equally weighted tasks before aggregating across seeds.
- Queue, isolated logs and results are under /data/wangzihao/outputs/paper_dp_rollout_20261104/. Offline checks verified the job grid, state coverage and report formatting.
- User subsequently selected UniVTAC L1 E300 EMA and requested the paper evaluation start on idle GPUs alongside the remaining selection jobs. Added 180 ten-episode batches across six tasks and three seeds. Each batch has a separate environment seed range and independent diffusion seed. The combined grid is now 747 batches and 9,900 rollouts.
- The first paper batches launched on RTX 3090 GPUs 0 (ManiFeel), 3 (Tabero), and 4 (UniVTAC). Existing selection jobs continue on GPUs 1 and 2. The report includes a horizontal UniVTAC E300 row.
