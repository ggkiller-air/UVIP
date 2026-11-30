# Ball Sorting Stage 2 fusion warmup

The three runs share the native drop05 Ball Sorting E100 EMA teacher (59,400 updates) and its K64 labels. Each processes 4,356 complete training windows at batch 8 and seed 42. During the first 545 updates, utility loss trains the two-layer fusion MLP that produces `z` and the utility predictor. The history projections, ResNets, FiLM networks and denoiser are frozen. After the first epoch, utility receives detached `z`, and the action branch uses detached predicted utility, as in the historical A run. The E1000 cosine schedule stops at E200, with snapshots and archive copies every 10 epochs.

| Output directory | Conditioning | Action initialization | Slurm job |
|---|---|---|---|
| attention_fresh | Original A, 256D | Fresh | 606419 |
| direct_fresh | Frame-major FiLM features, 2062D | Fresh | 606420 |
| direct_teacher | Same direct path | Full teacher EMA U-Net | 606421 |

Both direct runs modulate the two 512D image feature blocks with per-modality scale and bias shared over the two frames. Each frame retains its normalized 7D robot state. Their startup check compares two real windows to the native teacher condition with identity FiLM. The inherited run also checks native epsilon predictions at matched noise and timesteps. All three load EMA ResNets, initialize a fresh optimizer and scheduler, and use the existing Stage 2 checkpoint continuation.

The experiment root is `/data/wangzihao/experiments/manifeel/ball_sorting_fusion_warmup_20261129`. It contains the training source snapshot, submission receipts, preflight evidence and per-run outputs. Each submission requests one H200 and 16 CPUs for the common partition limit of 48 hours.

All 33 focused tests passed. The resolved configurations matched historical A on the teacher, utility labels and scales, batch/loading settings, optimizer, EMA and training schedule. On two real windows, the CPU preflight using the E100 EMA checkpoint measured zero maximum absolute difference for both the 2062D condition and the inherited U-Net epsilon output. Evidence is in `evidence/direct_teacher_preflight/metrics.jsonl`.
