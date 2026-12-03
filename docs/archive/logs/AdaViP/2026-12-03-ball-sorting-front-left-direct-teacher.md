# Ball Sorting Stage 2 from input C

Slurm job `640436` generates paired K64 utility labels and then trains `direct_teacher` on one H200. The source is the E100 EMA from `ball_sorting_inputs_drop05_stage1_20261202/ball_sorting/inputs_C`, trained with drop05 for 59,400 updates. Each utility estimate masks the front camera or the left TacRGB feature block across both observation frames and retains the robot state. The fixed draw seed is 20261115. Stage 2 uses 4,356 complete training windows and holds out 120.

The student inherits both EMA ResNets and the full action U-Net. It uses the previous Ball Sorting direct-conditioning protocol, with one epoch of utility-only fusion and predictor warmup, batch size 8, training seed 42, an E1000 cosine schedule, an E200 stop, and checkpoints every 10 epochs.

The frozen source, teacher contract, launch scripts and evidence are under `/data/wangzihao/experiments/manifeel/ball_sorting_front_left_E100_direct_teacher_20261203`. The focused tests passed all 22 cases, including native feature masking and warmup gradient routing for front plus left TacRGB.

On two real windows, the CPU initialization check measured zero maximum absolute error against the C E100 EMA for both the 2062D condition and the U-Net noise prediction. The comparison is recorded in `evidence/init/metrics.jsonl`.

The overload allocation `640468` superseded pending regular job `640436` at the user's request. Independent CPU watchdog `640471` checks the scheduler every 15 seconds, follows Slurm requeues of the existing allocation, and submits a replacement for terminal preemption or infrastructure loss. A kernel file lock protects the output across allocation IDs. K64 resumes from committed shards. The overload launcher updates the atomic full-state `latest.ckpt` every 545 steps and retains the original E10 snapshot interval. Monitor scripts, IDs and logs are in the experiment's `overload/` directory.

The user subsequently selected `yangyc` and QoS `user_wangzihao` for future retries. The running allocation 640468 can finish its current attempt. Automatic requeue on that overload allocation was disabled, and the updated watchdog sends interrupted work to the regular group with the same rolling checkpoint. A CPU bridge monitors the allocation during watchdog 640471's reload.
