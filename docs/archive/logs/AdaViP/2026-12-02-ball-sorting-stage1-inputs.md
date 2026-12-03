# Ball Sorting Stage 1 input comparison

Five independent native diffusion policies train on the same 4,748 padded training windows with the 7D robot state and native 7D action. Each has batch size 8, seed 42, EMA and AdamW at 8e-5. The schedule uses 500 warmup updates and cosine decay over 1000 epochs. Training stops at E600 after 356,400 updates and retains every 50th epoch.

| Group | Cameras | TacRGB |
| --- | --- | --- |
| A | front | left and right |
| B | front, wrist | right |
| C | front | left |
| D | front, side | right |
| E | front, side, wrist | left and right |

Each training window keeps every input with probability 0.95. The remaining 0.05 is distributed uniformly over distinct single-image or whole-modality removals. A removal spans both history frames and preserves state. A, B and D each have four distinct removals, C has two and E has seven.

The experiment root is `/data/wangzihao/experiments/manifeel/ball_sorting_inputs_drop05_stage1_20261202`. The five resolved configurations and real-window checks are under `evidence`. The two focused test files passed all 28 tests. Each training job begins with a separate 40-update H200 preflight and strict EMA inference restore.

The regular training account initially hit the partition group submission quota. Job 631415 was accepted for A. CPU dispatcher 631420 retries outstanding groups every minute and records each accepted job in `submissions.json`. Current submission status is in `dispatch_status.json`.
