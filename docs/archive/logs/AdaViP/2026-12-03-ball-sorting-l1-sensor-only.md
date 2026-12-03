# Ball Sorting single-task L1 sensor fusion

Job 640392 trains from seed 42 using one H200 on gpu,gpux. The experiment root is `/data/wangzihao/experiments/manifeel/ball_sorting_l1_sensor_only_20261203`. It contains the resolved launch configuration, frozen source, CPU check and Slurm wrapper. The first 40 training updates produce a recovery checkpoint used for strict EMA inference verification before continuation.

The policy uses the L1 per-sensor ResNet18s, temporal projections, sensor identities and presence flags. The 256D fusion output conditions the U-Net directly. The policy receives three 256×256 cameras, two 320×240 TacRGB streams and the 7D robot state. Full input probability is 0.95, with seven equally likely image-removal conditions in the remaining 0.05. State is always present.

All 50 Ball Sorting demonstrations supply 5,226 real anchors. Sampling 4,748 anchors with replacement per epoch at batch 8 gives 594 updates per epoch, matching the single-task E budget. Epoch 600 ends at update 356,400 on the 1000-epoch cosine schedule. Fixed snapshots are saved every 50 epochs. State and action normalization use Ball Sorting demonstrations, and the L1 loss excludes padded actions.

Two real boundary windows passed CPU checks for sensor shapes, full and masked fusion, valid diffusion loss and the epoch budget. The L1 dropout and language-conditioning tests passed (20 passed, one skipped).
