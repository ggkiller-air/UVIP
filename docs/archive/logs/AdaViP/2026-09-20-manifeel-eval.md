# ManiFeel checkpoint evaluation preflight (2026-09-20)

- Checkpoint: `checkpoints/latest_epoch120.ckpt`, 7,145,457,344 bytes,
  SHA-256 `d397631cf5c29a346e53d4c7247166aa9561e23eea1347cf87cf3f7680c04e38`.
- Environment: `/public/home/wangzihao/.local/miniforge3/envs/manifeel`, Python
  3.8.20, PyTorch 2.4.1+cu118, CUDA 11.8, RTX 3090 (compute capability
  8.6). Required editable references are `diffusion_policy`, `manifeel`, and
  `manifeel-isaacgymenvs` at the repository-locked revisions.
- Task embeddings: `/data/wangzihao/outputs/manifeel/task_embeddings/clip_vit_b32_9task.npz`.
- This compute container had zero-byte NVIDIA EGL/Vulkan manifests. Matching
  550.120 user-space libraries were extracted under
  `/public/home/wangzihao/.local/nvidia/550.120`; `common.sh` activates their
  valid manifests without replacing the host kernel driver.
- Do not remap the selected GPU with `CUDA_VISIBLE_DEVICES`: Isaac Gym's CUDA
  and graphics ordinals must both use the same physical index. The evaluation
  runner now applies `MANIFEEL_DEVICE` to policy, PhysX, and graphics.
- `MANIFEEL_DEVICE=cuda:2 MANIFEEL_UNSET_PROXY=1 bash scripts/manifeel/check_environment.sh`
  passed. The official USB environment also reset and stepped successfully.
- Relevant tests: 35 passed, 1 skipped. A bare repository-wide pytest command
  also collects third-party examples and uninitialized real-world dependencies,
  so the ManiFeel/AdaViP tests were selected explicitly.
- Evaluation proof command used `usb_insertion`, `n_test=1`, `max_steps=8`, and
  no video. It loaded the checkpoint, ran policy inference and simulator
  rollout, and wrote:
  `/data/wangzihao/outputs/manifeel/eval/latest_epoch120_preflight_usb_n1_s8/eval_log.json`.
  The smoke result was success rate 0.0; eight steps are only a pipeline check,
  not a benchmark measurement.
- A capacity preflight with `n_test=50`, `max_steps=8` completed with 8,944 MiB
  peak GPU memory and 100% peak utilization. A longer five-task run was started
  only to establish sustained execution and was stopped at the user's request;
  no partial output should be interpreted as a benchmark result.
- Isaac Gym completes output generation but segfaults during process teardown in
  this container. The multi-task launcher accepts a nonzero child status only
  when a valid task `eval_log.json` already exists.

## Complete five-environment USB evaluation

- Command parameters: `task_id=usb_insertion`, `n_test=5`, `max_steps=500`,
  `n_test_vis=0`, physical device `cuda:2`.
- All five environments completed the rollout. The recorded info-derived
  diagnostic marked environment 3 as successful, giving `success_rate=0.2`
  (1/5); this small rollout is not a formal 50-environment benchmark score.
- Result:
  `/data/wangzihao/outputs/manifeel/eval/latest_epoch120_usb_n5_s500/eval_log.json`.
- GPU 2 returned to 2 MiB and 0% utilization after the result was written.
