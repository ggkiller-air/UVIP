# FTP-1 Stage2 official-settings env10 queue

User requested all four Stage2 checkpoints (5k/10k/15k/20k), six tasks each,
with the same official evaluation settings as the completed Teacher reference.
Teacher reference: 45/60 (75%); insert_hole 8/10, insert_tube 10/10,
lift_bottle 10/10, lift_can 6/10, pull_out_key 4/10, put_bottle_in_shelf 7/10.

- Output: `/data/wangzihao/outputs/ftp1_uvip_official_env10_20261105`.
  Durable `coordinator.py` / `jobs.json`; queue PID recorded in `queue.pid`.
  Reports update `/root/Project/UVIP/docs/archive/reports/Rollout_results.md` in a separate marked section.
- Reuse official source commit `89fa681d6c014cce28300946b7526db808e0b1c1`
  and the Teacher's verified bootstrap runtime guards. RGB passthrough;
  task-selected head camera, plus wrist only for insert_tube/lift_can;
  contact.yml; native success/early-stop; H32/first20/temporal ensemble K=.01;
  mix actions; ten denoising steps; seeds 1000000–1000009, no explicit policy
  seed override. Headless enables PhysX scene queries (as GUI does), validates
  gelpad attachments and reset planning, retries initialization errors at the
  same seed. Valid policy failures remain in the score.
- Each policy loads the complete original task Teacher step19999 then Stage2
  EMA (296 tensors / 10,898,824 parameters, strict names/shapes/finite values).
  All 24 checkpoints already present locally; no downloads or hashes.
- Extended `adavip/ftp1/integration.py` to accept official single-camera input:
  V2 has zero tokens and an empty mask; language starts after the actual image
  tokens. No synthesized wrist image or extra token positions. Two-camera
  behavior and parameter schema unchanged. Snapshot adapter code in output.
- Eight targeted tests pass (`test_ftp1_camera_layout.py` and
  `test_ftp1_modulation.py`), covering one/two cameras, enabled/disabled UVIP,
  language offset, native token/attention layout and finite utilities.
  Full `pytest -q` attempted in FTP-1 runtime: collection blocked by missing
  ManiFeel `diffusion_policy` and its dependencies (20 errors, 6 skipped).
  Details: output `pytest_full.log`. No global environment changes made.
- Prelaunch GPU check: eight RTX3090 24GB; GPUs0–3 idle (2MiB,0%), GPUs4–7
  occupied by unrelated jobs (~24042MiB,34–37% compute), left untouched.
  Queue starts one real insert_hole preflight, expands to available idle GPUs
  once inference, initialized seed and both gelpad attachments are validated.
  Process retries use official resume at the original remaining seeds.
- Original Stage2 training used BGR/two cameras. This evaluation intentionally
  uses official RGB/task-selected cameras, per user's explicit instruction;
  preserve prior full-input evaluation results as a separate protocol.

- First startup stopped before inference because the source snapshot omitted
  the policy package imported by adavip/__init__.py. Copied the complete
  adavip package; isolated snapshot import then passed. Automatic retry of
  insert_hole at seed1000000 passed real GPU inference: all296 EMA tensors
  restored, both tactile attachment counts83, correct head-only RGB input,
  finite actions and utility. GPU0–3 now running four independent jobs; all24
  task/checkpoint pairs registered. Evidence: startup_validation.json.
