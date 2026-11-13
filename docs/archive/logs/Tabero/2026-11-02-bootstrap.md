# Tabero RTX deployment — in progress, 2026-11-02

The user requests actual sensor validation then complete firm/gentle rollouts on this machine, separate free RTX3090 GPUs, localhost only, preserve other jobs. No H200 and no training.

Sources are fixed and checked out under this directory:
- Tabero f57f147c4abd0c223186878ff595e4a0089c0fbe
- Tabero-VTLA 1ed9cf44c05bc63fa3b3dbc0ca83ce9dbc8b7b2e
- IsaacLab tag v2.2.0 / 46dff135f44683f031edf346e544fcfd8456b2bb
- IsaacSim installation target 5.0.0.0 / Python3.11.15

Model physical GPU3 UUID GPU-314c3eb5-4863-710c-d137-168ad9c462d0; sim physical GPU4 UUID GPU-84418552-40f6-fc3e-3048-4dcd949729a0. Both initially2MiB. GPUs0,1,2,6,7 have existing jobs and are untouched. GPU5 also free. Driver550.120 / Ubuntu22.04.

Independent runtime roots:
- `/data/wangzihao/tabero_rtx`: simulation venv, small assets, private graphics driver libraries, caches, wheels, tools venv. Root disk initially34GiB available, fluctuates due shared filesystem.
- `/mnt/ssd0/tabero_rtx_runtime`: model venv, model weights, model caches. Initially22GiB available. `data/teacher` in first root is a symlink here. No data/weights in git.

Completed:
- Independent Python3.11.15 venvs and pinned editable IsaacLab/Tabero/client installation (`--no-deps` to avoid upstream torch_scatter ABI mismatch).
- All203 scene/tactile files verified size/LFS hashes (318255374bytes), report `reports/asset_download_verified.json` currently covers these small assets. Scene and tactile revisions match handoff; tactile main resolved9929b1a9e16b51d2d9b93c6733bc8efe91c83c05. Correct scene and robot symlinks installed in new checkout.
- System Vulkan ICD and libGLX_nvidia are empty. Copied matching550.120 user libraries from existing UniVTAC private distribution into this independent runtime (no original files modified), recreated SONAME symlinks, private ICD. `logs/vulkan_preflight_repaired.log` successfully enumerates all8 GPU UUIDs. Initial failed attempts retained in logs.
- Paper candidate profile: contact_gripper regex in tactile config unified to panda_.*finger and default squeeze_ff_k_load_z0.6. Actual Hybrid-Tactile already had finger binding upstream but k0.9. Patch saved `reports/tabero_local.patch`. Must verify actual sensor response before calling paper profile validated.
- Server host patched to127.0.0.1 only (`reports/vtla_local.patch`). Norm alias assets/NathanWu7/tabero_object_25 -> tabero installed.
- Upstream episode_video hardcoded missing/usr/bin/ffmpeg. Added TABERO_FFMPEG env override and copied standalone FFmpeg7.0.2 to runtime/bin (independent copy). Patch saved.
- Sim neutral13D+controlled grasp/release script prepared `scripts/sensor_smoke.py`: 100neutral+240approach/grasp/release, saved RGB/wrist224, tactile, forces/markers/actions and real policy request NPZ. Must execute/debug after runtime ready. No GPU smoke run yet.
- RTX probe and real inference probe prepared; GPU monitor actively samples1s allGPU and process tables, records peaks for3,4 by `logs/phase.txt`.
- Model torch2.7.1+cpu and torchvision0.22.1+cpu installed only for imports; inference itself must be JAXcuda0.5.3 original weights.
- `flatdict` build failed due setuptools84 removal ofpkg_resources; fixed in sim with setuptools80.10.2 and no-build-isolation install. Warp1.8.2 nonexistent; use1.8.1.

Downloads are the active bottleneck; hundredsKB/s single connections and SSL/timeouts. Don't repeatedly restart downloads without reason. Original uv Sim `[all,extscache]` failed on NCCL network timeout after20min; successful package caches retained. Model initial uv dependencies picked latest CUDA12.9, stopped only our process2610669 to pin matching CUDA12.6 (JAX0.5.3 requirements confirmed allow these; min nvcc12.6.85). `scripts/model_cuda_constraints.txt` pins versions from Sim resolve. `logs/resolve_model_cuda126.log` dry run succeeded; most small deps cached,14packages pending at that time. Do not shrink model or disable tactile/cameras.

Active transfer scripts use resumable4MiB chunks and SHA256 checks:
1. `parallel_downloads.py reports/wheel_transfer_manifest.json` running in background with direct NO_PROXY pypi.nvidia.com/files.pythonhosted.org, log `parallel_wheels_direct.log`, tool session16428. 8 wheels6.08GB, includes CUDA6wheels and Kit cache3.03GB + SDK1.31GB. At13:38 approxKit0.85GB downloaded, first2 CUDA wheels complete chunks. Some remainingCUDA queued behindKit; secondary transfer next handles them early.
2. Same script `reports/cuda_transfer_manifest.json --no-finalize`,32workers, log `parallel_cuda.log`, session74034. 6CUDA wheels total1.74GB; first2 already all chunks; cuBLAS about0.29GB/0.393GB at13:38. Writes same ranged files but queued main jobs skip existing chunk markers; no overlapping active writes intended.
3. Teacher5largefiles6.397GB: direct CDN manifest `reports/teacher_cdn_transfer_manifest.json`,48workers NO_PROXY us.aws.cdn.hf.co, log `parallel_teacher_cdn.log`, session76462, just started13:38. Official HF fixed revision; signed CDN URLs derived from it (may expire). Previous urllib/xet/resolve-per-chunk transfers were slow, stopped only own processes. Old .part/.incomplete files remain; can clean only our partials after verified full files.

Generic transfer writes `filename.ranged` and `filename.chunks/<offset>` marker after complete valid206 Range. Finalizes only after *all manifest files* downloaded, then SHA256 and rename to final. To expose already-complete CUDA wheels early WITHOUT breaking main downloader's queued marker checks: verify SHA256 and **hardlink** `.ranged` to final`.whl` (leave.ranged and chunks intact). Then uv `--find-links /data/wangzihao/tabero_rtx/wheels` uses them. Main script later os.replace to same inode is fine.

Next actions:
1. Wait/check CUDA chunk completion, verify+hardlink complete wheels. Install Sim `[all]` initially if useful before caches (same version; can probe driver early), then ext caches when downloaded. Use previous resolve sources/cache and find-links; avoid repeating downloading already obtained wheels. Need finish sim deps from failed `install_sim_dependencies.log` command using warp1.8.1 and flatdict already fixed. Existing sim venv only editable small packages at last checkpoint, core torch/Sim not yet installed because uv downloads staged before transaction.
2. Install model deps with `model_requirements.txt -c model_cuda_constraints.txt --find-links wheels`, independent modelvenv; most Python deps cached on SSD. Both server and sim sources/env scripts ready.
3. Run boundedRTXprobe with source scripts/sim_env.sh; phase marker; timeout~600s. Probe uses physical Vulkan active_gpu4, CUDA physics_gpu0 hiddenUUID4. AppLauncher resets active_gpu0 internally but Kit args appended last override: smoke `--device cuda:0 --headless --kit_args '--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false'`. Verify actual GPU table and process allocation; don't trust CVD alone.
4. Run bounded sensor_smoke, fix runtime issues. Script may need adaptation; testactualfingerforce and marker variation on grasp, release return. No claim of sensor pass before arrays inspected. `request_policy.py` consumes real saved request_real.npz and asserts finiteH50>=13D.
5. Finish weights small remaining normalizers (Xet was stopped before norm files maybe done; use download_assets.py final only after full Teacher files exist: skips verified bigfiles). FullSHAmanifest report must ultimately cover219files (203+16). Need carefully check actual number.
6. Start serve_policy.py --port18018 --record policy:checkpoint --policy.config=pi0_lora_tacfield_tabero --policy.dir=/data/.../teacher/checkpoints/.../49999 using model_env.sh. First request compile then stable repeated requests. Track phase and PIDUUID mapping. Strictlocalhost patch already applied.
7. `run_task_evaluations.py --help` and run firm/gentle task0 one experiment each --use-tabero-tasks --control-mode tactile --server-host127.0.0.1 --server-port18018 --sim-device cuda:0 --sim-kit-args="--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false" --require-hdf5 --prompt-adverbs firmly/gently --record-step-traces --record-videos --headless, separate output dirs artifacts/firm,gentle. Original runner fixed30chunks onlibero_object, preserve13D hybrid. Naturalepisode complete success/timeout separately. Debugmode6 optional for all streams but official video+trace already captures force panels.
8. Analyze smoke and rollout forces, plots, videos decode/frames, memorypeaks/phases, versions/pipsfreezes/patches. Final Chinese report with concrete paths and accurate pass/failure. No H200, no perturb existingjobs.

No subagents: developer prohibits unless user/AGENTS explicitly requests. No AGENTS at this deployment root. No relevant skills necessary.
