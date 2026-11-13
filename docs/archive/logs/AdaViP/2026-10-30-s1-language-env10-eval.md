# S1 and L1/L2 direct-download env10 evaluation

- User requested both ModelScope prefixes, direct/no proxy download and
  env10 evaluation with results added to the existing comparison Markdown.
  Remote API lists10fixed snapshots,48798843979bytes: S1E20/50/100;
  L1E50/100/200/300; L2E50/100/200. S1E200 and L2E300 are not uploaded;
  display missing values without substitution or speculative rollouts.
- Three concurrent curl downloads unset all proxy variables and use
  `--noproxy '*'`, HTTP/byte-count checks and atomic rename, no checkpoint
  hash verification. Files retain their published directory structure under
  project `checkpoints/`. No S2/S3/S4 checkpoint is downloaded again.
- GPU inventory before launch: RTX3090x8,24576MiB/card; GPU3/4/5 idle2MiB/0%;
  GPU0/1/2/6 occupied24043MiB/35%,GPU7occupied11765MiB/0%. User's all-idle-GPU
  authorization remains applicable. Queue requires no existing compute process,
  >=18000MiB free,one process/card; unrelated jobs remain untouched.
- Protocol:10models x9tasks x10env=90jobs/900rollouts,EMA/savedNormalizer,
  full input,T2,action8,horizon16,100DDPMsteps,max500simulatorsteps,no videos,
  environment seed100000 and independent policy generator42. Compare initial
  physical state/sensors bitwise against archived TransformerE50 env10.
  S1 uses the released E500 task embeddings; L1/L2 use the frozen archive at
  their training config path, copied independently into the new run root.
- Existing generic loader already restores the saved L1/L2 architecture.
  Added explicit language-variant metadata/config validation and saved the
  resolved checkpoint config during CPU checks. Strictly validate every real
  checkpoint's EMA,architecture,epoch/global_step and T2 before dispatch.
  New real-policy CPU regressions cover L1/L2 x EMA/raw,normalizer preservation
  and exact seeded action predictions. Focused suite:27passed in97.07s.
  Queue/report simulation verifies metadata/budget rejection,early all-success,
  task-equal macro,S1 row filling,missing uploads,S0 colors and Teacher table.
- Frozen inference source,independent logs,plans,download inventory,readiness
  markers and eventual raw rollout evidence persist under:
  `/data/wangzihao/outputs/manifeel/eval/s1_language_l1_l2_env10_steps500_20261030/`.
  Downloader459960; preparation461841; coordinator461842. Every validated
  completion updates `docs/manifeel_stage2_encoder_ablation_eval_20261030.md`:
  S1 fills the original rows; L1/L2 have a separate epoch/task SR table.
  Existing Stage2/Stage0Teacher scores and styling are preserved from a saved
  report snapshot. Source changes in the working tree cannot affect this queue.

- Actual strict savedEMA restoration passed for L1E50/L2E50 (epoch50,
  global_step55700) and S1E20 (next_epoch21,global_step40800). Their saved
  configs confirmT2/action8/100DDPM and the expected task-embedding source.
  Capacity preflight passed: L1 Peg/USB onGPU3/4 and S1 Peg onGPU5 advanced
  to192/176/24steps with exact initial state/sensor matches,zero failures.
  Remaining downloads/checks/tasks proceed autonomously; full CPU test outcome
  is recorded by `record_tests.py` separately from GPU rollout evidence.

- Full CPU suite (`CUDA_VISIBLE_DEVICES=""`, `--capture=sys`): 3 failed, 279 passed, 1 skipped, 5 warnings in 1436.76s (0:23:56). Failure details, if any, are retained in run-root `test_result.json` and `pytest_cpu.log`.

- Queue finished at 2026-10-30T13:01:26.352105+00:00: state=complete, 90/90 tasks, 0 failures.
