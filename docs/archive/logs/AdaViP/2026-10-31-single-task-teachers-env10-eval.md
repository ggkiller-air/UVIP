# Single-task teacher batch8 env10 streaming evaluation

- User requested direct, proxy-free downloads of best/E100/E200/E300/E400 for
  all twelve configurations in ModelScope `ggkiller/Manifeel-ckpts1018/`
  `single_task_teachers_batch8_ep400_seed42_20261030`, with no checkpoint hash
  verification, env10 evaluation on every idle GPU, a new result Markdown, and
  deletion only of this request's downloaded checkpoints as evaluation advances.
- Direct ModelScope API inventory confirms exactly60requested files,
  283714742976bytes (264.23GiB), exceeding initially available168GB. Manifest
  retains remote paths, sizes and revisions without using hashes. Downloads
  unset all proxy variables and use curl `--noproxy '*'`; HTTP and byte counts
  are checked. Maximum3parallel downloads/6resident checkpoints,30GiB free-space
  launch guard. Only a successfully evaluated manifest path is unlinked after
  validated JSON is saved; other checkpoint directories are untouched.
- Initial GPU inventory:8xRTX3090/24576MiB. GPUs3/4/5idle2MiB/0%; GPUs0/1/2/6
  each24043MiB/~30%;GPU7has11765MiB/0% and an existing process. Queue uses every
  subsequently idle GPU with no compute PID and>=18000MiB free, one eval/card;
  no unrelated process is stopped and no local training is started.
- Added isolated single-task teacher evaluator: strict savedEMA/normalizer
  restore, metadata/observation/protocol checks,full-input,T2/H16/action8,
  100DDPMsteps,env10,max500steps,environment seed100000 and independent CUDA
  policy RNGseed42,no videos. Uses official `test/mean_score`; separate complete
  per-step `_check_success()` recording verifies maximum rewards and stores raw
  trajectories. best is training full-input validation loss selection, with
  actual epoch reported; it is not selected from evaluation scores.
- Persistent root:
  `/data/wangzihao/outputs/manifeel/eval/single_task_teachers_batch8_env10_20261031/`.
  Contains manifest, frozen local adavip/config/scripts inference source,
  coordinator,commands/events/resource samples,individual download/eval logs,
  raw rollout archives,JSON results and live status. First evaluator completion
  is the capacity/protocol preflight before multi-GPU expansion.48GiB cgroup
  launch guard,1h/evaluation timeout; failures retain checkpoint and stop new
  launches for diagnosis. No existing dirty files or earlier reports changed.
- Live new report: `docs/manifeel_single_task_teachers_batch8_env10_20261031.md`.
  Updated atomically after every queue iteration; pending cells stay explicit.

## Verified launch and first results

- First five-input dropout EMA loaded strictly and completed500steps,10envs;
  independent reward/success metrics agree. This passed the capacity/protocol
  preflight; queue expanded onto GPUs3/4/5. Verified actual rollouts on all three,
  approximately3.1--3.4simulatorsteps/s for Plug. Sorting's7D five/two-sensor
  policies subsequently loaded and entered rollout without queue failures.
- First4/60complete: all Plug best checkpoints are actualE10. Official env10
  scores:five nodrop2/10,five drop0/10,two nodrop1/10,two drop1/10. Their JSON,
  configs and rawrollouts persist, and all four exact downloaded checkpoint
  paths are confirmed deleted. No other checkpoint path was removed. Remaining
  queue runs detached and updates the new report automatically.
- Verification: syntax compilation passes. Full CPU-friendly suite with
  `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`
  gives289passed/1skipped/3failed in155.84s. The three failures are existing
  dataset-dependent dry-run checks for absent local Peg/Sorting datasets;
  simulator evaluation does not require demonstrations. Single-task teacher
  tests, including exact resume, pass. Details:`pytest_cpu_threads4.log`.
- Initial unrestricted test invocation encountered11CUDA-OOM failures when
  checkpoint RNG tests initialized already-occupied devices, plus the same
  3dataset checks. Re-ran CPU tests with GPUs hidden; this removes all11OOM
  failures. An intermediate CPU run without explicit thread bounds was stopped
  to avoid excess CPU overhead; final run uses4threads. Evaluation jobs keep
  their independent4thread limits and were not stopped or changed.

- Queue finished 2026-10-31T07:03:13.123578+00:00: complete, 60/60, failures=0.

## Completed-result interpretation

- Independently verified60results and all60scoped checkpoint deletions. Added
  analysis to the result report: fixedE400 table,24matchedE100/200/300/400 dropout
  pairs(16down/5tie/3up;not independent replicates),task/epoch-specific sensor
  effects,and validation-loss best vs rollout mismatch.
- Confirmed baseline confounds from saved configs and pinned source:official
  two-image/state T2DPcondition2062dims versus this teacher's256dim temporal/
  state-token fusion;train-only vs whole-store normalization;400epochs vs pinned
  default50000/n_demo(1000for50demos,not claimed as paper's actual run budget).
  Root cause not established. Paper latestTableII49%USB/51%Plug/72%Sorting and
  3seed/50env/last10epoch protocol rechecked at arxiv.org/html/2505.18472.
- No new training, downloads, GPU evaluations or checkpoint mutations started.
