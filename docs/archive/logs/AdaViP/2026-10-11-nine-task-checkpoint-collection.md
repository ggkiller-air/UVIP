# Nine-task HyperNet ResNet fusion checkpoint collection (2026-10-11)

- Confirmed requested sources: three corrected front-view tasks from
  `checkpoints/1011_3correctedTask/`, five remaining wrist-view tasks from
  `checkpoints/0929ours/`, and Power Plug from
  `checkpoints/0926/dp_power_plug_hyper_resnet_fusion_batch8_ep400_seed42/checkpoints/`.
  Exclude `0929ours/fusionhyper` and all three replaced old task directories.
- Audited the six retained selected workspace checkpoints: saved
  EMA/normalizer, training seed42, train/validation batch8, HyperResNet encoder,
  fusion enabled and no fusion HyperNet parameters. Older Power Plug config
  omits `use_fusion_hypernet`; the constructor default is false and the saved
  EMA has no fusion HyperNet weights. The corrected three-task saved configs
  and prior strict-loading rollout results were checked separately.
- Created `checkpoints/hypernet_Resnet_fusion/` as a symlink to
  `/data/wangzihao/checkpoints/manifeel/hypernet_Resnet_fusion/`. Nine task
  directories each expose epoch100/200/300 plus a `selected.ckpt` alias.
  All27 checkpoint links and9 selected aliases resolve to their original
  files; no original was moved/deleted and no checkpoint data was duplicated.

  | Task | Selected epoch | Source series |
  | --- | ---: | --- |
  | peg_insertion | 100 | 0929ours |
  | usb_insertion | 300 | 0929ours |
  | power_plug | 100 | 0926 HyperResNet fusion batch8 |
  | gear_assembly | 100 | 0929ours |
  | nut_bolt_assembly | 200 | 0929ours |
  | bulb_installation | 200 | 0929ours |
  | peg_reorientation | 300 | 1011_3correctedTask |
  | object_search | 300 | 1011_3correctedTask |
  | ball_sorting | 200 | 1011_3correctedTask |

- Corrected task aliases follow n10 screening; Object Search epoch200/300
  tie at90%, so choose the later epoch300. Other six retain canonical
  selections. All stored scores use `test/mean_score`, but corrected tasks
  have10-env results and retained tasks50-env results: do not report a mixed
  average as a uniform nine-task benchmark. Canonical50-env table unchanged.
- Collection includes README, `selected_checkpoints.csv`,
  `all_checkpoints.csv`, and `manifest.json` with exact source paths and
  evaluation provenance. Reproducible organizer, audit log and saved configs:
  `/data/wangzihao/outputs/manifeel/checkpoint_collections/hypernet_Resnet_fusion_20261011/`.
  Audit ran with `CUDA_VISIBLE_DEVICES=''`; no GPU work or training.
