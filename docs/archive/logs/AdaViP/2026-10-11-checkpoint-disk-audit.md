# Checkpoint disk audit (2026-10-11)

- User asked why `/dev/sda` still shows only148G available after checkpoint
  cleanup. Read-only audit at12:42UTC found147.934GiB available. `/root` is
  an ext4 bind mount; `/data/wangzihao/` and `/public/home/wangzihao/` use an
  overlay showing the same15T/14T/148G backing storage capacity, not an
  independent data disk.
- `du -x -h`: the retained physical collection is134G,
  `checkpoints/power_plugin_methods/` is78G, and
  `/data/wangzihao/checkpoints/modelscope/multi-fm/` is another134G.
  The source download cache was retained when materialization copied the
  checkpoints into the physical collection.
- Matched all27 cached files to `manifest.json` source/destination paths.
  Both files in each pair are regular files with identical expected sizes,
  distinct device/inode identities and link count1. Cache logical size is
  143030662642 bytes; allocated size143030870016 bytes,133.208GiB.
  Full source SHA-256 checks occurred during the earlier materialization;
  this read-only size/inode audit does not claim a new full hash scan.
- No symlink under protected `power_plugin_methods/` points into this cache.
  The obsolete collection under
  `/data/wangzihao/checkpoints/manifeel/hypernet_Resnet_fusion/` is188K
  of metadata/old aliases, not another134G payload. The separate1.9G
  `film_fusion/pretrained/` assets and7.3G local environment are not the
  duplicate checkpoint cache and should not be deleted with it.
- Removing only the27 cached copies would reclaim about133.208GiB,
  bringing available space to about281.142GiB if no concurrent writes occur.
  This audit performs no deletion and does not infer how much the user's
  earlier cleanup freed without before/after measurements. `lsof` is not
  installed, so no deleted-but-open-file conclusion is made.
- After explicit user authorization, deleted only the27 manifest-listed
  duplicate cache checkpoints at12:52UTC. Reclaimed143030870016 allocated
  bytes (133.208GiB); measured free space increased from181.311GiB to
  314.519GiB (`df -h /root`:315G available,98% used). The earlier148G
  observation preceded this cleanup; other filesystem activity had already
  changed available space before deletion began.
- Verified retained27 physical checkpoints, protected
  `checkpoints/power_plugin_methods/` inventory, collection metadata and
  result report were unchanged. No remote files were deleted. Deletion plan
  and completion audit are saved under
  `/data/wangzihao/outputs/manifeel/checkpoint_collections/hypernet_Resnet_fusion_materialized_batch8_20261011/`
  as `duplicate_cache_cleanup_plan.json` and
  `duplicate_cache_cleanup_verified.json`.
