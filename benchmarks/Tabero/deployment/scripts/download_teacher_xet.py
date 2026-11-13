from huggingface_hub import snapshot_download
print('TEACHER_XET_START', flush=True)
path = snapshot_download(
    'NathanWu7/pi0_lora_tacfield_tabero',
    revision='1ce3438ce5f290da65aff286935ecf97e9ea4046',
    allow_patterns=[
        'checkpoints/pi0_lora_tacfield_tabero/pi0_lora_tacfield_tabero/49999/params/**',
        'checkpoints/pi0_lora_tacfield_tabero/pi0_lora_tacfield_tabero/49999/assets/**',
        'norm_stats/**',
    ],
    local_dir='/mnt/ssd0/tabero_rtx_runtime/models/teacher',
    max_workers=4,
)
print('TEACHER_XET_COMPLETE', path, flush=True)
