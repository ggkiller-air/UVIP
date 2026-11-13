import os
from huggingface_hub import hf_hub_download
import time
import sys

start = time.monotonic()
name = sys.argv[1]
print('DIRECT_XET_START', name, flush=True)
path = hf_hub_download(
    'NathanWu7/pi0_lora_tacfield_tabero',
    filename='checkpoints/pi0_lora_tacfield_tabero/pi0_lora_tacfield_tabero/49999/params/ocdbt.process_0/d/'+name,
    revision='1ce3438ce5f290da65aff286935ecf97e9ea4046',
    local_dir=os.environ.get('TABERO_TEACHER_DIR', os.path.join(
        os.environ.get('TABERO_RUNTIME', '/data/wangzihao/tabero_rtx'), 'data/teacher')),
)
print('DIRECT_XET_COMPLETE', path, 'wall_s', time.monotonic()-start, flush=True)
