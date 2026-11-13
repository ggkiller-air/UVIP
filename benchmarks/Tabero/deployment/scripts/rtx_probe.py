import faulthandler
import json
import os
from pathlib import Path
import time

faulthandler.enable()
start = time.monotonic()
print('RTX_PROBE_START', os.getpid(), os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
from isaacsim import SimulationApp

app = SimulationApp({'headless': True, 'active_gpu': 4, 'physics_gpu': 0,
                     'multi_gpu': False, 'renderer': 'RaytracedLighting',
                     'hide_ui': True, 'sync_loads': True})
import carb.settings
import omni.usd
from pxr import UsdGeom

settings = carb.settings.get_settings()
print('RTX_PROBE_APP_READY', time.monotonic()-start, flush=True)
stage = omni.usd.get_context().get_stage()
UsdGeom.Cube.Define(stage, '/World/ProbeCube')
for i in range(10):
    app.update()
data = {'pid': os.getpid(), 'init_wall_s': time.monotonic()-start,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'settings': {key: settings.get(key) for key in
                     ['/renderer/activeGpu', '/renderer/multiGpu/enabled', '/physics/cudaDevice']}}
Path('/root/Project/UVIP/benchmarks/Tabero/deployment/reports/rtx_probe.json').write_text(json.dumps(data, indent=2))
print('RTX_PROBE_PASS', json.dumps(data), flush=True)
app.close()
