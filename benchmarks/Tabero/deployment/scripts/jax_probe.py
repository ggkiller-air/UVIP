import ctypes
import json
import os
from pathlib import Path
import time
import uuid
import jax
import jax.numpy as jnp

print('JAX_PROBE_START', os.getpid(), jax.__version__, jax.devices(), flush=True)
assert jax.default_backend() == 'gpu'
driver = ctypes.CDLL('libcuda.so.1')
assert driver.cuInit(0) == 0
value = (ctypes.c_ubyte*16)()
assert driver.cuDeviceGetUuid(ctypes.byref(value), 0) == 0
gpu_uuid = 'GPU-'+str(uuid.UUID(bytes=bytes(value)))
assert gpu_uuid == 'GPU-314c3eb5-4863-710c-d137-168ad9c462d0', gpu_uuid
start = time.monotonic()
matrix = jnp.ones((1024, 1024), jnp.bfloat16)
product = jax.jit(lambda x: x@x)(matrix).block_until_ready()
conv = jax.jit(lambda x, w: jax.lax.conv_general_dilated(
    x, w, (1, 1), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC')))
output = conv(jnp.ones((1, 32, 32, 3)), jnp.ones((3, 3, 3, 8))).block_until_ready()
assert bool(jnp.isfinite(product).all()) and bool(jnp.isfinite(output).all())
report = {'pid': os.getpid(), 'uuid': gpu_uuid, 'jax': jax.__version__,
          'devices': list(map(str, jax.devices())), 'wall_s': time.monotonic()-start,
          'matmul_shape': list(product.shape), 'conv_shape': list(output.shape), 'finite': True}
Path('/root/Project/UVIP/benchmarks/Tabero/deployment/reports/jax_probe.json').write_text(json.dumps(report, indent=2))
print('JAX_PROBE_PASS', json.dumps(report), flush=True)
