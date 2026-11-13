import json
from pathlib import Path
import time
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

root = Path('/root/Project/UVIP/benchmarks/Tabero/deployment')
data = dict(np.load(root/'artifacts/sensor_smoke/request_real.npz'))
data['prompt'] = 'firmly pick up the alphabet soup and place it in the basket'
client = WebsocketClientPolicy(host='127.0.0.1', port=18018)
results = []
for i in range(3):
    t = time.monotonic()
    result = client.infer(data)
    elapsed = time.monotonic()-t
    actions = np.asarray(result['actions'])
    assert actions.shape[0] == 50 and actions.shape[1] >= 13, actions.shape
    assert np.isfinite(actions).all()
    np.savez_compressed(root/f'artifacts/policy_probe_{i}.npz', **result)
    item = {'request': i, 'wall_s': elapsed, 'action_shape': list(actions.shape),
            'finite': True, 'server_timing': result.get('server_timing'),
            'input_shapes': {k: list(v.shape) for k, v in data.items() if isinstance(v, np.ndarray)}}
    results.append(item)
    (root/'reports/policy_probe.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(item), flush=True)
