"""Compare the unmodified native dataset entry point against the paired A windows."""
import json
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


for name in sys.argv[1:]:
    task = Path(name).resolve()
    cfg = OmegaConf.load(task / 'launch.yaml')
    raw = json.loads((task / 'labels/shuffle.json').read_text())
    baseline = OmegaConf.load(Path(raw['baseline_A']) / 'config.yaml')
    for key in ('policy', 'shape_meta', 'optimizer', 'training', 'dataloader', 'ema'):
        assert cfg[key] == baseline[key], key
    a = hydra.utils.instantiate(baseline.task.dataset)
    b = hydra.utils.instantiate(cfg.task.dataset)
    perm = np.load(task / 'labels/utility_permutation.npy')
    np.testing.assert_array_equal(a.index, b.index)
    np.testing.assert_array_equal(a.rows, b.rows)
    np.testing.assert_array_equal(a.utility[perm], b.utility)
    check = []
    for left, right in ((a, b), (a.get_validation_dataset(), b.get_validation_dataset())):
        for i in (0, len(left) // 2, len(left)-1):
            old, new = left[i], right[i]
            assert torch.equal(old['action'], new['action'])
            assert old['obs'].keys() == new['obs'].keys()
            assert all(torch.equal(old['obs'][k], new['obs'][k]) for k in old['obs'])
            assert torch.equal(new['utility'], torch.as_tensor(a.utility[perm[right.rows[i]]], dtype=torch.float32))
            check.append(int(right.rows[i]))
    evidence={'train':len(a), 'heldout':len(a.get_validation_dataset()), 'real_rows_checked':check,
              'all_utility_rows_verified':len(perm), 'baseline':raw['baseline_A']}
    (task / 'input_check.json').write_text(json.dumps(evidence, indent=2)+'\n')
    print(task.name, evidence, flush=True)
