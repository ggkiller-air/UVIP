# Validation

## Source checks

Run from the repository root with Python 3.11 or newer:

```bash
python tools/verify_candidate.py
python -m unittest discover -s tests -v
```

The verifier checks tracked-file coverage, hashes, Python and shell syntax, package README references, documentation links, and the five retained RDT/CogACT contracts. Unit tests check GR00T target resolution, temporal windows, NoTac modality removal, workspace paths, and dataset verification failure behavior.

## Model tests

In a PyTorch environment with pytest, diffusers, timm, and transformers:

```bash
python -m pytest adapters/training/rdt_cogact_ours/test_contract.py \
  adapters/training/rdt_cogact_ours/test_notac.py -q
```

Tests use reduced-width CPU models. They cover absolute targets, tactile masks, teacher updates, gradients, causal boundaries, action shapes, checkpoint reloads, and NoTac branch removal. Task-specific tests may skip when the selected contract does not apply. Set `UNIVLAT_CONTRACT_DIR` to another included contract directory to test its sensor policy.

These checks do not establish clean installation, full-size multi-GPU training convergence, checkpoint provenance, or safe robot performance. Before a full run, validate real batches, pretrained loading, distributed backward/update, checkpoint save/restore, and inference in the target environment.

Release check (2026-11-10): 8 dependency-free tests passed. Across all five contracts, reduced-width model tests produced 49 passes and 6 task-specific skips, with no failures. Model tests used Python 3.10, PyTorch 2.7.1+cu128, diffusers 0.35.1, timm 1.0.15, transformers 4.57.3, and pytest 8.3.5 on CPU. This was an existing environment, not a clean-install test.

## Updating source hashes

After reviewing changes, stage the intended files and run:

```bash
git add <reviewed-files>
python tools/update_manifest.py
python tools/verify_candidate.py
git add SOURCE_MANIFEST.json SHA256SUMS
```

The updater retains original source hashes for modified files. It is separate from verification so a failed integrity check never silently blesses changed code.
