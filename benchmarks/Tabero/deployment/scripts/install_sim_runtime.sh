#!/usr/bin/env bash
set -euo pipefail
source /root/Project/UVIP/benchmarks/Tabero/deployment/scripts/sim_env.sh
uv pip install --python "$VIRTUAL_ENV/bin/python" 'isaacsim[all]==5.0.0.0' --extra-index-url https://pypi.nvidia.com --find-links "$TABERO_RUNTIME/wheels"
uv pip install --python "$VIRTUAL_ENV/bin/python" 'numpy==1.26.0' 'torch==2.7.0' 'pillow==11.2.1' 'gymnasium==1.2.0' 'warp-lang==1.8.1' 'transformers==4.53.2' 'opencv-python==4.11.0.86' 'jax==0.5.3' 'onnx==1.18.0' 'hidapi==0.14.0.post2' 'pyglet<2' 'prettytable==3.3.0' 'starlette==0.45.3' toml einops debugpy psutil nvidia-ml-py h5py imageio imageio-ffmpeg pyyaml tyro dm-tree msgpack websockets tree trimesh \
 'https://data.pyg.org/whl/torch-2.7.0%2Bcu126/torch_scatter-2.1.2%2Bpt27cu126-cp311-cp311-linux_x86_64.whl'
python -m pip freeze > "$TABERO_DEPLOY/reports/sim_freeze.txt"
echo SIM_RUNTIME_CORE_INSTALLED
