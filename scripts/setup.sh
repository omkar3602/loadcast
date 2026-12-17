#!/bin/bash
# Creates .venv. On a Mac, PyTorch and LightGBM each load their own OpenMP and crash or hang in one process, so
# PyTorch's copy is replaced by a link to Homebrew's, which LightGBM already uses (brew install libomp).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || { python3.12 -m venv .venv; .venv/bin/pip install -q -r requirements.lock; }
if [ "$(uname)" = Darwin ]; then
  OWN=$(.venv/bin/python -c 'import importlib.util as u; print(u.find_spec("torch").submodule_search_locations[0])')/lib/libomp.dylib
  ln -sf "$(brew --prefix libomp)/lib/libomp.dylib" "$OWN"
fi
.venv/bin/python - <<'PY'
import numpy as np, torch, lightgbm
m = lightgbm.train({"verbose": -1, "num_threads": 4}, lightgbm.Dataset(np.random.rand(5000, 3), np.random.rand(5000)), 50)
net, x = torch.nn.Linear(600, 1), torch.rand(600, 600)
net(x @ x).sum().backward(); m.predict(np.random.rand(500, 3)); net(x)
print("setup ok")
PY
./orchestration/airflow.sh db migrate >/dev/null && echo "airflow ok"
