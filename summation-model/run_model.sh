#!/usr/bin/env bash
# Run the coherent-summation model as for the paper and compare the result with reference/.
#   bash run_model.sh [workers, default 40]
# Needs the entrance beam in input/entrance_beam/ (see input/entrance_beam/README.md) and Python 3 with NumPy and SciPy
# (PYTHON=/path/to/python to choose the interpreter). Time: about 25 minutes with 40 workers (40 CPU cores), about 40 GB of memory.
# Writes code/results/spec_local.json, code/results/relay_q1r75_z22.22_tri_h6_H8_hmin1_n21_rerun.npz, the design JSON and
# code/log_relay_q1r75_z22.22_tri_h6_H8_hmin1_n21_rerun.txt, then runs check_rerun.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NW="${1:-40}"; PY="${PYTHON:-python3}"
for f in x xp y yp gamma tau n; do
  [ -f "$HERE/input/entrance_beam/$f.npy" ] || { echo "missing input/entrance_beam/$f.npy (see input/entrance_beam/README.md)"; exit 1; }
done
mkdir -p "$HERE/code/results"
"$PY" - "$HERE" <<'PYEOF'
import json, os, sys
H = sys.argv[1]
s = json.load(open(os.path.join(H, 'input', 'spec.json')))
s['data_dir'] = os.path.join(H, 'input', 'entrance_beam')
s['beam_file'] = os.path.join(H, 'input', 'entrance_beam', 'window.npz')
json.dump(s, open(os.path.join(H, 'code', 'results', 'spec_local.json'), 'w'), indent=1)
PYEOF
cd "$HERE/code"
"$PY" relay_theory_h1.py --spec results/spec_local.json --type tri --hr 6 --nmax 21 --lamu 0.05 --wiggle x --nw "$NW" \
      --hmax 8 --hmin 1 --tag-suffix _hmin1_n21_rerun
cd "$HERE"
"$PY" check_rerun.py code/results/relay_q1r75_z22.22_tri_h6_H8_hmin1_n21_rerun.npz
