"""Summary of the Puffin output of the test deck, for comparison with a reference build.

For every dataset of every dump file (run_electrons_*.h5, run_aperp_*.h5, run_integrated_*.h5) it records the number of values,
the sum, the sum of squares and the largest absolute value. With the same number of MPI ranks they change only at rounding
level between builds (1e-15); another rank count changes the summation order, which the FEL interaction amplifies to about
1e-5. A wrong field, orbit or step count changes them at the percent level.

Usage:
    python summarise_dumps.py <run directory> <output json>
    python summarise_dumps.py <run directory> --compare reference/summary_reference.json [--rtol 1e-4]
Needs numpy and h5py.
"""
import glob
import json
import os
import sys

import h5py
import numpy as np


def summarise(run_dir):
    out = {}
    files = sorted(glob.glob(os.path.join(run_dir, "run_electrons_*.h5")) + glob.glob(os.path.join(run_dir, "run_aperp_*.h5"))
                   + glob.glob(os.path.join(run_dir, "run_integrated_*.h5")))
    for path in files:
        with h5py.File(path, "r") as f:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu":
                    a = np.asarray(obj[()], dtype=float).ravel()
                    out[f"{os.path.basename(path)}:{name}"] = dict(n=int(a.size), sum=float(a.sum()),
                                                                     sumsq=float((a * a).sum()),
                                                                     maxabs=float(np.abs(a).max()) if a.size else 0.0)
            f.visititems(visit)
    return out


def compare(new, ref, rtol):
    worst, bad = 0.0, []
    missing = sorted(set(ref) - set(new))
    for key, r in ref.items():
        if key not in new:
            continue
        n = new[key]
        if n["n"] != r["n"]:
            bad.append(f"{key}: {n['n']} values, reference {r['n']}")
            continue
        scale_sum = max(abs(r["sum"]), r["maxabs"] * max(r["n"], 1) ** 0.5, 1e-300)
        for k, scale in (("sum", scale_sum), ("sumsq", max(r["sumsq"], 1e-300)), ("maxabs", max(r["maxabs"], 1e-300))):
            d = abs(n[k] - r[k]) / scale
            worst = max(worst, d)
            if d > rtol:
                bad.append(f"{key} {k}: {n[k]!r} vs reference {r[k]!r} (relative {d:.2e})")
    return worst, bad, missing


if __name__ == "__main__":
    run_dir = sys.argv[1]
    s = summarise(run_dir)
    if "--compare" in sys.argv:
        ref = json.load(open(sys.argv[sys.argv.index("--compare") + 1]))
        rtol = float(sys.argv[sys.argv.index("--rtol") + 1]) if "--rtol" in sys.argv else 1e-4
        worst, bad, missing = compare(s, ref, rtol)
        ok = not bad and not missing and len(s) > 0
        for line in bad[:20]:
            print("DIFF", line)
        print(f"{'PASS' if ok else 'FAIL'}: reference summary ({len(s)} datasets, largest relative difference {worst:.2e}, "
              f"tolerance {rtol:g}, missing {len(missing)})")
        sys.exit(0 if ok else 1)
    json.dump(s, open(sys.argv[2], "w"), indent=1, sort_keys=True)
    print(f"wrote {sys.argv[2]}: {len(s)} datasets")
