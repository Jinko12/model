#!/bin/bash
# Tests of the tri3pole build.
#   bash run_tests.sh <puffin binary> [MPI ranks, default 4]
# 1. Input checks: twelve invalid inputs must stop at setup with an ERROR line before the first integration step.
# 2. Test deck: two segments (U with K = 0.8825, then W with K = 4.592; lambda_w = 5 cm; 60 steps per period; 4.9e5
#    macroparticles from an FEL simulation; 64 x 64 transverse mesh). Its output is compared with reference/summary_reference.json,
#    made with the binary that produced the results of the paper on 24 ranks (relative tolerance 1e-4: other rank counts change the
#    summation order, which the FEL interaction amplifies to ~1e-5; 24 ranks x 2 threads agree to 1e-15).
# 3. Single-undulator mode (no lattice file) must give the electrons of the lattice run after the first segment.
# Needs mpirun on the PATH (or MPIRUN=...), python3 with numpy and h5py (or PYTHON=...). Takes a few minutes with 4 ranks.
set -u
BIN="$(readlink -f "$1")"; NP="${2:-4}"; MPIRUN="${MPIRUN:-mpirun}"; PY="${PYTHON:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"; W="$(mktemp -d "${TMPDIR:-/tmp}/tri3pole_tests.XXXXXX")"
echo "binary $BIN, $NP ranks, work directory $W"
LAT="UN 'tri3pole' %s 1.000000000000000 %s %s 0.0 1.0 0.0 0.0\n"
NOL="s/lattFile *= *'run.latt'/lattFile               = ''/"
mk() { mkdir -p "$W/$1"; ln -s "$HERE/deck/run_beamin.h5" "$W/$1/run_beamin.h5"; }
run() { (cd "$W/$1" && OMP_NUM_THREADS=1 $MPIRUN -np "$NP" "$BIN" run.in > stdout.log 2> stderr.log); }
FAIL=0
for c in N01_two_periods N02_odd_steps N03_taper N04_focussing N05_single_two_periods N06_single_odd_steps N07_single_taper \
         N08_lattice_zero_steps N09_single_zero_steps N10_single_negative_steps N11_mixed_lattice N12_main_input_odd_steps; do mk $c; done
cp "$HERE/deck/run.in" "$W/N01_two_periods/"; printf "$LAT" 2 0.0 60 > "$W/N01_two_periods/run.latt"
cp "$HERE/deck/run.in" "$W/N02_odd_steps/"; printf "$LAT" 1 0.0 61 > "$W/N02_odd_steps/run.latt"
cp "$HERE/deck/run.in" "$W/N03_taper/"; printf "$LAT" 1 0.01 60 > "$W/N03_taper/run.latt"
sed -e 's/qFocussing *= *.false./qFocussing             = .true./' "$HERE/deck/run.in" > "$W/N04_focussing/run.in"; printf "$LAT" 1 0.0 60 > "$W/N04_focussing/run.latt"
sed -e "$NOL" -e 's/nPeriods *= *1/nPeriods               = 2/' "$HERE/deck/run.in" > "$W/N05_single_two_periods/run.in"
sed -e "$NOL" -e 's/stepsPerPeriod *= *60/stepsPerPeriod         = 61/' "$HERE/deck/run.in" > "$W/N06_single_odd_steps/run.in"
sed -e "$NOL" -e 's/taper *= *0.0/taper                  = 0.01/' "$HERE/deck/run.in" > "$W/N07_single_taper/run.in"
cp "$HERE/deck/run.in" "$W/N08_lattice_zero_steps/"; printf "$LAT" 1 0.0 0 > "$W/N08_lattice_zero_steps/run.latt"
sed -e "$NOL" -e 's/stepsPerPeriod *= *60/stepsPerPeriod         = 0/' "$HERE/deck/run.in" > "$W/N09_single_zero_steps/run.in"
sed -e "$NOL" -e 's/stepsPerPeriod *= *60/stepsPerPeriod         = -2/' "$HERE/deck/run.in" > "$W/N10_single_negative_steps/run.in"
cp "$HERE/deck/run.in" "$W/N11_mixed_lattice/"; { printf "$LAT" 1 0.0 60; echo "UN 'planepole' 1 1.000000000000000 0.0 60 0.0 1.0 0.0 0.0"; } > "$W/N11_mixed_lattice/run.latt"
sed -e 's/stepsPerPeriod *= *60/stepsPerPeriod         = 61/' "$HERE/deck/run.in" > "$W/N12_main_input_odd_steps/run.in"; printf "$LAT" 1 0.0 60 > "$W/N12_main_input_odd_steps/run.latt"
for d in "$W"/N*; do
  c=$(basename "$d"); run "$c"
  err=$(grep -c "ERROR" "$d/stdout.log"); steps=$(grep -c "finished step" "$d/stdout.log")
  ok=FAIL; [ "$err" -ge 1 ] && [ "$steps" -eq 0 ] && ok=PASS; [ $ok = PASS ] || FAIL=1
  echo "$ok: input check $c ($(grep -m1 "ERROR" "$d/stdout.log" | tr -s ' '))"
done
mk deck; cp "$HERE/deck/run.in" "$HERE/deck/run.latt" "$W/deck/"; t0=$(date +%s); run deck
echo "deck: $(grep -c "finished step" "$W/deck/stdout.log") integration steps in $(( $(date +%s) - t0 )) s"
"$PY" "$HERE/summarise_dumps.py" "$W/deck" --compare "$HERE/reference/summary_reference.json" --rtol 1e-4 || FAIL=1
mk single; sed -e "$NOL" "$HERE/deck/run.in" > "$W/single/run.in"; run single
"$PY" - "$W" <<'PYEOF' || FAIL=1
import sys, glob, os, h5py, numpy as np
W = sys.argv[1]
def tm(p):
    with h5py.File(p, "r") as f: return float(f["electrons"].attrs["time"])
last = sorted(glob.glob(os.path.join(W, "single", "run_electrons_*.h5")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))[-1]
ref = [p for p in glob.glob(os.path.join(W, "deck", "run_electrons_*.h5")) if abs(tm(p) - tm(last)) < 1e-12][0]
a = h5py.File(last, "r")["electrons"][()]; b = h5py.File(ref, "r")["electrons"][()]
d = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
print(f"{'PASS' if d < 1e-9 else 'FAIL'}: single-undulator mode equals lattice mode ({os.path.basename(last)}, largest relative difference {d:.2e})")
sys.exit(0 if d < 1e-9 else 1)
PYEOF
if [ $FAIL = 0 ]; then echo "ALL TESTS PASSED"; rm -rf "$W"; else echo "SOME TESTS FAILED (work directory kept: $W)"; exit 1; fi
