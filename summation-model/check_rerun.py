"""Compare a run of the model (run_model.sh) with the run used in the paper (reference/).

For every analysed segment count (1, 3, ..., 41): the same good pulses, and energy, peak power and FWHM of every good pulse equal to
1e-9 (relative). The parallel sum may add the period contributions in another order, so the last bits can differ.
usage: python check_rerun.py <rerun npz>
"""
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
A = np.load(sys.argv[1])
B = np.load(os.path.join(H, 'reference', 'pulses_q1r75_z22.22_tri_h6_H8_hmin1_n21.npz'))
ok_all, worst = True, 0.0
for N in B['cuts']:
    ga, gb = A[f'good_{N}'], B[f'good_{N}']
    same = np.array_equal(ga, gb)
    d = max(float(np.max(np.abs(A[f'{k}_{N}'][gb] / B[f'{k}_{N}'][gb] - 1))) if gb.any() else 0.0 for k in ('E', 'Pk', 'FWc'))
    worst = max(worst, d)
    ok = same and d < 1e-9
    ok_all &= ok
    if not ok:
        print(f'N = {N}: good pulses identical {same}, largest relative difference {d:.2e}')
print(f'{"PASS" if ok_all else "FAIL"}: rerun equals reference, segment counts {B["cuts"].min()}-{B["cuts"].max()}, '
      f'largest relative difference {worst:.2e}')
sys.exit(0 if ok_all else 1)
