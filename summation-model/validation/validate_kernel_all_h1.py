"""All 43 segments of the design (design_q1r75_z22.22_tri_h6_n22.json): theory field (../code/theory_field.py) against an exact near-field
Lienard-Wiechert integration of the same orbit (SRW, srwpy, used here only as the reference integrator).
One complex factor common to all segments and lines is removed (phase convention); then per segment: relative rms difference, the
largest amplitude ratio deviation and the largest phase difference at screen points with |F| > 10 % of that line's maximum.
Lines h = 1..12. Runs on 8 processes. Output: log_validate_kernel_all_h1.txt"""
import os, sys, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code')); sys.path.insert(0, os.path.join(HERE, '..', 'zs_relay3m', 'src'))
import theory_field as TF
import puffinlib as PL
from srwpy import srwlib
from srwpy.srwlib import srwl
D = PL.D_SCREEN; X = PL.X_SCREEN; G = 15644.3468; EB1 = 1456.02; E = np.arange(1, 13) * EB1
DES = json.load(open(os.path.join(HERE, 'design_q1r75_z22.22_tri_h6_n22.json')))


def ref(z0, K, lamu=0.05):
    b0 = K / (0.93372904 * lamu * 100.0); Lel = 1.5 * lamu; za = z0 - 0.05; zb = z0 + Lel + 0.05
    nz = int((zb - za) / 2e-5) + 1; zz = np.linspace(za, zb, nz); By = np.zeros_like(zz); hp = lamu / 2
    for i, amp in enumerate((0.5, -1.0, 0.5)):
        zi = z0 + i * hp; m_ = (zz >= zi) & (zz < zi + hp); By[m_] = amp * b0 * np.abs(np.sin(np.pi * (zz[m_] - zi) / hp))
    f3 = srwlib.SRWLMagFld3D(_arBx=srwlib.array('d', [0.0] * nz), _arBy=srwlib.array('d', By.tolist()), _arBz=srwlib.array('d', [0.0] * nz),
                             _nx=1, _ny=1, _nz=nz, _rx=0, _ry=0, _rz=float(zb - za))
    cnt = srwlib.SRWLMagFldC([f3], srwlib.array('d', [0]), srwlib.array('d', [0]), srwlib.array('d', [0.5 * (za + zb)]))
    eb = srwlib.SRWLPartBeam(); eb.Iavg = 1.0; m = eb.partStatMom1; m.x, m.xp, m.y, m.yp, m.z, m.gamma = 0, 0, 0, 0, 0, G
    w = srwlib.SRWLWfr(); w.allocate(len(E), len(X), len(X)); w.mesh.zStart = D
    w.mesh.eStart, w.mesh.eFin = E[0], E[-1]; w.mesh.xStart, w.mesh.xFin = X[0], X[-1]; w.mesh.yStart, w.mesh.yFin = X[0], X[-1]
    w.partBeam = eb; srwl.CalcElecFieldSR(w, 0, cnt, [0, 5e-4, 0, 0, 40000, 1, 0])
    shp = (len(X), len(X), len(E)); q = np.asarray(w.arEx); ex = (q[0::2] + 1j * q[1::2]).reshape(shp); q = np.asarray(w.arEy)
    return ex, (q[0::2] + 1j * q[1::2]).reshape(shp)


def one(el):
    z0, K = el['z0_m'], el['K']
    tx, ty = TF.field(z0, 0.05, K, G, E, X, D); rx, ry = ref(z0, K)
    return el['index'], el['kind'], tx, ty, rx, ry


if __name__ == '__main__':
    with Pool(8) as p:
        res = p.map(one, DES['elements'], chunksize=1)
    T = np.array([np.stack([r[2], r[3]]) for r in res]); Rf = np.array([np.stack([r[4], r[5]]) for r in res])
    c = np.vdot(T.ravel(), Rf.ravel()) / np.vdot(T.ravel(), T.ravel())
    out = [__doc__, f'common factor reference/theory: |c| = {abs(c):.6f}, arg = {np.angle(c):+.5f} rad (pi/2 = {np.pi/2:.5f})']
    worst = dict(rms=0, amp=0, ph=0)
    for i, r in enumerate(res):
        t, f = c * T[i], Rf[i]
        rms = np.linalg.norm(f - t) / np.linalg.norm(f)
        sig = np.abs(f) > 0.1 * np.abs(f).max(axis=(1, 2), keepdims=True)
        amp = np.abs(np.abs(t[sig]) / np.abs(f[sig]) - 1).max(); ph = np.abs(np.angle(t[sig] / f[sig])).max()
        phl = [np.abs(np.angle(t[..., l][sig[..., l]] / f[..., l][sig[..., l]])).max() for l in range(len(E))]
        worst = dict(rms=max(worst['rms'], rms), amp=max(worst['amp'], amp), ph=max(worst['ph'], ph))
        out.append(f'segment {r[0]:2d} ({r[1]}): rel. rms diff {rms:.2e}; at |F| > 10 % of max: amplitude ratio within {amp:.2e}, '
                   f'phase within {ph:.4f} rad (per line h = 1..12: ' + ' '.join(f'{v:.4f}' for v in phl) + ')')
    out.append(f'ALL 43 segments: largest rel. rms diff {worst["rms"]:.2e}; largest amplitude deviation {worst["amp"]:.2e}; largest phase {worst["ph"]:.4f} rad')
    # a phase linear in omega and common to all segments is only a common time shift of every pulse: remove one complex factor per line
    cl = np.array([np.vdot(T[..., l].ravel(), Rf[..., l].ravel()) / np.vdot(T[..., l].ravel(), T[..., l].ravel()) for l in range(len(E))])
    dt = np.polyfit(2 * np.pi * E * 1.602176634e-19 / 6.62607015e-34, np.unwrap(np.angle(cl)), 1)[0]
    out.append(f'per-line common factors: |c| ' + ' '.join(f'{abs(v):.5f}' for v in cl) + '; arg ' + ' '.join(f'{np.angle(v):+.4f}' for v in cl)
               + f'; linear part = common time shift {dt * 1e21:+.2f} zs ({dt * 2.99792458e8 * 1e12:+.3f} pm)')
    w2 = dict(rms=0, amp=0, ph=0)
    for i in range(len(res)):
        t, f = cl[None, None, None, :] * T[i], Rf[i]
        rms = np.linalg.norm(f - t) / np.linalg.norm(f)
        sig = np.abs(f) > 0.1 * np.abs(f).max(axis=(1, 2), keepdims=True)
        w2 = dict(rms=max(w2['rms'], rms), amp=max(w2['amp'], np.abs(np.abs(t[sig]) / np.abs(f[sig]) - 1).max()),
                  ph=max(w2['ph'], np.abs(np.angle(t[sig] / f[sig])).max()))
    out.append(f'after one factor per line common to all segments: largest rel. rms diff {w2["rms"]:.2e}; amplitude within {w2["amp"]:.2e}; phase within {w2["ph"]:.4f} rad')
    open(os.path.join(HERE, 'log_validate_kernel_all_h1.txt'), 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out[1:2] + out[-4:]))
