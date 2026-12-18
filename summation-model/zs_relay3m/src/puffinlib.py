"""Puffin interface: scaled frame, particle conversion, lattice and input files, runner, HDF5 readers, dump integrity checks
and the far-field projection onto the observation screen (50 m, 31 x 31 points, +-1.5 mm; spectral grid 250..12250 eV in 5 eV
steps). The summation model uses only the screen definition (D_SCREEN, X_SCREEN). Formulas checked against the Puffin source:
  * frame: setup_calcs.f90 calcScaling (aw_rms = aw / sqrt 2 for 'tri3pole', eta = (1 - beta_z)/beta_z, kappa = aw/(2 rho gamma_r)),
    npk_bar from setup_calcs.f90:362, E_scale = gamma_r m c^2 / (e kappa Lg);
  * particles: p2 = ((1 - (1 + aw^2 (px^2 + py^2)) / (gamma_r Gamma)^2)^(-1/2) - 1) / eta  (gamma_to_p2.f90), file column 5 = -pybar;
  * lattice: 'UN type nw alpha taper nperlam ux uy kbnx kbny' (acc_lattice.f90 readLatt), alpha = aw/aw0 multiplies the undulator
    field in the momentum equation only (puffin_equations.f90: n2col * byu); 'DR length/lambda_w';
  * source: dA/dz ~ chi (1 + eta p2) p_perp / Gamma (system_interpolation.f90 getSource_3D) -> the grad(rho) term of the wave equation
    is not in Puffin; this lowers the off-axis radiation of strongly deflecting segments at low photon energy;
  * diffraction: exact paraxial phase exp(i h (kx^2 + ky^2)/(2 kz2)) in Fourier space; components with |kz2| below the filter cut
    are left undiffracted (qFilter = F) or zeroed (qFilter = T); transverse absorbing layer 16 nodes, z2 layer 37 nodes at the tail.
"""
import os
import math
import time
import shutil
import subprocess
import numpy as np
import h5py

# ---- Puffin's own constants (puffin_constants.f90); the scaled frame must use exactly these.  The literals there have no _wp
# kind suffix, so gfortran stores them in single precision before widening (pi = 3.1415927410125732, c = 299792448): the runInfo
# Lg, Lc, npk_bar of a Puffin dump agree with make_frame to 0 only with the float32-rounded values (2.8e-8 off with double values;
# checked on Puffin dumps).
PI_P = float(np.float32(3.14159265358979323846))
C_P = float(np.float32(2.99792458e8))
EPS0_P = float(np.float32(8.854187817e-12))
ME_P = float(np.float32(9.1093826e-31))
QE_P = float(np.float32(1.60217653e-19))
# ---- SI constants used by SRW and by the analysis (CODATA 2018) ---------------------------------------------------------------
C = 299792458.0
EC = 1.602176634e-19
HB = 1.054571817e-34

# ---- where Puffin and mpirun are (override with environment variables on another machine) ------------------------------------
#   PUFFIN_BIN       patched Puffin executable; default: 'puffin' on PATH
#   PUFFIN_MPIRUN    mpirun of the MPI that Puffin was built with (default: /usr/bin/mpirun if present, else 'mpirun' on PATH)
#   PUFFIN_MPI_ARGS  extra mpirun arguments, e.g. "--bind-to none" or "--oversubscribe"
#   PUFFIN_CLEAN_ENV auto (default): before every run, `ldd PUFFIN_BIN` must resolve libmpi inside the installation prefix of
#                    PUFFIN_MPIRUN; if it does not with the current environment, OPAL_PREFIX, MY_MPI_ROOT and LD_LIBRARY_PATH
#                    are removed and the check repeated (useful when the login environment points at another MPI);
#                    if it still fails the run is refused.  1 = always remove them, 0 = never (the check still applies).
#   PUFFIN_ALLOW_MPI_MISMATCH=1  run even if libmpi is not from the mpirun prefix (not recommended)
#   PUFFIN_MAX_CORES upper limit for the MPI ranks of one run (default 48)
PUFFIN_BIN = os.environ.get('PUFFIN_BIN') or shutil.which('puffin') or 'puffin'
MPIRUN = os.environ.get('PUFFIN_MPIRUN') or ('/usr/bin/mpirun' if os.path.exists('/usr/bin/mpirun') else (shutil.which('mpirun') or 'mpirun'))
MPI_ARGS = os.environ.get('PUFFIN_MPI_ARGS', '').split()
CLEAN_ENV = os.environ.get('PUFFIN_CLEAN_ENV', 'auto')
ALLOW_MPI_MISMATCH = os.environ.get('PUFFIN_ALLOW_MPI_MISMATCH', '0') == '1'
MAX_CORES = int(os.environ.get('PUFFIN_MAX_CORES', '48'))
OMP_THREADS = int(os.environ.get('PUFFIN_OMP_THREADS', '1'))   # OpenMP threads per MPI rank (Puffin is built with -fopenmp)

# screen and spectral grid: 31 x 31 points, +-1.5 mm at D = 50 m, 250..12250 eV in 5 eV steps
D_SCREEN = 50.0
X_SCREEN = np.linspace(-1.5e-3, 1.5e-3, 31)
E_SCREEN = np.linspace(250.0, 12250.0, 2401)


# ================================================================================================================================
# scaled frame
# ================================================================================================================================
def make_frame(rho, aw, gamma_r, lambda_w):
    """Puffin's scaling for a planar ('planepole' or 'tri3pole') reference undulator, identical to calcScaling + npk_bar_G."""
    aw_rms = aw / math.sqrt(2.0)
    betaz = math.sqrt(gamma_r ** 2 - 1.0 - aw_rms ** 2) / gamma_r
    eta = (1.0 - betaz) / betaz
    kappa = aw / (2.0 * rho * gamma_r)
    lambda_r = lambda_w * eta
    Lg = lambda_w / (4.0 * PI_P * rho)
    Lc = lambda_r / (4.0 * PI_P * rho)
    npk_bar = (Lg * Lc ** 2 * EPS0_P * ME_P / QE_P ** 2 * gamma_r ** 3 * rho ** 3
               * (4.0 * C_P * 2.0 * PI_P / lambda_w / aw) ** 2)
    E_scale = gamma_r * ME_P * C_P ** 2 / (QE_P * kappa * Lg)
    return dict(rho=rho, aw=aw, aw_rms=aw_rms, gamma_r=gamma_r, lambda_w=lambda_w, betaz=betaz, eta=eta, kappa=kappa,
                lambda_r=lambda_r, Lg=Lg, Lc=Lc, L_trans=math.sqrt(Lg * Lc), npk_bar=npk_bar, E_scale=E_scale,
                E_r_keV=2.0 * math.pi * HB * C / (EC * lambda_r) / 1e3)


# ================================================================================================================================
# particles
# ================================================================================================================================
def si_to_puffin(x, xp, y, yp, gamma, z2_m, w, frame):
    """SI arrays -> Puffin (n, 7) array [xbar, ybar, z2bar, pxbar, -pybar, Gamma, chi], pbar = gamma beta_perp / aw."""
    x, xp, y, yp, gamma, z2_m = (np.asarray(a, dtype=np.float64) for a in (x, xp, y, yp, gamma, z2_m))
    w = np.broadcast_to(np.asarray(w, dtype=np.float64), x.shape)
    beta = np.sqrt(1.0 - 1.0 / gamma ** 2)
    betaz = beta / np.sqrt(1.0 + xp ** 2 + yp ** 2)
    arr = np.column_stack([x / frame['L_trans'], y / frame['L_trans'], z2_m / frame['Lc'],
                           gamma * betaz * xp / frame['aw'], -gamma * betaz * yp / frame['aw'],
                           gamma / frame['gamma_r'], w / frame['npk_bar']])
    return np.ascontiguousarray(arr)


def puffin_to_si(arr, frame):
    """Inverse of si_to_puffin (exact)."""
    gamma = arr[:, 5] * frame['gamma_r']
    pp2 = frame['aw'] ** 2 * (arr[:, 3] ** 2 + arr[:, 4] ** 2)
    inv_bz = 1.0 / np.sqrt(1.0 - (1.0 + pp2) / gamma ** 2)
    return dict(x=arr[:, 0] * frame['L_trans'], y=arr[:, 1] * frame['L_trans'], z2_m=arr[:, 2] * frame['Lc'],
                xp=frame['aw'] / gamma * inv_bz * arr[:, 3], yp=-frame['aw'] / gamma * inv_bz * arr[:, 4],
                gamma=gamma, w=arr[:, 6] * frame['npk_bar'])


def write_beam_h5(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == 7 and np.all(np.isfinite(arr))
    with h5py.File(path, 'w') as f:
        f.create_dataset('electrons', data=arr, dtype='f8')


def single_electron_arr(z2_m, frame, gamma, n_sub=4, x=0.0, xp=0.0, y=0.0, yp=0.0):
    """one physical electron as n_sub coincident sub-particles of weight 1/n_sub (so that every MPI rank gets one)."""
    o = np.ones(n_sub)
    return si_to_puffin(x * o, xp * o, y * o, yp * o, gamma * o, z2_m * o, o / n_sub, frame)


# ================================================================================================================================
# lattice and main input
# ================================================================================================================================
def lattice_lines(elements, frame, spp):
    """Puffin lattice: one line per element, UN '<type>' <periods> <alpha = K/aw0> 0.0 <spp> <ux> <uy> 0.0 0.0; contiguous elements
    (z0 of each = end of the previous) with the frame's period; no drifts."""
    lw = frame['lambda_w']; aw0 = frame['aw']; lines, z = [], 0.0
    for e in elements:
        assert abs(e['lambda_u_m'] - lw) < 1e-12 * lw, 'every element must have the reference period'
        assert abs(e['z0_m'] - z) < 1e-9, f'elements must be contiguous (z0 {e["z0_m"]} vs {z})'
        nper = int(e.get('periods', 1)); typ = e.get('type', 'plane')
        assert typ not in ('curved', 'helical', 'tri3pole'), typ
        lines.append(f"UN '{typ}' {nper} {e['K'] / aw0:.15f} 0.0 {int(spp)} {float(e.get('ux', 1.0)):.1f} {float(e.get('uy', 0.0)):.1f} 0.0 0.0")
        z = e['z0_m'] + nper * e['lambda_u_m']
    return lines, z


def write_input(run_dir, base, beam_h5, latt_path, frame, nx, ny, dx_m, nz2, npl, spp, s_diff, s_filt_keV, q_filter=False,
                s_beta=1.0, q_coupling=True, s_redist=0.75, i_redist=100000, ioutinfo=1, und_type='planepole', write_nth=100000000):
    """Main namelist.  The z2 mesh: Puffin sets nZ2 = ceiling(Lz2 / (lambda_r/(npl-1))) + 1 and dz2 = Lz2/(nZ2 - 1); we pass
    Lz2 = (nz2 - 1.5) lambda_r/(npl - 1) so that exactly nz2 nodes are produced.  Transverse: L = (n - 1) dx.
    write_nth: full dumps (field + electrons) every write_nth CUMULATIVE integration steps (qInitWrLat = F), plus the start and the end."""
    dz2_calc = frame['lambda_r'] / (npl - 1)
    lz2_m = (nz2 - 1.5) * dz2_calc
    assert math.ceil(lz2_m / dz2_calc) + 1 == nz2
    lx_m = (nx - 1) * dx_m; ly_m = (ny - 1) * dx_m
    s_filt = s_filt_keV / frame['E_r_keV']
    rel = lambda p: os.path.relpath(p, run_dir) if p else ''
    tf = lambda q: '.true.' if q else '.false.'
    txt = f"""&MDATA
 qOneD                  = .false.
 qFieldEvolve           = .true.
 qElectronsEvolve       = .true.
 qElectronFieldCoupling = {tf(q_coupling)}
 qFocussing             = .false.
 qDiffraction           = .true.
 qFilter                = {tf(q_filter)}
 q_noise                = .false.
 qUndEnds               = .false.
 qscaled                = .true.
 qhdf5                  = .true.
 qDumpEnd               = .true.
 qMeasure               = .false.
 beam_file              = '{rel(beam_h5)}'
 iNumNodesX             = {int(nx)}
 iNumNodesY             = {int(ny)}
 nodesPerLambdar        = {int(npl)}
 sFModelLengthX         = {lx_m / frame['L_trans']:.15e}
 sFModelLengthY         = {ly_m / frame['L_trans']:.15e}
 sFModelLengthZ2        = {lz2_m / frame['Lc']:.15e}
 sFiltFrac              = {s_filt:.10f}
 sDiffFrac              = {float(s_diff):.10f}
 sBeta                  = {float(s_beta):.10f}
 seed_file              = ''
 srho                   = {frame['rho']:.15e}
 sux                    = 0.0
 suy                    = 1.0
 saw                    = {frame['aw']:.15e}
 sgamma_r               = {frame['gamma_r']:.15e}
 lambda_w               = {frame['lambda_w']:.15e}
 zundType               = '{und_type}'
 taper                  = 0.0
 lattFile               = '{rel(latt_path)}'
 stepsPerPeriod         = {int(spp)}
 nPeriods               = 1
 sZ0                    = 0.0
 sRedistLen             = {float(s_redist):.6f}
 iWriteNthSteps         = {int(write_nth)}
 iWriteIntNthSteps      = {int(write_nth)}
 iRedistStp             = {int(i_redist)}
 ioutInfo               = {int(ioutinfo)}
/
"""
    p = os.path.join(run_dir, f'{base}.in')
    open(p, 'w').write(txt)
    return p, dict(lz2_m=lz2_m, dz2_calc=dz2_calc, lx_m=lx_m)


# ================================================================================================================================
# running
# ================================================================================================================================
def _ldd(env):
    r = subprocess.run(['ldd', PUFFIN_BIN], env=env, capture_output=True, text=True)
    libs = {}
    for line in r.stdout.splitlines():
        if '=>' in line:
            name, rest = line.split('=>', 1)
            path = rest.strip().split(' (')[0].strip()
            libs[name.strip()] = os.path.realpath(path) if path.startswith('/') else path
    return libs


def puffin_env():
    """Environment for the Puffin processes and a report of the MPI/HDF5 libraries it resolves.  libmpi must come from the
    installation prefix of MPIRUN (realpath of mpirun, two levels up), otherwise MPI-IO under the parallel HDF5 would run on a
    different MPI than the one Puffin and HDF5 were built for (seen on a machine with two MPI installations)."""
    exe = os.path.realpath(shutil.which(MPIRUN) or MPIRUN)
    prefix = os.path.dirname(os.path.dirname(exe))
    base = os.environ.copy()
    base.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    clean = dict(base)
    for k in ('OPAL_PREFIX', 'MY_MPI_ROOT', 'LD_LIBRARY_PATH'):
        clean.pop(k, None)
    clean['PATH'] = os.path.dirname(exe) + ':/usr/bin:/bin'
    cands = {'1': [('cleaned', clean)], '0': [('as is', base)]}.get(CLEAN_ENV, [('as is', base), ('cleaned', clean)])
    tried = []
    for tag, env in cands:
        libs = _ldd(env)
        mpi = {n: p for n, p in libs.items() if n.startswith(('libmpi', 'libopen-pal', 'libopen-rte', 'libhdf5', 'libfftw3_mpi'))}
        bad_mpi = [n for n, p in mpi.items() if n.startswith(('libmpi', 'libopen-pal', 'libopen-rte')) and not p.startswith(prefix + os.sep)]
        missing = [n for n, p in libs.items() if not p.startswith('/')]
        rep = (f'mpirun {exe} (prefix {prefix}); environment {tag}; ' + '; '.join(f'{n} -> {p}' for n, p in sorted(mpi.items())))
        tried.append(rep + (f'; NOT FROM PREFIX: {bad_mpi}' if bad_mpi else '') + (f'; NOT FOUND: {missing}' if missing else ''))
        if not missing and (not bad_mpi or ALLOW_MPI_MISMATCH):
            return env, rep
    raise RuntimeError('Puffin would not use the MPI of ' + MPIRUN + ':\n' + '\n'.join(tried) +
                       '\nset PUFFIN_MPIRUN to the mpirun Puffin was built with, or PUFFIN_CLEAN_ENV=1')


def run_puffin(in_path, ranks, log_path=None):
    """mpirun the patched binary inside the run directory; fail loudly on a non-zero return code or any HDF5/MPI-IO diagnostic
    (Puffin does not stop on HDF5 write errors).  The libraries actually used and the mpirun version go into the log."""
    assert int(ranks) * OMP_THREADS <= MAX_CORES, f'{ranks} ranks x {OMP_THREADS} threads > core budget {MAX_CORES}'
    run_dir = os.path.dirname(os.path.abspath(in_path))
    if not (os.path.exists(PUFFIN_BIN) or shutil.which(PUFFIN_BIN)):
        raise FileNotFoundError(f'Puffin executable not found ({PUFFIN_BIN}); set PUFFIN_BIN')
    env, librep = puffin_env()
    env['OMP_NUM_THREADS'] = str(OMP_THREADS)
    ver = subprocess.run([MPIRUN, '--version'], env=env, capture_output=True, text=True).stdout.strip().splitlines()[:1]
    cmd = [MPIRUN] + MPI_ARGS + ['-np', str(int(ranks)), PUFFIN_BIN, os.path.basename(in_path)]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    if log_path:
        with open(log_path, 'w') as f:
            f.write(f"CMD: {' '.join(cmd)}\nCWD: {run_dir}\nOMP_NUM_THREADS: {OMP_THREADS}\nMPI: {ver}\nLIBS: {librep}\nWALL_S: {wall:.1f}\nRC: {res.returncode}\n"
                    f"=== STDOUT ===\n{res.stdout}\n=== STDERR ===\n{res.stderr}\n")
    bad = [s for s in ('HDF5-DIAG', 'abort, abort', 'MPI_ABORT', 'Segmentation fault') if s in res.stdout or s in res.stderr]
    if 'NaN' in res.stdout or 'NaN' in res.stderr:
        print(f'warning: Puffin printed NaN in {run_dir} (the dumped field and particles are checked for finite values separately)', flush=True)
    if res.returncode != 0 or bad:
        raise RuntimeError(f'Puffin failed in {run_dir}: rc {res.returncode}, flags {bad}\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}')
    if 'Puffin simulation completed' not in res.stdout:
        raise RuntimeError(f'Puffin did not report completion in {run_dir}')
    return wall, res.stdout


def sorted_dumps(run_dir, prefix):
    """Puffin dumps sorted by their integer suffix (never lexicographically)."""
    fns = [f for f in os.listdir(run_dir) if f.startswith(prefix) and f.endswith('.h5')]
    return [os.path.join(run_dir, f) for f in sorted(fns, key=lambda s: int(s.rsplit('_', 1)[1].split('.')[0]))]


# ================================================================================================================================
# reading
# ================================================================================================================================
def read_runinfo(path):
    with h5py.File(path, 'r') as f:
        a = dict(f['runInfo'].attrs)
    fr = make_frame(float(a['rho']), float(a['aw']), float(a['gamma_r']), float(a['lambda_w']))
    out = dict(frame=fr, nx=int(a['nX']), ny=int(a['nY']), nz2=int(a['nZ2']),
               dx_m=float(a['sLengthOfElmX']) * fr['L_trans'], dy_m=float(a['sLengthOfElmY']) * fr['L_trans'],
               dz2_m=float(a['sLengthOfElmZ2']) * fr['Lc'], zTotal=float(a.get('zTotal', a.get('zInter'))))
    for k in ('Lg', 'Lc', 'eta', 'kappa', 'npk_bar', 'lambda_r'):
        assert abs(float(a[k]) / fr[k] - 1.0) < 1e-12, f'runInfo {k} {a[k]} differs from the recomputed frame {fr[k]}'
    return out


def read_electrons(path):
    with h5py.File(path, 'r') as f:
        arr = f['electrons'][:]
    assert np.all(np.isfinite(arr)), f'non-finite particle coordinates in {path}'
    ri = read_runinfo(path)
    return puffin_to_si(arr, ri['frame']), ri


def read_field(path):
    """Exit near field: Ex, Ey (nz2, ny, nx) in V/m (Ex = +E_scale aperp[0], Ey = -E_scale aperp[1]), x, y, z2 axes (m)."""
    ri = read_runinfo(path)
    with h5py.File(path, 'r') as f:
        ap = f['aperp']
        assert ap.shape == (2, ri['nz2'], ri['ny'], ri['nx']), ap.shape
        Ex = ap[0] * ri['frame']['E_scale']
        Ey = -ap[1] * ri['frame']['E_scale']
    x = (np.arange(ri['nx']) - 0.5 * (ri['nx'] - 1)) * ri['dx_m']
    y = (np.arange(ri['ny']) - 0.5 * (ri['ny'] - 1)) * ri['dy_m']
    z2 = np.arange(ri['nz2']) * ri['dz2_m']
    return Ex, Ey, x, y, z2, ri


def near_field_power(Ex, Ey, dx, dy):
    """P(z2) in W from the dumped field (trapezoid in x and y, as Puffin's own power diagnostic)."""
    wx = np.ones(Ex.shape[2]); wx[[0, -1]] = 0.5
    wy = np.ones(Ex.shape[1]); wy[[0, -1]] = 0.5
    return C_P * EPS0_P * np.einsum('zyx,y,x->z', Ex ** 2 + Ey ** 2, wy, wx) * dx * dy


def dump_integrity(aperp_path, run_dir, prefix):
    """Check a field dump against Puffin's in-memory power diagnostic written at the same step (integrated file with the
    same suffix): relative deviation over the nodes where the diagnostic is non-zero (a broken MPI-IO write shows up there),
    and the share of the dumped energy on nodes the diagnostic does not cover.  Puffin's diagnostic skips part of the field
    behind the electrons after a large slip (e.g. after a high-K period with K = 5.2, where the dump carries the emission of the
    last pole, as a far-field calculation confirms), so the uncovered share is reported, not asserted."""
    suffix = aperp_path.rsplit('_', 1)[1]
    ip = os.path.join(run_dir, f'{prefix}_integrated_{suffix}')
    Ex, Ey, x, y, z2, ri = read_field(aperp_path)
    P = near_field_power(Ex, Ey, ri['dx_m'], ri['dy_m'])
    with h5py.File(ip, 'r') as f:
        Pp = f['powerSI'][:]
    assert len(Pp) == len(P)
    cov = Pp > 1e-12 * max(Pp.max(), 1e-300)
    rel = float(np.abs(P[cov] - Pp[cov]).max() / max(np.abs(Pp).max(), 1e-300)) if cov.any() else float('nan')
    return dict(rel_max_dev=rel, uncovered_share=float(P[~cov].sum() / max(P.sum(), 1e-300)),
                U_dump_J=float(P.sum() * ri['dz2_m'] / C), U_diag_J=float(Pp.sum() * ri['dz2_m'] / C),
                finite=bool(np.all(np.isfinite(Ex)) and np.all(np.isfinite(Ey))))


# ================================================================================================================================
# far field
# ================================================================================================================================
def farfield(Ex, Ey, x, y, z2, z2_ref, L_exit, D=D_SCREEN, X=X_SCREEN, E=E_SCREEN, chunk=8):
    """Exit near field (nz2, ny, nx) at z = L_exit -> SRW-unit field (31, 31, nE) on the screen at z = D.
    Step 1: direct DFT in time, E(w) = sum_n E(t_n) exp(+i w t_n) dt, t_n = (z2_n - z2_ref)/c (t = 0 <-> particle with tau = 0).
    Step 2: paraxial Fresnel integral over the exit plane, Dz = D - L_exit:
            F(X) = (k / (2 pi Dz)) exp(i k X^2/2Dz) Int E(x) exp(i k x^2/2Dz - i k X x/Dz) dx dy  (SRW drops the global -i).
    Units: |F|^2 * EC*HB*1e9 * dX^2 = (c eps0/pi) |E_screen(w)|^2 dX^2, i.e. F in SRW units (sqrt(photons/s/0.1%bw/mm^2)-like)."""
    nz2, ny, nx = Ex.shape
    om = E * EC / HB; k = om / C
    dx = x[1] - x[0]; dy = y[1] - y[0]; dt = (z2[1] - z2[0]) / C
    ph = np.exp(1j * np.outer(om, (z2 - z2_ref) / C)) * dt            # (nE, nz2)
    Dz = D - L_exit
    wx = np.ones(nx); wx[[0, -1]] = 0.5; wy = np.ones(ny); wy[[0, -1]] = 0.5
    R2 = X[None, :] ** 2 + X[:, None] ** 2
    amp = math.sqrt(C_P * EPS0_P / (math.pi * EC * HB * 1e9))
    has_y = bool(np.any(Ey != 0.0))
    Fx = np.zeros((len(X), len(X), len(E)), complex); Fy = np.zeros_like(Fx)
    for iy0 in range(0, ny, chunk):
        iy1 = min(iy0 + chunk, ny)
        bx = (ph @ Ex[:, iy0:iy1, :].reshape(nz2, -1)).reshape(len(E), iy1 - iy0, nx)
        by = (ph @ Ey[:, iy0:iy1, :].reshape(nz2, -1)).reshape(len(E), iy1 - iy0, nx) if has_y else None
        for m in range(len(E)):
            qx = np.exp(1j * k[m] * x ** 2 / (2 * Dz)) * wx * dx
            qy = np.exp(1j * k[m] * y[iy0:iy1] ** 2 / (2 * Dz)) * wy[iy0:iy1] * dy
            Mx = np.exp(-1j * (k[m] / Dz) * np.outer(X, x)) * qx[None, :]
            My = np.exp(-1j * (k[m] / Dz) * np.outer(X, y[iy0:iy1])) * qy[None, :]
            outer = (k[m] / (2 * math.pi * Dz)) * np.exp(1j * k[m] * R2 / (2 * Dz)) * amp
            Fx[:, :, m] += outer * (My @ bx[m] @ Mx.T)
            if has_y:
                Fy[:, :, m] += outer * (My @ by[m] @ Mx.T)
    return Fx, Fy
