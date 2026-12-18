import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
DOC = """Coherent-summation model of the alternating-period afterburner (single-period segments U and W).

The output field is the coherent sum of the fields of all macroparticles in all segments; the electrons exchange a negligible
energy with the radiation (1e-5), so the fields add linearly. The far field of one reference electron on the observation screen is
computed once per segment from its orbit (theory_field.py). Every macroparticle adds it with the phase of its arrival time (slippage
with its own energy, its entrance angle) and of its transverse position. The screen field of every period is written as complex
amplitudes of the comb lines h omega_1 (h = hmin .. hmax); the radiation of segment k reaches slot s from the microbunch of period
s + r_k, r_k = round[(S0_k + S_k/2)/lambda_1]. The excess of the macroparticle self-coherence ((w^2 - w) single-electron
intensities per macroparticle) is subtracted. For every slot the angle-integrated envelope power gives the pulse energy, the peak
power and the FWHM; good pulses: full slot, energy above 10 % of the median, position in the bunch above 0.25 fs.

Labels in the code: the elements 'R' (K_rad) are the U segments and the elements 'D' (K_delay) the W segments; both kinds radiate,
and the model sums the fields of all segments.

Run of the paper (lines h = 1..8, 41 segments, every odd segment count analysed):
  python relay_theory_h1.py --spec <spec.json> --type tri --hr 6 --nmax 21 --lamu 0.05 --wiggle x --nw 40 --hmax 8 --hmin 1 \
         --tag-suffix _hmin1_n21
With --hmin 1 every cut is also analysed with the lines h >= 2 only and with the line h = 1 alone (same pulses).
Output: results/relay_<tag>.npz, results/design_<tag>.json, log_relay_<tag>.txt (appended)."""
import sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.join(os.path.dirname(HERE), 'zs_relay3m')
sys.path.insert(0, os.path.join(TOP, 'src')); sys.dont_write_bytecode = True
import numpy as np
from multiprocessing import get_context
Pool = get_context('fork').Pool      # the worker functions read module-level data filled in main(): needs the fork start method
import theory_field as TF
import puffinlib as PL
import ptlib

ap = argparse.ArgumentParser()
ap.add_argument('--type', required=True, choices=['tri'], help='segment type: tri = three-pole single-period segment (the only type)')
ap.add_argument('--hr', type=int, required=True, help='the U segments are resonant at lambda_1 / h_r')
ap.add_argument('--nmax', type=int, default=9); ap.add_argument('--hmax', type=int, default=12)
ap.add_argument('--nw', type=int, default=40, help='worker processes')
ap.add_argument('--nt', type=int, default=512)
ap.add_argument('--hsets', default='', help='comma list of Hmax: also analyse the pulses from h = 2..Hmax only')
ap.add_argument('--design-only', action='store_true')
ap.add_argument('--hmin', type=int, default=2, help='lowest comb line (1: include the fundamental line)')
ap.add_argument('--spec', required=True, help='entrance-beam description (JSON, see input/spec.json)')
ap.add_argument('--lamu', type=float, default=0.05, help='period of the segments (m)')
ap.add_argument('--wiggle', default='x', choices=['x', 'y'], help='plane in which the segments deflect the beam (x: as the FEL)')
ap.add_argument('--tag-suffix', default='', help='appended to the output tag')
a = ap.parse_args()
C = 299792458.0; EC = 1.602176634e-19; HB = 1.054571817e-34; ME = 9.1093837015e-31
D = PL.D_SCREEN; X = PL.X_SCREEN; NXS = len(X); DXS = X[1] - X[0]


def log(s=''):
    print(s, flush=True); open(LOGP, 'a').write(s + '\n')


s3 = json.load(open(a.spec if os.path.isabs(a.spec) else os.path.join(HERE, a.spec)))
TAG = s3['tag'] + f'_{a.type}_h{a.hr}' + ('_wy' if a.wiggle == 'y' else '') + ('' if a.hmax == 12 else f'_H{a.hmax}') + a.tag_suffix
LOGP = os.path.join(HERE, f'log_relay_{TAG}.txt')
assert not os.path.exists(os.path.join(HERE, 'results', f'relay_{TAG}.npz')), 'output exists'
LB1 = s3['lambda_b1_m']; T1 = LB1 / C; W1 = 2 * np.pi / T1; EB1 = HB * W1 / EC
GD = s3['gamma_design']; TH2 = s3['mean_angle2']; WMP = s3['w_mp']
HS = np.arange(a.hmin, a.hmax + 1); EH = HS * EB1; OMH = HS * W1; KH = OMH / C; NH = len(HS)
AMPS = (0.5, -1.0, 0.5)


def drift_slip(g):
    b = np.sqrt(1.0 - 1.0 / g ** 2)
    return 1.0 / (g ** 2 * b * (1.0 + b))


def b0(lamu, K):
    return K / (0.93372904 * lamu * 100.0)


# ---- three-pole segment: half-sine poles with peak fields +B0/2, -B0, +B0/2
def by_tri(z, z0, lamu, K):
    By = np.zeros_like(z); hp = lamu / 2; B0 = b0(lamu, K)
    for i, amp in enumerate(AMPS):
        za = z0 + i * hp; m = (z >= za) & (z < za + hp)
        By[m] = amp * B0 * np.abs(np.sin(np.pi * (z[m] - za) / hp))
    return By


def slip_tri(lamu, K, g, nz=200001):
    z = np.linspace(0, 1.5 * lamu, nz); By = by_tri(z, 0.0, lamu, K)
    b = np.sqrt(1 - 1 / g ** 2); p = g * ME * C * b
    xp = -(EC / p) * np.concatenate([[0], np.cumsum(0.5 * (By[1:] + By[:-1]) * np.diff(z))])
    f = (xp ** 2 / (np.sqrt(1 + xp ** 2) + 1)) / b + drift_slip(g)
    return float(np.trapezoid(f, z))


def solveK_tri(lamu, target, g):
    lo, hi = 0.1, 12.0
    for _ in range(70):
        K = 0.5 * (lo + hi); lo, hi = (K, hi) if slip_tri(lamu, K, g) < target else (lo, K)
    return 0.5 * (lo + hi)


def design(typ, hr, nmax):
    lamu = a.lamu
    KR = float(np.sqrt(2 * (2 * GD ** 2 * (LB1 / hr) / lamu - 1))); SR = slip_tri(lamu, KR, GD); ang = 0.5 * TH2 * 3 * lamu
    KD = solveK_tri(lamu, 2 * LB1 - SR - ang, GD); SD = slip_tri(lamu, KD, GD); Lel = 1.5 * lamu
    els = [dict(kind='R' if k % 2 == 0 else 'D', z0_m=k * Lel, lambda_u_m=lamu, K=KR if k % 2 == 0 else KD,
                slip_m=SR if k % 2 == 0 else SD, length_m=Lel) for k in range(2 * nmax - 1)]
    return dict(type=typ, hr=hr, lamu=lamu, KR=KR, KD=KD, SR=SR, SD=SD, ang=ang, Lel=Lel, els=els,
                B0R=b0(lamu, KR), B0D=b0(lamu, KD))


G = {}


def periods(nlist):
    """line sums of the periods in nlist, added into the slots s = n - r_j """
    x, xp, y, yp, gm, tau, st = (G[k] for k in ('x', 'xp', 'y', 'yp', 'gamma', 'tau', 'start'))
    CUTS = G['cuts']; NEL = G['nel']
    s_lo = min(nlist) - G['rmax']; s_hi = max(nlist); ns = s_hi - s_lo + 1
    A = {c: [np.zeros((ns, NH, NXS, NXS), complex), np.zeros((ns, NH, NXS, NXS), complex)] for c in CUTS}
    for n in nlist:
        i0, i1 = st[n - G['n0']], st[n - G['n0'] + 1]
        if i1 <= i0:
            continue
        xx, xxp, yy, yyp, g_, tt = x[i0:i1], xp[i0:i1], y[i0:i1], yp[i0:i1], gm[i0:i1], tau[i0:i1]
        sc = (G['g'] / g_) ** 2; ang = 0.5 * (xxp ** 2 + yyp ** 2)
        for j in range(NEL):
            lag = G['lag_lat'][j] * sc + ang * G['z0'][j] - G['lag_drift'][j]
            xm = xx + xxp * G['zc'][j]; ym = yy + yyp * G['zc'][j]; Dp = D - G['zc'][j]
            ph = tt + lag / C; qd = (xm ** 2 + ym ** 2) / (2 * Dp)
            c = np.exp(1j * (OMH[:, None] * ph[None, :] + KH[:, None] * qd[None, :]))
            q = KH[:, None] / Dp
            ry = np.empty((NH, NXS, len(ym)), complex); rx = np.empty_like(ry)
            ry[:, 0] = np.exp(-1j * q * X[0] * ym[None, :]) * c; sy = np.exp(-1j * q * DXS * ym[None, :])
            rx[:, 0] = np.exp(-1j * q * X[0] * xm[None, :]); sx = np.exp(-1j * q * DXS * xm[None, :])
            for k in range(1, NXS):
                ry[:, k] = ry[:, k - 1] * sy; rx[:, k] = rx[:, k - 1] * sx
            S = np.matmul(ry, rx.transpose(0, 2, 1))
            s = n - G['r'][j] - s_lo
            Fx = G['Ex'][j] * S; Fy = G['Ey'][j] * S
            for cut in CUTS:
                if j < cut:
                    A[cut][0][s] += Fx; A[cut][1][s] += Fy
    return s_lo, A


def main():
    t00 = time.time()
    dsg = design(a.type, a.hr, a.nmax); ELS = dsg['els']; NEL = len(ELS)
    CUTS = [2 * n - 1 for n in range(1, a.nmax + 1)]
    log(f'=== {time.strftime("%Y-%m-%d %H:%M:%S")} relay_theory_h1.py {" ".join(sys.argv[1:])}  [tag {TAG}]')
    if not os.path.exists(LOGP) or os.path.getsize(LOGP) < 200:
        log(DOC)
    log(f'design {a.type} h_r {a.hr}: lambda_u {dsg["lamu"]*100:.4f} cm, element {dsg["Lel"]*100:.3f} cm; K_rad {dsg["KR"]:.6f} (B0 {dsg["B0R"]:.3f} T, '
        f'slip {dsg["SR"]*1e12:.2f} pm = {dsg["SR"]/LB1:.4f} lambda_b1 = {dsg["SR"]/(LB1/a.hr):.3f} lambda_b1/h_r, {dsg["SR"]/C*1e18:.3f} as); '
        f'K_delay {dsg["KD"]:.6f} (B0 {dsg["B0D"]:.3f} T, slip {dsg["SD"]/LB1:.4f} lambda_b1); pair slip + angular '
        f'{(dsg["SR"]+dsg["SD"]+dsg["ang"])/LB1:.6f} lambda_b1; {NEL} elements = {NEL*dsg["Lel"]:.3f} m for N = {a.nmax}')
    json.dump(dict(spec=a.spec, type=a.type, h_r=a.hr, lambda_u_m=dsg['lamu'], K_rad=dsg['KR'], K_delay=dsg['KD'], slip_rad_m=dsg['SR'], slip_delay_m=dsg['SD'],
                   mean_angular_delay_pair_m=dsg['ang'], element_length_m=dsg['Lel'], gamma_design=GD, lambda_b1_m=LB1,
                   elements=[dict(e, index=k + 1, slip_m_at_gamma_design=e['slip_m']) for k, e in enumerate(ELS)]),
              open(os.path.join(HERE, 'results', f'design_{TAG}.json'), 'w'), indent=1)
    if a.design_only:
        return
    WD = s3['data_dir']
    log(f'   entrance beam: {WD}')
    raw = {k: np.load(os.path.join(WD, f'{k}.npy'), mmap_mode='r') for k in ('x', 'xp', 'y', 'yp', 'gamma', 'tau', 'n')}
    nn = np.asarray(raw['n'])
    o = np.argsort(nn, kind='stable'); ns_ = nn[o]
    if a.wiggle == 'y':                     # the segments deflect the beam in y: exchange the transverse planes (Puffin 'plane' ux = 1)
        beam = dict(x=np.asarray(raw['y'])[o], xp=np.asarray(raw['yp'])[o], y=np.asarray(raw['x'])[o],
                    yp=np.asarray(raw['xp'])[o], gamma=np.asarray(raw['gamma'])[o], tau=np.asarray(raw['tau'])[o])
    else:                                  # the segments deflect the beam in x, as the FEL undulator (Puffin 'tri3pole' uy = 1)
        beam = dict(x=np.asarray(raw['x'])[o], xp=np.asarray(raw['xp'])[o], y=np.asarray(raw['y'])[o],
                    yp=np.asarray(raw['yp'])[o], gamma=np.asarray(raw['gamma'])[o], tau=np.asarray(raw['tau'])[o])
    g = float(np.mean(np.load(s3['beam_file'])['gamma']))
    n0, n1 = int(ns_.min()), int(ns_.max())
    start = np.searchsorted(ns_, np.arange(n0, n1 + 2)); cnt = np.diff(start)
    slipf = lambda e: slip_tri(e['lambda_u_m'], e['K'], g)
    lag, sacc, zprev, slips = [], 0.0, 0.0, []
    for e in ELS:
        sacc += (e['z0_m'] - zprev) * drift_slip(g); lag.append(sacc); sp = slipf(e); slips.append(sp)
        sacc += sp; zprev = e['z0_m'] + e['length_m']
    lag = np.array(lag); slips = np.array(slips)
    r = np.round((lag + 0.5 * slips) / LB1).astype(int)
    zc = np.array([e['z0_m'] + 0.5 * e['length_m'] for e in ELS])
    G.update(beam); G.update(g=g, lag_lat=lag, z0=np.array([e['z0_m'] for e in ELS]), zc=zc, r=r, rmax=int(r.max()), n0=n0, start=start,
                             cuts=CUTS, nel=NEL)
    G['lag_drift'] = G['z0'] * drift_slip(g)
    log(f'   {len(ns_)} macroparticles in periods {n0}..{n1}; reference gamma {g:.4f}; comb h = {HS[0]}..{HS[-1]} ({EH[0]:.1f}..{EH[-1]:.1f} eV); '
        f'r_j ' + ' '.join(str(v) for v in r))
    t0 = time.time()
    with Pool(min(a.nw, NEL)) as p:
        res = p.starmap(TF.field, [(e['z0_m'], e['lambda_u_m'], e['K'], g, EH, X, D) for e in ELS], chunksize=1)
    G['Ex'] = np.array([np.moveaxis(q[0], -1, 0) for q in res]); G['Ey'] = np.array([np.moveaxis(q[1], -1, 0) for q in res])
    del res
    log(f'   theory element fields on the comb (theory_field.py)  [{time.time()-t0:.0f} s]')
    t0 = time.time()
    nlist = list(range(n0, n1 + 1)); nw = min(a.nw, len(nlist))
    chunks = [nlist[i * len(nlist) // nw:(i + 1) * len(nlist) // nw] for i in range(nw)]
    s_min = n0 - G['rmax']; NS = n1 - s_min + 1
    A = {c: [np.zeros((NS, NH, NXS, NXS), complex), np.zeros((NS, NH, NXS, NXS), complex)] for c in CUTS}
    with Pool(nw) as p:
        for s_lo, Ap in p.imap_unordered(periods, chunks):
            i = s_lo - s_min
            for c in CUTS:
                for k in (0, 1):
                    A[c][k][i:i + Ap[c][k].shape[0]] += Ap[c][k]
    log(f'   line sums of {len(nlist)} periods x {NEL} elements x {NH} lines  [{time.time()-t0:.0f} s, {nw} workers]')
    # ---- analysis
    th = X / D; dOm = (th[1] - th[0]) ** 2; conv = EC * HB / 1e-3 * D ** 2 * 1e6
    wts = np.ones(NXS); wts[0] = wts[-1] = 0.5; W2 = np.outer(wts, wts)
    NT = a.nt; tt = np.arange(NT) * T1 / NT; dt = T1 / NT
    Kn = conv * dOm * 2 * np.pi / T1 ** 2
    X2 = X[None, :] ** 2 + X[:, None] ** 2
    ib = np.minimum((np.mod(G['tau'], T1) / dt).astype(np.int64), NT - 1)
    hist = np.bincount(np.repeat(np.arange(n1 - n0 + 1), cnt) * NT + ib, minlength=(n1 - n0 + 1) * NT).reshape(n1 - n0 + 1, NT).astype(float)
    sidx = np.arange(NS) + s_min
    out = dict(HS=HS, EB1=EB1, T1=T1, NT=NT, n0=n0, n1=n1, s_min=s_min, r=r, count=cnt, w=WMP, s_index=sidx, cuts=np.array(CUTS),
               **{f'design_{k}': v for k, v in dsg.items() if k != 'els'})
    Ed = np.exp(-1j * np.outer(np.arange(1, NH), W1 * tt))

    def power(Al):
        Cd = [sum(np.einsum('...hyx,yx->...', np.abs(q) ** 2, W2) for q in Al)]
        for d_ in range(1, NH):
            Cd.append(sum(np.einsum('...hyx,...hyx,yx->...', q[..., d_:, :, :], np.conj(q[..., :NH - d_, :, :]), W2) for q in Al))
        Cd = np.stack(Cd, -1)
        return Kn * (Cd[..., :1].real + 2 * np.real(Cd[..., 1:] @ Ed))

    def fwhm_c(Pt):
        return ptlib.fwhm(tt, np.roll(Pt, NT // 2 - int(np.argmax(Pt)))) * 1e21 if Pt.max() > 0 else np.nan

    def analyse(cut, hmax=None, hmin=None):
        L = sum(e['length_m'] for e in ELS[:cut]); zc_rel = 0.5 * L
        cf = np.exp(-1j * OMH[:, None, None] * X2[None] / (2 * C * (D - zc_rel)))
        hm = ((np.ones(NH, bool) if hmax is None else (HS <= hmax)) & (np.ones(NH, bool) if hmin is None else (HS >= hmin))).astype(float)[:, None, None]
        cfm = cf * hm
        P = np.concatenate([power([A[cut][0][i0:i0 + 128] * cfm[None] * WMP, A[cut][1][i0:i0 + 128] * cfm[None] * WMP])
                            for i0 in range(0, NS, 128)])
        e1 = np.exp(1j * np.outer(lag[:cut] - G['lag_drift'][:cut], OMH) / C)[:, :, None, None] * cfm[None]
        ker = power([G['Ex'][:cut] * e1, G['Ey'][:cut] * e1])                                   # (cut, NT) per element, per electron
        kr1 = power([(G['Ex'][:cut] * e1).sum(0)[None], (G['Ey'][:cut] * e1).sum(0)[None]])[0]   # one electron through the whole relay
        Hf = np.fft.fft(hist, axis=1); Kf = np.fft.fft(ker, axis=1)
        EXC = np.zeros((NS, NT))
        for j in range(cut):
            nn_ = sidx + r[j]; okn = (nn_ >= n0) & (nn_ <= n1)
            EXC[okn] += np.real(np.fft.ifft(Hf[nn_[okn] - n0] * Kf[j][None, :], axis=1))
        EXC *= (WMP * WMP - WMP)
        Pc = P - EXC
        Es = Pc.sum(1) * dt * 1e12; Pk = Pc.max(1) / 1e6
        FWc = np.array([fwhm_c(Pc[i]) for i in range(NS)])
        full = np.array([all(n0 <= s + r[j] <= n1 and cnt[s + r[j] - n0] > 0.5 * np.median(cnt) for j in range(cut)) for s in sidx])
        rr = r[:cut]; rmid = 0.5 * (rr.min() + rr.max())
        pos = (s3['s_a_m'] / C + (sidx + rmid + 0.5) * T1) * 1e15
        good = full & (Es > 0.1 * np.median(Es[full])) & (pos > 0.25) if full.any() else full
        return dict(L=L, P=Pc, E=Es, Pk=Pk, FWc=FWc, full=full, good=good, pos=pos, exc_frac=EXC[full].sum() / max(P[full].sum(), 1e-300),
                    k_el=fwhm_c(ker[0]), k_relay=fwhm_c(kr1))

    hsets = [int(v) for v in a.hsets.split(',') if v.strip()]
    log(f'   N   L (m)  | good  E mean (pJ) rms/mean  peak (MW) | FWHM median  p10   p90  (zs)  < 1 as   < 900 zs  E-weighted < 1 as | '
        f'single-e kernel: element / relay (zs) | excess')
    T1z = T1 * 1e21
    for cut in CUTS:
        q = analyse(cut); gd_ = q['good']; Nr = (cut + 1) // 2
        E, F = q['E'][gd_], q['FWc'][gd_]
        st = (gd_.sum(), E.mean(), E.std() / E.mean(), q['Pk'][gd_].mean(), np.median(F), np.percentile(F, 10), np.percentile(F, 90),
              np.mean(F < 1000), np.mean(F < 900), np.sum(E * (F < 1000)) / E.sum())
        log(f'  {Nr:2d}  {q["L"]:5.3f}  | {st[0]:5d}  {st[1]:9.1f}  {st[2]:6.3f}  {st[3]:8.1f}  |  {st[4]:6.0f}  {st[5]:5.0f}  {st[6]:5.0f}       '
            f'{100*st[7]:5.1f} %  {100*st[8]:5.1f} %   {100*st[9]:5.1f} %          |  {q["k_el"]:5.0f} / {q["k_relay"]:5.0f}                 | {q["exc_frac"]:.4f}')
        out.update({f'E_{cut}': q['E'], f'Pk_{cut}': q['Pk'], f'FWc_{cut}': q['FWc'], f'full_{cut}': q['full'], f'good_{cut}': q['good'],
                    f'pos_{cut}': q['pos'], f'kel_{cut}': q['k_el'], f'krelay_{cut}': q['k_relay'], f'stats_{cut}': np.array(st, float)})
        if cut == CUTS[-1] or cut in (1, 9, 27):
            out[f'P_{cut}'] = q['P'].astype(np.float32)
        if cut in (1, 27):                         # on-axis line amplitudes per slot (x polarisation, centre pixel) and line energies
            icx = NXS // 2
            out[f'Aax_{cut}'] = (A[cut][0][:, :, icx, icx] * WMP).astype(np.complex64)
            out['tt'] = tt
            for hh in HS:
                out[f'Eline_{cut}_h{int(hh)}'] = analyse(cut, hmax=int(hh), hmin=int(hh))['E']
        if a.hmin < 2:
            q2 = analyse(cut, hmin=2); q1 = analyse(cut, hmax=a.hmin, hmin=a.hmin)
            log(f'        h >= 2 only (same pulses): E mean {q2["E"][gd_].mean():.2f} pJ, peak {q2["Pk"][gd_].mean():.3f} MW, FWHM mean {np.nanmean(q2["FWc"][gd_]):.0f} zs; '
                f'h = 1 line alone: E mean {q1["E"][gd_].mean():.3f} pJ ({q1["E"][gd_].sum() / q2["E"][gd_].sum():.4f} of h >= 2)')
            out.update({f'E_{cut}_h2': q2['E'], f'Pk_{cut}_h2': q2['Pk'], f'FWc_{cut}_h2': q2['FWc'], f'E_{cut}_line1': q1['E']})
        for H in hsets:
            qh = analyse(cut, H); Fh = qh['FWc'][gd_]; Eh_ = qh['E'][gd_]
            log(f'        h <= {H}: E mean {Eh_.mean():.1f} pJ, FWHM median {np.median(Fh):.0f} zs, p90 {np.percentile(Fh, 90):.0f}, < 1 as {100*np.mean(Fh < 1000):.1f} %')
            out.update({f'E_{cut}_H{H}': qh['E'], f'FWc_{cut}_H{H}': qh['FWc']})
    np.savez_compressed(os.path.join(HERE, 'results', f'relay_{TAG}.npz'), **out)
    log(f'   wrote results/relay_{TAG}.npz  [total {time.time()-t00:.0f} s]')


if __name__ == '__main__':
    main()
