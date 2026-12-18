"""Time-domain / slot analysis. Settings: NT = 32768 (time step 25 zs on the 827 as analysis period of the 5 eV grid); the slot period
T1 = lambda_b1/c is set with set_lambda1() (the self-seeded beam's microbunch period 1.24311 nm, not 1.24 nm).
ELO = lower photon-energy cut (eV) used by pt() and td(); set ptlib.ELO to change it."""
import numpy as np

C = 299792458.0; EC = 1.602176634e-19; HB = 1.054571817e-34; LAM1 = 1.24e-9; T1 = LAM1 / C
ELO = 1500.0; NT = 32768; D = 50.0; E1 = 999.873


def set_lambda1(lam):
    """slot period of slots(): T1 = lam / c"""
    global LAM1, T1, E1
    LAM1 = float(lam); T1 = LAM1 / C; E1 = 2 * np.pi * HB * C / (EC * LAM1)

COL = dict(puf='#2a78d6', srw='#eb6834', mod='#1baf7a', ink='#0b0b0b', ink2='#52514e', grid='#d9d8d4')
def pt(Fx, Fy, x, E, L):
    """Unrolled whole-beam P(t) and on-axis I0(t) [SRW units], t = 0..Tw (t = 0 <-> reference arrival time)."""
    om = E * EC / HB; dom = om[1] - om[0]
    wts = np.ones(len(x)); wts[0] = wts[-1] = 0.5; W2 = np.outer(wts, wts)
    kb = np.where(E >= ELO)[0]; omb = om[kb]
    Tw = 2 * np.pi / dom; dt = Tw / NT; t = np.arange(NT) * dt; ph0 = np.exp(-1j * omb[0] * t); zc = 0.5 * L
    X2 = x[None, :] ** 2 + x[:, None] ** 2; ic = len(x) // 2
    P = np.zeros(NT); I0 = None
    for iy in range(len(x)):
        for ix in range(len(x)):
            cf = np.exp(-1j * omb * X2[iy, ix] / (2 * C * (D - zc)))
            pp = np.zeros(NT)
            for F in (Fx, Fy):
                pad = np.zeros(NT, complex); pad[:len(kb)] = F[iy, ix, kb] * cf
                pp += np.abs(ph0 * np.fft.fft(pad)) ** 2
            P += W2[iy, ix] * pp
            if iy == ic and ix == ic:
                I0 = pp
    return t, dt, Tw, P, I0, W2, kb


def kernel(F1x, F1y, x, E, L):
    """Single-electron intensity and normalized time kernels (whole beam, on axis), not rolled."""
    t, dt, Tw, P, I0, W2, kb = pt(F1x, F1y, x, E, L)
    return np.abs(F1x) ** 2 + np.abs(F1y) ** 2, P / (P.sum() * dt), I0 / (I0.sum() * dt)


def td(Fx, Fy, Iexc, K, Kax, tau, x, E, L, tc=None):
    """Coherent (+ real incoherent) power P(t) [W], on-axis intensity I0(t) [arb.], dU/dE [J/eV].
    tc: time put at the centre of the returned axis ts (default: the circular power centroid; for pieces of a whole bunch a fixed
    geometric centre, because the centroid of a piece with a dark end can push the field across the period Tw).
    t = 0 is the arrival time of a particle with tau = 0; the returned dict also holds tc."""
    om = E * EC / HB; dom = om[1] - om[0]; th = x / D; dOm = (th[1] - th[0]) ** 2
    conv = EC * HB / 1e-3 * D ** 2 * 1e6
    t, dt, Tw, P, I0, W2, kb = pt(Fx, Fy, x, E, L); ic = len(x) // 2
    coh = np.abs(Fx) ** 2 + np.abs(Fy) ** 2 - Iexc
    U = float((coh[:, :, kb] * W2[:, :, None]).sum() * conv * dOm * dom)
    dUdE = (coh * W2[:, :, None]).sum((0, 1)) * conv * dOm * (EC / HB)
    exc = float((Iexc[:, :, kb] * W2[:, :, None]).sum() * NT); exc0 = float(Iexc[ic, ic, kb].sum() * NT)
    h = np.histogram(np.mod(tau, Tw), NT, (0, Tw))[0].astype(float); h /= h.sum()
    dens = np.real(np.fft.ifft(np.fft.fft(h) * np.fft.fft(K))); dens /= dens.sum()
    dens0 = np.real(np.fft.ifft(np.fft.fft(h) * np.fft.fft(Kax))); dens0 /= dens0.sum()
    Pc = P - exc * dens; I0c = I0 - exc0 * dens0
    Pw = Pc * (U / (Pc.sum() * dt))
    if tc is None:
        tc = np.angle(np.sum(np.maximum(Pw, 0) * np.exp(2j * np.pi * t / Tw))) / (2 * np.pi) * Tw
    ts = (t - tc + Tw / 2) % Tw - Tw / 2; o = np.argsort(ts)
    return dict(ts=ts[o], P=Pw[o], I0=I0c[o], U=U, dUdE=dUdE, E=E, tc=tc)


def fwhm(tt, pp):
    ip = int(np.argmax(pp)); h = pp[ip] / 2
    il = ip
    while il > 0 and pp[il] > h:
        il -= 1
    ir = ip
    while ir < len(pp) - 1 and pp[ir] > h:
        ir += 1
    tl = tt[il] + (h - pp[il]) / (pp[il + 1] - pp[il]) * (tt[il + 1] - tt[il]) if il < ip else tt[il]
    tr = tt[ir - 1] + (h - pp[ir - 1]) / (pp[ir] - pp[ir - 1]) * (tt[ir] - tt[ir - 1]) if ir > ip else tt[ir]
    return tr - tl


def slots(r, M, N, p_min):
    ts, P, I0 = r['ts'], r['P'], r['I0']; dt = ts[1] - ts[0]
    e_ = np.linspace(0, T1, 206); ph = np.mod(ts, T1)
    fold = np.histogram(ph, e_, weights=P)[0] / np.maximum(np.histogram(ph, e_)[0], 1)
    i = int(np.argmin(fold)); pmin = 0.5 * (e_[i] + e_[i + 1])
    S = []
    for k in range(int(np.floor((ts[0] - pmin) / T1)), int(np.ceil((ts[-1] - pmin) / T1))):
        ta = pmin + k * T1; m = (ts >= ta) & (ts < ta + T1)
        if m.any():
            S.append((ta, m))
    U = np.array([P[m].sum() * dt for _, m in S]); n = M + N - 1
    i0 = int(np.argmax([U[j:j + n].sum() for j in range(len(U) - n + 1)]))
    out = {}
    for it, (ta, m) in enumerate(S[i0:i0 + n]):
        tt, pp, qq = ts[m], P[m], I0[m]
        out[p_min + (M - 1) - it] = dict(idx_t=it, full=bool(N - 1 <= it < M), ta=ta, E=pp.sum() * dt * 1e12, Pk=pp.max() / 1e6,
                                         FW=fwhm(tt, pp) * 1e21, FW0=fwhm(tt, qq) * 1e21, tpk=tt[np.argmax(pp)])
    return out


def slots_geo(r, M, N, p_min, ts_head):
    """As slots(), but the block of M + N - 1 slots is placed by geometry instead of by maximum energy (for pieces of a whole bunch,
    where the dark tail or head of the bunch makes the energy maximum slide): the first slot of the block (it = 0, the head-most light slot)
    is the one that contains the time ts_head.  Slot edges at the minimum of the folded power, as in slots()."""
    ts, P, I0 = r['ts'], r['P'], r['I0']; dt = ts[1] - ts[0]
    e_ = np.linspace(0, T1, 206); ph = np.mod(ts, T1)
    fold = np.histogram(ph, e_, weights=P)[0] / np.maximum(np.histogram(ph, e_)[0], 1)
    i = int(np.argmin(fold)); pmin = 0.5 * (e_[i] + e_[i + 1])
    k0 = int(np.floor((ts_head - pmin) / T1)); n = M + N - 1
    assert pmin + k0 * T1 >= ts[0] and pmin + (k0 + n) * T1 <= ts[-1] + dt, 'geometric slot block outside the time axis'
    out = {}
    for it in range(n):
        ta = pmin + (k0 + it) * T1; m = (ts >= ta) & (ts < ta + T1)
        tt, pp, qq = ts[m], P[m], I0[m]
        out[p_min + (M - 1) - it] = dict(idx_t=it, full=bool(N - 1 <= it < M), ta=ta, E=pp.sum() * dt * 1e12, Pk=pp.max() / 1e6,
                                         FW=fwhm(tt, pp) * 1e21, FW0=fwhm(tt, qq) * 1e21, tpk=tt[np.argmax(pp)])
    return out


def align(A, B, sA, sB, pref, window_p):
    """Shift B's time axis so that its slots coincide with A's: coarse by the slot edge of p = pref, fine by cross-correlation."""
    s0 = sA[pref]['ta'] - sB[pref]['ta']
    lo = min(sA[p]['ta'] for p in window_p); hi = max(sA[p]['ta'] for p in window_p) + T1
    m = (A['ts'] >= lo) & (A['ts'] < hi)
    ds = np.arange(-80e-21, 80.01e-21, 0.25e-21)
    cc = [np.sum(A['P'][m] * np.interp(A['ts'][m], B['ts'] + s0 + d, B['P'])) for d in ds]
    return s0 + ds[int(np.argmax(cc))], ds[int(np.argmax(cc))]


