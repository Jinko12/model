r"""Single-electron field of one three-pole segment on the observation screen, from theory.
The off-axis generalisation of main-text Eq. (2) (paraxial, ultra-relativistic): for the reference electron (on axis at the afterburner
entrance z = 0, Lorentz factor gamma) the orbit inside the segment is gamma x' = K G(k_w (z - z0)) (SM Eq. (S2)), x = int x' dz, and
    E~_perp(X, omega) = E0 int exp[i omega t_obs(z)] d f(z),   f = 2 u / (1 + |u|^2),   u = gamma (beta_perp - theta),
    theta = X / (L_s - z_c),   E0 = e gamma / (4 pi eps0 c (L_s - z_c)),
    c t_obs(z) - L_s = int_0^z (1 + gamma^2 x'^2) / (2 gamma^2) dz' + |X - x(z)|^2 / (2 (L_s - z)).
f is constant outside the segment (x' = 0, theta fixed), so the integral runs over the segment only.  The field is returned in the units
the summation model and its analysis use (sqrt(photons/s/0.1%bw/mm^2) for 1 A: factor sqrt(eps0 c 1e-9 / (pi hbar e)) on E~ in SI).
Validated against an independent near-field Lienard-Wiechert integration of
the same orbit: magnitudes equal within 3.5e-4 at every line, a common phase convention factor i, residual phase < 0.016 rad at h = 12."""
import numpy as np
C = 299792458.0; EC = 1.602176634e-19; HB = 1.054571817e-34; EPS0 = 8.8541878128e-12
UNIT = np.sqrt(EPS0 * C * 1e-9 / (np.pi * HB * EC))


def G_tri(phi):
    """gamma x' / K of the three-pole segment (SM Eq. (S2)), phi = k_w (z - z0) in [0, 3 pi]."""
    return np.where(phi < np.pi, 0.5 * (1 - np.cos(phi)), np.where(phi < 2 * np.pi, -np.cos(phi), -0.5 * (1 + np.cos(phi))))


def field(z0, lamu, K, g, E_eV, X, D, nz=24001):
    """(Ex, Ey), shape (len(X), len(X), len(E_eV)) indexed [iy, ix, ie], on the screen X x X at distance D from z = 0."""
    kw = 2 * np.pi / lamu; L = 1.5 * lamu; zc = z0 + 0.5 * L
    z = z0 + np.linspace(0.0, L, nz); gx = K * G_tri(kw * (z - z0)); xp = gx / g; dz = z[1] - z[0]
    x = np.concatenate([[0.0], np.cumsum(0.5 * (xp[1:] + xp[:-1]) * dz)])
    lag = z0 / (2 * g ** 2) + np.concatenate([[0.0], np.cumsum(0.5 * ((1 + gx[1:] ** 2) + (1 + gx[:-1] ** 2)) * dz)]) / (2 * g ** 2)
    k = np.asarray(E_eV) * EC / (HB * C)                                    # omega / c
    zm, xm, lagm = 0.5 * (z[1:] + z[:-1]), 0.5 * (x[1:] + x[:-1]), 0.5 * (lag[1:] + lag[:-1])
    E0 = EC * g / (4 * np.pi * EPS0 * C * (D - zc)) * UNIT
    NX = len(X); Ex = np.zeros((NX, NX, len(k)), complex); Ey = np.zeros_like(Ex)
    for iy, Yv in enumerate(X):
        for ix, Xv in enumerate(X):
            ux = gx - g * Xv / (D - zc); uy = -g * Yv / (D - zc)
            den = 1 + ux ** 2 + uy ** 2
            ph = np.exp(1j * np.outer(k, lagm + ((Xv - xm) ** 2 + Yv ** 2) / (2 * (D - zm))))
            Ex[iy, ix] = E0 * (ph @ np.diff(2 * ux / den)); Ey[iy, ix] = E0 * (ph @ np.diff(2 * uy / den))
    return Ex, Ey
