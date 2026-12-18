# Coherent-summation model

An independent calculation of the radiation of the alternating-period afterburner, used in the paper as the comparison for the
three-dimensional Puffin simulation (Supplemental Material, section "Coherent-summation model", and the comparison with Puffin).

## Model

While the electrons cross the afterburner their energy changes by about 10⁻⁵, so the radiation does not act back on them and the
output field is the linear superposition of the fields of every electron in every segment. Relative to a reference electron entering
on axis, each electron differs only by a time shift, a transverse shift and small energy and angle deviations. The far field of the
reference electron on the observation screen is therefore computed once per segment, from its closed-form orbit in the three-pole
field (`code/theory_field.py`, the off-axis form of the main-text Eq. (2)); every macroparticle adds it with the phase of its arrival
time (slippage with its own energy, entrance angle) and of its transverse position (`code/relay_theory_h1.py`).

The beam current repeats with the period T1 = λ1/c. The field on the screen is written, period by period, as complex amplitudes of
the comb lines hω1. The radiation of segment k reaches the output slot s from the microbunch of period s + r_k,
r_k = round[(S0_k + S_k/2)/λ1], so one slot collects the midpoint radiation of N_s successive microbunches. The excess of the
macroparticle self-coherence ((w² − w) single-electron intensities for a macroparticle of w electrons) is subtracted. For every slot
the angle-integrated envelope power P_s(t) = Σ_X |Σ_h A_h(s, X) e^{−ihω1 t}|² gives the pulse energy (integral over the slot), the
peak power and the FWHM. Good pulses: full slot, energy above 10 % of the median, position in the bunch above 0.25 fs.

The model has no free parameter. It includes the dispersion of every segment acting on the energy deviation of every electron, the
entrance angles, the three-dimensional beam and the complete single-electron field of every segment (off-axis radiation and the
radiation of the segment ends). Neglected: the change of electron energy and angle inside the afterburner; inside a segment, the
change of the field with the electron energy (10⁻³) and the resulting phase (at most 0.1 rad at h = 8); the shift of the angular
distribution by the source offset (below 1 μrad); collective effects (longitudinal space charge lowers the exit peak power by an
estimated 1.5–3 %). See "Known limitations" for two approximations that matter at the percent level.

In the code and its outputs the U segments are the elements labelled 'R' (K_rad) and the W segments those labelled 'D' (K_delay);
both kinds radiate, and the model sums the fields of all segments.

## Files

| Path | Content |
|---|---|
| `code/theory_field.py` | Far field of the reference electron of one segment on the screen |
| `code/relay_theory_h1.py` | Afterburner design, sum over macroparticles, subtraction of the self-coherence excess, pulse analysis |
| `zs_relay3m/src/` | Libraries: `puffinlib.py` (screen at 50 m, 31 × 31 points, ±1.5 mm; Puffin interface, unused here), `ptlib.py` (FWHM) |
| `input/spec.json` | Entrance-beam parameters: λ1 = 0.851529 nm, γ_design = 15644.91, w = 8.641 electrons per macroparticle |
| `input/entrance_beam/` | Place for the entrance beam (2.89 × 10⁷ macroparticles, 1.7 GB; not included, available upon reasonable request, see its README) |
| `reference/pulses_q1r75_z22.22_tri_h6_H8_hmin1_n21.npz` | Energy (pJ), peak power (MW), FWHM (zs), good-pulse flag and bunch position of every slot after N = 1, 3, ..., 41 segments, from the run used in the paper |
| `run_model.sh`, `check_rerun.py` | Run the model as for the paper and compare with `reference/` |
| `validation/validate_kernel_all_h1.py` | The single-electron field of all 43 segments against an exact Liénard–Wiechert integration (SRW) on the screen, h = 1–12; log included |

## Run

    PYTHON=/path/to/python3 bash run_model.sh 40      # 40 worker processes

Needs Linux or macOS (the worker pool uses the fork start method), Python 3 with NumPy ≥ 2.0, SciPy and h5py (h5py only because
`puffinlib.py` is imported for the screen definition), the entrance beam in `input/entrance_beam/`, about 25 minutes on 40 cores
and about 40 GB of memory. An existing output file stops the run. The run of the paper used

    python relay_theory_h1.py --spec <spec.json> --type tri --hr 6 --nmax 21 --lamu 0.05 --wiggle x --nw 40 --hmax 8 --hmin 1 \
           --tag-suffix _hmin1_n21

(41 segments U1 W1 ... U21, λ_w = 5 cm, segment length 7.5 cm, K_U = 0.88259, K_W = 4.59206, comb lines h = 1–8, every odd segment
count analysed). The output name does not contain `--hmin`; give `--tag-suffix`. `check_rerun.py` requires the same good pulses and
energy, peak power and FWHM equal to 10⁻⁹ (relative) for every segment count. A rerun of this folder on the authors' machine
reproduced the paper's run exactly (relative difference 0).

## Accuracy

- Single-electron field (`validation/`): over 43 segments, 31 × 31 screen points and the lines h = 1–12, after one common phase
  convention: relative rms difference below 7 × 10⁻³, amplitude within 1.4 % and phase within 0.033 rad where the field exceeds
  10 % of its maximum.
- Lines against a continuous spectrum: for 34 pulses at the bunch centre after 27 segments, the pulse energy, peak power and FWHM
  from the comb lines differ by at most 0.9 %, 0.6 % and 0.7 % from a calculation on a continuous 250 eV–12.25 keV spectrum.
- Against Puffin, pulse by pulse over the whole bunch: after one segment the means of energy, peak power and FWHM agree within 1 %;
  after 27 segments Puffin is 13 % (energy) and 8 % (peak power) lower. About three quarters of the energy difference and half of
  the peak-power difference come from the fundamental line: the source term of Puffin's paraxial wave equation has no
  charge-density-gradient term, and Puffin underestimates the off-axis fundamental radiation of the high-K segments W.

## Pulse analysis: time reference

Before the power is summed over the screen, the time at every screen point X is referred to a sphere centred at the middle of the
afterburner: the paraxial path |X|²/(2c(L_s − L/2)) is removed (`cf` in `relay_theory_h1.py`, the same as `ptlib.pt`, which
analyses Puffin). The pulse is thus the far-field pulse as seen from the afterburner; summing the power on the flat screen without
this reference would smear the pulse (peak power about 40 % lower). Centring the sphere at the entrance or the exit instead changes
the peak power by at most 1.1 %.

## Known limitations

- **Rotation of the single-electron pattern.** A macroparticle's field is the reference field with the phase of its time and
  position shift; the rotation of the pattern by its entrance angle is neglected. The orbit of W is displaced by 6 μm at its middle,
  so the phase of its pattern changes over 3–7 μrad, comparable to the beam divergence of 2 μrad. Including the rotation (second-order
  moments of the angles) changed, in five test slots after 27 segments, the pulse energy by −0.5 to −1.2 %, the peak power by −0.9
  to −2.7 % and the FWHM by +0.6 to +2.0 %. Puffin includes it.
- **Beamlets.** The entrance beam comes from Genesis 1.3, which loads macroparticles in beamlets: 2 to 8 macroparticles share the
  same transverse coordinates. The subtraction of the self-coherence excess assumes independent macroparticles, so the cross terms
  inside a beamlet remain as excess incoherent radiation. After a single segment this is roughly 15 % of the pulse energy (the
  incoherent radiation is 5.6 times the shot noise of the real electrons); after 27 segments about 1 %. Puffin uses the same
  macroparticles and is affected in the same way.
