# `tri3pole`: a single-period three-pole undulator segment for Puffin

This patch adds one undulator type, `tri3pole`, to the unaveraged three-dimensional FEL code Puffin. One `tri3pole` module is a single self-closing segment of length 1.5 λ_w. It was written for afterburners built from alternating single-period segments, where the entrance and exit matching that Puffin applies to its multi-period undulators cannot be used.

- Base: [UKFELs/Puffin](https://github.com/UKFELs/Puffin), commit `157f473590b59f4716f7bdeaaed991c99f09d0b5`. Puffin is
  Copyright (c) 2012-2018 University of Strathclyde and distributed under the BSD 3-Clause license (`LICENSE-Puffin.txt`).
- `puffin_tri3pole.patch`: the patch (four source files, about 180 added lines).
- `build_puffin.sh`: clones the base commit, applies the patch and builds with the settings used for the paper.
- `tests/`: input checks, a two-segment test deck and the reference output of the binary used for the paper (`tests/run_tests.sh`).

The physics of this version is that of the code that produced the results of the paper; it only adds input checks (see
"Version" below). On the test deck it reproduces the paper's binary to a relative difference of 9e-16, and a build made with
`build_puffin.sh` from the GitHub commit passes `tests/run_tests.sh`.

## Field

With z measured from the entrance of the module and k_w = 2π/λ_w,

    B_y(z) = B_0 A(k_w z) sin(k_w z),   0 ≤ k_w z ≤ 3π,
    A = 1/2 for k_w z < π,   A = 1 for π ≤ k_w z < 2π,   A = 1/2 for k_w z ≥ 2π,

and B_x = B_z = 0. The three half-sine poles have peak fields +B_0/2, −B_0, +B_0/2. Both field integrals vanish, so an electron leaves the segment on the line it came in on, and the deflection angle crosses zero once, at the middle of the segment.

With K = e B_0 λ_w / (2π m c), the normalised angle g = γ x′ is K(1 − cos k_w z)/2, −K cos k_w z and −K(1 + cos k_w z)/2 on the three poles. Its mean square over the segment is 5K²/12, so the slippage of the radiation over one segment is

    S = (1.5 λ_w / 2γ²) (1 + 5K²/12) + (1.5 λ_w / 2) (x′₀² + y′₀²),

where x′₀, y′₀ are the angles of the electron at the entrance. The transverse offset at the middle of the segment is (K/γ) λ_w (1/4 + 1/2π).

## Use

Build:

    bash build_puffin.sh                 # clones UKFELs/Puffin at the base commit into ./Puffin, patches, builds ./install/bin/puffin
    bash build_puffin.sh /path/to/Puffin # or use an existing checkout of the base commit

or by hand:

    cd Puffin            # a checkout of the base commit
    patch -p1 < puffin_tri3pole.patch

`build_puffin.sh` shows the CMake settings. The flag `-ffree-line-length-none` is needed with gfortran, because two upstream files (`io/hdf5_puff_coll.f90`, `macroparticle_generation/simple_electron_gen.f90`) have lines longer than 132 characters.

In the main input file:

    zundType       = 'tri3pole'
    saw            = <K of the reference segment>
    lambda_w       = <λ_w>
    nPeriods       = 1
    stepsPerPeriod = <even number>
    taper          = 0.0
    qUndEnds       = .false.
    qFocussing     = .false.
    lattFile       = '<lattice file>'

In the lattice file, one line per segment:

    UN 'tri3pole' 1 <factor> 0.0 <steps per period> 0.0 1.0 0.0 0.0

K of a segment is `saw` times `<factor>`. The fields of the line are the stock ones (type, periods, field factor, taper, steps per period, ux, uy, kbnx, kbny). A segment takes 1.5 × (steps per period) integration steps. Without a lattice file the run is one segment with K = `saw`.

## Restrictions

The code stops at setup with an error message if one of these is violated. The message goes to the standard output and the exit code is 0, as for the other input errors of Puffin. `nPeriods` and `stepsPerPeriod` of the main input file are checked also when a lattice file is used.

- one period per module (a module is one segment; it is not repeated);
- an even number of steps per period, at least 2, so that the pole boundaries at k_w z = π, 2π, 3π are step boundaries;
- zero taper;
- `qFocussing = .false.` (the in-undulator strong-focusing term of Puffin scales with the field factor of each module);
- a lattice file must not mix `tri3pole` with the stock undulator types (the stock types are matched in and out assuming their own entrance phase).

Other points to know:

- The field is that on the plane y = 0. It does not depend on x or y, so there is no natural focusing and the field is not a solution of Maxwell's equations off the plane. This is adequate when the beam size is much smaller than λ_w/2π and the natural focusing length √2 γ/(K k_w) is much longer than the device.
- The field is continuous at the pole boundaries; its gradient is not.
- `ux`, `uy` of the lattice line and `qUndEnds` are ignored for this type. The electrons are deflected in x.
- The scaling of the run (aw_rms, the reference resonant wavelength of the mesh) is that of a planar undulator with the same `saw`. It is a reference only; the slippage of each segment follows from its own field.
- No entrance matching, exit matching or re-centring of the beam is applied to a `tri3pole` module.
- The stock undulator types are not changed by the patch.

## What the patch changes

| File | Change |
|---|---|
| `puffin/lib/undulator/bfields.f90` | The field above in the three field routines (B_x = 0, B_y, B_z = 0). |
| `puffin/lib/acc_lattice.f90` | Lattice reader: 1.5 × steps per period for a `tri3pole` module; input checks. |
| `puffin/lib/setup/setup_calcs.f90` | Planar scaling and zero natural focusing for the type; step number and length of the single-undulator case; input checks. |
| `puffin/lib/undulator.f90` | No `matchIn`, `matchOut`, `correctTrans` for the type. |

## Checks

From the electron dumps of a three-segment run (K = 0.8825, 4.592, 0.8825; γ = 15644; λ_w = 5 cm; 60 steps per period; 4.9 × 10⁵ macroparticles, radiation field on), particle by particle:

- exit angle minus entrance angle: below 2 × 10⁻⁶ K/γ;
- exit offset with the drift removed: below 0.5 nm;
- offset at the middle of the segment: equal to (K/γ) λ_w (1/4 + 1/2π) within 10⁻⁶;
- slippage per segment: equal to the expression above within 10⁻⁵.

The input checks were tested one by one (two periods, odd, zero and negative step numbers, taper, strong focusing, mixed lattice, with and without a lattice file). A stock `planepole` run without a lattice file gives the same electron coordinates as unpatched Puffin to rounding (relative difference below 10⁻¹⁶).

## Tests

    bash tests/run_tests.sh install/bin/puffin 4      # binary, number of MPI ranks

The script runs the twelve invalid inputs (each must stop at setup), the two-segment test deck (U with K = 0.8825, then W with
K = 4.592; 4.9 × 10⁵ macroparticles from an FEL simulation; 64 × 64 transverse mesh; a few minutes on 4 ranks) and the same first
segment in single-undulator mode. The deck's output is compared with `tests/reference/summary_reference.json`, made with the
binary that produced the results of the paper on 24 ranks × 2 threads. With the same rank count a rebuild agrees to 10⁻¹⁵; with
another rank count the parallel summation order changes and the FEL interaction amplifies it to about 10⁻⁵, so the tolerance is
10⁻⁴. A 0.1 % change of K of the second segment fails the comparison.

## Version

1.0. The patch used for the paper, with input checks added: a run stops at setup for more than one period per segment, odd or
zero or negative step numbers, taper, strong focusing and lattices that mix `tri3pole` with stock types (the check of the main input
file names the file), and the type assignment is restricted to `tri3pole`. The physics and the integration are those of the
paper's runs (identical results).
