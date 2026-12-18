# Code for "Single-Cycle Zeptosecond X-Ray Pulse Trains from Free-Electron-Laser Microbunches"

This repository contains the two codes used for the radiation of the alternating-period afterburner in the paper:

| Folder | What it is | Used for |
|---|---|---|
| [`puffin-tri3pole/`](puffin-tri3pole/README.md) | A patch for the unaveraged three-dimensional FEL code [Puffin](https://github.com/UKFELs/Puffin) that adds `tri3pole`, a single-period three-pole undulator segment (peak fields +B0/2, −B0, +B0/2), with a build script and tests | All three-dimensional simulations of the paper |
| [`summation-model/`](summation-model/README.md) | The coherent-summation model: the field of every macroparticle in every segment, summed coherently, with the single-electron field of each segment computed from its orbit | The independent comparison with Puffin (main text and Supplemental Material) |

The afterburner alternates low-K single-period segments U and high-K single-period segments W. The slippage of a U–W pair is two
fundamental wavelengths, so the radiation of each segment, which is equivalent for all harmonics to a flash at the segment's
midpoint, adds in phase with that of the next microbunch in the next segment.

## Data

The full entrance beam (2.9 × 10⁷ macroparticles from a Genesis 1.3 simulation of a self-seeded FEL, 1.7 GB) and the full
simulation outputs are not included in this repository; they are available from the corresponding author upon reasonable request.
The Puffin tests in `puffin-tri3pole/tests/` use a small two-segment deck that is included here.

## Requirements

- Puffin: git, gfortran and MPI (mpif90), CMake, FFTW3 with MPI, parallel HDF5; see `puffin-tri3pole/build_puffin.sh`.
- Summation model: Python 3 with NumPy and SciPy; the optional comparison with SRW needs `srwpy`.

## License

BSD 3-Clause, see `LICENSE`. The patch modifies Puffin (University of Strathclyde), whose own BSD 3-Clause license is in
`puffin-tri3pole/LICENSE-Puffin.txt`.

## Citation

If you use this code, please cite the paper (reference to be added) and, for Puffin, L. T. Campbell and B. W. J. McNeil,
Phys. Plasmas 19, 093119 (2012).
