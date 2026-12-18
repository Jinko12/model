#!/bin/bash
# Build Puffin with the tri3pole patch.
#   bash build_puffin.sh [Puffin source directory]
# Without an argument the script clones UKFELs/Puffin at the base commit into ./Puffin. It applies puffin_tri3pole.patch
# (once), builds with the settings of the paper's runs (Release, MPI on, MKL off; GNU Fortran 13.3 and Open MPI 4.1.6 were used)
# and installs to ./install/bin/puffin.
# -ffree-line-length-none is required: two upstream source files have lines longer than 132 characters.
# Needs git, gfortran + mpif90, CMake, FFTW3 with its MPI library, parallel HDF5 (Fortran).
# Ubuntu: sudo apt install git gfortran cmake openmpi-bin libopenmpi-dev libfftw3-dev libfftw3-mpi-dev libhdf5-openmpi-dev
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE=157f473590b59f4716f7bdeaaed991c99f09d0b5
SRC="${1:-$HERE/Puffin}"
if [ ! -d "$SRC" ]; then
  git clone https://github.com/UKFELs/Puffin "$SRC"
  git -C "$SRC" checkout -q "$BASE"
fi
if grep -q "tri3pole" "$SRC/puffin/lib/undulator/bfields.f90"; then
  echo "patch already applied in $SRC"
else
  (cd "$SRC" && patch -p1 < "$HERE/puffin_tri3pole.patch")
fi
cmake -S "$SRC" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_Fortran_COMPILER="${FC:-mpif90}" \
      -DCMAKE_Fortran_FLAGS=-ffree-line-length-none -DENABLE_PARALLEL=ON -DUSE_MKL=OFF
cmake --build "$HERE/build" -j "${NJ:-8}"
cmake --install "$HERE/build" --prefix "$HERE/install"
if ! grep -aq tri3pole "$HERE/install/bin/puffin"; then
  echo "ERROR: $HERE/install/bin/puffin does not contain the tri3pole undulator type" >&2
  exit 1
fi
echo "built $HERE/install/bin/puffin"
