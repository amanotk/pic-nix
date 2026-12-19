#!/usr/bin/env bash
set -euo pipefail

PETSC_VERSION="3.26.2"
PETSC_URL="https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-${PETSC_VERSION}.tar.gz"

usage() {
  cat <<'EOF'
Usage: scripts/install_petsc.sh [install_prefix] [--no-hypre] [configure_options...]

Build PETSc (optimized, shared libraries, C and C++ only) with MPI support and
install it into install_prefix (default: "$HOME/usr"). PETSc downloads and
builds its own BLAS/LAPACK (f2cblaslapack) and, unless --no-hypre is given,
hypre (BoomerAMG). Both downloads need network access. Additional options are
forwarded to PETSc's configure.

Set MPICC and MPICXX to select MPI compiler wrappers (default: mpicc and
mpicxx). CFLAGS and CXXFLAGS, if set, become PETSc's optimization flags
(default: -O2). Set CMAKE_BUILD_PARALLEL_LEVEL to control parallel build jobs
(default: 4).

PIC-NIX finds the installation through pkg-config:

  export PKG_CONFIG_PATH="<install_prefix>/lib/pkgconfig:$PKG_CONFIG_PATH"
  cmake ... -DPICNIX_ENABLE_PETSC=ON
EOF
}

absolute_path() {
  if [[ "$1" = /* ]]; then
    printf '%s' "$1"
  else
    printf '%s/%s' "$PWD" "$1"
  fi
}

PREFIX="$HOME/usr"
WITH_HYPRE=true
CONFIGURE_ARGS=()

if (( $# > 0 )) && [[ "$1" != -* ]]; then
  PREFIX="$1"
  shift
fi

while (( $# > 0 )); do
  case "$1" in
    --no-hypre)
      WITH_HYPRE=false
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      CONFIGURE_ARGS+=("$1")
      shift
      ;;
  esac
done

PREFIX="$(absolute_path "$PREFIX")"
MPICC="${MPICC:-mpicc}"
MPICXX="${MPICXX:-mpicxx}"
JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

for command in curl tar make python3 "$MPICC" "$MPICXX"; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "required command not found: $command" >&2
    exit 1
  fi
done

BUILD_ROOT="$PREFIX/build-petsc"
SOURCE_DIR="$BUILD_ROOT/petsc-${PETSC_VERSION}"
PETSC_ARCH_NAME="arch-picnix"

mkdir -p "$BUILD_ROOT"
if [[ ! -f "$SOURCE_DIR/configure" ]]; then
  echo "--- Downloading PETSc ${PETSC_VERSION} ---"
  curl -fL --retry 3 -o "$BUILD_ROOT/petsc-${PETSC_VERSION}.tar.gz" "$PETSC_URL"
  tar -xzf "$BUILD_ROOT/petsc-${PETSC_VERSION}.tar.gz" -C "$BUILD_ROOT"
fi

OPTIONS=(
  "--prefix=$PREFIX"
  "--with-cc=$MPICC"
  "--with-cxx=$MPICXX"
  "--with-fc=0"
  "--with-debugging=0"
  "--with-shared-libraries=1"
  "--with-x=0"
  "--download-f2cblaslapack=1"
  "COPTFLAGS=${CFLAGS:--O2}"
  "CXXOPTFLAGS=${CXXFLAGS:--O2}"
)
if [[ "$WITH_HYPRE" == true ]]; then
  OPTIONS+=("--download-hypre=1")
fi

echo "--- Configuring PETSc ${PETSC_VERSION} (prefix: $PREFIX) ---"
cd "$SOURCE_DIR"
# (the empty-array form keeps bash 3.2 with set -u happy)
python3 ./configure PETSC_ARCH="$PETSC_ARCH_NAME" "${OPTIONS[@]}" ${CONFIGURE_ARGS[@]+"${CONFIGURE_ARGS[@]}"}

echo "--- Building PETSc ---"
make PETSC_DIR="$SOURCE_DIR" PETSC_ARCH="$PETSC_ARCH_NAME" MAKE_NP="$JOBS" all
make PETSC_DIR="$SOURCE_DIR" PETSC_ARCH="$PETSC_ARCH_NAME" install

echo "PETSc ${PETSC_VERSION} installed into $PREFIX"
