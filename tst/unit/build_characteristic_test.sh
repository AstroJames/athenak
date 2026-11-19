#!/bin/bash
# Compile the standalone test using an existing Makefile-generator AthenaK build.
# Usage: build_characteristic_test.sh BUILD_DIR OUTPUT_DIR
# Executes no simulation and writes only to OUTPUT_DIR.
set -euo pipefail
build_dir=$(cd "${1:?Supply an existing AthenaK build directory}" && pwd)
source_dir=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "${2:?Supply a separate output directory}"
out_dir=$(cd "$2" && pwd)
flags="$build_dir/src/CMakeFiles/athena.dir/flags.make"
read -r -a defines <<< "$(sed -n 's/^CXX_DEFINES = //p' "$flags")"
read -r -a includes <<< "$(sed -n 's/^CXX_INCLUDES = //p' "$flags")"
read -r -a options <<< "$(sed -n 's/^CXX_FLAGS = //p' "$flags")"
read -r -a link_args < "$build_dir/src/CMakeFiles/athena.dir/link.txt"
compiler=${CXX:-${link_args[0]}}
# As in build_fofc_test.sh, CMake build/source paths must contain no whitespace.
"$compiler" -I"$source_dir/src" "${defines[@]}" "${includes[@]}" "${options[@]}" \
  "$source_dir/tst/unit/mhd_characteristic_boundary.cpp" \
  "$build_dir/kokkos/containers/src/libkokkoscontainers.a" \
  "$build_dir/kokkos/core/src/libkokkoscore.a" \
  "$build_dir/kokkos/simd/src/libkokkossimd.a" \
  -o "$out_dir/mhd_characteristic_boundary"
