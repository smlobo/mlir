#!/bin/sh
# Bufferize, lower, build and test one exercise:  ./run.sh 7   (finds ex07-*.mlir)
# Add bounds checks at run time:                  CHECK=1 ./run.sh 7
# Build with another clang -O level:              OPT=-O2 ./run.sh 7   (default -O1)
# Let functions take views without copying:       LAYOUT=infer-layout-map ./run.sh 9
# Fuse elementwise linalg ops before bufferizing: FUSE=1 ./run.sh 4
set -e
cd "$(dirname "$0")"
[ -n "$1" ] || { echo "usage: [CHECK=1] [OPT=-O2] [LAYOUT=infer-layout-map] [FUSE=1] ./run.sh <exercise number>"; exit 1; }
n=$(printf "%02d" "$1")
src=$(ls ex${n}-*.mlir 2>/dev/null | grep -v -e '-lowered\.mlir$' -e '-bufferized\.mlir$' | head -1)
[ -n "$src" ] || { echo "no ex${n}-*.mlir here (copy template.mlir)"; exit 1; }
base=${src%.mlir}
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
LLVM_LIB=${LLVM_LIB:-$LLVM_BIN/../lib}
VERIFY=""
[ -z "$CHECK" ] || VERIFY="--generate-runtime-verification"
OPT=${OPT:--O1}
LAYOUT=${LAYOUT:-identity-layout-map}
# fuse, canonicalize, fuse again: the first round leaves a tensor.dim use that blocks dynamic shapes
FUSE_PASSES=""
[ -z "$FUSE" ] || FUSE_PASSES="--linalg-fuse-elementwise-ops --canonicalize --linalg-fuse-elementwise-ops"
BUFFERIZE="--one-shot-bufferize=bufferize-function-boundaries allow-return-allocs-from-loops function-boundary-type-conversion=$LAYOUT"

# 1. tensors -> memrefs, for you to read: no C wrappers, and no deallocs yet
#    (the first --cse also removes ops whose result is never used)
"$LLVM_BIN/mlir-opt" --cse --convert-elementwise-to-linalg $FUSE_PASSES "$BUFFERIZE" \
    --convert-linalg-to-loops --lower-affine --canonicalize --cse \
    "$src" -o "$base-bufferized.mlir"
# 2. from your file again: tensors -> memrefs, insert the deallocs, then the memref
#    tutorial's pipeline -> llvm dialect
"$LLVM_BIN/mlir-opt" --cse --llvm-request-c-wrappers --convert-elementwise-to-linalg $FUSE_PASSES "$BUFFERIZE" \
    --buffer-deallocation-pipeline --convert-bufferization-to-memref --convert-linalg-to-loops \
    $VERIFY --expand-strided-metadata --lower-affine \
    --convert-scf-to-cf --convert-cf-to-llvm \
    --finalize-memref-to-llvm=use-generic-functions=1 \
    --convert-arith-to-llvm --convert-func-to-llvm \
    --reconcile-unrealized-casts "$src" -o "$base-lowered.mlir"
# 3. llvm dialect -> LLVM IR
"$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$base-lowered.mlir" -o "$base.ll"
# 4. LLVM IR + C tests -> executable
"$LLVM_BIN/clang" $OPT -g -Wno-override-module -DEX="$1" mlir-test.c "$base.ll" -o "ex${n}" \
    -L"$LLVM_LIB" -Wl,-rpath,"$LLVM_LIB" -lmlir_c_runner_utils -lm
./"ex${n}"
