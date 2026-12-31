#!/bin/sh
# Lower, build and test one exercise:  ./run.sh 7   (finds ex07-*.mlir)
# Add bounds checks at run time:       CHECK=1 ./run.sh 7
# Build with another clang -O level:   OPT=-O2 ./run.sh 7   (default -O1; -O2 runs the loop vectorizer)
set -e
cd "$(dirname "$0")"
[ -n "$1" ] || { echo "usage: [CHECK=1] [OPT=-O2] ./run.sh <exercise number>"; exit 1; }
n=$(printf "%02d" "$1")
src=$(ls ex${n}-*.mlir 2>/dev/null | grep -v -e '-lowered\.mlir$' | head -1)
[ -n "$src" ] || { echo "no ex${n}-*.mlir here (copy template.mlir)"; exit 1; }
base=${src%.mlir}
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
LLVM_LIB=${LLVM_LIB:-$LLVM_BIN/../lib}
VERIFY=""
[ -z "$CHECK" ] || VERIFY="--generate-runtime-verification"
OPT=${OPT:--O1}

# 1. add C wrappers, simplify memref views, then scf -> cf, then everything -> llvm dialect
"$LLVM_BIN/mlir-opt" $VERIFY --llvm-request-c-wrappers \
    --expand-strided-metadata --lower-affine \
    --convert-scf-to-cf --convert-cf-to-llvm \
    --finalize-memref-to-llvm=use-generic-functions=1 \
    --convert-arith-to-llvm --convert-func-to-llvm \
    --reconcile-unrealized-casts "$src" -o "$base-lowered.mlir"
# 2. llvm dialect -> LLVM IR
"$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$base-lowered.mlir" -o "$base.ll"
# 3. LLVM IR + C tests -> executable
"$LLVM_BIN/clang" $OPT -g -Wno-override-module -DEX="$1" mlir-test.c "$base.ll" -o "ex${n}" \
    -L"$LLVM_LIB" -Wl,-rpath,"$LLVM_LIB" -lmlir_c_runner_utils -lm
./"ex${n}"
