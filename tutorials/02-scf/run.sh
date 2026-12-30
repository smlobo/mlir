#!/bin/sh
# Lower, build and test one exercise:  ./run.sh 7   (finds ex07-*.mlir)
set -e
cd "$(dirname "$0")"
[ -n "$1" ] || { echo "usage: ./run.sh <exercise number>"; exit 1; }
n=$(printf "%02d" "$1")
src=$(ls ex${n}-*.mlir 2>/dev/null | grep -v -e '-lowered\.mlir$' | head -1)
[ -n "$src" ] || { echo "no ex${n}-*.mlir here (copy template.mlir)"; exit 1; }
base=${src%.mlir}
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}

# 1. scf -> cf, then everything -> llvm dialect
"$LLVM_BIN/mlir-opt" --convert-scf-to-cf --convert-cf-to-llvm --convert-arith-to-llvm \
    --convert-func-to-llvm --reconcile-unrealized-casts "$src" -o "$base-lowered.mlir"
# 2. llvm dialect -> LLVM IR
"$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$base-lowered.mlir" -o "$base.ll"
# 3. LLVM IR + C tests -> executable
"$LLVM_BIN/clang" -O1 -g -Wno-override-module -DEX="$1" mlir-test.c "$base.ll" -o "ex${n}" -lm
./"ex${n}"
