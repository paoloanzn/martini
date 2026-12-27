#!/bin/bash
set -euo pipefail
build=${1:?build path}
out=$(mktemp -d "$build/synthetic.XXXXXXXX")
"$build/guest-tests" --make-fixture "$out/guest.exe"
"$(dirname "$0")/compile_image.sh" "$build" "$out/guest.exe" "$out/guest.dylib"
"$build/martini" guest "$out/guest.exe" "$out/guest.dylib" | grep -Fx 'guest_result=42'
printf '\1' | dd of="$out/guest.exe" bs=1 seek=136 conv=notrunc 2>/dev/null
if "$build/martini" guest "$out/guest.exe" "$out/guest.dylib" >"$out/check.log" 2>&1; then
    echo 'Mismatched image was accepted' >&2; exit 1
fi
grep -Fq 'different PE image' "$out/check.log"
