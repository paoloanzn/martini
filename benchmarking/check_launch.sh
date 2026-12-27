#!/bin/bash
set -euo pipefail
build=${1:?build path}
out=$(mktemp -d "$build/synthetic.XXXXXXXX")
export MARTINI_RUNTIME_SEEDS="$out/runtime-seeds.txt"
unset BAREMETAL_OUTPUT BAREMETAL_UPSCALER MARTINI_DISPLAY_UNIT MARTINI_INTERIOR_UNIT MARTINI_ORDERED_UNIT
"$build/guest-tests" --make-fixture "$out/guest.exe"
"$(dirname "$0")/compile_image.sh" "$build" "$out/guest.exe" "$out/guest.dylib"
"$build/martini" guest "$out/guest.exe" "$out/guest.dylib" | grep -Fx 'guest_result=42'
python3 - "$build" "$out" "$(dirname "$0")/compile_image.sh" <<'CHECK'
from pathlib import Path
import os, subprocess, sys
build, out, compiler = map(Path, sys.argv[1:])
image, module = out/'guest.exe', out/'guest.dylib'
seeds = out/'runtime-seeds.txt'

def run(cmd, failure=None, **options):
    p = subprocess.run(cmd, env=dict(os.environ, **options), capture_output=True, text=True, timeout=30)
    if failure is None:
        if p.returncode: raise SystemExit(p.stdout + p.stderr)
    elif not p.returncode or failure not in p.stderr:
        raise SystemExit(f'Expected {failure!r}: {p.stdout}{p.stderr}')
    return p.stdout

def guest(pe, unit, *args, **env):
    return run([build/'martini','guest',pe,unit], *args, **env)

# A matching PE timestamp and header are not sufficient for cache reuse.
code = bytearray(image.read_bytes())
code[0x201] = 43
changed = out/'changed.exe'
changed.write_bytes(code)
guest(changed, module, 'stale translation')
guest(image, module, 'stale translation', BAREMETAL_OUTPUT='1920x1080')
guest(image, module, BAREMETAL_OUTPUT='1280 X 720', BAREMETAL_UPSCALER='+006')
guest(image, module, 'overlays are obsolete', MARTINI_DISPLAY_UNIT=str(module))

# An unsupported reachable instruction must not publish a callable stub.
code[0x200:0x203] = bytes.fromhex('d9 e8 c3')
changed.write_bytes(code)
rejected = out/'rejected.dylib'
run([compiler,build,changed,rejected], 'Translation failed')
if rejected.exists(): raise SystemExit('Published a partial translation')

# This indirect jump points at an unaligned leaf with no static reference.
code[0x200:0x20d] = bytes.fromhex('488d15f9ffffff 4883c243 ffe2')
code[0x243:0x249] = bytes.fromhex('b82a000000 c3')
changed.write_bytes(code)
old, new = out/'old.dylib', out/'new.dylib'
run([compiler,build,changed,old])
guest(changed,old,'seed recorded')
if seeds.read_text().split()[:2] != ['changed','0x1043']: raise SystemExit('Wrong runtime seed')
guest(changed,old,'stale translation')
run([compiler,build,changed,new])
for pe, unit in ((changed,new),(image,module)):
    if 'guest_result=42' not in guest(pe,unit): raise SystemExit('Bad seed handling')
CHECK
printf '\1' | dd of="$out/guest.exe" bs=1 seek=136 conv=notrunc 2>/dev/null
if "$build/martini" guest "$out/guest.exe" "$out/guest.dylib" >"$out/check.log" 2>&1; then
    echo 'Mismatched image was accepted' >&2; exit 1
fi
grep -Fq 'different PE image' "$out/check.log"
