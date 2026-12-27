#!/bin/bash
# Parse the emitted C in bounded groups, keeping guest instructions off disk.
set -euo pipefail
if (( $# != 2 )); then echo 'usage: check_emission.sh BUILD IMAGE' >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd -P)
exec nice -n 16 python3 - "$root" "$1/translate-image" "$2" <<'PY'
import subprocess,sys,re
root,translator,image=sys.argv[1:]
header=b'#include "cpu_translation/vector_lanes.h"\n'
cmd=['/usr/bin/clang','-std=c17','-Wall','-Wextra','-Werror','-Wno-unused-function','-fsyntax-only','-I',root,'-x','c','-']
count=0

def verify(chunk):
    p=subprocess.run(cmd,input=chunk,stderr=subprocess.PIPE)
    if p.returncode:
        reasons=re.findall(r'error: (.*?) \[(-W[^\]]+)\]',p.stderr.decode(errors='replace'))
        print('C rejected in group ending at',count, 'diagnostics',sorted(set(code for text,code in reasons)),file=sys.stderr)
        raise SystemExit(1)

with subprocess.Popen([translator,'emit',image],stdout=subprocess.PIPE) as process:
    chunk=bytearray(header)
    pending=b''
    while block:=process.stdout.read(1024*1024):
        groups=(pending+block).split(b'\n}\n')
        pending=groups.pop()
        for group in groups:
            if b'static int fn_' not in group:raise SystemExit('Missing function')
            chunk+=group+b'\n}\n'
            count+=1
            if len(chunk)>4*1024*1024:
                verify(chunk);chunk=bytearray(header)
    if len(chunk)>len(header): verify(chunk)
    if b'const GuestEntry martini_entries[]=' not in pending:raise SystemExit('Missing entry table')
    if pending.count(b',fn_')!=count:raise SystemExit('Entry count mismatch')
    result=process.wait()
    if result not in (0,3) or not count:raise SystemExit('Translation failed')
    print('Parsed emitted C for',count,'functions')
    sys.exit(result)
PY
