#!/bin/bash
set -euo pipefail
umask 077
if (( $# != 3 )); then
    echo 'usage: capture.sh /path/to/martini OUT capabilities|hud|gpu|metal|time|allocations|vm|signposts' >&2
    exit 2
fi
binary=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
test -x "$binary"
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
root=$(cd "$(dirname "$0")/.." && pwd -P)
case "$out/" in "$root/"*) echo 'Captures must stay outside the source tree' >&2; exit 2;; esac
run=$(mktemp -d "$out/$3.XXXXXXXX")
echo "Capture folder: $run"
unset MTL_HUD_ENABLED MTL_CAPTURE_ENABLED
case "$3" in
    capabilities)
        MTL_CAPTURE_ENABLED=1 "$binary" capabilities
        xcrun xctrace list templates
        exit;;
    hud) exec env MTL_HUD_ENABLED=1 "$binary" --frames 360 --window;;
    gpu)
        MTL_CAPTURE_ENABLED=1 "$binary" --frames 3 --verify --telemetry deep --jsonl "$run/frames.jsonl" --gpu-capture "$run/frame.gputrace"
        python3 - "$run" <<'PY'
import json, pathlib, sys
folder=pathlib.Path(sys.argv[1])
trace=folder/'frame.gputrace'
assert trace.is_dir()
assert any(b'Martini frame=1 command=1' in f.read_bytes() for f in trace.rglob('*') if f.is_file() and f.stat().st_size<16000000), 'command label not found'
assert any(row['event']=='complete' and row['frame']==1 and row['ok'] for row in map(json.loads,(folder/'frames.jsonl').open()))
print('Verified GPU command label and matching frame completion')
PY
        if [[ ${OPEN_TRACE:-0} == 1 ]]; then open "$run/frame.gputrace"; fi
        exit;;
    metal) template='Metal System Trace';;
    time) template='Time Profiler';;
    allocations) template='Allocations';;
    vm) template='VM Tracker';;
    signposts) template='Points of Interest';;
    *) echo 'Unknown capture mode' >&2; exit 2;;
esac
xcrun xctrace list templates >"$run/templates.txt" 2>&1 || { echo 'Missing xctrace. Select the full Xcode developer directory.' >&2; exit 1; }
if ! grep -Fxq "$template" "$run/templates.txt"; then echo "Unavailable template: $template" >&2; exit 1; fi
xcrun xctrace record --template "$template" --time-limit 10s --output "$run/short.trace" --launch -- "$binary" --frames 240 --window --telemetry deep --jsonl "$run/frames.jsonl"
xcrun xctrace export --input "$run/short.trace" --toc --output "$run/toc.xml"
python3 - "$run" "$3" <<'PY'
import json, pathlib, subprocess, sys, xml.etree.ElementTree as ET
folder=pathlib.Path(sys.argv[1]); mode=sys.argv[2]
toc=ET.parse(folder/'toc.xml')
rows=list(map(json.loads,(folder/'frames.jsonl').open()))
pid=next(r['pid'] for r in rows if r['event']=='device')
assert any(p.get('pid')==str(pid) and 'martini' in str(p.attrib).lower() for p in toc.iter('process')), 'process missing in trace'
assert any(r['event']=='complete' and r['ok'] for r in rows), 'no completed GPU work'
needles={'metal':['metal','gpu'],'time':['time-profile','sample'],'allocations':['alloc'],'vm':['vm-','virtual-memory'],'signposts':['signpost','points-of-interest']}[mode]
for t in toc.iter('table'):
    schema=t.get('schema','')
    if not any(n in schema for n in needles): continue
    query=f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
    data=subprocess.run(['xcrun','xctrace','export','--input',folder/'short.trace','--xpath',query],capture_output=True,check=True).stdout
    if b'<row' not in data: continue
    if mode=='signposts' and b'CPU Encoding' not in data: continue
    print('Verified process and event schema:',schema)
    break
else: raise SystemExit('No matching trace events')
PY
if [[ ${OPEN_TRACE:-0} == 1 ]]; then open "$run/short.trace"; fi
