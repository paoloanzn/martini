#!/bin/bash
# Benchmarks get fresh save copies. Interactive play resumes its own copy.
set -euo pipefail
umask 077
if (( $# < 5 )); then
    echo 'usage: replay_route.sh REFERENCE_CHECKOUT MEASUREMENTS GAME_EXE POST_STORY_ZIP SETTINGS_XML [collect|time|validate|diagnose|probe|candidate|hybrid|hybrid-play]' >&2
    exit 2
fi
ref=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
source "$ref/tools/macos/native-binary.sh"
export BAREMETAL_OUTPUT=1920x1080 BAREMETAL_RENDER_SCALE=0.6667 BAREMETAL_UPSCALER=6 BAREMETAL_NO_HANG_WATCHDOG=1
lift=$(default_lift_dir "$3")
test -f "$lift/.inputs"
test "$(cat "$lift/.settings")" = "$(lift_settings)"
export BAREMETAL_CACHE_DIR="${MARTINI_CACHE:-$out/shader-cache}" BAREMETAL_FIRST_DRIVE=0 BAREMETAL_TRACE_FRAME_TIME=3
if [[ -n $(env | grep -E '^(MTL_HUD_ENABLED|MTL_CAPTURE_ENABLED|BAREMETAL_(DUMP|TRACE_MEMORY|PRESENT_INTERPOLATION))' || true) ]]; then
    echo 'Trace, dump or frame generation flags already set' >&2; exit 2
fi
runner=(/usr/bin/lockf -k /tmp/baremetal-game.lock /usr/bin/lockf -k /tmp/martini-diagnostic.lock nice -n 10)
if [[ ${6:-time} == probe ]]; then runner=(/usr/bin/lockf -k /tmp/martini-diagnostic.lock nice -n 10); fi
if [[ ${6:-time} == validate ]]; then runner=(/usr/bin/env); fi
exec "${runner[@]}" python3 - "$ref" "$out" "$lift" "$3" "$4" "$5" "${6:-time}" <<'PY'
from pathlib import Path
from datetime import datetime
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json, math, os, re, shutil, signal, statistics, subprocess, sys
ref,out,lift,exe,archive,settings=map(lambda s:Path(s).resolve(),sys.argv[1:7]); mode=sys.argv[7]
if out.is_relative_to(Path.cwd()) or out.is_relative_to(ref): raise SystemExit('Use an out-of-tree measurements folder')
if mode not in ('collect','time','validate','diagnose','probe','candidate','hybrid','hybrid-play'): raise SystemExit('Unknown benchmark mode')
profile=Path.home()/'Library/Application Support/martini'
launcher=Path.home()/'Library/Application Support/BareMetalVI'
policy='(version 1)(allow default)(deny network-outbound (remote ip "*:*"))(deny file-write* '+' '.join(f'(subpath (param "R{i}"))' for i in range(5))+')'
protect=['/usr/bin/sandbox-exec']
for i,path in enumerate((exe.parent,archive.parent,settings.parent,profile,launcher)):
    protect+=['-D',f'R{i}={path}']
protect+=['-p',policy]
script='tools/macos/run-native.sh'
source=(ref/script).read_text()
if 'BAREMETAL_TRACE_MEMORY=30 ' not in source: raise SystemExit('Unexpected reference launcher')
source=source.replace('BAREMETAL_TRACE_MEMORY=30 ','')
route=[(0,'W',15),(15,'D',4),(19,'W',15),(34,'A',4),(38,'S',15),(53,'D',4),(57,'W',15),(72,'A',4),(76,'W',10),(86,'D',4),(90,'S',15),(105,'A',4),(109,'W',11)]

def restore(data):
    root=data/'7952987A'
    count=0;configs=set()
    with ZipFile(archive) as z:
        for item in z.infolist():
            parts=Path(item.filename).parts
            if item.is_dir() or item.filename.endswith('.txt'): continue
            if len(parts)!=7 or '..' in parts or parts[1]!='saves' or item.file_size>128*1024**2: raise SystemExit('Unexpected save layout')
            configs.add(parts[3]);path=root.joinpath(*parts[1:]);path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as src,path.open('xb') as dst: shutil.copyfileobj(src,dst)
            count+=1
    if count!=6 or len(configs)!=1: raise SystemExit('Expected two complete post-story save slots')
    target=root/'storage/settings/settings.xml';target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(settings,target)
    # The user's existing profile and controller/settings records live in XGameSave,
    # not settings.xml. Never import other story slots or the original telemetry cache.
    source_profile=settings.parent.parent.parent
    if source_profile.name=='7952987A' and mode!='validate':
        for manifest in (source_profile/'saves').glob('*/*/*/*/manifest'):
            record=manifest.parent
            if record.parent.name.split('~',1)[0] not in ('Player','SettingsProfileSettings'): continue
            if not record.resolve().is_relative_to(source_profile): raise SystemExit('Unsafe profile path')
            copied=root/record.relative_to(source_profile)
            copied.mkdir(parents=True,exist_ok=False)
            for blob in record.iterdir():
                if blob.is_symlink() or not blob.is_file(): raise SystemExit('Unexpected profile record')
                shutil.copyfile(blob,copied/blob.name)
    if mode=='validate' and 'MARTINI_BUILD' in os.environ:
        from urllib.parse import unquote
        check=Path(os.environ['MARTINI_BUILD'])/'game-save-tests'
        subprocess.run([check,root,unquote(configs.pop())],check=True)

def hybrid_lift(stage):
    # Use the reference main translation, host and GPU with Martini DLLs.
    # Never modify the reference lift or put this result in reference.jsonl.
    modules=Path(os.environ['MARTINI_DLLS']).resolve(strict=True)
    stage.mkdir()
    for item in lift.iterdir():
        name=item.name
        if name in ('.inputs','.settings','rt','input',exe.stem.lower()):
            (stage/name).symlink_to(item)
            continue
        if not (item/f'lib{name}.dylib').is_file(): continue
        if not re.fullmatch(r'[A-Za-z0-9._-]+',name): raise SystemExit('Invalid DLL name')
        unit=(modules/f'{name}.dll.dylib').resolve(strict=True)
        folder=stage/name;folder.mkdir()
        subprocess.run(['/usr/bin/clang','-arch','arm64','-O2','-std=c17','-dynamiclib',
                        '-Wl,-undefined,dynamic_lookup','-I',Path.cwd(),'-isystem',lift/'rt',
                        '-DMARTINI_DLL_NAME='+json.dumps(name),
                        '-DMARTINI_DLL_PATH='+json.dumps(str(unit),ensure_ascii=False),
                        '-o',folder/f'lib{name}.dylib','-x','c','-'],
                       input=b'#include "cpu_translation/translated_unit.h"\n',check=True)
    return stage

def launch(label,start):
    dest=out/(label+'.log')
    if dest.exists(): raise SystemExit('Use a new measurements path for new results')
    keys=['42:Enter']
    if mode=='diagnose':
        when=int(os.environ.get('MARTINI_CAPTURE_AT','90'))
        if when<5 or when>720: raise SystemExit('Capture time must be in [5,720] seconds')
        if 'MARTINI_MENU_KEYS' in os.environ: keys=os.environ['MARTINI_MENU_KEYS'].split(',')
        if not any(keys): keys=['0:None'] # suppress launcher defaults without sending a button
    if mode=='collect':start=240
    if start: keys.extend(f'{start+at}:{key}:{duration}' for at,key,duration in route)
    with TemporaryDirectory(dir=out,prefix='isolated-save-') as tmp:
        restore(Path(tmp))
        env=dict(os.environ,BAREMETAL_DATA_DIR=tmp,BAREMETAL_KEYS=','.join(keys))
        if mode=='diagnose':
            env['BAREMETAL_FRAME_DUMP']=f'{when},{out}/diagnostic.ppm'
        elif mode=='collect':
            corpus=out/'shader-corpus';corpus.mkdir(exist_ok=True)
            env.update(BAREMETAL_DUMP_ALL_SHADERS='1',BAREMETAL_DUMP_REFUSED=str(corpus))
        duration=when+9 if mode=='diagnose' else start+(132 if mode=='hybrid' else 210)
        cmd=protect+['/bin/bash','-c',source,script,'--hardware-rays','--console','series-s','--headless','--lifted',lift,'--seconds',str(duration),exe]
        # A stuck launcher must not hold either timing lock indefinitely. Give
        # it a private process group and preserve the log even on failed runs.
        with subprocess.Popen(cmd,cwd=ref,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True) as res:
            expired=False
            try:
                output,_=res.communicate(timeout=int(cmd[-2])+120)
            except subprocess.TimeoutExpired:
                expired=True
                for stop in (signal.SIGTERM,signal.SIGKILL):
                    try:os.killpg(res.pid,stop)
                    except ProcessLookupError:pass
                    try:
                        output,_=res.communicate(timeout=10)
                        break
                    except subprocess.TimeoutExpired:continue
                else:raise SystemExit('Reference launcher group failed to exit')
        (out/(label+'.launcher')).write_bytes(output)
        match=re.search(rb'^Log: (runs/[-0-9a-zA-Z]+/baremetal.log)$',output,re.M)
        if not match: raise SystemExit(f'Launcher failed: {res.returncode}')
        shutil.copyfile(ref/match[1].decode(),dest)
        if expired:raise SystemExit('Launch deadline exceeded; discarded timing run')
        if res.returncode not in (0,143) or (res.returncode==143 and b'# stopped by --seconds' not in dest.read_bytes()): raise SystemExit(f'Unexpected game exit: {res.returncode}')
    return dest

def inspect(path,timed):
    world=origin=None;prev=0;active=ended=False;times=[];mem=[];world_reports=0;motion=[]
    for line in path.open(errors='replace'):
        line=re.sub(r'\x1b\[[0-9;]*m','',line)
        if not re.match(r'^20\d\d-\d\d-\d\dT',line): continue
        stamp=datetime.fromisoformat(line.split()[0].replace('Z','+00:00')).timestamp()
        if origin is None: origin=stamp
        if 'drive: began' in line:
            if timed and world is None: raise SystemExit('Drive began outside the world')
            active=True
        if 'drive: ended' in line: ended=True; active=False
        if 'native draws so far' in line:
            row={k:int(v) for k,v in re.findall(r'\b(footprint_mb|metal_mb|recorded)=(\d+)',line)}
            if 'recorded' not in row: continue
            # The start screen can draw 37 times per present, enough to fool
            # the old 1,000 per 64-frame rule. The upstream pass tracer uses
            # 500 per present for an in-world frame. Require sustained load.
            delta=row['recorded']-prev
            world_reports=world_reports+1 if delta>=64*500 else 0
            if world is None and world_reports>=2: world=stamp-origin
            if active: motion.append(delta)
            prev=row['recorded']
            if active: mem.append((stamp,row['footprint_mb'],row['metal_mb']))
        m=re.search(r'frame time: wall=([0-9.]+)',line)
        if m and active: times.append(float(m[1]))
    if world is None: raise SystemExit('World not verified: no sustained native draws')
    if not timed: return world
    if not ended or len(mem)<2 or len(times)<100 or sum(times)<110000: raise SystemExit('Incomplete live route')
    if len(set(motion))<3 or statistics.median(motion)<64*500: raise SystemExit('Not a moving in-world route')
    times.sort()
    result=dict(frames=len(times),world_s=round(world,2),fps=1000*len(times)/sum(times),median_ms=statistics.median(times),p95_ms=times[math.ceil(.95*len(times))-1],p99_ms=times[math.ceil(.99*len(times))-1])
    for index,name in ((1,'process'),(2,'metal')):
        result[name+'_sampled_peak_mib']=max(row[index] for row in mem)
        result[name+'_growth_mib_per_min']=60*(mem[-1][index]-mem[0][index])/(mem[-1][0]-mem[0][0])
    return result
def unpack_shader_batch(batch):
    # Respect the same size limit as native-sweep. A truncated capture must
    # never turn into a shader that is reported as a translation failure.
    if not batch.is_file() or batch.is_symlink():return
    count=0
    with batch.open('rb') as src:
        while header:=src.read(8):
            size=int.from_bytes(header,'little')
            if len(header)!=8 or not 0<size<=256*1024**2:break
            data=src.read(size)
            if len(data)!=size:break
            with (batch.parent/f'queued-{count:05}.bin').open('xb') as dst:dst.write(data)
            count+=1
        else:
            print(f'Captured {count} queued shaders for native-sweep',file=sys.stderr)
            return
    print(f'Incomplete shader batch after {count} shaders',file=sys.stderr)

def candidate(label,start,diagnostic=False):
    report=out/(label+'.jsonl')
    build=Path(os.environ['MARTINI_BUILD']).resolve()
    unit=Path(os.environ['MARTINI_UNIT']).resolve()
    units=Path(os.environ['MARTINI_DLLS']).resolve()
    entry=int(os.environ.get('MARTINI_DIAGNOSTIC_ENTER',42)) if diagnostic else 42
    if entry<0 or entry>=start:raise SystemExit('Enter must precede the route')
    keys=[f'{entry}:Enter',*(f'{start+at}:{key}:{duration}' for at,key,duration in route)]
    seconds=int(os.environ.get('MARTINI_PROBE_SECONDS',60)) if diagnostic else start+210
    with TemporaryDirectory(dir=out,prefix='isolated-save-') as tmp:
        restore(Path(tmp))
        # Only probes may retain shader captures, under their private output path.
        failed=out/'failed.dxbc' if diagnostic and os.getenv('MARTINI_CAPTURE_FAILURE','1')=='1' else None
        batch=out/'failed.dxbc.batch' if failed else None
        snapshot=out/'final.ppm' if diagnostic and os.getenv('MARTINI_READBACK')=='1' else None
        sandbox=['/usr/bin/sandbox-exec','-D','SNAPSHOT='+str(snapshot or report),'-D','FAILED='+str(failed if failed else report),'-D','BATCH='+str(batch or report),'-D','PIXEL='+str(failed if failed else report)+('.ps' if failed else ''),'-D','SAVES='+str(Path(tmp).resolve()),'-D','REPORT='+str(report.resolve()),
                 '-p','(version 1)(allow default)(deny network-outbound)(deny file-write*)(allow file-write* (subpath (param "SAVES")) (literal (param "REPORT")) (literal (param "FAILED")) (literal (param "PIXEL")) (literal (param "BATCH")) (literal (param "SNAPSHOT")))']
        cmd=sandbox+[build/'martini','probe-entry' if diagnostic else 'guest',exe,unit,units,
                     '--title-data',Path(tmp)/'7952987A','--seconds',str(seconds),
                     '--telemetry','light','--jsonl',report]
        # Match tools/macos/run-native.sh for normal play. A probe must still
        # stop on the first unimplemented import to identify missing behavior.
        if not diagnostic: cmd.extend(['--unimplemented','zero'])
        env=dict(os.environ,MARTINI_KEYS=','.join(keys),BAREMETAL_TITLE_ASYNC='0')
        # Match the Series S launcher: let the title supply typed shader stages.
        env.setdefault('BAREMETAL_CONSOLE_PIPELINES','0')
        env.pop('MARTINI_FAILED_SHADER',None)
        env.pop('MARTINI_FAILED_BATCH',None)
        env.pop('MARTINI_FINAL_FRAME',None)
        if snapshot:env['MARTINI_FINAL_FRAME']=str(snapshot)
        if failed:
            env['MARTINI_FAILED_SHADER']=str(failed)
            env['MARTINI_FAILED_BATCH']=str(batch)
        with (out/(label+'.log')).open('xb') as log:
            try:
                res=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=seconds+(15 if diagnostic else 90))
            except subprocess.TimeoutExpired:
                raise SystemExit(f'Guest did not terminate after the deadline; see {label}.log')
        if batch:unpack_shader_batch(batch)
        if res.returncode:raise SystemExit(f'Guest failed: {res.returncode}; see {label}.log')
        # Match the launcher policy for execution, but never certify a route
        # that relied on a fallback for an unimplemented host function.
        with (out/(label+'.log')).open('rb') as guest_log:
            if any(b'missing import:' in line for line in guest_log):
                raise SystemExit(f'Unimplemented import used during route; see {label}.log')
    subprocess.run([build/'summarize',report],check=True)
    return report

def candidate_metrics(report):
    start=end=0;fr=[];gpu={};mem=[];size=None
    # The asynchronous writer need not emit in timestamp order, particularly
    # when a completion handler races the next frame's command submission.
    with report.open() as stream:
        for row in map(json.loads,stream):
            tag=row['event'];stamp=row['ts_ns']
            if tag=='route_start':start=stamp
            elif tag=='route_end':end=stamp
            elif tag=='device' and row['mode']!='light':raise SystemExit('Timing requires lightweight telemetry')
            elif tag=='submit':
                fr.append((stamp,row['frame'],row['draws'],(row.get('width'),row.get('height'))))
            elif tag=='complete':gpu[row['frame']]=row['gpu_end_ns']
            elif tag=='memory':mem.append((stamp,row['process_bytes']/1048576,row['metal_bytes']/1048576))
    if not start or end-start<119_000_000_000:raise SystemExit('Missing complete input route')
    fr.sort();prev=None;times=[];complete=[];motion=[]
    for stamp,frame,draws,size in fr:
        if start<=stamp<end and size!=(1920,1080):raise SystemExit('Unexpected output resolution')
        if start<=stamp<end and prev:
            times.append((stamp-prev)/1e6);complete.append(gpu[frame]);motion.append(draws)
        prev=stamp
    mem=[row for row in mem if start<=row[0]<end]
    if len(mem)<2 or len(times)<100 or sum(times)<110000 or not all(complete):raise SystemExit('Incomplete GPU route')
    if len(set(motion))<3 or statistics.median(motion)<500:raise SystemExit('No sustained rendering of a moving world')
    times.sort();complete.sort()
    result=dict(frames=len(times),fps=1000*len(times)/sum(times),median_ms=statistics.median(times),
        p95_ms=times[math.ceil(.95*len(times))-1],p99_ms=times[math.ceil(.99*len(times))-1],
        completed_fps=1e9*(len(complete)-1)/(complete[-1]-complete[0]))
    for index,name in ((1,'process'),(2,'metal')):
        result[name+'_sampled_peak_mib']=max(row[index] for row in mem)
        result[name+'_growth_mib_per_min']=60e9*(mem[-1][index]-mem[0][index])/(mem[-1][0]-mem[0][0])
    return result

def compare_runs():
    reference=[json.loads(line) for line in (out/'reference.jsonl').read_text().splitlines()]
    if [r['run'] for r in reference]!=[1,2,3]:raise SystemExit('Expected three reference runs')
    measured=[]
    with (out/'candidate.jsonl').open('x') as ledger:
        for r in reference:
            label='candidate-'+str(r['run']);start=r['route_start_s']
            metrics=candidate_metrics(candidate(label,start))
            metrics.update(run=r['run'],route_start_s=start)
            measured.append(metrics);print(json.dumps(metrics),file=ledger,flush=True)
    failures=[]
    for name in ('fps','median_ms','p95_ms','p99_ms','process_sampled_peak_mib','metal_sampled_peak_mib','process_growth_mib_per_min','metal_growth_mib_per_min'):
        median=lambda rows:statistics.median(row[name] for row in rows)
        a,b=median(reference),median(measured)
        print(name,'reference',round(a,4),'candidate',round(b,4))
        if (b<a if name=='fps' else b>a):failures.append(name)
    if failures:raise SystemExit('Regressions: '+', '.join(failures))

if mode=='validate':
    with TemporaryDirectory(dir=out) as d: restore(Path(d))
    print('Verified fresh save copy, settings and lift manifest')
elif mode=='probe':
    candidate('probe',240,True)
elif mode=='candidate':
    # The reference lift bakes in its display and timer settings. Rebuild the
    # affected routines before timing and reuse them across all three runs.
    display=out/'series-s.dylib'
    subprocess.run([Path('benchmarking/compile_image.sh').resolve(),os.environ['MARTINI_BUILD'],exe,display],
                   env=dict(os.environ,MARTINI_DISPLAY_ONLY='1'),check=True)
    os.environ['MARTINI_DISPLAY_UNIT']=str(display)
    compare_runs()
elif mode=='hybrid-play':
    # Interactive play is opt-in. Keep the copied profile, with any progress,
    # out of the scratch directory used by the timed route.
    data=out/'play-profile'
    if data.is_symlink(): raise SystemExit('The play profile must be an isolated copy')
    if not data.exists():
        with TemporaryDirectory(dir=out,prefix='restore-') as tmp:
            fresh=Path(tmp)/'profile'
            restore(fresh)
            fresh.rename(data)
    elif not (data/'7952987A'/'saves').is_dir() or any(p.is_symlink() for p in data.rglob('*')):
        raise SystemExit('Existing play profile is incomplete or linked; refusing to overwrite it')
    env=dict(os.environ,BAREMETAL_DATA_DIR=str(data))
    env.pop('BAREMETAL_KEYS',None)
    env.pop('BAREMETAL_TRACE_FRAME_TIME',None)
    print('Hybrid: reference executable, host and GPU; Martini translated DLLs',flush=True)
    print('Playing from copied save:',data,flush=True)
    with TemporaryDirectory(dir=out,prefix='session-') as tmp:
        stage=hybrid_lift(Path(tmp)/'lift')
        # The 16 GB preset otherwise enables memory dumps and frame logging.
        play_source=source.replace('BAREMETAL_TRACE_FRAME_TIME=3','')
        cmd=protect+['/bin/bash','-c',play_source,script,'--hardware-rays','--console','series-s','--lifted',stage,exe]
        raise SystemExit(subprocess.run(cmd,cwd=ref,env=env).returncode)
elif mode=='hybrid':
    lift=hybrid_lift(out/'hybrid-lift')
    print('Hybrid: reference executable, host and GPU; Martini translated DLLs',flush=True)
    log=launch('hybrid',240)
    loaded=re.findall(r'^Martini DLL: (\S+) entries=',log.read_text(errors='replace'),re.M)
    if not loaded: raise SystemExit('No Martini DLLs loaded')
    metrics=inspect(log,True)
    metrics.update(mode='hybrid',route_start_s=240,translated_dlls=sorted(set(loaded)))
    with (out/'hybrid.jsonl').open('x') as outlog:
        print(json.dumps(metrics),file=outlog);print(json.dumps(metrics))
elif mode=='diagnose':
    launch('diagnostic',0)
    if not (out/'diagnostic.ppm').is_file(): raise SystemExit('No diagnostic capture')
elif mode=='collect':
    world=inspect(launch('collection',0),False)
    print('world_s',round(world,1),'containers',sum(1 for _ in (out/'shader-corpus').glob('*.bin')))
else:
    start=max(240,math.ceil(inspect(out/'collection.log',False))+50)
    with (out/'reference.jsonl').open('x') as outlog:
        for n in range(1,4):
            metrics=inspect(launch(f'route-{n}',start),True)
            metrics.update(run=n,route_start_s=start)
            print(json.dumps(metrics),file=outlog,flush=True);print(json.dumps(metrics),flush=True)
PY
