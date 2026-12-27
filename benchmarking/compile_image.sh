#!/bin/bash
# Compile translated functions in bounded batches. No source or title data in the checkout.
set -euo pipefail
umask 077
if (( $# != 3 )); then echo 'usage: compile_image.sh BUILD IMAGE OUTPUT.dylib' >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd -P)
exec nice -n 16 python3 - "$root" "$@" <<'PY'
import concurrent.futures as jobs, os, re, struct, subprocess, sys, tempfile
from pathlib import Path
root,build,image,out=map(lambda x:Path(x).resolve(),sys.argv[1:5])
if out.exists() or out.is_relative_to(root): raise SystemExit('Choose a new out-of-tree output file')
workers=min(max(1,int(os.environ.get('MARTINI_JOBS','4'))),6)
if os.environ.get('MARTINI_DIAGNOSTIC_ROOTS') or any(os.getenv(k)=='1' for k in (
        'MARTINI_DIAGNOSTIC_FULL','MARTINI_INTERIORS_ONLY','MARTINI_DISPLAY_ONLY')):
    raise SystemExit('Partial translations cannot be launched. Use translate-image for diagnostics.')
# Refresh the executable, not just libcpu-translation.a. Its input key is also
# compiled into martini. An interrupted or failed lift never publishes a library.
subprocess.run(['cmake','--build',build,'--target','translate-image','-j',str(workers)],check=True)
os.environ.setdefault('MARTINI_RUNTIME_SEEDS',str(out.parent/'runtime-seeds.txt'))
cc=['/usr/bin/clang','-arch','arm64','-mcpu=apple-m1','-ffp-contract=off','-fvisibility=hidden','-std=c17','-Wall','-Wextra','-Werror','-I',root]
prelude=b'#include "cpu_translation/translated_unit.h"\n'
header=b'#include "cpu_translation/vector_lanes.h"\n'

def identity():
    with image.open('rb') as f:
        f.seek(60); pe=struct.unpack('<I',f.read(4))[0]; f.seek(pe+8); stamp=struct.unpack('<I',f.read(4))[0]
        f.seek(pe+80); size,n=struct.unpack('<II',f.read(8));f.seek(0); data=f.read(n)
    if n>len(data) or n<pe+88: raise ValueError('PE header truncated')
    h=0xcbf29ce484222325
    for b in data[:pe+48]+data[pe+56:]: h=((h^b)*0x100000001b3)&0xffffffffffffffff
    return '{%d,%d,%dULL}'%(stamp,size,h)

def compile_c(code,path,opt):
    # Match the pinned launcher: schedule normal translation units, but
    # bound the scheduler's working set on batches larger than 4 MiB.
    flags=[opt]
    if opt=='-O2':
        schedule='false' if len(code)>4*1024**2 else 'true'
        flags+=['-mllvm','-disable-machine-sink','-mllvm','-enable-misched='+schedule]
    result=subprocess.run([*cc,*flags,'-x','c','-c','-','-o',path],input=code,stderr=subprocess.PIPE)
    if result.returncode:
        issues=re.findall(rb'(?:error|fatal error): ([^\n]+)',result.stderr)
        raise RuntimeError(f'{path.name}: {issues[:2]}')

def table(ids,stamp):
    code=bytearray(prelude)
    for i in ids: code.extend(b'int fn_%d(GuestDispatch*,GuestCpu*);\n'%i)
    code.extend(b'static const GuestEntry entries[]={\n')
    for i in ids: code.extend(b'{%d,fn_%d},\n'%(i,i))
    code.extend(b'};\n#define PUBLIC __attribute__((visibility("default")))\n')
    code.extend(('PUBLIC const TranslatedUnit martini_unit={'+identity()+',entries,%d};\n'%len(ids)).encode())
    code.extend(b'PUBLIC const char martini_inputs[]="'+stamp+b'";\n')
    return code

def batches(stream,ids,stamp):
    pending=b'';chunk=bytearray(prelude+header)
    while block:=stream.read(1024*1024):
        groups=(pending+block).split(b'\n}\n');pending=groups.pop()
        for group in groups:
            if not ids: group=group.removeprefix(header)
            ident=int(re.match(rb'static int fn_(\d+)\(',group)[1]);ids.append(ident)
            chunk.extend(group[7:]);chunk.extend(b'\n}\n')
            if len(chunk)>5*1024**2:
                yield chunk;chunk=bytearray(prelude+header)
    if len(chunk)>len(prelude+header):yield chunk
    if not ids: return
    entries=[int(n) for n in re.findall(rb'\{(\d+),fn_\1\},',pending)]
    ids.sort()
    if ids!=entries or len(ids)!=len(set(ids)):
        raise ValueError('Invalid or duplicate entry table')
    match=re.search(rb'^// martini-inputs ([0-9a-f]{128})$',pending,re.M)
    if match: stamp.extend(match[1])

with tempfile.TemporaryDirectory(dir=out.parent) as folder, jobs.ThreadPoolExecutor(workers) as pool:
    scratch=Path(folder); objects=[];queue=set();ids=[]
    stamp=bytearray()
    with subprocess.Popen([build/'translate-image','emit',image],stdout=subprocess.PIPE) as tr:
        for code in batches(tr.stdout,ids,stamp):
            obj=scratch/f'{len(objects)}.o';objects.append(obj)
            queue.add(pool.submit(compile_c,code,obj,'-O2'))
            if len(queue)>=workers*2:
                done,queue=jobs.wait(queue,return_when=jobs.FIRST_COMPLETED)
                for task in done: task.result()
        status=tr.wait()
        if status or not ids:raise SystemExit('Translation failed; no library published')
        if not stamp:raise SystemExit('Missing translation input key')
    for task in queue:task.result()
    obj=scratch/'table.o';objects.append(obj);compile_c(table(ids,stamp),obj,'-O0')
    subprocess.run(['/usr/bin/clang','-arch','arm64','-dynamiclib',*objects,'-o',scratch/'module.dylib'],check=True)
    os.link(scratch/'module.dylib',out)
    print('Compiled entries:',len(ids))
PY
