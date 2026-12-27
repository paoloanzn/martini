#!/bin/bash
# Audit the registered Win64 method slots without running title code.
set -euo pipefail
if (( $# != 4 ));then echo 'usage: compare_interfaces.sh REFERENCE BUILD IMAGE DLL_UNITS' >&2;exit 2;fi
exec python3 - "$@" <<'PY'
import collections,os,pathlib,re,subprocess,sys
ref,build,image,units=map(pathlib.Path,sys.argv[1:]); modules=ref/'crates/baremetal-hle/src/modules'
run=subprocess.run([build/'martini','link-dlls',image,units],env=dict(os.environ,MARTINI_INSPECT_METHODS='1'),capture_output=True,check=True,text=True)
actual=collections.defaultdict(list)
for name,bitmap in re.findall(r'^interface (\w+) ([01]+)$',run.stderr,re.M):actual[name].append(bitmap)
if not actual:raise SystemExit('No method tables reported')
interfaces={
 'display':'XDisplay XShell XCapture', 'dstorage':'StorageFactory StorageFile StorageStatus StorageQueue',
 'speech':'XSpeech','storage':'PersistentLocalStorage','xasync':'XTaskQueue',
 'xgame':'XTitle XGameRuntimeFeature XInvites XEvents','xgamesave':'XGameSave','xgameui':'XGameUI',
 'xnetworking':'XNetworking','xpackage':'XPackage','xstore':'XStore','xsystem':'XSystem XAnalytics',
 'xuser':'XUser XGamertag XUserDevice','gameinput':'GameInput GameInputDevice GameInputReading'}
missing=required=checked=0
for module,names in interfaces.items():
    source=(modules/(module+'.rs')).read_text()
    tables=re.findall(r'^static (\w+): (?:Methods|Table)<(\d+)> = (?:Methods|Table)\(\[(.*?)^\]\);',source,re.M|re.S)
    if len(tables)!=len(names.split()):raise SystemExit(f'Unexpected table count in {module}: {len(tables)}')
    for (table,size,body),name in zip(tables,names.split()):
        rows=[s.split(' as *const')[0].strip() for s in body.splitlines() if ' as *const' in s.split('//')[0]]
        if len(rows)!=int(size):raise SystemExit(f'Cannot verify {module} {table}: {len(rows)} of {size}')
        checked+=1
        for index,fn in enumerate(rows):
            if fn.startswith(('missing::','unsupported::')):continue
            required+=1
            if not any(index<len(bits) and bits[index]=='1' for bits in actual[name]):
                print('method-gap',name,index,fn); missing+=1
gpu=ref/'crates/baremetal-gpu/src'
def check_graphics(name,entries,layout=0):
    global missing,required,checked
    checked+=1
    table=actual[name][layout] if layout<len(actual[name]) else ''
    for index,fn in sorted(entries.items()):
        required+=1
        if index>=len(table) or table[index]!='1':
            print('method-gap',name+('New' if layout else ''),index,fn); missing+=1

def assignments(body):return {int(index):fn for index,fn in re.findall(r'f\[(\d+)\] = ([\w:]+) as \*const',body)}
base=assignments((gpu/'object.rs').read_text().split('fn d3d12_object<')[1].split('\n}')[0]);base.update({1:'add_ref',2:'release'})
for module,types in {'device':['Device'],'fence':['Fence'],'pipeline':['Pipeline'],'list':['Allocator'],'query':['QueryHeap'],'signature':['CommandSignature'],'root':['RootSignature'],'descriptor':['DescriptorHeap'],'resource':['Heap','Resource']}.items():
    chunks=(gpu/(module+'.rs')).read_text().split('let mut f = object::d3d12_object(')[1:]
    for name,part in zip(types,chunks,strict=module!='list'):
        slots=assignments(part.split('\n}')[0]);check_graphics('D3D12'+name,base|slots)
for name in ['List','Queue']:
    source=(gpu/(name.lower()+'.rs')).read_text()
    shift,added=map(int,re.search(r'if slot >= (\d+) \{ slot \+ (\d+)',source).groups())
    sets={}
    for kind,count,body in re.findall(r'^const (\w*METHODS): .*?; (\d+)\] = \[(.*?)^\];',source,re.M|re.S):
        entries={int(slot):method for slot,method in re.findall(r'\((\d+), ([\w:]+) as \*const',body)}
        if len(entries)!=int(count):raise SystemExit(f'Unexpected {name} {kind} size')
        sets[kind]=entries
    old=base|sets['METHODS']|sets.get('MORE_METHODS',{})
    new={(k+added if k>=shift else k):v for k,v in old.items()}|sets.get('NEWER_METHODS',{})
    check_graphics('D3D12'+name,old);check_graphics('D3D12'+name,new,1)
imports=collections.Counter(line.split(' ',2)[2] for line in run.stdout.splitlines() if line.startswith('unresolved '))
for symbol,count in imports.most_common():print('import-gap',symbol,count)
print(f'tables={checked} methods={required} missing_methods={missing} unresolved_imports={sum(imports.values())} distinct={len(imports)}')
if missing or imports:sys.exit(1)
PY
