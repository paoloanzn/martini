#!/bin/bash
# Inventory, not a proof of behavior: report every tracked blob, including tests and build inputs.
set -euo pipefail
if (( $# != 2 )); then echo 'usage: audit_reference.sh BAREMETALVI NEW_REPORT_DIRECTORY' >&2;exit 2;fi
exec nice -n 16 python3 - "$1" "$2" <<'PY'
import collections,hashlib,pathlib,re,subprocess,sys
ref,out=map(pathlib.Path,sys.argv[1:]);rev='9e50e77bb61caeeb1cfd2932701cab27431e6e4f'
def git(*args):return subprocess.check_output(['git','-C',ref,*args])
if git('rev-parse','HEAD').decode().strip()!=rev:raise SystemExit('Wrong reference commit')
files=git('ls-tree','-rz','HEAD').split(b'\0')[:-1];out.mkdir(mode=0o700)
exports=collections.defaultdict(list);instructions=collections.defaultdict(set);counts=collections.Counter();sources=0
with (out/'inventory.tsv').open('x') as table:
    print('path','object','bytes','lines','definitions','tests','kind',sep='\t',file=table)
    for row in files:
        fields,name=row.split(b'\t',1);mode,kind,oid=fields.split();name=name.decode();path=ref/name
        raw=path.read_bytes()
        if kind!=b'blob' or hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=oid.decode():raise SystemExit('Reference content changed: '+name)
        suffix=path.suffix;category='source' if suffix in ('.rs','.swift','.sh','.hlsl','.m','.c','.h','.cpp','.py','.def') or raw.startswith(b'#!') else 'metadata'
        if suffix in ('.bin','.png','.dxil') or b'\0' in raw:category='binary'
        text='' if category=='binary' else raw.decode('utf-8')
        if category=='source':
            sources+=1
            for i,line in enumerate(text.splitlines(),1):
                if 'extern ' in line and 'fn ' in line:
                    match=re.search(r'extern "(?:system|C|win64)" fn (\w+)',line)
                    if match:exports[match[1]].append(f'{name}:{i}')
                if 'baremetal-shader/src/' in name:
                    for mnemonic in re.findall(r'"((?:s|v|image|ds|buffer|tbuffer|flat|global)_[a-z0-9_]+)"',line):instructions[mnemonic].add(name)
        ndefs=len(re.findall(r'\b(?:fn|func|struct|class|enum|trait|protocol)\s+\w+',text))
        lines=text.count('\n')+int(bool(text) and not text.endswith('\n'));tests=text.count('#[test]')
        print(name,oid.decode(),len(raw),lines,ndefs,tests,category,sep='\t',file=table);counts[category]+=1
with (out/'exports.tsv').open('x') as table:
    for key,sites in sorted(exports.items()):print(key,*sites,sep='\t',file=table)
with (out/'instructions.tsv').open('x') as table:
    for key,sites in sorted(instructions.items()):print(key,*sorted(sites),sep='\t',file=table)
print('checked',len(files),dict(counts),'extern names',len(exports),'shader mnemonics',len(instructions))
PY
