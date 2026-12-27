#!/bin/bash
# Differential test only: replace the reference decoder, leaving the rest
# of its compiler intact. Neither executable is a standalone Martini sweep.
set -euo pipefail
umask 077
if (( $# != 4 )); then echo 'usage: compare_decoder_pipeline.sh REFERENCE BUILD CORPUS NEW_REPORTS_DIR' >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd -P)
ref=$(cd "$1" && pwd -P); build=$(cd "$2" && pwd -P); corpus=$(cd "$3" && pwd -P)
mkdir -p "$4"; out=$(cd "$4" && pwd -P)
case "$out/" in "$root/"*|"$ref/"*) echo 'Use a separate output directory' >&2;exit 2;; esac
pin=9e50e77bb61caeeb1cfd2932701cab27431e6e4f
test "$(git -C "$ref" rev-parse HEAD)" = "$pin"
test -f "$build/libdxbc.a"
experiment=$(mktemp -d "$out/decoder.XXXXXXXX")
git -C "$ref" archive "$pin" | tar -xf - -C "$experiment"
python3 - "$experiment" <<'PY'
import sys,pathlib,re
base=pathlib.Path(sys.argv[1])/'crates/baremetal-shader'
p=base/'src/gfx10/mod.rs';s=p.read_text();i=s.index('pub(crate) fn decode_flows(');j=s.index('\n}',i)+2
variants=re.search(r'pub enum Encoding \{([^}]+)\}',s)[1].strip().rstrip(',').split(',')
replacement='''#[repr(C)]
#[derive(Copy,Clone,Default)]
struct Row { offset:u32,target:u32,opcode:u16,encoding:u8,length:u8,flow:u8 }
unsafe extern "C" { fn martini_decode(data:*const u8, size:usize, out:*mut Row, capacity:usize)->usize; }
pub(crate) fn decode_flows(code:&[u8])->Result<(Vec<Instruction>,Vec<Flow>),ShaderError> {
    const ENCODINGS:&[Encoding]=&[VARIANTS];
    let mut buffer=vec![Row::default();code.len()/4];
    let n=unsafe {martini_decode(code.as_ptr(),code.len(),buffer.as_mut_ptr(),buffer.len())};
    if n>buffer.len() {return Err(isa(0,"Martini refused input"));}
    let mut list=Vec::with_capacity(n);
    let mut flows=Vec::with_capacity(n);
    for r in &buffer[..n] {
        let encoding=ENCODINGS[r.encoding as usize];let offset=r.offset as usize;let opcode=r.opcode;
        let words=code[offset..offset+4*r.length as usize].chunks_exact(4).map(|d|u32::from_le_bytes(d.try_into().unwrap())).collect();
        list.push(Instruction{encoding,offset,words,opcode,name:name(encoding,opcode)});
        flows.push(match r.flow {0=>Flow::Next,1=>Flow::Stop,2=>Flow::Jump(r.target as usize),3=>Flow::Branch(r.target as usize),_=>unreachable!()});
    }
    Ok((list,flows))
}'''.replace('VARIANTS',','.join('Encoding::'+name.strip() for name in variants))
p.write_text(s[:i]+replacement+s[j:])
PY
(cd "$experiment" && nice -n 16 cargo rustc --release --locked -p baremetal-shader --example sweep -j 3 -- \
    -C "link-arg=$build/libdxbc.a" -C link-arg=-lc++ -C link-arg=-lz) >"$out/decoder-build.log" 2>&1 || { tail -18 "$out/decoder-build.log"|cut -c1-160; exit 1; }
echo 'Comparison: pinned compiler vs pinned compiler with Martini decoder'
"$root/benchmarking/sweep_corpus.sh" "$corpus" "$out" "$ref/target/release/examples/sweep" "$build" "$experiment/target/release/examples/sweep"
