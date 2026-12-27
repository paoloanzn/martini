#!/bin/bash
# The Rust side is only a driver for the unmodified upstream test oracle.
set -euo pipefail
umask 077
if (( $# != 4 )); then echo 'usage: compare_native.sh PINNED_CHECKOUT BUILD CORPUS OUT' >&2; exit 2; fi
ref=$(cd "$1" && pwd -P)
build=$(cd "$2" && pwd -P)
corpus=$(cd "$3" && pwd -P)
out=$(cd "$4" && pwd -P)
root=$(cd "$(dirname "$0")/.." && pwd -P)
for path in "$corpus" "$out"; do case "$path/" in "$root/"*) echo 'Keep game files and reports outside the checkout' >&2; exit 2;; esac; done
test "$(git -C "$ref" rev-parse HEAD)" = 9e50e77bb61caeeb1cfd2932701cab27431e6e4f
cd "$ref"
# Ask Cargo for the exact library it would use, not a stale library from an unrelated build.
lib=$(cargo build --locked --release -j 3 -p baremetal-shader --lib --message-format json | python3 -c '
import sys,json
for line in sys.stdin:
    record=json.loads(line)
    if record.get("target",{}).get("name")=="baremetal_shader":
        for path in record.get("filenames",[]):
            if path.endswith(".rlib"): print(path)')
test -f "$lib"
rustc -C opt-level=2 -C lto=fat -C codegen-units=1 -L dependency=target/release/deps --edition=2024 --extern baremetal_shader="$lib" -o "$out/native-oracle" - <<'RS'
use baremetal_shader::{dxbc::{Container,FourCC},native::native_programs};
use std::{fs, time::Instant,fmt::Write};
use baremetal_shader::gfx10::{Cache,Dpp,Fields,Operand};
fn packed(op:Option<&Operand>)->u64 {
    match op {
        None=>0,
        Some(Operand::Scalar{code,dwords})=>1+((*dwords as u64)<<8)+((*code as u64)<<16),
        Some(Operand::Vector{reg,dwords})=>2+((*dwords as u64)<<8)+((*reg as u64)<<16),
        Some(Operand::Const(code))=>3+((*code as u64)<<16),
        Some(Operand::Literal(word))=>4+((*word as u64)<<16),
        Some(Operand::Attr{index,chan,high})=>5+((*index as u64)<<16)+((*chan as u64)<<22)+((*high as u64)<<24),
    }
}
fn cache_bits(c:Cache)->u64 {c.glc as u64+2*c.slc as u64+4*c.dlc as u64}
fn operands(digest:&mut u64,fields:Fields){
    macro_rules! add {($($x:expr),*)=>{{ $(*digest=(*digest^($x as u64)).wrapping_mul(0x100000001b3);)* }}}
    macro_rules! list {($src:expr,$n:expr)=>{{for i in 0..$n{add!(packed($src.get(i)));}}}}
    match fields {
        Fields::Sop{dst,src,imm}=>{add!(packed(dst.as_ref()));list!(src,2);add!(imm.unwrap_or(0));},
        Fields::Sopp{imm}=>add!(0,0,0,imm),
        Fields::Smem{data,base,soffset,offset,cache}=>add!(packed(data.as_ref()),packed(Some(&base)),packed(Some(&soffset)),offset,cache_bits(cache)),
        Fields::Valu(v)=>{
            add!(packed(v.dst.as_ref()),packed(v.carry.as_ref()));list!(v.src,3);
            add!(v.neg,v.abs,v.neg_hi,v.opsel,v.opsel_hi,v.omod,v.clamp);
            if let Some(s)=v.sdwa {add!(1,s.dst_sel,s.dst_unused,s.src_sel[0],s.src_sel[1],s.sext);}
            else {match v.dpp {
                None=>add!(0),
                Some(Dpp::Row{ctrl,row_mask,bank_mask,bound_ctrl,fi})=>add!(2,ctrl,row_mask,bank_mask,bound_ctrl,fi),
                Some(Dpp::Lanes{sel,fi})=>add!(3,sel,fi),
            }}
        },
        Fields::Vintrp{dst,src,attr}=>add!(packed(Some(&dst)),packed(Some(&src)),packed(Some(&attr))),
        Fields::Ds{dst,addr,data,offset0,offset1,gds}=>{add!(packed(dst.as_ref()),packed(addr.as_ref()));list!(data,2);add!(offset0,offset1,gds);},
        Fields::Buffer{data,addr,rsrc,soffset,offset,offen,idxen,format,lds,tfe,cache}=>{
            add!(packed(data.as_ref()),packed(Some(&addr)),packed(Some(&rsrc)),packed(Some(&soffset)),offset,offen,idxen,format.map_or(-1,i32::from),lds,tfe,cache_bits(cache));
        },
        Fields::Image{data,addr,rsrc,sampler,dmask,dim,unorm,r128,a16,d16,tfe,lwe,cache}=>{
            add!(packed(Some(&data)),packed(Some(&rsrc)),packed(sampler.as_ref()));list!(addr,13);add!(dmask,dim,unorm,r128,a16,d16,tfe,lwe,cache_bits(cache));
        },
        Fields::Flat{dst,addr,data,saddr,offset,lds,cache}=>add!(packed(dst.as_ref()),packed(addr.as_ref()),packed(data.as_ref()),packed(saddr.as_ref()),offset,lds,cache_bits(cache)),
        Fields::Exp{target,src,compr,done,vm}=>{for op in src{add!(packed(op.as_ref()));}add!(target,compr,done,vm);},
    }
}
fn values(program:&baremetal_shader::ir::Program)->u64{
    use baremetal_shader::ir::{Reg,Value};
    fn index(reg:Reg)->u64 {match reg {Reg::S(n)=>n as u64,Reg::Scc=>128,Reg::V(n)=>129+n as u64}}
    fn add(h:&mut u64,n:u64){*h=(*h^n).wrapping_mul(0x100000001b3);}
    fn bindings(h:&mut u64,v:&[(Reg,Value)]){
        add(h,v.len() as u64); for &(reg,value) in v{add(h,index(reg));add(h,value.0 as u64);}
    }
    let mut h=0xcbf29ce484222325u64;bindings(&mut h,&program.inputs);
    for b in &program.blocks{
        add(&mut h,b.phis.len() as u64);add(&mut h,b.insts.len() as u64);
        for p in &b.phis{add(&mut h,index(p.reg));add(&mut h,p.value.0 as u64);for arg in &p.args{add(&mut h,arg.0 as u64);}}
        for i in &b.insts{add(&mut h,i.machine.offset as u64);bindings(&mut h,&i.reads);bindings(&mut h,&i.writes);}
    }h
}
fn extract(data:&[u8])->Option<String>{
    let c=Container::parse(data).ok()?;
    let mut tag=String::from("ok");
    if let Some(part)=c.part(FourCC(*b"DXIL")).or_else(||c.part(FourCC(*b"ACCC"))) {
        for p in native_programs(part.data).ok()? {
            let hash=p.code.iter().fold(0xcbf29ce484222325u64,|h,&v|(h^v as u64).wrapping_mul(0x100000001b3));
            write!(tag,",{}:{}:{}:{}:{}",p.stage as usize,if p.wave64{64}else{32},p.vgprs,p.code.len(),hash).unwrap();
            match baremetal_shader::gfx10::decode(&p.code){
                Ok(instructions)=>{
                    let mut digest=0xcbf29ce484222325u64;
                    for i in &instructions{
                        for value in [i.offset as u64,i.encoding as u64,i.opcode as u64,i.words.len() as u64]{digest=(digest^value).wrapping_mul(0x100000001b3);}
                        for c in i.name().unwrap_or("").bytes(){digest=(digest^c as u64).wrapping_mul(0x100000001b3);}
                        operands(&mut digest,i.fields(p.wave64));
                    }
                    write!(tag,":{}:{}",instructions.len(),digest).unwrap();
                    use baremetal_shader::ir::{build,Exit};
                    match build(&p.code,p.wave64,p.vgprs){
                        Ok(graph)=>{
                            let mut hash=0xcbf29ce484222325u64;
                            for block in &graph.blocks{
                                let kind=match block.exit{Exit::End=>0,Exit::Indirect=>1,Exit::Jump(_)=>2,Exit::Branch{..}=>3};
                                for x in [block.offset,kind,block.preds.len()].into_iter().chain(block.preds.iter().copied()).chain(block.exit.successors()){
                                    hash=(hash^x as u64).wrapping_mul(0x100000001b3);
                                }
                            }
                            write!(tag,":{}:{}:{}",graph.blocks.len(),hash,values(&graph)).unwrap();
                        },Err(_)=>tag.push_str(":invalid"),
                    }
                },
                Err(_)=>tag.push_str(":invalid"),
            }
        }
    }
    Some(tag)
}
fn main(){
    let mut paths:Vec<_>=fs::read_dir(std::env::args_os().nth(1).unwrap()).unwrap().map(|e|e.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        let name=path.file_name().unwrap().to_str().unwrap();
        if !path.is_file() || path.is_symlink() || name.starts_with('.') || !name.ends_with(".bin"){continue}
        let bytes=fs::read(&path).unwrap();
        let start=Instant::now();let result=extract(&bytes);let time=start.elapsed().as_nanos();
        println!("{}\t{}\t{}",name,result.as_deref().unwrap_or("error"),time);
    }
}
RS
set -C
nice -n 16 "$out/native-oracle" "$corpus" >"$out/reference-native.tsv"
nice -n 16 "$build/native-sweep" "$corpus" >"$out/martini-native.tsv"
nice -n 16 "$build/native-sweep" "$corpus" --compile >"$out/martini-metal.tsv"
python3 - "$out" <<'PY'
import sys,pathlib,collections
root=pathlib.Path(sys.argv[1])
def load(label):
    rows=[line.split('\t') for line in (root/(label+'-native.tsv')).read_text().splitlines()]
    data={name:program for name,program,_ in rows}
    if not data or len(data)!=len(rows): raise SystemExit('Missing or duplicated shader identifiers')
    print(label,'containers',len(data),'programs',sum(v.count(',') for v in data.values()),'refused',sum(v=='error' for v in data.values()),'frontend_diagnostic_ms',round(sum(int(ns) for _,_,ns in rows)/1e6,2))
    if any(v=='error' or ':invalid' in v for v in data.values()):
        raise SystemExit('Invalid or undecoded shader input')
    return data,sum(int(ns) for _,_,ns in rows)
(a,ref_time),(b,new_time)=load('reference'),load('martini')
mismatch=sum(a.get(name)!=b.get(name) for name in set(a)|set(b))
print('Native shader front-end mismatches:',mismatch)
if mismatch or not any(',' in result for result in a.values()):sys.exit(1)
rows=[line.split('\t') for line in (root/'martini-metal.tsv').read_text().splitlines()]
if len(rows)!=len(a) or set(a)!={name for name,_,_ in rows}:raise SystemExit('Incomplete Metal sweep')
stages=collections.Counter()
for name,values,ns in rows:
    expected=[p.split(':',1)[0] for p in a[name].split(',')[1:]]
    actual=[] if values in ('no programs','no native part') else values.split(',')
    if expected!=[p.split(':',1)[0] for p in actual]:raise SystemExit('Missing Metal stage result')
    for result in actual:
        kind,status,_=result.split(':',2)
        if status not in ('ok','refused'):raise SystemExit('Invalid Metal stage result')
        stages[status]+=1
print('Metal compiler (including compute pipeline creation):',dict(stages),'sum_ms',round(sum(int(ns) for _,_,ns in rows)/1e6,2))
if any(':refused:Metal rejected ' in values or ':refused:Metal compute pipeline rejected' in values or ':refused:missing Metal entry point' in values for _,values,_ in rows):
    raise SystemExit('Metal compiler rejected generated code')
if new_time>ref_time:raise SystemExit('Shader front-end time regression')
PY
