#!/bin/bash
# The reference process emits only API inputs and expected subresource geometry.
set -euo pipefail
ref=${1:?usage: compare_footprints.sh /path/to/BareMetalVI}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
work=$(mktemp -d "${TMPDIR%/}/footprint-check.XXXXXXXX")
deps="$ref/target/release/deps"
lib=$(ls -t "$deps"/libbaremetal_formats-*.rlib | head -1)
rustc -C opt-level=1 -C lto=fat -C codegen-units=1 -L "dependency=$deps" --edition=2024 --extern "baremetal_formats=$lib" -o "$work/reference" - <<'RS'
use baremetal_formats::texture::*;
fn main(){
 for (n,dimension) in [(2,Dimension::Tex1d),(3,Dimension::Tex2d),(4,Dimension::Tex3d)]{
 for &(width,h,depth) in &[(1,1,1),(3,7,9),(257,255,1),(17,32,5),(3840,2160,2),(16384,3,1)]{
 let height=if n==2{1}else{h};
 for mips in [0,1,3,7] {for format in [1,9,20,28,40,44,55,61,72,77,80,87,98,118]{
 for mode in [0,1,2,5,6,9,10,17,18,21,22,23,24,25,26,27]{for samples in [1,2,4,8]{
 let desc=TextureDesc{dimension,width,height,depth_or_array:depth,mips,format,samples,swizzle:Swizzle(mode)};
 if let Ok(t)=Texture::new_for(&desc,PipeConfig::SERIES_S){println!("{n} {width} {height} {depth} {mips} {format} {mode} {samples} {} {}",t.size,t.alignment);
  println!("{} {}",t.planes.len(),t.planes[0].layout.mips.len());
  for p in &t.planes {let l=&p.layout;println!("{} {} {} {} {}",p.offset,l.size,l.slice_size,l.first_tail_mip,l.desc.element_bytes);
    for (i,m) in l.mips.iter().enumerate() {let (offset,position)=match &m.tail{Some(t) if l.thick=>(0,t.x|(t.y<<11)),Some(t)=>(t.offset as u64,0),None=>(m.offset,0)};
     println!("{offset} {position} {} {} {} {} {} {}",m.pitch,m.rows,m.width,m.height,if n==4{m.depth_pitch}else{depth},if n==4{m.depth}else{depth});
     let max_z=if n==4 {m.depth}else{depth};
     for k in 0..8 {let coord=|size:u32|match k{0=>0,1=>size-1,_=>(k*107+size/2)%size};let at=l.offset(i as u32,coord(m.width),coord(m.height),coord(max_z)).map(|a|a+p.offset).unwrap_or(u64::MAX);print!("{at} ");}println!();
    }
  }
 }
 }}}}
 }}
}
RS
/usr/bin/clang++ -O2 -std=c++23 -I. metal_graphics/resource_footprints.cpp metal_graphics/texture_address.cpp -x c++ - -o "$work/check" <<'CPP'
#include "metal_graphics/resource_footprints.hpp"
#include <iostream>
int main(){
  using namespace martini::xbox;
  ResourceDesc d{};uint64_t size,alignment;uint32_t mode;
  unsigned checked=0,differ=0,levels=0;
  while(std::cin>>d.dimension>>d.width>>d.height>>d.depth>>d.mips>>d.format>>mode>>d.samples>>size>>alignment){
    ++checked;d.layout=256+mode;auto result=footprint(d);
    TextureLayout layout{};unsigned count,mips;
    if(!textureLayout(d,layout)||!(std::cin>>count>>mips)||layout.count!=count||layout.levels!=mips)return 2;
    bool matches=true;
    auto verify=[&](auto... actual){for(uint64_t a:{uint64_t(actual)...}){uint64_t expected;if(!(std::cin>>expected)||expected!=a)matches=false;}};
    for(unsigned i=0;i<count;++i){auto& p=layout.planes[i];verify(p.offset,p.size,p.sliceSize,p.standard,p.bytes);
      for(unsigned j=0;j<mips;++j){auto& m=p.levels[j];++levels;
        verify(m.offset,m.tailPosition,m.padded[0],m.padded[1],m.elements[0],m.elements[1],m.padded[2],m.depth);
        TextureAddress address(d,layout,i,j);
        for(unsigned k=0;k<8;++k){auto coord=[k](unsigned size){return !k?0:k==1?size-1:(k*107+size/2)%size;};verify(address.offset(coord(m.elements[0]),coord(m.elements[1]),coord(m.depth)));}
      }
    }
    if((!matches||result.size!=size||result.alignment!=alignment)&&++differ<8){
      std::cerr<<"format="<<d.format<<" mode="<<mode<<" mip="<<d.mips<<" expected="<<size<<" actual="<<result.size<<'\n';
    }
  }
  std::cout<<"texture footprints="<<checked<<" levels="<<levels<<" mismatches="<<differ<<'\n';
  return !checked||differ||!std::cin.eof();
}
CPP
"$work/reference" | "$work/check"
