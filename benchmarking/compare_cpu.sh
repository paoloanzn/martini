#!/bin/bash
# Differential CPU tests against the pinned source tree. No reference code is linked into Martini.
set -euo pipefail
ref=${1:?usage: compare_cpu.sh REFERENCE_CHECKOUT}
root=$(cd "$(dirname "$0")/.." && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/martini-cpu.XXXXXXXX")
trap 'rm -f "$tmp/compare"; rmdir "$tmp"' EXIT
/usr/bin/clang -O2 -std=c17 -I"$root" -isystem "$ref/crates/baremetal-recomp/src" -x c - -o "$tmp/compare" <<'C'
#include "cpu_translation/vector_lanes.h"
#include <rt.h>
#include <rt_vec.h>
static unsigned compare_strings(void) {
    unsigned total=0, failed=0;
    for (unsigned sample=0;sample<256;++sample) {
        X128 a,b;
        for (unsigned k=0;k<16;k++) {
            a.b[k]=(sample*61u+k*7u) & (sample&8?255:15);
            b.b[k]=(sample*71u+k*3u) & (sample&8?255:15);
        }
        if(sample&1)a.w[(sample>>2)%8]=0;
        if(sample&2)b.w[(sample>>5)%8]=0;
        Lane128 x,y;
        memcpy(&x,&a,16);memcpy(&y,&b,16);
        for (int kind=0; kind<3; kind++) for (int control=0;control<256;control++) {
            int64_t la=(int)(sample%41)-20,lb=(int)((sample*37)%43)-21;
            if(!kind)la=lb=INT64_MIN;
            X128 mask;Fl flags={0};
            unsigned index=h_pcmpstr(a,b,la,lb,control,&flags,&mask);
            GuestCpu cpu={0};cpu.r[0]=la;cpu.r[2]=lb;
            if(kind==1){cpu.r[0]^=1ull<<48;cpu.r[2]^=1ull<<48;}
            unsigned f=guest_compare_strings(&cpu,x,y,control,kind!=0,kind==2,0);
            unsigned m=guest_compare_strings(&cpu,x,y,control,kind!=0,kind==2,1);
            failed+=f!=flags.c||m!=flags.c||cpu.r[1]!=index||memcmp(&mask,&cpu.x[0],16)!=0;
            ++total;
        }
    }
    printf("Packed string flags, index and mask: %u cases, %u mismatches\n",total,failed);
    return failed;
}
int main(void) {
    unsigned mismatch = 0, total = 0;
    // Every exponent, sign, lookup-table interval, and both edges of each interval.
    for (unsigned i = 0; i < 0x200000; ++i) {
        for (unsigned edge = 0; edge <= 2047; edge += 2047) {
            uint32_t v = (i << 11) | edge;
            mismatch += rcp_bits(v) != vector_estimate_bits(v, 0);
            mismatch += rsqrt_bits(v) != vector_estimate_bits(v, 1);
            total += 2;
        }
    }
    printf("Reciprocal and square root estimates: %u cases, %u mismatches\n", total, mismatch);
    unsigned conversions = 0, failed = 0;
    for (unsigned i = 0; i < 0x200000; ++i) {
        uint32_t bits = i * 0x9e3779b9u;
        float input;
        memcpy(&input, &bits, sizeof(input));
        for (int mode = 0; mode < 4; ++mode) {
            failed += f2h(input, mode) != vector_half(input, mode);
            ++conversions;
        }
    }
    printf("Float-to-half conversions: %u cases, %u mismatches\n", conversions, failed);
    return compare_strings() || mismatch || failed;
}
C
"$tmp/compare"
