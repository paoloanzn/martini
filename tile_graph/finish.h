#pragma once

#import <Foundation/Foundation.h>

// Keep the helper definitions verbatim, but never include the original entry points.
static NSString* martini_msl_block(NSString* source, NSString* begin, NSString* end) {
    NSRange first = [source rangeOfString:begin];
    NSRange last = [source rangeOfString:end];
    if (!first.length || !last.length || NSMaxRange(first) > last.location) {
        return nil;
    }
    return [source substringWithRange:NSMakeRange(first.location, last.location - first.location)];
}

static NSString* martini_fused_source(NSString* finish, const char* wire) {
    if (!finish || !wire) {
        return nil;
    }
    NSString* resolve = [NSString stringWithUTF8String:wire];
    NSString* pack = @"static inline uint pack_rgb9e5(";
    NSString* cas =
        martini_msl_block(finish, @"#include <metal_stdlib>", @"kernel void mfx_finish(");
    NSString* overlay = martini_msl_block(resolve, @"struct P {", pack);
    // Both stores must use the same quantizer. Do not silently drop a divergent wire packer.
    NSString* quantizer = martini_msl_block(cas, pack, @"static inline float luma(");
    NSString* second = martini_msl_block(resolve, pack, @"kernel void wire_resolve(");
    if (![finish containsString:@"kernel void mfx_finish_rgb9e5("] ||
        ![resolve containsString:@"kernel void wire_resolve_rgb9e5("] ||
        ![finish containsString:
                     @"dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);"] ||
        ![resolve containsString:@"float3 v = unpack_rgb9e5(dst.read(p).r);"] ||
        ![resolve containsString:@"dst.write(uint4(pack_rgb9e5(v), 0u, 0u, 0u), p);"]) {
        return nil;
    }
    if (![quantizer isEqualToString:second] || ![cas containsString:@"struct Args {"] ||
        ![cas containsString:@"static inline float3 cas_sample("] ||
        ![overlay containsString:@"static inline float covered("] ||
        ![overlay containsString:@"static inline float3 blend_wire("] ||
        ![overlay containsString:@"static inline float3 unpack_rgb9e5("]) {
        return nil;
    }

    // Preserve the finish store/read round trip even for partial coverage. Only the final
    // packed value reaches memory; uncovered pixels keep the first pack untouched.
    NSString* kernel = @"kernel void martini_finish_wire(\n"
                        "    texture2d<float, access::read> src [[texture(0)]],\n"
                        "    texture2d<uint, access::write> dst [[texture(1)]],\n"
                        "    texture2d<half, access::read> cov [[texture(2)]],\n"
                        "    texture2d<float, access::read> wire [[texture(3)]],\n"
                        "    constant Args &a [[buffer(0)]], constant P &w [[buffer(1)]],\n"
                        "    uint2 p [[thread_position_in_grid]]) {\n"
                        "    if (p.x >= a.w || p.y >= a.h) return;\n"
                        "    uint bits = pack_rgb9e5(cas_sample(src, p, a));\n"
                        "    float c = any(p >= w.size) ? 0.0f : covered(cov, wire, w, p);\n"
                        "    if (!(c <= 0.0f)) {\n"
                        "        float3 v = unpack_rgb9e5(bits);\n"
                        "        bits = pack_rgb9e5(blend_wire(v, float3(w.color), c));\n"
                        "    }\n"
                        "    dst.write(uint4(bits, 0u, 0u, 0u), p);\n"
                        "}\n";
    return [@[ cas, overlay, kernel ] componentsJoinedByString:@"\n"];
}
