    // One 4³ brick per guest wave. Keep the guest's Morton ordering because
    // both the first live cell and each lane's assigned light depend on it.
    // b0 describes the grid and probe levels. b1 holds visibility planes,
    // b2 the probe tags, b3 light bounds, b4 light records and b5 the lists.
    // Preserve zero products and the Y, X, Z FMA order at grazing edges.
    struct Volume {
        static float product(float a, float b) {
            return (a == 0.f || b == 0.f) ? 0.f : a * b;
        }
        static float project(float3 a, float3 b) {
            return fma(a.z, b.z, fma(a.x, b.x, product(a.y, b.y)));
        }
        static float4 values(device const uchar* p, uint4 r, uint off) {
            return as_type<float4>(uint4(read32(p, r, off), read32(p, r, off + 4),
                                         read32(p, r, off + 8), read32(p, r, off + 12)));
        }
        static bool positive(float4 plane, float3 lo, float3 hi, bool invert) {
            float3 edge = select(lo, hi, (plane.xyz >= 0.f) != bool3(invert));
            return fma(plane.x, edge.x, fma(plane.y, edge.y, fma(plane.z, edge.z, plane.w))) > 0.f;
        }
        static float3 scale(float3 a, float b) {
            return float3(product(a.x,b), product(a.y,b), product(a.z,b));
        }
        static float boxDistance2(float3 displacement, float extent) {
            float3 d = fmax(0.f, fabs(displacement) - extent);
            return project(d, d);
        }
    };
    uint3 xyz = group * 4 + ((uint3(tid) >> uint3(0,1,2)) & 1u)
                         + ((uint3(tid) >> uint3(2,3,4)) & 2u);
    uint side = read32(b0, ranges[0], 1772);
    // All four slices use the cascade of the first lane. A zero denominator
    // has a defined quotient in the guest reciprocal/correction sequence.
    uint z0 = group.z * 4;
    uint extent = uint(abs(as_type<int>(side)));
    uint cascade = extent ? z0 / extent : (z0 ? z0 + 1u : 2u);
    if (as_type<int>(side) < 0) cascade = 0u - cascade;
    if (extent) xyz.z %= extent;
    uint middle = uint(as_type<int>(side) >> 1);
    uint gap = uint(as_type<int>(side) >> 2) - 3u;
    bool live = !cascade || any(xyz - middle >= gap);
    uint address = (((cascade * side + xyz.x) * side + xyz.y) * side + xyz.z) * 8;
    float3 origin = Volume::values(b0, ranges[0], 1756).xyz;
    float unit = Volume::product(1.f/32.f, as_type<float>(read32(b0, ranges[0], 1784)));
    float level = float(1u << (cascade & 31));
    float reciprocal = 1.f / float(as_type<int>(side));
    float size = Volume::product(reciprocal, fma(unit, level, Volume::product(unit, level)));
    float radius = Volume::product(.5f, size);
    float3 uv = Volume::scale(float3(as_type<int3>(xyz)) + .5f, reciprocal);
    float3 center = fma(Volume::scale(fma(uv, 2.f, -1.f), radius), float(as_type<int>(side)), origin);
    uint n = read32(b0, ranges[0], 1776);
    uint pages = min((n + 63u) >> 6, 4u);
    uint lane = tid & 31u, wave = tid >> 5;
    uint bit = 1u << lane;
    uint liveMask = simd_or(live ? bit : 0u);
    threadgroup float3 firstCenter[2];
    threadgroup uint firstMask[2], candidates[8];
    if (lane == 0) firstMask[wave] = liveMask;
    if (live && lane == ctz(liveMask)) firstCenter[wave] = center;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(firstMask[0] | firstMask[1])) return;
    float3 brick = fma(3.f, radius, firstCenter[firstMask[0] ? 0 : 1]);

    // Cull up to 256 bounding spheres and cones cooperatively. Each SIMD
    // group publishes one 32-bit mask per page, including empty pages.
    for (uint page = 0; page < pages; ++page) {
        uint light = 64u * page + tid;
        bool keep = live && light < n;
        if (keep) {
            uint4 r = ranges[6];
            float4 sphere = as_type<float4>(fetch(b3, r, ulong(2 * light) * r.z));
            float3 delta = brick - sphere.xyz;
            keep = Volume::boxDistance2(delta, Volume::product(radius, 4.f)) <=
                   Volume::product(fabs(sphere.w), fabs(sphere.w));
            if (keep && sphere.w < 0.f) {
                float4 cone = as_type<float4>(fetch(b3, r, ulong(2 * light + 1) * r.z));
                float reach = Volume::product(6.9282f, radius);
                float longitudinal = Volume::project(delta, cone.xyz);
                float lateral = precise::sqrt(fma(-longitudinal, longitudinal, Volume::project(delta, delta)));
                float sine = precise::sqrt(fma(-cone.w, cone.w, 1.f));
                float sideDistance = fma(lateral, cone.w, -Volume::product(sine, longitudinal));
                keep = !(-reach > longitudinal || longitudinal > fabs(sphere.w) + reach || sideDistance > reach);
            }
        }
        uint selected = simd_or(keep ? bit : 0u);
        if (!lane) candidates[2 * page + wave] = selected;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) return;

    float3 lo = center - radius, hi = center + radius;
    uint settings = read32(b1, ranges[2], 4096);
    // A tile can reject lights flagged as covered only if it lies entirely
    // inside the volume and all eight surrounding probe tags are present.
    bool masked = false;
    if (settings & 0x10000u) {
        float2 minXY = float2(as_type<half2>(read32(b1, ranges[2], 4100)));
        float2 maxXY = float2(as_type<half2>(read32(b1, ranges[2], 4104)));
        float2 spanZ = float2(as_type<half2>(read32(b1, ranges[2], 4108)));
        masked = all(float3(minXY, spanZ.x) <= lo) && all(float3(maxXY, spanZ.y) >= hi);
        if (masked) {
            uint last = read32(b0, ranges[0], 1840) - 1;
            uint cascadeIndex = 0;
            float3 pos;
            for (;;) {
                uint offset = cascadeIndex * 16;
                float4 row = Volume::values(b0, ranges[0], 1668 + offset);
                float xy = as_type<float>(read32(b0, ranges[0], 1600 + offset));
                pos = fma(float3(xy, xy, row.w), center, row.xyz);
                if (cascadeIndex >= last || !any(fabs(pos) >= 1.f)) break;
                ++cascadeIndex;
            }
            float3 absPos = fabs(pos);
            masked = cascadeIndex != last || fmax(fmax(absPos.x, absPos.y), absPos.z) < 1.f;
            uint res = read32(b0, ranges[0], 1420), depth = read32(b0, ranges[0], 1424);
            float horizontal = as_type<float>(read32(b0, ranges[0], 1440 + 16 * cascadeIndex));
            float vertical = as_type<float>(read32(b0, ranges[0], 1520 + 16 * cascadeIndex));
            masked = masked && size < Volume::product(horizontal, 1.f / float(res))
                            && size < Volume::product(vertical, 1.f / float(depth));
            if (masked) {
                float3 texel = floor(fma(float3(res, res, depth), fma(pos, .5f, .5f), -.5f));
                uint3 start(toSigned(texel.x), toSigned(texel.y), toSigned(texel.z));
                for (uint tap = 0; tap < 8; ++tap) {
                    uint3 p = start + ((uint3(tap) >> uint3(2,1,0)) & 1u);
                    if (any(as_type<int3>(p) < 0) || any(as_type<int3>(p) >= as_type<int3>(uint3(res,res,depth)))) {
                        masked = false;
                        break;
                    }
                    uint index = ((cascadeIndex * res + p.x) * res + p.y) * depth + p.z;
                    uint word = fetch(b2, ranges[4], ulong(index) * ranges[4].z).x;
                    if (word == ~0u || !(word & 0x1ffe0000u)) {
                        masked = false;
                        break;
                    }
                }
            }
        }
    }

    // Header bit 7 records the independent four-plane visibility test.
    uint header = 128u;
    if (settings & 0x20000u) {
        header = 0;
        for (uint block = 0; block < (settings & 65535u); ++block) {
            bool hit = true;
            for (uint i = 0; i < 4; ++i) {
                float4 plane = Volume::values(b1, ranges[2], 64 * block + i * 16);
                if (!Volume::positive(plane, lo, hi, false)) { hit = false; break; }
            }
            if (hit) { header = 128u; break; }
        }
    }
    // Narrow phase. The packed light records use full-precision origins and
    // half-precision shape parameters, followed by optional clipping planes.
    float ball = Volume::product(0.866025f, size);
    uint previousMask = 0u;
    uint outputs = min(7u, (n + 31u) >> 5);
    for (uint word = 0; word <= outputs; ++word) {
        uint result = 0u;
        uint remaining = word < pages * 2 ? candidates[word] : 0u;
        while (remaining) {
            uint slot = ctz(remaining);
            remaining &= remaining - 1;
            uint base = (32 * word + slot) * 512u;
            uint4 r = ranges[8];
            uint params = read32(b4, r, base + 24);
            if (masked && (params & 0x200000u)) continue;
            uint kind = params >> 30;
            float3 source = Volume::values(b4, r, base).xyz;
            float reach = float(as_type<half2>(read32(b4, r, base + 12)).y);
            float3 axis = float3(float2(as_type<half2>(read32(b4, r, base + 20))),
                                float(as_type<half2>(params).x));
            float norm2 = fma(axis.z, axis.z, fma(axis.x, axis.x, fma(axis.y, axis.y, 0.f)));
            axis = fma(axis, precise::rsqrt(norm2), 0.f);
            float3 delta = center - source;
            float3 relativeLo = lo - source, relativeHi = hi - source;
            float3 closest = source;
            // Capsules use the closest point on their axis segment.
            if (kind == 2u) {
                float distance = Volume::project(delta, axis);
                float span = float(as_type<half2>(read32(b4, r, base + 44)).y);
                float lower = fma(span, -.5f, 0.f), upper = fma(span, .5f, 0.f);
                float t = fmax(fmin(distance, lower), fmin(fmax(distance, lower), upper));
                closest = fma(axis, t, source);
            }
            // Spotlights first intersect the cone against the cell. At its
            // boundary test the tapered falloff at three points on the axis.
            if (kind == 1u) {
                float2 aperture = float2(as_type<half2>(read32(b4, r, base + 28)));
                float cosine = fma(-aperture.y, 1.f / aperture.x, 0.f);
                float sine2 = fma(-cosine, cosine, 1.f);
                float axial = Volume::project(delta, axis);
                float distance = precise::sqrt(fma(-axial, axial, Volume::project(delta, delta)));
                float lateral = fma(distance, cosine, -Volume::product(precise::sqrt(sine2), axial));
                if (!(axial <= fma(reach, 1.f, ball) && -ball <= axial && ball >= lateral)) continue;
                float3 corner = select(relativeLo, relativeHi, axis >= 0.f);
                if (!(Volume::project(axis, corner) > 0.f)) continue;
                float3 residual = fma(axis, Volume::project(source - center, axis), delta);
                float3 nearest = fmax(0.f, fabs(residual) - radius);
                float projection = Volume::project(axis, nearest);
                float limit = Volume::product(sine2, fma(reach, reach, 0.f));
                if (!(limit >= fma(-projection, projection, Volume::project(nearest, nearest)))) continue;
                float3 radial = fma(-axial, axis, delta);
                float distance2 = Volume::project(radial, radial);
                float length = fmin(ball, precise::sqrt(distance2));
                float3 unitRadial = Volume::scale(radial, precise::rsqrt(distance2));
                float3 nearPoint = fma(length, -unitRadial, center);
                float2 falloff = float2(as_type<half2>(read32(b4, r, base + 68)));
                float2 taper = float2(as_type<half2>(read32(b4, r, base + 92)));
                float slope = fma(falloff.x, 1.f, -falloff.y);
                bool touches = false;
                for (uint sampleIndex = 0; sampleIndex < 3; ++sampleIndex) {
                    float3 sampleDelta = nearPoint - source;
                    if (sampleIndex == 1) sampleDelta = fma(axis, ball, -source) + nearPoint;
                    if (sampleIndex == 2) sampleDelta = (nearPoint - Volume::scale(axis, ball)) - source;
                    float t = Volume::project(sampleDelta, axis);
                    float3 perpendicular = fma(-t, axis, sampleDelta);
                    float h = fmax(0.f, fma(t, 1.f, -taper.y));
                    float fraction = saturate(fma(h, taper.x, 0.f));
                    float smooth = 3.f - 2.f * fraction;
                    float factor = fma(Volume::product(slope, Volume::product(fraction, fraction)), smooth, falloff.y);
                    float dist = precise::sqrt(Volume::project(perpendicular, perpendicular));
                    float x = saturate(Volume::product(factor, dist));
                    float influence = fma(-Volume::product(x, x), fma(x, -2.f, 3.f), 1.f);
                    if (sampleIndex < 2 ? !(influence <= 0.f) : influence > 0.f) {
                        touches = true;
                        break;
                    }
                }
                if (!touches) continue;
            }
            if (!(Volume::boxDistance2(center - closest, radius) <= fma(reach, reach, 0.f))) continue;
            if (params & (1u << 24)) {
                bool inverse = (params & (1u << 27)) != 0u;
                uint count = read32(b4, r, base + 60) >> 24;
                bool inside = true;
                for (uint i = 0; i < count; ++i) {
                    float4 plane = Volume::values(b4, r, base + 144 + i * 32);
                    if (!Volume::positive(plane, relativeLo, relativeHi, inverse)) {
                        inside = false;
                        break;
                    }
                }
                if (inside == inverse) continue;
            }
            result |= 1u << slot;
        }
        // Low eight bits of the first word form a presence map. Empty
        // extension slots must retain their pre-dispatch contents.
        if (word == 0) {
            header |= result << 8;
        } else {
            uint payload = (result << 8) | (previousMask >> 24);
            if (payload) {
                header |= 1u << (word - 1);
                storeFormat(b5, ranges[10], ulong(address + word) * ranges[10].z, uint4(payload), false);
            }
        }
        previousMask = result;
    }
    storeFormat(b5, ranges[10], ulong(address) * ranges[10].z, uint4(header), false);
