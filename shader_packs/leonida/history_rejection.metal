    // Stage both 3×3 neighborhoods with one halo per 8×8 group. Stencil
    // and mask channels are raw integer values in the floating-point ABI.
    uint2 origin = group.xy * 8;
    uint2 pixel = origin + local.xy;
    threadgroup float depth[100];
    threadgroup uint classes[100];
    for (uint i = tid; i < 100; i += 64) {
        uint2 at = origin + uint2(i % 10, i / 10) - 1u;
        depth[i] = tex0.read(at).x;
        uint stencil = as_type<uint>(tex2.read(at).y);
        classes[i] = (stencil & 3u) == 1u ? 1u : (stencil & 7u) == 2u ? 4u : 8u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 dimensions = as_type<float2>(uint2(read32(b0, ranges[0], 0), read32(b0, ranges[0], 4)));
    float2 inverse = as_type<float2>(uint2(read32(b0, ranges[0], 8), read32(b0, ranges[0], 12)));
    float threshold = as_type<float>(read32(b0, ranges[0], 20));
    float scale = as_type<float>(read32(b1, ranges[2], 8));
    float bias = as_type<float>(read32(b1, ranges[2], 12)) + 1.f;

    // Reverse depth. Scan columns first and keep the first maximum on ties
    // so foreground motion at an edge comes from the same neighbor.
    uint mask = 0u;
    float closest = -0x1.fffffep127f;
    uint2 picked = uint2(0);
    for (uint x = 0; x < 3; ++x) {
        for (uint y = 0; y < 3; ++y) {
            uint index = local.x + x + (local.y + y) * 10u;
            mask |= classes[index];
            uint2 at = pixel + uint2(x, y) - 1u;
            if (any(as_type<int2>(at) < 0) || any(dimensions <= float2(at))) continue;
            float sampleDepth = depth[index];
            if (sampleDepth > closest) picked = at;
            closest = fmax(sampleDepth, closest);
        }
    }

    // Reject history independently at each bilinear tap, then normalize
    // the rejected weight. A class mismatch always rejects that tap.
    float2 motion = tex1.read(picked).xy;
    motion *= float(any(fabs(motion) > .01f));
    float2 uv = inverse * (float2(pixel) + .5f);
    uv = inverse * motion + uv;
    float2 location = uv * dimensions - .5f;
    float2 base = floor(location);
    float2 fraction = min(location - base, 0x1.fffffep-1f);
    uint2 start(toSigned(base.x), toSigned(base.y));
    float current = 1.f / (bias - closest);
    float linear = (current == 0.f || scale == 0.f) ? 0.f : current * scale;
    float rejected = 0.f, total = 0.f;
    for (uint i = 0; i < 4; ++i) {
        uint2 delta(i & 1u, i >> 1);
        uint2 at = start + delta;
        float2 blend = select(1.f - fraction, fraction, delta != 0u);
        float weight = any(blend == 0.f) ? 0.f : blend.x * blend.y;
        bool reject = !(as_type<uint>(tex3.read(at).x) & mask);
        if (!reject) {
            float previous = 1.f / (bias - tex4.read(at).x);
            reject = threshold < saturate(fma(-scale, previous, linear));
        }
        total += weight;
        rejected = i ? fma(float(reject), weight, rejected) : (reject ? weight : 0.f);
    }
    float reciprocal = 1.f / total;
    float amount = (rejected == 0.f || reciprocal == 0.f) ? 0.f : rejected * reciprocal;
    tex5.write(float4(as_type<float>(mask)), pixel);
    tex6.write(float4(amount), pixel);
