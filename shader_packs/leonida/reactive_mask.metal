    // Each 8x8 output tile uses a one-pixel apron for a 3x3 maximum. Each
    // half has exactly one writer, so there is no packed-word atomic traffic.
    const uint2 origin = group.xy * 8u;
    threadgroup half tile[100];
    for (uint index = tid; index < 100; index += 64) {
        const uint2 p = origin + uint2(index % 10, index / 10) - 1u;
        tile[index] = half(tex0.read(p).r);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 pixel = origin + local.xy;
    const uint start = local.y * 10u + local.x;
    float reject = -0x1.fffffep127f;
    for (uint y = 0; y < 3; ++y)
        for (uint x = 0; x < 3; ++x)
            reject = fmax(reject, float(tile[start + 10 * y + x]));

    const uint4 constants = ranges[0];
    const float2 step = as_type<float2>(uint2(read32(b0, constants, 8),
                                             read32(b0, constants, 12)));
    const float2 uv = (float2(pixel) + 0.5f) * step;
    const float4 samples = tex2.gather(smp0, uv, int2(0), component::x);
    const float reactive = fmax(fmax(fmax(samples.x, samples.y), samples.z), samples.w);

    // Reproject history at the same subpixel threshold as depth reconstruction.
    const float2 velocity = tex1.read(pixel).xy;
    const float moving = any(abs(velocity) > 0.01f) ? 1.0f : 0.0f;
    const float2 delta = select(velocity * step, float2(0), (step == 0) | (velocity == 0));
    const float2 previous = fma(delta, float2(moving), uv);
    const float mip = float(imageWords[viewCount + 4].x) / 256.0f;
    const float history = tex4.sample(smp0, previous, level(mip)).r + 1.0f / 3.0f;
    const float confidence = 1.0f - reject;
    const float retained = (confidence == 0.0f || history == 0.0f) ? 0.0f : history * confidence;
    const float limit = as_type<float>(read32(b0, constants, 172));
    const float correction = fma(-history, confidence, fmin(limit, retained));
    const float next = fma(correction, reactive, retained);

    // Two diagonal gathers cover seven distinct alpha samples. Filter bits
    // five and six with integer weights 4, 2 and 1, normalized by 14.
    const uint flags = read32(b0, constants, 92) & 3u;
    float2 coverage = 0.0f;
    if (flags != 0u) {
        const float2 a = fma(float2(-0.5f), step, uv);
        const float2 b = fma(float2(0.5f), step, uv);
        const float4 lo = tex3.gather(smp1, a, int2(0), component::w) * 255.0f;
        const float4 hi = tex3.gather(smp1, b, int2(0), component::w) * 255.0f;
        const uint2 shifts = uint2(5, 6);
        const uint2 center = (uint2(toUnsigned(lo.y)) >> shifts) & 1u;
        const uint2 sides = ((uint2(toUnsigned(lo.x)) >> shifts) & 1u)
                          + ((uint2(toUnsigned(lo.z)) >> shifts) & 1u)
                          + ((uint2(toUnsigned(hi.x)) >> shifts) & 1u)
                          + ((uint2(toUnsigned(hi.z)) >> shifts) & 1u);
        const uint2 corners = ((uint2(toUnsigned(lo.w)) >> shifts) & 1u)
                            + ((uint2(toUnsigned(hi.y)) >> shifts) & 1u);
        const uint2 votes = center * 4u + sides * 2u + corners;
        coverage = select(float2(0), float2(votes) * (1.0f / 14.0f),
                          (uint2(flags) & uint2(1, 2)) != 0);
    }
    tex5.write(float4(coverage.x, reject, reactive, coverage.y), pixel);
    tex6.write(float4(next), pixel);
