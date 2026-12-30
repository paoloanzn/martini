    // Upsample reversed Z conservatively. Gather preserves the guest sampler's
    // addressing at frame edges and selects the nearest of four depths.
    const uint2 pixel = group.xy * 8u + local.xy;
    const uint2 size = uint2(read32(b0, ranges[0], 0), read32(b0, ranges[0], 4));
    if (any(pixel >= size) || any(pixel >= uint2(tex1.get_width(), tex1.get_height()))) return;
    const float2 uv = (float2(pixel) + 0.5f) * (1.0f / float2(size));
    const float4 samples = tex0.gather(smp0, uv, int2(0), component::x);
    const float depth = fmax(fmax(fmax(samples.x, samples.y), samples.z), samples.w);
    tex1.write(float4(depth), pixel);
