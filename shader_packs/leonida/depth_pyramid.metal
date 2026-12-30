    // tex0 describes the guest view, tex1 supplies the depth samples. The
    // resolved Metal texture may include extra rows or a different mip base.
    uint4 view = imageWords[0];
    uint mip = (view.w >> 12) & 15u;
    uint width = ((view.y >> 30) | (view.z << 2)) & 65535u;
    uint height = (view.z >> 14) & 65535u;
    float2 inverse = 1.f / float2((uint2(width, height) + 1u) >> mip);
    uint2 pixel = group.xy * 8 + local.xy;
    float2 center = float2(pixel) + .5f;
    float2 uv = fma(center, inverse, center * inverse);
    float2 size = float2(tex1.get_width(), tex1.get_height());

    // Each gather covers one quadrant of a 4×4 block. Keep normalized
    // coordinate offsets so the sampler owns clamping and border behavior.
    float minima[4];
    float upper = -0x1.fffffep127f;
    for (uint quadrant = 0; quadrant < 4; ++quadrant) {
        uint2 corner = uint2(quadrant & 1u, quadrant >> 1);
        float2 offset = float2(corner) * 2.f - 1.f;
        float4 depths = tex1.gather(smp0, uv + offset / size, int2(0), component::x);
        float minimum = fmin(fmin(fmin(depths.x, depths.y), depths.z), depths.w);
        float maximum = fmax(fmax(fmax(depths.x, depths.y), depths.z), depths.w);
        tex2.write(float4(minimum), pixel * 2u + corner);
        minima[quadrant] = minimum;
        upper = fmax(maximum, upper);
    }
    float top = fmin(fmin(minima[1], minima[0]), 0x1.fffffep127f);
    float lower = fmin(fmin(minima[3], minima[2]), top);
    tex3.write(float4(lower), pixel);

    // Within each 8-wide row a 2×2 block always belongs to one SIMD group.
    // Every lane participates in shuffles before the even/even lane commits.
    float2 span(lower, upper);
    float2 right = simd_shuffle_xor(span, 1);
    float2 below = simd_shuffle_xor(span, 8);
    float2 diagonal = simd_shuffle_xor(span, 9);
    if ((tid & 9u) == 0) {
        float nearValue = fmin(fmin(fmin(lower, right.x), below.x), diagonal.x);
        float farValue = fmax(fmax(fmax(upper, right.y), below.y), diagonal.y);
        tex4.write(float4(nearValue, farValue, nearValue, nearValue), pixel >> 1);
        tex5.write(float4(nearValue), pixel >> 1);
    }
