    // Reconstruct previous-frame depth from per-pixel motion. Suppress the
    // stationary region, invalid motion sentinel and large displacements.
    const uint2 pixel = group.xy * 8u + local.xy;
    const float2 motion = tex0.read(pixel).xy;
    if (!any(abs(motion) > 0.01f) || all(motion == -10000.0f)) return;

    const uint4 constants = ranges[0];
    const float2 scale = as_type<float2>(uint2(read32(b0, constants, 8),
                                              read32(b0, constants, 12)));
    const float2 delta = select(motion * scale, float2(0), (motion == 0) | (scale == 0));
    const float distance = precise::sqrt(fma(delta.x, delta.x, delta.y * delta.y));
    if (distance == 0.0f || distance > 0.2f) return;

    const float depth = tex1.read(pixel).r;
    if (read32(b0, constants, 16) != 0u) {
        if (all(pixel < uint2(tex2.get_width(), tex2.get_height())))
            tex2.write(float4(depth), pixel);
        return;
    }

    // Preserve the normalize/denormalize sequence for the bilinear threshold.
    // The integer UAV stores float bits so concurrent splats keep the nearest
    // depth under reversed Z. Unsigned addition wraps a negative base to zero
    // for the valid neighbors of a pixel just beyond the left or top edge.
    const float2 extent = as_type<float2>(uint2(read32(b0, constants, 0),
                                               read32(b0, constants, 4)));
    const float2 moved = motion + (float2(pixel) + 0.5f);
    const float2 uv = select(moved * scale, float2(0), (moved == 0) | (scale == 0));
    const float2 target = fma(extent, uv, float2(-0.5f));
    const float2 origin = floor(target);
    const uint2 base = uint2(toSigned(origin.x), toSigned(origin.y));
    const float2 fraction = min(target - origin, 0x1.fffffep-1f);
    for (uint tap = 0; tap < 4; ++tap) {
        const uint2 offset = uint2(tap & 1u, tap >> 1u);
        const float2 weight = select(1.0f - fraction, fraction, offset != 0);
        const uint2 p = base + offset;
        if (weight.x * weight.y > 0.1f && all(float2(p) < extent) &&
            all(p < uint2(tex3.get_width(), tex3.get_height()))) {
            tex3.atomic_fetch_max(p, uint4(as_type<uint>(depth), 0u, 0u, 0u));
        }
    }
