    // One lane per voxel. A 4x4x4 group has no shared data. Texture 0 supplies
    // the lower layer and texture 1 supplies the upper layer. Texture 2 maps
    // coverage and height to density, with a separate curve for each channel.
    const uint3 voxel = group * 4u + local;
    if (any(voxel >= uint3(tex3.get_width(), tex3.get_height(), tex3.get_depth()))) return;
    const uint4 constants = ranges[0];
    const uint3 extent = uint3(read32(b0, constants, 2276), read32(b0, constants, 2280),
                               read32(b0, constants, 2284));
    const float3 step = 1.0f / float3(extent);
    const float3 center = (float3(voxel) + 0.5f) * step;
    const float2 shear = as_type<float2>(uint2(read32(b0, constants, 2840),
                                               read32(b0, constants, 2844)));
    const float2 uv = fma(shear, float2(center.z), center.xy);
    const bool lower = center.z < 0.5f;
    const float mapLod = float(imageWords[viewCount].x) / 256.0f;
    const float upperLod = float(imageWords[viewCount + 1].x) / 256.0f;
    const float curveLod = float(imageWords[viewCount + 2].x) / 256.0f;

    // A positive radius enables a five-tap box diagonal for that channel.
    // The alpha curve contributes to exactly one side of the height split.
    const float3 radius = as_type<float3>(uint3(read32(b0, constants, 3012),
                                                 read32(b0, constants, 3124),
                                                 read32(b0, constants, lower ? 3236 : 3348)));
    const bool3 blur = !(radius <= 0.0f);
    float3 density = 0.0f;
    for (uint tap = 0; tap < (any(blur) ? 5u : 1u); ++tap) {
        const float2 diagonal = float2(tap == 2 || tap == 3 ? -1.0f : 1.0f,
                                       tap >= 3 ? -1.0f : 1.0f);
        const bool3 take = tap == 0 ? bool3(true) : blur;
        float4 map = 0.0f;
        if (take.x) {
            const float2 pos = tap == 0 ? uv : fma(diagonal * radius.x, step.xy, uv);
            map = saturate(tex0.sample(smp0, pos, level(mapLod)));
            if (map.r > 0.0f || map.g > 0.0f) {
                const float red = tex2.sample(smp1, float2(map.r, center.z), level(curveLod)).r;
                const float green = tex2.sample(smp1, float2(map.g, center.z), level(curveLod)).g;
                density.x += fmax(red, green);
            }
        }
        if (take.y) {
            float blue = map.b;
            if (tap != 0 && radius.y != radius.x) {
                const float2 pos = fma(diagonal * radius.y, step.xy, uv);
                blue = saturate(tex0.sample(smp0, pos, level(mapLod)).b);
            }
            if (blue > 0.0f)
                density.y += tex2.sample(smp1, float2(blue, center.z), level(curveLod)).b;
        }
        if (take.z) {
            float mask = map.a;
            if (!lower) {
                const float2 pos = tap == 0 ? uv : fma(diagonal * radius.z, step.xy, uv);
                mask = saturate(tex1.sample(smp0, pos, level(upperLod)).r);
            } else if (tap != 0 && radius.z != radius.x) {
                const float2 pos = fma(diagonal * radius.z, step.xy, uv);
                mask = saturate(tex0.sample(smp0, pos, level(mapLod)).a);
            }
            if (mask > 0.0f)
                density.z += tex2.sample(smp1, float2(mask, center.z), level(curveLod)).a;
        }
    }
    density = select(density, density * 0.2f, blur);
    tex3.write(float4(density.xy, lower ? density.z : 0.0f, lower ? 0.0f : density.z), voxel);
