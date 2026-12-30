    // One Jacobi step on a volume with a one-voxel border. The two RG
    // textures alternate roles each dispatch. NaNs mark solid cells.
    const uint3 p = group * 4u + local + 1u;
    const float2 cell = tex0.read(p).xy;
    if (isnan(cell.x)) return;

    // Reflect pressure at obstacles. The six neighbors retain the guest's
    // order so that rounding remains stable over consecutive iterations.
    const uint3 dx = uint3(1, 0, 0);
    const uint3 dy = uint3(0, 1, 0);
    const uint3 dz = uint3(0, 0, 1);
    const float3 plus = float3(tex0.read(p + dx).x, tex0.read(p + dy).x, tex0.read(p + dz).x);
    const float3 minus = float3(tex0.read(p - dx).x, tex0.read(p - dy).x, tex0.read(p - dz).x);
    const float3 high = select(plus, float3(cell.x), isnan(plus));
    const float3 low = select(minus, float3(cell.x), isnan(minus));
    float sum = high.x + low.x;
    sum += high.y;
    sum += low.y;
    sum += high.z;
    sum += low.z;

    const float spacing = as_type<float>(read32(b0, ranges[0], 168));
    const float residual = fma(-(spacing * spacing), cell.y, sum);
    const float pressure = residual == 0.0f ? 0.0f : residual * (1.0f / 6.0f);
    const float divergence = tex1.read(p).y;
    tex1.write(float4(pressure, divergence, pressure, pressure), p);
