    // 720p HDR with subpixel jitter -> 1080p color, thin-feature mask and history.
    // Motion is current-to-previous in source pixels. The two HDR inputs can
    // have different exposure scales, so blend only after matching exposures.
    const uint2 pixel = group.xy * 8u + local.xy;
    const uint4 params = ranges[6];
    const float2 source = float2(tex1.get_width(), tex1.get_height());
    const float2 target = float2(tex15.get_width(), tex15.get_height());
    const float2 uv = (float2(pixel) + 0.5f) / target;
    const float2 phase = as_type<float2>(uint2(read32(b3, params, 64), read32(b3, params, 68)));
    const float2 jitter = select(float2(0), phase, abs(phase) <= 0.5f);
    const float2 sampleAt = uv * source - 0.5f - jitter;
    const int2 center = int2(floor(sampleAt + 0.5f));
    const int2 last = int2(source) - 1;
    const uint2 anchor = uint2(clamp(center, int2(0), last));
    const float gain = as_type<float>(read32(b1, ranges[2], 0));
    const float inverse = as_type<float>(read32(b1, ranges[2], 4));
    const float previous = as_type<float>(read32(b0, ranges[0], 0));
    const float scale = (gain > 0.0f && isfinite(gain)) ? gain : 1.0f;
    const float restore = (inverse > 0.0f && isfinite(inverse)) ? inverse : 1.0f / scale;
    const float exposure = fma(tex0.read(uint2(0)).r, as_type<float>(read32(b3, params, 180)),
                               as_type<float>(read32(b3, params, 184)));
    const float shoulder = fmax(0.0f, exposure);

    // Reconstruct from the actual jittered sample positions. A separable cubic
    // footprint, normalized at the edge, is bounded by the local HDR gamut.
    // The clipping moments use positive weights, independent of cubic lobes.
    const float2 f = sampleAt - float2(center);
    float2 weights[3];
    for (int i = 0; i < 3; ++i) {
        const float2 d = abs(f + float(1 - i));
        weights[i] = select(1.0f + d * d * (1.5f * d - 2.5f),
                            -0.5f * (d - 1.0f) * (d - 2.0f) * (d - 2.0f), d >= 1.0f);
    }
    float4 sum = 0.0f;
    float3 mean = 0.0f, second = 0.0f;
    float3 lo = INFINITY, hi = -INFINITY;
    float norm = 0.0f, mass = 0.0f;
    float nearest = tex2.read(anchor).r;
    uint2 foreground = anchor;
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            const uint2 p = uint2(clamp(center + int2(x, y) - 1, int2(0), last));
            const float depth = tex2.read(p).r;
            if (depth > nearest) {
                foreground = p;
                nearest = depth;
            }
            const float4 scene = clamp(tex1.read(p), 0.0f, 65504.0f) * scale;
            const float luma = dot(scene.rgb, float3(0.25f, 0.5f, 0.25f));
            const float3 c = float3(luma, 0.5f * (scene.r - scene.b), scene.g - luma)
                           / (1.0f + luma * shoulder);
            lo = fmin(lo, c);
            hi = fmax(hi, c);
            const float w = weights[x].x * weights[y].y;
            sum = fma(float4(c, scene.a), float4(w), sum);
            norm += w;
            const float2 delta = float2(x - 1, y - 1) - f;
            const float g = fast::exp2(-dot(delta, delta));
            mean = fma(c, float3(g), mean);
            second = fma(c * c, float3(g), second);
            mass += g;
        }
    }
    mean /= mass;
    const float3 sigma = sqrt(fmax(0.0f, second / mass - mean * mean));
    const float3 current = clamp(sum.rgb / norm, lo, hi);
    const float alpha = clamp(sum.a / norm, 0.0f, 65504.0f);

    // Dilate foreground motion across silhouettes, except for reactive surfaces
    // that explicitly request the center velocity. Reject invalid reprojections.
    const float4 masks = tex3.sample(smp0, uv, level(0));
    const float2 baseVelocity = tex4.read(anchor).xy;
    const float2 edgeVelocity = tex4.read(foreground).xy;
    const float maxOffset = abs(as_type<float>(read32(b3, params, 160)));
    const bool centerOnly = masks.a > 0.0f || length(edgeVelocity / source) > maxOffset;
    const float2 velocity = centerOnly ? baseVelocity : edgeVelocity;
    const float2 motion = any(abs(velocity) > 0.01f) ? velocity : float2(0);
    const float2 oldUV = uv + motion / source;
    const float confidence = saturate(tex5.read(anchor).r);
    const bool valid = all(isfinite(velocity)) && all(oldUV >= 0.0f) && all(oldUV <= 1.0f)
                    && previous > 0.0f && isfinite(previous) && confidence > 0.0f
                    && read32(b3, params, 100) == 0u;
    float3 resolved = current;
    float stability = 0.0f, detail = 0.0f;
    if (valid) {
        // Five bilinear samples form a cubic cross around the reprojected
        // location. Normalize after dropping the four corner lobes.
        const float2 at = oldUV * target - 0.5f;
        const float2 origin = floor(at);
        const float2 t = at - origin;
        const float2 left = -0.5f * t * (1.0f - t) * (1.0f - t);
        const float2 right = -0.5f * (1.0f - t) * t * t;
        const float2 middle = 1.0f - left - right;
        const float2 offset = t * (0.5f + t * (2.0f - 1.5f * t)) / middle;
        const float2 mid = (origin + 0.5f + offset) / target;
        const float2 first = (origin - 0.5f) / target;
        const float2 finalTap = (origin + 2.5f) / target;
        const float2 outerLo = left * middle.yx;
        const float2 outerHi = right * middle.yx;
        const float mainWeight = middle.x * middle.y;
        const float total = mainWeight + dot(outerLo + outerHi, float2(1));
        const float4 middleTap = tex6.sample(smp0, mid, level(0));
        float3 rgb = mainWeight * middleTap.rgb;
        rgb += outerLo.x * tex6.sample(smp0, float2(first.x, mid.y), level(0)).rgb;
        rgb += outerHi.x * tex6.sample(smp0, float2(finalTap.x, mid.y), level(0)).rgb;
        rgb += outerLo.y * tex6.sample(smp0, float2(mid.x, first.y), level(0)).rgb;
        rgb += outerHi.y * tex6.sample(smp0, float2(mid.x, finalTap.y), level(0)).rgb;
        rgb = clamp(rgb / total, 0.0f, 65504.0f) * previous;
        const float luma = dot(rgb, float3(0.25f, 0.5f, 0.25f));
        const float3 history = float3(luma, 0.5f * (rgb.r - rgb.b), rgb.g - luma)
                             / (1.0f + luma * shoulder);

        // Clip along one direction in the local YCoCg variance box, retaining
        // chroma through thin moving contours. Inconsistent motion, reactive
        // materials and depth rejection shorten history independently.
        const float divergence = saturate(length(edgeVelocity - baseVelocity) * 0.5f);
        const float reactive = fmax(masks.r, fmax(masks.g, masks.b));
        const float4 response = tex8.gather(smp0, uv, int2(0), component::x);
        const float localResponse = fmax(fmax(response.x, response.y), fmax(response.z, response.w));
        const float activity = fmax(divergence, fmax(reactive, saturate(10.0f * localResponse)));
        const float3 delta = history - mean;
        const bool special = (as_type<uint>(tex7.read(anchor).g) & 23u) == 16u;
        const float3 radius = sigma * mix(special ? 1.4f : 2.0f, 1.1f, activity) + 0.00001f;
        const float3 distance = abs(delta) / radius;
        const float ratio = fmax(distance.x, fmax(distance.y, distance.z));
        const float3 clipped = clamp(mean + delta / fmax(1.0f, ratio), lo, hi);
        const float contrast = (hi.x - lo.x) / (hi.x + lo.x + 0.0001f);
        const float oldDetail = tex9.sample(smp0, oldUV, level(0)).r;
        const float agreement = (1.0f - activity) * confidence;
        detail = mix(contrast, oldDetail, 0.75f) * agreement;
        stability = saturate(middleTap.a + 0.25f) * agreement;
        const float blend = mix(0.70f, 0.95f, stability) + 0.04f * detail;
        // Give more weight to samples that land near the reconstruction
        // center. Fractional history reads blur fine detail during motion.
        const float decay = 0.18f * saturate(length(motion) * 2.0f);
        const float phaseWeight = 2.2f * fast::exp2(-6.0f * dot(f, f));
        const float retention = clamp(1.0f - (1.0f - blend + decay) * phaseWeight, 0.0f, 0.99f);
        const float weight = retention * confidence * (1.0f - 0.7f * activity);
        resolved = mix(current, clipped, weight);
    }
    const float3 rgb = float3(resolved.x + resolved.y - resolved.z,
                              resolved.x + resolved.z, resolved.x - resolved.y - resolved.z);
    const float3 color = clamp(rgb * (restore / fmax(1e-6f, 1.0f - resolved.x * shoulder)),
                               0.0f, 65504.0f);
    tex15.write(float4(color, alpha), pixel);
    if (read32(b3, params, 164) != 0u) {
        tex16.write(float4(detail), pixel);
    }
    tex18.write(float4(color, stability), pixel);
