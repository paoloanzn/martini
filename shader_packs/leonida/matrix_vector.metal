    // Each 4 × 64 group contracts up to 256 input rows into sixteen
    // columns. Matrix and vector views use four half values per element.
    struct Tile {
        static half4 read(device const uchar* p, uint4 range, uint index) {
            uint4 values = fetch(p, range, ulong(index) * range.z);
            return as_type<half4>(ushort4(formatHalfWords(values, range.w >> 16)));
        }
        static half4 add(half4 a, half4 b) {
            return half4(float4(a) + float4(b));
        }
    };
    uint dest = read32(b0, ranges[0], 0) * 8;
    uint source = read32(b0, ranges[0], 4) * 8;
    uint matrix = read32(b0, ranges[0], 8) * 8;
    uint enabled = read32(b0, ranges[0], 16);
    uint rows = read32(b0, ranges[0], 20);
    uint columns = read32(b0, ranges[0], 24);
    uint page = read32(b0, ranges[0], 28);
    uint column = 16 * group.x + 4 * local.x;
    uint row = 256 * page + 4 * local.y;
    bool live = column < columns && row < rows;
    half4 partial = half4(0);
    if (live) {
        half4 weights = enabled ? Tile::read(b2, ranges[4], (source + row) >> 2) : half4(0);
        half4 values[4];
        for (uint i = 0; i < 4; ++i) {
            uint address = matrix + (row + i) * columns + column;
            if (row + i < rows) {
                values[i] = Tile::read(b1, ranges[2], address >> 2);
            } else {
                values[i] = half4(0);
                weights[i] = 0;
            }
        }
        // Round the odd products before the even FMA. Fusing across
        // either half-precision conversion changes the result.
        half4 odd1 = half4(float(weights.y) * float4(values[1]));
        half4 odd3 = half4(float(weights.w) * float4(values[3]));
        half4 pair0 = half4(fma(float(weights.x), float4(values[0]), float4(odd1)));
        half4 pair1 = half4(fma(float(weights.z), float4(values[2]), float4(odd3)));
        partial = Tile::add(pair0, pair1);
    }

    // One SIMD group owns the last 32 partial vectors in the reduction.
    // The first three stages span SIMD groups. Keep the guest's reduction
    // order, including rounding at each stage and zero-filled tail rows.
    threadgroup half4 products[256];
    products[tid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid >= 32) return;
    half4 sums[4];
    for (uint i = 0; i < 4; ++i) {
        uint at = tid + 32 * i;
        sums[i] = Tile::add(products[at], products[at + 128]);
    }
    half4 total = Tile::add(Tile::add(sums[0], sums[2]), Tile::add(sums[1], sums[3]));
    for (ushort delta = 16; delta >= 4; delta >>= 1) {
        total = Tile::add(total, simd_shuffle_xor(total, delta));
    }
    if (!local.y && live) {
        uint target = (dest + column) >> 2;
        half4 prior = page ? Tile::read(b3, ranges[6], target) : half4(0);
        uint4 words = uint4(as_type<ushort4>(Tile::add(prior, total)));
        storeFormat(b3, ranges[6], ulong(target) * ranges[6].z, words, true);
    }
