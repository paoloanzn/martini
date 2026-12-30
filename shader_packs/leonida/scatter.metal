    // 1024 × 1 × 1 threads, SIMD width 32. The layout is b0, the typed tile
    // table is b1, pixel bounds are in b2 and b3/b4 supply group/bin offsets.
    uint flags = read32(b0, ranges[0], 0);
    uint tiles = read32(b0, ranges[0], 4);
    uint columns = read32(b0, ranges[0], 8);
    uint tile = (group.x << 10) + local.x;

    // Match the count pass's reciprocal and two corrections, even for a
    // zero-padded layout buffer. Coordinate and tile index arithmetic wraps.
    uint inverse = columns ? toUnsigned(as_type<float>(0x4f7ffffeu) * (1.0f / float(columns))) : ~0u;
    inverse += mulhi(inverse, (0u - columns) * inverse);
    uint row = mulhi(tile, inverse);
    uint column = tile - row * columns;
    for (uint i = 0; i < 2; ++i) {
        if (column >= columns) {
            column -= columns;
            ++row;
        }
    }
    bool live = tile < tiles && as_type<float>(read32(b2, ranges[4], 68)) > float(column << 4)
                            && as_type<float>(read32(b2, ranges[4], 72)) > float(row << 4);
    uint index = tiles * 2u + tile;
    uint word = live ? fetch(b1, ranges[2], ulong(index) * ranges[2].z).x : 0u;

    // These are the same two disjoint bin families as in count.metal.
    bool special = !(word & 512u) && ((word & 16u) || (flags & 256u));
    bool coarse = word & 1024u;
    uint primary = (word & 2u) ? (special ? (coarse ? 5u : 2u) : (coarse ? 4u : 0u))
                               : (coarse ? 6u : (special ? 3u : 1u));
    primary += (word & 2048u) ? 9u : 0u;
    uint secondary = 18u + ((word >> 6) & 1u) + ((word >> 12) & 2u);
    uint bins = (1u << primary) | ((word & 8196u) ? 1u << secondary : 0u);
    if (!(word & 1u)) bins = 0u;

    // Compact in original tile order. Each SIMD group publishes a bitset
    // of lanes per bin, including zero masks for clipped groups. Only bins
    // 0 through 21 can be selected in the guest's 25-entry offset table.
    uint lane = tid & 31u;
    uint wave = tid >> 5;
    uint laneBit = 1u << lane;
    threadgroup uint masks[22][32];
    threadgroup uint starts[22][32];
    for (uint bin = 0; bin < 22; ++bin) {
        uint mask = simd_or((bins & (1u << bin)) ? laneBit : 0u);
        if (lane == bin) masks[bin][wave] = mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Transpose ownership. One SIMD group per bin now scans the 32 lane
    // masks to find the start of each contiguous output span.
    if (wave < 22) {
        uint base = read32(b4, ranges[8], ulong(wave) * ranges[8].z);
        uint offset = read32(b3, ranges[6], ulong(group.x) * ranges[6].z + 4u * wave);
        uint prior = simd_prefix_exclusive_sum(popcount(masks[wave][lane]));
        starts[wave][lane] = base + offset + prior;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Within a span only earlier lanes count. Emit at most two records.
    uint record = column | (row << 8) | (word << 16);
    while (bins) {
        uint bin = ctz(bins);
        uint rank = popcount(masks[bin][wave] & (laneBit - 1u));
        uint target = starts[bin][wave] + rank;
        storeFormat(b1, ranges[2], ulong(target) * ranges[2].z, uint4(record), false);
        bins &= bins - 1u;
    }
