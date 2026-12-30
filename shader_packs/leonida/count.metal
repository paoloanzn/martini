    // One 1024 × 1 × 1 group classifies a contiguous run of 16 × 16 screen tiles.
    // b0 holds pixel bounds, b1 the tile layout, b2 the typed classification
    // words and b3 the per-group counts. Each view uses the even ranges entry.
    uint flags = read32(b1, ranges[2], 0);
    uint tiles = read32(b1, ranges[2], 4);
    uint columns = read32(b1, ranges[2], 8);
    uint tile = (group.x << 10) + local.x;

    // Keep the guest's reciprocal estimate and two quotient corrections. The
    // intermediate integer operations (including the pixel shifts) wrap at 32 bits.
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
    bool live = tile < tiles && as_type<float>(read32(b0, ranges[0], 68)) > float(column << 4)
                            && as_type<float>(read32(b0, ranges[0], 72)) > float(row << 4);
    uint index = tiles * 2u + tile;
    uint word = live ? fetch(b2, ranges[4], ulong(index) * ranges[4].z).x : 0u;

    // A tile contributes at most once to each of two disjoint sets of bins.
    bool special = !(word & 512u) && ((word & 16u) || (flags & 256u));
    bool coarse = word & 1024u;
    uint primary = (word & 2u) ? (special ? (coarse ? 5u : 2u) : (coarse ? 4u : 0u))
                               : (coarse ? 6u : (special ? 3u : 1u));
    primary += (word & 2048u) ? 9u : 0u;
    uint secondary = 18u + ((word >> 6) & 1u) + ((word >> 12) & 2u);

    // Five 6-bit counts fit a single sum without carries across 32 SIMD lanes.
    // Every SIMD group publishes all five words, including empty groups.
    threadgroup uint counts[5][32];
    threadgroup uint writeCounts;
    if (tid == 0) {
        writeCounts = uint(live);
    }
    uint first = (word & 1u) ? 1u << (6u * (primary % 5u)) : 0u;
    uint second = (word & 1u) && (word & 8196u) ? 1u << (6u * (secondary % 5u)) : 0u;
    for (uint page = 0; page < 5; ++page) {
        uint contribution = primary / 5u == page ? first : 0u;
        contribution |= secondary / 5u == page ? second : 0u;
        uint packed = simd_sum(contribution);
        if ((tid & 31u) == 0u) {
            counts[page][tid >> 5] = packed;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Only a live tile zero commits the guest's histogram. A clipped group
    // must leave its destination untouched, including any padding in the view.
    if (tid < 25 && writeCounts) {
        uint binCount = 0;
        for (uint i = 0; i < 32; ++i) {
            binCount += (counts[tid / 5u][i] >> (6u * (tid % 5u))) & 63u;
        }
        write32(b3, ranges[6], ulong(group.x) * ranges[6].z + 4u * tid, binCount);
    }
