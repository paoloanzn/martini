#include "../compiler/compiler.h"
#include "../compiler/floating.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cfenv>
#include <cstdio>
#include <limits>

// A diamond feeding a self-loop. The loop's old VGPR read must see the
// header phi; the backedge must see the subsequent write, not the phi.
static void checkSSA() {
    native::Coverage graph;
    graph.opcodes = {"v_mov_b32"};
    graph.inputs = {{256, 0}};
    graph.blocks.resize(4);
    auto &entry = graph.blocks[0], &left = graph.blocks[1], &right = graph.blocks[2],
         &header = graph.blocks[3];
    entry.successors = {1, 2};
    left.predecessors = right.predecessors = {0};
    left.successors = right.successors = {3};
    left.instructions = {{0, {{256, 0}}, {{256, 1}}}};
    header.predecessors = {2, 1, 3};
    header.successors = {3};
    header.joins = {{{256, 2}, {0, 1, 3}}};
    header.instructions = {{0, {{256, 2}}, {{256, 3}}}};
    assert(graph.validSSA());
    auto &incoming = header.joins[0].incoming;
    std::swap(incoming[0], incoming[1]);
    assert(!graph.validSSA());
    std::swap(incoming[0], incoming[1]);
    incoming[2] = 2;
    assert(!graph.validSSA());
    incoming[2] = 3;
    header.instructions[0].reads[0].value = 0;
    assert(!graph.validSSA());
    header.instructions[0].reads[0].value = 2;
    header.instructions[0].writes[0].value = incoming[2] = 1;
    assert(!graph.validSSA());
}

static void checkFloatExpression() {
    using native::floatExpression;
    const std::string args[]{"a", "b", "old", "extra"};
    auto one = std::span(args).first(1), two = std::span(args).first(2), three = std::span(args).first(3);
    const std::string missing[]{"a", ""};
    assert(!floatExpression("v_add_f32", missing, 0, 0, 0, false));
    assert(!floatExpression("v_cvt_u32_f32", {}, 0, 0, 0, false));
    assert(!floatExpression("v_cvt_i32_f32", two, 0, 0, 0, false));
    assert(!floatExpression("v_add_f32", one, 0, 0, 0, false));
    assert(!floatExpression("v_add_f32", three, 0, 0, 0, false));
    assert(!floatExpression("v_fmac_f32", two, 0, 0, 0, false));
    assert(!floatExpression("v_fma_f32", args, 0, 0, 0, false));
    assert(!floatExpression("v_add_f64", two, 0, 0, 0, false));
    assert(!floatExpression("v_mul_f32", two, 0, 0, 0, true));
    for (unsigned omod : {1u, 2u, 3u})
        assert(!floatExpression("v_mul_f32", two, 0, 0, omod, false));
    for (bool negate : {false, true}) {
        unsigned abs = !negate, neg = negate;
        assert(!floatExpression("v_add_f32", two, abs << 2, neg << 2, 0, false));
        assert(!floatExpression("v_fmac_f32", three, abs << 2, neg << 2, 0, false));
        for (auto op : {"v_fmaak_f32", "v_fmamk_f32"})
            assert(!floatExpression(op, three, abs, neg, 0, false));
        for (auto op : {"v_cvt_f32_i32", "v_cvt_f32_u32"})
            assert(!floatExpression(op, one, abs, neg, 0, false));
    }
    // abs then negate must restore -0, and FMAC must use the unmodified old destination.
    const std::string fmac[]{"0x80000000u", "b", "old"};
    assert(floatExpression("v_fmac_f32", fmac, 1, 1, 0, false) ==
           "as_type<uint>(fma(as_type<float>(((0x80000000u) & 0x7fffffffu) ^ 0x80000000u), "
           "as_type<float>((b)), as_type<float>((old))))");
    // The third min/max source is explicit and takes both ABS and NEG, unlike FMAC.
    for (auto op : {"v_min3_f32", "v_max3_f32"}) {
        assert(!floatExpression(op, two, 0, 0, 0, false));
        assert(!floatExpression(op, three, 8, 0, 0, false));
        assert(!floatExpression(op, three, 0, 0, 1, false));
        assert(!floatExpression(op, three, 0, 0, 0, true));
        auto expr = floatExpression(op, three, 5, 6, 0, false);
        assert(expr && expr->ends_with("(as_type<float>((a) & 0x7fffffffu), "
                                       "as_type<float>(((b)) ^ 0x80000000u), "
                                       "as_type<float>(((old) & 0x7fffffffu) ^ 0x80000000u))"));
    }
    auto less = floatExpression("v_cmp_lt_f32", two, 0, 0, 0, false);
    assert(less && less->contains("as_type<float>((a)) < as_type<float>((b))"));
    assert(!floatExpression("v_cmp_lt_f32", three, 0, 0, 0, false));
    assert(floatExpression("v_cvt_f32_i32", one, 0, 0, 0, false) == "as_type<uint>(float(as_type<int>(a)))");
    assert(floatExpression("v_cvt_u32_f32", one, 1, 0, 0, false) ==
           "uint(as_type<float>((a) & 0x7fffffffu))");
}

// Exercise address analysis on altered SSA operands without changing the container.
namespace native {
Kernel lowerFlow(const ShaderIR &, std::span<const uint32_t>);
}
static void checkRawFlow(std::span<const uint8_t> program) {
    native::Coverage ir;
    auto k = native::compile(program, {}, native::Reduction::Direct, &ir);
    native::FlowDispatch d{{1, 1, 1}, {32, 1, 1}, true};
    // Two full outputs and one guarded by x < 2. The final 20 bytes of each
    // last record are padding, not part of the three-dword store.
    std::array views{native::FlowView{1, 1004, false, 4}, native::FlowView{2, 1004, false},
                     native::FlowView{3, 44, false}};
    auto launch = [&] { return k.acceptsRawFlow(d, views); };
    assert(launch() && !k.acceptsFlow(d, views));
    // Reuse the real store graph to exercise the XYZ header independently of
    // unsupported title instructions. The raw proof only covers X lanes.
    auto &header = ir.operations.front();
    assert(header.offset == 1 && k.depth == 1);
    auto grid = d;
    grid.immutableInputs = grid.boundedAddresses = grid.exclusiveWrites = true;
    header.offset = 32;
    auto volume = native::lowerFlow(ir, {});
    assert(volume.depth == 32 && !volume.acceptsFlow(grid, views));
    grid.threads[2] = 32;
    assert(volume.acceptsFlow(grid, views) && !volume.acceptsRawFlow(grid, views));
    assert(std::ranges::all_of(volume.flow, [](auto &slot) { return !slot.laneStride; }));
    auto stale = k;
    stale.depth = 32;
    assert(!stale.acceptsRawFlow(grid, views));
    for (unsigned invalid : {0u, 33u, UINT32_MAX}) {
        header.offset = grid.threads[2] = stale.depth = invalid;
        assert(native::lowerFlow(ir, {}).route == native::Route::Fallback);
        assert(!stale.acceptsFlow(grid, views));
    }
    header.offset = 1;
    assert(!k.acceptsRawFlow(d, std::span(views).first(2)));
    for (auto &view : views) {
        --view.bytes;
        assert(!launch());
        ++view.bytes;
    }
    auto original = views[0];
    views[0] = {2, 1004, false, 1004};
    assert(launch()); // Adjacent suballocations, higher offset visited first.
    views[0].offset -= 4;
    assert(!launch());
    views[0] = original;
    auto shortView = views[2];
    views[2] = {1, 44, false, 1008};
    assert(launch());
    views[2].offset -= 4;
    assert(!launch());
    views[2] = shortView;
    for (auto invalid : {native::FlowView{0, 1004, false},
                         {2, 1004, false},
                         {1, 1004, false, 2},
                         {1, 1004, true},
                         {1, 1004, false, SIZE_MAX - 3}}) {
        views[0] = invalid;
        assert(!launch());
    }
    views[0] = original;
    d.verifiedDescriptors = false;
    assert(!launch());
    d.verifiedDescriptors = true;
    d.threads[0] = 16;
    assert(!launch());
    d.threads[0] = 32;
    d.groups[1] = 2;
    assert(!launch());
    d.groups[1] = 1;
    d.groups[0] = 2;
    assert(!launch()); // The second guard uses a phi: conservatively cover every lane.
    views[1].bytes = 2028;
    assert(launch());
    d.boundedAddresses = d.exclusiveWrites = d.immutableInputs = true;
    auto altered = [&] {
        auto candidate = native::lowerFlow(ir, {});
        assert(candidate.isFlow());
        return candidate.acceptsRawFlow(d, views);
    };
    auto &branch = ir.conditions.at(ir.blocks.at(4).branch);
    std::swap(branch.low, branch.high);
    assert(!altered()); // The short view is no longer on the x < 2 edge.
    std::swap(branch.low, branch.high);
    auto operation = [&](unsigned block, std::string_view name) -> native::Record & {
        auto it = std::ranges::find_if(
            ir.operations, [&](const native::Record &op) { return op.block == block && op.name == name; });
        assert(it != ir.operations.end());
        return *it;
    };
    auto &index = operation(0, "v_lshl_add_u32");
    index.src[1]--; // Group stride is now half the thread count.
    assert(!altered());
    index.src[1]++;
    auto &store = operation(3, "buffer_store_dwordx3");
    store.displacement = 24; // Crosses into the next lane's record.
    views[1].bytes = 1ull << 33;
    assert(!altered());
    store.displacement = 0;
    auto &shift = operation(3, "v_lshlrev_b32");
    shift.src[0] = shift.src[1]; // Unknown per-lane shift.
    assert(!altered());
    shift.src[0] = (1ull << 32) | 3; // Eight bytes cannot hold a twelve-byte store.
    assert(!altered());
    shift.src[0] = (1ull << 32) | 26;
    assert(altered());
    d.groups[0] = 3;
    assert(!altered()); // The third group wraps the byte address.
}

static void checkFlow(const native::Kernel &k) {
    using D = native::FlowDispatch;
    assert(k.depth == 1); // Existing linear and 2D fixtures.
    D dispatch{{1, 1, 1}, {k.threads, k.rows, k.depth}, true, true, true, true};
    std::vector<native::FlowView> views;
    for (auto &slot : k.flow)
        views.push_back({views.size() + 1, slot.minimumBytes, slot.typed});
    using T = native::FlowTexture;
    std::vector<T> textures;
    for (size_t i = 0; i < k.flowTextures.size(); ++i)
        textures.push_back({views.size() + i + 1, 64, 32, true, true});
    auto launch = [&] { return k.acceptsFlow(dispatch, views, textures); };
    assert(k.isFlow());
    const bool bounded = !k.flowLoop && k.flow.size() <= 7 && k.flowTextures.size() <= 8;
    assert(bounded == !k.boundedSource.empty());
    if (bounded) {
        assert(k.boundedSource.contains("constant uint *viewBytes [[buffer(7)]]") == !k.flow.empty());
        for (size_t i = 0; i < k.flow.size(); ++i)
            assert(k.boundedSource.contains("viewBytes[" + std::to_string(i) + "]"));
        for (size_t i = 0; i < k.flowTextures.size(); ++i) {
            auto tex = "tex" + std::to_string(i);
            assert(k.boundedSource.contains(tex + ".get_width()") &&
                   k.boundedSource.contains(tex + ".get_height()"));
        }
    }
    if (k.flowLoop || k.flowFP32 || !textures.empty() ||
        std::ranges::any_of(k.flow, [](auto &b) { return !b.write || b.typed; }))
        assert(!k.acceptsRawFlow(dispatch, views));
    if (k.flowLoop) {
        assert(!launch());
        dispatch.terminates = true;
    }
    if (k.flowFP32) {
        assert(!launch());
        dispatch.verifiedFP32 = true;
    } else {
        auto fpKernel = k;
        fpKernel.flowFP32 = true;
        assert(!fpKernel.acceptsFlow(dispatch, views, textures));
        auto verified = dispatch;
        verified.verifiedFP32 = true;
        assert(fpKernel.acceptsFlow(verified, views, textures));
    }
    assert(launch());
    assert(!k.accepts(k.threads * k.rows, SIZE_MAX, SIZE_MAX, SIZE_MAX, true));
    for (auto field :
         {&D::verifiedDescriptors, &D::immutableInputs, &D::boundedAddresses, &D::exclusiveWrites}) {
        dispatch.*field = false;
        assert(!launch());
        dispatch.*field = true;
    }
    for (auto &count : dispatch.groups) {
        count = 0;
        assert(!launch());
        count = 65536;
        assert(!launch());
        count = 65535;
        assert(launch());
        count = 1;
    }
    for (auto &count : dispatch.threads) {
        auto expected = count;
        for (auto invalid : {expected - 1, expected + 1}) {
            count = invalid;
            assert(!launch());
        }
        count = expected;
    }
    for (size_t i = 0; i < views.size(); ++i) {
        auto &view = views[i];
        --view.bytes;
        assert(!launch());
        view.bytes = k.flow[i].minimumBytes + 4;
        assert(launch());
        view.bytes = k.flow[i].minimumBytes;
        view.identityR32Uint = !k.flow[i].typed;
        assert(launch() == !k.flow[i].typed);
        view.identityR32Uint = k.flow[i].typed;
        for (size_t allocation = 0; allocation <= i; ++allocation) {
            view.allocation = allocation; // Zero or an alias of any earlier slot.
            assert(!launch());
        }
        view.allocation = i + 1;
    }
    for (auto &texture : textures) {
        auto valid = texture;
        for (auto dim : {&T::width, &T::height}) {
            for (unsigned size : {0u, 1u, 16384u, 16385u, UINT32_MAX}) {
                texture.*dim = size;
                assert(launch() == (size == 1 || size == 16384));
            }
            texture = valid;
        }
        for (auto field : {&T::identityR32Uint, &T::singleLevel2D}) {
            texture.*field = false;
            assert(!launch());
            texture = valid;
        }
        // IDs below this texture belong to all buffers and previously bound textures.
        for (uint64_t id = 0; id < valid.allocation; ++id) {
            texture.allocation = id;
            assert(!launch());
        }
        texture = valid;
    }
    assert(launch());
    if (!textures.empty()) {
        assert(!k.acceptsFlow(dispatch, views));
        assert(!k.acceptsFlow(dispatch, views, std::span(textures).first(textures.size() - 1)));
    }
    if (!views.empty())
        assert(!k.acceptsFlow(dispatch, std::span(views).first(views.size() - 1), textures));
    auto extra = views.size() + textures.size() + 1;
    textures.push_back({extra, 64, 32, true, true});
    assert(!launch());
    textures.pop_back();
    views.push_back({extra, 256, true});
    assert(!launch());
}

static void checkFlowFragment(const native::Kernel &k) {
    using R = native::FlowRaster;
    R raster{true, true, true, true, true, true, true, true, false, k.flowColors};
    std::vector<native::FlowView> views;
    for (auto &slot : k.flow)
        views.push_back({views.size() + 1, slot.minimumBytes, false});
    using S = native::FlowSample;
    std::vector<S> samples;
    for (size_t i = 0; i < k.flowTextures.size(); ++i)
        samples.push_back({3 + i, 64, 32, true, true, true}); // IDs 1 and 2 reserved for buffer checks.
    raster.samples = samples;
    auto accepts = [&] { return k.acceptsFragment(raster, views); };
    assert(accepts() == !k.flowFP32);
    raster.verifiedFP32 = true;
    assert(accepts());
    raster.verifiedFP32 = k.flowFP32;
    auto wrongRoute = k;
    wrongRoute.route = native::Route::Fragment;
    assert(!wrongRoute.acceptsFragment(raster, views));
    for (auto field : {&R::singleSample, &R::fullWrites, &R::noBlend, &R::noDepthStencil,
                       &R::noAlphaOverrides, &R::unobserved, &R::verifiedViews, &R::verifiedLink}) {
        raster.*field = false;
        assert(!accepts());
        raster.*field = true;
    }
    auto widths = k.flowColors;
    raster.colorWidths = widths;
    for (auto &width : widths) {
        auto original = width;
        width = original == 4 ? 2 : 4;
        assert(!accepts());
        width = original;
    }
    raster.colorWidths = std::span(widths).first(widths.size() - 1);
    assert(!accepts());
    widths.push_back(4);
    raster.colorWidths = widths;
    assert(!accepts());
    raster.colorWidths = k.flowColors;
    if (!views.empty()) {
        assert(!k.acceptsFragment(raster, {}));
        --views[0].bytes;
        assert(!accepts());
        ++views[0].bytes;
        views[0].allocation = 0;
        assert(!accepts());
        views[0].allocation = 1;
        // Split the CBV into two binding slots to isolate the allocation guard.
        auto pair = k;
        pair.flow.push_back(k.flow.front());
        pair.flow.back().binding.offset += 32;
        native::FlowView buffers[]{views[0], views[0]};
        assert(!pair.acceptsFragment(raster, buffers));
        buffers[1].allocation = 2;
        assert(pair.acceptsFragment(raster, buffers));
        pair.flow.back().write = true;
        assert(!pair.acceptsFragment(raster, buffers));
    }
    if (!samples.empty()) {
        raster.samples = {};
        assert(!accepts());
        raster.samples = std::span(samples).first(samples.size() - 1);
        assert(!accepts());
        raster.samples = samples;
        for (auto &sample : samples) {
            auto valid = sample;
            for (auto field : {&S::identityRGBA32Float, &S::singleLevel2D, &S::exactCenters}) {
                sample.*field = false;
                assert(!accepts());
                sample = valid;
            }
            for (auto dim : {&S::width, &S::height}) {
                for (unsigned size : {0u, 1u, 3u, 16383u, 16384u, 16385u, 32768u}) {
                    sample.*dim = size;
                    assert(accepts() == (size == 1 || size == 16384));
                }
                sample = valid;
            }
            sample.allocation = 0;
            assert(!accepts());
            for (auto &view : views) {
                sample.allocation = view.allocation;
                assert(!accepts());
            }
            if (&sample != &samples.front()) {
                sample.allocation = samples.front().allocation;
                assert(!accepts());
            }
            sample = valid;
        }
    }
    assert(accepts());
    samples.push_back({5, 64, 32, true, true, true});
    raster.samples = samples;
    assert(!accepts());
    samples.pop_back();
    raster.samples = samples;
    views.push_back({views.size() + 1, 16, false});
    assert(!accepts());
}

static void checkFlowVertex(const native::Kernel &k) {
    using F = native::FlowFetch;
    F fetch{.first = 2,
            .count = 3,
            .pureFloatFetch = true,
            .singleInstance = true,
            .nonIndexed = true,
            .immutable = true,
            .noCapture = true,
            .verifiedViews = true,
            .verifiedLink = true,
            .verifiedFP32 = true};
    for (size_t row = 0; row < k.flowInputs.size(); ++row) {
        if (!k.flowInputs[row])
            continue;
        fetch.offsets[row] = fetch.stride;
        fetch.widths[row] = std::popcount(k.flowInputs[row]);
        fetch.stride += 4 * fetch.widths[row];
    }
    fetch.stride += 4; // The last vertex must include the unused trailing word too.
    fetch.stream = {1, (fetch.first + fetch.count) * fetch.stride, false};
    std::array<native::FlowView, 2> views{
        {{2, k.flow[0].minimumBytes, false}, {3, k.flow[1].minimumBytes, false}}};
    auto accepts = [&] { return k.acceptsVertex(fetch, views); };
    assert(accepts());
    for (auto field : {&F::pureFloatFetch, &F::singleInstance, &F::nonIndexed, &F::immutable, &F::noCapture,
                       &F::verifiedViews, &F::verifiedLink, &F::verifiedFP32}) {
        auto invalid = fetch;
        invalid.*field = false;
        assert(!k.acceptsVertex(invalid, views));
    }
    auto variant = k;
    variant.route = native::Route::Vertex;
    assert(!variant.acceptsVertex(fetch, views));
    variant = k;
    variant.flow[1].write = true;
    assert(!variant.acceptsVertex(fetch, views));
    variant.flow[1].write = false;
    variant.flowFP32 = false;
    fetch.verifiedFP32 = false;
    assert(variant.acceptsVertex(fetch, views));
    fetch.verifiedFP32 = true;
    for (size_t row = 0; row < fetch.widths.size(); ++row) {
        auto width = fetch.widths[row];
        if (!width)
            continue;
        auto invalid = fetch;
        for (auto bad : {0u, width - 1, width + 1}) {
            invalid.widths[row] = bad;
            assert(!k.acceptsVertex(invalid, views));
        }
        invalid.widths[row] = width;
        invalid.offsets[row] = fetch.stride - 4 * width;
        assert(k.acceptsVertex(invalid, views));
        for (auto bad : {fetch.offsets[row] + 1, invalid.offsets[row] + 4, UINT32_MAX - 3}) {
            invalid.offsets[row] = bad;
            assert(!k.acceptsVertex(invalid, views));
        }
    }
    auto boundary = fetch;
    --boundary.stream.bytes;
    assert(!k.acceptsVertex(boundary, views));
    boundary.stream.bytes = SIZE_MAX;
    for (unsigned stride : {0u, fetch.stride - 1, 2048u, 2052u}) {
        boundary.stride = stride;
        assert(k.acceptsVertex(boundary, views) == (stride == 2048));
    }
    boundary.stride = fetch.stride;
    boundary.count = 0;
    assert(!k.acceptsVertex(boundary, views));
    boundary.count = UINT32_MAX - boundary.first;
    assert(k.acceptsVertex(boundary, views));
    ++boundary.count;
    assert(!k.acceptsVertex(boundary, views));
    fetch.stream.allocation = 0;
    assert(!accepts());
    fetch.stream.allocation = 1;
    for (auto &view : views) {
        auto valid = view;
        --view.bytes;
        assert(!accepts());
        view = valid;
        for (uint64_t id = 0; id < valid.allocation; ++id) {
            view.allocation = id; // Zero, the stream, or another read view.
            assert(!accepts());
        }
        view = valid;
    }
    assert(accepts());
    assert(!k.acceptsVertex(fetch, std::span(views).first(1)));
    native::FlowView extra[]{views[0], views[1], {4, 128, false}};
    assert(!k.acceptsVertex(fetch, extra));
}

static void checkMesh(const native::Kernel &k, bool cascade = false) {
    assert(k.route == native::Route::Mesh && !k.source.empty() && k.meshCascade == cascade);
    native::MeshDraw draw{1, 0, true, true, true, true, true, true, true};
    // One 16-byte meshlet after the 12-byte header. Triangle (0,1,2) precedes
    // three packed u16 vertex IDs; the last ID still requires a full dword.
    std::array<uint32_t, 10> geometry{1, 1, 0, 2, 0, 0, 0, (1u << 7) | (2u << 14), 1u << 16, 2};
    std::array<uint32_t, 38> vertices{};
    vertices[0] = (128u << 7) | (8u << 3); // Byte base 128, stride 8.
    vertices[28] = vertices[29] = vertices[30] = std::bit_cast<uint32_t>(1.f);
    vertices[35] = 2u << 16; // Z=2 becomes X in mode zero.
    vertices[36] = 1;        // Y=1.
    std::array<float, 16> object{};
    const unsigned projection = k.meshLinear ? 116 : 88;
    std::vector<float> view(projection + 16);
    std::vector<uint32_t> origin(k.meshLinear ? 56 : 0);
    for (unsigned j = 0; j < 16; j += 5)
        object[j] = view[projection + j] = 1.f;
    auto accepts = [&] { return k.meshThreads(draw, geometry, vertices, object, view, {}, origin); };
    if (cascade || k.meshLinear) {
        assert(!accepts()); // The shorter draw state does not exclude parameter consumers.
        draw.unobservedParameters = true;
        // Only ID 2 reaches the end of the view. Move each read one word past it.
        auto boundary = [&](unsigned slot, unsigned format, unsigned bytes) {
            constexpr unsigned stride = 20;
            unsigned base = sizeof(vertices) - 2 * stride - bytes;
            vertices[slot] = (base << 7) | (stride << 3) | format;
            assert(accepts() == 32);
            vertices[slot] += 4u << 7;
            assert(!accepts());
            vertices[slot] = 0;
        };
        boundary(3, 2, 8);
        boundary(3, 10, 4);
        if (cascade) {
            boundary(1, 6, 4);
            boundary(1, 14, 16);
        }
    }
    if (k.meshLinear) {
        vertices[1] = UINT32_MAX; // LinearDepth reads UV only, not the cascade's second attribute.
        assert(!k.meshThreads(draw, geometry, vertices, object, view));
        assert(!k.meshThreads(draw, geometry, vertices, object, view, {}, std::span(origin).first(55)));
        // Packed (-2,-1) is a NaN as float. Correct sign extension keeps both axes
        // within [1,3]; a one-cell error on either axis overflows projection.
        constexpr float largest = std::numeric_limits<float>::max();
        view[100] = -65.f;
        view[101] = -33.f;
        view[116] = view[121] = largest / 4;
        origin[55] = 0xfffffffeu;
        assert(accepts() == 32);
        origin[55] = 0xffffffffu;
        assert(!accepts());
        origin[55] = 0xfffefffeu;
        assert(!accepts());
        origin[55] = 0;
        view[116] = view[121] = 1.f;
        view[100] = view[101] = 0.f;
        // Finite inputs, but camera.z - origin.z overflows before projection.
        view[102] = largest;
        origin[54] = std::bit_cast<uint32_t>(-largest);
        assert(!accepts());
        origin[54] = 0;
        view[102] = 0.f;
    }
    assert(accepts() == 32);
    assert(!k.meshThreads(draw, std::span(geometry).first(9), vertices, object, view, {}, origin));
    assert(!k.meshThreads(draw, geometry, std::span(vertices).first(37), object, view, {}, origin));
    assert(!k.meshThreads(draw, geometry, vertices, std::span(object).first(15), view, {}, origin));
    assert(
        !k.meshThreads(draw, geometry, vertices, object, std::span(view).first(view.size() - 1), {}, origin));
    for (auto field :
         {&native::MeshDraw::directGrid, &native::MeshDraw::verifiedBindings, &native::MeshDraw::immutable,
          &native::MeshDraw::depthOnly, &native::MeshDraw::noFragment, &native::MeshDraw::matchingRaster,
          &native::MeshDraw::preciseMath}) {
        draw.*field = false;
        assert(!accepts());
        draw.*field = true;
    }
    draw.root = 1u << 28;
    assert(!accepts());
    std::array<uint32_t, 1> ids{0};
    native::MeshRemap mapping{k.meshConstantRoot + 2, 0, 32, true, ids};
    assert(k.meshThreads(draw, geometry, vertices, object, view, mapping, origin) ==
           (cascade || k.meshLinear ? 0u : 32u));
    draw.root = 0;
    geometry[7] |= 1u << 14; // Index 3 equals the vertex count.
    assert(!accepts());
    geometry[7] ^= 1u << 14;
    for (uint32_t offset : {0x20000001u, 0x40000001u}) {
        geometry[1] = offset; // Masked address bit 31 or wrapping dword-to-byte conversion.
        assert(!accepts());
    }
    geometry[1] = 1;
    for (uint32_t bits : {0x80000000u, 1u, 0x7f800000u, 0x7fc00000u}) {
        vertices[24] = bits;
        assert(!accepts());
    }
    vertices[24] = 0;
    object[5] = std::numeric_limits<float>::infinity();
    assert(!accepts());
    object[5] = 1.f;
    view[projection] = std::numeric_limits<float>::max(); // Finite inputs, overflowing clip X.
    assert(!accepts());
    view[projection] = 1.f;
    assert(accepts());
    draw.groups = 0;
    assert(!accepts());
    draw.groups = 2;
    assert(!accepts());
    // Keep every record valid so the dispatch limit is independent of N.
    constexpr unsigned n = 65536;
    std::vector<uint32_t> many(3 + 4 * n + 3);
    many[0] = n;
    many[1] = 1;
    for (unsigned i = 0; i < n; ++i)
        many[3 + 4 * i] = 2;
    std::copy_n(geometry.begin() + 7, 3, many.end() - 3);
    draw.groups = n - 1;
    assert(k.meshThreads(draw, many, vertices, object, view, {}, origin));
    // The reuse map must not hide an invalid vertex sharing the same bit in
    // another word, or skip a late primitive check after repeated geometry.
    many[4 + 4 * (n - 2)] = 3;
    many.back() |= 64u << 16;
    many.push_back(0);
    assert(!k.meshThreads(draw, many, vertices, object, view, {}, origin));
    many.back() = 3u << 7;
    many[4 + 4 * (n - 2)] = 3u << 16;
    assert(!k.meshThreads(draw, many, vertices, object, view, {}, origin));
    many[4 + 4 * (n - 2)] = 0;
    assert(k.meshThreads(draw, many, vertices, object, view, {}, origin));
    draw.groups = n;
    assert(!k.meshThreads(draw, many, vertices, object, view, {}, origin));
}

static void checkSelectedMesh(const native::Kernel &k) {
    assert(k.route == native::Route::Mesh && k.meshSelected && k.meshAffine);
    assert(k.meshVertexRoot == 11 && k.meshConstantRoot == 13);
    assert((k.meshlets == native::Binding{9, 96, 1} && k.meshObject == native::Binding{9, 64, 64} &&
            k.meshObjectIDs == native::Binding{9, 160, 4} && k.meshVisibility == native::Binding{9, 192, 4} &&
            k.meshView == native::Binding{9, 256, 416}));
    // Two instances of one triangle. Only the masked instance selects object 32.
    std::array<uint32_t, 10> geometry{1, 1, 0, 2, 0, 0, 0, (1u << 7) | (2u << 14), 1u << 16, 2};
    std::array<uint32_t, 38> vertices{};
    vertices[0] = (128u << 7) | (8u << 3);
    vertices[3] = UINT32_MAX; // No UV fetch.
    vertices[28] = vertices[29] = vertices[30] = std::bit_cast<uint32_t>(1.f);
    vertices[35] = 2u << 16;
    vertices[36] = 1;
    std::array<float, 104> view{};
    std::array<float, 33 * 16> object{};
    for (unsigned j : {0u, 5u, 10u})
        object[j] = object[32 * 16 + j] = view[88 + j] = 1.f;
    view[103] = 1.f;
    view[55] = std::bit_cast<float>(0xfffffffeu); // Signed cells (-2,-1), not a float.
    object[32 * 16 + 3] = -64.f;
    object[32 * 16 + 7] = -32.f;
    std::array<uint32_t, 2> objectIDs{0, 0xffff0020u}, visibility{0, 1};
    constexpr uint32_t root = 0x10000403u; // Descriptor byte 96, remap word 16.
    native::MeshDraw draw{2, root, true, true, true, true, true, true, true};
    std::array<uint32_t, 18> words{};
    words.fill(UINT32_MAX);
    words[16] = 0;
    words[17] = 1u << 16;
    native::MeshRemap remap{15, 96, 128, true, words};
    native::MeshSelection selection{objectIDs, visibility};
    auto launch = [&] {
        return k.meshThreads(draw, geometry, vertices, object, view, remap, {}, {}, selection);
    };
    assert(launch() == 32);
    assert(!k.meshThreads(draw, geometry, vertices, object, view, remap));
    for (unsigned bit = 27; bit < 32; ++bit) {
        draw.root = root ^ (1u << bit);
        assert(!launch());
    }
    draw.root = root;
    remap.heapRoot = 14;
    assert(!launch());
    remap.heapRoot = 15;
    remap.descriptorOffset = 64;
    assert(!launch());
    remap.descriptorOffset = 96;
    remap.identityR32Uint = false;
    assert(!launch());
    remap.identityR32Uint = true;
    remap.heapBytes = 127;
    assert(!launch());
    remap.heapBytes = 128;
    remap.words = std::span(words).first(17);
    assert(!launch());
    remap.words = words;
    for (uint32_t bad : {0x80000000u, 1u, 2u << 16}) { // Divide path, bad meshlet, bad instance.
        words[17] = bad;
        assert(!launch());
    }
    words[17] = 1u << 16;
    assert(launch() == 32);
    // The mask overrides position only after fetching the transform and vertex inputs.
    assert(!k.meshThreads(draw, geometry, vertices, object, view, remap, {}, {},
                          {objectIDs, std::span(visibility).first(1)}));
    assert(!k.meshThreads(draw, geometry, vertices, std::span(object).first(object.size() - 1), view, remap,
                          {}, {}, selection));
    visibility[0] = 1;
    assert(!k.meshThreads(draw, geometry, std::span(vertices).first(37), object, view, remap, {}, {},
                          selection));
    assert(!k.meshThreads(draw, geometry, vertices, object, std::span(view).first(103), remap, {}, {},
                          selection));
    visibility[0] = visibility[1] = 0;
    assert(launch() == 32);
    object[32 * 16] = std::numeric_limits<float>::max(); // X=2 overflows only for instance one.
    assert(!launch());
    // Above the vertex reuse threshold a checked ID still needs its new transform.
    draw.groups = 24576;
    std::vector<uint32_t> repeated(16 + draw.groups);
    remap.words = repeated;
    assert(launch() == 32);
    repeated.back() = 1u << 16;
    assert(!launch());
}

static void checkSkin(const native::Kernel &k) {
    assert(k.route == native::Route::Mesh && k.meshSkin && !k.meshAffine && !k.meshCascade && !k.meshLinear);
    assert(k.meshVertexRoot == 11 && !k.meshConstantRoot && k.meshIndirectSource.empty());
    native::MeshDraw draw{1, 0, true, true, true, true, true, true, true};
    // Remap to IDs 0, 1, 3. ID 2 deliberately has invalid weights.
    std::array<uint32_t, 10> geometry{1, 1, 0, 2, 0, 0, 0, (1u << 7) | (2u << 14), 1u << 16, 3};
    std::array<uint32_t, 60> vertices{};
    auto descriptor = [](unsigned word, unsigned stride) { return (word << 9) | (stride << 5); };
    vertices[0] = descriptor(32, 2);
    vertices[6] = descriptor(40, 1);
    vertices[8] = descriptor(44, 1) | 5; // UINT8x4.
    vertices[28] = vertices[29] = vertices[30] = std::bit_cast<uint32_t>(1.f);
    vertices[39] = 2u << 16; // ID 3: Z=2 becomes X in mode zero.
    vertices[40] = vertices[41] = vertices[43] = 255;
    vertices[44] = 0xffffff00u;
    vertices[45] = 0xffffff01u;
    vertices[47] = 0xffffff02u; // Inactive influences need no palette entries.
    std::array<float, 16> object{};
    std::array<float, 104> view{};
    for (unsigned j = 0; j < 16; j += 5)
        object[j] = view[88 + j] = 1.f;
    std::array<uint32_t, 13> base{};
    base[12] = 1;
    std::array<float, 48> palette{};
    for (unsigned bone : {1u, 2u, 3u})
        for (unsigned j : {0u, 5u, 10u})
            palette[12 * bone + j] = 1.f;
    native::SkinBindings skin{palette, base};
    auto launch = [&](size_t words) {
        return k.meshThreads(draw, geometry, std::span(vertices).first(words), object, view, {}, {}, skin);
    };
    assert(launch(48) == 32 && !launch(47));
    assert(!k.meshThreads(draw, geometry, vertices, object, view));
    draw.root = 1u << 28;
    assert(!launch(48));
    draw.root = 0;
    for (unsigned id : {0u, 1u, 3u}) {
        for (uint32_t bad : {0u, 254u, 0x1ffu, 0x100ffu, 0x10000ffu}) {
            vertices[40 + id] = bad;
            assert(!launch(48));
        }
        vertices[40 + id] = 255;
    }
    assert(
        !k.meshThreads(draw, geometry, vertices, object, view, {}, {}, {palette, std::span(base).first(12)}));
    assert(
        !k.meshThreads(draw, geometry, vertices, object, view, {}, {}, {std::span(palette).first(47), base}));
    vertices[44] = 1; // All indices nonzero: wrapping UINT32_MAX + index would look in bounds.
    for (uint32_t bad : {2u, 0x10000000u, UINT32_MAX}) {
        base[12] = bad;
        assert(!launch(48));
    }
    base[12] = 1;
    assert(launch(48) == 32);
    palette[36] = std::numeric_limits<float>::max(); // Finite coefficient, overflowing bone transform.
    assert(!launch(48));
    palette[36] = 1.f;
    object[3] = std::numeric_limits<float>::max(); // Projective W is not an implicit one.
    assert(!launch(48));
    object[3] = 0.f;
    // Move each stream to the tail independently, keeping the other two in bounds.
    vertices[6] = descriptor(48, 1);
    vertices[48] = vertices[49] = vertices[51] = 255;
    assert(launch(52) == 32 && !launch(51));
    vertices[6] = descriptor(40, 1);
    vertices[0] = descriptor(48, 2);
    assert(launch(56) == 32 && !launch(55));
    vertices[0] = descriptor(32, 2);
    // Raw indices need four complete words even with only influence zero active.
    vertices[8] = descriptor(44, 4);
    vertices[44] = 0;
    vertices[48] = 1;
    vertices[56] = 0xfffff002u; // Mask the first word to 12 bits, not eight.
    assert(launch(60) == 32 && !launch(59) && !launch(57));
    vertices[56] = 0x102;
    assert(!launch(60));
}

static void checkPackedSkin(const native::Kernel &k) {
    assert(k.route == native::Route::Mesh && k.meshPackedSkin && k.meshSkin && !k.meshSelected);
    assert(k.meshAffine && !k.source.empty() && k.meshIndirectSource.empty());
    // Two meshlets share a triangle but remap its last vertex to ID 2 or 3.
    constexpr uint32_t triangle = (1u << 7) | (2u << 14);
    std::vector<uint32_t> geometry{2, 1, 0, 2, 0, 0, 0, 2, 3, 0, 0, triangle, 1u << 16, 2, 1 | (3u << 16)};
    std::array<uint32_t, 48> vertices{};
    auto descriptor = [](unsigned word, unsigned stride) { return (word << 9) | (stride << 5); };
    vertices[0] = descriptor(32, 2);
    vertices[6] = descriptor(40, 1);
    vertices[8] = descriptor(44, 1) | 5;
    vertices[28] = vertices[29] = vertices[30] = std::bit_cast<uint32_t>(1.f);
    vertices[39] = 2u << 16; // ID 3: X=2 after permutation.
    std::fill_n(vertices.begin() + 40, 4, 255);
    std::fill_n(vertices.begin() + 44, 3, 0xffffff01u);
    vertices[47] = 0xffffff02u;

    // Instance zero falls back to bones 2 and 3. Hidden instance one overrides
    // the base, so only group three (instance 1, meshlet 1) reads bone 5.
    std::array<uint32_t, 2> ids{2, 0xffff0020u}, visibility{0, 1};
    std::array<uint32_t, 33> overrides{};
    overrides.fill(UINT32_MAX - 1);
    overrides[2] = UINT32_MAX;
    overrides[32] = 3;
    std::array<uint32_t, 13> base{};
    base[12] = 1;
    std::array<float, 6 * 12> palette{};
    std::array<float, 33 * 16> object{};
    unsigned projection = k.meshLinear ? 116 : 88;
    std::vector<float> view(projection + 16);
    std::vector<uint32_t> origin(k.meshLinear ? 56 : 0);
    for (unsigned j : {0u, 5u, 10u}) {
        object[2 * 16 + j] = object[32 * 16 + j] = view[projection + j] = 1.f;
        for (unsigned bone = 2; bone <= 5; ++bone)
            palette[12 * bone + j] = 1.f;
    }
    view.back() = 1.f;
    native::MeshDraw draw{4, 0, true, true, true, true, true, true, true};
    native::MeshSelection selection{ids, visibility};
    native::SkinBindings skin{palette, base, overrides, true};
    auto launch = [&] {
        return k.meshThreads(draw, geometry, vertices, object, view, {}, origin, skin, selection);
    };
    assert(!launch());
    draw.unobservedParameters = true;
    assert(launch() == 32);
    skin.exactReciprocal = false;
    assert(!launch());
    skin.exactReciprocal = true;
    for (unsigned bit = 29; bit < 32; ++bit) {
        draw.root = 1u << bit;
        assert(!launch());
    }
    draw.root = 1u << 28; // Not a remap request for this family.
    assert(launch() == 32);
    std::array<uint32_t, 4> words{};
    native::MeshRemap remap{k.meshConstantRoot + 2, 0, 32, true, words};
    assert(!k.meshThreads(draw, geometry, vertices, object, view, remap, origin, skin, selection));
    draw.root = 0;
    geometry[0] |= 1u << 17; // Only the low 17 bits count.
    assert(launch() == 32);
    geometry[0] = 0;
    assert(!launch());
    geometry[0] = 3;
    geometry.insert(geometry.begin() + 11, {2, 0, 0, 0}); // Valid third record, unsupported divisor.
    assert(!launch());
    geometry.erase(geometry.begin() + 11, geometry.begin() + 15);
    geometry[0] = 2;

    selection.objectIDs = std::span(ids).first(1);
    draw.groups = 2;
    assert(launch() == 32);
    draw.groups = 3;
    assert(!launch());
    selection.objectIDs = ids;
    skin.palette = std::span(palette).first(palette.size() - 1);
    assert(launch() == 32);
    draw.groups = 4;
    assert(!launch());
    skin.palette = palette;
    assert(launch() == 32);
    selection.visibility = std::span(visibility).first(1);
    assert(!launch());
    selection.visibility = visibility;
    skin.overrides = std::span(overrides).first(32);
    assert(!launch());
    skin.overrides = overrides;
    skin.base = std::span(base).first(12);
    assert(!launch());
    skin.base = base;
    assert(!k.meshThreads(draw, geometry, vertices, std::span(object).first(object.size() - 1), view, {},
                          origin, skin, selection));
    base[12] = UINT32_MAX; // A wrapped addition would select bones 0 and 1.
    assert(!launch());
    overrides[2] = 1; // A real override must not use the invalid fallback.
    assert(launch() == 32);
    base[12] = 1;
    overrides[2] = UINT32_MAX;
    overrides[32] = 4;
    assert(!launch());
    overrides[32] = 3;
    palette[5 * 12] = std::numeric_limits<float>::max(); // Overflow only on the hidden instance.
    assert(!launch());
    palette[5 * 12] = 1.f;
    object[32 * 16] = std::numeric_limits<float>::max();
    assert(!launch());
    object[32 * 16] = 1.f;
    for (uint32_t bad : {0u, 254u, 0x1ffu, 0x10000ffu}) {
        vertices[43] = bad;
        assert(!launch());
    }
    vertices[43] = 255;
    if (k.meshLinear)
        assert(!k.meshThreads(draw, geometry, vertices, object, view, {}, std::span(origin).first(55), skin,
                              selection));
    vertices[3] = descriptor(44, 1) | 2; // Float2 UV overruns by one word for ID 3.
    assert(launch() == (k.meshLinear || k.meshCascade ? 0u : 32u));
    vertices[3] = 0;
    vertices[1] = descriptor(42, 1) | 14; // Only cascade fetches raw color.
    assert(launch() == (k.meshCascade ? 0u : 32u));
    vertices[1] = 0;
    assert(launch() == 32);
    // Even above the vertex reuse threshold, a repeated ID needs its new palette.
    draw.groups = 24576;
    std::vector<uint32_t> repeated(draw.groups / 2, ids[0]);
    selection.objectIDs = repeated;
    palette[5 * 12] = std::numeric_limits<float>::max();
    assert(launch() == 32);
    repeated.back() = ids[1];
    assert(!launch());
}

static void checkEntityMask(const native::Kernel &vertex, const native::Kernel &wrongUV,
                            const native::Kernel &pixel, auto api, auto expected) {
    using D = native::EntityDraw;
    using B = native::EntityBindings;
    D draw{63, 35, 0, 3, true, true, true, true, true, true, true, true, true, true};
    // Use the last readable word of each view. ID 2 selects record 3 via the high halfword.
    uint32_t ids[6]{}, flags[28]{}, indices[28]{}, records[29]{}, dims[227]{};
    ids[5] = 2;
    flags[27] = 0xfffffffe;
    indices[27] = 0x0003ffff;
    records[24] = 0xabcd8123; // Only RG survives.
    records[25] = 0xff00ffff; // Only byte 6 gates the draw.
    records[28] = 0xfe7f3102;
    dims[225] = 17;
    dims[226] = 2;
    B views{ids,  flags, indices, records, dims, {{{64, 36}, {64, 36}, {64, 36}, {17, 2}, {17, 2}}},
            true, true,  true,    true};
    auto mask = [&] { return api(vertex, pixel, draw, views); };
    // Satisfy both contracts so only the fragment variant distinguishes the APIs.
    views.safeDepth = views.exactBA = true;
    assert(mask() == expected);
    assert(!api(vertex, vertex, draw, views));
    assert(!api(pixel, pixel, draw, views));
    if (pixel.entityDirect) {
        assert(!native::entityMask(vertex, pixel, draw, views));
        views.depthAllZero = false;
        for (unsigned i = 0; i < 3; ++i)
            views.extents[i] = {draw.width, draw.height}; // No whole-quad helpers.
        assert(api(wrongUV, pixel, draw, views) == expected);
        ids[5] = 1;
        indices[15] = 3u << 16;
        for (auto bits : {0u, 1u, 2u, 3u, UINT32_MAX}) {
            flags[27] = bits;
            records[25] = 0xff81ffff;
            const std::array<uint32_t, 8> params{0xfe7f3102, 0x8123, 17, 2, 1, bits, 0x81, 0};
            assert(native::directEntityMask(vertex, pixel, draw, views) == params);
        }
        ids[5] = 2;
        flags[27] = 0xfffffffe;
        records[25] = 0xff00ffff;
    } else {
        assert(!native::directEntityMask(vertex, pixel, draw, views));
        assert(!api(wrongUV, pixel, draw, views));
        views.safeDepth = views.exactBA = false;
    }
    assert(mask() == expected);
    for (auto field :
         {&D::nonIndexedTriangle, &D::noCull, &D::unobserved, &D::unitViewport, &D::singleSampleRGBA32RG32,
          &D::fullWrites, &D::noBlend, &D::noDepthStencil, &D::noAlphaOverrides, &D::preciseMath}) {
        auto invalid = draw;
        invalid.*field = false;
        assert(!api(vertex, pixel, invalid, views));
    }
    for (auto field : {&D::firstVertex, &D::vertexCount}) {
        auto invalid = draw;
        ++(invalid.*field);
        assert(!api(vertex, pixel, invalid, views));
    }
    for (auto field :
         {&B::verifiedViews, &B::immutable, &B::disjoint, &B::depthAllZero, &B::safeDepth, &B::exactBA}) {
        if (!(views.*field))
            continue;
        auto invalid = views;
        invalid.*field = false;
        assert(!api(vertex, pixel, draw, invalid));
    }
    for (auto field : {&B::ids, &B::flags, &B::indices, &B::records, &B::dimensions}) {
        auto invalid = views;
        invalid.*field = (views.*field).first((views.*field).size() - 1);
        assert(!api(vertex, pixel, draw, invalid));
    }
    for (unsigned i = 0; i < views.extents.size(); ++i)
        for (auto &extent : views.extents[i]) {
            --extent; // Each view starts at its minimum legal extent.
            assert(!mask());
            ++extent;
        }
    if (!pixel.entityDirect) {
        for (auto bits : {0u, 1u, 3u}) {
            flags[27] = bits;
            assert(!mask());
        }
        flags[27] = 2;
        records[25] |= 1u << 16;
        assert(!mask());
        records[25] = 0;
    }
    indices[27] = 4u << 16;
    assert(!mask());
    indices[27] = 3u << 16;
    for (auto id : {3u, 0x10000002u, UINT32_MAX}) { // A wrapped byte offset could select ID 2 again.
        ids[5] = id;
        assert(!mask());
    }
    ids[5] = 2;
    views.extents[0] = views.extents[1] = views.extents[2] = {64, 36};
    draw.width = 64;
    draw.height = 36;
    assert(mask() == expected); // Even extents need no padding.
    views.extents.fill({16384, 16384});
    assert(mask() == expected);
    for (auto *dim : {&draw.width, &draw.height, &dims[225], &dims[226]}) {
        auto original = *dim;
        for (auto value : {0u, 1u, 16384u, 16385u, UINT32_MAX}) {
            *dim = value;
            auto result = mask();
            assert(result.has_value() == (value == 1 || value == 16384));
            if (result)
                assert((*result)[2] == dims[225] && (*result)[3] == dims[226]);
        }
        *dim = original;
    }
}

// Read-only corpus checks. The GPU validation drivers separately pin their inputs.
int main(int argc, char **argv) {
    assert(argc == 2);
    checkSSA();
    checkFloatExpression();
    using native::Route;
    auto load = [&](std::string prefix) {
        for (auto &entry :
             std::filesystem::directory_iterator(std::filesystem::path(argv[1]) / prefix.substr(0, 2)))
            if (entry.path().stem().string().starts_with(prefix))
                return native::read(entry.path());
        throw std::runtime_error("missing fixture " + prefix);
    };
    native::Coverage meshIR;
    auto mesh = native::compile(load("612afa899000"), {}, native::Reduction::Direct, &meshIR);
    assert(mesh.route == Route::MeshFallback && mesh.source.empty());
    assert(meshIR.counts.at("wave") == 64 && meshIR.counts.at("vgprs") == 190);
    assert(meshIR.counts.at("resources") == 29 && meshIR.blocks.size() == 81 && meshIR.validSSA());
    assert(meshIR.counts.at("mesh.guarded_param") == 7 && meshIR.counts.at("mesh.alloc_requests") == 1);
    auto shadow = load("b7d2c028a293");
    assert(native::compile(shadow, {}).route == Route::MeshFallback);
    assert(native::compile(shadow, {}, native::Reduction::Direct, &meshIR).route == Route::MeshFallback);
    assert(meshIR.validSSA() && meshIR.blocks.size() == 15 && meshIR.counts.at("instructions") == 186);
    assert(meshIR.counts.at("mesh.guarded_position") == 2 && meshIR.counts.at("mesh.guarded_primitive") == 2);
    assert(meshIR.counts.at("mesh.max_vertices") == 128 && meshIR.counts.at("mesh.max_primitives") == 128);
    auto packedMesh = load("0d437e1790b1");
    checkMesh(native::compile(packedMesh, {}));
    auto directMesh = native::compile(packedMesh, {}, native::Reduction::Direct, &meshIR);
    assert(directMesh.route == Route::Mesh && directMesh.threads == 128 && meshIR.validSites() &&
           meshIR.validSSA());
    assert(directMesh.meshlets.offset == 64 && directMesh.meshObject.offset == 128 &&
           directMesh.meshView.offset == 160);
    assert(native::compile(packedMesh, {}, native::Reduction::SIMD).route == Route::MeshFallback);
    for (unsigned root : {10u, 11u}) {
        auto bytes = load(root == 10 ? "51ac2cddc9a9" : "6147414a47c7");
        auto affine = native::compile(bytes, {}, native::Reduction::Direct, &meshIR);
        assert(affine.meshAffine && affine.meshVertexRoot == root && affine.meshConstantRoot == root + 2);
        assert(meshIR.validSSA() && meshIR.validSites());
        assert(native::compile(bytes, {}).source == affine.source && affine.source != directMesh.source);
        checkMesh(affine);
    }
    struct SkinCase {
        const char *prefix;
        unsigned geometry, palette, object, view;
    };
    constexpr SkinCase skinned[] = {
        {"614c41c3a24d", 64, 128, 128, 160}, {"66db8bf803d8", 64, 160, 128, 160},
        {"573dc0116b4e", 32, 64, 64, 96},    {"3b63ab89737e", 64, 128, 96, 128},
        {"5ce6687ec381", 32, 160, 96, 128},  {"9b5022aa65ab", 32, 128, 96, 128},
        {"b2fe774515ab", 32, 128, 64, 96},   {"061480ff6f58", 64, 128, 160, 192},
        {"977b53d5319a", 64, 160, 160, 192}, {"dbed09233fa9", 64, 64, 96, 128},
    };
    for (auto [prefix, geometry, palette, object, view] : skinned) {
        auto k = native::compile(load(prefix), {}, native::Reduction::Direct, &meshIR);
        assert(meshIR.validSSA() && meshIR.validSites() && meshIR.blocks.size() == 21);
        assert((
            k.meshlets == native::Binding{9, geometry, 1} &&
            k.meshPalette == native::Binding{8, palette, 48} && k.meshBoneBase == native::Binding{9, 0, 52} &&
            k.meshObject == native::Binding{9, object, 64} && k.meshView == native::Binding{9, view, 416}));
        checkSkin(k);
    }
    struct PackedSkinCase {
        const char *prefix;
        unsigned geometry, palette, object, overrides, ids, visibility, view, origin;
        bool cascade;
    };
    constexpr PackedSkinCase packedSkin[] = {
        {"9551fb365d56", 160, 64, 128, 224, 256, 288, 320, 0, false},
        {"50f057b61a59", 64, 160, 32, 96, 128, 160, 224, 256, false},
        {"03ffbde4886f", 96, 64, 64, 128, 160, 192, 224, 0, true},
    };
    for (auto [prefix, geometry, palette, object, overrides, ids, visibility, view, origin, cascade] :
         packedSkin) {
        auto bytes = load(prefix);
        auto k = native::compile(bytes, {}, native::Reduction::Direct, &meshIR);
        assert(meshIR.validSSA() && meshIR.validSites() &&
               meshIR.blocks.size() == (cascade  ? 35
                                        : origin ? 32
                                                 : 29));
        assert(k.meshCascade == cascade && k.meshLinear == (origin != 0));
        assert(k.meshVertexRoot == (cascade ? 10u : 11u) && k.meshConstantRoot == k.meshVertexRoot + 2);
        assert((k.meshlets == native::Binding{9, geometry, 1} &&
                k.meshPalette == native::Binding{8, palette, 48} &&
                k.meshBoneBase == native::Binding{9, 0, 52} &&
                k.meshObject == native::Binding{9, object, 64} &&
                k.meshOverrides == native::Binding{9, overrides, 4} &&
                k.meshObjectIDs == native::Binding{9, ids, 4} &&
                k.meshVisibility == native::Binding{9, visibility, 4} &&
                k.meshView == native::Binding{9, view, origin ? 528u : 416u}));
        if (origin)
            assert((k.meshOrigin == native::Binding{9, origin, 224}));
        checkPackedSkin(k);
        assert(native::compile(bytes, {}).meshPackedSkin);
    }
    auto selectedBytes = load("0385670703a4");
    checkSelectedMesh(native::compile(selectedBytes, {}, native::Reduction::Direct, &meshIR));
    assert(meshIR.validSSA() && meshIR.validSites() && meshIR.blocks.size() == 30);
    assert(native::compile(selectedBytes, {}).meshSelected);
    auto cascade = native::compile(load("32f670d4894b"), {}, native::Reduction::Direct, &meshIR);
    assert(cascade.meshAffine && cascade.meshIndirectSource.empty());
    assert(meshIR.validSSA() && meshIR.validSites());
    checkMesh(cascade, true);
    auto linearBytes = load("9e1ee0dd6f5c");
    auto linear = native::compile(linearBytes, {}, native::Reduction::Direct, &meshIR);
    assert(linear.meshLinear && linear.meshIndirectSource.empty() && meshIR.validSSA() &&
           meshIR.validSites());
    assert(linear.meshVertexRoot == 11 && linear.meshConstantRoot == 13);
    assert((linear.meshlets == native::Binding{9, 32, 1} && linear.meshObject == native::Binding{9, 64, 64} &&
            linear.meshView == native::Binding{9, 96, 528} &&
            linear.meshOrigin == native::Binding{9, 128, 224}));
    checkMesh(linear);
    assert(native::compile(linearBytes, {}).meshLinear);
    assert(native::compile(load("d7f0c4d4434b"), {}).route == Route::MeshFallback);
    auto pixel = load("612ac8dd504c");
    native::Coverage fragmentIR;
    auto fragment = native::compile(pixel, {}, native::Reduction::Direct, &fragmentIR);
    assert(fragment.route == Route::Fragment && !fragment.accepts(1, 0, 4));
    assert(fragmentIR.validSSA() && fragmentIR.validSites() && fragmentIR.counts.at("exp") == 1);
    assert(native::compile(pixel, {}, native::Reduction::SIMD).route == Route::PixelFallback);
    struct FlowPixel {
        const char *prefix;
        std::vector<unsigned> widths;
        bool fp32, row1, flat;
    };
    const FlowPixel flowPixels[] = {
        {"6f6ca857de10", {4, 2, 4}, false, false, false},
        {"fe52586276af", {4}, true, false, false},
        {"a54e88ef01b8", {4, 4}, false, true, false},
        {"1a567ae8e692", {4, 4, 4, 4}, false, true, true},
    };
    for (auto &[prefix, widths, fp32, row1, flat] : flowPixels) {
        auto bytes = load(prefix);
        native::Coverage ir;
        auto k = native::compile(bytes, {}, native::Reduction::Direct, &ir);
        assert(k.route == Route::FlowFragment && ir.validSSA() && ir.validSites() && ir.blocks.size() == 1);
        assert(!k.source.empty() && k.source == native::compile(bytes, {}).source);
        assert(k.flowColors == widths && k.flowFP32 == fp32 && !k.flowLoop && k.flowTextures.empty());
        std::array<unsigned, 32> inputs{};
        inputs[1] = row1 ? 15 : 0;
        assert(k.flowInputs == inputs && k.flowFlat == (flat ? 2u : 0u));
        auto color = std::ranges::find_if(ir.operations, [](const native::Record &r) {
            return std::string_view(r.name) == "s_buffer_load_dwordx4";
        });
        if (fp32) {
            assert(color != ir.operations.end() && color->width == 4 && color->displacement == 0);
            assert(k.flow.size() == 1 && k.source.contains("[[buffer(0)]]"));
            auto &cbv = k.flow.front();
            assert((cbv.binding == native::Binding{8, 32, 0} && !cbv.write && !cbv.typed &&
                    cbv.minimumBytes == 16));
        } else {
            assert(k.flow.empty());
        }
        // Follow each MRT channel back to its producer rather than relying on SSA numbering.
        auto producer = [&](uint64_t value) -> const native::Record & {
            auto it = std::ranges::find_if(
                ir.operations, [&](const native::Record &r) { return r.block == 0 && r.dst[0] == value; });
            assert(it != ir.operations.end());
            return *it;
        };
        unsigned target = 0;
        for (auto &out : ir.operations) {
            if (std::string_view(out.name) != "exp")
                continue;
            assert(out.table == target && out.width == widths.at(target));
            for (unsigned c = 0; c < out.width; ++c) {
                auto &src = producer(out.src[c]);
                std::string_view op = src.name;
                if (fp32) {
                    assert(src.src[0] == color->dst[c]);
                    if (c < 3)
                        assert(op == "v_mul_legacy_f32" && src.src[1] == color->dst[3]);
                    else
                        assert(op == "v_mov_b32");
                } else if (flat || (row1 && target == 0)) {
                    assert(op == (flat ? "v_interp_mov_f32" : "v_interp_p2_f32"));
                    assert(src.table == 1 && src.offset == c && src.stride == flat);
                } else {
                    assert(op == "v_mov_b32" && src.src[0] == (1ull << 32)); // Literal zero.
                }
            }
            ++target;
        }
        assert(target == widths.size());
        checkFlowFragment(k);
    }
    {
        auto bytes = load("914a3a6c07cf");
        native::Coverage ir;
        auto k = native::compile(bytes, {}, native::Reduction::Direct, &ir);
        assert(k.route == Route::FlowFragment && ir.validSSA() && ir.validSites() && ir.blocks.size() == 1);
        assert(std::string_view(ir.operations.front().name) == "pixel_flow");
        assert(k.flowFP32 && !k.flowLoop && !k.isFlow());
        assert((k.flowColors == std::vector<unsigned>{4, 4}));
        assert(!k.source.empty() && k.source == native::compile(bytes, {}).source);
        assert(k.flow.size() == 1 && k.flowTextures.size() == 2);
        auto &cbv = k.flow.front();
        assert((cbv.binding == native::Binding{9, 64, 0}));
        assert(!cbv.write && !cbv.typed && cbv.minimumBytes == 64);
        // Ten sample sites share two texture slots, numbered independently of the CBV.
        assert(ir.counts.at("image_sample_lz") == 10);
        std::array<unsigned, 2> taps{};
        size_t nextSlot = 0;
        for (auto &op : ir.operations) {
            if (std::string_view(op.name) != "image_sample_lz")
                continue;
            assert(op.table == 9 && (op.offset == 0 || op.offset == 32));
            if (++taps[op.offset / 32] == 1) {
                auto &slot = k.flowTextures.at(nextSlot++);
                assert((slot.binding == native::Binding{9, op.offset, op.stride}));
                assert(!slot.write && slot.typed && slot.minimumBytes == 0);
            }
        }
        assert(taps[0] == 5 && taps[1] == 5);
        assert(std::ranges::any_of(ir.operations, [](const native::Record &op) {
            return std::string_view(op.name) == "s_buffer_load_dwordx2" && op.table == 9 && op.offset == 64 &&
                   op.displacement == 56 && op.width == 2;
        }));
        checkFlowFragment(k);
    }
    struct FlowVertexCase {
        const char *prefix;
        std::array<unsigned, 32> inputs;
        native::Binding first, second;
        unsigned firstBytes, secondBytes, wide;
    };
    constexpr FlowVertexCase flowVertices[] = {
        {"042d5f1faac4", {7, 7, 3}, {8, 0, 64}, {8, 32, 0}, 64, 128, 16},
        {"599944494ad3", {7, 3}, {9, 160, 0}, {9, 224, 0}, 48, 72, 8},
    };
    for (auto &test : flowVertices) {
        auto bytes = load(test.prefix);
        native::Coverage ir;
        auto k = native::compile(bytes, {}, native::Reduction::Direct, &ir);
        assert(k.route == Route::FlowVertex && ir.validSSA() && ir.validSites() && ir.blocks.size() == 1);
        assert(k.flowFP32 && !k.flowLoop && k.flowTextures.empty() && k.flow.size() == 2);
        assert(k.source.contains("[[stage_in]]") && k.source.contains("[[attribute(") &&
               native::compile(bytes, {}).source == k.source);
        const std::array<unsigned, 32> outputs{0, 15, 15, 15};
        assert(k.flowInputs == test.inputs && k.flowOutputs == outputs);
        assert(k.flow[0].binding == test.first && k.flow[0].minimumBytes == test.firstBytes);
        assert(k.flow[1].binding == test.second && k.flow[1].minimumBytes == test.secondBytes);
        for (auto &slot : k.flow)
            assert(!slot.write && !slot.typed);
        // Wide scalar reads retain all results in the graph, not just Record::dst's first four.
        unsigned wide = 0, exports = 0;
        for (auto &op : ir.operations) {
            if (std::string_view(op.name) == "exp") {
                assert(op.width == 4 && op.table == (exports ? exports + 1 : 0));
                ++exports;
            } else if (op.width == test.wide) {
                auto &writes = ir.blocks.at(op.block).instructions.at(op.index).writes;
                assert(writes.size() == op.width);
                for (unsigned j = 0; j < 4; ++j)
                    assert(op.dst[j] == writes[j].value);
                ++wide;
            }
        }
        assert(exports == 4 && wide == 2);
        checkFlowVertex(k);
    }
    assert(native::compile(load("61efd85e554c"), {}).route == Route::VertexFallback);
    auto near = native::compile(load("506b9f66f2"), {});
    auto far = native::compile(load("666e629240"), {});
    assert(!near.fullscreenFar && far.fullscreenFar && near.source != far.source);
    native::FullscreenDraw draw{.vertexCount = 3,
                                .samples = 1,
                                .nonIndexedTriangle = true,
                                .noCull = true,
                                .noCapture = true,
                                .onlyR32Float = true,
                                .redOnly = true,
                                .noBlend = true,
                                .noDepthStencil = true};
    for (auto [prefix, type] : {std::pair{"0cb180e8e0a4", 38u}, {"a200eee5c17e", 2u}, {"167501e87c35", 0u}}) {
        auto tile = native::compile(load(prefix), {});
        assert(tile.route == Route::TileVertex && tile.tileType == type && !tile.source.empty());
        native::TileDraw tiles{.raster = draw,
                               .firstInstance = 0,
                               .instances = 1,
                               .verifiedBindings = true,
                               .preciseMath = true,
                               .exactReciprocals = true};
        tiles.raster.vertexCount = 6;
        auto bits = [](float x) { return std::bit_cast<uint32_t>(x); };
        std::array<uint32_t, 21> dims{};
        dims[17] = bits(64.f);
        dims[18] = bits(128.f);
        dims[19] = bits(1.f / 64);
        dims[20] = bits(1.f / 128);
        std::array<uint32_t, 3> divisor{0, 0, 6};
        const unsigned base = type * 2 * 4; // Two columns and four rows of 32-pixel tiles.
        std::vector<uint32_t> origins(base + 1);
        auto index = [&] { return native::tileVertexBase(tile, fragment, tiles, dims, divisor, origins); };
        assert(index() == base);
        assert(!native::tileVertexBase(tile, near, tiles, dims, divisor, origins));
        assert(!native::tileVertexBase(tile, fragment, tiles, std::span(dims).first(20), divisor, origins));
        assert(!native::tileVertexBase(tile, fragment, tiles, dims, std::span(divisor).first(2), origins));
        for (auto field : {&native::TileDraw::verifiedBindings, &native::TileDraw::preciseMath,
                           &native::TileDraw::exactReciprocals}) {
            tiles.*field = false;
            assert(!index());
            tiles.*field = true;
        }
        tiles.raster.firstVertex = 1;
        assert(!index());
        tiles.raster.firstVertex = 0;
        tiles.raster.vertexCount = 3;
        assert(!index());
        tiles.raster.vertexCount = 6;
        divisor[2] = 5;
        assert(!index());
        divisor[2] = 6;
        for (unsigned axis : {17u, 18u, 19u, 20u}) {
            auto saved = dims[axis];
            for (auto invalid : {0u, 1u, bits(-1.f), 0x7f800000u, 0x7fc00000u}) {
                dims[axis] = invalid;
                assert(!index());
            }
            dims[axis] = saved;
        }
        for (float width : {16.f, 63.5f, 96.f, 32768.f}) {
            dims[17] = bits(width);
            assert(!index());
        }
        dims[17] = bits(64.f);
        tiles.instances = 0;
        assert(!index());
        tiles.instances = 2;
        assert(!index()); // The first origin fits, the second is missing.
        origins.push_back(32u | (64u << 16));
        assert(index() == base);
        tiles.instances = UINT32_MAX;
        assert(!index());
        tiles.instances = 1;
        tiles.firstInstance = 1;
        assert(!index()); // Both origins fit, but the draw must start at instance zero.
        tiles.firstInstance = 0;
        dims[17] = bits(32.f);
        dims[18] = bits(16384.f);
        dims[19] = bits(1.f / 32);
        dims[20] = bits(1.f / 16384);
        origins.resize(type * 512 + 1);
        assert(index() == type * 512);
    }
    assert(native::canLinkFullscreen(near, fragment, draw) && native::canLinkFullscreen(far, fragment, draw));
    assert(!native::canLinkFullscreen(fragment, near, draw) && !native::canLinkFullscreen(near, near, draw));
    assert(!native::canLinkFullscreen(near, fragment, {}));
    for (auto field : {&native::FullscreenDraw::nonIndexedTriangle, &native::FullscreenDraw::noCull,
                       &native::FullscreenDraw::noCapture, &native::FullscreenDraw::onlyR32Float,
                       &native::FullscreenDraw::redOnly, &native::FullscreenDraw::noBlend,
                       &native::FullscreenDraw::noDepthStencil}) {
        auto invalid = draw;
        invalid.*field = false;
        assert(!native::canLinkFullscreen(near, fragment, invalid));
    }
    for (auto field : {&native::FullscreenDraw::firstVertex, &native::FullscreenDraw::vertexCount,
                       &native::FullscreenDraw::samples}) {
        auto invalid = draw;
        ++(invalid.*field);
        assert(!native::canLinkFullscreen(near, fragment, invalid));
    }
    native::ClearPass pass{.fullViewport = true,
                           .fullScissor = true,
                           .fullRenderArea = true,
                           .solidRasterization = true,
                           .unconditionalCoverage = true,
                           .onlyDraw = true,
                           .unobserved = true,
                           .exclusiveTarget = true,
                           .store = true,
                           .singleLayer = true,
                           .noAlphaToOne = true};
    assert(native::canClearFullscreen(near, fragment, draw, pass));
    assert(native::canClearFullscreen(near, native::compile(load("82ba4eb845"), {}), draw, pass));
    for (auto field :
         {&native::ClearPass::fullViewport, &native::ClearPass::fullScissor,
          &native::ClearPass::fullRenderArea, &native::ClearPass::solidRasterization,
          &native::ClearPass::unconditionalCoverage, &native::ClearPass::onlyDraw,
          &native::ClearPass::unobserved, &native::ClearPass::exclusiveTarget, &native::ClearPass::store,
          &native::ClearPass::singleLayer, &native::ClearPass::noAlphaToOne}) {
        auto invalid = pass;
        invalid.*field = false;
        assert(!native::canClearFullscreen(near, fragment, draw, invalid));
    }
    auto green = native::compile(load("6f78fe3351"), {});
    assert(green.colorWords == 4 && !native::canLinkFullscreen(near, green, draw));
    auto rgba = draw;
    rgba.onlyR32Float = rgba.redOnly = false;
    rgba.onlyRGBA32Float = rgba.rgbaWrites = true;
    assert(native::canLinkFullscreen(near, green, rgba) && !native::canLinkFullscreen(near, fragment, rgba));
    assert(native::canClearFullscreen(near, green, rgba, pass));
    for (auto prefix : {"a34f9860df76", "d6cb1d3aba5b", "3f4c3756a459", "6cbeb4763b08"}) {
        native::Coverage graph;
        auto cbv = native::compile(load(prefix), {}, native::Reduction::Direct, &graph);
        assert(cbv.route == Route::UniformFragment && graph.validSSA() && graph.validSites());
        assert(!native::canLinkFullscreen(near, cbv, rgba) &&
               !native::canClearFullscreen(near, cbv, rgba, pass));
        std::array<uint32_t, 4> color{0, 0x00800000, 0x7f7fffff, 0xbf800000};
        assert(native::canLinkUniform(near, cbv, rgba, color));
        auto cleared = native::uniformClear(near, cbv, rgba, pass, color);
        assert(cleared);
        for (size_t i = 0; i < 4; i++)
            assert((*cleared)[i] == std::bit_cast<float>(color[i]));
        auto partial = pass;
        partial.fullScissor = false;
        assert(!native::uniformClear(near, cbv, rgba, partial, color));
        assert(!native::canLinkUniform(near, cbv, draw, color));
        assert(!native::canLinkUniform(near, green, rgba, color));
        assert(!native::canLinkUniform(near, cbv, rgba, std::span(color).first(3)));
        for (auto bits : {1u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u}) {
            color[3] = bits;
            assert(!native::canLinkUniform(near, cbv, rgba, color));
            assert(!native::uniformClear(near, cbv, rgba, pass, color));
        }
    }
    // Glare reads a raw control word, not the first float4 or the end of the snapshot.
    constexpr const char *glare[] = {"691ab0d539b9", "1fce7acf22f4", "09232bae5a0a", "33752667e35c",
                                     "357225cb9dbd", "839fde69821e", "736a6cca2e05", "5760126ef26a"};
    for (unsigned i = 0; i < std::size(glare); ++i) {
        native::Coverage graph;
        auto k = native::compile(load(glare[i]), {}, native::Reduction::Direct, &graph);
        assert(k.route == Route::UniformFragment && k.glareZero && graph.validSSA() && graph.validSites());
        const unsigned offset = 1308 + 32 * i;
        assert((k.uniform == native::Binding{9, 64, offset + 4}));
        assert(!native::canLinkFullscreen(near, k, rgba) && !native::canClearFullscreen(near, k, rgba, pass));
        std::array<uint32_t, 400> params;
        params.fill(0x3f800000u);
        auto &control = params[offset / 4];
        control = 0;
        auto check = [&](std::span<const uint32_t> snapshot, bool expected) {
            assert(native::canLinkUniform(near, k, rgba, snapshot) == expected);
            auto color = native::uniformClear(near, k, rgba, pass, snapshot);
            assert(color.has_value() == expected);
            if (color)
                for (double channel : *color)
                    assert(std::bit_cast<uint64_t>(channel) == 0);
        };
        check(params, true);
        check(std::span(params).first(offset / 4 + 1), true);
        check(std::span(params).first(offset / 4), false);
        auto partial = pass;
        partial.fullScissor = false;
        assert(!native::uniformClear(near, k, rgba, partial, params));
        for (auto bits : {1u, 0x80000000u, 0x3f800000u}) {
            control = bits;
            check(params, false);
        }
    }
    {
        auto skip = native::compile(load("5a869132dd0e"), {});
        assert(skip.route == Route::PixelFallback && skip.parityReject);
        uint32_t params[8] = {0, 0, 0, 0, 0xbf800000, 0x3f7fffff, 0, 0};
        assert(skip.canSkipParity(params, true, true));
        assert(!skip.canSkipParity(params, false, true) && !skip.canSkipParity(params, true, false));
        assert(!skip.canSkipParity(std::span(params).first(7), true, true));
        for (auto bits : {0x3f800000u, 0xff800000u, 0x7fc00000u}) {
            params[7] = bits;
            assert(!skip.canSkipParity(params, true, true));
        }
        assert(!native::compile(load("0d2c2c0253c2"), {}).parityReject);
    }
    for (auto prefix : {"61839024e1b3", "59a1c8de5ac9"}) {
        native::Coverage graph;
        auto checker = native::compile(load(prefix), {}, native::Reduction::Direct, &graph);
        assert(checker.route == Route::Parity && graph.validSSA() && graph.validSites());
        assert(!native::canLinkFullscreen(near, checker, rgba));
        native::ParityDraw pair{64, 64, 0, 3, true, true, true, true, true, true, true, true, true};
        std::array<uint32_t, 8> params{0, 0, 0, 0, 0x3f800000, 0x3f7fffff, 0x40000000, 0xbf800000};
        assert(native::parityMask(near, checker, pair, params) == 5u);
        assert(!native::parityMask(near, checker, pair, std::span(params).first(7)));
        for (auto field : {&native::ParityDraw::matchingPixelCenters, &native::ParityDraw::fullWrites,
                           &native::ParityDraw::noAlphaToOne, &native::ParityDraw::singleSampleRGBA32Pair,
                           &native::ParityDraw::noBlend, &native::ParityDraw::noDepthStencil}) {
            auto invalid = pair;
            invalid.*field = false;
            assert(!native::parityMask(near, checker, invalid, params));
        }
        params[7] = 0x7fc00000;
        assert(!native::parityMask(near, checker, pair, params));
    }
    struct EntityCase {
        const char *prefix;
        unsigned id, flags;
        bool direct;
    };
    constexpr EntityCase entities[] = {
        {"0ccd13cc98a1", 32, 0, false},  {"9563f2de8e84", 64, 0, false}, {"8d7ed86ff01c", 64, 32, false},
        {"e8f42f94de0b", 96, 32, false}, {"0df87774f786", 32, 0, true},  {"59b452190d23", 32, 0, true},
        {"9bbb24f79f16", 64, 0, true},
    };
    assert(near.fullscreenUV && !far.fullscreenUV);
    for (auto [prefix, id, flags, direct] : entities) {
        native::Coverage graph;
        auto k = native::compile(load(prefix), {}, native::Reduction::Direct, &graph);
        assert(k.route == Route::EntityMask && graph.validSSA() && graph.validSites());
        assert(k.entityDirect == direct && !k.source.empty());
        assert((k.entityID == native::Binding{9, id, 68} && k.entityFlags == native::Binding{9, flags, 128}));
        assert(!native::canLinkFullscreen(near, k, rgba));
        if (direct)
            checkEntityMask(near, far, k, native::directEntityMask,
                            std::array<uint32_t, 8>{0xfe7f3102, 0x8123, 17, 2, 2, 0xfffffffe, 0, 0});
        else
            checkEntityMask(near, far, k, native::entityMask,
                            std::array<uint32_t, 4>{0xfe7f3102, 0x8123, 17, 2});
    }
    {
        auto producer = native::compile(load("61035531f438"), {});
        native::Coverage flow;
        auto material = native::compile(load("0d2f4e89f13d"), {}, native::Reduction::Direct, &flow);
        assert(producer.fullscreenUV2 && !producer.fullscreenUV && flow.validSites() && flow.validSSA());
        assert(material.route == Route::Material && material.materialCount == 2);
        native::MaterialDraw full{.width = 64,
                                  .height = 32,
                                  .vertexCount = 3,
                                  .textureHeapBytes = 128,
                                  .nonIndexedTriangle = true,
                                  .unitViewport = true,
                                  .noCull = true,
                                  .noCapture = true,
                                  .singleSampleRGBA32 = true,
                                  .fullWrites = true,
                                  .noBlend = true,
                                  .noDepthStencil = true,
                                  .noAlphaToOne = true,
                                  .verifiedPointViews = true,
                                  .immutable = true};
        std::array<uint32_t, 32> params{};
        params[8] = 2;
        params[24] = 3;
        native::MaterialSlot slots[] = {{2, 1, 2}, {3, 3, 4}};
        auto materialOK = [&] { return native::canLinkMaterial(producer, material, full, params, slots); };
        assert(materialOK() && !native::canLinkMaterial(near, material, full, params, slots));
        params[31] = 1;
        assert(!materialOK());
        params[30] = UINT32_MAX;
        assert(materialOK());
        slots[1].target = 1;
        assert(!materialOK());
        slots[1].target = 2;
        assert(!materialOK());
        slots[1].target = 4;
        full.textureHeapBytes--;
        assert(!materialOK());
        full.textureHeapBytes = SIZE_MAX;
        params[24] = slots[1].index = UINT32_MAX;
        assert(!materialOK());
    }
    auto position = native::compile(load("58d926085fca"), {});
    assert(position.route == Route::AttributeVertex && !native::canLinkFullscreen(position, green, rgba));
    native::AttributeDraw attr{.raster = rgba,
                               .stride = 36,
                               .offsets = {0, 12, 28, 0},
                               .widths = {3, 4, 2, 0},
                               .verifiedFloatFetch = true,
                               .singleInstance = true,
                               .immutable = true};
    std::array<float, 27> stream{};
    assert(native::attributeLayout(position, green, attr, stream));
    assert(!native::attributeLayout(position, green, attr, std::span(stream).first(26)));
    for (auto field : {&native::AttributeDraw::verifiedFloatFetch, &native::AttributeDraw::singleInstance,
                       &native::AttributeDraw::immutable}) {
        auto invalid = attr;
        invalid.*field = false;
        assert(!native::attributeLayout(position, green, invalid, stream));
    }
    // Padded rows keep the selected XY offset distinct from both row zero and
    // a tightly packed layout. The CBV includes reads feeding dropped PARAMs.
    auto affine = [&](const char *prefix, std::array<unsigned, 4> widths, unsigned row, unsigned kind,
                      unsigned word, native::Binding uniform, bool farDepth = false) {
        native::Coverage graph;
        auto v = native::compile(load(prefix), {}, native::Reduction::Direct, &graph);
        assert(v.route == Route::AttributeVertex && graph.validSites() && graph.validSSA());
        assert(v.attributeWidths == widths && v.positionRow == row && v.positionWords == 2);
        assert(v.attributeTransform == kind && v.fullscreenFar == farDepth);
        assert(v.matrixWord == word && v.uniform == uniform);
        auto layout = attr;
        layout.verifiedCBV = true;
        layout.preciseMath = true;
        layout.widths = widths;
        layout.offsets = {4, 20, 36, 0};
        layout.stride = 44;
        std::array<float, 33> data{};
        unsigned xy = layout.offsets[row] / 4;
        for (unsigned i = xy; i < data.size(); i += 11) {
            data[i] = 0.25f;
            data[i + 1] = 0.5f;
        }
        std::vector<float> params(uniform.step / 4);
        params[word] = params[word + (kind == 1 ? 5 : 1)] = 1.f;
        auto link = [&] { return native::attributeLayout(v, green, layout, data, params); };
        assert((link() == std::array<uint32_t, 2>{11, xy}));
        assert(!native::attributeLayout(v, green, layout, data, std::span(params).first(params.size() - 1)));
        assert(!native::attributeLayout(v, green, layout, std::span(data).first(22 + xy + 1), params));
        layout.verifiedCBV = false;
        assert(!link());
        layout.verifiedCBV = true;
        layout.preciseMath = false;
        assert(!link());
        layout.preciseMath = true;
        layout.widths[row] = 1;
        assert(!link());
        layout.widths[row] = 2;
        data[22 + xy + 1] = std::numeric_limits<float>::quiet_NaN();
        assert(!link());
        data[22 + xy + 1] = 0.5f;
        params[word] = std::numeric_limits<float>::infinity();
        assert(!link());
        params[word] = std::numeric_limits<float>::min(); // Normal times 0.25 produces a subnormal.
        assert(!link());
        if (kind == 1) {
            // The outer FMA would hide a subnormal inner result.
            params[word] = 1.f;
            params[word + 1] = std::numeric_limits<float>::min();
            assert(!link());
        }
    };
    affine("6ba203b2c328", {2}, 0, 1, 0, {8, 0, 32});
    affine("d7ac2cc93ea6", {2}, 0, 1, 0, {8, 0, 32}, true);
    affine("0d007b998ee2", {2}, 0, 2, 0, {9, 192, 32});
    affine("1f6307d6bdfd", {2, 2}, 1, 1, 8, {8, 64, 64});
    affine("c375e2b47280", {4, 2}, 1, 1, 16, {8, 160, 160});
    affine("3cbf9d0ff906", {4, 2, 2}, 2, 1, 16, {8, 64, 96});
    affine("90055859ed3e", {4, 4, 2}, 2, 1, 16, {8, 64, 128});
    struct BatchCase {
        const char *prefix;
        std::array<unsigned, 4> widths;
        unsigned xy, selector;
        bool normalized;
        unsigned stride, matrixWord;
    };
    constexpr BatchCase batches[] = {
        {"d8b317ee8b83", {2, 1}, 0, 1, false, 96, 8},        {"7dbb739302af", {2, 1}, 0, 1, false, 128, 16},
        {"caabebadbda7", {4, 2, 1}, 1, 2, false, 64, 8},     {"94fee205b9e6", {2, 2, 1}, 1, 2, false, 64, 8},
        {"0aaaf31b7bf1", {4, 2, 2, 1}, 2, 3, false, 96, 16}, {"9614c35ab5ab", {4, 2}, 1, 0, true, 160, 16},
        {"9446c54b7b82", {4, 4, 2}, 2, 1, true, 32, 0},
    };
    for (auto [prefix, widths, xy, selector, normalized, stride, word] : batches) {
        native::Coverage graph;
        auto k = native::compile(load(prefix), {}, native::Reduction::Direct, &graph);
        assert(k.route == Route::AttributeVertex && graph.validSSA() && graph.validSites());
        assert(k.attributeWidths == widths && k.positionRow == xy && k.batchRow == selector);
        assert(k.batchNormalized == normalized && k.batchStride == stride && k.matrixWord == word);
        auto layout = attr;
        layout.verifiedFloatFetch = false;
        layout.linearFloat4CBV = layout.verifiedBatchFetch = layout.verifiedCBV = layout.preciseMath = true;
        layout.raster.firstVertex = 1;
        layout.widths = widths;
        layout.offsets = {4, 20, 36, 52};
        layout.stride = 56;
        std::array<float, 56> data{};
        std::vector<float> params(256 * stride / 4);
        const unsigned p = layout.offsets[xy] / 4, s = layout.offsets[selector] / 4 + (normalized ? 2 : 0);
        auto encode = [&](uint32_t b) { return normalized ? float(b) / 255.f : std::bit_cast<float>(b); };
        // Three different batches in draw order, with a skipped leading vertex.
        for (auto b : {0u, 255u}) {
            auto m = params.data() + b * stride / 4 + word;
            m[0] = 1.f;
            m[1] = 2.f;
            m[3] = float(b);
            m[4] = -1.f;
            m[5] = 3.f;
            m[7] = b ? -255.f : 0.f;
        }
        data[14 + s] = encode(255);
        data[14 + p] = 1.f;
        data[14 + p + 1] = data[28 + p] = 2.f;
        data[28 + p + 1] = 3.f;
        data[42 + s] = encode(17);
        // (1+e)*(1-e)-1 must retain -e^2 in both outer X and inner Y FMAs.
        data[42 + p] = data[42 + p + 1] = 1.f + 0x1p-23f;
        auto m = params.data() + 17 * stride / 4 + word;
        m[0] = m[5] = 1.f - 0x1p-23f;
        m[3] = m[7] = -1.f;
        auto pack = [&] { return native::batchPositions(k, green, layout, data, params); };
        const std::vector<std::array<float, 2>> expected{{260, -250}, {8, 7}, {-0x1p-46f, -0x1p-46f}};
        assert(pack() == expected);
        assert(std::fesetround(FE_DOWNWARD) == 0);
        assert(!pack());
        assert(std::fesetround(FE_TONEAREST) == 0);
        assert(!native::attributeLayout(k, green, layout, data, params));
        auto legacy = layout;
        legacy.verifiedFloatFetch = true;
        legacy.verifiedBatchFetch = false;
        assert(!native::attributeLayout(k, green, legacy, data, params));
        assert(!native::batchPositions(k, green, layout, data, std::span(params).first(params.size() - 1)));
        assert(!native::batchPositions(k, green, layout, std::span(data).first(42), params));
        for (auto field : {&native::AttributeDraw::linearFloat4CBV,
                           &native::AttributeDraw::verifiedBatchFetch, &native::AttributeDraw::verifiedCBV,
                           &native::AttributeDraw::preciseMath, &native::AttributeDraw::immutable}) {
            layout.*field = false;
            assert(!pack());
            layout.*field = true;
        }
        data[42 + s] = normalized ? 0.5f : std::bit_cast<float>(256u);
        assert(!pack());
        data[42 + s] = normalized ? std::numeric_limits<float>::quiet_NaN() : 17.f;
        assert(!pack());
        data[42 + s] = encode(17);
        m[5] = std::numeric_limits<float>::max();
        assert(!pack());
    }
    attr.offsets[2] = 32;
    assert(!native::attributeLayout(position, green, attr, stream));
    attr.offsets[2] = 28;
    attr.raster.firstVertex = UINT32_MAX;
    assert(!native::attributeLayout(position, green, attr, stream));
    auto depth = native::compile(load("614f1d30ab9f"), {});
    native::DepthDraw raster{.width = 64,
                             .height = 64,
                             .firstVertex = 0,
                             .vertexCount = 3,
                             .nonIndexedFullscreen = true,
                             .noCull = true,
                             .noCapture = true,
                             .singleSampleDepth32Only = true,
                             .noBias = true,
                             .lateTests = true,
                             .immutableInputs = true};
    native::Coverage radialIR;
    auto radial = native::compile(load("6137c843ffc8"), {}, native::Reduction::Direct, &radialIR);
    assert(radial.route == Route::Radial && radialIR.validSSA() && radialIR.validSites());
    std::array<uint32_t, 108> cb{};
    cb[103] = cb[104] = 0x3f800000;
    assert(!native::canLinkRadial(near, radial, raster, cb));
    raster.unitViewport = true;
    assert(native::canLinkRadial(near, radial, raster, cb));
    auto bypass = native::compile(load("61eb9a7f423e"), {}, native::Reduction::Direct, &radialIR);
    assert(bypass.radialBypass && radialIR.blocks.size() == 5 && radialIR.validSSA() &&
           radialIR.validSites());
    assert(native::canLinkRadial(near, bypass, raster, cb));
    cb[106] = 0x00800000u;
    assert(!native::canLinkRadial(near, bypass, raster, cb));
    assert(native::canLinkRadial(near, radial, raster, cb));
    assert(!native::canLinkRadial(far, radial, raster, cb));
    assert(!native::canLinkRadial(near, radial, raster, std::span(cb).first(107)));
    for (auto offset : {103, 104, 105, 107}) {
        auto invalid = cb;
        for (auto bits : {0x40400000u, 0x7f800000u, 0x7fc00000u}) {
            invalid[offset] = bits;
            assert(!native::canLinkRadial(near, radial, raster, invalid));
        }
    }
    native::Coverage alphaIR;
    auto alpha = native::compile(load("922686a34c7b"), {}, native::Reduction::Direct, &alphaIR);
    assert(alpha.route == Route::AlphaDepth && alpha.source.empty() && alphaIR.validSites() &&
           alphaIR.validSSA());
    assert(alpha.alphaIndexWord == 13 && alpha.alphaScale.offset == 0 && alpha.alphaThreshold.offset == 32);
    auto alphaDraw = raster;
    alphaDraw.noDepthBounds = alphaDraw.unobservedFragment = true;
    uint32_t indices[] = {0, 4}, factor[] = {0x3f800000}, cutoff[] = {0, 0};
    native::AlphaBindings bindings{4, 4, 160, 1088, indices, factor, cutoff, true, true, true, true};
    auto alphaEligible = [&] { return native::canLinkAlpha(near, alpha, alphaDraw, bindings); };
    assert(alphaEligible());
    for (auto field : {&native::AlphaBindings::residentRGBA8, &native::AlphaBindings::verifiedDescriptors,
                       &native::AlphaBindings::standardSampler, &native::AlphaBindings::unaliased}) {
        bindings.*field = false;
        assert(!alphaEligible());
        bindings.*field = true;
    }
    bindings.textureHeapBytes--;
    assert(!alphaEligible());
    bindings.textureHeapBytes++;
    bindings.samplerHeapBytes--;
    assert(!alphaEligible());
    bindings.samplerHeapBytes++;
    for (auto prefix : {"0dd773b4aec5", "32652539d426", "e56ad16d03f0"}) {
        auto immediate = native::compile(load(prefix), {}, native::Reduction::Direct, &alphaIR);
        assert(immediate.route == Route::AlphaDepth && !immediate.alphaSampler.step && alphaIR.validSites());
        auto fixed = bindings;
        fixed.samplerHeapBytes = 0;
        assert(native::canLinkAlpha(near, immediate, alphaDraw, fixed));
        fixed.residentRGBA8 = false;
        assert(!native::canLinkAlpha(near, immediate, alphaDraw, fixed));
    }
    // Pin each distinct alpha_extra binding layout. Only the addressed CBV word
    // is one; earlier threshold words would discard if read as the cutoff.
    struct AlphaCase {
        const char *prefix;
        unsigned guard, samplerRoot, scaleOffset = 0, factorOffset = 0, directOffset = 0;
    };
    constexpr AlphaCase extra[] = {
        {"a2597b1c8ab8", 1, 16},
        {"51b90eb6cced", 2, 16},
        {"3084ebdc38f9", 2, 16, 32},
        {"6f795a6ca8c4", 3, 16, 0, 120},
        {"d6dd5e0a0055", 3, 16, 0, 188},
        {"24eaf5864a91", 3, 16, 0, 204},
        {"a0715f5563c5", 3, 16, 0, 220},
        {"0e9cde22d956", 4, 15},
        {"38418d68f1df", 5, 16, 0, 120},
        {"f122ea67062f", 5, 16, 0, 152},
        {"2ec0eb891159", 6, 13, 0, 0, 128},
        {"1c572b695035", 6, 14, 0, 0, 192},
        {"919bb864c31a", 7, 15},
    };
    for (auto [prefix, guard, sampler, scaleOffset, factorOffset, directOffset] : extra) {
        auto k = native::compile(load(prefix), {}, native::Reduction::Direct, &alphaIR);
        assert(k.route == Route::AlphaDepth && k.alphaGuard == guard && k.source.empty());
        assert(alphaIR.validSites() && alphaIR.validSSA() && alphaIR.blocks.size() == 3);
        const auto &header = alphaIR.operations.front();
        assert(std::string_view(header.name) == "alpha_extra" && header.width == guard);
        assert(header.offset == (guard == 1 ? 0x3eb4b4b5u : 0u));
        assert((k.alphaSampler == native::Binding{sampler, 1072, 16}));
        assert((k.alphaScale == native::Binding{9, scaleOffset, 4}));
        auto b = bindings;
        if (directOffset) {
            assert((k.alphaTextures == native::Binding{9, directOffset, 32}));
            b.indices = {};
            b.indexOffset = b.textureIndex = b.textureHeapBytes = 0;
        } else {
            assert(k.alphaIndexWord == sampler - 2);
            assert((k.alphaIndices == native::Binding{8, 1856, 4}));
            assert((k.alphaTextures == native::Binding{sampler - 1, 0, 32}));
        }
        b.verifiedRow2W = guard == 2 || guard == 4 || guard == 5;
        if (guard == 7) {
            b.arrayLayerZero = true;
            b.indexOffset = 0; // The shader adds four bytes, selecting indices[1].
        }
        std::vector<uint32_t> threshold(guard == 1 ? 0 : guard == 2 ? 5 : 2, 0x3f800000u);
        if (threshold.empty()) {
            b.minimumSampledAlpha = std::bit_cast<float>(0x3eb4b4b5u);
        } else {
            auto expected = guard == 2 ? native::Binding{8, 1024, 20} : native::Binding{9, 32, 8};
            assert(k.alphaThreshold == expected);
            threshold.back() = 0;
        }
        b.threshold = threshold;
        std::vector<uint32_t> modulation;
        if (factorOffset) {
            assert((k.alphaFactor == native::Binding{10, 0, factorOffset + 4}));
            modulation.resize(factorOffset / 4 + 1);
            modulation.back() = 0x3f800000u;
            b.factor = modulation;
        }
        auto eligible = [&](const native::AlphaBindings &test) {
            if (guard != 2 && guard != 4 && guard != 5)
                return native::canLinkAlpha(near, k, alphaDraw, test);
            assert(!native::canLinkAlpha(near, k, alphaDraw, test));
            native::MeshDraw linked{1, 0, true, true, true, true, false, true, true, true};
            uint32_t m[] = {1, 1, 0, 2, 0, 0, 0, 0, 0, 0};
            std::array<uint32_t, 32> v{};
            std::array<float, 16> object{};
            std::array<float, 104> view{};
            return native::meshAlphaThreads(cascade, k, linked, m, v, object, view, test) == 32;
        };
        assert(eligible(b));
        if (b.verifiedRow2W) {
            auto missing = b;
            missing.verifiedRow2W = false;
            assert(!eligible(missing));
        }
        auto invalid = b;
        invalid.scale = {};
        assert(!eligible(invalid));
        invalid = b;
        invalid.samplerHeapBytes--;
        assert(!eligible(invalid));
        if (!directOffset) {
            invalid = b;
            invalid.textureHeapBytes--;
            assert(!eligible(invalid));
        }
        if (guard == 1) {
            for (auto bits : {0x3eb4b4b4u, 0x7fc00000u, 0x7f800000u}) {
                invalid = b;
                invalid.minimumSampledAlpha = std::bit_cast<float>(bits);
                assert(!eligible(invalid));
            }
        } else {
            invalid = b;
            invalid.threshold = b.threshold.first(threshold.size() - 1);
            assert(!eligible(invalid));
            threshold.back() = 0x3f800000u;
            assert(!eligible(b));
            threshold.back() = 0;
        }
        if (factorOffset) {
            invalid = b;
            invalid.factor = b.factor.first(modulation.size() - 1);
            assert(!eligible(invalid));
            modulation.back() = 0;
            assert(!eligible(b));
        }
        if (guard == 7) {
            invalid = b;
            invalid.arrayLayerZero = false;
            assert(!eligible(invalid));
            invalid = b;
            invalid.indexOffset = 4;
            assert(!eligible(invalid));
        }
    }
    indices[1] = bindings.textureIndex = UINT32_MAX;
    bindings.textureHeapBytes = SIZE_MAX;
    assert(!alphaEligible());
    indices[1] = bindings.textureIndex = 4;
    bindings.indexOffset = 8;
    assert(!alphaEligible());
    bindings.indexOffset = 4;
    for (auto bits : {0x7fc00000u, 0xff800000u, 0x3f800000u}) {
        cutoff[1] = bits;
        assert(!alphaEligible());
    }
    auto planState = raster;
    planState.unobservedFragment = planState.unitDepthRange = planState.noDepthBounds = true;
    planState.alwaysCompare = planState.depthWrites = true;
    using native::RadialPlan;
    auto radialChoice = [&] { return native::radialPlan(near, radial, planState, pass, cb); };
    assert(radialChoice() == RadialPlan::Clear);
    planState.alwaysCompare = false;
    assert(radialChoice() == RadialPlan::VertexOnly);
    planState.unitDepthRange = false;
    assert(radialChoice() == RadialPlan::Fragment);
    planState.unitDepthRange = true;
    planState.noDepthBounds = false;
    assert(radialChoice() == RadialPlan::Fragment);
    cb[103] = 0x3f7fffff;
    assert(radialChoice() == RadialPlan::Fallback);
    assert(!native::canLinkRadial(near, radial, raster, cb));
    std::array<uint32_t, 381> frame{};
    uint32_t threshold[] = {std::bit_cast<uint32_t>(1.f)};
    assert(native::canLinkDepth(near, depth, raster, frame, threshold));
    assert(!native::canLinkDepth(near, depth, raster, std::span(frame).first(380), threshold));
    assert(!native::canLinkDepth(near, depth, raster, frame, {}));
    assert(!native::depthClear(near, depth, raster, pass, frame, threshold));
    raster.alwaysCompare = raster.depthWrites = raster.noDepthBounds = raster.unitDepthRange = true;
    assert(native::depthClear(near, depth, raster, pass, frame, threshold) == 0.0);
    assert(native::depthClear(far, depth, raster, pass, frame, threshold) == 1.0);
    for (auto field : {&native::DepthDraw::alwaysCompare, &native::DepthDraw::depthWrites,
                       &native::DepthDraw::noDepthBounds, &native::DepthDraw::unitDepthRange}) {
        auto invalid = raster;
        invalid.*field = false;
        assert(!native::depthClear(near, depth, invalid, pass, frame, threshold));
    }
    auto shifted = raster;
    shifted.firstVertex = 4;
    assert(!native::canLinkDepth(near, depth, shifted, frame, threshold));
    shifted = raster;
    shifted.vertexCount = 6;
    assert(!native::canLinkDepth(near, depth, shifted, frame, threshold));
    assert(!native::canLinkFullscreen(near, depth, draw));
    for (auto bits : {0u, 0x3f7fffffu, 0x7f800000u, 0x7fc00000u, 0xff800000u}) {
        threshold[0] = bits;
        assert(!native::canLinkDepth(near, depth, raster, frame, threshold));
        assert(!native::depthClear(near, depth, raster, pass, frame, threshold));
    }
    auto dispatch = native::compile(load("d03e92d301cc"), {});
    constexpr size_t large = 1048576;
    assert(dispatch.acceptsPreserved(large, large * 8, large * 32, 16, true));
    assert(!dispatch.acceptsPreserved(large, large * 8, large * 32, 20, true));
    assert(!dispatch.acceptsPreserved(large, large * 8, large * 32, 16, false));
    assert(!dispatch.acceptsPreserved(large, large * 8, large * 32 - 1, 16, true));
    assert(!dispatch.acceptsPreserved(large / 4, large * 8, large * 32, 16, true));
    auto quad = load("9146291b38ea");
    assert(native::compile({}, {}).route == Route::Invalid);
    assert(native::compile(std::span(quad).first(31), {}).route == Route::Invalid);
    assert(native::compile(quad, {}).route == Route::Fallback);
    uint32_t constants[8] = {};
    for (auto stride : {0u, 4u, 12u, 17u, UINT32_MAX}) {
        constants[5] = stride;
        assert(native::compile(quad, constants).route == Route::Fallback);
    }
    constants[5] = 16;
    auto k = native::compile(quad, constants);
    assert(k.source.contains("uint4(") && k.accepts(64, 0, 1024));
    assert(!k.accepts(64, 0, 1023) && !k.source.contains("capacity"));
    assert((k.output == native::Binding{4, 0, 16} && k.threads == 64));
    const auto &fill = k.indirectSource;
    assert(fill.contains("out [[buffer(1)]]") && !fill.contains("buffer(0)"));
    assert(fill.contains("constant uint &capacity [[buffer(2)]]"));
    assert(fill.contains("uint3 gid [[thread_position_in_grid]]"));
    auto fillGuard = fill.find("if (gid.y || gid.z || gid.x >= capacity) return;");
    auto fillStore = fill.find("((device uint4*)out)[i] = uint4(0u, 1u, 1u, 0u);");
    assert(fillGuard < fill.find("uint i = gid.x;") && fill.find("uint i = gid.x;") < fillStore &&
           fillStore != std::string::npos);
    constants[5] = 20;
    auto padded = native::compile(quad, constants);
    assert(padded.accepts(64, 0, 1280) && !padded.source.contains("uint4"));
    assert(!padded.accepts(64, 0, 1279));
    assert(padded.indirectSource.empty() && dispatch.indirectSource.empty());
    auto partial = native::compile(load("e4918eaa6752"), {});
    assert(partial.accepts(32, 0, 256) && partial.output.step == 8 && partial.indirectSource.empty());
    auto args = native::compile(load("d03e92d301"), {});
    assert(args.accepts(64, 512, 2048));
    assert(!args.accepts(64, 511, 2048));
    assert(!args.accepts(64, 512, 2047));
    assert(!args.accepts(63, 512, 2048));
    assert(!args.accepts(0, 0, 0));
    assert(!args.accepts(1ull << 27, SIZE_MAX, SIZE_MAX));
    assert(!args.source.contains("uint3"));
    auto rg = native::compile(load("dff23b06e1"), {});
    auto red = native::compile(load("cd17bdaf45"), {});
    auto masked = native::compile(load("1284e5cc41"), {});
    assert(masked.route == Route::Metal && !masked.sampled && masked.source == red.source);
    auto clear = native::compile(load("d101b70715"), {});
    assert(!clear.acceptsZeroClear(64, 64, pass));
    pass.renderableRGBA16Uint = true;
    for (auto grid : {std::array{32u, 32u, 1u}, std::array{64u, 64u, 2u}, std::array{64u, 128u, 1u}}) {
        pass.grid = grid;
        assert(!clear.acceptsZeroClear(64, 64, pass));
    }
    pass.grid = {64, 64, 1};
    assert(clear.acceptsZeroClear(64, 64, pass) && !clear.acceptsZeroClear(63, 64, pass));
    assert(!red.acceptsZeroClear(64, 64, pass));
    pass.fullScissor = false;
    assert(!clear.acceptsZeroClear(64, 64, pass));
    auto copy = native::compile(load("b6f96675c7"), {});
    for (auto prefix : {"14bebd164d6d", "b4a08f79669b"}) {
        auto grid = native::compile(load(prefix), {});
        assert(grid.route == Route::Metal && grid.image && !grid.guarded && !grid.single);
        assert(grid.rows == 1 && grid.source == clear.source);
    }
    assert(!rg.accepts(64, 512, 512));
    native::ImageResource images[] = {{1, 256, 256}, {2, 256, 256, true}, {3, 256, 256}};
    auto pair = [&](const native::Kernel &a, const native::Kernel &b) {
        native::ImagePass passes[] = {{&a, a.input.step ? 1u : 0u, 2}, {&b, 2, 3}};
        return native::fuseImagePasses(images, passes, 0);
    };
    for (auto prefix : {"1674f1c28640", "2cab2d57fe43", "61987b954d3e", "91a2a69f10bd"}) {
        auto texel = native::compile(load(prefix), {});
        assert(texel.route == Route::Metal && texel.single && texel.image &&
               texel.channels == clear.channels);
        assert(texel.threads == 1 && texel.rows == 1);
        auto consumer = red;
        consumer.threads = consumer.rows = 1;
        assert(pair(texel, consumer).route == Route::Fallback);
    }
    {
        auto program = load("6a04b371a8e2");
        native::Coverage ir;
        auto zero = native::compile(program, {}, native::Reduction::Direct, &ir);
        assert(zero.route == Route::Metal && zero.d16ZeroRoot == 5 && zero.guarded && !zero.d16Copy);
        assert((zero.output == native::Binding{4, 0, 8}) && !zero.input.step && !zero.uniform.step);
        assert(ir.validSSA() && ir.validSites() && ir.blocks.size() == 3 && ir.operations.size() == 2);
        assert(ir.counts.at("buffer_store_format_d16_xyzw") == 1 && ir.operations.back().width == 2);
        assert(!zero.accepts(64, 0, SIZE_MAX, 0, true));
        assert(native::compile(program, {}, native::Reduction::Packed).route == Route::Fallback);
        assert(!native::compile(load("13c8daa0bad7"), {}).d16ZeroRoot); // Same guard, arithmetic on loads.
        uint32_t roots[] = {0, 0, 0, 0, 32, 3, 67};
        native::CopyView dst{1, 16, 73 * 8, 608, true};
        auto range = zero.d16ZeroRange({2, 1, 1}, dst, roots);
        assert(range && (*range)[0] == 6 && (*range)[1] == 67);
        assert(!zero.d16ZeroRange({2, 1, 1}, dst, std::span(roots).first(6)));
        for (auto grid : {std::array{0u, 1u, 1u}, {65536u, 1u, 1u}, {1u, 2u, 1u}, {1u, 1u, 2u}})
            assert(!zero.d16ZeroRange(grid, dst, roots));
        for (auto invalid : {native::CopyView{0, 16, 584, 608, true},
                             {1, 16, 584, 608, false},
                             {1, 8, 584, 608, true},
                             {1, 12, 584, 608, true},
                             {1, 16, 585, 608, true},
                             {1, 16, 584, 599, true},
                             {1, 16, 576, 608, true}})
            assert(!zero.d16ZeroRange({2, 1, 1}, invalid, roots));
        roots[4]++;
        assert(!zero.d16ZeroRange({2, 1, 1}, dst, roots));
        roots[4]--;
        roots[6] = 0;
        assert(!zero.d16ZeroRange({2, 1, 1}, dst, roots));
        // The last eight-byte element fits; the next one wraps the effective byte offset.
        native::CopyView large{1, 0, 1ull << 34, 1ull << 34, true};
        roots[5] = UINT32_MAX >> 4;
        roots[6] = 2;
        assert(zero.d16ZeroRange({1, 1, 1}, large, roots));
        roots[6]++;
        assert(!zero.d16ZeroRange({1, 1, 1}, large, roots));
        roots[5] = UINT32_MAX >> 3; // Original add wraps as well.
        assert(!zero.d16ZeroRange({1, 1, 1}, large, roots));
        roots[5]++;
        roots[6] = 1;
        assert(!zero.d16ZeroRange({1, 1, 1}, large, roots));

        // Compare the validated Metal range to the original per-lane shifts and both packed words.
        for (unsigned groups : {1u, 8u, 61u}) {
            unsigned lanes = 64 * groups;
            for (unsigned limit : {1u, 31u, 32u, 33u, 65u, lanes - 1, lanes, UINT32_MAX}) {
                roots[5] = 7;
                roots[6] = limit;
                dst.bytes = (lanes + 14) * 8;
                dst.allocationBytes = dst.offset + dst.bytes + 16;
                auto args = zero.d16ZeroRange({groups, 1, 1}, dst, roots);
                assert(args && (*args)[0] + (*args)[1] <= dst.bytes / 8);
                std::vector<uint32_t> expected(dst.allocationBytes / 4, 0x7c018000u);
                auto actual = expected;
                for (unsigned x = 0; x < lanes; ++x) {
                    if (x < limit) {
                        auto index = ((roots[5] << 3) + (x << 2)) >> 2;
                        auto word = dst.offset / 4 + 2 * index;
                        expected[word] = expected[word + 1] = 0;
                    }
                }
                std::fill_n(actual.begin() + dst.offset / 4 + 2 * (*args)[0], 2 * (*args)[1], 0u);
                assert(actual == expected);
            }
        }
    }
    {
        native::CopyView src{1, 16, 512, 528, true}, dst{2, 0, 512, 512, true};
        auto bytes = native::compile(load("7dfd9a07e164"), {});
        uint32_t params[] = {4, 8, 248, 0};
        assert(bytes.d16Copy == 1 && bytes.acceptsCopy(1, 1, src, dst, params));
        assert(!bytes.accepts(64, 512, 512, 16));
        assert(!bytes.acceptsCopy(1, 1, src, src, params));
        assert(!bytes.acceptsCopy(1, 2, src, dst, params));
        assert(!bytes.acceptsCopy(1, 1, src, dst, std::span(params).first(3)));
        for (auto invalid : {native::CopyView{0, 16, 512, 528, true},
                             {1, 4, 512, 528, true},
                             {1, 16, 512, 527, true},
                             {1, 16, 512, 528, false}})
            assert(!bytes.acceptsCopy(1, 1, invalid, dst, params));
        params[2]++;
        assert(!bytes.acceptsCopy(1, 1, src, dst, params)); // Last partial word needs a full element.
        params[0] = params[1] = 0;
        params[2] = 260;
        assert(bytes.acceptsCopy(1, 1, src, dst, params)); // Dispatch ends before the guard.
        assert(!bytes.acceptsCopy(2, 1, src, dst, params));
        params[1] = 1u << 31;
        assert(!native::compile(load("1c149749f2e4"), {}).acceptsCopy(1, 1, src, dst, params));
        auto pitched = native::compile(load("918081d4df02"), {});
        uint32_t rows[] = {0, 0, 0, 126, 0, 128, 0, 0, 0};
        assert(!pitched.acceptsCopy(1, 2, src, dst, rows)); // Row 1 would repeat element 31.
        rows[3] = 128;
        assert(pitched.acceptsCopy(1, 2, src, dst, rows));
        rows[6] = UINT32_MAX;
        assert(!pitched.acceptsCopy(1, 2, src, dst, rows));
    }
    {
        auto tiles = native::compile(load("7cd148448c6f"), {});
        auto clipped = native::compile(load("d042b7d14bd1"), {});
        uint32_t list[] = {0, 65537};
        assert(tiles.acceptsTiles(32, 32, 0, 2, list, {}));
        assert(!tiles.acceptsTiles(31, 32, 0, 2, list, {}));
        assert(clipped.acceptsTiles(31, 32, 0, 2, list, {}));
        assert(!clipped.acceptsTiles(1, 16, 1, 1, list, {}));
        assert(!clipped.acceptsTiles(32, 32, 0, SIZE_MAX, list, {}));
        assert(pair(tiles, red).route == Route::Fallback);
    }
    auto twoImages = native::compile(load("19b170273f"), {});
    assert(twoImages.acceptsImagePair(64, 64, {1, 2, 3, 4}));
    assert(!twoImages.acceptsImagePair(63, 64, {1, 2, 3, 4}));
    assert(!twoImages.acceptsImagePair(64, 64, {1, 2, 2, 4}));
    assert(!twoImages.acceptsImagePair(64, 64, {1, 2, 0, 4}));
    assert(pair(twoImages, red).route == Route::Fallback);
    assert(pair(args, red).route == Route::Fallback);
    assert(pair(copy, red).route == Route::Fallback);
    assert(pair(red, clear).route == Route::Fallback);
    assert(pair(rg, red).source == red.source);
    assert(pair(clear, red).source == clear.source);
    native::ImagePass graph[] = {{&rg, 1, 2}, {&red, 2, 3}, {&clear, 0, 2}, {&red, 2, 3}};
    auto plan = [&] { return native::fuseImagePasses(images, graph, 0).route; };
    assert(plan() == Route::Metal);
    graph[2] = {};
    assert(plan() == Route::Fallback); // two readers
    std::swap(graph[1], graph[2]);
    graph[3] = {};
    assert(plan() == Route::Fallback); // barrier
    assert(native::fuseImagePasses(images, graph, SIZE_MAX).route == Route::Fallback);
    images[1].transient = false;
    assert(pair(rg, red).route == Route::Fallback);
    images[1].transient = true;
    images[1].width = 128;
    assert(pair(rg, red).route == Route::Fallback);
    images[1].width = 256;
    images[2].id = 1;
    assert(pair(rg, red).route == Route::Fallback);
    images[2].id = 3;
    images[0].transient = true;
    assert(pair(rg, red).route == Route::Fallback);
    images[0].transient = false;
    auto paired = native::compile(load("5af5bbc0c3"), {});
    assert(paired.acceptsPair(44, 44) && !paired.acceptsPair(44, 43) && !paired.accepts(1, 0, 88));
    auto typedCode = load("654ee96fe022");
    auto typed = native::compile(typedCode, {});
    assert(typed.r32Output && typed.single && !typed.accepts(1, 0, 44));
    assert(typed.indirectSource.empty() && paired.indirectSource.empty());
    assert(typed.accepts(1, 0, 44, 0, true) && !typed.accepts(1, 0, 43, 0, true));
    std::array<uint32_t, 12> sparse;
    sparse.fill(7);
    assert(native::interpretSingle(typedCode, {}, {}, {}, sparse));
    assert((sparse == std::array<uint32_t, 12>{0, 1, 1, 7, 7, 7, 7, 7, 0, 1, 1, 7}));
    auto flowCase = [&](const char *prefix, unsigned threads, unsigned blocks,
                        std::initializer_list<native::FlowBinding> slots,
                        std::span<const uint32_t> roots = {}, std::string_view offsetOp = {},
                        bool loop = false) {
        auto bytes = load(prefix);
        native::Coverage ir;
        auto flow = native::compile(bytes, roots, native::Reduction::Direct, &ir);
        assert(ir.validSSA() && ir.validSites() && ir.blocks.size() == blocks);
        assert(flow.route == Route::Metal && flow.source.contains("specialized"));
        assert(flow.flowLoop == loop && !flow.flowFP32 && flow.threads == threads && flow.rows == 1);
        assert(flow.flow.size() == slots.size() && flow.flowTextures.empty());
        if (loop)
            assert(ir.counts.at("dfs_back_edges") == 1);
        if (!offsetOp.empty()) {
            auto scalar = std::ranges::find_if(ir.operations, [](const native::Record &r) {
                return std::string_view(r.name).starts_with("s_buffer_load_");
            });
            assert(scalar != ir.operations.end() && scalar->packedXY == 1 && scalar->displacement == 0);
            assert(std::ranges::any_of(ir.operations, [&](const native::Record &r) {
                return r.name == offsetOp && r.dst[0] == scalar->src[0];
            }));
            // The SGPR already holds a byte offset, even when the descriptor has stride 8.
            assert(flow.source.contains("v" + std::to_string(scalar->src[0]) + ") >> 2"));
            assert(native::compile(bytes, roots.first(roots.size() - 1)).route == Route::Fallback);
        }
        size_t index = 0;
        for (auto &expected : slots) {
            auto &slot = flow.flow[index++];
            assert(slot.binding == expected.binding && slot.write == expected.write &&
                   slot.typed == expected.typed && slot.minimumBytes == expected.minimumBytes);
        }
        checkFlow(flow);
        assert(native::compile(bytes, roots).source == flow.source);
        ir.operations.back().block = blocks; // A real operation must belong to the exported graph.
        assert(!ir.validSites());
    };
    auto rejectedFlow = [&](const char *prefix, const char *legacy, const char *reason, unsigned blocks) {
        native::Coverage ir;
        auto k = native::compile(load(prefix), {}, native::Reduction::Direct, &ir);
        assert(k.route == Route::Fallback && ir.blocks.size() == blocks && ir.rejection == legacy);
        assert(ir.counts.at(reason) == 1 && !ir.counts.contains("flow.reject.flow-cfg"));
        assert(!ir.counts.contains("flow.reject.flow-geometry"));
    };
    // The specialized path still requires depth one. General flow reaches
    // instruction guards even for CS_ShadeAlpha (4x4x2) and the 4x4x4 case.
    rejectedFlow("b80cd30e37e3", "front:geometry", "flow.reject.flow-guard-branch", 533);
    rejectedFlow("a64f464c720e", "front:geometry", "flow.reject.flow-guard-branch", 62);
    rejectedFlow("df11dcd012cd", "front:control-flow", "flow.reject.flow-guard-branch", 31);
    rejectedFlow("0deb101f3fa1", "front:control-flow", "flow.reject.flow-branch", 5);
    rejectedFlow("0dec87e3f4dc", "front:control-flow", "flow.reject.flow-loop", 37);
    // The static eight-word CBV and two-channel image load now pass.
    rejectedFlow("ddff4833d895", "front:s_buffer_load_dwordx8", "flow.reject.s_cselect_b64", 5);
    // Slots follow first use, not descriptor offset. Repeated CBV loads and stores reuse their slots.
    checkRawFlow(load("6a00f3f2f351"));
    flowCase("6a00f3f2f351", 32, 7,
             {{{5, 64, 1}, true, false, 12}, {{5, 0, 1}, true, false, 12}, {{5, 32, 1}, true, false, 12}});
    flowCase("1374616d0445", 1024, 7,
             {{{4, 128, 0}, false, false, 144},
              {{4, 64, 4}, true, false, 4},
              {{4, 0, 4}, true, false, 4},
              {{4, 96, 4}, true, false, 4},
              {{4, 32, 4}, true, false, 4}});
    // The last dword at +12 extends both 16-byte structured views past the first x2 access.
    const uint32_t flowRoots[8] = {0, 0, 0, 0, 0, 64, 1, 2};
    flowCase("90cde7f4b462", 64, 3, {{{4, 0, 16}, false, false, 16}, {{4, 32, 16}, true, false, 16}},
             flowRoots);
    flowCase("5e7c9cf310d6", 256, 3, {{{4, 32, 0}, false, false, 64}, {{4, 0, 1}, true, false, 16}});
    const uint32_t cbvRoots[] = {0, 0, 0, 0, 0, 0, 2};
    flowCase("50e854453343", 64, 3, {{{4, 4128, 0}, false, false, 4}, {{5, 0, 4}, true, true, 4}}, cbvRoots,
             "s_or_b32");
    const uint32_t loopRoots[] = {0, 0, 0, 0, 0, 0, 1, 2, 3};
    flowCase("3cfb50ada169", 1, 7, {{{5, 0, 8}, false, false, 8}, {{5, 32, 8}, true, false, 8}}, loopRoots,
             "s_lshl_b32", true);
    // The first UAV is an immutable typed input, disjoint from the second UAV.
    const uint32_t uavRoots[] = {0, 0, 0, 0, 0, 32, 1, 2, 3};
    flowCase("abe16b564fbf", 32, 3, {{{4, 0, 4}, false, true, 4}, {{4, 32, 4}, true, true, 4}}, uavRoots);
    // Typed XYZW stores only write X through an identity R32Uint view.
    flowCase("df93b9fe80e2", 64, 8,
             {{{5, 96, 0}, false, false, 152},
              {{5, 64, 4}, true, true, 4},
              {{5, 0, 4}, true, true, 4},
              {{5, 32, 1}, true, false, 12}});
    {
        auto bytes = load("ee4d2ad50581");
        native::Coverage ir;
        auto cyclic = native::compile(bytes, {}, native::Reduction::Direct, &ir);
        assert(ir.validSSA() && ir.validSites() && ir.blocks.size() == 9);
        assert(ir.counts.at("dfs_back_edges") == 3 && ir.counts.at("uniform_branches") == 3);
        // Two self-loops repeat on SCC0. The outer loop exits on SCC1 or returns via 7 -> 1 -> 2.
        for (unsigned id : {3u, 4u, 6u}) {
            auto &block = ir.blocks[id];
            auto &root = ir.conditions.at(block.branch);
            assert(root.uniform && root.atom == native::Condition::Atom::Uniform);
            assert(root.argument == block.instructions.back().reads.at(0).value);
            assert(root.low == (id != 4) && root.high == (id == 4));
            assert((block.successors == std::vector<uint32_t>{id == 4 ? 8u : id, id + 1}));
        }
        assert(ir.blocks[7].successors == std::vector<uint32_t>{1});
        assert((ir.blocks[2].predecessors == std::vector<uint32_t>{0, 1}));
        for (unsigned id : {2u, 3u, 6u})
            assert(!ir.blocks[id].joins.empty());
        auto &header = ir.operations.front();
        assert(std::string_view(header.name) == "compute_flow" && header.displacement == 1);
        assert(std::ranges::count_if(ir.operations, [](const native::Record &op) {
                   return std::string_view(op.name) == "table" && op.table == 4;
               }) == 1);
        assert(cyclic.route == Route::Metal && cyclic.flowLoop && cyclic.threads == 1 && cyclic.rows == 1);
        assert(cyclic.source.contains("while (true)") && !cyclic.source.contains("switch (pc)"));
        assert(cyclic.flow.size() == 1 && ir.counts.at("buffer_store_format_xyzw") == 32);
        auto &slot = cyclic.flow.front();
        assert(
            (slot.binding == native::Binding{4, 0, 4} && slot.write && slot.typed && slot.minimumBytes == 4));
        checkFlow(cyclic);
        auto plain = native::compile(bytes, {});
        assert(plain.flowLoop && plain.source == cyclic.source && plain.source.contains("specialized"));
    }
    auto textureFlow = [&](const char *prefix, bool fp32, unsigned table,
                           std::initializer_list<std::pair<unsigned, bool>> textures) {
        auto bytes = load(prefix);
        native::Coverage ir;
        auto k = native::compile(bytes, {}, native::Reduction::Direct, &ir);
        assert(ir.validSSA() && ir.validSites() && ir.blocks.size() == (fp32 ? 3 : 1));
        assert(k.route == Route::Metal && k.isFlow() && k.threads == 8 && k.rows == 8);
        assert(!k.flowLoop && k.flowFP32 == fp32 && k.flowTextures.size() == textures.size());
        assert(k.source.contains("specialized") && k.source == native::compile(bytes, {}).source);
        if (fp32) {
            // Two scalar loads share one CBV. The final pair at +24 requires 32 bytes.
            assert(k.flow.size() == 1);
            auto &cbv = k.flow.front();
            assert((cbv.binding == native::Binding{4, 64, 0} && !cbv.write && !cbv.typed &&
                    cbv.minimumBytes == 32));
        } else {
            assert(k.flow.empty());
        }
        size_t i = 0;
        for (auto [offset, write] : textures) {
            auto &slot = k.flowTextures[i++];
            assert((slot.binding == native::Binding{table, offset, 4}));
            assert(slot.write == write && slot.typed && slot.minimumBytes == 0);
        }
        checkFlow(k);
    };
    // Texture slots follow first use, independently of the buffer slot numbering.
    textureFlow("16a299aaa23d", false, 5, {{0, false}, {64, true}, {32, true}});
    textureFlow("f4ec8e2b4d24", false, 5, {{96, true}, {32, true}, {64, true}, {0, true}});
    textureFlow("40652a3ede00", true, 4, {{0, false}, {32, true}});
    {
        // The straight-line specialization fails on coordinate arithmetic. General flow
        // must keep the original 25 taps and lower both three-input extrema.
        auto bytes = load("773e5dd5d74e");
        native::Coverage ir;
        auto k = native::compile(bytes, {}, native::Reduction::Direct, &ir);
        assert(k.isFlow() && k.flowFP32 && !k.flowLoop && ir.rejection.empty());
        assert(ir.validSSA() && ir.validSites() && ir.blocks.size() == 1);
        assert(k.threads == 8 && k.rows == 8 && k.flow.empty() && k.flowTextures.size() == 2);
        assert(ir.counts.at("image_load") == 25 && ir.counts.at("v_min3_f32") == 4 &&
               ir.counts.at("v_max3_f32") == 3);
        assert(k.source.starts_with("// native:math-safe") && k.source.contains(" = fpMin3(") &&
               k.source.contains(" = fpMax3("));
        assert(k.source == native::compile(bytes, {}).source);
        checkFlow(k);
    }
    auto checkInitializer = [&](const char *id, unsigned lanes, unsigned bytes, unsigned params) {
        auto code = load(id);
        native::Coverage flow;
        auto init = native::compile(code, {}, native::Reduction::Direct, &flow);
        assert(init.initializer && flow.validSites() && flow.validSSA());
        assert(init.source == native::compile(code, {}).source);
        assert(init.accepts(lanes, 0, bytes, params));
        assert(!init.accepts(lanes, 0, bytes - 1, params));
        assert(!init.accepts(lanes * 2, 0, bytes * 2, params));
        assert(native::compile(code, {}, native::Reduction::Group).route == Route::Fallback);
    };
    checkInitializer("da72acbf805a", 32, 24, 0);
    checkInitializer("a13866a15dcd", 1, 176, 0);
    checkInitializer("a80558ee7a6a", 1, 16, 4);
    auto guarded = native::compile(load("05e074ad67"), {});
    assert(guarded.guarded && guarded.accepts(256, 0, 1024, 60));
    assert(!guarded.accepts(256, 0, 1024, 59));
    assert(guarded.indirectSource.empty());
    auto sum = load("61d8a116e5");
    uint32_t roots[9] = {0, 0, 0, 0, 0, 55, 3, 0, 4};
    for (auto mode : {native::Reduction::Direct, native::Reduction::SIMD, native::Reduction::Group}) {
        auto reduction = native::compile(sum, roots, mode);
        assert(reduction.accepts(64, 256, 16) && !reduction.accepts(64, 256, 15));
        assert(!reduction.accepts(64, 255, 16));
        assert(reduction.source.contains("threadgroup_barrier") == (mode == native::Reduction::Group));
    }
    for (auto mode : {native::Reduction::Tiled, native::Reduction::Tiled8})
        assert(native::compile(sum, roots, mode).route == Route::Fallback);
    auto packed = native::compile(sum, roots, native::Reduction::Packed);
    assert(packed.packed && packed.accepts(256, 1024, 16));
    assert(!packed.accepts(64, 1024, 16) && !packed.accepts(256, 1023, 16));
    uint32_t atomicRoots[] = {0, 0, 0, 0, 0, 16};
    auto increment = load("f6678ddd3d0a");
    auto atomic = native::compile(increment, atomicRoots);
    assert(atomic.single && !atomic.guarded && atomic.atomicBytes == 68);
    assert(atomic.indirectSource.empty());
    assert(atomic.accepts(1, 0, 68, 4) && !atomic.accepts(2, 0, 68, 4));
    assert(!atomic.accepts(1, 0, 67, 4) && !atomic.accepts(1, 0, 68, 3));
    for (auto mode : {native::Reduction::SIMD, native::Reduction::Group, native::Reduction::Tiled})
        assert(native::compile(increment, atomicRoots, mode).route == Route::Fallback);
    roots[6] = UINT32_MAX;
    assert(native::compile(sum, roots).route == Route::Fallback);
    assert(native::compile(quad, constants, native::Reduction::SIMD).route == Route::Fallback);
    auto mip = native::compile(load("1d877ce3d6"), {});
    uint32_t scale[] = {std::bit_cast<uint32_t>(0.125f), std::bit_cast<uint32_t>(0.125f), 0, 0};
    std::array<float, 64> grid{};
    for (unsigned i = 0; i <= 1024; ++i) {
        grid.fill(i / 1024.f);
        assert(mip.acceptsMip(8, 8, scale, grid));
        auto bits = std::bit_cast<uint32_t>(grid.front());
        for (auto adjacent : {bits - 1, bits + 1}) {
            grid[i % grid.size()] = std::bit_cast<float>(adjacent);
            assert(!mip.acceptsMip(8, 8, scale, grid));
        }
    }
    grid.fill(0);
    assert(!mip.acceptsCenters(8, 8, 1, scale));
    assert(!mip.acceptsMip(8, 8, scale, std::span(grid).first(63)));
    for (auto invalid : {-0.f, -1.f, 0x1p-24f, 1.5f, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity(), std::numeric_limits<float>::denorm_min()}) {
        grid[0] = invalid;
        assert(!mip.acceptsMip(8, 8, scale, grid));
    }
    auto rgbMip = native::compile(load("de525ef36c"), {});
    std::array<float, 256> rgbaQ10{};
    assert(rgbMip.mipChannels == 3 && rgbMip.acceptsMip(8, 8, scale, rgbaQ10));
    assert(!rgbMip.acceptsMip(8, 8, scale, grid) && !mip.acceptsMip(8, 8, scale, rgbaQ10));
    assert((rgbMip.channels == std::array<unsigned, 4>{0, 1, 2, 0}));
    rgbaQ10.back() = -0.f;
    assert(!rgbMip.acceptsMip(8, 8, scale, rgbaQ10));
    auto arrayMip = native::compile(load("42dc39712917"), {});
    std::array<float, 512> slices{};
    assert(arrayMip.array && arrayMip.mipChannels == 3 && arrayMip.acceptsMip(8, 8, scale, slices, 2));
    assert(!arrayMip.acceptsMip(8, 8, scale, slices) && !rgbMip.acceptsMip(8, 8, scale, slices, 2));
    slices.back() = 0.1f;
    assert(!arrayMip.acceptsMip(8, 8, scale, slices, 2));
    auto three = native::compile(load("567be080f575"), {});
    uint32_t wideScale[] = {std::bit_cast<uint32_t>(1.f / 16), std::bit_cast<uint32_t>(1.f / 8), 0, 0};
    std::array<float, 128> wide{};
    assert(three.quarterSize.step == 4 && three.acceptsMip(16, 8, wideScale, wide, 1, 32));
    assert(!three.acceptsMip(16, 8, wideScale, wide, 1, 64));
    assert(!three.acceptsMip(16, 8, wideScale, wide));
    auto four = native::compile(load("abf6be71893a"), {});
    assert(four.eighthSize.step == 4 && four.acceptsMip(16, 8, wideScale, wide, 1, 32));
    assert(three.mipTail.empty() && !four.mipTail.empty());
    grid.fill(1.f);
    assert(!three.acceptsMip(8, 8, scale, grid, 1, 32));
    auto trail = native::compile(load("d38c615b0678"), {});
    uint32_t reciprocal[] = {std::bit_cast<uint32_t>(1.f / 32)};
    std::array<float, 32 * 32 * 4> trailTexels{};
    assert(trail.sourceMip == 3 &&
           trail.acceptsMip(32, 32, reciprocal, trailTexels, 1, 32, {3, 0, 4, 256, 256}));
    assert(!trail.acceptsMip(32, 32, reciprocal, trailTexels, 1, 32));
    assert(!trail.acceptsMip(32, 32, reciprocal, trailTexels, 1, 32, {2, 0, 4, 256, 256}));
    assert(!trail.acceptsMip(32, 32, reciprocal, trailTexels, 1, 32, {3, 0, 3, 256, 256}));
    assert(!trail.acceptsMip(32, 32, reciprocal, trailTexels, 1, 32, {3, 1, 4, 256, 256}));
    assert(!trail.acceptsMip(32, 32, reciprocal, trailTexels, 1, 32, {3, 0, 4, 512, 256}));
    auto loop = load("d7b041be3f");
    auto column = native::compile(loop, {}, native::Reduction::Group);
    uint32_t params[23] = {};
    assert(column.columns && column.source.contains("threadgroup_barrier"));
    assert(column.acceptsColumns(256, 135, params));
    params[22] = 136;
    assert(!column.acceptsColumns(256, 135, params));
    assert(!column.acceptsColumns(512, 256, params));
    assert(pair(column, red).route == Route::Fallback);
    native::Coverage stats;
    auto eight = native::compile(loop, {}, native::Reduction::Tiled8);
    assert(eight.acceptsColumns(256, 136, params) && eight.source.contains("simd_sum"));
    auto tiled = native::compile(loop, {}, native::Reduction::Tiled, &stats);
    assert(tiled.columns && tiled.acceptsColumns(256, 136, params) &&
           tiled.source.contains("simd_shuffle_xor"));
    assert(tiled.source == native::compile(loop, {}, native::Reduction::Tiled).source);
    assert(stats.validSites() && stats.validSSA());
    auto &store = stats.operations.back();
    assert(store.block == 5 && std::string_view(store.name) == "image_store");
    auto &guard = stats.blocks[store.block].instructions[store.index].guard;
    guard = UINT32_MAX;
    assert(!stats.validSites());
    guard = 1;
    ++store.index; // The following site is s_endpgm, not the store.
    assert(!stats.validSites());
    store.index = UINT32_MAX;
    assert(!stats.validSites());
    assert(stats.counts.at("uniform_branches") == 2 && !stats.counts.at("lane_branches"));
    for (auto block : {0, 2}) {
        auto &node = stats.conditions.at(stats.blocks.at(block).branch);
        assert(node.uniform && node.atom == native::Condition::Atom::Uniform);
        assert(node.low == (block == 2) && node.high == (block == 0));
    }
    native::compile(load("1d449fb6a2"), {}, native::Reduction::Direct, &stats);
    assert(stats.counts.at("lane_branches") == 1 && !stats.counts.at("guarded_instructions"));
    auto &x = stats.conditions.at(stats.blocks.at(0).branch);
    auto &y = stats.conditions.at(x.high);
    assert(x.atom == native::Condition::Atom::Lane && y.atom == x.atom && x.argument != y.argument);
    assert(x.low == 1 && y.low == 1 && y.high == 0);
    auto empty = native::compile(load("60105ff94c"), {}, native::Reduction::Direct, &stats);
    assert(empty.route == Route::Fallback && stats.rejection == "front:no-body");
    auto complex = native::compile(load("6d7fe7745a"), {}, native::Reduction::Direct, &stats);
    assert(stats.blocks.size() == 878 && !stats.counts.contains("graph_error"));
    size_t instructions = 0, joins = 0;
    for (auto &block : stats.blocks) {
        instructions += block.instructions.size();
        joins += block.joins.size();
        for (auto &phi : block.joins)
            assert(phi.incoming.size() == block.predecessors.size());
    }
    assert(instructions == 8339 && joins == 4004 && stats.counts.at("dfs_back_edges") > 0);
    assert(stats.counts["blocks"] == 878 && stats.counts["instructions"] == 8339);
    assert(stats.rejection == "front:control-flow" && stats.counts["wave"] == 32);
    assert(stats.counts["phis"] > 0 && stats.counts["s_cbranch_execz"] > 0);
    auto eligible = native::compile(quad, constants, native::Reduction::Direct, &stats);
    assert(eligible.source == padded.source && stats.rejection.empty() && stats.counts["blocks"] == 1);
    assert(complex.route == Route::Fallback && complex.source.empty());
    puts("native launch, specialization and fallback checks passed");
}
