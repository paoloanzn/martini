#pragma once
#include "resource_footprints.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_set>
#include <variant>
#include <vector>
#ifdef __OBJC__
#import <Metal/Metal.h>
#endif
namespace martini::xbox {
struct GraphicsObject;
// Neutral sampler values use D3D addressing (3 = clamp) and the console
// filter fields (0 = point, 1 = linear, mip 1 = point, mip 2 = linear).
struct SamplerDesc {
    uint32_t min = 0, mag = 0, mip = 1, reduction = 0;
    std::array<uint32_t, 3> address{3, 3, 3};
    uint32_t border = 0, anisotropy = 1;
    std::optional<uint32_t> compare;
    float lodMin = 0, lodMax = std::numeric_limits<float>::max();
};
// gfx.rs::transfer_need. A partial final block counts as a full storage
// element, but the last row and the final slice need no trailing padding.
constexpr std::optional<size_t> transferNeed(Element format, std::array<size_t, 3> dims,
                                             size_t rowPitch, size_t slicePitch, size_t length) {
    auto [width, height, depth] = dims;
    if (!format.bytes || !format.block || !width || !height || !depth) {
        return {};
    }
    auto blocks = 1 + (width - 1) / format.block;
    if (blocks > rowPitch / format.bytes) {
        return {};
    }
    auto row = blocks * format.bytes;
    auto image = __uint128_t((height - 1) / format.block) * rowPitch + row;
    if (image > length || (depth > 1 && image > slicePitch)) {
        return {};
    }
    auto total = __uint128_t(depth - 1) * slicePitch + image;
    if (total > length) {
        return {};
    }
    return size_t(total);
}
struct PackedTexture {
    std::vector<std::vector<uint8_t>> pieces;
    size_t bytes = 0;
    void append(std::vector<uint8_t> piece) {
        pieces.push_back(std::move(piece));
        bytes += pieces.back().size();
    }
};
struct HeapAllocation {
    uintptr_t id;
    uint64_t bytes;
    uint32_t latest;
    bool texture;
};
struct CopyLocation {
    GraphicsObject* resource = nullptr;
    uint32_t kind = 0;
    PlacedFootprint footprint;
};
static_assert(sizeof(CopyLocation) == 48);
struct CopyEndpoint {
    std::shared_ptr<GraphicsObject> resource;
    PlacedFootprint footprint{};
    uint32_t level = 0, slice = 0;
    std::array<uint32_t, 3> origin{};
    bool buffer = false;
    bool describe(const CopyLocation& location, const ResourceDesc& desc);
    bool contains(const std::array<uint32_t, 3>& area) const;
    Element element() const;
#ifdef __OBJC__
    bool fits(id<MTLTexture> tex, MTLSize size) const;
#endif
    uint64_t imagePitch() const;
    uint64_t offset() const;
};
struct TextureCopy {
    CopyEndpoint source, dest;
    std::array<uint32_t, 3> area{}, destinationArea{};
    bool region(const uint32_t* box);
#ifdef __OBJC__
    bool encode(id<MTLBlitCommandEncoder> blit, id<MTLTexture> src, id<MTLTexture> dst,
                id<MTLBuffer> __strong& scratch) const;
#endif
  private:
    bool axis(unsigned i, Element from, Element to);
};
struct TargetRecord {
    uint32_t marker, specified;
    GraphicsObject* object;
    uint32_t words[6];
};
static_assert(sizeof(TargetRecord) == 40);
bool extendedTargetViews();
uint32_t targetStorageFormat(const ResourceDesc& desc);
bool compressedPlacement(const ResourceDesc& owner, const ResourceDesc& placed);
bool sharesPlacedTexture(const ResourceDesc& owner, const ResourceDesc& placed, bool written);
uint32_t imageViewFormat(const ResourceDesc& desc, uint32_t requested, bool comparison,
                         bool indexed = false);
struct Attachment {
    std::shared_ptr<GraphicsObject> resource;
    uint32_t format = 0, level = 0, first = 0, count = 1;
    bool validRange(const ResourceDesc& desc);
    bool subresource(const ResourceDesc&, const uint32_t*, bool);
    bool validColorSubresource(unsigned, const uint32_t*) const;
    bool describe(const TargetRecord& view, const ResourceDesc& desc);
};
// resources.rs: optional passes carry the textures themselves, not borrowed
// descriptor slots that the title may overwrite before command execution.
enum class AmbientStage { sky, keep, raise, air, alpha, hold };
using AmbientConstants =
    std::variant<std::array<uint32_t, 17>, std::array<uint32_t, 29>, std::array<uint32_t, 1>>;
template <class Texture> struct AmbientPass {
    AmbientStage stage;
    Texture image;
    std::optional<Texture> depth;
    AmbientConstants constants;
    bool gather;
    constexpr bool isSky() const {
        return stage == AmbientStage::sky;
    }
    constexpr std::string_view label() const {
        constexpr std::string_view labels[] = {"ambient_sky", "ambient_keep",  "ambient_raise",
                                               "ambient_air", "ambient_alpha", "ambient_hold"};
        return labels[static_cast<unsigned>(stage)];
    }
};
template <class Texture> struct UpscalePass {
    Texture color, depth, motion, output;
    std::array<float, 2> jitter;
    bool reset, replace, leftOut;
};
template <class Texture> struct FrameInputs {
    Texture scene;
    std::optional<std::pair<Texture, bool>> interface;
    Texture drawnOn, depth, motion;
};
struct TargetRect {
    int32_t left, top, right, bottom;
};
using ClearWords = std::array<uint32_t, 4>;
using ClearColor = std::array<double, 4>;
std::optional<uint8_t> clearByte(unsigned typedFormat, const ClearWords& words, bool fp);
std::optional<ClearColor> clearColorBits(unsigned format, const ClearWords& words, bool fp);
#ifdef __OBJC__
// A residency set does not expose indirect accesses to Metal's implicit
// hazard tracking. Chain encoders, or join the preceding barrier wave.
class EncoderOrder {
    id<MTLDevice> device_;
    id<MTLFence> single_ = nil;
    bool started_ = false;
    std::vector<id<MTLFence>> previous_, current_;

  public:
    explicit EncoderOrder(id<MTLDevice> device);
    void barrier();
    void wait(auto encoder) const {
        if (started_) {
            [encoder waitForFence:single_];
        }
        for (auto fence : previous_) {
            [encoder waitForFence:fence];
        }
    }
    void finish(auto encoder) {
        if (auto fence = next()) {
            [encoder updateFence:fence];
        }
        [encoder endEncoding];
    }
    void wait(id<MTLRenderCommandEncoder> encoder) const;
    void finish(id<MTLRenderCommandEncoder> encoder);

  private:
    id<MTLFence> next();
};
#endif
struct ClearTarget {
    Attachment view;
    std::array<double, 4> color{};
    uint32_t flags = 0;
    float depth = 0;
    uint8_t stencil = 0;
    // A UAV clear on depth writes the corresponding writable colour plane.
    std::optional<unsigned> twinPlane;
    std::vector<TargetRect> rects;
#ifdef __OBJC__
    // The attachment is renderable and no part of it lies outside the clear.
    bool covers(id<MTLTexture> texture) const;
    bool encode(id<MTLCommandBuffer> command, id<MTLTexture> texture, EncoderOrder& order) const;
#endif
};
// The console starts work in order and waits only where the title asks. Giving
// every draw and dispatch its own Metal encoder instead makes an Apple GPU store
// and reload whole tiles between two draws, and drain between two dispatches.
//
// This decides what may share an encoder. Pending work always runs in the order
//   compute, one render pass, clears not yet absorbed by a pass
// so a dispatch may join the compute group ahead of a pass that is still open.
// D3D12 leaves work between two barriers unordered, except for the attachments
// of successive draws, which one render pass keeps in order. Everything else
// that could observe a different order submits the pending work first.
class PassPlanner {
  public:
    using Texture = const void*;
    using Table = std::unordered_set<Texture>;
    struct Access {
        // Named by a descriptor of this work, for reading or writing.
        std::vector<Texture> textures{};
        // All that a computed heap index could name. The title must place a
        // barrier between writing such a texture and reading it this way.
        std::vector<std::shared_ptr<const Table>> tables{};
        // The shader writes memory or textures itself.
        bool stores = false;
        bool names(Texture texture) const {
            return std::ranges::find(textures, texture) != textures.end();
        }
        bool reaches(Texture texture) const {
            return std::ranges::any_of(tables, [&](auto& t) { return t->contains(texture); });
        }
    };
    static constexpr size_t depthSlot = 8, stencilSlot = 9;
    struct Target {
        Texture view = nullptr, texture = nullptr;
        bool written = false;
    };
    struct Targets {
        std::array<Target, 10> slots{};
        // The attachment's full extent is drawn, so its load can clear it.
        bool whole = false;
        uint64_t layers = 0, samples = 0;
        bool holds(Texture texture) const {
            return std::ranges::find(slots, texture, &Target::texture) != slots.end();
        }
        void write(Texture texture) {
            for (auto& slot : slots) {
                slot.written |= slot.texture == texture;
            }
        }
        bool matches(const Targets& other) const {
            return layers == other.layers && samples == other.samples &&
                   std::ranges::equal(slots, other.slots, {}, &Target::view, &Target::view);
        }
    };
    struct Clear {
        unsigned id;
        Texture view, texture;
        // Bits of depth (1) and stencil (2), or zero for colour.
        unsigned planes;
        uint64_t layers;
        // Covers the whole view, so an attachment load can replace it.
        bool foldable;
        uint64_t epoch = 0;
    };
    struct Step {
        // Encode what is pending, then the early clears, then this work.
        bool submit = false;
        // A draw starts a new pass. A dispatch waits for the ones before it.
        bool begin = false;
        std::vector<unsigned> early{};
        // Clears that become the load action of the new pass.
        std::vector<unsigned> folded{};
        uint64_t oldest = UINT64_MAX;
    };

  private:
    struct Pass {
        Targets targets;
        // The first draw, and the oldest clear that its load actions absorbed.
        uint64_t first, oldest;
        std::array<bool, 10> sampled{};
        std::vector<std::shared_ptr<const Table>> tables{};
        bool stores = false;
    };
    uint64_t epoch_ = 0;
    std::optional<Pass> pass_;
    std::optional<uint64_t> compute_;
    std::vector<Clear> clears_;

    bool observes(const Access& access, const Clear& clear) const {
        return access.names(clear.texture) ||
               (clear.epoch < epoch_ && access.reaches(clear.texture));
    }
    // An earlier draw of the pass reads the attachment from memory. Its tiles
    // may be stored before a neighbouring tile of that draw has run.
    bool overwritesSampled(const Targets& targets, size_t slot, bool barrier) const {
        auto& target = targets.slots[slot];
        if (!target.written || pass_->targets.slots[slot].written) {
            return false;
        }
        auto reaches = [&](auto& table) { return table->contains(target.texture); };
        return pass_->sampled[slot] || (barrier && std::ranges::any_of(pass_->tables, reaches));
    }
    bool joins(const Targets& targets, const Access& access) const {
        if (!pass_ || !targets.matches(pass_->targets)) {
            return false;
        }
        if (pass_->first < epoch_ && (access.stores || pass_->stores)) {
            return false;
        }
        bool barrier = pass_->oldest < epoch_;
        for (size_t i = 0; i < targets.slots.size(); ++i) {
            auto& drawn = pass_->targets.slots[i];
            bool reads = access.names(drawn.texture) || (barrier && access.reaches(drawn.texture));
            if ((drawn.written && reads) || overwritesSampled(targets, i, barrier)) {
                return false;
            }
        }
        return true;
    }
    static bool folds(const Clear& clear, const Targets& targets) {
        auto same = [&](size_t slot) { return targets.slots[slot].view == clear.view; };
        if (!clear.foldable || !targets.whole || clear.layers != targets.layers) {
            return false;
        }
        if (clear.planes) {
            return (!(clear.planes & 1) || same(depthSlot)) &&
                   (!(clear.planes & 2) || same(stencilSlot));
        }
        return std::ranges::count(targets.slots, clear.view, &Target::view) == 1 &&
               !same(depthSlot);
    }
    // Clears of one texture stay in order. They become load actions together
    // or not at all, because a pass cannot start with one and end with another.
    void settle(Step& step, Targets* targets, const Access& access) {
        std::vector<Clear> kept;
        for (auto& clear : clears_) {
            bool drawn = targets && targets->holds(clear.texture);
            if (!drawn && !observes(access, clear)) {
                kept.push_back(clear);
                continue;
            }
            bool fold =
                drawn && !observes(access, clear) && std::ranges::all_of(clears_, [&](auto& other) {
                    return other.texture != clear.texture || folds(other, *targets);
                });
            (fold ? step.folded : step.early).push_back(clear.id);
            if (fold) {
                step.oldest = std::min(step.oldest, clear.epoch);
                targets->write(clear.texture);
            }
        }
        clears_ = std::move(kept);
    }
    bool touches(const Targets* targets, const Access& access) const {
        return std::ranges::any_of(clears_, [&](auto& clear) {
            return (targets && targets->holds(clear.texture)) || observes(access, clear);
        });
    }
    void add(const Targets& targets, const Access& access) {
        for (size_t i = 0; i < targets.slots.size(); ++i) {
            auto& slot = targets.slots[i];
            pass_->targets.slots[i].written |= slot.written;
            pass_->sampled[i] = pass_->sampled[i] || (slot.texture && access.names(slot.texture));
        }
        pass_->stores |= access.stores;
        for (auto& table : access.tables) {
            if (std::ranges::find(pass_->tables, table) == pass_->tables.end()) {
                pass_->tables.push_back(table);
            }
        }
    }
    // Without a barrier since the pass began, no draw in it can depend on this
    // dispatch, or the reverse. Textures named outright are checked regardless.
    bool precedesPass(const Access& access) const {
        if (!pass_) {
            return true;
        }
        return pass_->oldest == epoch_ && std::ranges::none_of(access.textures, [&](auto t) {
                   return pass_->targets.holds(t);
               });
    }

  public:
    void barrier() {
        ++epoch_;
    }
    bool pending() const {
        return pass_ || compute_;
    }
    Step draw(const Targets& targets, const Access& access) {
        Step step;
        if (touches(&targets, access) || !joins(targets, access)) {
            auto drawn = targets;
            settle(step, &drawn, access);
            step.begin = true;
            step.submit = pass_ || (compute_ && !step.early.empty());
            if (step.submit) {
                compute_.reset();
            }
            pass_ = Pass{drawn, epoch_, std::min(epoch_, step.oldest)};
        }
        add(targets, access);
        return step;
    }
    Step dispatch(const Access& access) {
        Step step;
        if (touches(nullptr, access) || !precedesPass(access)) {
            settle(step, nullptr, access);
            step.submit = pending();
            submitted();
        }
        step.begin = compute_ && *compute_ < epoch_;
        compute_ = epoch_;
        return step;
    }
    void clear(Clear clear) {
        clear.epoch = epoch_;
        clears_.push_back(clear);
    }
    // Pending compute and draws were encoded. Clears may still wait.
    void submitted() {
        pass_.reset();
        compute_.reset();
    }
    // Something outside the planner is about to look at the textures.
    std::vector<unsigned> takeClears() {
        std::vector<unsigned> ids;
        for (auto& clear : clears_) {
            ids.push_back(clear.id);
        }
        clears_.clear();
        return ids;
    }
};
#ifdef __OBJC__
MTLPixelFormat pixelFormat(uint32_t format);
NSUInteger linearAlignment(id<MTLDevice> device, MTLPixelFormat format);
id<MTLTexture> textureOverMemory(id<MTLBuffer> buffer, size_t offset, const ResourceDesc& desc,
                                 size_t rowPitch);
Element textureBlock(MTLPixelFormat format);
bool integerFormat(MTLPixelFormat format);
bool depthFormat(MTLPixelFormat format);
bool colorCastable(MTLPixelFormat source, MTLPixelFormat requested);
bool canView(MTLPixelFormat source, MTLPixelFormat requested);
// Both directions use the same bit-preserving plane blits: a depth target with
// writable colour planes, or a colour source sampled through a comparison SRV.
struct DepthTwin {
    enum Side : uint8_t { both, depth, color };
    Side primary = depth;
    std::atomic<Side> newer = depth;
    id<MTLTexture> target = nil;
    std::array<id<MTLTexture>, 2> planes{};
    uint64_t bytes = 0;
    static uint32_t planeFormat(MTLPixelFormat depth, unsigned plane);
    static uint32_t viewFormat(MTLPixelFormat depth, unsigned plane, unsigned requested);
    static bool preserveView();
    bool create(id<MTLTexture> texture, MTLPixelFormat comparison);
    MTLSize size(NSUInteger mip = 0) const;
    bool needsCopy(Side side) const {
        auto latest = newer.load();
        return latest != both && latest != side;
    }
    bool synchronize(id<MTLBlitCommandEncoder> blit, Side side, id<MTLBuffer> __strong& scratch);

  private:
    void copyPlane(id<MTLBlitCommandEncoder> blit, id<MTLBuffer> scratch, Side side, NSUInteger mip,
                   NSUInteger slice, unsigned plane) const;
};
MTLBlitOption depthPlane(id<MTLTexture> texture);
id<MTLTexture> newTexture(id<MTLDevice> device, const ResourceDesc& desc, uint32_t format);
#endif
} // namespace martini::xbox
