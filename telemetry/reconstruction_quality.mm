// Compare final images saved by GuestRecording. Work in display luma so the
// numbers describe visible edges, including any effects of tone mapping.
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Frame {
    uint64_t stamp;
    int width, height;
    std::vector<uint8_t> pixels;
    uint64_t number = 0;
    bool incomplete = false;
    int at(int x, int y) const {
        return pixels[y * width + x];
    }
};
Frame decode(NSString* encoded, uint64_t stamp) {
    auto data = [[NSData alloc] initWithBase64EncodedString:encoded options:0];
    auto source = data ? CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr) : nullptr;
    auto image = source ? CGImageSourceCreateImageAtIndex(source, 0, nullptr) : nullptr;
    if (source) {
        CFRelease(source);
    }
    if (!image) {
        throw std::runtime_error("invalid frame PNG");
    }
    auto w = CGImageGetWidth(image), h = CGImageGetHeight(image);
    if (w < 192 || h < 192 || w > 8192 || h > 8192 || w * h > 16 * 1024 * 1024) {
        CGImageRelease(image);
        throw std::runtime_error("unsupported image dimensions");
    }
    std::vector<uint8_t> bytes(w * h * 4);
    auto space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto ctx =
        CGBitmapContextCreate(bytes.data(), w, h, 8, w * 4, space, kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(space);
    if (!ctx) {
        CGImageRelease(image);
        throw std::runtime_error("failed to allocate bitmap context");
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
    CGContextRelease(ctx);
    CGImageRelease(image);
    Frame result{stamp, int(w), int(h), std::vector<uint8_t>(w * h)};
    for (size_t i = 0; i < w * h; ++i) {
        auto p = bytes.data() + 4 * i;
        result.pixels[i] = (54 * p[0] + 183 * p[1] + 19 * p[2] + 128) >> 8;
    }
    return result;
}
struct Presentation {
    uint64_t stamp, frame;
};
void record(const std::string& line, std::map<uint64_t, Presentation>& pending,
            std::vector<Frame>& frames, std::set<uint64_t>& incomplete) {
    auto data = [NSData dataWithBytesNoCopy:const_cast<char*>(line.data())
                                     length:line.size()
                               freeWhenDone:NO];
    NSDictionary* row = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![row isKindOfClass:NSDictionary.class]) {
        throw std::runtime_error("invalid graph record");
    }
    if ([row[@"event"] isEqual:@"pass"]) {
        auto number = [row[@"frame"] unsignedLongLongValue];
        NSString* status = row[@"status"];
        if ([status isEqual:@"deferred"] || [status isEqual:@"refused"] ||
            [status isEqual:@"failed"] || [row[@"command_status"] isEqual:@"failed"]) {
            incomplete.insert(number);
        }
        if (row[@"frame_image"]) {
            pending [[row[@"pass"] unsignedLongLongValue]] = {[row[@"ts_ns"] unsignedLongLongValue],
                                                              number};
        }
        return;
    }
    if (![row[@"event"] isEqual:@"image"]) {
        return;
    }
    auto it = pending.find([row[@"pass"] unsignedLongLongValue]);
    if (it == pending.end()) {
        return;
    }
    frames.push_back(decode(row[@"png"], it->second.stamp));
    frames.back().number = it->second.frame;
    pending.erase(it);
}
std::vector<Frame> load(const char* path) {
    std::ifstream input(path);
    std::vector<Frame> frames;
    std::map<uint64_t, Presentation> pending;
    std::set<uint64_t> incomplete;
    std::string line;
    while (std::getline(input, line)) {
        if (line.contains("\"frame_image\"") || line.starts_with("{\"event\":\"image\"") ||
            line.contains("\"deferred\"") || line.contains("\"refused\"") ||
            line.contains("\"failed\"")) {
            @autoreleasepool {
                record(line, pending, frames, incomplete);
            }
        }
    }
    if (!input.eof() || frames.size() < 2 || !pending.empty()) {
        throw std::runtime_error("expected a frame graph with at least two complete frame images");
    }
    for (auto& frame : frames) {
        frame.incomplete = incomplete.contains(frame.number);
    }
    std::ranges::sort(frames, {}, &Frame::stamp);
    return frames;
}

constexpr int halfTile = 16;
struct Point {
    int x, y;
    Point operator+(Point b) const {
        return {x + b.x, y + b.y};
    }
};
int error(const Frame& a, Point p, const Frame& b, Point q) {
    int sum = 0;
    for (int j = -halfTile; j < halfTile; j += 4) {
        for (int i = -halfTile; i < halfTile; i += 4) {
            sum += std::abs(a.at(p.x + i, p.y + j) - b.at(q.x + i, q.y + j));
        }
    }
    return sum;
}
// A walk is time-based. Two runs can advance at different rates. Align
// textured 32-pixel blocks independently and discard unrecognizable regions.
Point align(const Frame& a, Point p, const Frame& b) {
    auto best = p;
    int cost = error(a, p, b, p);
    for (int step : {4, 2, 1}) {
        int radius = step == 4 ? 24 : 2 * step;
        auto center = best;
        for (int y = -radius; y <= radius; y += step) {
            for (int x = -radius; x <= radius; x += step) {
                auto q = center + Point{x, y};
                int test = error(a, p, b, q);
                if (test < cost) {
                    cost = test;
                    best = q;
                }
            }
        }
    }
    return best;
}
int edge(const Frame& f, Point p) {
    return std::abs(f.at(p.x + 1, p.y) - f.at(p.x - 1, p.y)) +
           std::abs(f.at(p.x, p.y + 1) - f.at(p.x, p.y - 1));
}
struct Measurements {
    uint64_t tiles = 0, matched = 0, pixels = 0, changed = 0, history = 0;
    double mae = 0, gradients = 0, reference = 0, edgeError = 0, previousError = 0;
    void sample(const Frame& ref, Point r, const Frame& test, Point p, const Frame* prev) {
        int v = test.at(p.x, p.y), expected = ref.at(r.x, r.y);
        int a = edge(ref, r), b = edge(test, p);
        ++pixels;
        mae += std::abs(v - expected);
        gradients += b;
        reference += a;
        edgeError += std::abs(b - a);
        if (!prev) {
            return;
        }
        // A trailing-edge indicator. It can also respond to differing
        // motion, animation, lighting or a bad match between the captures.
        int last = prev->at(p.x, p.y);
        if (a <= 8 && std::abs(last - expected) >= 32) {
            ++changed;
            history += std::abs(v - last) < std::abs(v - expected);
        }
    }
    void tile(const Frame& ref, const Frame& test, const Frame* prev, Point p) {
        ++tiles;
        auto r = align(test, p, ref);
        if (error(test, p, ref, r) > 64 * 14) {
            return;
        }
        ++matched;
        for (int y = -halfTile; y < halfTile; ++y) {
            for (int x = -halfTile; x < halfTile; ++x) {
                sample(ref, r + Point{x, y}, test, p + Point{x, y}, prev);
            }
        }
    }
    // Estimate temporal instability separately within a run. Local integer
    // motion compensation leaves real subpixel changes in this statistic.
    void temporal(const Frame& test, const Frame& prev, Point p) {
        auto q = align(test, p, prev);
        if (error(test, p, prev, q) > 64 * 14) {
            return;
        }
        for (int y = -halfTile; y < halfTile; ++y) {
            for (int x = -halfTile; x < halfTile; ++x) {
                previousError += std::abs(test.at(p.x + x, p.y + y) - prev.at(q.x + x, q.y + y));
                ++previousPixels;
            }
        }
    }
    void measure(const Frame& ref, const Frame& test, const Frame* prev, Point p) {
        tile(ref, test, prev, p);
        if (prev) {
            temporal(test, *prev, p);
        }
    }
    uint64_t previousPixels = 0;
    void report(const char* region) const {
        auto ratio = [](double n, double d) { return d ? n / d : NAN; };
        std::printf("%s matched=%llu/%llu luma_mae=%.3f edge_mae=%.3f contrast_ratio=%.3f "
                    "motion_residual=%.3f history_like=%llu/%llu\n",
                    region, matched, tiles, ratio(mae, pixels), ratio(edgeError, pixels),
                    ratio(gradients, reference), ratio(previousError, previousPixels), history,
                    changed);
    }
};
using Regions = std::array<Measurements, 3>;
void accumulate(Regions& rows, const Frame& ref, const Frame& test, const Frame* prev) {
    for (int y = 64; y + 64 < test.height; y += 32) {
        for (int x = 64; x + 64 < test.width; x += 32) {
            if (y < test.height / 6 && x < test.width / 5) {
                continue;
            }
            rows[0].measure(ref, test, prev, {x, y});
            if (y > test.height / 3 && y < 2 * test.height / 3 && x > test.width / 2) {
                rows[1].measure(ref, test, prev, {x, y});
            }
            if (x > test.width / 5 && x < test.width / 2) {
                rows[2].measure(ref, test, prev, {x, y});
            }
        }
    }
}
struct Window {
    size_t first = 1, count = SIZE_MAX;
    static size_t number(std::string_view text) {
        size_t n = 0;
        auto end = text.data() + text.size();
        auto result = std::from_chars(text.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end || n == 0) {
            throw std::runtime_error("expected a positive frame index or count");
        }
        return n;
    }
    std::span<const Frame> select(std::span<const Frame> frames) const {
        if (first >= frames.size() || count < 2) {
            throw std::runtime_error("comparison needs at least two frames in each window");
        }
        auto tail = frames.subspan(first - 1);
        auto window = tail.first(std::min(count, tail.size()));
        for (const auto& frame : window) {
            if (frame.incomplete) {
                throw std::runtime_error("incomplete rendering in frame " +
                                         std::to_string(frame.number) +
                                         ". Check deferred, refused or failed passes.");
            }
        }
        return window;
    }
};
void compare(std::span<const Frame> ref, std::span<const Frame> test) {
    auto valid = [&](const Frame& f) {
        return f.width == ref.front().width && f.height == ref.front().height;
    };
    if (!std::ranges::all_of(ref, valid) || !std::ranges::all_of(test, valid)) {
        throw std::runtime_error("capture dimensions differ");
    }
    Regions rows{};
    size_t pairs = 0;
    for (size_t i = 0; i < test.size(); ++i) {
        auto& current = test[i];
        auto elapsed = current.stamp - test.front().stamp;
        if (elapsed > ref.back().stamp - ref.front().stamp) {
            break;
        }
        auto distance = [&](const Frame& f) {
            return std::abs(double(f.stamp - ref.front().stamp) - double(elapsed));
        };
        auto& other = *std::ranges::min_element(ref, {}, distance);
        auto prev = i ? &test[i - 1] : nullptr;
        ++pairs;
        accumulate(rows, other, current, prev);
    }
    std::printf("reference=%zu candidate=%zu pairs=%zu size=%dx%d\n", ref.size(), test.size(),
                pairs, test.front().width, test.front().height);
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i].report(std::array{"scene", "skyline", "foreground"}[i]);
    }
}
void selfTest() {
    Frame a{1, 192, 192, std::vector<uint8_t>(192 * 192)};
    for (int y = 0; y < 192; ++y) {
        for (int x = 0; x < 192; ++x) {
            a.pixels[y * 192 + x] = uint8_t(x * 29 + y * 17 + x * y);
        }
    }
    Frame b = a;
    for (int y = 0; y < 192; ++y) {
        for (int x = 0; x < 188; ++x) {
            b.pixels[y * 192 + x + 4] = a.at(x, y);
        }
    }
    std::array<Frame, 3> samples{};
    auto last = Window{2, 5}.select(samples);
    if (last.size() != 2 || last.data() != samples.data() + 1) {
        throw std::runtime_error("comparison window mismatch");
    }
    samples.front().incomplete = true;
    Window{2, 2}.select(samples);
    bool rejected = false;
    try {
        Window{1, 2}.select(samples);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    if (!rejected) {
        throw std::runtime_error("incomplete rendering was accepted for comparison");
    }
    Measurements m;
    m.tile(a, b, &a, {96, 96});
    m.temporal(b, a, {96, 96});
    if (m.matched != 1 || !m.pixels || !m.previousPixels || m.mae || m.edgeError ||
        m.previousError) {
        throw std::runtime_error("synthetic four-pixel alignment failed");
    }
}
} // namespace
int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
                selfTest();
            } else if (argc == 3 || argc == 6) {
                Window ref, test;
                if (argc == 6) {
                    ref.first = Window::number(argv[3]);
                    test.first = Window::number(argv[4]);
                    ref.count = test.count = Window::number(argv[5]);
                }
                auto source = load(argv[1]), candidate = load(argv[2]);
                compare(ref.select(source), test.select(candidate));
            } else {
                throw std::runtime_error(
                    "usage: reconstruction-quality REFERENCE.jsonl CANDIDATE.jsonl "
                    "[REFERENCE_FIRST CANDIDATE_FIRST COUNT]");
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    return 0;
}
