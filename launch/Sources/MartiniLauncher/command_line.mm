#include "metal_graphics/queue_dependencies.hpp"
#include "metal_graphics/render_pipeline.hpp"
#import "presentation/metal_window.h"
#import "presentation/present_planes.hpp"
#include "shader_translation/dxbc.hpp"
#import "telemetry/frame_events.hpp"
#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/mouse_look.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

// AppKit's default Quit can destroy input state while guest workers still
// access it. Use the same shutdown path as the close button instead.
@interface MartiniGuestQuit : NSObject <NSApplicationDelegate>
@property(nonatomic, weak) NSWindow* window;
@end
@implementation MartiniGuestQuit
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)sender {
    [self.window close];
    return NSTerminateCancel;
}
@end

namespace {
// Give the standalone executable its own system Metal library cache. The
// route sandbox can then grant writes there, never to the shared CLI cache.
__attribute__((section("__TEXT,__info_plist"), used)) constexpr char bundle[] =
    R"(<plist version="1.0"><dict><key>CFBundleIdentifier</key><string>org.martini</string></dict></plist>)";
using namespace martini;
namespace fs = std::filesystem;
using Args = std::span<char*>;
constexpr auto usage =
    "usage: martini [--frames N] [--window | --verify] [--telemetry off|light|deep --jsonl PATH] "
    "[--gpu-capture PATH.gputrace]\n       martini capabilities | pipelines [--window] | "
    "shader-info "
    "FILE_OR_DIRECTORY\n  "
    "     martini guest IMAGE TRANSLATED_UNIT [DLL_UNITS] [--title-data DIR] [--seconds N] "
    "[--window] [--collect-seconds N] [--unimplemented trap|zero] "
    "[--telemetry off|light|deep "
    "--jsonl "
    "PATH] | link-dlls IMAGE DLL_UNITS"
    " | probe-dlls IMAGE DLL_UNITS";
std::string_view take(Args& args) {
    if (args.empty()) {
        throw std::runtime_error(usage);
    }
    std::string_view value = args.front();
    args = args.subspan(1);
    return value;
}
Mode mode(std::string_view option) {
    if (option == "off") {
        return Mode::off;
    }
    if (option == "light") {
        return Mode::light;
    }
    if (option == "deep") {
        return Mode::deep;
    }
    throw std::runtime_error(usage);
}
unsigned positive(std::string_view text) {
    unsigned n = 0;
    auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (error != std::errc{} || ptr != text.data() + text.size() || !n) {
        throw std::runtime_error("invalid frame count");
    }
    return n;
}
RenderOptions parse(Args args) {
    RenderOptions options;
    while (!args.empty()) {
        auto key = take(args);
        if (key == "--frames") {
            options.frames = positive(take(args));
        } else if (key == "--window") {
            options.windowed = true;
        } else if (key == "--verify") {
            options.verify = true;
        } else if (key == "--telemetry") {
            options.mode = mode(take(args));
        } else if (key == "--jsonl") {
            options.report = take(args);
        } else if (key == "--gpu-capture") {
            options.capture = take(args);
        } else {
            throw std::runtime_error(usage);
        }
    }
    if (options.mode != Mode::off && options.report.empty()) {
        throw std::runtime_error("telemetry requires --jsonl PATH");
    }
    return options;
}
int capabilities() {
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) {
        throw std::runtime_error("no Metal device");
    }
    auto info = describe(device);
    std::cout << device.name.UTF8String
              << " recommended_bytes=" << device.recommendedMaxWorkingSetSize << '\n';
    for (id<MTLCounterSet> set in device.counterSets) {
        std::cout << "counter_set=" << set.name.UTF8String;
        for (id<MTLCounter> counter in set.counters) {
            std::cout << " " << counter.name.UTF8String;
        }
        std::cout << '\n';
    }
    auto report = [](const char* name, bool supported) {
        std::cout << name << '=' << (supported ? "available" : "missing") << '\n';
    };
    report("timestamps", info.timestamps);
    report("statistics", info.statistics);
    report("utilization", info.utilization);
    report("stage", info.stageSampling);
    report("dispatch", info.dispatchSampling);
    report("draw", info.drawSampling);
    report("blit", info.blitSampling);
    report("GPU_capture", info.capture);
    return 0;
}
struct Corpus {
    size_t files = 0, containers = 0, programs = 0, errors = 0;
    void inspect(const fs::path& path) {
        ++files;
        std::ifstream input(path, std::ios::binary);
        const auto size = fs::file_size(path);
        if (size > 256ULL << 20) {
            throw std::runtime_error("oversized shader");
        }
        std::vector<uint8_t> data(size);
        if (!input.read(reinterpret_cast<char*>(data.data()), size)) {
            throw std::runtime_error("unreadable shader");
        }
        try {
            auto container = shader::Container::parse(data);
            ++containers;
            auto* part = container.part("DXIL");
            if (!part) {
                part = container.part("ACCC");
            }
            if (part) {
                programs += shader::programs(part->data).size();
            }
        } catch (const shader::Error&) {
            ++errors;
        }
    }
};
int shaderInfo(const fs::path& path) {
    Corpus corpus;
    if (fs::is_directory(path)) {
        for (const auto& item : fs::directory_iterator(path)) {
            if (item.is_regular_file() && !item.is_symlink() && item.path().extension() == ".bin" &&
                !item.path().filename().string().starts_with('.')) {
                corpus.inspect(item.path());
            }
        }
    } else {
        corpus.inspect(path);
    }
    std::cout << "files=" << corpus.files << " containers=" << corpus.containers
              << " native_programs=" << corpus.programs << " errors=" << corpus.errors << '\n';
    return corpus.errors != 0 || !corpus.files;
}
const TranslatedUnit& validateUnit(void* module, const xbox::Image& image) {
    auto* unit = static_cast<const TranslatedUnit*>(dlsym(module, "martini_unit"));
    if (!unit || !unit->entries || !unit->count || unit->count > image.size) {
        throw std::runtime_error("invalid translated module");
    }
    auto id = image.identity();
    const auto& expected = unit->identity;
    if (id.header_hash != expected.header_hash || id.timestamp != expected.timestamp ||
        id.size != expected.size) {
        throw std::runtime_error("module belongs to a different PE image");
    }
    return *unit;
}
struct Modules {
    using Handle = std::unique_ptr<void, decltype(&dlclose)>;
    std::vector<Handle> loaded;
    const TranslatedUnit& open(const xbox::Image& image, const fs::path& pe, const fs::path& path) {
        loaded.emplace_back(dlopen(fs::absolute(path).c_str(), RTLD_LOCAL | RTLD_NOW), dlclose);
        if (!loaded.back()) {
            throw std::runtime_error(dlerror());
        }
        auto module = loaded.back().get();
        auto* key = static_cast<const char*>(dlsym(module, "martini_inputs"));
        if (!key) {
            throw std::runtime_error("incomplete or legacy translation: " + path.string());
        }
        const auto& unit = validateUnit(module, image);
        auto seeds = cpu::readSeeds(cpu::seedFile(path.parent_path()), cpu::imageStem(pe));
        auto expected = cpu::translationKey(image.fileBytes(), seeds, image.isDll());
        if (expected != key) {
            throw std::runtime_error("stale translation: rebuild " + path.string());
        }
        return unit;
    }
    uint32_t attachMain(xbox::Host& host, const xbox::Image& image, const fs::path& pe,
                        const fs::path& path) {
        if (std::getenv("MARTINI_DISPLAY_UNIT") || std::getenv("MARTINI_INTERIOR_UNIT") ||
            std::getenv("MARTINI_ORDERED_UNIT")) {
            throw std::runtime_error("overlays are obsolete; rebuild a single full translation");
        }
        const auto& unit = open(image, pe, path);
        host.attach({unit.entries, unit.count});
        host.trackTranslation(host.address(0), cpu::imageStem(pe),
                              cpu::seedFile(path.parent_path()));
        return unit.count;
    }
    void attach(xbox::Host& host, const fs::path& folder, const fs::path& units) {
        for (const auto& item : fs::directory_iterator(folder)) {
            auto name = item.path().filename().string();
            for (char& c : name) {
                if (c >= 'A' && c <= 'Z') {
                    c = char(c + 32);
                }
            }
            if (!name.ends_with(".dll") || item.is_symlink() || !item.is_regular_file()) {
                continue;
            }
            auto lib = xbox::Image::open(item.path());
            auto& guest = open(lib, item.path(), units / (name + ".dylib"));
            auto base = host.addLibrary(name, lib, {guest.entries, guest.count});
            host.trackTranslation(base, cpu::imageStem(item.path()), cpu::seedFile(units));
        }
    }
};
int probeLibraries(const fs::path& pe, const fs::path& units) {
    auto image = xbox::Image::open(pe);
    Modules modules;
    xbox::Host host(image, {}, pe.filename().string());
    host.mountDrive('G', fs::absolute(pe).parent_path(), false);
    modules.attach(host, fs::absolute(pe).parent_path(), units);
    host.linkLibraries();
    host.link(image);
    host.installMissingImports(image, xbox::Host::Unimplemented::trap, true);
    host.startLibraries();
    host.stopThreads();
    host.stopLibraries();
    if (host.exitCode()) {
        throw std::runtime_error("guest terminated during DLL probe");
    }
    std::cout << "initialized=" << host.libraryCount() << " diagnostic only\n";
    return 0;
}
int runEntry(xbox::Host& host, uint32_t entry, std::span<const uint32_t> callbacks, bool diagnostic,
             Interval& startup) {
    host.startLibraries();
    for (auto rva : callbacks) {
        std::array<uint64_t, 3> args{host.address(0), 1, 0};
        if (!host.invoke(rva, args)) {
            host.stopThreads();
            host.stopLibraries();
            throw std::runtime_error("guest TLS initialization failed");
        }
    }
    if (diagnostic) {
        std::cerr << "main TLS complete; calling guest entry\n";
    }
    startup.end();
    auto result = host.invoke(entry);
    host.stopThreads();
    host.stopLibraries();
    if (auto code = host.exitCode()) {
        std::cerr << "guest exit status=" << *code << '\n';
        return *code ? 1 : 0;
    }
    if (!result) {
        throw std::runtime_error("guest entry failed");
    }
    std::cout << "guest_result=" << result->r[0] << '\n';
    return 0;
}
uint64_t readManifest(xbox::GameRuntime& runtime, const fs::path& manifest) {
    if (!fs::is_regular_file(manifest)) {
        return 0;
    }
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:manifest.c_str()]];
    auto xml = [[NSXMLDocument alloc] initWithContentsOfURL:url
                                                    options:NSXMLNodeLoadExternalEntitiesNever
                                                      error:nil];
    if (!xml) {
        throw std::runtime_error("invalid title manifest");
    }
    auto ids = [xml nodesForXPath:@"/*[local-name()='Game']/*[local-name()='TitleId']" error:nil];
    if (ids.count) {
        NSScanner* scanner = [NSScanner scannerWithString:ids.firstObject.stringValue];
        unsigned idValue = 0;
        if (![scanner scanHexInt:&idValue] || !scanner.isAtEnd) {
            throw std::runtime_error("invalid title ID");
        }
        runtime.titleId(idValue);
    }
    auto stores = [xml nodesForXPath:@"/*[local-name()='Game']/*[local-name()='StoreId']"
                               error:nil];
    if (stores.count) {
        runtime.storeId(stores.firstObject.stringValue.UTF8String ?: "");
    }
    auto fields =
        [xml nodesForXPath:@"/*[local-name()='Game']/*[local-name()='PersistentLocalStorage']/"
                           @"*[local-name()='SizeMB']"
                     error:nil];
    auto size = fields.firstObject.stringValue.longLongValue;
    if (size < 0 || uint64_t(size) > UINT64_MAX >> 20) {
        throw std::runtime_error("invalid storage quota");
    }
    return uint64_t(size) << 20;
}
std::jthread limitRun(xbox::Host& host, unsigned seconds, std::atomic_bool& elapsed) {
    if (!seconds) {
        return {};
    }
    return std::jthread([&host, seconds, &elapsed](std::stop_token stop) {
        std::mutex mutex;
        std::condition_variable_any cv;
        std::unique_lock lock(mutex);
        cv.wait_for(lock, stop, std::chrono::seconds(seconds), [] { return false; });
        if (!stop.stop_requested()) {
            elapsed = true;
            host.requestExit(0);
        }
    });
}
int runTimed(xbox::Host& host, uint32_t entry, std::span<const uint32_t> callbacks, bool diagnostic,
             Interval& startup, const std::shared_ptr<PresentPlanes>& display, unsigned seconds) {
    const bool collecting = display && display->collecting;
    if (collecting) {
        display->collectionStarted = now();
    }
    std::atomic_bool elapsed = false;
    auto deadline = limitRun(host, seconds, elapsed);
    auto result = runEntry(host, entry, callbacks, diagnostic, startup);
    if (collecting && !result) {
        // A quit, early guest exit or a pass stuck at the menu cannot certify
        // this FreeRoam route. Partial plan records remain reusable.
        if (display->closed() || !elapsed) {
            std::cerr << "Pipeline collection cancelled before completion\n";
            return 1;
        }
        if (display->meshFrames.load() < 8) {
            std::cerr << "Pipeline collection incomplete: no sustained world mesh work\n";
            return 1;
        }
    }
    return result || xbox::pipelinesReady(host) ? result : 75;
}
int launchGuest(const fs::path& pe, const fs::path& path, const fs::path& units, bool audit,
                bool diagnostic = false, std::shared_ptr<Events> events = {}, Tick start = 0,
                const std::shared_ptr<PresentPlanes>& display = {}, const fs::path& title = {},
                unsigned seconds = 0,
                xbox::Host::Unimplemented policy = xbox::Host::Unimplemented::trap) {
    Interval startup(events.get(), Stage::startup, 0, start);
    Interval loading(events.get(), Stage::loading);
    auto image = xbox::Image::open(pe);
    Modules modules;
    xbox::Host host(image, title, pe.filename().string());
    auto directory = fs::absolute(pe).parent_path();
    host.mountDrive('G', directory, false);
    if (!title.empty()) {
        host.runtime().mountStorage(
            readManifest(host.runtime(), directory / "MicrosoftGame.Config"));
    }
    host.setTelemetry(events);
    if (display) {
        host.setDisplay(display);
    }
    uint32_t count = 0;
    if (!audit) {
        count = modules.attachMain(host, image, pe, path);
    }
    if (!units.empty()) {
        modules.attach(host, fs::absolute(pe).parent_path(), units);
    }
    auto libraries = host.linkLibraries();
    std::cout << "libraries=" << host.libraryCount() << " dll_linked=" << libraries.count
              << " dll_imports=" << libraries.total << '\n';
    auto bound = host.link(image);
    if (!audit) {
        xbox::installRayProbe(host, image);
    }
    std::cout << "compiled=" << count << " linked=" << bound << " imports=" << image.imports.size()
              << '\n';
    if (audit) {
        for (const auto& item : host.missingImports(image)) {
            std::cout << "unresolved " << item.module << ' '
                      << (item.name.empty() ? "#" + std::to_string(item.ordinal) : item.name)
                      << '\n';
        }
        return 0;
    }
    host.installMissingImports(image, policy, diagnostic);
    // The host owns the mapped image, TLS templates, exports and import traps.
    // Release the raw PE and link metadata before starting any guest code.
    const auto entry = image.entry;
    auto callbacks = std::move(image.callbacks);
    image = {};
    loading.end();
    if (!title.empty() || std::getenv("MARTINI_AOT")) {
        xbox::prepareGraphics(host);
    }
    GuestThread guest(events.get());
    return runTimed(host, entry, callbacks, diagnostic, startup, display, seconds);
}
class WindowInput {
    id monitor_ = nil;
    id resign_ = nil;
    static void release() {
        xbox::WindowKeys::window().clear();
        xbox::MouseLook::window().clear();
    }
    static bool keyboard(NSEvent* e) {
        // window.rs: physical macOS key codes for the virtual pad, including
        // both Return and keypad Enter. Leave Command shortcuts to AppKit.
        static constexpr auto keys = std::to_array<std::pair<unsigned, uint8_t>>(
            {{36, 13},  {76, 13},  {49, 32},  {53, 27},  {51, 8},   {48, 9},   {123, 37},
             {126, 38}, {124, 39}, {125, 40}, {0, 'A'},  {1, 'S'},  {2, 'D'},  {3, 'F'},
             {4, 'H'},  {6, 'Z'},  {7, 'X'},  {8, 'C'},  {9, 'V'},  {12, 'Q'}, {13, 'W'},
             {14, 'E'}, {16, 'Y'}, {34, 'I'}, {37, 'L'}, {38, 'J'}, {40, 'K'}});
        bool down = e.type == NSEventTypeKeyDown;
        if (down && (e.modifierFlags & NSEventModifierFlagCommand)) {
            return false;
        }
        for (auto [code, vk] : keys) {
            if (code == e.keyCode) {
                xbox::WindowKeys::window().set(vk, down);
                return true;
            }
        }
        return false;
    }
    static void event(NSEvent* event) {
        auto& mouse = xbox::MouseLook::window();
        switch (event.type) {
        case NSEventTypeLeftMouseDown:
        case NSEventTypeRightMouseDown:
            mouse.button(event.buttonNumber, true);
            break;
        case NSEventTypeLeftMouseUp:
        case NSEventTypeRightMouseUp:
            mouse.button(event.buttonNumber, false);
            break;
        case NSEventTypeScrollWheel:
            if (!event.momentumPhase) {
                mouse.scroll(event.scrollingDeltaY);
            }
            break;
        default:
            mouse.motion(event.deltaX, event.deltaY);
            break;
        }
    }

  public:
    explicit WindowInput(NSWindow* window) {
        if (std::getenv("MARTINI_KEYS") && !xbox::WindowKeys::liveAfterKeys()) {
            return;
        }
        NSEventMask mask = NSEventMaskKeyDown | NSEventMaskKeyUp;
        if (xbox::MouseLook::sensitivity()) {
            window.acceptsMouseMovedEvents = YES;
            mask |= NSEventMaskMouseMoved | NSEventMaskLeftMouseDragged |
                    NSEventMaskRightMouseDragged | NSEventMaskOtherMouseDragged |
                    NSEventMaskLeftMouseUp | NSEventMaskLeftMouseDown | NSEventMaskRightMouseUp |
                    NSEventMaskRightMouseDown | NSEventMaskScrollWheel;
        }
        monitor_ =
            [NSEvent addLocalMonitorForEventsMatchingMask:mask
                                                  handler:^NSEvent*(NSEvent* e) {
                                                      if (e.window != window || !window.keyWindow) {
                                                          return e;
                                                      }
                                                      if (e.type == NSEventTypeKeyDown ||
                                                          e.type == NSEventTypeKeyUp) {
                                                          return keyboard(e) ? nil : e;
                                                      }
                                                      event(e);
                                                      return e;
                                                  }];
        resign_ = [NSNotificationCenter.defaultCenter
            addObserverForName:NSWindowDidResignKeyNotification
                        object:window
                         queue:nil
                    usingBlock:^(NSNotification*) { release(); }];
    }
    ~WindowInput() {
        if (monitor_) {
            [NSEvent removeMonitor:monitor_];
        }
        if (resign_) {
            [NSNotificationCenter.defaultCenter removeObserver:resign_];
        }
        release();
    }
};
// AppKit draws this above the Metal layer, before any drawable is available.
class PreparationBar {
    NSView* panel_ = nil;
    NSTextField* caption_ = nil;
    NSTextField* timing_ = nil;
    NSProgressIndicator* bar_ = nil;
    size_t previous_ = 0;
    uint64_t fpsStart_ = now(), requests_ = 0;
    void frameRate(NSWindow* window, PresentPlanes& display) {
        auto stamp = now();
        if (stamp - fpsStart_ >= 1'000'000'000 && !display.preparing.load()) {
            auto [requested, worst] = display.frameStats();
            auto rate = (requested - requests_) * 1.0e9 / double(stamp - fpsStart_);
            window.title = [NSString
                stringWithFormat:@"Martini — %.1f guest presents/s · %.1f ms longest", rate, worst];
            requests_ = requested;
            fpsStart_ = stamp;
        }
    }
    uint64_t started_ = 0, refreshed_ = 0;
    void attach(NSWindow* window) {
        auto bounds = window.contentView.bounds;
        panel_ = [[NSView alloc]
            initWithFrame:NSMakeRect(NSMidX(bounds) - 210, NSMidY(bounds) - 42, 420, 84)];
        panel_.wantsLayer = YES;
        panel_.layer.zPosition = 1;
        panel_.layer.cornerRadius = 12;
        panel_.layer.backgroundColor = [NSColor colorWithWhite:0.11 alpha:1].CGColor;
        caption_ = [NSTextField labelWithString:@""];
        caption_.frame = NSMakeRect(20, 42, 380, 22);
        caption_.font = [NSFont monospacedDigitSystemFontOfSize:14 weight:NSFontWeightMedium];
        caption_.textColor = NSColor.whiteColor;
        bar_ = [[NSProgressIndicator alloc] initWithFrame:NSMakeRect(20, 18, 380, 16)];
        bar_.indeterminate = NO;
        [panel_ addSubview:caption_];
        [panel_ addSubview:bar_];
        window.title = @"Martini — Preparing Metal";
        [window.contentView addSubview:panel_];
    }

  public:
    void collection(NSWindow* window, const PresentPlanes& display, unsigned target) {
        const auto start = display.collectionStarted.load();
        const auto stamp = now();
        if (panel_ && stamp - refreshed_ < NSEC_PER_SEC / 10) {
            return;
        }
        refreshed_ = stamp;
        if (!panel_) {
            attach(window);
            window.title = @"Martini — Collecting pipelines";
            panel_.frame = NSInsetRect(panel_.frame, 0, -14);
            caption_.frame = NSMakeRect(20, 70, 380, 22);
            timing_ = [NSTextField labelWithString:@""];
            timing_.frame = NSMakeRect(20, 45, 380, 20);
            timing_.textColor = NSColor.lightGrayColor;
            timing_.font = [NSFont monospacedDigitSystemFontOfSize:13 weight:NSFontWeightRegular];
            [panel_ addSubview:timing_];
            bar_.maxValue = target;
        }
        const auto elapsed = start ? double(stamp - start) / NSEC_PER_SEC : 0.0;
        const auto seconds = static_cast<unsigned>(elapsed);
        bar_.doubleValue = std::min(elapsed, double(target));
        NSString* status = !start ? @"Starting" : seconds < target ? @"Collecting" : @"Finishing";
        caption_.stringValue = [NSString stringWithFormat:@"%@  ·  %zu pipelines identified",
                                                          status, display.collecting->load()];
        timing_.stringValue =
            [NSString stringWithFormat:@"Elapsed  %02u:%02u       Target  %02u:%02u", seconds / 60,
                                       seconds % 60, target / 60, target % 60];
    }
    void update(NSWindow* window, PresentPlanes& display, unsigned seconds) {
        if (display.collecting) {
            collection(window, display, seconds);
            return;
        }
        frameRate(window, display);
        auto left = display.preparing.load();
        preparation(window, left, display.pipelineCount.load());
    }
    void preparation(NSWindow* window, size_t left, size_t total, bool standalone = false) {
        const auto stamp = now();
        if (previous_ == left &&
            ((!standalone && !left) || (panel_ && stamp - refreshed_ < NSEC_PER_SEC))) {
            return;
        }
        refreshed_ = stamp;
        previous_ = left;
        if (!left && !standalone) {
            [panel_ removeFromSuperview];
            panel_ = nil;
            return;
        }
        if (!panel_) {
            started_ = stamp;
            attach(window);
        }
        const auto elapsed = (stamp - started_) / NSEC_PER_SEC;
        window.title =
            [NSString stringWithFormat:@"Martini — Preparing Metal · %llu:%02llu elapsed",
                                       elapsed / 60, elapsed % 60];
        if (!total) {
            caption_.stringValue = @"Loading Metal pipeline plan…";
            return;
        }
        bar_.maxValue = double(total);
        bar_.doubleValue = double(total - left);
        caption_.stringValue = [NSString
            stringWithFormat:@"Preparing Metal pipelines   %zu / %zu", total - left, total];
    }
};
struct GuestLaunch {
    fs::path pe, unit, units;
    bool diagnostic;
    fs::path title;
    unsigned seconds;
    bool collect;
    xbox::Host::Unimplemented policy;
    int execute(const std::shared_ptr<Events>& events, Tick start,
                const std::shared_ptr<PresentPlanes>& display = {}) const {
        return launchGuest(pe, unit, units, false, diagnostic, events, start, display, title,
                           seconds, policy);
    }
    int windowed(id<MTLDevice> device, const std::shared_ptr<Events>& events, Tick start) const {
        const auto size = collect ? CGSizeMake(520, 200) : CGSizeMake(1920, 1080);
        NSWindow* window = create_metal_window(device, size);
        window.title = @"Martini";
        WindowInput input(window);
        MartiniGuestQuit* quit = [MartiniGuestQuit new];
        quit.window = window;
        auto previous = NSApp.delegate;
        NSApp.delegate = quit;
        auto display = std::make_shared<PresentPlanes>();
        PreparationBar progress;
        if (collect) {
            setenv("MARTINI_COLLECTING", "1", 1);
            // No drawable is ever handed to the title in this process.
            display->collecting = std::make_shared<std::atomic_size_t>(0);
            progress.collection(window, *display, seconds);
        } else {
            display->attach((CAMetalLayer*)window.contentView.layer.sublayers.firstObject);
        }
        // The translated title needs the same native stack as its other workers.
        std::packaged_task<int()> run([&] {
            @autoreleasepool {
                return execute(events, start, display);
            }
        });
        auto game = run.get_future();
        xbox::TranslatedWorker worker([&run] { run(); });
        id passKey = nil;
        if (std::getenv("MARTINI_TRACE_PASSES_KEY")) {
            passKey = [NSEvent
                addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown
                                             handler:^NSEvent*(NSEvent* event) {
                                                 if (event.window == window &&
                                                     event.keyCode == 101 && !event.isARepeat) {
                                                     display->passKey.store(
                                                         true, std::memory_order_relaxed);
                                                 }
                                                 return event;
                                             }];
        }
        while (game.wait_for(std::chrono::milliseconds(2)) != std::future_status::ready) {
            @autoreleasepool {
                progress.update(window, *display, seconds);
                display->hide(window.miniaturized ||
                              !(window.occlusionState & NSWindowOcclusionStateVisible));
                if (!pump_window(window)) {
                    display->close();
                }
            }
        }
        if (passKey) {
            [NSEvent removeMonitor:passKey];
        }
        NSApp.delegate = previous;
        [quit.window close];
        auto result = game.get();
        if (collect && !result && !display->closed()) {
            std::cout << "Martini collection complete\n";
        }
        return result;
    }
};
int playWithDisplay(const GuestLaunch& game, Mode selected, bool windowed,
                    const std::string& report) {
    if (game.collect && (!windowed || game.title.empty())) {
        throw std::runtime_error("--collect-seconds requires --window and --title-data");
    }
    if (selected == Mode::off && !windowed) {
        return game.execute({}, 0);
    }
    auto start = now();
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) {
        throw std::runtime_error("guest requires Metal");
    }
    std::shared_ptr<Events> events;
    if (selected != Mode::off) {
        events = std::make_shared<Events>(selected, report, describe(device));
    }
    int result = windowed ? game.windowed(device, events, start) : game.execute(events, start);
    if (events && !events->finish()) {
        throw std::runtime_error("incomplete guest telemetry");
    }
    return result;
}
xbox::Host::Unimplemented importPolicy(std::string_view value) {
    if (value == "zero") {
        return xbox::Host::Unimplemented::zero;
    }
    if (value == "trap") {
        return xbox::Host::Unimplemented::trap;
    }
    throw std::runtime_error(usage);
}
int play(Args args) {
    const bool diagnostic = take(args) == "probe-entry";
    auto pe = take(args), unit = take(args);
    std::string_view units;
    if (!args.empty() && !std::string_view(args.front()).starts_with("--")) {
        units = take(args);
    }
    Mode selected = Mode::off;
    bool windowed = false, collect = false;
    fs::path title;
    unsigned seconds = 0;
    auto policy = xbox::Host::Unimplemented::trap;
    std::string report;
    while (!args.empty()) {
        auto option = take(args);
        if (option == "--window") {
            windowed = true;
        } else if ((option == "--seconds" || option == "--collect-seconds") && !seconds) {
            collect = option == "--collect-seconds";
            seconds = positive(take(args));
        } else if (option == "--unimplemented") {
            policy = importPolicy(take(args));
        } else if (option == "--title-data") {
            title = fs::canonical(take(args));
        } else if (option == "--telemetry") {
            selected = mode(take(args));
        } else if (option == "--jsonl") {
            report = take(args);
        } else {
            throw std::runtime_error(usage);
        }
    }
    GuestLaunch game{pe, unit, units, diagnostic, title, seconds, collect, policy};
    return playWithDisplay(game, selected, windowed, report);
}
std::optional<int> guestCommand(Args args) {
    if (!args.empty() &&
        (std::string_view(args[0]) == "probe-entry" || std::string_view(args[0]) == "guest")) {
        return play(args);
    }
    if (args.size() == 3 && std::string_view(args[0]) == "probe-dlls") {
        return probeLibraries(args[1], args[2]);
    }
    if (args.size() == 3 && std::string_view(args[0]) == "link-dlls") {
        return launchGuest(args[1], {}, args[2], true);
    }
    return {};
}
bool waitForPreparation(std::future<void>& job, NSWindow* window, xbox::PipelineCompiler& compiler,
                        const std::atomic_size_t& remaining, const std::atomic_size_t& total) {
    PreparationBar progress;
    bool cancelled = false;
    while (job.wait_for(std::chrono::milliseconds(16)) != std::future_status::ready) {
        @autoreleasepool {
            auto left = remaining.load();
            auto count = total.load();
            progress.preparation(window, left, count, true);
            if (!pump_window(window) && !window.miniaturized) {
                cancelled = true;
                if (count) {
                    compiler.interrupt();
                    break;
                }
            }
        }
    }
    return !cancelled;
}
int preparePipelines(bool windowed) {
    auto device = MTLCreateSystemDefaultDevice();
    if (!device) {
        throw std::runtime_error("pipeline preparation requires Metal");
    }
    xbox::PipelineCompiler compiler;
    std::atomic_size_t remaining{}, total{};
    auto prepare = [&] {
        @autoreleasepool {
            compiler.open(device, {}, false);
            xbox::ShaderCache shaders;
            shaders.files = compiler.files();
            compiler.prepare(shaders, remaining, total);
            compiler.finish();
        }
    };
    if (windowed) {
        NSWindow* window = create_metal_window(device, CGSizeMake(520, 200));
        MartiniGuestQuit* quit = [MartiniGuestQuit new];
        quit.window = window;
        auto previous = NSApp.delegate;
        NSApp.delegate = quit;
        auto job = std::async(std::launch::async, prepare);
        const bool completed = waitForPreparation(job, window, compiler, remaining, total);
        NSApp.delegate = previous;
        [window close];
        job.get();
        if (!completed) {
            return 130;
        }
    } else {
        prepare();
    }
    if (!total) {
        throw std::runtime_error("empty pipeline plan; run --pipelines-only --discover first");
    }
    return compiler.ready() ? 0 : 75;
}
int run(Args args) {
    if (args.size() == 1 && std::string_view(args[0]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    if (!args.empty() && std::string_view(args[0]) == "pipelines") {
        if (args.size() > 2 || (args.size() == 2 && std::string_view(args[1]) != "--window")) {
            throw std::runtime_error("usage: martini pipelines [--window]");
        }
        return preparePipelines(args.size() == 2);
    }
    if (args.size() == 1 && std::string_view(args[0]) == "capabilities") {
        return capabilities();
    }
    if (args.size() == 2 && std::string_view(args[0]) == "shader-info") {
        return shaderInfo(args[1]);
    }
    if (auto guest = guestCommand(args)) {
        return *guest;
    }
    auto result = render(parse(args));
    std::cout << "submitted=" << result.frames << " completed=" << result.completed
              << " readback=" << result.digest << '\n';
    return 0;
}
} // namespace
int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            return run(Args(argv, static_cast<size_t>(argc)).subspan(1));
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
}
