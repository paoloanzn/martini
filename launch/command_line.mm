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

namespace {
using namespace martini;
namespace fs = std::filesystem;
using Args = std::span<char*>;
constexpr auto usage =
    "usage: martini [--frames N] [--window | --verify] [--telemetry off|light|deep --jsonl PATH] "
    "[--gpu-capture PATH.gputrace]\n       martini capabilities | shader-info FILE_OR_DIRECTORY\n  "
    "     martini guest IMAGE TRANSLATED_UNIT [DLL_UNITS] [--title-data DIR] [--seconds N] "
    "[--window] [--unimplemented trap|zero] "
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
    const TranslatedUnit& open(const xbox::Image& image, const fs::path& path) {
        loaded.emplace_back(dlopen(fs::absolute(path).c_str(), RTLD_LOCAL | RTLD_NOW), dlclose);
        if (!loaded.back()) {
            throw std::runtime_error(dlerror());
        }
        return validateUnit(loaded.back().get(), image);
    }
    static bool validPreset(const TranslatedUnit& display) {
        constexpr uint32_t required[]{0x7e93f0, 0x22434a0, 0x247ad10, 0x28f1e70};
        constexpr uint32_t timers[]{0x8df00, 0x2226040, 0x22264d0};
        auto entries = std::span(display.entries, display.count);
        auto has = [&](uint32_t rva) {
            return std::ranges::count(entries, rva, &GuestEntry::rva) == 1;
        };
        auto count = std::size(required) + has(0x2215a60);
        if (std::ranges::all_of(timers, has)) {
            count += std::size(timers);
        }
        return display.count == count && std::ranges::all_of(required, has);
    }
    uint32_t attachMain(xbox::Host& host, const xbox::Image& image, const fs::path& path) {
        const auto& unit = open(image, path);
        std::span<const GuestEntry> entries(unit.entries, unit.count);
        if (const auto* preset = std::getenv("MARTINI_DISPLAY_UNIT")) {
            const auto& display = open(image, preset);
            // Merge at load so dispatch has no per-call preset checks. Reject
            // incomplete overlays and entries not present in the base unit.
            if (!validPreset(display)) {
                throw std::runtime_error("incomplete display preset");
            }
            std::vector<GuestEntry> combined(entries.begin(), entries.end());
            for (const auto& entry : std::span(display.entries, display.count)) {
                auto found = std::ranges::find(combined, entry.rva, &GuestEntry::rva);
                if (found == combined.end() || !entry.function) {
                    throw std::runtime_error("unknown display preset entry");
                }
                *found = entry;
            }
            host.attach(combined);
            std::cerr << "Series S display preset entries=" << display.count << '\n';
        } else {
            host.attach(entries);
        }
        uint32_t count = unit.count;
        if (const auto* extra = std::getenv("MARTINI_INTERIOR_UNIT")) {
            const auto& tail = open(image, extra);
            host.attach({tail.entries, tail.count});
            count += tail.count;
        }
        return count;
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
            auto& guest = open(lib, units / (name + ".dylib"));
            host.addLibrary(name, lib, {guest.entries, guest.count});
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
std::jthread limitRun(xbox::Host& host, unsigned seconds) {
    if (!seconds) {
        return {};
    }
    return std::jthread([&host, seconds](std::stop_token stop) {
        std::mutex mutex;
        std::condition_variable_any cv;
        std::unique_lock lock(mutex);
        cv.wait_for(lock, stop, std::chrono::seconds(seconds), [] { return false; });
        if (!stop.stop_requested()) {
            host.requestExit(0);
        }
    });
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
        count = modules.attachMain(host, image, path);
    }
    if (!units.empty()) {
        modules.attach(host, fs::absolute(pe).parent_path(), units);
    }
    auto libraries = host.linkLibraries();
    std::cout << "libraries=" << host.libraryCount() << " dll_linked=" << libraries.count
              << " dll_imports=" << libraries.total << '\n';
    auto bound = host.link(image);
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
    auto deadline = limitRun(host, seconds);
    return runEntry(host, entry, callbacks, diagnostic, startup);
}
class GameMouse {
    id monitor_ = nil;
    id resign_ = nil;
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
    explicit GameMouse(NSWindow* window) {
        if (std::getenv("MARTINI_KEYS") || !xbox::MouseLook::sensitivity()) {
            return;
        }
        window.acceptsMouseMovedEvents = YES;
        auto mask = NSEventMaskMouseMoved | NSEventMaskLeftMouseDragged |
                    NSEventMaskRightMouseDragged | NSEventMaskOtherMouseDragged |
                    NSEventMaskLeftMouseUp | NSEventMaskLeftMouseDown | NSEventMaskRightMouseUp |
                    NSEventMaskRightMouseDown | NSEventMaskScrollWheel;
        monitor_ =
            [NSEvent addLocalMonitorForEventsMatchingMask:mask
                                                  handler:^NSEvent*(NSEvent* e) {
                                                      if (e.window == window && window.keyWindow) {
                                                          event(e);
                                                      }
                                                      return e;
                                                  }];
        resign_ = [NSNotificationCenter.defaultCenter
            addObserverForName:NSWindowDidResignKeyNotification
                        object:window
                         queue:nil
                    usingBlock:^(NSNotification*) { xbox::MouseLook::window().clear(); }];
    }
    ~GameMouse() {
        if (monitor_) {
            [NSEvent removeMonitor:monitor_];
        }
        if (resign_) {
            [NSNotificationCenter.defaultCenter removeObserver:resign_];
        }
        xbox::MouseLook::window().clear();
    }
};
struct GuestLaunch {
    fs::path pe, unit, units;
    bool diagnostic;
    fs::path title;
    unsigned seconds;
    xbox::Host::Unimplemented policy;
    int execute(const std::shared_ptr<Events>& events, Tick start,
                const std::shared_ptr<PresentPlanes>& display = {}) const {
        return launchGuest(pe, unit, units, false, diagnostic, events, start, display, title,
                           seconds, policy);
    }
    int windowed(id<MTLDevice> device, const std::shared_ptr<Events>& events, Tick start) const {
        NSWindow* window = create_metal_window(device, CGSizeMake(1920, 1080));
        window.title = @"Martini";
        GameMouse mouse(window);
        auto display = std::make_shared<PresentPlanes>();
        display->attach((CAMetalLayer*)window.contentView.layer.sublayers.firstObject);
        // The translated title needs the same native stack as its other workers.
        std::packaged_task<int()> run([&] {
            @autoreleasepool {
                return execute(events, start, display);
            }
        });
        auto game = run.get_future();
        xbox::TranslatedWorker worker([&run] { run(); });
        id passKey = nil;
        if (std::getenv("BAREMETAL_TRACE_PASSES_KEY")) {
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
        auto refreshed = now();
        uint64_t previous = 0;
        while (game.wait_for(std::chrono::milliseconds(2)) != std::future_status::ready) {
            @autoreleasepool {
                display->hide(window.miniaturized ||
                              !(window.occlusionState & NSWindowOcclusionStateVisible));
                auto stamp = now();
                if (stamp - refreshed >= 1'000'000'000) {
                    auto [requested, worst] = display->frameStats();
                    auto rate = (requested - previous) * 1.0e9 / double(stamp - refreshed);
                    window.title = [NSString
                        stringWithFormat:@"Martini — %.1f guest presents/s · %.1f ms longest", rate,
                                         worst];
                    previous = requested;
                    refreshed = stamp;
                }
                if (!pump_window(window)) {
                    display->close();
                }
            }
        }
        if (passKey) {
            [NSEvent removeMonitor:passKey];
        }
        [window close];
        return game.get();
    }
};
int playWithDisplay(const GuestLaunch& game, Mode selected, bool windowed,
                    const std::string& report) {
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
    bool windowed = false;
    fs::path title;
    unsigned seconds = 0;
    auto policy = xbox::Host::Unimplemented::trap;
    std::string report;
    while (!args.empty()) {
        auto option = take(args);
        if (option == "--window") {
            windowed = true;
        } else if (option == "--seconds") {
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
    GuestLaunch game{pe, unit, units, diagnostic, title, seconds, policy};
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
int run(Args args) {
    if (args.size() == 1 && std::string_view(args[0]) == "--help") {
        std::cout << usage << '\n';
        return 0;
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
