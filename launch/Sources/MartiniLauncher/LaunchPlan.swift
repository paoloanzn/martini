import Foundation

enum Action: String, CaseIterable, Codable {
    case game = "Run Game", pipelines = "Pipelines Only", build = "Build", translate = "Translate Images"
    case probe = "Probe Entry", link = "Link DLLs", probeDLLs = "Probe DLLs"
    case render = "Render Test", capabilities = "Metal Capabilities", shaders = "Shader Info"

    var symbol: String {
        switch self {
        case .game: "play.fill"
        case .pipelines: "square.stack.3d.up"
        case .build: "hammer.fill"
        case .translate: "arrow.triangle.2.circlepath"
        case .probe, .probeDLLs: "stethoscope"
        case .link: "link"
        case .render: "rectangle.dashed"
        case .capabilities: "cpu"
        case .shaders: "doc.text.magnifyingglass"
        }
    }

    var description: String {
        switch self {
        case .game: "Run the translated executable in a Metal window."
        case .pipelines: "Compile pipelines and exit before gameplay."
        case .build: "Configure a new build tree if needed and compile the selected target."
        case .translate: "Translate the executable or DLLs without replacing existing libraries."
        case .probe: "Enter the guest with runtime diagnostics enabled."
        case .link: "Check library linkage without entering the guest."
        case .probeDLLs: "Initialize translated libraries in diagnostic mode."
        case .render: "Render the Metal test pattern without loading a guest."
        case .capabilities: "List available Metal counters and capture support."
        case .shaders: "Inspect shader containers in a file or directory."
        }
    }

    var plays: Bool { self == .game || self == .probe }
    var measures: Bool { plays || self == .render }
}

enum Page: String, CaseIterable {
    case general = "General", build = "Build & Translate", pipelines = "Pipelines"
    case display = "Display", input = "Input", graphics = "Scheduling", shaders = "Shaders"
    case memory = "Memory", host = "Guest"
    case telemetry = "Telemetry", tracing = "Tracing", debug = "Debug Options", environment = "Environment"

    var symbol: String {
        switch self {
        case .general: "slider.horizontal.3"
        case .build: "hammer"
        case .pipelines: "square.stack.3d.up"
        case .display: "display"
        case .input: "keyboard"
        case .graphics: "chart.bar.xaxis"
        case .shaders: "cube.transparent"
        case .memory: "memorychip"
        case .host: "cpu"
        case .telemetry: "waveform.path.ecg"
        case .tracing: "point.3.connected.trianglepath.dotted"
        case .debug: "ladybug"
        case .environment: "terminal"
        }
    }
}

struct Flag: Identifiable {
    // Presence switches must be removed, not exported with an arbitrary false value.
    enum Kind: Equatable {
        case off, on, inverted, upload, folder, text(String), choice([String])
    }
    let id: String
    let label: String
    let kind: Kind
    var variable: String { "MARTINI_" + id }

    init(_ key: String, _ label: String, _ kind: Kind = .off) {
        id = key
        self.label = label
        self.kind = kind
    }

    func isOn(_ value: String?, builder: Bool = false) -> Bool {
        switch kind {
        case .upload: value.map { $0 == "1" } ?? builder
        case .on: value != "0"
        case .inverted: value == nil
        default: value != nil
        }
    }

    func setting(_ enabled: Bool, builder: Bool = false) -> String? {
        switch kind {
        case .upload: enabled == builder ? nil : (enabled ? "1" : "0")
        case .on: enabled ? nil : "0"
        case .inverted: enabled ? nil : "1"
        default: enabled ? "1" : nil
        }
    }
}

struct FlagGroup: Identifiable {
    let page: Page
    let name: String
    let flags: [Flag]
    var id: String { page.rawValue + name }

    init(_ page: Page, _ name: String, _ flags: [Flag]) {
        self.page = page
        self.name = name
        self.flags = flags
    }

    static let descriptorModes = ["1", "0", "verify"]
    static let verificationModes = ["0", "verify", "1"]
    static let all = [
        FlagGroup(.pipelines, "Pipeline preparation", [
            Flag("AOT", "Explicit ahead-of-time preparation"),
            Flag("CONSOLE_PIPELINES", "Console pipelines"),
            Flag("CONSOLE_COMPUTE", "Console compute"),
            Flag("PREWARM_WORKERS", "Prewarm workers", .text("Workers")),
            Flag("NO_SHADER_PREWARM", "Prewarm shaders", .inverted),
            Flag("NO_SHADER_CACHE", "Disk shader cache", .inverted),
            Flag("NO_LIBRARY_CACHE", "Metal library cache", .inverted),
            Flag("NO_PIPELINE_ARCHIVE", "Pipeline archives", .inverted),
        ]),
        FlagGroup(.pipelines, "Compilation", [
            Flag("GRAPHICS_BUDGET_MS", "Graphics budget (ms)", .text("Milliseconds")),
            Flag("COMPUTE_AHEAD", "Compute workers", .text("Workers")),
            Flag("PREWARM_BATCH", "Prewarm batch", .text("File")),
            Flag("COMPILE_AGAIN", "Repeat compilation"),
            Flag("COMPUTE_COMPILE_OFFLOCK", "Compile compute outside lock", .on),
            Flag("RENDER_COMPILE_OFFLOCK", "Compile render outside lock", .on),
        ]),
        FlagGroup(.display, "Translation", [
            Flag("OUTPUT", "Output resolution", .choice(["1280x720", "1664x936", "1920x1080", "2560x1440", "3840x2160"])),
            Flag("RENDER_SCALE", "Render scale", .text("⅔")),
            Flag("UPSCALER", "Upscaler", .choice(["6", "7", "9", "9-check"])),
            Flag("INTERFACE_PLANE", "Separate interface plane"),
            Flag("NO_HANG_WATCHDOG", "Disable hang watchdog", .on),
            Flag("MAX_FRAME_DELTA", "Maximum frame delta (s)", .choice(["0.0667", "0.1", "0.125", "0.1333", "0.2", "0.25"])),
        ]),
        FlagGroup(.display, "Presentation", [
            Flag("REPORT_HDR", "Report HDR support"),
            Flag("PRESENT_INTERPOLATION", "Frame interpolation", .choice(["off", "on", "scene", "check"])),
            Flag("FRAME_PACE_TARGET", "Frames in flight", .text("0–42")),
            Flag("PRESENT_DELAY_MS", "Presentation delay (ms)", .text("Milliseconds")),
            Flag("PRESENT_PLANE", "Present one plane", .text("Index")),
        ]),
        FlagGroup(.input, "Mouse", [
            Flag("MOUSE_LOOK", "Mouse look", .on),
            Flag("MOUSE_LOOK_SENSITIVITY", "Sensitivity", .text("0.025")),
            Flag("MOUSE", "Mouse mode", .choice(["default", "only"])),
        ]),
        FlagGroup(.input, "Scripted input", [
            Flag("KEYS", "Key sequence", .text("5:Enter,10:W:2")),
            Flag("LIVE_AFTER_KEYS", "Restore live input after playback"),
        ]),
        FlagGroup(.graphics, "Command buffers", [
            Flag("FRAME_OVERLAP", "Overlap frames"),
            Flag("PASSES_PER_BUFFER", "Passes per command buffer", .text("1–384")),
            Flag("SUBMIT_THREAD", "Dedicated submission thread", .on),
            Flag("SUBMIT_LOOKAHEAD", "Submission lookahead", .choice(["default", "frame"])),
            Flag("SUBMIT_LEAD", "Submission lead", .text("0")),
            Flag("HOLD_LIMIT", "Hold limit", .text("Limit")),
            Flag("BATCH_RASTER", "Batch raster work"),
            Flag("ENCODE_DEDUP", "Deduplicate encoder state"),
        ]),
        FlagGroup(.graphics, "Compute", [
            Flag("CONCURRENT_COMPUTE", "Concurrent compute", .on),
            Flag("COMPUTE_BATCH_GATES", "Compute batch gates", .on),
            Flag("COMPUTE_GRID_BATCH", "Batch indirect grids", .choice(["default"] + verificationModes)),
            Flag("COMPUTE_GRID_WRITER", "Reuse indirect grid writer"),
            Flag("COMPUTE_GRID_SPLIT", "Split material grid commands"),
            Flag("EMPTY_DISPATCH", "Skip empty dispatches", .choice(["0", "1", "verify"])),
            Flag("COMPUTE_BUFFER_BARRIERS", "Compute buffer barriers", .on),
            Flag("COMPUTE_NARROW_BARRIERS", "Narrow compute barriers", .choice(["default", "1", "verify"])),
            Flag("COMPUTE_BARRIER_AFTER", "Barrier after programs", .text("Program list")),
            Flag("COMPUTE_DEP_BARRIERS", "Compute dependency barriers", .choice(["default", "1", "verify"])),
        ]),
        FlagGroup(.graphics, "Synchronization", [
            Flag("VALUE_EVENTS", "Value events", .choice(["0", "1", "2", "verify"])),
            Flag("FENCE_ON_BARRIER", "Fence on barrier"),
            Flag("BARRIER_OWNERSHIP", "Barrier ownership"),
            Flag("WRITTEN_BEFORE_SYNC", "Written before sync"),
            Flag("TIMER_IDLE", "Timer idle"),
            Flag("TIMER_NONBLOCK", "Nonblocking timer"),
            Flag("LIST_LOCAL", "List-local recording", .on),
            Flag("LIST_BINDS_LOCAL", "List-local bindings", .on),
        ]),
        FlagGroup(.graphics, "Probes", [
            Flag("PROBES_ASYNC", "Asynchronous probes"),
            Flag("SYNC_PROBES_OFFLOCK", "Synchronize probes outside lock", .on),
            Flag("PROBE_ONCE_A_FRAME", "Probe once a frame", .on),
            Flag("PROBE_PER_FRAME", "Probe per frame"),
            Flag("FILMS_EACH_SUBMISSION", "Films each submission"),
            Flag("SCAN_TARGETS", "Scan targets"),
        ]),
        FlagGroup(.shaders, "Native Metal", [
            Flag("SHADER_PACK", "Shader pack", .folder),
            Flag("VERIFY_SHADER_PACK", "Verify pack against translation"),
            Flag("SHADER_INTERFACES", "Log compute interfaces"),
            Flag("MATERIAL_HEAP", "Resolve layered material textures", .on),
            Flag("MATERIAL_LOD", "Material mip bias", .choice(["default", "guest"])),
            Flag("RECONSTRUCTION", "Reconstruction", .choice(["default", "leonida", "metalfx", "metalfx-temporal"])),
        ]),
        FlagGroup(.shaders, "Optimization", [
            Flag("REDUCE_PS_GUARDS", "Reduce pixel shader guards", .text("Verified materials")),
            Flag("VERIFY_FRAGMENT", "Verify fragment shaders", .text("Shader IDs")),
            Flag("VERIFY_FRAGMENT_COUNT", "Comparisons per shader", .text("1")),
            Flag("WAVE_REGIONS", "Optimize wave control flow", .text("Compute shader IDs")),
            Flag("WAVE_VOTES", "Reduce wave vote barriers", .text("Compute shader IDs")),
            Flag("TILE_LIGHTNESS", "Share upscaler lightness samples", .choice(["default"] + verificationModes)),
            Flag("REDUCE_PC_GUARDS", "Reduce non-pixel shader guards"),
            Flag("SHADER_OPT", "Optimization mask", .text("1024")),
            Flag("SHADER_OPT_B", "Alternate mask", .text("Mask")),
            Flag("SHADER_OPT_B_PICK", "Alternate shaders", .text("Hashes")),
            Flag("AB_SCHEDULE", "A/B schedule", .text("Schedule")),
        ]),
        FlagGroup(.shaders, "Ray queries", [
            Flag("RT_PROBE", "Probe native ray intersections"),
            Flag("METAL_RT", "Metal ray query selection"),
            Flag("RAY_QUERIES", "Eligible shaders", .text("1 or hash prefixes")),
            Flag("RAY_COUNT", "Count software BVH node tests", .text("Shader prefixes")),
            Flag("RAY_QUERY_REACH", "Ray query reach", .text("Distance")),
            Flag("METAL_RT_TOP_REFIT", "Top-level refit limit", .text("Limit")),
            Flag("BVH_BUILDER", "BVH builder"),
            Flag("BVH_BRANCH", "BVH branch", .choice(["0", "1", "2"])),
        ]),
        FlagGroup(.shaders, "Translation", [
            Flag("NATIVE_F16", "Native F16"),
            Flag("GROUP_ACTIVE", "Group active"),
            Flag("PAIRED_WAVES", "Paired waves", .on),
            Flag("NO_COMM_WAVES", "Wave communication", .inverted),
            Flag("NO_IF_CONVERT", "If-conversion", .inverted),
            Flag("NO_SYNC_LOOPS", "Loop synchronization", .inverted),
            Flag("LDS_FIRST_INIT", "Initialize LDS first", .on),
            Flag("LDS_BOUNDS", "LDS bounds"),
            Flag("BARRIER_FENCE", "Barrier fence", .choice(["automatic", "combined", "lds", "split"])),
            Flag("ATOMIC_LOCKS", "Atomic locks", .choice(["automatic", "0", "1"])),
            Flag("TYPED_WRITES_UNCHECKED", "Unchecked typed writes"),
            Flag("GFX_PAGE_TABLE", "Graphics page table", .on),
            Flag("VOLUME_UAV_RANGE", "Volume UAV range"),
        ]),
        FlagGroup(.shaders, "Specialization", [
            Flag("SHADER_PARTICLE_LOCAL_WAVES", "Particle local waves"),
            Flag("SHADER_SHADOW_OCCLUSION", "Shadow occlusion"),
            Flag("SHADER_WIDE_LOOP_EXITS", "Wide loop exits", .on),
            Flag("SHADER_WATER_TILE_LIGHTING", "Water tile lighting", .on),
            Flag("RECT_STAGE_IN", "Rectangle stage-in", .on),
            Flag("MESH_FIT", "Fit mesh shaders", .on),
            Flag("MESH_OVER_LIMIT", "Allow oversized meshes"),
            Flag("SAMPLE_MASK", "Sample mask"),
            Flag("SAMPLER_REDUCTION", "Sampler reduction"),
        ]),
        FlagGroup(.shaders, "Lighting", [
            Flag("EXPOSURE_REALTIME", "Real-time exposure"),
            Flag("ALPHA_LIGHT", "Alpha light", .text("1")),
            Flag("AMBIENT", "Ambient", .text("Mode")),
            Flag("AMBIENT_FAST", "Ambient fast"),
            Flag("AMBIENT_AIR", "Ambient air", .text("1.5")),
            Flag("AMBIENT_REFLECT", "Ambient reflect", .text("0.5")),
            Flag("AMBIENT_SKY", "Ambient sky", .text("0.36")),
        ]),
        FlagGroup(.shaders, "Lighting passes", [
            Flag("AMBIENT_PASS", "Ambient pass", .text("Hash")),
            Flag("AMBIENT_AIR_PASS", "Ambient air pass", .text("Hash")),
            Flag("AMBIENT_REFLECT_PASS", "Ambient reflect pass", .text("Hash")),
            Flag("AMBIENT_SKY_PASS", "Ambient sky pass", .text("Hash")),
            Flag("AMBIENT_RADIANCE_PASS", "Ambient radiance pass", .text("Hash")),
        ]),
        FlagGroup(.memory, "Residency", [
            Flag("METAL_TEXTURE_BUDGET_MB", "Texture budget (MB)", .text("MB")),
            Flag("PRETEND_MEMORY_GB", "Simulated memory (GB)", .text("GB")),
            Flag("METAL_RESIDENCY_SETS", "Metal residency sets", .choice(["automatic", "heap", "pool", "0", "1"])),
            Flag("METAL_REQUEST_RESIDENCY", "Request residency"),
            Flag("KEEP_HEAP_TABLES", "Keep heap tables"),
            Flag("NO_HEAP_RUNS", "Heap runs", .inverted),
            Flag("NO_POOL_BINDINGS", "Pool bindings", .inverted),
            Flag("NO_STITCH_CACHE", "Stitch cache", .inverted),
        ]),
        FlagGroup(.memory, "Textures", [
            Flag("TEXTURE_SCAN_MBPS", "Texture scan rate (MB/s)", .text("MB/s")),
            Flag("TEXTURE_BACK", "Texture backing", .choice(["default", "1", "water", "all"])),
            Flag("TEXTURE_BACK_WATER_ALIGNED", "Texture back water aligned"),
            Flag("TEXTURE_DROP_TOP_MIP", "Top mip levels to drop", .choice(["0", "1", "2"])),
            Flag("TEXTURE_KEEP_PLACED_SRV", "Keep placed texture SRVs"),
            Flag("TEXTURE_TRIMMED_LOD", "Trim texture LOD"),
            Flag("IMAGE_FORMATS", "Image formats", .on),
        ]),
        FlagGroup(.memory, "Resources", [
            Flag("CACHE_UPLOADS", "Cache uploads", .on),
            Flag("INFLIGHT_UPLOADS", "Reuse in-flight uploads"),
            Flag("UPLOAD_BIP", "Bimodal cache insertion (requires in-flight reuse)"),
            Flag("UPLOAD_CHUNKS", "Upload chunks", .upload),
            Flag("PLACED_SHARE", "Share placed resources"),
            Flag("COVERED_CLEAR", "Covered clear", .on),
            Flag("COVERED_LEVELS", "Covered levels"),
            Flag("DEPTH_TWINS", "Depth twins", .on),
            Flag("DEPTH_TWIN_VIEWS", "Depth twin views", .on),
            Flag("RTV_VIEWS", "RTV views", .on),
            Flag("GUEST_DESCRIPTORS", "Guest descriptors", .on),
            Flag("DESCRIPTOR_REUSE", "Descriptor reuse", .choice(descriptorModes)),
            Flag("MIRROR_DEFER", "Defer mirrors", .on),
            Flag("MIRROR_BATCH", "Batch mirrors", .on),
        ]),
        FlagGroup(.host, "Guest", [
            Flag("TITLE_ASYNC", "Asynchronous title work", .on),
            Flag("RESUME_READY", "Resume ready"),
            Flag("SERIAL_PUBLISH", "Serial publish"),
            Flag("FRESH_PAGES", "Fresh pages"),
            Flag("GUESS_DSP", "Infer DSP configuration"),
            Flag("READ_CACHE", "Read cache", .text("Directory:prefix")),
        ]),
        FlagGroup(.host, "Streaming", [
            Flag("STREAM_POOL_MB", "Stream pool (MB)", .text("MB or MB–MB")),
            Flag("STREAM_POOL_GO_ON", "Continue streaming", .choice(["automatic", "0", "1"])),
            Flag("STREAM_SQUEEZE_FLOOR_MB", "Stream floor (MB)", .text("MB")),
            Flag("STREAM_POOL_STARVED", "Watch for pool starvation", .on),
        ]),
        FlagGroup(.telemetry, "Timing", [
            Flag("PASS_TIMING", "GPU pass timestamps"),
            Flag("SUBMIT_TIMING", "Submission timing"),
            Flag("TRACE_COMMAND_SCHEDULE", "Trace command scheduling"),
            Flag("TRACE_COMPUTE", "Log compute shader IDs per GPU sample"),
            Flag("CPU_PHASES", "CPU phases"),
            Flag("IMPORT_TIMES", "Import timings"),
        ]),
        FlagGroup(.tracing, "Host", [
            Flag("TRACE_PROGRESS", "Progress"),
            Flag("TRACE_FILES", "Files"),
            Flag("TRACE_IMPORTS", "Imports"),
            Flag("TRACE_METHODS", "Methods"),
            Flag("TRACE_SAVES", "Saves"),
            Flag("TRACE_WAITS", "Waits"),
            Flag("TRACE_DSP", "DSP"),
            Flag("INSPECT_METHODS", "Inspect methods"),
            Flag("INSPECT_PLANES", "Inspect planes"),
        ]),
        FlagGroup(.tracing, "Memory", [
            Flag("TRACE_MEMORY", "Memory", .text("Period")),
            Flag("TRACE_STALE", "Stale resources", .text("Period")),
            Flag("TRACE_ROOT_MEMORY", "Root memory", .text("Stages")),
            Flag("TRACE_RESIDENCY", "Residency"),
            Flag("TRACE_POOL", "Pool"),
            Flag("TRACE_SPANS", "Spans"),
            Flag("TRACE_EARLY_REUSE", "Early reuse"),
            Flag("TRACE_WATCH", "Watch"),
            Flag("TRACE_WRITES", "Writes"),
        ]),
        FlagGroup(.tracing, "Pipelines", [
            Flag("TRACE_SHADER_CACHE", "Shader cache"),
            Flag("TRACE_ARCHIVE", "Archive"),
            Flag("TRACE_WARM_FAILS", "Prewarm failures"),
            Flag("TRACE_PIPES", "Pipelines"),
            Flag("TRACE_BIND", "Bind"),
            Flag("TRACE_STREAM", "Stream"),
            Flag("TRACE_GPU_FAILS", "GPU failures", .text("times/N or encoders/N")),
            Flag("TRACE_GATE", "Gate"),
            Flag("TRACE_HOLD", "Hold"),
        ]),
        FlagGroup(.tracing, "Draws and dispatches", [
            Flag("TRACE_TARGETS", "Targets"),
            Flag("TRACE_PRESENT", "Present"),
            Flag("TRACE_RECTS", "Rects"),
            Flag("TRACE_DISPATCH_FLAGS", "Dispatch flags"),
            Flag("TRACE_DRAW_TABLES", "Draw tables"),
            Flag("TRACE_MESH_COUNTS", "Mesh counts"),
            Flag("TRACE_BVH_COPIES", "BVH copies"),
            Flag("TRACE_IC", "IC"),
            Flag("TRACE_CONTROLS", "Controls"),
            Flag("TRACE_COVERAGE", "Coverage"),
            Flag("TRACE_FORMATS", "Formats"),
            Flag("TRACE_RECORDS", "Records"),
            Flag("TRACE_RECORD_WRITERS", "Record writers", .text("Records")),
            Flag("TRACE_COLORS", "Colors", .text("Stages")),
            Flag("TRACE_INPUTS", "Inputs", .text("Stages")),
        ]),
        FlagGroup(.tracing, "Passes", [
            Flag("TRACE_PASSES", "Pass capture", .text("Folder,skip,duration")),
            Flag("TRACE_PASSES_KEY", "Trigger with F6"),
            Flag("TRACE_PASSES_EVERY", "Repeat interval", .text("Period")),
            Flag("TRACE_PASSES_WHEN", "Trigger file", .text("Trigger")),
            Flag("TRACE_PASSES_DUMP_EACH", "Dump each pass"),
        ]),
        FlagGroup(.tracing, "Resource flow", [
            Flag("TRACE_FLOW", "Flow capture", .text("Delay,frames")),
            Flag("TRACE_FLOW_DRAWS", "Include draws"),
            Flag("TRACE_FLOW_WHEN", "Trigger file", .text("Trigger")),
            Flag("TRACE_FLOW_IMAGES", "Image directory", .text("Folder")),
            Flag("TRACE_FLOW_SNAP", "Snapshot stages", .text("Stages")),
            Flag("TRACE_FLOW_SNAP_AT", "Snapshot frames", .text("Frames")),
            Flag("TRACE_FLOW_DUMP", "Dump path", .text("Path")),
            Flag("TRACE_FLOW_TEXTURES", "Read textures", .text("Textures")),
        ]),
        FlagGroup(.debug, "Draw overrides", [
            Flag("DEBUG_DEPTH_ALWAYS", "Always pass depth test", .text("Hashes")),
            Flag("DEBUG_FILL_INPUT", "Fill input", .text("Selection")),
            Flag("DEBUG_NO_DEPTH_ATTACH", "Skip depth attachment"),
            Flag("DEBUG_ONLY_INDEXED", "Indexed draws only"),
            Flag("SKIP_DRAWS", "Skip draws", .text("Hashes")),
            Flag("SKIP_DRAWS_ALTERNATE", "Skip on alternate frames"),
            Flag("SKIP_PIPELINES", "Skip pipelines", .text("Hashes")),
            Flag("MAGENTA", "Magenta"),
            Flag("CHECK_DIRTY", "Check dirty"),
            Flag("GUESS_GRAPHICS", "Guess graphics"),
            Flag("COUNT_GREEN", "Count green"),
        ]),
        FlagGroup(.debug, "Shader data", [
            Flag("FAILED_BATCH", "Failed batch", .text("File")),
            Flag("FAILED_SHADER", "Failed shader", .text("File")),
            Flag("DUMP_REFUSED", "Refused shaders", .text("Folder")),
            Flag("DUMP_ALL_SHADERS", "Dump all shaders"),
            Flag("DUMP_DESC", "Dump descriptors"),
            Flag("DUMP_DESC_DIR", "Descriptor directory", .text("Folder")),
            Flag("DUMP_STATE", "Dump state"),
        ]),
        FlagGroup(.debug, "Images and audio", [
            Flag("FINAL_FRAME", "Final frame", .text("File")),
            Flag("DUMP_TITLE", "Dump title", .text("Folder,times")),
            Flag("DUMP_TARGETS", "Dump targets", .text("Folder,start,repeat")),
            Flag("DUMP_DSP", "Dump DSP", .text("Folder")),
            Flag("XMA_DUMP", "XMA directory", .text("Folder")),
            Flag("WASAPI_WAV", "WASAPI recording", .text("File")),
        ]),
    ]

    static let flags = all.flatMap(\.flags)
    static let translationKeys: Set<String> = ["OUTPUT", "RENDER_SCALE", "UPSCALER", "INTERFACE_PLANE", "NO_HANG_WATCHDOG", "MAX_FRAME_DELTA"]
}

struct Variable: Identifiable, Codable, Equatable {
    var id = UUID()
    var enabled = true
    var key = ""
    var value = ""
}

struct Scheme: Identifiable, Codable, Equatable {
    var id = UUID()
    var name = "Development"
    var action = Action.game
    var checkout = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().path
    var build = ""
    var exe = ""
    var unit = ""
    var dlls = ""
    var title = ""
    var seeds = ""
    var shaderSource = ""
    var cache = ""
    var buildFirst = false
    var configure = false
    var configuration = "Release"
    var lint = true
    var jobs = "4"
    var target = "martini"
    var translation = "Executable"
    var discovery = false
    var rebuild = false
    var keep = false
    var showProgress = false
    var collectionSeconds = "240"
    var seconds = ""
    var unimplemented = "trap"
    var probeWindow = false
    var telemetry = "off"
    var graph = false
    var route = false
    var firstFrame = "0"
    var frameCount = 1
    var images = "none"
    var captures = "~/Library/Logs/Martini"
    var renderFrames = "120"
    var renderMode = "Offscreen"
    var gpuCapture = false
    var flags: [String: String] = [:]
    var extra: [Variable] = []

    // Mirror run_game.sh's saved-plan lookup without launching a shell on every edit.
    var pipelinePlan: URL {
        let name = "martini-pipelines-v1"
        if !cache.isEmpty { return URL(fileURLWithPath: cache.path).appendingPathComponent(name) }
        var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
        let count = confstr(_CS_DARWIN_USER_CACHE_DIR, &buffer, buffer.count)
        if count > 0 && count <= buffer.count {
            let folder = String(decoding: buffer.prefix(count - 1).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            let saved = URL(fileURLWithPath: folder).appendingPathComponent("org.martini/martini-aot/" + name)
            if FileManager.default.fileExists(atPath: saved.path) { return saved }
        }
        return URL.homeDirectory.appendingPathComponent("Library/Caches/" + name)
    }

    var hasPlan: Bool {
        guard let info = try? pipelinePlan.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]) else { return false }
        return info.isRegularFile == true && (info.fileSize ?? 0) > 0
    }

    var needsGuest: Bool { action.plays || (action == .pipelines && discovery) }
    var needsImages: Bool { needsGuest || [.translate, .link, .probeDLLs].contains(action) }
    var builds: Bool { action == .build || (buildFirst && action != .translate) }
    // Each run owns a new directory. Limit expansion to the diagnostic file
    // controls so environment values and arbitrary paths stay literal.
    static let capturePrefix = "$(CAPTURE_DIR)/"
    var captureFiles: [String: String] {
        flags.filter { key, path in
            ["FINAL_FRAME", "FAILED_SHADER", "FAILED_BATCH"].contains(key) && path.hasPrefix(Self.capturePrefix)
        }
    }

    var needsCapture: Bool {
        (action.measures && telemetry != "off") || (action.plays && (graph || !captureFiles.isEmpty)) ||
            (action == .render && gpuCapture)
    }

    mutating func importPaths(_ env: [String: String]) {
        build = env["MARTINI_BUILD"] ?? build
        exe = env["MARTINI_EXE"] ?? exe
        unit = env["MARTINI_UNIT"] ?? unit
        dlls = env["MARTINI_DLLS"] ?? dlls
        title = env["MARTINI_TITLE_DATA"] ?? title
        cache = env["MARTINI_CACHE"] ?? env["MARTINI_CACHE_DIR"] ?? cache
        seeds = env["MARTINI_RUNTIME_SEEDS"] ?? seeds
    }
}

struct Step: Equatable {
    let name: String
    let program: String
    let arguments: [String]
    var environment: [String: String] = [:]

    static func quote(_ word: String) -> String {
        if !word.isEmpty && word.allSatisfy({ $0.isLetter || $0.isNumber || "-_./=,:+".contains($0) }) { return word }
        return "'" + word.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    var command: String {
        let exports = environment.keys.sorted().map { "\($0)=\(Self.quote(environment[$0]!))" }
        return (exports + [([program] + arguments).map(Self.quote).joined(separator: " ")]).joined(separator: " \\\n  ")
    }
}

struct Issue: Equatable {
    let page: Page
    let message: String
    let field: WritableKeyPath<Scheme, String>?
}

extension String {
    var path: String { (self as NSString).expandingTildeInPath }
}

struct LaunchPlan {
    let directory: String
    var steps: [Step] = []
    var issues: [Issue] = []
    var capture: URL?

    var script: String {
        var lines = ["cd \(Step.quote(directory))"]
        if let capture {
            lines += ["mkdir -p \(Step.quote(capture.deletingLastPathComponent().path))", "mkdir \(Step.quote(capture.path))"]
        }
        lines += steps.map(\.command)
        let setup = """
        (
        unset -m 'MARTINI_*' 'MTL_*' 2>/dev/null || true
        export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH:/opt/homebrew/opt/llvm/bin:/usr/local/opt/llvm/bin"
        """
        return setup + "\n" + lines.joined(separator: " &&\n") + "\n)"
    }

    static func runName() -> String {
        Date().ISO8601Format().replacingOccurrences(of: ":", with: "-") + "-" + UUID().uuidString.prefix(8)
    }

    private let scheme: Scheme
    private let fm = FileManager.default
    private var action: Action { scheme.action }
    private var build: String { scheme.build.path }
    private var tool: String { build + "/martini" }
    private var pipeline: Bool { action == .pipelines }

    init(_ scheme: Scheme, runName: String = LaunchPlan.runName()) {
        self.scheme = scheme
        directory = scheme.checkout.path
        validateWorkspace()
        if scheme.builds || action == .translate { prepareBuild() }
        guard action != .build else { return }

        var env: [String: String] = [:]
        if scheme.needsImages {
            require(\.exe, "Game executable")
            if !scheme.seeds.isEmpty { env["MARTINI_RUNTIME_SEEDS"] = scheme.seeds.path }
        }
        if scheme.needsGuest || action == .translate,
           let scale = scheme.flags["RENDER_SCALE"], !(0.5...1).contains(Double(scale) ?? 0) {
            issue(.display, "Set render scale between 0.5 and 1.")
        }
        if action == .translate {
            translateImages(environment: env)
            return
        }

        prepareRuntime(&env)
        var args = arguments(environment: &env)
        configureCapture(runName, arguments: &args, environment: &env)
        applyOverrides(&env)
        let program = action == .game || pipeline ? "./run_game.sh" : tool
        steps.append(Step(name: action.rawValue, program: program, arguments: args, environment: env))
    }

    private mutating func issue(_ page: Page, _ message: String, _ field: WritableKeyPath<Scheme, String>? = nil) {
        issues.append(Issue(page: page, message: message, field: field))
    }

    private func exists(_ path: String, directory: Bool) -> Bool {
        var isFolder: ObjCBool = false
        return path.hasPrefix("/") && fm.fileExists(atPath: path, isDirectory: &isFolder) && isFolder.boolValue == directory
    }

    private mutating func require(_ field: WritableKeyPath<Scheme, String>, _ name: String, folder: Bool = false, page: Page = .general) {
        if !exists(scheme[keyPath: field].path, directory: folder) { issue(page, name, field) }
    }

    private func inCheckout(_ path: String) -> Bool {
        let root = URL(fileURLWithPath: directory).resolvingSymlinksInPath().standardizedFileURL.pathComponents
        return URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL.pathComponents.starts(with: root)
    }

    private func positive(_ value: String) -> Bool { (UInt32(value) ?? 0) > 0 && value.allSatisfy(\.isNumber) }

    private mutating func validateWorkspace() {
        if !exists(directory + "/run_game.sh", directory: false) || !exists(directory + "/CMakeLists.txt", directory: false) {
            issue(.general, "Martini checkout", \.checkout)
        }
        if !build.hasPrefix("/") || inCheckout(build) || exists(build, directory: false) {
            issue(.general, "Out-of-tree build folder", \.build)
        } else if !scheme.builds && action != .translate && !fm.isExecutableFile(atPath: tool) {
            issue(.build, "Enable Build Before Running or select a built martini executable’s folder.")
        }
    }

    private mutating func prepareBuild() {
        if !positive(scheme.jobs) { issue(.build, "Use a positive job count.") }
        let existing = exists(build + "/CMakeCache.txt", directory: false)
        if scheme.configure || !existing {
            let prefix = fm.fileExists(atPath: "/opt/homebrew") ? "/opt/homebrew" : "/usr/local"
            var arguments = ["-S", directory, "-B", build, "-DCMAKE_BUILD_TYPE=\(scheme.configuration)",
                             "-DMARTINI_LINT=\(scheme.lint ? "ON" : "OFF")"]
            if !existing {
                arguments += ["-G", "Ninja", "-DCMAKE_PREFIX_PATH=\(prefix)",
                              "-DCMAKE_C_COMPILER=/usr/bin/clang", "-DCMAKE_CXX_COMPILER=/usr/bin/clang++",
                              "-DCMAKE_OBJC_COMPILER=/usr/bin/clang", "-DCMAKE_OBJCXX_COMPILER=/usr/bin/clang++"]
            }
            steps.append(Step(name: "Configure", program: "cmake", arguments: arguments))
        }
        if scheme.builds {
            let target = action == .build ? scheme.target : "martini"
            steps.append(Step(name: "Build \(target)", program: "cmake",
                              arguments: ["--build", build, "--target", target, "--parallel", scheme.jobs]))
        }
    }

    private mutating func translateImages(environment: [String: String]) {
        var env = environment
        env["MARTINI_JOBS"] = scheme.jobs
        for key in FlagGroup.translationKeys { env["MARTINI_" + key] = scheme.flags[key] }
        func translate(_ source: String, _ output: String) {
            let parent = URL(fileURLWithPath: output).deletingLastPathComponent().path
            if !output.hasPrefix("/") || !exists(parent, directory: true) || inCheckout(output) || fm.fileExists(atPath: output) {
                issue(.general, "Choose a new file outside the checkout for \(URL(fileURLWithPath: source).lastPathComponent).",
                      source == scheme.exe.path ? \.unit : \.dlls)
            }
            steps.append(Step(name: "Translate \(URL(fileURLWithPath: source).lastPathComponent)",
                              program: "./benchmarking/compile_image.sh", arguments: [build, source, output], environment: env))
        }
        if scheme.translation != "Missing DLLs" && exists(scheme.exe.path, directory: false) {
            translate(scheme.exe.path, scheme.unit.path)
        }
        if scheme.translation != "Executable" && exists(scheme.exe.path, directory: false) {
            require(\.dlls, "Translated DLL folder", folder: true)
            guard exists(scheme.dlls.path, directory: true) else { return }
            let parent = URL(fileURLWithPath: scheme.exe.path).deletingLastPathComponent()
            let keys: [URLResourceKey] = [.isRegularFileKey, .isSymbolicLinkKey]
            guard let files = try? fm.contentsOfDirectory(at: parent, includingPropertiesForKeys: keys) else {
                issue(.general, "Couldn’t read DLLs beside the executable.")
                return
            }
            for file in files.sorted(by: { $0.path < $1.path }) where file.pathExtension.lowercased() == "dll" {
                let info = try? file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                let output = scheme.dlls.path + "/" + file.lastPathComponent.lowercased() + ".dylib"
                if info?.isRegularFile == true, info?.isSymbolicLink == false, !fm.fileExists(atPath: output) {
                    translate(file.path, output)
                }
            }
        }
        if issues.isEmpty && !steps.contains(where: { $0.program == "./benchmarking/compile_image.sh" }) {
            issue(.build, "No missing DLL translations found beside the executable.")
        }
    }

    private static func validShaderIDs(_ text: String) -> Bool {
        // Match the native option list's ASCII whitespace and case handling.
        let spaces = CharacterSet(charactersIn: " \t\n\r\u{B}\u{C}")
        return text.split(separator: ",", omittingEmptySubsequences: false).allSatisfy { part in
            let id = part.trimmingCharacters(in: spaces)
            return id.utf8.count == 16 && id.allSatisfy { $0.isASCII && $0.isHexDigit }
        }
    }

    private mutating func validateGraphicsOptions() {
        if scheme.flags["VERIFY_SHADER_PACK"] == "1", scheme.flags["SHADER_PACK", default: ""].isEmpty {
            issue(.shaders, "Choose a shader pack to verify.")
        }
        if let folder = scheme.flags["SHADER_PACK"], !folder.isEmpty,
           !exists(URL(fileURLWithPath: folder.path).appendingPathComponent("pack.json").path, directory: false) {
            issue(.shaders, "Choose a shader pack folder containing pack.json.")
        }
        if let mode = scheme.flags["MATERIAL_LOD"], !["default", "guest"].contains(mode) {
            issue(.shaders, "Choose Default or Guest for material mip bias.")
        }
        if let mode = scheme.flags["RECONSTRUCTION"], mode != "default" {
            if !["leonida", "metalfx", "metalfx-temporal"].contains(mode) {
                issue(.shaders, "Choose a supported reconstruction mode.")
            } else if scheme.flags["VERIFY_SHADER_PACK"] == "1" {
                issue(.shaders, "Reset reconstruction to Default before verifying a shader pack.")
            } else if mode == "leonida" {
                let folder = scheme.flags["SHADER_PACK", default: ""]
                if folder.isEmpty || !exists(URL(fileURLWithPath: folder.path).appendingPathComponent("temporal.json").path, directory: false) {
                    issue(.shaders, "Choose a shader pack with a temporal.json reconstruction manifest.")
                }
            }
        }
        if let mode = scheme.flags["COMPUTE_GRID_BATCH"], !FlagGroup.verificationModes.contains(mode) {
            issue(.graphics, "Set indirect grid batching to 0, verify or 1.")
        }
        if let mode = scheme.flags["TILE_LIGHTNESS"], !FlagGroup.verificationModes.contains(mode) {
            issue(.shaders, "Set upscaler lightness sharing to 0, verify or 1.")
        }
        if let ids = scheme.flags["WAVE_REGIONS"], !ids.isEmpty, !Self.validShaderIDs(ids) {
            issue(.shaders, "For wave control flow, enter comma-separated 16-digit hexadecimal compute shader IDs.")
        }
        if let ids = scheme.flags["WAVE_VOTES"], !ids.isEmpty, !Self.validShaderIDs(ids) {
            issue(.shaders, "To reduce wave vote barriers, enter comma-separated 16-digit hexadecimal compute shader IDs.")
        }
        if let value = scheme.flags["REDUCE_PS_GUARDS"], !value.isEmpty,
           value != "0", value != "1", !Self.validShaderIDs(value) {
            issue(.shaders, "For pixel shader guards, enter 0, 1 or comma-separated 16-digit hexadecimal shader IDs.")
        }
        let verify = scheme.flags["VERIFY_FRAGMENT"] ?? ""
        if !verify.isEmpty && !Self.validShaderIDs(verify) {
            issue(.shaders, "To verify fragment shaders, enter comma-separated 16-digit hexadecimal shader IDs.")
        }
        if let count = scheme.flags["VERIFY_FRAGMENT_COUNT"], !count.isEmpty {
            if verify.isEmpty {
                issue(.shaders, "Select fragment shaders before setting a comparison count.")
            } else if !positive(count) {
                issue(.shaders, "Use a positive comparison count per shader.")
            }
        }
        if let mode = scheme.flags["DESCRIPTOR_REUSE"], !FlagGroup.descriptorModes.contains(mode) {
            issue(.memory, "Set descriptor reuse to 1, 0 or verify.")
        }
        if scheme.flags["METAL_RT"] == "1" && scheme.flags["RAY_QUERIES"] == nil {
            issue(.shaders, "Select ray query shaders or enter 1 for all eligible shaders.")
        }
    }

    private mutating func prepareRuntime(_ env: inout [String: String]) {
        if scheme.needsGuest { require(\.unit, "Translated executable") }
        if scheme.needsImages { require(\.dlls, "Translated DLL folder", folder: true) }
        if scheme.needsGuest {
            require(\.title, "Title data copy", folder: true)
            if exists(scheme.title.path, directory: true) && !pipeline && !fm.isWritableFile(atPath: scheme.title.path) {
                issue(.general, "The title data copy must be writable.")
            }
            if let keys = scheme.flags["KEYS"], !Self.validKeys(keys) {
                issue(.input, "Use time:key[:duration[:amount]] for each input.")
            }
            if let text = scheme.flags["MOUSE_LOOK_SENSITIVITY"], !(Double(text).map { $0 > 0 && $0.isFinite } ?? false) {
                issue(.input, "Enter a positive mouse sensitivity.")
            }
        }
        if scheme.needsGuest || pipeline {
            // Only play actions resolve per-run paths, after the folder is known.
            let files = scheme.captureFiles
            for (key, value) in scheme.flags where !value.isEmpty && files[key] == nil {
                if !scheme.needsGuest && (["KEYS", "LIVE_AFTER_KEYS"].contains(key) || FlagGroup.translationKeys.contains(key)) { continue }
                env["MARTINI_" + key] = key == "SHADER_PACK" ? value.path : value
            }
            if !scheme.cache.isEmpty {
                require(\.cache, "Existing cache folder", folder: true, page: .pipelines)
                env["MARTINI_CACHE"] = scheme.cache.path
            }
            if let n = scheme.flags["PREWARM_WORKERS"], !positive(n) { issue(.pipelines, "Use a positive prewarm worker count.") }
            if let n = scheme.flags["PASSES_PER_BUFFER"], !(1...384).contains(Int(n) ?? 0) { issue(.graphics, "Use 1–384 passes per buffer.") }
            if scheme.needsGuest, let n = scheme.flags["FRAME_PACE_TARGET"], !(0...42).contains(Int(n) ?? -1) { issue(.display, "Use 0–42 frames in flight.") }
            validateGraphicsOptions()
        }
        if action == .game || pipeline {
            env["MARTINI_BUILD"] = build
            if scheme.needsGuest {
                env["MARTINI_EXE"] = scheme.exe.path
                env["MARTINI_UNIT"] = scheme.unit.path
                env["MARTINI_DLLS"] = scheme.dlls.path
                env["MARTINI_TITLE_DATA"] = scheme.title.path
            }
        }
    }

    private mutating func arguments(environment env: inout [String: String]) -> [String] {
        var args: [String] = []
        switch action {
        case .pipelines:
            args = ["--pipelines-only", scheme.discovery ? "--discover" : "--skip-discovery", scheme.keep ? "--keep-cache" : "--update-cache"]
            if scheme.rebuild { args.append("--rebuild-cache") }
            if scheme.showProgress { args.append("--window") }
            if scheme.discovery {
                if !positive(scheme.collectionSeconds) { issue(.pipelines, "Enter positive collection seconds.") }
                env["MARTINI_COLLECTION_SECONDS"] = scheme.collectionSeconds
                env.removeValue(forKey: "MARTINI_TITLE_ASYNC")
            } else if !scheme.hasPlan {
                issue(.pipelines, "No saved plan in this cache. Enable discovery or select another cache.")
            }
        case .game, .probe:
            if action == .probe {
                args = ["probe-entry", scheme.exe.path, scheme.unit.path, scheme.dlls.path, "--title-data", scheme.title.path]
                if scheme.probeWindow { args.append("--window") }
                env["MARTINI_CONSOLE_PIPELINES"] = scheme.flags["CONSOLE_PIPELINES"] ?? "0"
            }
            if !scheme.seconds.isEmpty {
                if !positive(scheme.seconds) { issue(.general, "Enter positive run seconds or leave the limit blank.") }
                args += ["--seconds", scheme.seconds]
            }
            args += ["--unimplemented", scheme.unimplemented]
        case .render:
            if !positive(scheme.renderFrames) { issue(.general, "Enter a positive frame count.") }
            args = ["--frames", scheme.renderFrames]
            if scheme.renderMode == "Window" { args.append("--window") }
            if scheme.renderMode == "Verify" { args.append("--verify") }
        case .shaders:
            if !scheme.shaderSource.path.hasPrefix("/") || !fm.fileExists(atPath: scheme.shaderSource.path) {
                issue(.general, "Choose a shader file or folder.")
            }
            args = ["shader-info", scheme.shaderSource.path]
        case .capabilities: args = ["capabilities"]
        case .link, .probeDLLs: args = [action == .link ? "link-dlls" : "probe-dlls", scheme.exe.path, scheme.dlls.path]
        case .build, .translate: break
        }
        return args
    }

    private mutating func configureCapture(_ runName: String, arguments args: inout [String], environment env: inout [String: String]) {
        if action.measures { args += ["--telemetry", scheme.telemetry] }
        if scheme.needsCapture {
            if !scheme.captures.path.hasPrefix("/") { issue(.telemetry, "Choose a capture destination.") }
            let folder = URL(fileURLWithPath: scheme.captures.path).appendingPathComponent(runName)
            capture = folder
            var reserved: Set<String> = ["", ".", "..", "graph.jsonl", "frames.jsonl"]
            for (key, path) in scheme.captureFiles.sorted(by: { $0.key < $1.key }) where action.plays {
                let name = String(path.dropFirst(Scheme.capturePrefix.count))
                guard !name.contains("/"), reserved.insert(name.lowercased()).inserted else {
                    issue(.debug, "Use a unique filename after $(CAPTURE_DIR)/ for MARTINI_\(key).")
                    continue
                }
                env["MARTINI_" + key] = folder.appendingPathComponent(name).path
            }
            if scheme.telemetry != "off" { args += ["--jsonl", folder.appendingPathComponent("frames.jsonl").path] }
            if action.plays && scheme.graph {
                let first = scheme.route ? "route" : scheme.firstFrame
                if !(1...120).contains(scheme.frameCount) { issue(.telemetry, "Capture between 1 and 120 frames.") }
                if scheme.route && !(scheme.flags["KEYS"] ?? "").split(separator: ",").contains(where: { $0.split(separator: ":").count >= 3 }) {
                    issue(.input, "Route capture needs a timed key, such as 10:W:2.")
                }
                if !scheme.route && (UInt64(first).map { $0 <= UInt64.max - UInt64(max(scheme.frameCount, 1) - 1) } != true || !first.allSatisfy(\.isNumber)) {
                    issue(.telemetry, "Enter a valid first frame number.")
                }
                env["MARTINI_FRAME_GRAPH"] = folder.appendingPathComponent("graph.jsonl").path
                env["MARTINI_FRAME_GRAPH_FRAMES"] = "\(first),\(scheme.frameCount)"
                if scheme.images != "none" { env["MARTINI_FRAME_GRAPH_IMAGES"] = scheme.images }
            }
            if action == .render && scheme.gpuCapture {
                if scheme.telemetry != "deep" { issue(.telemetry, "Metal trace capture requires deep telemetry.") }
                env["MTL_CAPTURE_ENABLED"] = "1"
                args += ["--gpu-capture", folder.appendingPathComponent("render.gputrace").path]
            }
        }
    }

    private mutating func applyOverrides(_ env: inout [String: String]) {
        let reserved = Set(FlagGroup.flags.map(\.variable)).union([
            "MARTINI_BUILD", "MARTINI_EXE", "MARTINI_UNIT", "MARTINI_DLLS", "MARTINI_TITLE_DATA",
            "MARTINI_RUNTIME_SEEDS", "MARTINI_CACHE", "MARTINI_CACHE_DIR", "MARTINI_COLLECTION_SECONDS",
            "MARTINI_FRAME_GRAPH", "MARTINI_FRAME_GRAPH_FRAMES", "MARTINI_FRAME_GRAPH_IMAGES", "MARTINI_COLLECTING"
        ])
        for item in scheme.extra where item.enabled {
            guard item.key.range(of: #"^(MARTINI|MTL)_[A-Z0-9_]+$"#, options: .regularExpression) != nil else {
                issue(.environment, "Use MARTINI_ or MTL_ followed by uppercase letters, digits or underscores.")
                continue
            }
            if reserved.contains(item.key) || env[item.key] != nil {
                issue(.environment, "Remove the duplicate setting \(item.key).")
            } else { env[item.key] = item.value }
        }
    }

    private static func validKeys(_ text: String) -> Bool {
        text.split(separator: ",", omittingEmptySubsequences: false).allSatisfy { part in
            let values = part.split(separator: ":", omittingEmptySubsequences: false)
            guard (2...4).contains(values.count) else { return false }
            let key = values[1]
            let named = ["Enter", "Esc", "Tab", "Back", "Up", "Down", "Left", "Right"]
            guard named.contains(String(key)) || (key.count == 1 && key.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) })) else { return false }
            return values.indices.filter { $0 != 1 }.allSatisfy { i in
                guard let value = Double(values[i]) else { return false }
                return (0...(i == 3 ? 1.0 : 86400)).contains(value)
            }
        }
    }
}
