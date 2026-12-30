import Foundation
import Testing
@testable import MartiniLauncher

private final class Fixture {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("Martini's tests \(UUID())")
    var scheme = Scheme()

    init() throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        scheme.build = root.path
        scheme.exe = root.appendingPathComponent("Game Files.exe").path
        scheme.unit = root.appendingPathComponent("Game.dylib").path
        scheme.dlls = root.path
        scheme.title = root.path
        scheme.captures = root.path
        scheme.cache = root.path
        for file in ["Game Files.exe", "Game.dylib", "martini-pipelines-v1", "CMakeCache.txt"] {
            try Data([1]).write(to: root.appendingPathComponent(file))
        }
        try install("""
        #!/bin/sh
        printf '%s\\n' "$@"
        echo "output=$MARTINI_OUTPUT" >&2
        """)
    }

    func install(_ text: String) throws {
        let url = root.appendingPathComponent("martini")
        try text.write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    }

    deinit { try? FileManager.default.removeItem(at: root) }
}

struct LaunchPlanTests {
    @Test func flagSemantics() throws {
        let flags = FlagGroup.flags
        #expect(Set(flags.map(\.id)).count == flags.count)
        for flag in flags where [.off, .on, .inverted, .upload].contains(flag.kind) {
            let initial = flag.isOn(nil)
            #expect(flag.setting(initial) == nil)
            #expect(flag.isOn(flag.setting(!initial)) == !initial)
        }
        let cache = try #require(flags.first { $0.id == "NO_SHADER_CACHE" })
        #expect(cache.setting(false) == "1")
        let mouse = try #require(flags.first { $0.id == "MOUSE_LOOK" })
        #expect(mouse.setting(false) == "0")
        for id in ["CACHE_UPLOADS", "UPLOAD_CHUNKS"] {
            let upload = try #require(flags.first { $0.id == id })
            #expect(upload.isOn(nil) == (id == "CACHE_UPLOADS"))
            #expect(upload.isOn(nil, builder: true))
            #expect(upload.setting(true, builder: true) == nil)
            #expect(upload.setting(false, builder: true) == "0")
            #expect(!upload.isOn("0", builder: true))
            #expect(!upload.isOn("0"))
        }
    }

    @Test func graphicsDefaultsAndOverrides() throws {
        let f = try Fixture()
        var s = f.scheme
        let kinds = Dictionary(uniqueKeysWithValues: FlagGroup.flags.map { ($0.id, $0.kind) })
        #expect(kinds["REDUCE_PS_GUARDS"] == .text("Verified materials"))
        #expect(kinds["DESCRIPTOR_REUSE"] == .choice(["1", "0", "verify"]))
        #expect(kinds["RT_PROBE"] == .off)
        let base = try #require(LaunchPlan(s).steps.last)
        for key in ["REDUCE_PS_GUARDS", "VERIFY_FRAGMENT", "VERIFY_FRAGMENT_COUNT", "RT_PROBE", "DESCRIPTOR_REUSE"] {
            #expect(base.environment["MARTINI_" + key] == nil)
        }
        let ids = "1cd9bc634417a981, 01999631EAAFE981"
        s.flags = ["VERIFY_FRAGMENT": ids, "VERIFY_FRAGMENT_COUNT": "5", "RT_PROBE": "1"]
        for (guards, reuse) in [("0", "0"), ("1", "1"), (ids, "verify")] {
            s.flags["REDUCE_PS_GUARDS"] = guards
            s.flags["DESCRIPTOR_REUSE"] = reuse
            let plan = LaunchPlan(s)
            #expect(plan.issues.isEmpty)
            let step = try #require(plan.steps.last)
            for (key, value) in s.flags {
                #expect(step.environment["MARTINI_" + key] == value)
            }
        }
    }

    @Test func computeAndHeapOverrides() throws {
        let f = try Fixture()
        var s = f.scheme
        let flags = Dictionary(uniqueKeysWithValues: FlagGroup.flags.map { ($0.id, $0) })
        let base = try #require(LaunchPlan(s).steps.last)
        #expect(flags["WAVE_VOTES"]?.kind == .text("Compute shader IDs"))
        #expect(flags["WAVE_REGIONS"]?.kind == .text("Compute shader IDs"))
        #expect(flags["COMPUTE_GRID_BATCH"]?.kind == .choice(["default", "0", "verify", "1"]))
        #expect(flags["TILE_LIGHTNESS"]?.kind == .choice(["default", "0", "verify", "1"]))
        let toggles = ["COMPUTE_GRID_WRITER", "COMPUTE_GRID_SPLIT", "KEEP_HEAP_TABLES", "INFLIGHT_UPLOADS",
                       "UPLOAD_BIP", "TRACE_COMMAND_SCHEDULE", "TRACE_COMPUTE", "SHADER_INTERFACES"]
        for key in ["WAVE_VOTES", "WAVE_REGIONS", "COMPUTE_GRID_BATCH", "TILE_LIGHTNESS"] + toggles {
            #expect(base.environment["MARTINI_" + key] == nil)
        }
        for key in toggles {
            let flag = try #require(flags[key])
            #expect(flag.kind == .off)
            #expect(flag.setting(false) == nil)
            s.flags[key] = flag.setting(true)
            #expect(s.flags[key] == "1")
        }
        s.flags["WAVE_VOTES"] = "191ecaed66eea3b1, 65DE113E23FA4FDD"
        s.flags["WAVE_REGIONS"] = "f0c91b4d2578f5bf, 4FB416369FC50B6E"
        for mode in ["0", "verify", "1"] {
            s.flags["COMPUTE_GRID_BATCH"] = mode
            s.flags["TILE_LIGHTNESS"] = mode
            let plan = LaunchPlan(s)
            #expect(plan.issues.isEmpty)
            let step = try #require(plan.steps.last)
            for (key, value) in s.flags {
                #expect(step.environment["MARTINI_" + key] == value)
            }
        }
        // The runtime ignores BIP without in-flight reuse. A saved override
        // must neither block a launch nor silently enable its prerequisite.
        s.flags = ["UPLOAD_BIP": "1"]
        let standalone = LaunchPlan(s)
        #expect(standalone.issues.isEmpty)
        let command = try #require(standalone.steps.last)
        #expect(command.environment["MARTINI_UPLOAD_BIP"] == "1")
        #expect(command.environment["MARTINI_INFLIGHT_UPLOADS"] == nil)
        s.flags = ["TILE_LIGHTNESS": "bad"]
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
        s.flags = ["COMPUTE_GRID_BATCH": "other"]
        #expect(LaunchPlan(s).issues.map(\.page) == [.graphics])
    }

    @Test func nativeShaderPack() throws {
        let f = try Fixture()
        var s = f.scheme
        #expect(FlagGroup.flags.first { $0.id == "SHADER_PACK" }?.kind == .folder)
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_SHADER_PACK"] == nil)
        s.flags["VERIFY_SHADER_PACK"] = "1"
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
        s.flags["SHADER_PACK"] = f.root.path
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
        try Data("{}".utf8).write(to: f.root.appendingPathComponent("pack.json"))
        let plan = LaunchPlan(s)
        #expect(plan.issues.isEmpty)
        #expect(plan.steps.last?.environment["MARTINI_SHADER_PACK"] == f.root.path)
        #expect(plan.steps.last?.environment["MARTINI_VERIFY_SHADER_PACK"] == "1")
    }

    @Test func materialTextureBindings() throws {
        let f = try Fixture()
        var s = f.scheme
        let flag = try #require(FlagGroup.flags.first { $0.id == "MATERIAL_HEAP" })
        #expect(flag.isOn(nil))
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_MATERIAL_HEAP"] == nil)
        s.flags[flag.id] = flag.setting(false)
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_MATERIAL_HEAP"] == "0")
        s.flags[flag.id] = flag.setting(true)
        #expect(s.flags[flag.id] == nil)
    }

    @Test func materialMipBias() throws {
        let f = try Fixture()
        var s = f.scheme
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_MATERIAL_LOD"] == nil)
        s.flags = ["MATERIAL_LOD": "guest"]
        #expect(LaunchPlan(s).issues.isEmpty)
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_MATERIAL_LOD"] == "guest")
        s.flags = ["MATERIAL_LOD": "-2"]
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
    }

    @Test func reconstructionExperiments() throws {
        let f = try Fixture()
        var s = f.scheme
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_RECONSTRUCTION"] == nil)
        for mode in ["metalfx", "metalfx-temporal"] {
            s.flags = ["RECONSTRUCTION": mode]
            #expect(LaunchPlan(s).issues.isEmpty)
            #expect(LaunchPlan(s).steps.last?.environment["MARTINI_RECONSTRUCTION"] == mode)
        }
        s.flags = ["RECONSTRUCTION": "leonida"]
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
        s.flags["SHADER_PACK"] = f.root.path
        for manifest in ["pack.json", "temporal.json"] {
            try Data("{}".utf8).write(to: f.root.appendingPathComponent(manifest))
        }
        #expect(LaunchPlan(s).issues.isEmpty)
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_RECONSTRUCTION"] == "leonida")
        s.flags["VERIFY_SHADER_PACK"] = "1"
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
    }

    @Test func invalidGraphicsOverrides() throws {
        let f = try Fixture()
        var s = f.scheme
        let id = "1cd9bc634417a981"
        for key in ["REDUCE_PS_GUARDS", "VERIFY_FRAGMENT", "WAVE_VOTES", "WAVE_REGIONS"] {
            for invalid in ["2", "1cd9", "0x" + id, id + "0", id + ",", "," + id,
                            id + ",," + id, id + ",0", "1cd9bc634417a98g", "１cd9bc634417a981"] {
                s.flags = [key: invalid]
                #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
            }
        }
        for invalid in ["0", "1"] {
            for key in ["VERIFY_FRAGMENT", "WAVE_VOTES", "WAVE_REGIONS"] {
                s.flags = [key: invalid]
                #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
            }
        }
        s.flags = ["VERIFY_FRAGMENT_COUNT": "2"]
        #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
        s.flags = ["VERIFY_FRAGMENT": id]
        #expect(LaunchPlan(s).issues.isEmpty)
        for invalid in ["0", "-1", "1.5", "two"] {
            s.flags["VERIFY_FRAGMENT_COUNT"] = invalid
            #expect(LaunchPlan(s).issues.map(\.page) == [.shaders])
        }
        s.flags = ["DESCRIPTOR_REUSE": "other"]
        #expect(LaunchPlan(s).issues.map(\.page) == [.memory])
        s.action = .render
        #expect(LaunchPlan(s).issues.isEmpty)
    }

    @Test func isolatedSchemes() throws {
        var scheme = Scheme()
        scheme.importPaths(["MARTINI_BUILD": "/tmp/build", "MARTINI_CACHE_DIR": "/fallback", "MARTINI_CACHE": "/cache"])
        #expect(scheme.cache == "/cache")
        scheme.flags = ["FRAME_OVERLAP": "1", "OUTPUT": "1664x936"]
        scheme.extra = [Variable(key: "MARTINI_EXPERIMENT", value: "x y")]
        let copy = try JSONDecoder().decode(Scheme.self, from: JSONEncoder().encode(scheme))
        #expect(copy == scheme)
    }

    @Test func gameAndCapture() throws {
        let f = try Fixture()
        var s = f.scheme
        let base = LaunchPlan(s)
        #expect(base.issues.isEmpty)
        #expect(base.steps.count == 1)
        #expect(base.steps[0].program == "./run_game.sh")
        #expect(base.steps[0].arguments == ["--unimplemented", "trap", "--telemetry", "off"])
        #expect(base.capture == nil)
        #expect(base.steps[0].environment["MARTINI_EMPTY_DISPATCH"] == nil)
        s.graph = true
        s.images = "passes"
        s.frameCount = 120
        s.firstFrame = "384"
        s.seconds = "60"
        s.flags = ["OUTPUT": "1920x1080", "RENDER_SCALE": "0.6667", "REDUCE_PS_GUARDS": "1"]
        s.flags["EMPTY_DISPATCH"] = "verify"
        let graph = LaunchPlan(s, runName: "capture")
        let command = try #require(graph.steps.last)
        #expect(graph.issues.isEmpty)
        #expect(!command.arguments.contains("--jsonl"))
        #expect(command.environment["MARTINI_FRAME_GRAPH"] == f.root.path + "/capture/graph.jsonl")
        #expect(command.environment["MARTINI_FRAME_GRAPH_FRAMES"] == "384,120")
        #expect(command.environment["MARTINI_FRAME_GRAPH_IMAGES"] == "passes")
        s.images = "sequence"
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_FRAME_GRAPH_IMAGES"] == "sequence")
        s.images = "passes"
        #expect(command.environment["MARTINI_REDUCE_PS_GUARDS"] == "1")
        #expect(command.environment["MARTINI_EMPTY_DISPATCH"] == "verify")
        s.telemetry = "deep"
        s.route = true
        s.flags["KEYS"] = "5:Enter"
        #expect(LaunchPlan(s).issues.map(\.page) == [.input])
        s.flags["KEYS"] = "5:Enter,10:W:2:0.75"
        let route = LaunchPlan(s, runName: "route")
        #expect(route.issues.isEmpty)
        #expect(route.steps.last?.environment["MARTINI_FRAME_GRAPH_FRAMES"] == "route,120")
        #expect(route.steps.last?.arguments.suffix(2) == ["--jsonl", f.root.path + "/route/frames.jsonl"])
        s.graph = false
        let timings = LaunchPlan(s)
        #expect(timings.steps.last?.environment["MARTINI_FRAME_GRAPH"] == nil)
        #expect(timings.capture != route.capture)
    }

    @Test func perRunDiagnosticFiles() throws {
        let f = try Fixture()
        var s = f.scheme
        s.action = .probe
        s.flags = ["FINAL_FRAME": "$(CAPTURE_DIR)/final.ppm", "FAILED_BATCH": "$(CAPTURE_DIR)/failed.dxbc.batch",
                   "FAILED_SHADER": "$(CAPTURE_DIR)/failed.dxbc"]
        let first = LaunchPlan(s, runName: "first")
        #expect(first.issues.isEmpty)
        #expect(first.capture?.path == f.root.path + "/first")
        #expect(!first.script.contains("$(CAPTURE_DIR)"))
        for (key, value) in s.flags {
            #expect(first.steps.last?.environment["MARTINI_" + key] == value.replacingOccurrences(of: "$(CAPTURE_DIR)", with: f.root.path + "/first"))
        }
        s.telemetry = "deep"
        let second = LaunchPlan(s, runName: "second")
        #expect(second.steps.last?.environment["MARTINI_FINAL_FRAME"] == f.root.path + "/second/final.ppm")
        for action in [Action.pipelines, .render] {
            var other = s
            other.action = action
            let plan = LaunchPlan(other)
            #expect(plan.issues.isEmpty)
            #expect(!plan.script.contains("$(CAPTURE_DIR)"))
            #expect(plan.steps.last?.environment["MARTINI_FAILED_SHADER"] == nil)
        }
        for path in ["../other", "frames.jsonl", "GRAPH.jsonl", "failed.dxbc", ""] {
            s.flags["FINAL_FRAME"] = "$(CAPTURE_DIR)/" + path
            #expect(LaunchPlan(s).issues.map(\.page) == [.debug])
        }
        s.telemetry = "off"
        s.flags = ["FINAL_FRAME": "/tmp/literal.ppm"]
        #expect(LaunchPlan(s).capture == nil)
        #expect(LaunchPlan(s).steps.last?.environment["MARTINI_FINAL_FRAME"] == "/tmp/literal.ppm")
    }

    @Test func independentPipelineControls() throws {
        let f = try Fixture()
        var s = f.scheme
        s.action = .pipelines
        s.telemetry = "deep"
        s.graph = true
        s.showProgress = true
        s.flags = ["KEYS": "5:Enter", "OUTPUT": "1920x1080", "NO_PIPELINE_ARCHIVE": "1"]
        for discover in [false, true] {
            for keep in [false, true] {
                for rebuild in [false, true] {
                    s.discovery = discover
                    s.keep = keep
                    s.rebuild = rebuild
                    let plan = LaunchPlan(s)
                    let step = try #require(plan.steps.last)
                    #expect(plan.issues.isEmpty)
                    #expect(plan.capture == nil)
                    var expected = ["--pipelines-only", discover ? "--discover" : "--skip-discovery",
                                    keep ? "--keep-cache" : "--update-cache"]
                    if rebuild { expected.append("--rebuild-cache") }
                    #expect(step.arguments == expected + ["--window"])
                    #expect(step.environment["MARTINI_FRAME_GRAPH"] == nil)
                    #expect(step.environment["MARTINI_NO_PIPELINE_ARCHIVE"] == "1")
                    #expect(step.environment["MARTINI_EXE"] == (discover ? s.exe : nil))
                    #expect(step.environment["MARTINI_COLLECTION_SECONDS"] == (discover ? "240" : nil))
                    #expect(step.environment["MARTINI_KEYS"] == (discover ? "5:Enter" : nil))
                }
            }
        }
        s.discovery = false
        s.exe = ""
        s.dlls = ""
        s.unit = ""
        s.title = ""
        #expect(LaunchPlan(s).issues.isEmpty)
        s.discovery = true
        #expect(LaunchPlan(s).issues.count == 4)
    }

    @Test func configurationAndTranslation() throws {
        let f = try Fixture()
        var s = f.scheme
        s.buildFirst = true
        #expect(LaunchPlan(s).steps.map(\.program) == ["cmake", "./run_game.sh"])
        s.configure = true
        s.lint = false
        s.action = .build
        s.target = "translate-image"
        let build = LaunchPlan(s)
        #expect(build.steps.count == 2)
        #expect(build.steps.first?.arguments.contains("-DMARTINI_LINT=OFF") == true)
        #expect(build.steps.last?.arguments.contains("translate-image") == true)
        s.action = .translate
        s.flags = ["RENDER_SCALE": "0.75", "OUTPUT": "1664x936", "INTERFACE_PLANE": "1", "REPORT_HDR": "1"]
        #expect(!LaunchPlan(s).issues.isEmpty)
        s.unit = f.root.path + "/new.dylib"
        s.translation = "Executable and Missing DLLs"
        for name in ["Input.DLL", "Prior.DLL", "prior.dll.dylib"] { try Data().write(to: f.root.appendingPathComponent(name)) }
        let plan = LaunchPlan(s)
        #expect(plan.issues.isEmpty)
        #expect(plan.steps.map(\.program) == ["cmake", "./benchmarking/compile_image.sh", "./benchmarking/compile_image.sh"])
        #expect(plan.steps.last?.arguments.last == f.root.path + "/input.dll.dylib")
        #expect(plan.steps.last?.environment["MARTINI_INTERFACE_PLANE"] == "1")
        #expect(plan.steps.last?.environment["MARTINI_REPORT_HDR"] == nil)
    }

    @Test func invalidInputs() throws {
        let f = try Fixture()
        var s = f.scheme
        s.seconds = "0"
        s.graph = true
        s.frameCount = 121
        s.firstFrame = String(UInt64.max)
        s.flags = ["KEYS": "3:bad", "RENDER_SCALE": "nan", "PASSES_PER_BUFFER": "385", "PREWARM_WORKERS": "-1"]
        s.extra = [Variable(key: "MARTINI_OUTPUT", value: "override"), Variable(key: "bad key", value: "1")]
        let issues = LaunchPlan(s).issues
        #expect(Set(issues.map(\.page)) == [.general, .input, .display, .graphics, .pipelines, .telemetry, .environment])
        s.action = .build
        #expect(LaunchPlan(s).issues.isEmpty)
        s.build = s.checkout + "/build"
        #expect(!LaunchPlan(s).issues.isEmpty)
    }

    @Test func renderOnly() throws {
        let f = try Fixture()
        var s = f.scheme
        s.action = .render
        s.renderMode = "Verify"
        s.gpuCapture = true
        #expect(!LaunchPlan(s).issues.isEmpty)
        s.telemetry = "deep"
        let plan = LaunchPlan(s)
        #expect(plan.issues.isEmpty)
        let step = try #require(plan.steps.last)
        #expect(step.arguments.contains("--verify"))
        #expect(!step.arguments.contains("--window"))
        #expect(step.arguments.contains("--gpu-capture"))
        #expect(step.environment["MTL_CAPTURE_ENABLED"] == "1")
    }

    @MainActor @Test func processEnvironmentAndConsole() async throws {
        let f = try Fixture()
        var s = f.scheme
        s.flags = ["OUTPUT": "2560x1440"]
        let plan = LaunchPlan(s)
        let step = try #require(plan.steps.last)
        let clean = RunSession.environment(for: step, inheriting: ["MARTINI_FRAME_GRAPH": "stale", "MTL_HUD_ENABLED": "1", "HOME": "/tmp"])
        #expect(clean["MARTINI_FRAME_GRAPH"] == nil)
        #expect(clean["MTL_HUD_ENABLED"] == nil)
        #expect(clean["HOME"] == "/tmp")
        let session = RunSession()
        await session.run(plan)
        #expect(!session.failed && !session.running)
        #expect(session.output.contains("guest\n\(s.exe)\n\(s.unit)"))
        #expect(session.output.contains("output=2560x1440"))
    }

    @MainActor @Test func copiedZshCommandUsesLiteralValues() async throws {
        let f = try Fixture()
        var s = f.scheme
        s.extra = [Variable(key: "MARTINI_EXPERIMENT", value: "a'b $(echo unexpected)")]
        try f.install("""
        #!/bin/sh
        printf '%s\\n' "$MARTINI_EXPERIMENT"
        test -z "${MARTINI_FRAME_GRAPH+x}"
        """)
        var plan = LaunchPlan(s)
        plan.steps = [Step(name: "Copied command", program: "/bin/zsh", arguments: ["-f", "-c", plan.script],
                           environment: ["MARTINI_FRAME_GRAPH": "stale"])]
        let session = RunSession()
        await session.run(plan)
        #expect(!session.failed)
        #expect(session.output.contains("\na'b $(echo unexpected)\n"))
    }

    @MainActor @Test func failureStopsSubsequentStages() async throws {
        let f = try Fixture()
        var plan = LaunchPlan(f.scheme)
        plan.steps.insert(Step(name: "First", program: "/usr/bin/false", arguments: []), at: 0)
        let session = RunSession()
        await session.run(plan)
        #expect(session.failed && !session.running)
        #expect(!session.output.contains("run_game.sh"))
    }

    @MainActor @Test func cancellationStopsWorkers() async throws {
        let f = try Fixture()
        try f.install("#!/bin/sh\nsleep 12 &\necho worker-ready\nwait\n")
        let plan = LaunchPlan(f.scheme)
        let session = RunSession()
        let start = Date()
        let task = Task { await session.run(plan) }
        for _ in 0..<100 {
            if session.output.contains("worker-ready") { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        session.stop()
        await task.value
        #expect(session.status == "Stopped")
        #expect(!session.running)
        #expect(Date().timeIntervalSince(start) < 8)
    }
    @MainActor @Test func pipelineWrapperIsolatesChanges() async throws {
        let f = try Fixture()
        var scheme = f.scheme
        scheme.action = .pipelines
        scheme.keep = true
        scheme.rebuild = true
        scheme.discovery = true
        scheme.showProgress = true
        scheme.collectionSeconds = "8"
        scheme.graph = true
        scheme.telemetry = "deep"
        try f.install("""
        #!/bin/sh
        set -eu
        test "$MARTINI_AOT" = 1
        test -z "${MARTINI_FRAME_GRAPH+x}"
        if [ "$1" = guest ]; then
            test "$6" != "$MARTINI_TITLE_DATA"
            test "$9" = 8
            test "$MARTINI_KEYS" = '42:Enter:0.25'
            echo 'Martini collection complete'
        else
            test "$1" = pipelines
            test "$2" = --window
            test -f "$MARTINI_CACHE/martini-pipelines-v1"
            echo 'temporary' > "$MARTINI_CACHE/martini-gpu-output"
            echo 'isolated pipeline preparation'
        fi
        """)
        let session = RunSession()
        let plan = LaunchPlan(scheme)
        #expect(plan.issues.isEmpty)
        await session.run(plan)
        #expect(!session.failed, "\(session.output)")
        #expect(session.output.contains("isolated pipeline preparation"))
        #expect(!FileManager.default.fileExists(atPath: f.root.path + "/martini-gpu-output"))
        try Data().write(to: scheme.pipelinePlan)
        scheme.discovery = false
        #expect(LaunchPlan(scheme).issues.map(\.page) == [.pipelines])
    }

    @MainActor @Test func captureDoesNotOverwrite() async throws {
        let f = try Fixture()
        var scheme = f.scheme
        scheme.telemetry = "deep"
        scheme.graph = true
        let plan = LaunchPlan(scheme, runName: "capture")
        let folder = try #require(plan.capture)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let session = RunSession()
        await session.run(plan)
        #expect(session.failed)
        #expect(!session.output.contains("[1/1]"))
    }
    @MainActor @Test func verboseConsoleKeepsTailAndFinalPartialLine() async throws {
        let f = try Fixture()
        try f.install("""
        #!/bin/sh
        /usr/bin/yes "trace data" | /usr/bin/head -n 90000
        printf 'final diagnostic' >&2
        """)
        let session = RunSession()
        await session.run(LaunchPlan(f.scheme))
        #expect(!session.failed)
        #expect(session.output.utf8.count <= 256_000)
        #expect(session.output.contains("final diagnostic"))
    }
}
