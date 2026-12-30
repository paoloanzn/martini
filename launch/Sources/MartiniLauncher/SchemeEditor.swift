import SwiftUI

struct SchemeEditor: View {
    @Binding var scheme: Scheme
    let page: Page
    let search: String
    let modified: Bool

    private var query: String { search.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var filtering: Bool { !query.isEmpty || modified }

    private func matches(_ text: String) -> Bool {
        query.isEmpty || text.localizedCaseInsensitiveContains(query)
    }

    private var groups: [FlagGroup] {
        FlagGroup.all.compactMap { group in
            guard filtering || group.page == page else { return nil }
            let flags = group.flags.filter {
                (!modified || scheme.flags[$0.id] != nil) &&
                matches("\(group.page.rawValue) \(group.name) \($0.label) \($0.variable)")
            }
            return flags.isEmpty ? nil : FlagGroup(group.page, group.name, flags)
        }
    }

    private var panels: [Page] {
        guard !modified else { return [] }
        let terms: [(Page, String)] = [
            (.general, "workspace checkout project run game time limit executable imports martini_build martini_exe martini_unit martini_dlls martini_title_data --title-data --seconds --unimplemented --frames --verify --window shader-info probe-entry"),
            (.build, "CMake configure ninja lint jobs target martini_jobs martini_runtime_seeds"),
            (.pipelines, "cache martini_cache martini_cache_dir martini_aot --pipelines-only --discover --skip-discovery --update-cache --keep-cache --rebuild-cache --window martini_collection_seconds"),
            (.telemetry, "capture --jsonl light deep frames --gpu-capture MTL_CAPTURE_ENABLED martini_frame_graph martini_frame_graph_frames martini_frame_graph_images route passes"),
            (.environment, "variables custom MTL")
        ]
        return terms.compactMap { panel, keywords in
            let show = query.isEmpty ? panel == page : matches(panel.rawValue + " " + keywords)
            return show ? panel : nil
        }
    }

    var body: some View {
        let sections = groups
        let visible = panels
        Form {
            if visible.contains(.general) { general }
            if visible.contains(.build) { build }
            if visible.contains(.pipelines) { pipelines }
            if visible.contains(.telemetry) { telemetry }
            if visible.contains(.environment) { environment }
            ForEach(sections) { group in
                Section {
                    ForEach(group.flags) { flag in
                        FlagRow(flag: flag, values: $scheme.flags)
                    }
                } header: {
                    Text(filtering ? "\(group.page.rawValue)  ›  \(group.name)" : group.name)
                } footer: {
                    if !filtering { footer(group) }
                }
            }
            if sections.isEmpty && visible.isEmpty {
                if query.isEmpty {
                    ContentUnavailableView("No Modified Flags", systemImage: "slider.horizontal.3",
                                           description: Text("Changes to runtime flags appear here."))
                } else {
                    ContentUnavailableView.search(text: query)
                }
            }
        }
        .formStyle(.grouped)
        .id(filtering ? "filter" : page.rawValue)
    }

    @ViewBuilder private var general: some View {
        Section {
            Picker("Action", selection: $scheme.action) {
                ForEach(Action.allCases, id: \.self) { action in
                    Label(action.rawValue, systemImage: action.symbol).tag(action)
                }
            }
            if scheme.action.plays {
                LabeledContent("Time limit") {
                    TextField("Time limit", text: $scheme.seconds, prompt: Text("Unlimited")).labelsHidden().multilineTextAlignment(.trailing).frame(width: 100)
                    Text("seconds").foregroundStyle(.secondary)
                }
                Picker("Unimplemented imports", selection: $scheme.unimplemented) {
                    Text("Trap").tag("trap")
                    Text("Return Zero").tag("zero")
                }
                if scheme.action == .probe { Toggle("Show guest window", isOn: $scheme.probeWindow) }
            } else if scheme.action == .render {
                LabeledContent("Frames") { TextField("Frames", text: $scheme.renderFrames).labelsHidden().multilineTextAlignment(.trailing) }
                Picker("Output", selection: $scheme.renderMode) {
                    ForEach(["Offscreen", "Window", "Verify"], id: \.self) { Text($0) }
                }.pickerStyle(.segmented)
            } else if scheme.action == .shaders {
                PathRow("Shader source", "File or folder", .either, $scheme.shaderSource)
            }
        } header: {
            Text("Launch")
        } footer: {
            Text(scheme.action.description)
        }
        Section("Workspace") {
            PathRow("Checkout", "Martini repository", .folder, $scheme.checkout)
            PathRow("Build folder", "Out-of-tree CMake build", .folder, $scheme.build).help("MARTINI_BUILD")
            if scheme.action != .build && scheme.action != .translate {
                Toggle("Build before running", isOn: $scheme.buildFirst)
            }
        }
        if scheme.needsImages || !query.isEmpty {
            Section {
                PathRow("Executable", "Game.exe", .file, $scheme.exe).help("MARTINI_EXE")
                if scheme.needsGuest || (scheme.action == .translate && scheme.translation != "Missing DLLs") || !query.isEmpty {
                    PathRow("Translated EXE", "Game.dylib", scheme.action == .translate ? .output : .file, $scheme.unit)
                        .help("MARTINI_UNIT")
                }
                if scheme.action != .translate || scheme.translation != "Executable" || !query.isEmpty {
                    PathRow("Translated DLLs", "Folder of .dll.dylib files", .folder, $scheme.dlls).help("MARTINI_DLLS")
                }
                if scheme.needsGuest || !query.isEmpty {
                    PathRow("Title data", "Writable copy", .folder, $scheme.title).help("MARTINI_TITLE_DATA")
                }
            } header: {
                Text("Guest files")
            } footer: {
                if scheme.needsGuest {
                    Text(scheme.action == .pipelines ? "Discovery runs on a temporary copy of the title data." :
                         "Use a writable copy of the title data. The game can change its saves.")
                }
            }
        }
    }

    @ViewBuilder private var build: some View {
        Section {
            Toggle("Build before running", isOn: $scheme.buildFirst)
            Picker("Build-only target", selection: $scheme.target) {
                ForEach(["martini", "translate-image", "summarize", "guest-tests", "all"], id: \.self) { Text($0) }
            }
            LabeledContent("Parallel jobs") { TextField("Parallel jobs", text: $scheme.jobs).labelsHidden().multilineTextAlignment(.trailing) }
        } header: { Text("Build") } footer: {
            Text("Building before a run always targets martini. Use ⌘B to build the selected target on its own.")
        }
        Section {
            Toggle("Reconfigure existing builds", isOn: $scheme.configure)
            Picker("Configuration", selection: $scheme.configuration) {
                ForEach(["Debug", "Release", "RelWithDebInfo", "MinSizeRel"], id: \.self) { Text($0) }
            }
            Toggle("Run lint checks", isOn: $scheme.lint)
        } header: { Text("CMake") } footer: {
            Text("New build folders use Ninja. Existing builds keep their configuration unless you reconfigure them.")
        }
        Section {
            Picker("Translate", selection: $scheme.translation) {
                ForEach(["Executable", "Missing DLLs", "Executable and Missing DLLs"], id: \.self) { Text($0) }
            }
            PathRow("Runtime seeds", "Beside each library", .file, $scheme.seeds).help("MARTINI_RUNTIME_SEEDS")
        } header: { Text("Image translation") } footer: {
            Text("Choose Translate Images in the toolbar and set paths in General. Translation uses the display settings below and up to six parallel jobs. Existing files are preserved.")
        }
        Section("Executable settings") {
            LabeledContent("Output", value: scheme.flags["OUTPUT"] ?? "1280x720")
            LabeledContent("Render scale", value: scheme.flags["RENDER_SCALE"] ?? "⅔")
            LabeledContent("Upscaler", value: scheme.flags["UPSCALER"] ?? "6")
        }
    }

    @ViewBuilder private var pipelines: some View {
        Section {
            PathRow("Cache folder", "Automatic", .folder, $scheme.cache).help("MARTINI_CACHE or MARTINI_CACHE_DIR")
            LabeledContent("Saved plan") {
                if scheme.hasPlan {
                    Button("Show in Finder", systemImage: "doc.text") {
                        NSWorkspace.shared.activateFileViewerSelecting([scheme.pipelinePlan])
                    }.buttonStyle(.link).help(scheme.pipelinePlan.path)
                } else {
                    Text("No plan found").foregroundStyle(.secondary).help(scheme.pipelinePlan.path)
                }
            }
            Picker("Discovery", selection: $scheme.discovery) {
                Text("Use Saved Plan").tag(false)
                Text("Run Guest First").tag(true)
            }.pickerStyle(.segmented)
            if scheme.discovery {
                LabeledContent("Collection time") {
                    TextField("Collection time", text: $scheme.collectionSeconds).labelsHidden().frame(width: 72).multilineTextAlignment(.trailing)
                    Text("seconds").foregroundStyle(.secondary)
                }.help("MARTINI_COLLECTION_SECONDS")
            }
            Toggle("Rebuild from shader inputs", isOn: $scheme.rebuild).help("--rebuild-cache")
            Toggle("Discard cache changes", isOn: $scheme.keep).help("--keep-cache")
            Toggle("Show preparation window", isOn: $scheme.showProgress).help("--window")
        } header: {
            HStack {
                Text("Pipelines only")
                Spacer()
                if scheme.action != .pipelines {
                    Button("Use Pipelines Only") { scheme.action = .pipelines }.buttonStyle(.link)
                }
            }
        } footer: {
            Text((scheme.discovery ? "Discovery uses a temporary copy of the title data and the key sequence in Input. " : "A saved plan requires no guest files. ") +
                 (scheme.keep ? "Changes stay in a disposable copy." : scheme.rebuild ? "Successful rebuilds replace matching cache entries." : "New cache entries are saved."))
        }
    }

    @ViewBuilder private var telemetry: some View {
        Section {
            Picker("Detail", selection: $scheme.telemetry) {
                Text("Off").tag("off")
                Text("Light").tag("light")
                Text("Deep").tag("deep")
            }.pickerStyle(.segmented).help("--telemetry")
            PathRow("Capture folder", "~/Library/Logs/Martini", .folder, $scheme.captures)
            if scheme.action == .render {
                Toggle("Record Metal GPU trace", isOn: $scheme.gpuCapture).help("--gpu-capture · Requires deep telemetry")
            }
        } header: { Text("Telemetry") } footer: {
            if scheme.action.measures {
                Text("Light records frame timings. Deep adds command details. Each capture gets a new folder for its JSONL files.")
            } else {
                Text("Telemetry is inactive for \(scheme.action.rawValue). The settings are kept for the next game, probe or render test.")
            }
        }
        Section {
            Toggle("Record frame graph", isOn: $scheme.graph).help("MARTINI_FRAME_GRAPH")
            Group {
                Picker("Start", selection: $scheme.route) {
                    Text("Frame Number").tag(false)
                    Text("First Timed Input").tag(true)
                }
                if !scheme.route {
                    LabeledContent("First frame") { TextField("First frame", text: $scheme.firstFrame).labelsHidden().multilineTextAlignment(.trailing) }
                }
                Stepper(value: $scheme.frameCount, in: 1...120) {
                    HStack { Text("Frame count"); Spacer(); Text(String(scheme.frameCount)).monospacedDigit() }
                }.help("MARTINI_FRAME_GRAPH_FRAMES")
                Picker("Images", selection: $scheme.images) {
                    Text("None").tag("none")
                    Text("Frame Sequence Only").tag("sequence")
                    Text("Final Frames").tag("frames")
                    Text("Frames and Passes").tag("passes")
                }.help("MARTINI_FRAME_GRAPH_IMAGES")
            }.disabled(!scheme.graph)
        } header: { Text("Frame Graph") } footer: {
            Text("Capture up to 120 frames independently of telemetry in Run Game or Probe Entry. Image readbacks can affect timings.")
        }
    }

    private var environment: some View {
        Section {
            ForEach($scheme.extra) { $variable in
                HStack {
                    Toggle("Enable \(variable.key)", isOn: $variable.enabled).labelsHidden().toggleStyle(.checkbox)
                    TextField("Variable", text: $variable.key, prompt: Text("MARTINI_NAME")).labelsHidden()
                    Divider()
                    TextField("Value", text: $variable.value, prompt: Text("Value")).labelsHidden()
                    Button("Remove", systemImage: "minus.circle") {
                        scheme.extra.removeAll { $0.id == variable.id }
                    }.buttonStyle(.borderless).labelStyle(.iconOnly)
                }.font(.system(.body, design: .monospaced))
            }
            Button("Add Variable", systemImage: "plus") { scheme.extra.append(Variable()) }.buttonStyle(.borderless)
        } header: { Text("Additional environment variables") } footer: {
            Text("Use MARTINI_ or MTL_ variables for new runtime experiments. Values are passed literally and saved with the scheme. Use the dedicated controls for existing flags.")
        }
    }

    @ViewBuilder private func footer(_ group: FlagGroup) -> some View {
        switch (group.page, group.name) {
        case (.display, "Translation"):
            Text("These values are part of the executable translation. Translate again after changing them. Render scale accepts 0.5 through 1.")
        case (.input, "Scripted input"):
            Text("Separate keys with commas. For example, 5:Enter,10:W:2 presses Return after 5 seconds and holds W for 2 seconds at 10 seconds. Discovery defaults to 42:Enter:0.25.")
        case (.shaders, "Ray queries"):
            Text("BVH builder enables experimental software traversal. Run pipeline discovery with it enabled first. Metal query selection alone cannot enable hardware traversal.")
        case (.memory, "Resources"):
            Text("Cache uploads keeps Metal buffer identities stable across commands. Upload chunks defaults to on with BVH builder. Keep both enabled for software traversal.")
        case (.graphics, "Command buffers"):
            Text("An explicit pass limit takes precedence over automatic frame overlap.")
        case (.graphics, "Compute"):
            Text("Skip empty dispatches is experimental. Choose verify to check predictions in Frame Graph, 1 to skip confirmed empty work, or 0 to disable.")
        case (.pipelines, "Pipeline preparation"):
            Text("Title data already requests preparation. Explicit AOT also reserves more archive space on the first run. Leave workers blank to use the available logical CPUs.")
        case (.debug, "Shader data"):
            Text("For Failed shader and Failed batch, use $(CAPTURE_DIR)/ followed by a filename to keep outputs with each run.")
        case (.debug, "Images and audio"):
            Text("An offscreen probe can save its final frame. Use $(CAPTURE_DIR)/final.ppm to keep it with each run.")
        case (.telemetry, "Timing"):
            Text("Import timings also require Progress in Tracing.")
        default: EmptyView()
        }
    }
}

private struct FlagRow: View {
    let flag: Flag
    @Binding var values: [String: String]

    private var raw: String? { values[flag.id] }
    private var builder: Bool { values["BVH_BUILDER"] == "1" }
    private var field: Binding<String> {
        Binding(get: { raw ?? "" }, set: { values[flag.id] = $0.isEmpty ? nil : $0 })
    }

    private var label: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(flag.label)
            Text(flag.variable).font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                .lineLimit(1).truncationMode(.middle)
        }
    }

    var body: some View {
        LabeledContent {
            HStack(spacing: 10) {
                if raw != nil {
                    Button("Reset", systemImage: "arrow.counterclockwise") { values[flag.id] = nil }
                        .buttonStyle(.borderless).labelStyle(.iconOnly).help("Reset \(flag.label)")
                }
                switch flag.kind {
                case .choice(let options):
                    Picker(flag.label, selection: Binding(get: { raw ?? options[0] }, set: {
                        values[flag.id] = $0 == options[0] ? nil : $0
                    })) {
                        ForEach(options, id: \.self) { value in
                            if flag.id == "RECONSTRUCTION" {
                                Text([
                                    "leonida": "Leonida Temporal",
                                    "metalfx": "MetalFX Spatial",
                                    "metalfx-temporal": "MetalFX Temporal"
                                ][value] ?? "Default").tag(value)
                            } else {
                                Text(value.first?.isLowercase == true ? value.capitalized : value).tag(value)
                            }
                        }
                    }.labelsHidden().fixedSize()
                case .folder:
                    Text(raw.map { URL(fileURLWithPath: $0.path).lastPathComponent } ?? "None")
                        .foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                        .help(raw ?? "Use translated shaders")
                    Button("Choose…") {
                        if let folder = PathRow.choose(flag.label, kind: .folder, current: field.wrappedValue) {
                            field.wrappedValue = folder
                        }
                    }.controlSize(.small).accessibilityLabel("Choose shader pack")
                case .text(let hint):
                    TextField(flag.label, text: field, prompt: Text(hint)).labelsHidden().multilineTextAlignment(.trailing)
                        .font(.system(.body, design: .monospaced)).frame(minWidth: 90, idealWidth: 190, maxWidth: 250)
                        .accessibilityLabel(flag.label)
                default:
                    Toggle(flag.label, isOn: Binding(get: { flag.isOn(raw, builder: builder) },
                                                     set: { values[flag.id] = flag.setting($0, builder: builder) }))
                        .toggleStyle(.switch).controlSize(.small).labelsHidden()
                }
            }
        } label: { label }
        .help(flag.variable)
        .contextMenu {
            Button("Copy Variable Name") { copyText(flag.variable) }
            Button("Reset to Default") { values[flag.id] = nil }.disabled(raw == nil)
        }
    }
}

struct PathRow: View {
    enum Kind { case file, folder, either, output }
    let label: String
    let hint: String
    let kind: Kind
    @Binding var path: String

    init(_ label: String, _ hint: String, _ kind: Kind, _ path: Binding<String>) {
        self.label = label
        self.hint = hint
        self.kind = kind
        _path = path
    }

    var body: some View {
        HStack(spacing: 10) {
            Text(label).frame(width: 115, alignment: .leading)
            TextField(label, text: $path, prompt: Text(hint))
                .textFieldStyle(.roundedBorder).labelsHidden().multilineTextAlignment(.leading)
                .help(path.isEmpty ? hint : path.path)
            Button("Choose…") {
                if let selected = Self.choose(label, kind: kind, current: path) { path = selected }
            }.controlSize(.small).accessibilityLabel("Choose \(label)")
        }
        .accessibilityElement(children: .contain)
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first, url.isFileURL else { return false }
            path = url.path
            return true
        }
        .contextMenu {
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path.path)]) }
                .disabled(path.isEmpty)
            Button("Clear") { path = "" }.disabled(path.isEmpty)
        }
    }

    static func choose(_ label: String, kind: Kind, current path: String) -> String? {
        let panel: NSSavePanel
        if kind == .output {
            panel = NSSavePanel()
            panel.nameFieldStringValue = path.isEmpty ? "Game.dylib" : URL(fileURLWithPath: path.path).lastPathComponent
            panel.prompt = "Choose"
            panel.message = "Choose a new file. Translation never overwrites an existing library."
        } else {
            let open = NSOpenPanel()
            open.canChooseDirectories = kind != .file
            open.canChooseFiles = kind != .folder
            open.canCreateDirectories = kind != .file
            open.prompt = "Choose"
            panel = open
        }
        panel.title = label
        if !path.isEmpty {
            let url = URL(fileURLWithPath: path.path)
            panel.directoryURL = kind == .folder ? url : url.deletingLastPathComponent()
        }
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}
