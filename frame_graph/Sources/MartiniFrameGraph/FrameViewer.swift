import SwiftUI
import UniformTypeIdentifiers

@main
struct FrameViewer {
    @MainActor static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        do {
            switch args.first {
            case "--extract":
                guard args.count == 3 || (args.count == 4 && args.last == "--previews") else { throw CaptureError(help) }
                try MetalTrace.extract(trace: URL(fileURLWithPath: args[1]), destination: URL(fileURLWithPath: args[2]), previews: args.count == 4)
            case "--profile":
                guard (3...4).contains(args.count), let number = Int(args[2]),
                      let count = Int(args.count == 4 ? args[3] : "1"), (1...10).contains(count) else { throw CaptureError(help) }
                let capture = try CaptureReader.open(URL(fileURLWithPath: args[1]))
                guard capture.frames[number]?.ids.isEmpty == false else { throw CaptureError("No commands for frame \(number).") }
                let w = ProfileWindow(capture, frame: number, count: count)
                guard !w.anchors.isEmpty else { throw CaptureError("No live intervals for this window.") }
                let range = w.anchors.count == 1 ? "Frame #\(number)" : "\(w.anchors.count) frames from #\(number)"
                print("\(range) including overlapping work · \(w.lanes.count.formatted()) lanes · \(w.samples.count.formatted()) stack samples")
                print("Window \(timing(w.duration)) · encoding CPU \(w.encodingCPU.map(timing) ?? "unavailable") · encoding wall \(timing(w.encoding)) · GPU commands \(timing(w.gpu)) · overlap \(timing(w.overlap)) · waits \(timing(w.wait))")
                for note in w.findings { print(note) }
            case "--report":
                guard [4, 6].contains(args.count), let number = Int(args[2]) else { throw CaptureError(help) }
                let capture = try CaptureReader.open(URL(fileURLWithPath: args[1]))
                guard let frame = capture.frames[number], !frame.ids.isEmpty else { throw CaptureError("No commands for frame \(number).") }
                var comparison: Comparison?
                var referenceSources: [URL] = []
                if args.count == 6 {
                    guard let other = Int(args[5]) else { throw CaptureError(help) }
                    let reference = try CaptureReader.open(URL(fileURLWithPath: args[4]))
                    referenceSources = reference.sources
                    comparison = try Comparison.compare(capture, frame: number, to: reference, referenceFrame: other)
                }
                try ReportExport.write(capture, frame: number, names: [:], comparison: comparison, referenceSources: referenceSources, to: URL(fileURLWithPath: args[3]))
                let gpu = frame.busyNS.map(timing) ?? "not measured"
                let duration = capture.frameRanges[number].map { timing($0.count) } ?? "not measured"
                print("Frame \(number) · duration: \(duration) · \(frame.ids.count.formatted()) records · live GPU union: \(gpu)")
                for note in capture.notes + (comparison?.notes ?? []) { print(note) }
            case "--help", "-h": print(help)
            default: ViewerApp.main()
            }
        } catch {
            FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    private static let help = """
    Frame Graph [capture.jsonl | folder] [frame]
    Frame Graph --profile capture frame [count: 1–10]
    Frame Graph --report capture frame report.{jsonl,html} [reference frame]
    Frame Graph --extract scene.gputrace metal.jsonl [--previews]
    """
}

private struct ViewerApp: App {
    @ViewState private var study = Investigation()

    var body: some Scene {
        Window("Frame Graph", id: "investigation") {
            Viewer(study: study)
                .frame(minWidth: 850, minHeight: 540)
                .onOpenURL { url in study.open(url) }
                .onAppear {
                    let args = CommandLine.arguments.dropFirst()
                    if let path = args.first, !path.hasPrefix("-"), study.capture == nil {
                        study.open(URL(fileURLWithPath: path), requested: args.dropFirst().first.flatMap(Int.init))
                    }
                }
        }
        .restorationBehavior(.disabled)
        .defaultLaunchBehavior(.presented)
        .defaultSize(width: 1420, height: 900)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Capture…") { study.choose() }.keyboardShortcut("o")
                Button("Compare With…") { study.choose(reference: true) }
                    .keyboardShortcut("o", modifiers: [.command, .shift]).disabled(study.capture == nil)
                Button("Import Metal Trace…") { study.importTrace() }
                Divider()
                Menu("Export") { ExportOptions(study: study) }.disabled(study.capture == nil)
            }
            SidebarCommands()
            InspectorCommands()
            CommandMenu("Investigate") {
                ForEach(Workspace.allCases, id: \.self) { mode in
                    Button(mode.rawValue) { study.workspace = mode }
                        .keyboardShortcut(mode == .map ? "1" : mode == .costs ? "2" : mode == .images ? "3" : "4", modifiers: .command)
                        .disabled(study.capture == nil)
                }
                Divider()
                Button("Clear Filters") { study.filters = Filters() }.keyboardShortcut("k", modifiers: [.command, .shift])
                Button("Trace Inputs") { if let id = study.inspectedID { study.trace(id) } }
                    .keyboardShortcut("t", modifiers: [.command, .shift])
                    .disabled(!study.links.contains { $0.to == study.inspectedID && $0.kind == .data })
            }
        }
    }
}

private extension Investigation {
    func choose(reference: Bool = false) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.message = "Select a capture folder to correlate its sidecars, or open a single JSONL file."
        panel.prompt = reference ? "Compare" : "Open"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if reference { compare(with: url) } else { open(url) }
    }

    func importTrace() {
        let panel = NSOpenPanel()
        panel.message = "Choose a trusted Metal trace. Import starts Apple’s local gpudebug replayer even without previews."
        panel.canChooseDirectories = true
        let include = NSButton(checkboxWithTitle: "Fetch attachment previews (requires replay)", target: nil, action: nil)
        include.sizeToFit()
        panel.accessoryView = include
        guard panel.runModal() == .OK, let trace = panel.url else { return }
        let output = NSSavePanel()
        output.nameFieldStringValue = "metal.jsonl"
        output.message = "Save beside graph.jsonl and frames.jsonl to correlate labeled command buffers."
        guard output.runModal() == .OK, let url = output.url else { return }
        let previews = include.state == .on
        start("Inspecting Metal commands…") {
            try MetalTrace.extract(trace: trace, destination: url, previews: previews)
        } finish: { [self] in
            open(url.lastPathComponent == "metal.jsonl" ? url.deletingLastPathComponent() : url)
        }
    }

    func save(_ suffix: String) {
        guard let capture else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Frame \(frame).\(suffix)"
        panel.message = suffix == "svg" ? "Export the filtered graph." : "Export all recorded layers of this frame. Review any shader details and images before sharing."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        start("Preparing export…") { [frame, names, comparison, projection, coloring, referenceSources = reference?.sources ?? []] in
            if suffix == "svg" {
                guard url.pathExtension.lowercased() == "svg" else { throw CaptureError("Choose an .svg graph destination.") }
                try DependencyMap.svg(projection, coloring: coloring).write(to: url, atomically: true, encoding: .utf8)
            } else {
                try ReportExport.write(capture, frame: frame, names: names, comparison: comparison, referenceSources: referenceSources, to: url)
            }
        } finish: { NSWorkspace.shared.activateFileViewerSelecting([url]) }
    }
}

private struct ExportOptions: View {
    let study: Investigation
    var body: some View {
        Button("Interactive Report…") { study.save("html") }
        Button("Analysis JSONL…") { study.save("jsonl") }
        Button("Graph SVG…") { study.save("svg") }.disabled(study.projection.nodes.isEmpty)
    }
}

private struct Viewer: View {
    @Bindable var study: Investigation
    @ViewState private var outputShown = false
    @ViewState private var notesShown = false
    @ViewState private var targeted = false
    @ViewState private var frameOrder = FrameOrder.number
    @ViewState private var frameQuery = ""
    @ViewState private var imagesOnly = false

    var body: some View {
        Group {
            if let capture = study.capture {
                NavigationSplitView {
                    sidebar(capture).navigationSplitViewColumnWidth(min: 190, ideal: 220, max: 360)
                } detail: {
                    detail(capture)
                        .navigationTitle(capture.url.lastPathComponent)
                        .navigationSubtitle(study.frame < 0 ? "Unlabeled trace" : "Frame \(String(study.frame))")
                        .searchable(text: $study.filters.query, prompt: "Shader, resource or status")
                        .inspector(isPresented: $study.inspector) {
                            inspector(capture).inspectorColumnWidth(min: 300, ideal: 345, max: 580)
                        }
                        .toolbar { tools }
                }
                .id(study.generation)
                .sheet(isPresented: $outputShown) {
                    if let image = capture.finalImage { ImageInspection(url: image, comparison: study.reference?.finalImage) }
                }
                .task(id: refreshKey) { await study.project() }
            } else {
                ContentUnavailableView {
                    Label("Frame Graph", systemImage: "point.3.connected.trianglepath.dotted")
                } description: {
                    Text("Open a Martini capture folder or drop a JSONL file here to investigate a frame.")
                } actions: {
                    Button("Open Capture…") { study.choose() }.keyboardShortcut(.defaultAction)
                    Button("Import Metal Trace…") { study.importTrace() }
                }
            }
        }
        .onChange(of: study.generation) {
            frameQuery = ""
            imagesOnly = study.workspace == .images && study.firstOutput(in: study.frame) != nil
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first, url.isFileURL else { return false }
            study.open(url)
            return true
        } isTargeted: { targeted = $0 }
        .overlay {
            if targeted { RoundedRectangle(cornerRadius: 16).stroke(Color.accentColor, lineWidth: 3).padding(6).allowsHitTesting(false) }
        }
        .disabled(study.activity != nil)
        .overlay {
            if let activity = study.activity {
                HStack(spacing: 14) {
                    ProgressView().controlSize(.small)
                    Text(activity).lineLimit(1).truncationMode(.middle)
                    Button("Cancel", role: .cancel) { study.cancel() }.keyboardShortcut(.cancelAction)
                }.padding().background(.regularMaterial, in: .rect(cornerRadius: 16)).shadow(color: .black.opacity(0.13), radius: 16)
            }
        }
        .alert("Frame Graph", isPresented: Binding(get: { study.errorMessage != nil }, set: { if !$0 { study.errorMessage = nil } })) {
            Button("OK") { study.errorMessage = nil }
        } message: { Text(study.errorMessage ?? "") }
    }

    private struct RefreshKey: Equatable {
        var generation: Int
        var frame: Int
        var layer: Layer
        var filters: Filters
        var names: [Int: String]
    }

    private var refreshKey: RefreshKey {
        RefreshKey(generation: study.generation, frame: study.frame, layer: study.layer, filters: study.filters, names: study.names)
    }

    @ToolbarContentBuilder private var tools: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            Button("Open", systemImage: "folder") { study.choose() }.help("Open capture (⌘O)")
        }
        ToolbarItem(placement: .principal) {
            Picker("View", selection: $study.workspace) {
                Label("Graph", systemImage: "point.3.connected.trianglepath.dotted").tag(Workspace.map)
                Label("Timeline", systemImage: "chart.bar.xaxis").tag(Workspace.costs)
                Label("Images", systemImage: "photo.stack").tag(Workspace.images)
                Label("Changes", systemImage: "rectangle.split.2x1").tag(Workspace.changes)
            }.pickerStyle(.segmented).help("Graph, timeline, images or comparison")
        }
        ToolbarItemGroup(placement: .primaryAction) {
            Menu("Export", systemImage: "square.and.arrow.up") { ExportOptions(study: study) }
                .help("Export report or snapshot")
            Button("Inspector", systemImage: "sidebar.trailing") { study.inspector.toggle() }
                .help("Show or hide inspector")
        }
    }

    private struct FrameLocation: Equatable {
        let number: Int
        let order: FrameOrder
        let imagesOnly: Bool
    }

    private func sidebar(_ capture: Capture) -> some View {
        let numbers = study.frames(orderedBy: frameOrder, matching: frameQuery, imagesOnly: imagesOnly)
        let maximum = study.peakDurationNS
        let location = FrameLocation(number: study.frame, order: frameOrder, imagesOnly: imagesOnly)
        return VStack(spacing: 0) {
            HStack {
                Text("Frames · \(numbers.count)")
                Spacer()
                if study.picturedFrames > 0 {
                    Toggle("Captured Images", systemImage: "photo.stack", isOn: $imagesOnly)
                        .toggleStyle(.button).labelStyle(.iconOnly).buttonStyle(.borderless)
                        .help("Show only frames with recorded images")
                }
                Menu("Sort", systemImage: "arrow.up.arrow.down") {
                    Picker("Sort Frames By", selection: $frameOrder) {
                        ForEach(FrameOrder.allCases, id: \.self) { order in Text(order.rawValue).tag(order) }
                    }
                }.menuStyle(.borderlessButton).labelStyle(.iconOnly).fixedSize()
            }.font(.subheadline.weight(.semibold)).foregroundStyle(.secondary).padding(.horizontal, 14).padding(.vertical, 8)
            ScrollViewReader { reader in
                ScrollView {
                    LazyVStack(spacing: 2) {
                        ForEach(numbers, id: \.self) { number in
                            if let frame = capture.frames[number] {
                                Button {
                                    if study.frame != number { study.showFrame(number) }
                                } label: { frameRow(frame, duration: capture.frameRanges[number]?.count, maximum: maximum) }
                                    .buttonStyle(.plain).accessibilityAddTraits(study.frame == number ? .isSelected : [])
                                    .contextMenu {
                                        Button("Show Images", systemImage: "photo.stack") {
                                            study.workspace = .images
                                            study.showFrame(number)
                                        }.disabled(study.firstOutput(in: number) == nil)
                                    }
                            }
                        }
                    }.scrollTargetLayout().padding(.horizontal, 8)
                }
                .focusable()
                .onMoveCommand { direction in
                    guard direction == .up || direction == .down,
                          let index = numbers.firstIndex(of: study.frame) else { return }
                    let next = index + (direction == .down ? 1 : -1)
                    if numbers.indices.contains(next) { study.showFrame(numbers[next]) }
                }
                .task(id: location) {
                    guard numbers.contains(location.number) else { return }
                    // Lazy rows with and without thumbnails have different heights. Resolve
                    // the target after layout, then refine once the nearby rows are measured.
                    await Task.yield()
                    guard !Task.isCancelled else { return }
                    reader.scrollTo(location.number)
                    try? await Task.sleep(for: .milliseconds(90))
                    if !Task.isCancelled { reader.scrollTo(location.number) }
                }
            }
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                if capture.finalImage != nil {
                    Button("Run Output", systemImage: "photo") { outputShown = true }
                        .buttonStyle(.borderless).help("Inspect the run’s final image, independent of the selected frame")
                }
                TextField("Find frame", text: $frameQuery).textFieldStyle(.roundedBorder)
                    .onSubmit { if let id = Int(frameQuery), numbers.contains(id) { study.showFrame(id) } }
            }.padding(10)
        }
    }

    private func frameRow(_ frame: Frame, duration: Int?, maximum: Int) -> some View {
        let number = frame.id
        return VStack(alignment: .leading, spacing: 5) {
            if let url = frame.image ?? study.firstOutput(in: frame.id) {
                CaptureImage(url: url, maxPixels: 560)
                    .frame(maxWidth: .infinity).frame(height: 102)
                    .background(.black, in: .rect(cornerRadius: 7))
                    .clipShape(.rect(cornerRadius: 7))
                    .accessibilityLabel(frame.image == nil ? "Pass output" : "Composed frame")
                if frame.image == nil { Label("Pass output", systemImage: "square.stack").font(.caption) }
            }
            HStack {
                Text(number < 0 ? "Unlabeled" : "Frame \(String(number))").fontWeight(.medium)
                Spacer()
                if let duration {
                    Text(timing(duration)).font(.caption).monospacedDigit()
                        .accessibilityLabel("Frame duration: \(timing(duration))")
                        .help("\(duration) ns from first to last recorded work, including waits")
                }
            }
            if let duration, maximum > 0 {
                Capsule().fill(.quaternary).overlay {
                    SpanMark(length: Double(duration) / Double(maximum)).fill(.primary.opacity(0.55))
                }.frame(height: 3).accessibilityHidden(true)
            }
            if let count = frame.fields["draws"].flatMap(Int.init) {
                Text(count == 1 ? "1 draw" : "\(count.formatted()) draws").font(.caption).foregroundStyle(.secondary)
            }
        }.padding(8).frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
            .background(study.frame == number ? Color.accentColor.opacity(0.2) : .clear, in: .rect(cornerRadius: 9))
    }

    @ViewBuilder private func detail(_ capture: Capture) -> some View {
        VStack(spacing: 0) {
            if study.workspace == .changes {
                Changes(study: study)
            } else if study.workspace == .costs {
                ProcessorTimeline(study: study, capture: capture) {
                    controls(capture)
                    Divider()
                    CostTimeline(study: study, capture: capture)
                }
            } else {
                controls(capture)
                Divider()
                if study.workspace == .images {
                    FrameImages(study: study, capture: capture).id(study.frame)
                } else if study.projection.nodes.isEmpty {
                    ContentUnavailableView {
                        Label("No Matching Work", systemImage: "magnifyingglass")
                    } actions: {
                        Button("Clear Filters") { study.filters = Filters() }
                        if let id = study.projection.presentation {
                            Button("Show Hidden Presentation", systemImage: "display") { study.select(id) }
                                .help("Clear filters and select the presentation")
                        }
                    }
                } else if study.workspace == .map {
                    DependencyMap(graph: study.projection, coloring: study.coloring,
                                  selected: study.selected.flatMap { study.projection.memberToNode[$0] },
                                  select: study.select, expand: study.expand)
                }
            }
        }
    }

    @ViewBuilder private func inspector(_ capture: Capture) -> some View {
        if let id = study.inspectedID, capture.passes.indices.contains(id) {
            let difference = study.difference
            let old = difference?.referenceID.flatMap { study.reference?.passes[$0] }
            PassInspector(capture: capture, pass: capture.passes[id], links: study.links,
                          interval: study.inspectingTracks ? study.focusedInterval : nil,
                          reference: old, difference: difference,
                          name: Binding(get: { study.names[id] ?? "" }, set: { study.names[id] = $0.isEmpty ? nil : $0 }),
                          allocation: $study.filters.allocation, select: study.select, trace: study.trace)
        } else if study.inspectingTracks {
            if let interval = study.focusedInterval {
                ScrollView { IntervalDetails(selection: interval).padding(14) }
            } else {
                ContentUnavailableView("Select an Interval", systemImage: "chart.bar.xaxis",
                                       description: Text("Choose a block in Tracks to see its timing and recorded details."))
            }
        } else {
            ContentUnavailableView("Select Work", systemImage: "sidebar.trailing",
                                   description: Text("Select a pass or command buffer to see its evidence."))
        }
    }

    private func controls(_ capture: Capture) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 10) {
                if study.layers.count > 1 {
                    Picker("Layer", selection: Binding(get: { study.layer }, set: study.switchLayer)) {
                        ForEach(study.layers, id: \.self) { layer in Text(layer.rawValue).tag(layer) }
                    }.labelsHidden().fixedSize().help("Choose guest operations, physical Metal commands or runtime buffers")
                } else {
                    Text(study.layer.rawValue).foregroundStyle(.secondary)
                }
                if study.workspace == .map && study.layer != .runtime {
                    Picker("Detail", selection: $study.filters.detail) {
                        ForEach(Detail.allCases, id: \.self) { level in Text(level.rawValue.capitalized).tag(level) }
                    }.labelsHidden().fixedSize().help("Group work by scene, pass or command")
                }
                Spacer()
                if study.workspace != .images {
                    Text(study.projection.visible.count == 1 ? "1 item" : "\(study.projection.visible.count.formatted()) items").foregroundStyle(.secondary).font(.callout).monospacedDigit()
                }
                Menu("Filter", systemImage: "line.3.horizontal.decrease") { filters(capture) }
                    .labelStyle(.iconOnly).fixedSize().help("Filter work and connections")
                if study.workspace == .map {
                    Menu("Color", systemImage: "paintpalette") {
                        Picker("Color By", selection: $study.coloring) {
                            ForEach(Coloring.allCases, id: \.self) { mode in Text(mode.rawValue.capitalized).tag(mode) }
                        }
                    }.labelStyle(.iconOnly).fixedSize().help("Color by type, cost or severity")
                }
                Button("Evidence", systemImage: "info.circle") { notesShown.toggle() }.labelStyle(.iconOnly)
                    .buttonStyle(.borderless).help("Capture details and limits")
                    .popover(isPresented: $notesShown) { evidence(capture) }
            }
            if study.filters.ancestors != nil || study.filters.allocation != nil || study.filters.issues || study.filters.status != nil || study.filters.kind != nil || study.filters.grids != .all || !study.filters.expanded.isEmpty {
                HStack {
                    if let key = study.filters.allocation {
                        Text("Allocation \(key)").lineLimit(1).truncationMode(.middle)
                    } else if study.filters.ancestors != nil { Text("Tracing recorded inputs") }
                    else if study.filters.grids == .all { Text("Custom view") }
                    if study.filters.grids != .all {
                        Label(study.filters.grids.rawValue, systemImage: "square.dashed")
                    }
                    Spacer()
                    Button("Reset View") { study.filters = Filters() }.buttonStyle(.link)
                }.font(.callout)
            }
        }.padding(.horizontal).padding(.vertical, 10)
    }

    @ViewBuilder private func filters(_ capture: Capture) -> some View {
        let records = (study.current?.ids ?? []).map { capture.passes[$0] }.filter { $0.layer == study.layer }
        Toggle("Warnings and Errors", isOn: $study.filters.issues)
        Picker("Type", selection: $study.filters.kind) {
            Text("All Types").tag(String?.none)
            ForEach(Set(records.map(\.kind)).sorted(), id: \.self) { item in Text(item.capitalized).tag(Optional(item)) }
        }
        Picker("Outcome", selection: $study.filters.status) {
            Text("All Outcomes").tag(String?.none)
            ForEach(Set(records.map(\.status)).sorted(), id: \.self) { item in Text(item.capitalized).tag(Optional(item)) }
        }
        if study.filters.grids != .all || records.contains(where: { $0.indirectGrid != nil }) {
            Section("Metal Grid") {
                Picker("Metal Grid", selection: $study.filters.grids) {
                    ForEach(GridFilter.allCases, id: \.self) { option in Text(option.rawValue).tag(option) }
                }.pickerStyle(.inline)
            }
        }
        if study.workspace == .map {
            Divider()
            Toggle("Data Flow", isOn: $study.filters.showData)
            Toggle("Synchronization", isOn: $study.filters.showSync)
        }
        Divider()
        Button("Clear Filters") { study.filters = Filters() }
    }

    private func evidence(_ capture: Capture) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text("Capture evidence").font(.headline)
                ForEach(Array(capture.notes.enumerated()), id: \.offset) { _, note in Text(note) }
                if let display = study.current?.fields["display"] {
                    Text(display == "display" ? "Display timestamp recorded." : "No display timestamp. This alone doesn’t establish a missed deadline.")
                }
                Divider()
                ForEach(capture.fields.keys.sorted(), id: \.self) { key in
                    LabeledContent(key, value: capture.fields[key] ?? "")
                }
            }.padding().textSelection(.enabled)
        }.frame(width: 350, height: 340)
    }
}

private struct Changes: View {
    let study: Investigation
    @ViewState private var number = ""

    var body: some View {
        if let reference = study.reference {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text(reference.url.lastPathComponent).font(.headline).lineLimit(1)
                    Spacer()
                    TextField("Frame", text: $number).frame(width: 82).onSubmit { compare(reference) }
                    Button("Compare") { compare(reference) }.disabled(Int(number) == nil)
                    Button("Choose…") { study.choose(reference: true) }
                }.padding([.horizontal, .top])
                if let comparison = study.comparison {
                    List {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Reference → Selected frame").font(.subheadline.weight(.medium))
                            ForEach(comparison.notes, id: \.self) { note in Text(note).font(.callout).foregroundStyle(.secondary) }
                            if !comparison.overlappingWork.isEmpty {
                                DisclosureGroup("Including overlapping frames") {
                                    ForEach(comparison.overlappingWork, id: \.self) { note in Text(note).font(.callout).foregroundStyle(.secondary) }
                                }
                            }
                        }
                        ForEach(Array(comparison.differences.enumerated()), id: \.offset) { _, item in
                            Button {
                                if let id = item.id { study.select(id); study.workspace = .changes }
                            } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(item.label).fontWeight(.medium)
                                    Text(item.changes.joined(separator: "\n")).foregroundStyle(.secondary).font(.callout)
                                }.frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle()).padding(.vertical, 4)
                            }.buttonStyle(.plain).disabled(item.id == nil)
                        }
                        if comparison.differences.isEmpty { ContentUnavailableView("No Pass Differences", systemImage: "equal.circle") }
                    }
                } else {
                    ContentUnavailableView("Select a Reference Frame", systemImage: "number",
                                           description: Text("Enter the frame number of the corresponding scene in the reference capture."))
                }
            }.onChange(of: study.referenceFrame, initial: true) { _, value in number = String(value ?? study.frame) }
        } else {
            ContentUnavailableView {
                Label("Compare Captures", systemImage: "rectangle.split.2x1")
            } description: {
                Text("Choose a known-good capture of the same scene to inspect changes to shaders, resources, images and costs.")
            } actions: {
                Button("Choose Reference…") { study.choose(reference: true) }
            }
        }
    }

    private func compare(_ reference: Capture) {
        if let target = Int(number) { study.compare(with: reference.url, number: target) }
    }
}

/// The filmstrip follows capture order. The selected attachment owns the inspector,
/// including when several targets share a render pass.
private struct FrameImages: View {
    let study: Investigation
    let capture: Capture
    @ViewState private var picked: CapturedPicture?
    @ViewState private var inspection: CapturedPicture?

    private var pictures: [CapturedPicture] { study.projection.pictures }
    private var position: Int? {
        if let picked, picked.pass == study.selected, let index = pictures.firstIndex(of: picked) { return index }
        return pictures.firstIndex { $0.pass == study.selected } ?? pictures.indices.first
    }

    private func choose(_ picture: CapturedPicture) {
        picked = picture
        study.selected = picture.pass
    }

    private func title(_ picture: CapturedPicture) -> String {
        let pass = capture.passes[picture.pass]
        if pass.kind == "present" && pass.fields["frame_image"] != nil { return "Composed frame" }
        let scope = pass.fields["image_run_draws"].flatMap(Int.init).map { $0 == 1 ? " · 1 draw" : " · \($0.formatted()) draws" } ?? ""
        return (study.names[picture.pass] ?? pass.label) + scope + " · " + picture.role
    }

    var body: some View {
        if let index = position {
            let picture = pictures[index]
            VStack(spacing: 0) {
                HStack {
                    Text(title(picture)).font(.headline).lineLimit(1).help(title(picture))
                    Spacer()
                    if pictures.count > 1 {
                        Button("Previous Image", systemImage: "chevron.left") { choose(pictures[index - 1]) }
                            .disabled(index == 0).keyboardShortcut(.leftArrow, modifiers: [.command, .option])
                        Text("\(index + 1) of \(pictures.count)").monospacedDigit().foregroundStyle(.secondary)
                        Button("Next Image", systemImage: "chevron.right") { choose(pictures[index + 1]) }
                            .disabled(index + 1 == pictures.count).keyboardShortcut(.rightArrow, modifiers: [.command, .option])
                    }
                    Button("Inspect Pixels", systemImage: "arrow.up.left.and.arrow.down.right") { inspection = picture }
                        .help("Inspect the recorded image at full resolution")
                }.padding().labelStyle(.iconOnly)
                Button { inspection = picture } label: {
                    CaptureImage(url: picture.url, maxPixels: 3200).id(picture.url)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(.black, in: .rect(cornerRadius: 10)).clipShape(.rect(cornerRadius: 10))
                }.buttonStyle(.plain).padding(.horizontal).padding(.bottom, pictures.count == 1 ? 16 : 0)
                    .accessibilityLabel("Inspect " + title(picture))
                if pictures.count > 1 {
                    ScrollViewReader { reader in
                        ScrollView(.horizontal) {
                            LazyHStack(spacing: 12) {
                                ForEach(pictures) { item in
                                    let active = picture == item
                                    Button { choose(item) } label: {
                                        VStack(alignment: .leading, spacing: 6) {
                                            CaptureImage(url: item.url, maxPixels: 300).frame(width: 142, height: 80)
                                                .background(.black).clipShape(.rect(cornerRadius: 7))
                                                .overlay { RoundedRectangle(cornerRadius: 7).strokeBorder(active ? Color.accentColor : Color.clear, lineWidth: 3) }
                                            Text(title(item)).font(.callout).lineLimit(1).truncationMode(.middle)
                                        }.frame(width: 142, alignment: .leading)
                                    }.buttonStyle(.plain).help(title(item)).accessibilityAddTraits(active ? .isSelected : [])
                                }
                            }.padding(.horizontal)
                        }.frame(height: 136)
                        .onChange(of: picture, initial: true) { reader.scrollTo(picture, anchor: .center) }
                    }
                }
            }
            .onChange(of: pictures, initial: true) {
                if !pictures.contains(where: { $0.pass == study.selected }) { study.selected = picture.pass }
            }
            .sheet(item: $inspection) { item in
                let reference = study.referenceFrame.flatMap { study.reference?.frames[$0]?.image }
                let other = item.pass == study.current?.imagePass ? reference : item.before
                ImageInspection(url: item.url, comparison: other, beforeAfter: item.before != nil)
            }
        } else {
            ContentUnavailableView {
                Label("No Recorded Images", systemImage: "photo.stack")
            } description: {
                Text("No images match this layer and selection. Record with MARTINI_FRAME_GRAPH_IMAGES=passes or import a Metal trace with attachment previews.")
                    .textSelection(.enabled)
            } actions: {
                if let id = study.current?.imagePass {
                    Button("Show Composed Frame") { study.filters = Filters(); study.select(id) }
                } else if study.firstOutput(in: study.frame) != nil {
                    Button("Show All Outputs") { study.showFrame(study.frame) }
                }
                Button("Import Metal Trace…") { study.importTrace() }
            }
        }
    }
}
